"""Cycle 4 E027: 24h Temporal Self-Attention Transformer + 3-Group Cross-Interaction Head.

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Spec: runs/cycle4/reports/cycle4_design_spec.md  §1 E027_seq_transformer.
 Reference: E025_seq_bigru (src/cycle3_seq_neural.py; local MS-Conv + BiGRU recurrence).
 Single change (D009): sequence backbone  MS-Conv + 2L BiGRU  ->  global 24h self-attention
       Transformer (lead-time positional encodings) + group-query cross-interaction head.
       Features, day assembly, full-support Smooth-FICR weights, masking, inner epoch
       selection protocol and seeds are inherited unchanged from E025.

 [0] Context  stage4._build_stage4_context (stage3 base + F1/F2 + issue_dtm/F4/F6)
              + cycle2_features F5 stateless (E017_ADOPTED_COLS -> base_feats)   [default]
              | src.cycle3_stage1_features F5/F7 + Stage-1 v2          [--use-c3-features]
 [1] Fold     (inside run_dual_gate_experiment; val_df has NO target)
              a. F5 PCA fold transformer fit(train_df) -> assert_disjoint(val_df) -> transform
              b. stage4._eres_prepare(EresSpec(use_physics, add_f346=True)) -> tr_all / va
                 with nested-OOF v_hat, sigma, base_kwh (D022)
              c. Full-support rows (cycle3_seq_neural.full_support_omegas):
                   eval (y >= 0.1C) -> official wN/wF x w_g ; low -> alpha_low * wN_g, wF = 0
 [2] Preprocess  cycle2_neural.NeuralTabularPreprocessor fit on OUTER-train rows only
 [3] Day-seq  cycle3_seq_neural._build_days / assemble_joint_days (REUSED, unchanged):
              X (N, 24, D_in), B/Y/WN/WF/M/present (N, 24, 3); 2022 G3 NaN -> M = 0
              pad[d, t] = no group row exists at lead slot t -> attention key-padding mask
 [4] JointTemporalTransformer
              Linear(D_in,192) -> LayerNorm -> Dropout(0.1)
              + learnable lead embedding (24 x 192, leads 12..35 h)
              + fixed sin/cos lead-hour encoding (Vaswani, position = lead hour)
              -> [path A] 3L Pre-LN TransformerEncoder (d 192, 6 heads, ff 512, drop 0.15,
                          GELU, norm_first) + final LayerNorm        (global 24h fronts/phase)
                 [path B] depthwise Conv1d k=3 (dil 1, dil 2) -> GELU -> Linear(384,192)
                          (parallel multi-scale local ramp skip)
              h = A + B
              -> GroupCrossHead: u[t,g] = W h_t * s_g + q_g  (3 learnable group queries)
                 -> per-timestep 3-token MHA (cross-group interaction) + FFN (Pre-LN)
                 -> LayerNorm -> GELU -> per-group Linear(192 -> 1), ZERO-INIT
              r_hat (B, 24, 3) capacity-normalised residual; pred = base_kwh + C_g r_hat
 [5] Loss     cycle3 masked_sficr_loss (Smooth-FICR lam 0.5 x valid mask; s 0.02->0.01->0.005
              over epoch thirds); AdamW(lr 1e-3, wd 1e-4), OneCycleLR, batch 32 days,
              grad-clip 2.0.
 [6] Epoch selection (zero leakage): inner val = issue days >= last_issue - 59 d of the OUTER
              train fold; inner train = forecast time < first inner-val time - 48 h (purge);
              fresh preprocessor on inner train; official mean group Score every 5 epochs
              -> best_epoch (>= min_epoch). Refit on full outer train fold for best_epoch with
              seeds (42, 2024, 2026), average.
 [7] Outputs  runs/cycle4/metrics/cycle4_experiments.json (atomic merge-write; finished key
              skipped unless --force); runs/cycle4/oofs/oof_{key}_{holdout,cv}.parquet.

 Leakage boundary
   - SCADA never becomes an input (inherited _eres_prepare). All fitted state (PCA, physics,
     stage-1, QT, medians, omegas, best_epoch) uses outer-train rows only. Val sequences are
     assembled from val_df rows only (absent slots zero-padded + attention-masked).
   - One sequence = one issue_dtm forecast run (D004); attention never crosses runs.

 Applied decisions: D001 D002 D004 D008 D009 D014 D015 D018 D019 D020 D022 D024 D025 D028(soft)
                    D030 D038 (export make_fp_e027 for the E031 grand ensemble)

 Run:
   python -m src.cycle4_transformer --selftest
   python -m src.cycle4_transformer --smoke                       # Gate A, seed 42, 6 ep, no ckpt
   python -m src.cycle4_transformer --seeds 42,2024,2026 --max-epochs 30 --alpha-low 0.25 --force
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import CAPACITY_KWH, EVAL_MIN_RATIO, ROOT_DIR, TARGET_COLS
from src.cycle2_neural import NeuralTabularPreprocessor
from src.cycle3_seq_neural import (
    ALPHA_LOW_DEFAULT, BATCH_DAYS, CAP_VEC, EVAL_EVERY, INNER_VAL_DAYS, ISSUE_COL, LEAD_MIN,
    MIN_EPOCH, N_GROUPS, PURGE_H, T_LEN, FeatMod, JointDays, _build_days, _device,
    _load_c2_features, _load_c3_features, _official_mean_score, _row_arrays, _set_seed,
    _synthetic_frame, assemble_joint_days, full_support_omegas, masked_sficr_loss,
)
from src.smooth_ficr import LAMBDA_DEFAULT, S_SCHEDULE, smooth_ficr_torch_loss, temperature

# ---------------------------------------------------------------------------
# 0. Constants / paths (Cycle 4 outputs only under runs/cycle4)
# ---------------------------------------------------------------------------

CYCLE4_DIR = ROOT_DIR / "runs" / "cycle4"
METRICS_DIR = CYCLE4_DIR / "metrics"
OOFS_DIR = CYCLE4_DIR / "oofs"
RESULT_JSON_PATH = METRICS_DIR / "cycle4_experiments.json"
BASE_KEY = "E027_seq_transformer"

D_MODEL = 192
N_HEAD = 6
FF_DIM = 512
N_LAYERS = 3
ENC_DROPOUT = 0.15
EMB_DROPOUT = 0.1
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 2.0
PCT_START = 0.2
MAX_EPOCHS_DEFAULT = 30
SMOKE_EPOCHS = 6
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)
_FORBIDDEN = {"target_kwh", "capacity_factor"}


# ---------------------------------------------------------------------------
# 1. Model
# ---------------------------------------------------------------------------

def sinusoidal_lead_encoding(dim: int, leads: np.ndarray) -> torch.Tensor:
    """Fixed sin/cos encoding with position = lead hour (12..35)."""
    pos = torch.as_tensor(leads, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(len(leads), dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class DepthwiseMultiScale(nn.Module):
    """Parallel local path: depthwise k=3 convs (dilation 1, 2) -> GELU -> pointwise mix."""

    def __init__(self, dim: int = D_MODEL, dilations: Sequence[int] = (1, 2),
                 dropout: float = ENC_DROPOUT) -> None:
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(dim, dim, 3, padding=d, dilation=d, groups=dim)
                                    for d in dilations])
        self.act = nn.GELU()
        self.mix = nn.Linear(dim * len(dilations), dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:           # (B, T, D)
        zt = z.transpose(1, 2)
        y = torch.cat([self.act(c(zt)) for c in self.convs], dim=1).transpose(1, 2)
        return self.drop(self.mix(y))


class GroupCrossHead(nn.Module):
    """3 learnable group-query tokens x per-step embedding -> cross-group MHA -> (B, T, 3)."""

    def __init__(self, dim: int = D_MODEL, n_groups: int = N_GROUPS, n_head: int = N_HEAD,
                 dropout: float = ENC_DROPOUT) -> None:
        super().__init__()
        self.n_groups = n_groups
        self.proj = nn.Linear(dim, dim)
        self.query = nn.Parameter(torch.randn(n_groups, dim) * 0.02)
        self.scale = nn.Parameter(torch.ones(n_groups, dim))
        self.ln1 = nn.LayerNorm(dim)
        self.mix = nn.MultiheadAttention(dim, n_head, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(2 * dim, dim))
        self.ln_out = nn.LayerNorm(dim)
        self.act = nn.GELU()
        self.out_w = nn.Parameter(torch.zeros(n_groups, dim))      # zero-init -> r_hat == 0
        self.out_b = nn.Parameter(torch.zeros(n_groups))

    def forward(self, h: torch.Tensor) -> torch.Tensor:           # (B, T, D) -> (B, T, G)
        B, T, D = h.shape
        u = self.proj(h).unsqueeze(2) * self.scale + self.query   # (B, T, G, D)
        u = u.reshape(B * T, self.n_groups, D)
        a = self.ln1(u)
        u = u + self.mix(a, a, a, need_weights=False)[0]
        u = u + self.ffn(self.ln2(u))
        z = self.act(self.ln_out(u)).view(B, T, self.n_groups, D)
        return torch.einsum("btgd,gd->btg", z, self.out_w) + self.out_b


class JointTemporalTransformer(nn.Module):
    """(B, 24, D_in) [+ key padding (B, 24)] -> (B, 24, 3) capacity-normalised residuals."""

    def __init__(self, d_in: int, dim: int = D_MODEL, n_head: int = N_HEAD, ff: int = FF_DIM,
                 n_layers: int = N_LAYERS, dropout: float = ENC_DROPOUT,
                 emb_dropout: float = EMB_DROPOUT, n_out: int = N_GROUPS) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_in, dim), nn.LayerNorm(dim), nn.Dropout(emb_dropout))
        self.pos_learn = nn.Parameter(torch.randn(1, T_LEN, dim) * 0.02)
        leads = np.arange(T_LEN) + LEAD_MIN
        self.register_buffer("pos_sin", sinusoidal_lead_encoding(dim, leads).unsqueeze(0))
        layer = nn.TransformerEncoderLayer(dim, n_head, dim_feedforward=ff, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, norm=nn.LayerNorm(dim),
                                             enable_nested_tensor=False)
        self.local = DepthwiseMultiScale(dim, dropout=dropout)
        self.head = GroupCrossHead(dim, n_out, n_head, dropout)

    def forward(self, x: torch.Tensor, pad: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = self.in_proj(x) + self.pos_learn + self.pos_sin
        if pad is not None:
            z = z.masked_fill(pad.unsqueeze(-1), 0.0)
        h = self.encoder(z, src_key_padding_mask=pad) + self.local(z)
        return self.head(h)


# ---------------------------------------------------------------------------
# 2. Training / prediction
# ---------------------------------------------------------------------------

def day_padding(days: JointDays) -> np.ndarray:
    """(N, 24) bool: True where no group row exists at that lead slot (attention key padding)."""
    return days.present.sum(axis=2) == 0


def train_e027(days: JointDays, epochs: int, seed: int, lam: float = LAMBDA_DEFAULT,
               batch_size: int = BATCH_DAYS, lr: float = LR, device: str = "auto",
               eval_cb: Optional[Callable[[nn.Module, torch.device], float]] = None,
               eval_every: int = EVAL_EVERY) -> Tuple[nn.Module, Dict[int, float]]:
    _set_seed(seed)
    dev = _device(device)
    model = JointTemporalTransformer(days.X.shape[2]).to(dev)
    tens = {k: torch.from_numpy(np.ascontiguousarray(getattr(days, k), dtype=np.float32)).to(dev)
            for k in ("X", "B", "Y", "WN", "WF", "M")}
    P = torch.from_numpy(day_padding(days)).to(dev)
    C = torch.from_numpy(CAP_VEC.astype(np.float32)).to(dev).view(1, 1, N_GROUPS)
    day_ok = np.where(days.M.reshape(len(days.M), -1).sum(1) > 0)[0]
    n = len(day_ok)
    assert n > 0, "no trainable days"
    steps = max(1, (n + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=max(1, epochs),
                                                steps_per_epoch=steps, pct_start=PCT_START)
    rng = np.random.default_rng(seed)
    hist: Dict[int, float] = {}
    for ep in range(epochs):
        model.train()
        s_ep = temperature(ep, epochs, S_SCHEDULE)
        perm = day_ok[rng.permutation(n)]
        for st in range(0, n, batch_size):
            idx = torch.from_numpy(perm[st:st + batch_size]).to(dev)
            opt.zero_grad(set_to_none=True)
            r = model(tens["X"][idx], P[idx])
            loss = masked_sficr_loss(r, tens["B"][idx], tens["Y"][idx], C, tens["WN"][idx],
                                     tens["WF"][idx], tens["M"][idx], lam, s_ep)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
        if eval_cb is not None and ((ep + 1) % eval_every == 0 or (ep + 1) == epochs):
            hist[ep + 1] = float(eval_cb(model, dev))
    return model, hist


@torch.no_grad()
def predict_rows_e027(model: nn.Module, days: JointDays, dev: torch.device,
                      batch_size: int = 256) -> np.ndarray:
    """Row-aligned kWh prediction (base + C * r_hat), clipped to [0, C]."""
    model.eval()
    pad = day_padding(days)
    R = np.empty((len(days.X), T_LEN, N_GROUPS), dtype=np.float64)
    for st in range(0, len(days.X), batch_size):
        xb = torch.from_numpy(days.X[st:st + batch_size]).to(dev)
        pb = torch.from_numpy(pad[st:st + batch_size]).to(dev)
        R[st:st + batch_size] = model(xb, pb).cpu().numpy().astype(np.float64)
    d, t, g = days.row_d, days.row_t, days.row_g
    pred = days.B[d, t, g] + CAP_VEC[g] * R[d, t, g]
    return np.clip(pred, 0.0, CAP_VEC[g])


# ---------------------------------------------------------------------------
# 3. Fold pipeline
# ---------------------------------------------------------------------------

def select_best_epoch_e027(tr_all: pd.DataFrame, feats: Sequence[str], outage_flags: pd.DataFrame,
                           max_epochs: int, seed: int, lam: float, alpha_low: float,
                           device: str) -> Tuple[int, Dict[int, float], Dict[str, object]]:
    """Inner last-2-month day block (+-48h purge) inside the OUTER train fold only."""
    iss = pd.to_datetime(tr_all[ISSUE_COL])
    dt = pd.to_datetime(tr_all["forecast_kst_dtm"])
    iss_cut = iss.max() - pd.Timedelta(days=INNER_VAL_DAYS)
    in_va = (iss >= iss_cut).to_numpy()
    first_va_dt = dt[in_va].min()
    in_tr = (dt < first_va_dt - pd.Timedelta(hours=PURGE_H)).to_numpy() & ~in_va
    min_ep = min(MIN_EPOCH, max(1, max_epochs // 2))
    info = {"inner_val_from": str(first_va_dt), "n_inner_tr": int(in_tr.sum()),
            "n_inner_va": int(in_va.sum())}
    if in_tr.sum() < 2000 or in_va.sum() < 500:
        return max(min_ep, max_epochs // 2), {}, {**info, "fallback": True}
    itr, iva = tr_all.loc[in_tr], tr_all.loc[in_va]
    assert dt[in_tr].max() + pd.Timedelta(hours=PURGE_H) < first_va_dt, "inner purge violated"
    prep = NeuralTabularPreprocessor(feats).fit(itr)
    d_tr, _ = _build_days(prep, itr, outage_flags, alpha_low, with_target=True)
    d_va, _ = _build_days(prep, iva, outage_flags, alpha_low, with_target=True)
    y_va, gid_va, valid_va, *_ = _row_arrays(iva, outage_flags, alpha_low)

    def _cb(m: nn.Module, dev: torch.device) -> float:
        p = predict_rows_e027(m, d_va, dev)
        return _official_mean_score(gid_va[valid_va], y_va[valid_va], p[valid_va])

    _, hist = train_e027(d_tr, max_epochs, seed, lam=lam, device=device, eval_cb=_cb)
    ok = {e: s for e, s in hist.items() if e >= min_ep}
    best = max(ok, key=lambda e: (ok[e], -e)) if ok else max_epochs
    return int(best), hist, info


@dataclass(frozen=True)
class E027Config:
    seeds: Tuple[int, ...] = DEFAULT_SEEDS
    max_epochs: int = MAX_EPOCHS_DEFAULT
    alpha_low: float = ALPHA_LOW_DEFAULT
    lam: float = LAMBDA_DEFAULT
    device: str = "auto"
    use_c3: bool = False


def make_fp_e027(ctx, use_physics: bool, cfg: E027Config, feat_mod: FeatMod) -> Callable:
    """fit_predict(train_df, val_df) -> clipped kWh predictions (reusable by E031)."""
    from src.stage3_batch2 import _finalize
    from src.stage4_experiments import EresSpec, _eres_prepare
    spec = EresSpec(use_physics=use_physics, add_f346=True, backend="lgb")
    fold_diag = ctx.diag.setdefault("e027", [])
    b = ctx.bctx

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        for col in _FORBIDDEN:
            assert col not in val_df.columns, f"LEAK: '{col}' visible in val_df"
        t0 = time.perf_counter()
        if feat_mod.fold_cls is not None:
            tfc = feat_mod.fold_cls().fit(train_df)
            if hasattr(tfc, "assert_disjoint"):
                tfc.assert_disjoint(val_df)
            train_df, val_df = tfc.transform(train_df), tfc.transform(val_df)
        prepare = feat_mod.prepare or _eres_prepare
        fd = prepare(ctx, train_df, val_df, spec)
        tr_all, va = fd.tr_all, fd.va
        feats = [c for c in fd.feats2 if c != "group_id"]
        assert not (set(feats) & _FORBIDDEN) and ISSUE_COL not in feats

        best_ep, hist, inner = select_best_epoch_e027(tr_all, feats, b.outage_flags,
                                                      cfg.max_epochs, cfg.seeds[0], cfg.lam,
                                                      cfg.alpha_low, cfg.device)
        prep = NeuralTabularPreprocessor(feats).fit(tr_all)
        d_tr, w_info = _build_days(prep, tr_all, b.outage_flags, cfg.alpha_low, with_target=True)
        d_va, _ = _build_days(prep, va, b.outage_flags, cfg.alpha_low, with_target=False)
        preds = []
        for seed in cfg.seeds:
            m, _ = train_e027(d_tr, best_ep, seed, lam=cfg.lam, device=cfg.device)
            preds.append(predict_rows_e027(m, d_va, next(m.parameters()).device))
        out = _finalize(np.mean(preds, axis=0), va)
        rec = {"n_val": int(len(out)), "n_days_tr": int(len(d_tr.X)), "n_days_va": int(len(d_va.X)),
               "n_pad_slots_va": int(day_padding(d_va).sum()),
               "d_in": int(d_tr.X.shape[2]), "best_epoch": best_ep,
               "inner_hist": {str(k): round(v, 5) for k, v in hist.items()}, "inner": inner,
               "weights": w_info, "sec": round(time.perf_counter() - t0, 1)}
        fold_diag.append(rec)
        print(f"[E027] fold#{len(fold_diag)} days tr={rec['n_days_tr']} va={rec['n_days_va']} "
              f"D_in={rec['d_in']} best_ep={best_ep} inner={rec['inner_hist']} "
              f"({rec['sec']}s)", flush=True)
        return out

    return fit_predict


def _build_context(seeds: Sequence[int], feat_mod: FeatMod, rebuild_base: bool = False):
    from src.stage4_experiments import _build_stage4_context
    ctx = _build_stage4_context(seeds, rebuild_base)
    b = ctx.bctx
    if feat_mod.stateless is not None:
        n0 = len(b.base)
        b.base = feat_mod.stateless(b.base)
        assert len(b.base) == n0, "stateless features changed the row count"
    b.base_feats = list(b.base_feats) + [c for c in feat_mod.cols if c not in b.base_feats]
    print(f"[E027] +{len(feat_mod.cols)} cols from {feat_mod.source}", flush=True)
    return ctx


# ---------------------------------------------------------------------------
# 4. Selftest (synthetic, no data access)
# ---------------------------------------------------------------------------

def run_selftest(device: str = "cpu") -> Dict[str, object]:
    t0 = time.perf_counter()
    df = _synthetic_frame()                                   # 40 days, row index 5 dropped
    # drop a FULL lead slot (all 3 groups) of day 3 -> exercises attention key padding
    iss = pd.to_datetime(df[ISSUE_COL])
    lead = (pd.to_datetime(df["forecast_kst_dtm"]) - iss) / pd.Timedelta(hours=1)
    full_gap = (iss == iss.min() + pd.Timedelta(days=3)) & (lead == 20)
    assert int(full_gap.sum()) == N_GROUPS
    df = df.loc[~full_gap].reset_index(drop=True)

    feats = ["f_ws", "gfs_lowCloudLayer_0_lcc_near", "f_miss"]
    prep = NeuralTabularPreprocessor(feats).fit(df)
    x, _ = prep.transform(df)
    assert np.isfinite(x).all() and x.shape[1] == 4, x.shape
    y = df["target_kwh"].to_numpy(dtype=np.float64)
    gid = df["group_id"].to_numpy()
    valid = np.isfinite(y)
    valid[7] = False                                          # emulate an outage row
    wN, wF, winfo = full_support_omegas(y, gid, valid, ALPHA_LOW_DEFAULT)
    days = assemble_joint_days(df, x, y, wN, wF, valid)

    # (i) sequence / mask alignment
    N = 40
    assert days.X.shape == (N, T_LEN, N_GROUPS * (x.shape[1] + 2) + 3), days.X.shape
    assert days.present.sum() == len(df) and days.present[0, 1, 2] == 0
    pad = day_padding(days)
    assert pad.sum() == 1 and pad[3, 20 - LEAD_MIN], "full-slot padding mismatch"
    assert days.M[3, 20 - LEAD_MIN].sum() == 0
    g3_22 = days.M[days.issues < np.datetime64("2022-12-30T13:00:00"), :, 2]
    assert g3_22.sum() == 0, "2022 G3 must be masked"
    assert days.M[days.issues >= np.datetime64("2022-12-31T13:00:00")][:, :, 2].sum() > 0
    assert days.M[days.row_d[7], days.row_t[7], days.row_g[7]] == 0, "outage row must be masked"
    assert np.allclose(days.B[days.row_d, days.row_t, days.row_g], df["base_kwh"].to_numpy())
    assert np.all(days.row_t == (lead.loc[~full_gap].to_numpy().astype(int) - LEAD_MIN))
    cap = df["group_id"].map(CAPACITY_KWH).to_numpy()
    low = valid & (y < EVAL_MIN_RATIO * cap)
    assert (wF[low] == 0).all() and (wN[low] > 0).all() and (wN[~valid] == 0).all()

    dev = _device(device)
    tt = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).to(dev)  # noqa: E731
    X, P, C = tt(days.X), torch.from_numpy(pad).to(dev), tt(CAP_VEC).view(1, 1, N_GROUPS)

    # (ii) zero-init output -> prediction == clipped base_kwh
    torch.manual_seed(0)
    m0 = JointTemporalTransformer(days.X.shape[2]).to(dev)
    m0.eval()
    with torch.no_grad():
        r0 = m0(X, P)
    assert r0.shape == (N, T_LEN, N_GROUPS) and float(r0.abs().max()) == 0.0
    p0 = predict_rows_e027(m0, days, dev)
    assert np.allclose(p0, np.clip(df["base_kwh"].to_numpy(), 0, cap)), "init pred != base_kwh"

    # (iii) masked cells -> zero gradient; loss == flat reference over valid cells
    torch.manual_seed(1)
    model = JointTemporalTransformer(days.X.shape[2]).to(dev)
    nn.init.normal_(model.head.out_w, std=0.01)
    model.train()
    r = model(X, P)
    r.retain_grad()
    loss = masked_sficr_loss(r, tt(days.B), tt(days.Y), C, tt(days.WN), tt(days.WF), tt(days.M),
                             LAMBDA_DEFAULT, S_SCHEDULE[0])
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    gmask = r.grad.detach().cpu().numpy()
    assert np.all(gmask[days.M == 0] == 0), "masked cells must have zero gradient"
    assert np.any(gmask[days.M == 1] != 0)
    m = days.M == 1
    capb = np.broadcast_to(CAP_VEC, days.M.shape)
    rr = r.detach().cpu().numpy()
    ref = smooth_ficr_torch_loss(torch.tensor(days.B[m] + capb[m] * rr[m]), torch.tensor(days.Y[m]),
                                 torch.tensor(capb[m]),
                                 omega_n=torch.tensor(days.WN[m].astype(np.float64)),
                                 omega_f=torch.tensor(days.WF[m].astype(np.float64)),
                                 lam=LAMBDA_DEFAULT, s=S_SCHEDULE[0], reduction="mean")
    assert abs(float(ref) - float(loss)) < 1e-4 * max(1.0, abs(float(ref))), (float(ref), float(loss))

    # (iv) global receptive field + padding invariance (eval mode, random head)
    model.eval()
    with torch.no_grad():
        base_out = model(X[:4], P[:4])
        Xp = X[:4].clone()
        Xp[:, T_LEN - 1] += 1.0                               # perturb lead 35 h only
        assert float((model(Xp, P[:4])[:, 0] - base_out[:, 0]).abs().max()) > 0, \
            "lead 12h output must depend on lead 35h input (global attention)"
        Xq = X[3:4].clone()
        Xq[0, 20 - LEAD_MIN] = 123.0                          # garbage in a padded slot
        diff_pad = (model(Xq, P[3:4]) - model(X[3:4], P[3:4]))
        keep = ~P[3]
        assert float(diff_pad[0][keep].abs().max()) < 1e-5, "padded slot leaked into valid slots"

    # (v) CPU determinism (same seed -> identical predictions)
    m1, _ = train_e027(days, 3, seed=42, device=device, batch_size=8)
    m2, _ = train_e027(days, 3, seed=42, device=device, batch_size=8)
    p1 = predict_rows_e027(m1, days, dev)
    p2 = predict_rows_e027(m2, days, dev)
    det = float(np.max(np.abs(p1 - p2)))
    assert det == 0.0 or (dev.type == "cuda" and det < 1e-3), f"determinism failed: {det}"
    assert np.isfinite(p1).all() and np.max(np.abs(p1 - p0)) > 0, "training did not move predictions"

    n_par = sum(p.numel() for p in m1.parameters())
    dt = time.perf_counter() - t0
    print(f"[selftest] PASS in {dt:.2f}s | device={dev} | days={N} D_in={days.X.shape[2]} "
          f"params={n_par:,} | loss={float(loss):.5f} ref={float(ref):.5f} | det_diff={det:.1e} | "
          f"pad_slots={int(pad.sum())} n_eval={winfo['n_eval']} n_low={winfo['n_low']}", flush=True)
    return {"device": str(dev), "det_diff": det, "loss": float(loss), "params": n_par,
            "sec": round(dt, 2)}


# ---------------------------------------------------------------------------
# 5. Checkpoint / driver
# ---------------------------------------------------------------------------

def _load_json(path) -> Dict[str, object]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("meta", {})
        data.setdefault("experiments", {})
        return data
    return {"meta": {}, "experiments": {}}


def _save_result(key: str, rec: Dict[str, object], meta: Dict[str, object]) -> None:
    """Atomic merge-write: re-read the shared Cycle 4 JSON right before replacing it."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_json(RESULT_JSON_PATH)
    data["experiments"][key] = rec
    data["meta"].setdefault("E027", {}).update(meta)
    tmp = RESULT_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                              default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def exp_key(cfg: E027Config) -> str:
    k = BASE_KEY
    if abs(cfg.alpha_low - ALPHA_LOW_DEFAULT) > 1e-12:
        k += f"_alow{cfg.alpha_low:g}".replace(".", "p")
    if cfg.use_c3:
        k += "_c3"
    return k


def run_e027(cfg: E027Config, smoke: bool = False, force: bool = False,
             rebuild_base: bool = False) -> Dict[str, object]:
    from src.stage3_batch2 import CLEAN, run_gate_a_only
    from src.stage4_experiments import e012_use_physics
    from src.validate import run_dual_gate_experiment

    st = run_selftest("cpu")
    key = exp_key(cfg)
    if not smoke and not force and key in _load_json(RESULT_JSON_PATH)["experiments"]:
        print(f"[skip] {key} already in {RESULT_JSON_PATH} (use --force to re-run)", flush=True)
        return {"skipped": key}

    feat_mod = _load_c3_features() if cfg.use_c3 else _load_c2_features()
    if smoke:
        cfg = replace(cfg, seeds=cfg.seeds[:1], max_epochs=SMOKE_EPOCHS)
    ctx = _build_context(cfg.seeds, feat_mod, rebuild_base)
    use_phys, why = e012_use_physics(smoke=smoke)
    fp = make_fp_e027(ctx, use_phys, cfg, feat_mod)
    desc = (f"24h joint 3-group Transformer (3L Pre-LN d{D_MODEL} h{N_HEAD} ff{FF_DIM} + dw-conv k3 "
            f"skip + group-query cross head) Smooth-FICR full-support alpha_low={cfg.alpha_low} "
            f"lam={cfg.lam} on {feat_mod.source}")
    t0 = time.perf_counter()
    if smoke:
        ga = run_gate_a_only(ctx.bctx.base, ctx.bctx.outage_flags, fp,
                             f"{key} [SMOKE seed {cfg.seeds[0]}, {SMOKE_EPOCHS} ep]")
        print(f"[SMOKE done] {key} in {time.perf_counter() - t0:.1f}s | Gate A Full="
              f"{ga['full']['overall']['score']:.4f} Clean={ga[CLEAN]['overall']['score']:.4f} "
              f"(checkpoint untouched)", flush=True)
        return {"smoke": True, "key": key}

    print(f"\n[start] {key}: {desc} | seeds={list(cfg.seeds)}", flush=True)
    res = run_dual_gate_experiment(ctx.bctx.base, ctx.bctx.outage_flags, fp, f"{key}: {desc}")
    elapsed = time.perf_counter() - t0
    OOFS_DIR.mkdir(parents=True, exist_ok=True)
    hold = OOFS_DIR / f"oof_{key}_holdout.parquet"
    cvp = OOFS_DIR / f"oof_{key}_cv.parquet"
    res["holdout_pred"].to_parquet(hold, index=False)
    res["cv_oof"].to_parquet(cvp, index=False)
    folds = ctx.diag.get("e027", [])
    rec = {
        "gate_a": res["gate_a"],
        "gate_b": res["gate_b"],
        "run_info": {
            "desc": desc, "use_physics": use_phys, "e012_feature_source": why,
            "features": feat_mod.source, "extra_cols": feat_mod.cols,
            "config": {"seeds": list(cfg.seeds), "max_epochs": cfg.max_epochs,
                       "alpha_low": cfg.alpha_low, "lam": cfg.lam, "s_schedule": list(S_SCHEDULE),
                       "d_model": D_MODEL, "n_head": N_HEAD, "ff_dim": FF_DIM,
                       "n_layers": N_LAYERS, "enc_dropout": ENC_DROPOUT,
                       "emb_dropout": EMB_DROPOUT, "lr": LR, "weight_decay": WEIGHT_DECAY,
                       "grad_clip": GRAD_CLIP, "batch_days": BATCH_DAYS,
                       "inner_val_days": INNER_VAL_DAYS, "purge_h": PURGE_H},
            "best_epoch_per_fold": [f["best_epoch"] for f in folds],
            "folds": folds,
            "oof_paths": [str(hold), str(cvp)],
            "elapsed_sec": round(elapsed, 1),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    _save_result(key, rec, {"module": "src/cycle4_transformer.py",
                            "spec": "cycle4_design_spec.md §1 E027", "selftest": st,
                            "last_key": key})
    print(f"[done] {key} in {elapsed:.1f}s | Gate A Full={res['gate_a']['full']['overall']['score']:.4f} "
          f"Clean={res['gate_a'][CLEAN]['overall']['score']:.4f} | Gate B Full="
          f"{res['gate_b']['full']['overall']['score']:.4f} Clean={res['gate_b'][CLEAN]['overall']['score']:.4f}",
          flush=True)
    return rec


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=str, default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS_DEFAULT)
    ap.add_argument("--alpha-low", type=float, default=ALPHA_LOW_DEFAULT)
    ap.add_argument("--lam", type=float, default=LAMBDA_DEFAULT)
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto")
    ap.add_argument("--use-c3-features", action="store_true")
    ap.add_argument("--rebuild-base", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        run_selftest("cpu")
        return
    seeds = tuple(int(s) for s in a.seeds.split(",") if s.strip())
    cfg = E027Config(seeds=seeds, max_epochs=a.max_epochs, alpha_low=a.alpha_low, lam=a.lam,
                     device=a.device, use_c3=a.use_c3_features)
    run_e027(cfg, smoke=a.smoke, force=a.force, rebuild_base=a.rebuild_base)


if __name__ == "__main__":
    main()
