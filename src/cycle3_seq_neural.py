"""Cycle 3 E025: 24h Joint-Sequence Neural Net (Multi-scale 1D-CNN + BiGRU + 3-Group Smooth-FICR).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Spec: runs/cycle3/reports/cycle3_design_spec.md  §1 C3-D2 (65.9% of high-error days are
       +-1~3h phase errors; 3-group simultaneous residual correlation r=0.80), §2 E025.
 Reference: E020 (Tabular ResNet, row-wise) / E021 super-ensemble (0.6667 / 0.6589).
 Single change (D009): row-wise stage-2 -> ONE joint day-sequence network that sees all
       24 leads (12..35h) x 3 groups of the same forecast run (issue_dtm) at once and
       predicts the 3 capacity-normalised E-res residuals r[d,t,g] = (y - base_kwh) / C_g.

 [0] Context  stage4._build_stage4_context (stage3 base + F1/F2 + issue_dtm/F4/F6)
              + cycle2_features F5 stateless (E017_ADOPTED_COLS, base_feats extended)
              [--use-c3-features] + src.cycle3_stage1_features (F5/F7 + Stage-1 v2; contract
              in _load_c3_features docstring).
 [1] Fold     (inside run_dual_gate_experiment; val_df has NO target)
              a. F5 PCA fold transformer fit(train_df) -> assert_disjoint(val_df) -> transform
              b. stage4._eres_prepare(EresSpec(use_physics, add_f346=True)) -> tr_all / va with
                 nested-OOF v_hat, sigma, base_kwh (D022). (c3: Stage-1 v2 prepare if provided)
              c. Training rows = tr_all (FULL support, NOT D028-truncated):
                   valid  = finite y  & not D024/D025 outage
                   eval   = valid & y >= 0.10 C   -> official wN + wF (compute_omegas, x w_g)
                   low    = valid & y <  0.10 C   -> alpha_low * wN_g,  wF = 0   (--alpha-low)
                   (alpha_low = 0 reproduces D028 truncation exactly)
 [2] Preprocess (fit on OUTER train fold rows only; val transform only)
              cycle2_neural.NeuralTabularPreprocessor: D015 GFS cloud /100 -> [0,1], train
              medians, missing indicators, QuantileTransformer(normal, n_q=1000) clip [-5,5].
 [3] Day-sequence assembly  (assemble_joint_days)
              day d = unique issue_dtm, t = lead - 12 in [0, 24), g in {G1, G2, G3}
              X[d, t, :] = concat_g [ QT-features_g, present_g, base_kwh_g / C_g ]
                           + [ lead/35, sin, cos(2 pi lead/24) ]           (missing rows -> 0)
              Y / B / C / wN / wF / valid_mask  : (N_days, 24, 3)
              2022 G3 has NaN labels -> valid_mask = 0 -> G1/G2-only loss on 2022 days.
 [4] JointSeqConvBiGRU
              Linear(D_in,192) -> LayerNorm -> GELU
              -> MultiScaleConv: Conv1d k=3/5/7 (same pad) -> GELU -> concat -> Linear(576,192) + skip
              -> 2-layer BiGRU(hidden 128, bidirectional -> 256, dropout 0.15) + Linear(192,256) skip
              -> LayerNorm(256) -> GELU -> Linear(256, 3)  (zero-init: r_hat = 0 at start)
 [5] Loss     smooth_ficr_torch_loss(base + C*r_hat, y, C, wN, wF, lam=0.5, s) * valid_mask,
              summed / n_valid; s annealed 0.02 -> 0.01 -> 0.005 over epoch thirds.
              AdamW(lr 1e-3, wd 1e-4), OneCycleLR, batch 32 days, grad-clip 1.0.
 [6] Epoch selection (zero leakage): inside the OUTER train fold, inner val = days with
              issue_dtm >= last_issue - 59 d (~2 months); inner train = rows with forecast time
              < first inner-val forecast - 48 h (purge). Fresh preprocessor fit on inner train.
              Official mean group Score every 5 epochs (and last) on valid inner-val rows
              -> best_epoch (>= min_epoch). Then refit on the FULL outer train fold for fixed
              best_epoch with every seed (42, 2024, 2026) and average.
 [7] Outputs  runs/cycle3/metrics/cycle3_experiments.json (atomic merge-write; finished key
              skipped unless --force); runs/cycle3/oofs/oof_{key}_{holdout,cv}.parquet.

 Leakage boundary
   - SCADA never becomes an input (inherited from _eres_prepare: fold statistics / stage-1
     target only, train timestamps). All fitted state (PCA, physics, stage-1, QT, medians,
     omegas, best_epoch) uses outer-train rows only. Val sequences are built from val_df rows
     only (partial boundary days are zero-padded, never filled from train rows).
   - Sequences never cross a forecast run: one day = one issue_dtm (D004 availability).

 Applied decisions: D001 D002 D004 D008 D009 D014 D015 D018 D019 D020 D022 D024 D025 D028(soft)
                    D030

 Run:
   python -m src.cycle3_seq_neural --selftest
   python -m src.cycle3_seq_neural --smoke                    # Gate A, seed 42, 6 epochs, no ckpt
   python -m src.cycle3_seq_neural --seeds 42,2024,2026 --max-epochs 40 --alpha-low 0.25 --force
   python -m src.cycle3_seq_neural --use-c3-features ...      # E025_seq_bigru_c3
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import CAPACITY_KWH, EVAL_MIN_RATIO, ROOT_DIR, TARGET_COLS
from src.cycle2_neural import NeuralTabularPreprocessor
from src.metrics import evaluate_group
from src.smooth_ficr import LAMBDA_DEFAULT, S_SCHEDULE, compute_omegas, smooth_ficr_torch_loss, temperature

# ---------------------------------------------------------------------------
# 0. Constants / paths (Cycle 3 outputs only under runs/cycle3)
# ---------------------------------------------------------------------------

CYCLE3_DIR = ROOT_DIR / "runs" / "cycle3"
METRICS_DIR = CYCLE3_DIR / "metrics"
OOFS_DIR = CYCLE3_DIR / "oofs"
RESULT_JSON_PATH = METRICS_DIR / "cycle3_experiments.json"
BASE_KEY = "E025_seq_bigru"

T_LEN = 24
LEAD_MIN = 12
N_GROUPS = len(TARGET_COLS)
GROUP_TO_IDX = {g: i for i, g in enumerate(TARGET_COLS)}
CAP_VEC = np.array([CAPACITY_KWH[g] for g in TARGET_COLS], dtype=np.float64)
ISSUE_COL = "issue_dtm"

D_MODEL = 192
GRU_HIDDEN = 128
DROPOUT = 0.15
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_DAYS = 32
EVAL_EVERY = 5
INNER_VAL_DAYS = 59          # issue days >= last_issue - 59d  (~2 months)
PURGE_H = 48
MIN_EPOCH = 10
ALPHA_LOW_DEFAULT = 0.25
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)
SMOKE_EPOCHS = 6
_FORBIDDEN = {"target_kwh", "capacity_factor"}


# ---------------------------------------------------------------------------
# 1. Day-sequence assembly (N_days, 24, 3)
# ---------------------------------------------------------------------------

@dataclass
class JointDays:
    X: np.ndarray            # (N, 24, D_in) float32
    B: np.ndarray            # (N, 24, 3) base_kwh (0 where absent)
    Y: np.ndarray            # (N, 24, 3) target (0 where invalid)
    WN: np.ndarray           # (N, 24, 3)
    WF: np.ndarray           # (N, 24, 3)
    M: np.ndarray            # (N, 24, 3) valid loss mask (1/0)
    present: np.ndarray      # (N, 24, 3) row exists
    issues: np.ndarray       # (N,) issue_dtm datetime64
    row_d: np.ndarray        # (n_rows,) day index per input row
    row_t: np.ndarray        # (n_rows,) lead slot per input row
    row_g: np.ndarray        # (n_rows,) group slot per input row


def _row_slots(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dt = pd.to_datetime(df["forecast_kst_dtm"]).to_numpy().astype("datetime64[ns]")
    iss = pd.to_datetime(df[ISSUE_COL]).to_numpy().astype("datetime64[ns]")
    lead = (dt - iss) / np.timedelta64(1, "h")
    assert np.all(np.mod(lead, 1.0) == 0), "non-integer lead"
    lead = lead.astype(np.int64)
    assert ((lead >= LEAD_MIN) & (lead < LEAD_MIN + T_LEN)).all(), "lead outside [12, 35] h"
    g = df["group_id"].map(GROUP_TO_IDX)
    assert g.notna().all(), "unknown group_id"
    uniq, d = np.unique(iss, return_inverse=True)
    return uniq, d.astype(np.int64), (lead - LEAD_MIN).astype(np.int64), g.to_numpy(dtype=np.int64)


def assemble_joint_days(df: pd.DataFrame, x_rows: np.ndarray,
                        y: Optional[np.ndarray] = None,
                        wN: Optional[np.ndarray] = None, wF: Optional[np.ndarray] = None,
                        valid: Optional[np.ndarray] = None) -> JointDays:
    """Scatter row-level arrays into (N_days, 24, 3[, D]) joint tensors (one day = one issue run)."""
    n = len(df)
    assert x_rows.shape[0] == n
    issues, d, t, g = _row_slots(df)
    key = (d * T_LEN + t) * N_GROUPS + g
    assert len(np.unique(key)) == n, "duplicate (issue, lead, group) rows"
    N = len(issues)
    D_row = x_rows.shape[1]
    base = df["base_kwh"].to_numpy(dtype=np.float64)
    assert np.isfinite(base).all(), "non-finite base_kwh"

    feat = np.zeros((N, T_LEN, N_GROUPS, D_row + 2), dtype=np.float32)
    feat[d, t, g, :D_row] = x_rows
    feat[d, t, g, D_row] = 1.0                                   # present flag
    feat[d, t, g, D_row + 1] = (base / CAP_VEC[g]).astype(np.float32)
    lead = np.arange(T_LEN, dtype=np.float64) + LEAD_MIN
    pos = np.stack([lead / 35.0, np.sin(2 * np.pi * lead / 24.0), np.cos(2 * np.pi * lead / 24.0)], 1)
    X = np.concatenate([feat.reshape(N, T_LEN, -1),
                        np.broadcast_to(pos.astype(np.float32), (N, T_LEN, 3))], axis=2)

    def _scatter(v: Optional[np.ndarray], dtype=np.float32) -> np.ndarray:
        out = np.zeros((N, T_LEN, N_GROUPS), dtype=dtype)
        if v is not None:
            out[d, t, g] = v
        return out

    present = _scatter(np.ones(n))
    B = _scatter(base, np.float64)
    if valid is None:
        valid = np.zeros(n, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    yv = np.where(valid, np.nan_to_num(y if y is not None else np.zeros(n), nan=0.0), 0.0)
    Y = _scatter(yv, np.float64)
    M = _scatter(valid.astype(np.float32))
    WN = _scatter(np.where(valid, wN if wN is not None else 0.0, 0.0))
    WF = _scatter(np.where(valid, wF if wF is not None else 0.0, 0.0))
    return JointDays(X=np.ascontiguousarray(X, dtype=np.float32), B=B, Y=Y, WN=WN, WF=WF, M=M,
                     present=present, issues=issues, row_d=d, row_t=t, row_g=g)


def full_support_omegas(y: np.ndarray, gid: np.ndarray, valid: np.ndarray,
                        alpha_low: float) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """eval rows (y>=0.1C): official compute_omegas x w_g; low rows: alpha_low*wN_g, wF=0."""
    from src.stage3_batch2 import _group_weights
    y = np.asarray(y, dtype=np.float64)
    cap = pd.Series(gid).map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    ev = valid & np.isfinite(y) & (np.nan_to_num(y, nan=-1.0) >= EVAL_MIN_RATIO * cap)
    low = valid & np.isfinite(y) & ~ev
    wN = np.zeros(len(y))
    wF = np.zeros(len(y))
    gid_ev = gid[ev]
    wn_e, wf_e = compute_omegas(y[ev], gid_ev, _group_weights(gid_ev))
    wN[ev], wF[ev] = wn_e, wf_e
    per_g = {}
    for g in np.unique(gid_ev):
        wg = float(np.mean(wn_e[gid_ev == g]))
        per_g[str(g)] = wg
        wN[low & (gid == g)] = alpha_low * wg
    return wN, wF, {"n_eval": int(ev.sum()), "n_low": int(low.sum()), "wN_g": per_g,
                    "alpha_low": float(alpha_low)}


# ---------------------------------------------------------------------------
# 2. Model
# ---------------------------------------------------------------------------

class MultiScaleConv(nn.Module):
    def __init__(self, dim: int = D_MODEL, kernels: Sequence[int] = (3, 5, 7)) -> None:
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(dim, dim, k, padding=k // 2) for k in kernels])
        self.act = nn.GELU()
        self.mix = nn.Linear(dim * len(kernels), dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:          # h: (B, T, dim)
        z = h.transpose(1, 2)
        z = torch.cat([self.act(c(z)) for c in self.convs], dim=1).transpose(1, 2)
        return h + self.mix(z)


class JointSeqConvBiGRU(nn.Module):
    """(B, 24, D_in) -> (B, 24, 3) capacity-normalised residuals for the 3 groups."""

    def __init__(self, d_in: int, dim: int = D_MODEL, hidden: int = GRU_HIDDEN,
                 dropout: float = DROPOUT, n_out: int = N_GROUPS) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_in, dim), nn.LayerNorm(dim), nn.GELU())
        self.conv = MultiScaleConv(dim)
        self.gru = nn.GRU(dim, hidden, num_layers=2, batch_first=True, bidirectional=True,
                          dropout=dropout)
        self.skip = nn.Linear(dim, 2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.LayerNorm(2 * hidden), nn.GELU(), nn.Linear(2 * hidden, n_out))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(self.in_proj(x))
        g, _ = self.gru(h)
        return self.head(self.drop(g) + self.skip(h))


# ---------------------------------------------------------------------------
# 3. Training / prediction
# ---------------------------------------------------------------------------

def _device(pref: str = "auto") -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_sficr_loss(r_hat: torch.Tensor, B: torch.Tensor, Y: torch.Tensor, C: torch.Tensor,
                      WN: torch.Tensor, WF: torch.Tensor, M: torch.Tensor, lam: float,
                      s: float) -> torch.Tensor:
    """Smooth-FICR over valid (d,t,g) cells only; mean over valid cells of the batch."""
    p = B + C * r_hat
    L = smooth_ficr_torch_loss(p, Y, C, omega_n=WN, omega_f=WF, lam=lam, s=s, reduction="none")
    return (L * M).sum() / M.sum().clamp_min(1.0)


def train_joint(days: JointDays, epochs: int, seed: int, lam: float = LAMBDA_DEFAULT,
                batch_size: int = BATCH_DAYS, lr: float = LR, device: str = "auto",
                eval_cb: Optional[Callable[[nn.Module, torch.device], float]] = None,
                eval_every: int = EVAL_EVERY) -> Tuple[nn.Module, Dict[int, float]]:
    _set_seed(seed)
    dev = _device(device)
    model = JointSeqConvBiGRU(days.X.shape[2]).to(dev)
    tens = {k: torch.from_numpy(np.ascontiguousarray(getattr(days, k), dtype=np.float32)).to(dev)
            for k in ("X", "B", "Y", "WN", "WF", "M")}
    C = torch.from_numpy(CAP_VEC.astype(np.float32)).to(dev).view(1, 1, N_GROUPS)
    # train only on days with >= 1 valid cell
    day_ok = np.where(days.M.reshape(len(days.M), -1).sum(1) > 0)[0]
    n = len(day_ok)
    assert n > 0, "no trainable days"
    steps = max(1, (n + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=max(1, epochs),
                                                steps_per_epoch=steps, pct_start=0.2)
    rng = np.random.default_rng(seed)
    hist: Dict[int, float] = {}
    for ep in range(epochs):
        model.train()
        s_ep = temperature(ep, epochs, S_SCHEDULE)
        perm = day_ok[rng.permutation(n)]
        for st in range(0, n, batch_size):
            idx = torch.from_numpy(perm[st:st + batch_size]).to(dev)
            opt.zero_grad(set_to_none=True)
            r = model(tens["X"][idx])
            loss = masked_sficr_loss(r, tens["B"][idx], tens["Y"][idx], C, tens["WN"][idx],
                                     tens["WF"][idx], tens["M"][idx], lam, s_ep)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if eval_cb is not None and ((ep + 1) % eval_every == 0 or (ep + 1) == epochs):
            hist[ep + 1] = float(eval_cb(model, dev))
    return model, hist


@torch.no_grad()
def predict_rows(model: nn.Module, days: JointDays, dev: torch.device,
                 batch_size: int = 256) -> np.ndarray:
    """Row-aligned kWh prediction (base + C * r_hat), clipped to [0, C]."""
    model.eval()
    R = np.empty((len(days.X), T_LEN, N_GROUPS), dtype=np.float64)
    for st in range(0, len(days.X), batch_size):
        xb = torch.from_numpy(days.X[st:st + batch_size]).to(dev)
        R[st:st + batch_size] = model(xb).cpu().numpy().astype(np.float64)
    d, t, g = days.row_d, days.row_t, days.row_g
    pred = days.B[d, t, g] + CAP_VEC[g] * R[d, t, g]
    return np.clip(pred, 0.0, CAP_VEC[g])


def _official_mean_score(gid: np.ndarray, y: np.ndarray, pred: np.ndarray) -> float:
    s = [evaluate_group(y[gid == g], pred[gid == g], CAPACITY_KWH[g])["score"]
         for g in TARGET_COLS if (gid == g).any()]
    return float(np.mean(s))


# ---------------------------------------------------------------------------
# 4. Fold pipeline
# ---------------------------------------------------------------------------

def _row_arrays(df: pd.DataFrame, outage_flags: pd.DataFrame, alpha_low: float):
    from src.stage3_batch2 import _outage_mask
    y = df["target_kwh"].to_numpy(dtype=np.float64)
    gid = df["group_id"].to_numpy()
    valid = np.isfinite(y) & ~_outage_mask(df, outage_flags)
    wN, wF, info = full_support_omegas(y, gid, valid, alpha_low)
    return y, gid, valid, wN, wF, info


def _build_days(prep: NeuralTabularPreprocessor, df: pd.DataFrame, outage_flags: pd.DataFrame,
                alpha_low: float, with_target: bool) -> Tuple[JointDays, Dict[str, object]]:
    x, _ = prep.transform(df)
    if not with_target:
        return assemble_joint_days(df, x), {}
    y, gid, valid, wN, wF, info = _row_arrays(df, outage_flags, alpha_low)
    return assemble_joint_days(df, x, y, wN, wF, valid), info


def select_best_epoch(tr_all: pd.DataFrame, feats: Sequence[str], outage_flags: pd.DataFrame,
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
        p = predict_rows(m, d_va, dev)
        return _official_mean_score(gid_va[valid_va], y_va[valid_va], p[valid_va])

    _, hist = train_joint(d_tr, max_epochs, seed, lam=lam, device=device, eval_cb=_cb)
    ok = {e: s for e, s in hist.items() if e >= min_ep}
    best = max(ok, key=lambda e: (ok[e], -e)) if ok else max_epochs
    return int(best), hist, info


@dataclass(frozen=True)
class E025Config:
    seeds: Tuple[int, ...] = DEFAULT_SEEDS
    max_epochs: int = 40
    alpha_low: float = ALPHA_LOW_DEFAULT
    lam: float = LAMBDA_DEFAULT
    device: str = "auto"
    use_c3: bool = False


def make_fp_e025(ctx, use_physics: bool, cfg: E025Config, feat_mod) -> Callable:
    from src.stage3_batch2 import _finalize
    from src.stage4_experiments import EresSpec, _eres_prepare
    spec = EresSpec(use_physics=use_physics, add_f346=True, backend="lgb")
    fold_diag = ctx.diag.setdefault("e025", [])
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

        best_ep, hist, inner = select_best_epoch(tr_all, feats, b.outage_flags, cfg.max_epochs,
                                                 cfg.seeds[0], cfg.lam, cfg.alpha_low, cfg.device)
        prep = NeuralTabularPreprocessor(feats).fit(tr_all)
        d_tr, w_info = _build_days(prep, tr_all, b.outage_flags, cfg.alpha_low, with_target=True)
        d_va, _ = _build_days(prep, va, b.outage_flags, cfg.alpha_low, with_target=False)
        preds = []
        for seed in cfg.seeds:
            m, _ = train_joint(d_tr, best_ep, seed, lam=cfg.lam, device=cfg.device)
            preds.append(predict_rows(m, d_va, next(m.parameters()).device))
        out = _finalize(np.mean(preds, axis=0), va)
        rec = {"n_val": int(len(out)), "n_days_tr": int(len(d_tr.X)), "n_days_va": int(len(d_va.X)),
               "d_in": int(d_tr.X.shape[2]), "best_epoch": best_ep,
               "inner_hist": {str(k): round(v, 5) for k, v in hist.items()}, "inner": inner,
               "weights": w_info, "sec": round(time.perf_counter() - t0, 1)}
        fold_diag.append(rec)
        print(f"[E025] fold#{len(fold_diag)} days tr={rec['n_days_tr']} va={rec['n_days_va']} "
              f"D_in={rec['d_in']} best_ep={best_ep} inner={rec['inner_hist']} "
              f"({rec['sec']}s)", flush=True)
        return out

    return fit_predict


# ---------------------------------------------------------------------------
# 5. Feature modules (cycle2 F5 default / optional cycle3 F5+F7+Stage-1 v2)
# ---------------------------------------------------------------------------

@dataclass
class FeatMod:
    cols: List[str]
    stateless: Optional[Callable[[pd.DataFrame], pd.DataFrame]]
    fold_cls: Optional[type]
    prepare: Optional[Callable]
    source: str


def _load_c2_features() -> FeatMod:
    import src.cycle2_features as m
    return FeatMod(cols=list(dict.fromkeys(m.E017_ADOPTED_COLS)),
                   stateless=m.add_cycle2_stateless_features,
                   fold_cls=m.Cycle2FoldTransformer, prepare=None, source="src.cycle2_features (F5)")


def _load_c3_features() -> FeatMod:
    """src.cycle3_stage1_features contract (E022):
         C3_ADOPTED_COLS | ADOPTED_COLS : list[str]                         (required)
         add_cycle3_stateless_features(base) -> base (+F5/F7 forecast-only)  (optional)
         Cycle3FoldTransformer().fit(train_df)/.transform(df)/.assert_disjoint(val_df) (optional)
         eres_prepare_v2(ctx, train_df, val_df, spec) -> stage4.FoldData (Stage-1 v2)  (optional;
              falls back to stage4._eres_prepare)
    """
    try:
        import src.cycle3_stage1_features as m  # type: ignore
    except ModuleNotFoundError as e:
        raise RuntimeError("--use-c3-features needs src/cycle3_stage1_features.py (E022)") from e
    cols = getattr(m, "C3_ADOPTED_COLS", None) or getattr(m, "ADOPTED_COLS", None)
    if not cols:
        raise RuntimeError("src.cycle3_stage1_features must define C3_ADOPTED_COLS")
    cols = list(dict.fromkeys(cols))
    assert not (set(cols) & _FORBIDDEN), "C3 adopted columns include target columns"
    return FeatMod(cols=cols, stateless=getattr(m, "add_cycle3_stateless_features", None),
                   fold_cls=getattr(m, "Cycle3FoldTransformer", None),
                   prepare=getattr(m, "eres_prepare_v2", None),
                   source="src.cycle3_stage1_features (F5/F7 + Stage-1 v2)")


def _build_context(seeds: Sequence[int], feat_mod: FeatMod, rebuild_base: bool = False):
    from src.stage4_experiments import _build_stage4_context
    ctx = _build_stage4_context(seeds, rebuild_base)
    b = ctx.bctx
    if feat_mod.stateless is not None:
        n0 = len(b.base)
        b.base = feat_mod.stateless(b.base)
        assert len(b.base) == n0, "stateless features changed the row count"
    b.base_feats = list(b.base_feats) + [c for c in feat_mod.cols if c not in b.base_feats]
    print(f"[E025] +{len(feat_mod.cols)} cols from {feat_mod.source}", flush=True)
    return ctx


# ---------------------------------------------------------------------------
# 6. Selftest (synthetic, no data access)
# ---------------------------------------------------------------------------

def _synthetic_frame(n_days: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2022-12-10 13:00:00")
    for k in range(n_days):
        iss = start + pd.Timedelta(days=k)
        for lead in range(LEAD_MIN, LEAD_MIN + T_LEN):
            ft = iss + pd.Timedelta(hours=lead)
            for g in TARGET_COLS:
                rows.append((ft, g, iss))
    df = pd.DataFrame(rows, columns=["forecast_kst_dtm", "group_id", ISSUE_COL])
    n = len(df)
    cap = df["group_id"].map(CAPACITY_KWH).to_numpy()
    ws = rng.gamma(4.0, 2.0, size=n)
    df["f_ws"] = ws
    df["gfs_lowCloudLayer_0_lcc_near"] = rng.uniform(0, 100, size=n)
    df["f_miss"] = np.where(rng.uniform(size=n) < 0.1, np.nan, rng.normal(size=n))
    y = np.clip(cap * (1 - np.exp(-(ws / 9.0) ** 3)) + rng.normal(0, 800, n), 0, cap)
    df["target_kwh"] = y
    df["base_kwh"] = np.clip(y + rng.normal(0, 1500, n), 0, cap)
    # 2022: G3 labels all NaN
    is22 = (df["forecast_kst_dtm"] < pd.Timestamp("2023-01-01 01:00:00")) & (df["group_id"] == TARGET_COLS[2])
    df.loc[is22, "target_kwh"] = np.nan
    # drop one row -> padding
    df = df.drop(index=df.index[5]).reset_index(drop=True)
    return df


def run_selftest(device: str = "cpu") -> Dict[str, object]:
    t0 = time.perf_counter()
    df = _synthetic_frame()
    feats = ["f_ws", "gfs_lowCloudLayer_0_lcc_near", "f_miss"]
    prep = NeuralTabularPreprocessor(feats).fit(df)
    x, _ = prep.transform(df)
    assert np.isfinite(x).all() and x.shape[1] == 4, x.shape
    y = df["target_kwh"].to_numpy(dtype=np.float64)
    gid = df["group_id"].to_numpy()
    valid = np.isfinite(y)
    valid[7] = False                                              # emulate an outage row
    wN, wF, winfo = full_support_omegas(y, gid, valid, ALPHA_LOW_DEFAULT)
    days = assemble_joint_days(df, x, y, wN, wF, valid)

    # (i) assembly: shapes, padding, 2022 G3 mask, round-trip
    N = 40
    assert days.X.shape == (N, T_LEN, N_GROUPS * (x.shape[1] + 2) + 3), days.X.shape
    assert days.present.sum() == len(df) and days.present[0, 1, 2] == 0  # dropped row index 5
    is22 = days.issues < np.datetime64("2022-12-31T13:00:00")             # all leads in 2022 or 00:00
    g3_22 = days.M[days.issues < np.datetime64("2022-12-30T13:00:00"), :, 2]
    assert g3_22.sum() == 0, "2022 G3 must be masked"
    assert days.M[~is22][:, :, 2].sum() > 0, "2023 G3 must be trainable"
    assert days.M[days.row_d[7], days.row_t[7], days.row_g[7]] == 0, "outage row must be masked"
    assert np.allclose(days.B[days.row_d, days.row_t, days.row_g], df["base_kwh"].to_numpy())
    cap = df["group_id"].map(CAPACITY_KWH).to_numpy()
    low = valid & (y < EVAL_MIN_RATIO * cap)
    assert (wF[low] == 0).all() and (wN[low] > 0).all() and (wN[~valid] == 0).all()

    # (ii) forward/backward + masked loss consistency
    dev = _device(device)
    torch.manual_seed(0)
    model = JointSeqConvBiGRU(days.X.shape[2]).to(dev)
    nn.init.normal_(model.head[-1].weight, std=0.01)
    X = torch.from_numpy(days.X).to(dev)
    tt = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).to(dev)  # noqa: E731
    C = tt(CAP_VEC).view(1, 1, N_GROUPS)
    r = model(X)
    assert r.shape == (N, T_LEN, N_GROUPS)
    r.retain_grad()
    loss = masked_sficr_loss(r, tt(days.B), tt(days.Y), C, tt(days.WN), tt(days.WF), tt(days.M),
                             LAMBDA_DEFAULT, S_SCHEDULE[0])
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters()
                                        if p.grad is not None)
    gmask = r.grad.detach().cpu().numpy()
    assert np.all(gmask[days.M == 0] == 0), "masked cells must have zero gradient"
    # reference: flat smooth_ficr_torch_loss over valid rows only
    m = days.M == 1
    rr = r.detach().cpu().numpy()
    p_flat = torch.tensor(days.B[m] + np.broadcast_to(CAP_VEC, days.M.shape)[m] * rr[m])
    ref = smooth_ficr_torch_loss(p_flat, torch.tensor(days.Y[m]),
                                 torch.tensor(np.broadcast_to(CAP_VEC, days.M.shape)[m]),
                                 omega_n=torch.tensor(days.WN[m].astype(np.float64)),
                                 omega_f=torch.tensor(days.WF[m].astype(np.float64)),
                                 lam=LAMBDA_DEFAULT, s=S_SCHEDULE[0], reduction="mean")
    assert abs(float(ref) - float(loss)) < 1e-4 * max(1.0, abs(float(ref))), (float(ref), float(loss))
    # perturbing labels of masked cells must not change the loss
    Y2 = days.Y.copy()
    Y2[days.M == 0] = 1e4
    loss2 = masked_sficr_loss(r.detach(), tt(days.B), tt(Y2), C, tt(days.WN), tt(days.WF),
                              tt(days.M), LAMBDA_DEFAULT, S_SCHEDULE[0])
    assert abs(float(loss2) - float(loss)) < 1e-7

    # (iii) zero-init head -> prediction == clipped base
    m0 = JointSeqConvBiGRU(days.X.shape[2]).to(dev)
    p0 = predict_rows(m0, days, dev)
    assert np.allclose(p0, np.clip(df["base_kwh"].to_numpy(), 0, cap))

    # (iv) determinism (same seed -> identical predictions)
    m1, _ = train_joint(days, 3, seed=42, device=device, batch_size=8)
    m2, _ = train_joint(days, 3, seed=42, device=device, batch_size=8)
    p1 = predict_rows(m1, days, dev)
    p2 = predict_rows(m2, days, dev)
    det = float(np.max(np.abs(p1 - p2)))
    assert det == 0.0 or (dev.type == "cuda" and det < 1e-3), f"determinism failed: {det}"
    assert np.isfinite(p1).all() and np.max(np.abs(p1 - p0)) > 0, "training did not move predictions"

    dt = time.perf_counter() - t0
    print(f"[selftest] PASS in {dt:.2f}s | device={dev} | days={N} D_in={days.X.shape[2]} "
          f"| loss={float(loss):.5f} ref={float(ref):.5f} | det_diff={det:.1e} | "
          f"n_eval={winfo['n_eval']} n_low={winfo['n_low']}", flush=True)
    return {"device": str(dev), "det_diff": det, "loss": float(loss), "sec": round(dt, 2)}


# ---------------------------------------------------------------------------
# 7. Checkpoint / driver
# ---------------------------------------------------------------------------

def _load_json(path) -> Dict[str, object]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("meta", {})
        data.setdefault("experiments", {})
        return data
    return {"meta": {}, "experiments": {}}


def _save_result(key: str, rec: Dict[str, object], meta: Dict[str, object]) -> None:
    """Atomic merge-write: re-read the shared Cycle 3 JSON right before replacing it."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_json(RESULT_JSON_PATH)
    data["experiments"][key] = rec
    data["meta"].setdefault("E025", {}).update(meta)
    tmp = RESULT_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                              default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def exp_key(cfg: E025Config) -> str:
    k = BASE_KEY
    if abs(cfg.alpha_low - ALPHA_LOW_DEFAULT) > 1e-12:
        k += f"_alow{cfg.alpha_low:g}".replace(".", "p")
    if cfg.use_c3:
        k += "_c3"
    return k


def run_e025(cfg: E025Config, smoke: bool = False, force: bool = False,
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
        cfg = E025Config(seeds=cfg.seeds[:1], max_epochs=SMOKE_EPOCHS, alpha_low=cfg.alpha_low,
                         lam=cfg.lam, device=cfg.device, use_c3=cfg.use_c3)
    ctx = _build_context(cfg.seeds, feat_mod, rebuild_base)
    use_phys, why = e012_use_physics(smoke=smoke)
    fp = make_fp_e025(ctx, use_phys, cfg, feat_mod)
    desc = (f"24h joint 3-group seq (MS-Conv k3/5/7 + 2L BiGRU128) Smooth-FICR full-support "
            f"alpha_low={cfg.alpha_low} lam={cfg.lam} on {feat_mod.source}")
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
    folds = ctx.diag.get("e025", [])
    rec = {
        "gate_a": res["gate_a"],
        "gate_b": res["gate_b"],
        "run_info": {
            "desc": desc, "use_physics": use_phys, "e012_feature_source": why,
            "features": feat_mod.source, "extra_cols": feat_mod.cols,
            "config": {"seeds": list(cfg.seeds), "max_epochs": cfg.max_epochs,
                       "alpha_low": cfg.alpha_low, "lam": cfg.lam, "s_schedule": list(S_SCHEDULE),
                       "d_model": D_MODEL, "gru_hidden": GRU_HIDDEN, "dropout": DROPOUT,
                       "lr": LR, "batch_days": BATCH_DAYS, "inner_val_days": INNER_VAL_DAYS,
                       "purge_h": PURGE_H},
            "best_epoch_per_fold": [f["best_epoch"] for f in folds],
            "folds": folds,
            "oof_paths": [str(hold), str(cvp)],
            "elapsed_sec": round(elapsed, 1),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    _save_result(key, rec, {"module": "src/cycle3_seq_neural.py", "spec": "cycle3_design_spec.md §2 E025",
                            "selftest": st, "last_key": key})
    print(f"[done] {key} in {elapsed:.1f}s | Gate A Full={res['gate_a']['full']['overall']['score']:.4f} "
          f"Clean={res['gate_a'][CLEAN]['overall']['score']:.4f} | Gate B Full="
          f"{res['gate_b']['full']['overall']['score']:.4f} Clean={res['gate_b'][CLEAN]['overall']['score']:.4f}",
          flush=True)
    return rec


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=str, default="42,2024,2026")
    ap.add_argument("--max-epochs", type=int, default=40)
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
    cfg = E025Config(seeds=seeds, max_epochs=a.max_epochs, alpha_low=a.alpha_low, lam=a.lam,
                     device=a.device, use_c3=a.use_c3_features)
    run_e025(cfg, smoke=a.smoke, force=a.force, rebuild_base=a.rebuild_base)


if __name__ == "__main__":
    main()
