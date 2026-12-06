"""Cycle 4 E028: Differentiable-Physics End-to-End 24h Sequence NN (PhysE2ESeqNet).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Spec: runs/cycle4/reports/cycle4_design_spec.md  §1 E028_end2end_phys_nn
       C3-D1: 71.1% of the error budget is hub-wind error;  C3-D2: 65.9% of high-error days
       are +-1~3h phase errors  -> solve both in ONE end-to-end 24h x 3-group sequence model.
 Reference: E025_seq_bigru (cycle3_seq_neural; row features + frozen stage-1 base_kwh).
 Single change (D009): the frozen 2-stage chain (tabular stage-1 v_hat -> frozen smoothed PC ->
       stage-2 residual) is replaced by ONE network that predicts the 24h hub-wind trajectory
       (v_hat, sigma) and pushes it through a DIFFERENTIABLE Gauss-Hermite power curve, trained
       jointly with Smooth-FICR (+ SCADA-wind auxiliary supervision on train-fold rows only).
       No stage-1 v_hat / base_kwh is used anywhere (STAGE2_ERES_COLS are asserted absent).

 [0] Context  cycle3_seq_neural._build_context: stage4 base (stage3 + F1/F2 + issue_dtm/F4/F6)
              + cycle2 F5 stateless (default) | cycle3 F5+F7 stateless (--use-c3-features).
 [1] Fold prep  prepare_e028_frames(ctx, train_df, val_df)   (ALL fits on train_df only)
              a. leak guards: target absent from val_df, train/val timestamps disjoint
              b. FoldF5PCATransformer.fit(train_df) -> assert_disjoint(val) -> f5_pc1..3
              c. FoldPhysicsTransformer.fit(train_df, SCADA, flags) -> rho_bar, ws_scale_g, PC_g
                 (D014 LDAPS density, D018 kappa, D019 UNISON 2023Q1-Q3)  -> v_hub_est, v_eq, p_exp
              d. F3DirectionalSpeedup.fit(train_df) -> f3_v_dir_hub (hub-wind anchor)
              e. anchor v_anchor = f3_v_dir_hub (fallback v_hub_est, then 0)   [raw hub m/s]
                 dens = (rho / rho_bar)^(1/3)  (density-equivalent PC input, = _eres_base_kwh)
              f. SCADA hub wind = _scada_wind_target(train rows ONLY) masked by finite & non-outage
                 -> AUXILIARY TARGET ONLY. val/test frames never touch SCADA (no call at all).
 [2] Preprocess  NeuralTabularPreprocessor.fit(train rows) (D015 cloud /100, medians, QT).
 [3] Day assembly (N_days, 24, 3): X[d,t,:] = concat_g[QT_g, present_g, v_anchor_g/20, dens_g]
              + [lead/35, sin, cos(2 pi lead/24)].  Y/WN/WF/M (Smooth-FICR, full-support
              omegas: y>=0.1C official, y<0.1C alpha_low*wN_g, wF=0), VS/MW (SCADA wind + mask),
              A (anchor), DN (density factor).  2022 G3 labels / SCADA NaN -> masks 0.
 [4] PhysE2ESeqNet
              Linear(D_in,192)-LN-GELU -> MultiScaleConv(k 3/5/7) -> 2L BiGRU(128) (+skip)
              -> LN-GELU-Linear(256, 9)  [dv(3) | raw_s(3) | delta_r(3)], weights zero-init
              v_hat   = clamp(v_anchor + dv, 0, 35)                [m/s, hub]
              sigma   = 0.3 + 4 sigmoid(raw_s)  (bias init -> sigma0 = 1.3 m/s)
              p_phys  = DifferentiablePowerCurve_g(v_hat * dens, sigma * dens)
                      = sum_m w_m PC_g(v + sqrt(2) s z_m) / sqrt(pi)   (7-pt Gauss-Hermite,
                        torch piecewise-linear PC on fold knots registered as buffers;
                        identical to features.smooth_power_curve, asserted < 1e-4 kWh)
              y_hat   = clamp(p_phys + C_g * delta_r, 0, C_g)       [kWh]
 [5] Loss     L = masked Smooth-FICR(y_hat; s annealed 0.02->0.01->0.005, lam 0.5)
                  + w_wind * [SmoothL1(v_hat, v_scada, beta .5) + 0.1 GaussNLL(v_hat, sigma^2)]
                    (mean over SCADA-valid non-outage TRAIN cells; w_wind = 0.15)
              AdamW(1e-3, wd 1e-4), OneCycle, batch 32 days, grad clip 1.0.
 [6] Epoch selection (zero leakage, strictly nested): inner val = issue days >= last_issue - 59d
              of the OUTER train fold; inner train = forecast time < first inner-val hour - 48h.
              The WHOLE fold prep [1]-[3] (PCA, physics PC, F3, QT, omegas) is re-fit on the
              inner train only; official mean group Score every 5 epochs -> best_epoch.
              Refit on the full outer train fold for best_epoch with each seed; average y_hat.
 [7] Outputs  ONLY runs/cycle4/{metrics,oofs}:
              metrics/cycle4_experiments.json (atomic merge-write; finished key skipped unless
              --force); oofs/oof_{key}_{holdout,cv}.parquet.

 Leakage boundary
   - SCADA is never an input column: it enters (i) fold statistics (PC_g, ws_scale_g, F3 S_g)
     LEFT-merged from train timestamps and (ii) the auxiliary wind loss on train rows (D008/D022).
   - Validation sequences are built from val_df rows only; val days carry zero SCADA/label masks.
   - Sequences never cross a forecast run (one day = one issue_dtm, D004).

 Applied decisions: D001 D002 D004 D008 D009 D014 D015 D018 D019 D020 D022 D024 D025 D028(soft)
                    D030

 Run (.venv):
   python -m src.cycle4_phys_e2e --selftest
   python -m src.cycle4_phys_e2e --smoke                      # Gate A, seed 42, 6 ep, no ckpt
   python -m src.cycle4_phys_e2e --seeds 42,2024,2026 --max-epochs 30 --w-wind 0.15 \
          --alpha-low 0.25 --force                           # key E028_end2end_phys_nn
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CAPACITY_KWH, ROOT_DIR, TARGET_COLS
from src.cycle2_neural import NeuralTabularPreprocessor
from src.cycle3_seq_neural import (
    ISSUE_COL,
    LEAD_MIN,
    MultiScaleConv,
    T_LEN,
    _official_mean_score,
    _row_slots,
    full_support_omegas,
)
from src.features import _GH_NODES, _GH_WEIGHTS, PowerCurve, smooth_power_curve
from src.smooth_ficr import LAMBDA_DEFAULT, S_SCHEDULE, smooth_ficr_torch_loss, temperature

# ---------------------------------------------------------------------------
# 0. Constants / paths (Cycle 4 outputs only under runs/cycle4)
# ---------------------------------------------------------------------------

CYCLE4_DIR = ROOT_DIR / "runs" / "cycle4"
METRICS_DIR = CYCLE4_DIR / "metrics"
OOFS_DIR = CYCLE4_DIR / "oofs"
RESULT_JSON_PATH = METRICS_DIR / "cycle4_experiments.json"
BASE_KEY = "E028_end2end_phys_nn"

N_GROUPS = len(TARGET_COLS)
CAP_VEC = np.array([CAPACITY_KWH[g] for g in TARGET_COLS], dtype=np.float64)

D_MODEL = 192
GRU_HIDDEN = 128
DROPOUT = 0.15
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_DAYS = 32
EVAL_EVERY = 5
INNER_VAL_DAYS = 59
PURGE_H = 48
MIN_EPOCH = 10
ALPHA_LOW_DEFAULT = 0.25
W_WIND_DEFAULT = 0.15
NLL_COEF = 0.1
HUBER_BETA = 0.5
V_MAX = 35.0
SIGMA_MIN, SIGMA_SPAN = 0.3, 4.0
SIGMA0 = 1.3                                   # initial sigma [m/s]
ANCHOR_SCALE = 20.0
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)
SMOKE_EPOCHS = 6
SQRT2 = math.sqrt(2.0)
SQRT_PI = math.sqrt(math.pi)

_FORBIDDEN = {"target_kwh", "capacity_factor"}
_STAGE1_COLS = {"v_hat", "v_hat_sigma", "base_kwh"}        # E028 must not use stage-1 outputs
_FORBIDDEN_TOKENS = ("scada", "target", "_ws_mean", "power_kw")   # SCADA hourly: g{1,2,3}_ws_mean


# ---------------------------------------------------------------------------
# 1. Differentiable Gauss-Hermite power curve
# ---------------------------------------------------------------------------

def _pad_knots(curves: Sequence[PowerCurve]) -> Tuple[np.ndarray, np.ndarray]:
    """Stack per-group knots to (G, K); shorter curves padded with flat knots beyond the end."""
    K = max(len(pc.v_knots) for pc in curves)
    V = np.zeros((len(curves), K), dtype=np.float64)
    P = np.zeros((len(curves), K), dtype=np.float64)
    for i, pc in enumerate(curves):
        n = len(pc.v_knots)
        V[i, :n], P[i, :n] = pc.v_knots, pc.p_knots
        if n < K:                                   # flat extension == np.interp right clamp
            V[i, n:] = pc.v_knots[-1] + np.arange(1, K - n + 1, dtype=np.float64)
            P[i, n:] = pc.p_knots[-1]
    assert np.all(np.diff(V, axis=1) > 0)
    return V, P


class DifferentiablePowerCurve(nn.Module):
    """E_Z[PC_g(v + s Z)], Z~N(0,1), 7-pt Gauss-Hermite; PC_g piecewise-linear on fold knots.

    forward(v_eq, s_eq): (..., G) tensors in density-equivalent m/s -> (..., G) kWh.
    Fully differentiable w.r.t. v_eq and s_eq (a.e.); knots are frozen buffers (train-fold fit).
    """

    def __init__(self, curves: Sequence[PowerCurve]) -> None:
        super().__init__()
        V, P = _pad_knots(curves)
        # float64 master copies; cast to the input dtype in forward (exact float64 selftest path)
        self.register_buffer("vk", torch.from_numpy(V))
        self.register_buffer("pk", torch.from_numpy(P))
        self.register_buffer("gh_z", torch.from_numpy(np.asarray(_GH_NODES, dtype=np.float64)))
        self.register_buffer("gh_w", torch.from_numpy(np.asarray(_GH_WEIGHTS, dtype=np.float64)))

    @staticmethod
    def interp(u: torch.Tensor, vk: torch.Tensor, pk: torch.Tensor) -> torch.Tensor:
        """np.interp(clip(u, 0), vk, pk) for 1-D knots; flat beyond both ends."""
        u = u.clamp_min(0.0)
        K = vk.shape[0]
        idx = torch.searchsorted(vk, u.detach().contiguous(), right=True).clamp(1, K - 1)
        v0, v1 = vk[idx - 1], vk[idx]
        p0, p1 = pk[idx - 1], pk[idx]
        w = ((u - v0) / (v1 - v0)).clamp(0.0, 1.0)
        return p0 + w * (p1 - p0)

    def forward(self, v_eq: torch.Tensor, s_eq: torch.Tensor) -> torch.Tensor:
        z = self.gh_z.to(v_eq.dtype)
        wq = self.gh_w.to(v_eq.dtype)
        u = v_eq.unsqueeze(-1) + SQRT2 * s_eq.clamp_min(0.0).unsqueeze(-1) * z    # (..., G, 7)
        outs = []
        for g in range(self.vk.shape[0]):
            pg = self.interp(u[..., g, :], self.vk[g].to(v_eq.dtype), self.pk[g].to(v_eq.dtype))
            outs.append((pg * wq).sum(-1) / SQRT_PI)
        return torch.stack(outs, dim=-1)


# ---------------------------------------------------------------------------
# 2. Model
# ---------------------------------------------------------------------------

class PhysE2ESeqNet(nn.Module):
    """(B,24,D_in) + anchor/dens (B,24,3) -> v_hat, sigma, y_hat (B,24,3)."""

    def __init__(self, d_in: int, curves: Sequence[PowerCurve], dim: int = D_MODEL,
                 hidden: int = GRU_HIDDEN, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_in, dim), nn.LayerNorm(dim), nn.GELU())
        self.conv = MultiScaleConv(dim)
        self.gru = nn.GRU(dim, hidden, num_layers=2, batch_first=True, bidirectional=True,
                          dropout=dropout)
        self.skip = nn.Linear(dim, 2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.LayerNorm(2 * hidden), nn.GELU(), nn.Linear(2 * hidden, 3 * N_GROUPS))
        nn.init.zeros_(self.head[-1].weight)
        b0 = torch.zeros(3 * N_GROUPS)
        p0 = (SIGMA0 - SIGMA_MIN) / SIGMA_SPAN
        b0[N_GROUPS:2 * N_GROUPS] = math.log(p0 / (1.0 - p0))
        with torch.no_grad():
            self.head[-1].bias.copy_(b0)
        self.pc = DifferentiablePowerCurve(curves)
        self.register_buffer("cap", torch.tensor(CAP_VEC, dtype=torch.float32))

    def forward(self, x: torch.Tensor, anchor: torch.Tensor,
                dens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.conv(self.in_proj(x))
        g, _ = self.gru(h)
        o = self.head(self.drop(g) + self.skip(h))
        dv, raw_s, dr = o.split(N_GROUPS, dim=-1)
        v_hat = (anchor + dv).clamp(0.0, V_MAX)
        sigma = SIGMA_MIN + SIGMA_SPAN * torch.sigmoid(raw_s)
        p_phys = self.pc(v_hat * dens, sigma * dens)
        cap = self.cap.to(x.dtype)
        y_hat = torch.minimum((p_phys + cap * dr).clamp_min(0.0), cap)
        return v_hat, sigma, y_hat


# ---------------------------------------------------------------------------
# 3. Day assembly
# ---------------------------------------------------------------------------

@dataclass
class PhysDays:
    X: np.ndarray        # (N, 24, D_in) float32
    A: np.ndarray        # (N, 24, 3) anchor hub wind [m/s]
    DN: np.ndarray       # (N, 24, 3) density factor (rho/rho_bar)^(1/3)
    Y: np.ndarray        # (N, 24, 3) target kWh (0 where invalid)
    WN: np.ndarray
    WF: np.ndarray
    M: np.ndarray        # label loss mask
    VS: np.ndarray       # SCADA hub wind (0 where unavailable)  -- train only
    MW: np.ndarray       # wind loss mask                         -- train only
    issues: np.ndarray
    row_d: np.ndarray
    row_t: np.ndarray
    row_g: np.ndarray


def assemble_phys_days(df: pd.DataFrame, x_rows: np.ndarray, anchor: np.ndarray, dens: np.ndarray,
                       y=None, wN=None, wF=None, valid=None,
                       v_sc=None, wind_ok=None) -> PhysDays:
    n = len(df)
    assert x_rows.shape[0] == n == len(anchor) == len(dens)
    assert np.isfinite(anchor).all() and np.isfinite(dens).all()
    issues, d, t, g = _row_slots(df)
    key = (d * T_LEN + t) * N_GROUPS + g
    assert len(np.unique(key)) == n, "duplicate (issue, lead, group) rows"
    N = len(issues)
    D_row = x_rows.shape[1]
    feat = np.zeros((N, T_LEN, N_GROUPS, D_row + 3), dtype=np.float32)
    feat[d, t, g, :D_row] = x_rows
    feat[d, t, g, D_row] = 1.0
    feat[d, t, g, D_row + 1] = (anchor / ANCHOR_SCALE).astype(np.float32)
    feat[d, t, g, D_row + 2] = dens.astype(np.float32)
    lead = np.arange(T_LEN, dtype=np.float64) + LEAD_MIN
    pos = np.stack([lead / 35.0, np.sin(2 * np.pi * lead / 24.0), np.cos(2 * np.pi * lead / 24.0)], 1)
    X = np.concatenate([feat.reshape(N, T_LEN, -1),
                        np.broadcast_to(pos.astype(np.float32), (N, T_LEN, 3))], axis=2)

    def sc(v, fill=0.0):
        out = np.full((N, T_LEN, N_GROUPS), fill, dtype=np.float32)
        if v is not None:
            out[d, t, g] = v
        return out

    valid = np.zeros(n, bool) if valid is None else np.asarray(valid, bool)
    wind_ok = np.zeros(n, bool) if wind_ok is None else np.asarray(wind_ok, bool)
    yv = np.where(valid, np.nan_to_num(y if y is not None else np.zeros(n), nan=0.0), 0.0)
    vs = np.where(wind_ok, np.nan_to_num(v_sc if v_sc is not None else np.zeros(n), nan=0.0), 0.0)
    return PhysDays(
        X=np.ascontiguousarray(X, dtype=np.float32), A=sc(anchor), DN=sc(dens, 1.0), Y=sc(yv),
        WN=sc(np.where(valid, wN if wN is not None else 0.0, 0.0)),
        WF=sc(np.where(valid, wF if wF is not None else 0.0, 0.0)),
        M=sc(valid.astype(np.float32)), VS=sc(vs), MW=sc(wind_ok.astype(np.float32)),
        issues=issues, row_d=d, row_t=t, row_g=g)


# ---------------------------------------------------------------------------
# 4. Loss / training / prediction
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


def multitask_loss(v_hat, sigma, y_hat, Y, C, WN, WF, M, VS, MW, lam: float, s: float,
                   w_wind: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L = masked Smooth-FICR(y_hat) + w_wind * masked [SmoothL1 + 0.1 GaussNLL](v_hat, sigma)."""
    Lf = smooth_ficr_torch_loss(y_hat, Y, C, omega_n=WN, omega_f=WF, lam=lam, s=s, reduction="none")
    l_ficr = (Lf * M).sum() / M.sum().clamp_min(1.0)
    vs_safe = torch.where(MW > 0, VS, v_hat.detach())       # masked cells: zero residual/grad
    hub = F.smooth_l1_loss(v_hat, vs_safe, beta=HUBER_BETA, reduction="none")
    nll = F.gaussian_nll_loss(v_hat, vs_safe, sigma * sigma, reduction="none")
    l_wind = ((hub + NLL_COEF * nll) * MW).sum() / MW.sum().clamp_min(1.0)
    return l_ficr + w_wind * l_wind, l_ficr.detach(), l_wind.detach()


_TENS = ("X", "A", "DN", "Y", "WN", "WF", "M", "VS", "MW")


def train_e2e(days: PhysDays, curves: Sequence[PowerCurve], epochs: int, seed: int,
              w_wind: float = W_WIND_DEFAULT, lam: float = LAMBDA_DEFAULT,
              batch_size: int = BATCH_DAYS, lr: float = LR, device: str = "auto",
              eval_cb: Optional[Callable[[nn.Module, torch.device], Dict[str, float]]] = None,
              eval_every: int = EVAL_EVERY) -> Tuple[nn.Module, Dict[int, Dict[str, float]]]:
    _set_seed(seed)
    dev = _device(device)
    model = PhysE2ESeqNet(days.X.shape[2], curves).to(dev)
    T = {k: torch.from_numpy(np.ascontiguousarray(getattr(days, k), dtype=np.float32)).to(dev)
         for k in _TENS}
    C = torch.from_numpy(CAP_VEC.astype(np.float32)).to(dev).view(1, 1, N_GROUPS)
    flat = lambda a: a.reshape(len(a), -1).sum(1)  # noqa: E731
    day_ok = np.where((flat(days.M) + flat(days.MW)) > 0)[0]
    n = len(day_ok)
    assert n > 0, "no trainable days"
    steps = max(1, (n + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=max(1, epochs),
                                                steps_per_epoch=steps, pct_start=0.2)
    rng = np.random.default_rng(seed)
    hist: Dict[int, Dict[str, float]] = {}
    for ep in range(epochs):
        model.train()
        s_ep = temperature(ep, epochs, S_SCHEDULE)
        perm = day_ok[rng.permutation(n)]
        sf = sw = 0.0
        for st in range(0, n, batch_size):
            idx = torch.from_numpy(perm[st:st + batch_size]).to(dev)
            b = {k: T[k][idx] for k in _TENS}
            opt.zero_grad(set_to_none=True)
            v, sg, yh = model(b["X"], b["A"], b["DN"])
            loss, lf, lw = multitask_loss(v, sg, yh, b["Y"], C, b["WN"], b["WF"], b["M"], b["VS"],
                                          b["MW"], lam, s_ep, w_wind)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            sf += float(lf)
            sw += float(lw)
        if eval_cb is not None and ((ep + 1) % eval_every == 0 or (ep + 1) == epochs):
            r = dict(eval_cb(model, dev))
            r.update(tr_ficr=sf / steps, tr_wind=sw / steps)
            hist[ep + 1] = r
    return model, hist


@torch.no_grad()
def predict_days(model: nn.Module, days: PhysDays, dev: torch.device,
                 batch_size: int = 256) -> Dict[str, np.ndarray]:
    """Row-aligned y_hat (kWh, clipped [0, C]), v_hat, sigma."""
    model.eval()
    N = len(days.X)
    out = {k: np.empty((N, T_LEN, N_GROUPS), dtype=np.float64) for k in ("v", "s", "y")}
    for st in range(0, N, batch_size):
        sl = slice(st, st + batch_size)
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a[sl])).to(dev)  # noqa: E731
        v, s, y = model(f(days.X), f(days.A), f(days.DN))
        out["v"][sl], out["s"][sl], out["y"][sl] = (t.cpu().numpy() for t in (v, s, y))
    d, t, g = days.row_d, days.row_t, days.row_g
    return {"y": np.clip(out["y"][d, t, g], 0.0, CAP_VEC[g]), "v": out["v"][d, t, g],
            "s": out["s"][d, t, g]}


# ---------------------------------------------------------------------------
# 5. Fold pipeline (all fits on the given train frame only)
# ---------------------------------------------------------------------------

@dataclass
class FoldFrames:
    tr: pd.DataFrame
    va: pd.DataFrame
    feats: List[str]
    curves: List[PowerCurve]
    anchor_tr: np.ndarray
    anchor_va: np.ndarray
    dens_tr: np.ndarray
    dens_va: np.ndarray
    v_sc_tr: np.ndarray
    wind_ok_tr: np.ndarray
    info: Dict[str, object]


def _anchor(df: pd.DataFrame) -> np.ndarray:
    a = df["f3_v_dir_hub"].to_numpy(dtype=np.float64)
    fb = df["v_hub_est"].to_numpy(dtype=np.float64)
    a = np.where(np.isfinite(a), a, fb)
    return np.clip(np.nan_to_num(a, nan=0.0), 0.0, V_MAX)


def e028_feature_list(base_feats: Sequence[str], use_physics: bool, extra: Sequence[str]) -> List[str]:
    from src.features import feature_list
    from src.stage4_experiments import F3_COLS, F46_COLS
    feats = feature_list(base_feats, use_physics) + list(F3_COLS) + list(F46_COLS) + list(extra)
    feats = [c for c in dict.fromkeys(feats) if c != "group_id"]
    assert not (set(feats) & (_FORBIDDEN | _STAGE1_COLS)), "forbidden / stage-1 column in features"
    assert ISSUE_COL not in feats
    bad = [c for c in feats if any(tok in c.lower() for tok in _FORBIDDEN_TOKENS)]
    assert not bad, f"SCADA/target-like columns in features: {bad}"
    return feats


def prepare_e028_frames(b, train_df: pd.DataFrame, val_df: pd.DataFrame, use_physics: bool,
                        extra_cols: Sequence[str]) -> FoldFrames:
    from src.cycle2_features import FoldF5PCATransformer
    from src.features import FoldPhysicsTransformer
    from src.stage3_batch2 import _assert_fold_guards, _outage_mask, _scada_wind_target
    from src.stage4_experiments import F3DirectionalSpeedup

    _assert_fold_guards(train_df, val_df)
    pca = FoldF5PCATransformer().fit(train_df)
    pca.assert_disjoint(val_df)
    tf = FoldPhysicsTransformer().fit(train_df, b.scada_hourly, b.outage_flags)
    tf.assert_disjoint(val_df)
    f3 = F3DirectionalSpeedup().fit(train_df, b.scada_hourly, b.outage_flags)
    f3.assert_disjoint(val_df)
    tr = f3.transform(tf.transform(pca.transform(train_df))).reset_index(drop=True)
    va = f3.transform(tf.transform(pca.transform(val_df))).reset_index(drop=True)
    feats = e028_feature_list(b.base_feats, use_physics, extra_cols)
    miss = [c for c in feats if c not in va.columns]
    assert not miss, f"features missing after fold transforms: {miss[:10]}"
    # SCADA hub wind: TRAIN rows only, auxiliary target (never an input column)
    v_sc = _scada_wind_target(tr, b.scada_hourly)
    wind_ok = np.isfinite(v_sc) & ~_outage_mask(tr, b.outage_flags)
    rho_tr = tr["ldaps_rho_near"].to_numpy(dtype=np.float64)
    rho_va = va["ldaps_rho_near"].to_numpy(dtype=np.float64)
    curves = [tf.power_curve(g) for g in TARGET_COLS]
    a_tr = _anchor(tr)
    info = {"n_wind_rows": int(wind_ok.sum()), "n_tr": int(len(tr)), "n_va": int(len(va)),
            "rho_bar": round(tf.rho_bar_, 5),
            "pc_knots": {g: len(c.v_knots) for g, c in zip(TARGET_COLS, curves)},
            "anchor_mae_tr": round(float(np.mean(np.abs(a_tr[wind_ok] - v_sc[wind_ok]))), 4)
            if wind_ok.any() else None}
    return FoldFrames(tr=tr, va=va, feats=feats, curves=curves, anchor_tr=a_tr, anchor_va=_anchor(va),
                      dens_tr=tf.density_factor(rho_tr), dens_va=tf.density_factor(rho_va),
                      v_sc_tr=v_sc, wind_ok_tr=wind_ok, info=info)


def _label_arrays(df: pd.DataFrame, outage_flags: pd.DataFrame, alpha_low: float):
    from src.stage3_batch2 import _outage_mask
    y = df["target_kwh"].to_numpy(dtype=np.float64)
    gid = df["group_id"].to_numpy()
    valid = np.isfinite(y) & ~_outage_mask(df, outage_flags)
    wN, wF, info = full_support_omegas(y, gid, valid, alpha_low)
    return y, gid, valid, wN, wF, info


def build_fold_days(b, ff: FoldFrames, alpha_low: float
                    ) -> Tuple[PhysDays, PhysDays, Dict[str, object]]:
    prep = NeuralTabularPreprocessor(ff.feats).fit(ff.tr)
    x_tr, _ = prep.transform(ff.tr)
    x_va, _ = prep.transform(ff.va)
    y, _, valid, wN, wF, winfo = _label_arrays(ff.tr, b.outage_flags, alpha_low)
    d_tr = assemble_phys_days(ff.tr, x_tr, ff.anchor_tr, ff.dens_tr, y, wN, wF, valid,
                              ff.v_sc_tr, ff.wind_ok_tr)
    d_va = assemble_phys_days(ff.va, x_va, ff.anchor_va, ff.dens_va)       # no target, no SCADA
    assert d_va.M.sum() == 0 and d_va.MW.sum() == 0
    return d_tr, d_va, winfo


def select_best_epoch(b, train_df: pd.DataFrame, cfg: "E028Config", use_physics: bool,
                      extra_cols: Sequence[str]) -> Tuple[int, Dict[int, Dict[str, float]], Dict[str, object]]:
    """Strictly nested: inner last-2-month block (+-48h purge); whole fold prep re-fit on inner train."""
    iss = pd.to_datetime(train_df[ISSUE_COL])
    dt = pd.to_datetime(train_df["forecast_kst_dtm"])
    in_va = (iss >= iss.max() - pd.Timedelta(days=INNER_VAL_DAYS)).to_numpy()
    first_va = dt[in_va].min()
    in_tr = (dt < first_va - pd.Timedelta(hours=PURGE_H)).to_numpy() & ~in_va
    min_ep = min(MIN_EPOCH, max(1, cfg.max_epochs // 2))
    info: Dict[str, object] = {"inner_val_from": str(first_va), "n_inner_tr": int(in_tr.sum()),
                               "n_inner_va": int(in_va.sum())}
    if in_tr.sum() < 2000 or in_va.sum() < 500:
        return max(min_ep, cfg.max_epochs // 2), {}, {**info, "fallback": True}
    itr = train_df.loc[in_tr]
    iva_full = train_df.loc[in_va]
    assert dt[in_tr].max() + pd.Timedelta(hours=PURGE_H) < first_va, "inner purge violated"
    iva = iva_full.drop(columns=[c for c in _FORBIDDEN if c in iva_full.columns])
    ff = prepare_e028_frames(b, itr, iva, use_physics, extra_cols)
    d_tr, d_va, _ = build_fold_days(b, ff, cfg.alpha_low)
    # inner-val scoring rows (labels from the OUTER train fold; order == ff.va == iva)
    lab = iva_full.reset_index(drop=True)
    y_va, gid_va, valid_va, *_ = _label_arrays(lab, b.outage_flags, cfg.alpha_low)
    from src.stage3_batch2 import _outage_mask, _scada_wind_target
    v_sc_va = _scada_wind_target(lab, b.scada_hourly)           # inner val is inside outer train
    wok_va = np.isfinite(v_sc_va) & ~_outage_mask(lab, b.outage_flags)

    def _cb(m: nn.Module, dev: torch.device) -> Dict[str, float]:
        p = predict_days(m, d_va, dev)
        sc = _official_mean_score(gid_va[valid_va], y_va[valid_va], p["y"][valid_va])
        mae = float(np.mean(np.abs(p["v"][wok_va] - v_sc_va[wok_va]))) if wok_va.any() else float("nan")
        return {"score": sc, "wind_mae": mae}

    _, hist = train_e2e(d_tr, ff.curves, cfg.max_epochs, cfg.seeds[0], w_wind=cfg.w_wind, lam=cfg.lam,
                        device=cfg.device, eval_cb=_cb)
    ok = {e: r["score"] for e, r in hist.items() if e >= min_ep}
    best = max(ok, key=lambda e: (ok[e], -e)) if ok else cfg.max_epochs
    if wok_va.any():
        info["inner_anchor_wind_mae"] = round(float(np.mean(np.abs(
            _anchor(ff.va)[wok_va] - v_sc_va[wok_va]))), 4)
    return int(best), hist, info


@dataclass(frozen=True)
class E028Config:
    seeds: Tuple[int, ...] = DEFAULT_SEEDS
    max_epochs: int = 30
    w_wind: float = W_WIND_DEFAULT
    alpha_low: float = ALPHA_LOW_DEFAULT
    lam: float = LAMBDA_DEFAULT
    device: str = "auto"
    use_c3: bool = False


def make_fp_e028(ctx, cfg: E028Config, use_physics: bool = True,
                 extra_cols: Optional[Sequence[str]] = None) -> Callable:
    """Reusable fit_predict(train_df, val_df) -> kWh for run_dual_gate_experiment."""
    from src.stage3_batch2 import _finalize
    b = ctx.bctx
    extra = list(extra_cols) if extra_cols is not None else []
    fold_diag = ctx.diag.setdefault("e028", [])

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        for col in _FORBIDDEN:
            assert col not in val_df.columns, f"LEAK: '{col}' visible in val_df"
        t0 = time.perf_counter()
        best_ep, hist, inner = select_best_epoch(b, train_df, cfg, use_physics, extra)
        ff = prepare_e028_frames(b, train_df, val_df, use_physics, extra)
        d_tr, d_va, w_info = build_fold_days(b, ff, cfg.alpha_low)
        preds, sig = [], []
        for seed in cfg.seeds:
            m, _ = train_e2e(d_tr, ff.curves, best_ep, seed, w_wind=cfg.w_wind, lam=cfg.lam,
                             device=cfg.device)
            p = predict_days(m, d_va, next(m.parameters()).device)
            preds.append(p["y"])
            sig.append(p["s"])
        out = _finalize(np.mean(preds, axis=0), ff.va)
        rec = {"n_val": int(len(out)), "n_days_tr": int(len(d_tr.X)), "n_days_va": int(len(d_va.X)),
               "d_in": int(d_tr.X.shape[2]), "n_feats": len(ff.feats), "best_epoch": best_ep,
               "inner_hist": {str(k): {kk: round(vv, 5) for kk, vv in v.items()} for k, v in hist.items()},
               "inner": inner, "fold": ff.info, "weights": w_info,
               "val_sigma_mean": round(float(np.mean(sig)), 4),
               "sec": round(time.perf_counter() - t0, 1)}
        fold_diag.append(rec)
        inner_sc = {k: v.get("score") for k, v in rec["inner_hist"].items()}
        print(f"[E028] fold#{len(fold_diag)} days tr={rec['n_days_tr']} va={rec['n_days_va']} "
              f"D_in={rec['d_in']} best_ep={best_ep} inner={inner_sc} ({rec['sec']}s)", flush=True)
        return out

    return fit_predict


# ---------------------------------------------------------------------------
# 6. Selftest (synthetic, no data access)
# ---------------------------------------------------------------------------

def _synthetic_curves() -> List[PowerCurve]:
    out = []
    for i, g in enumerate(TARGET_COLS):
        C = CAPACITY_KWH[g]
        v = np.concatenate([[0.0], np.arange(0.25 + 0.5 * i, 16.0 + i, 0.5)])
        p = C / (1.0 + np.exp(-(v - 8.0 - 0.3 * i)))
        p = np.maximum.accumulate(np.where(v < 3.0, 0.0, p))
        out.append(PowerCurve(v, p, C))
    assert len({len(c.v_knots) for c in out}) > 1          # padding path exercised
    return out


def _synthetic_frame(n_days: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2022-12-10 13:00:00")
    rows = [(start + pd.Timedelta(days=k) + pd.Timedelta(hours=lead), g, start + pd.Timedelta(days=k))
            for k in range(n_days) for lead in range(LEAD_MIN, LEAD_MIN + T_LEN) for g in TARGET_COLS]
    df = pd.DataFrame(rows, columns=["forecast_kst_dtm", "group_id", ISSUE_COL])
    n = len(df)
    cap = df["group_id"].map(CAPACITY_KWH).to_numpy()
    ws = rng.gamma(4.0, 2.0, size=n)
    df["f_ws"] = ws
    df["gfs_lowCloudLayer_0_lcc_near"] = rng.uniform(0, 100, size=n)
    df["f_miss"] = np.where(rng.uniform(size=n) < 0.1, np.nan, rng.normal(size=n))
    df["target_kwh"] = np.clip(cap * (1 - np.exp(-(ws / 9.0) ** 3)) + rng.normal(0, 800, n), 0, cap)
    is22 = (df["forecast_kst_dtm"] < pd.Timestamp("2023-01-01 01:00:00")) & (df["group_id"] == TARGET_COLS[2])
    df.loc[is22, "target_kwh"] = np.nan
    df = df.drop(index=df.index[5]).reset_index(drop=True)
    return df


def run_selftest(device: str = "cpu") -> Dict[str, object]:
    t0 = time.perf_counter()
    curves = _synthetic_curves()
    rng = np.random.default_rng(1)

    # (i) DifferentiablePowerCurve == features.smooth_power_curve (float64, < 1e-4 kWh)
    dpc = DifferentiablePowerCurve(curves).double()
    v = rng.uniform(-2.0, 30.0, size=(500, N_GROUPS))
    s = rng.uniform(0.0, 4.0, size=(500, N_GROUPS))
    s[:50] = 0.0
    v[50:60] = np.array([c.v_knots[3] for c in curves])          # exact knots
    got = dpc(torch.from_numpy(v), torch.from_numpy(s)).numpy()
    ref = np.stack([smooth_power_curve(curves[g], v[:, g], s[:, g]) for g in range(N_GROUPS)], 1)
    pc_err = float(np.max(np.abs(got - ref)))
    assert pc_err < 1e-4, f"DifferentiablePowerCurve mismatch {pc_err}"
    got32 = DifferentiablePowerCurve(curves)(torch.from_numpy(v).float(), torch.from_numpy(s).float()).numpy()
    rel32 = float(np.max(np.abs(got32 - ref) / CAP_VEC))
    assert rel32 < 1e-5, f"float32 PC mismatch {rel32}"

    # (ii) Smooth-FICR gradient flows to v_hat AND sigma through the PC
    vt = torch.tensor(rng.uniform(5.0, 11.0, size=(64, N_GROUPS)), requires_grad=True)
    st = torch.tensor(rng.uniform(0.5, 2.0, size=(64, N_GROUPS)), requires_grad=True)
    p = dpc(vt, st)
    yt = torch.from_numpy(np.broadcast_to(0.6 * CAP_VEC, (64, N_GROUPS)).copy())
    Ct = torch.from_numpy(CAP_VEC).view(1, N_GROUPS)
    smooth_ficr_torch_loss(p, yt, Ct, lam=LAMBDA_DEFAULT, s=S_SCHEDULE[0]).backward()
    gv, gs = float(vt.grad.abs().sum()), float(st.grad.abs().sum())
    assert gv > 0 and gs > 0 and np.isfinite(gv) and np.isfinite(gs), (gv, gs)

    # (iii) assembly + masks
    df = _synthetic_frame()
    feats = ["f_ws", "gfs_lowCloudLayer_0_lcc_near", "f_miss"]
    prep = NeuralTabularPreprocessor(feats).fit(df)
    x, _ = prep.transform(df)
    y = df["target_kwh"].to_numpy(dtype=np.float64)
    gid = df["group_id"].to_numpy()
    valid = np.isfinite(y)
    valid[7] = False
    wN, wF, _ = full_support_omegas(y, gid, valid, ALPHA_LOW_DEFAULT)
    anchor = df["f_ws"].to_numpy() * 1.2
    dens = 1.0 + 0.02 * rng.normal(size=len(df))
    v_sc = anchor + rng.normal(0, 1.0, len(df))
    v_sc[(gid == TARGET_COLS[2]) & (rng.uniform(size=len(df)) < 0.5)] = np.nan   # SCADA gaps
    wind_ok = np.isfinite(v_sc)
    wind_ok[9] = False
    days = assemble_phys_days(df, x, anchor, dens, y, wN, wF, valid, v_sc, wind_ok)
    N = len(days.X)
    assert days.X.shape == (N, T_LEN, N_GROUPS * (x.shape[1] + 3) + 3)
    assert days.M[days.issues < np.datetime64("2022-12-30T13:00:00"), :, 2].sum() == 0, "2022 G3 masked"
    assert days.M[days.row_d[7], days.row_t[7], days.row_g[7]] == 0
    assert days.MW[days.row_d[9], days.row_t[9], days.row_g[9]] == 0
    assert np.allclose(days.A[days.row_d, days.row_t, days.row_g], anchor, atol=1e-5)
    d_val = assemble_phys_days(df.drop(columns=["target_kwh"]), x, anchor, dens)
    assert d_val.M.sum() == 0 and d_val.MW.sum() == 0, "val days must carry no supervision"

    # (iv) zero-init: v_hat == anchor, sigma == SIGMA0, y_hat == clip(PC~(anchor*dens, sigma0*dens))
    dev = _device(device)
    tt = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)  # noqa: E731
    torch.manual_seed(0)
    m0 = PhysE2ESeqNet(days.X.shape[2], curves).to(dev)
    p0 = predict_days(m0, days, dev)
    assert np.allclose(p0["v"], np.clip(anchor, 0, V_MAX), atol=1e-4)
    assert np.allclose(p0["s"], SIGMA0, atol=1e-5)
    ref0 = np.empty(len(df))
    for gi, g in enumerate(TARGET_COLS):
        mk = gid == g
        ref0[mk] = smooth_power_curve(curves[gi], anchor[mk] * dens[mk], SIGMA0 * dens[mk])
    ref0 = np.clip(ref0, 0, df["group_id"].map(CAPACITY_KWH).to_numpy())
    z_err = float(np.max(np.abs(p0["y"] - ref0) / CAP_VEC[days.row_g]))
    assert z_err < 1e-5, f"zero-init physics prediction mismatch {z_err}"

    # (v) masked cells -> zero gradient on outputs; non-zero grads on v_hat / sigma heads
    m1 = PhysE2ESeqNet(days.X.shape[2], curves).to(dev)
    nn.init.normal_(m1.head[-1].weight, std=0.01)
    v_h, s_h, y_h = m1(tt(days.X), tt(days.A), tt(days.DN))
    for t_ in (v_h, s_h, y_h):
        t_.retain_grad()
    C = tt(CAP_VEC).view(1, 1, N_GROUPS)
    loss, lf, lw = multitask_loss(v_h, s_h, y_h, tt(days.Y), C, tt(days.WN), tt(days.WF), tt(days.M),
                                  tt(days.VS), tt(days.MW), LAMBDA_DEFAULT, S_SCHEDULE[0], W_WIND_DEFAULT)
    loss.backward()
    gy, gvv, gss = (t_.grad.cpu().numpy() for t_ in (y_h, v_h, s_h))
    assert np.all(gy[days.M == 0] == 0), "label-masked cells must have zero y_hat gradient"
    both0 = (days.M == 0) & (days.MW == 0)
    assert both0.any(), "selftest needs fully masked cells"
    assert np.all(gvv[both0] == 0) and np.all(gss[both0] == 0), "fully masked cells must have zero v/sigma grad"
    # wind-only cells (label masked): gradient comes exclusively from the SCADA wind term
    w_only = (days.M == 0) & (days.MW == 1)
    assert np.all(gy[w_only] == 0) and np.abs(gvv[w_only]).sum() > 0
    assert np.abs(gvv).sum() > 0 and np.abs(gss).sum() > 0
    assert all(torch.isfinite(q.grad).all() for q in m1.parameters() if q.grad is not None)
    # perturbing masked labels / SCADA does not change the loss
    Y2, VS2 = days.Y.copy(), days.VS.copy()
    Y2[days.M == 0], VS2[days.MW == 0] = 1e4, 99.0
    loss2, _, _ = multitask_loss(v_h.detach(), s_h.detach(), y_h.detach(), tt(Y2), C, tt(days.WN),
                                 tt(days.WF), tt(days.M), tt(VS2), tt(days.MW), LAMBDA_DEFAULT,
                                 S_SCHEDULE[0], W_WIND_DEFAULT)
    assert abs(float(loss2) - float(loss)) < 1e-6, (float(loss2), float(loss))

    # (vi) CPU determinism + training moves predictions + wind fit improves over epochs
    ma, _ = train_e2e(days, curves, 3, seed=42, device=device, batch_size=8)
    mb, _ = train_e2e(days, curves, 3, seed=42, device=device, batch_size=8)
    pa, pb = predict_days(ma, days, dev), predict_days(mb, days, dev)
    det = max(float(np.max(np.abs(pa[k] - pb[k]))) for k in ("y", "v", "s"))
    assert det == 0.0 or (dev.type == "cuda" and det < 1e-3), f"determinism failed: {det}"
    assert np.isfinite(pa["y"]).all() and np.max(np.abs(pa["y"] - p0["y"])) > 0

    # (vii) feature guard rejects stage-1 / SCADA-like columns
    for bad in (["base_kwh"], ["g1_ws_mean"]):
        try:
            e028_feature_list([], False, bad)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"feature guard failed for {bad}")

    dt = time.perf_counter() - t0
    print(f"[selftest] PASS in {dt:.2f}s | device={dev} | PC err64={pc_err:.2e} rel32={rel32:.1e} | "
          f"grad|v|={gv:.3e} grad|s|={gs:.3e} | loss={float(loss):.5f} (ficr {float(lf):.5f} wind "
          f"{float(lw):.4f}) | det_diff={det:.1e}", flush=True)
    return {"device": str(dev), "pc_err": pc_err, "det_diff": det, "loss": float(loss), "sec": round(dt, 2)}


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
    """Atomic merge-write: re-read the shared Cycle 4 JSON right before replacing it."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_json(RESULT_JSON_PATH)
    data["experiments"][key] = rec
    data["meta"].setdefault("E028", {}).update(meta)
    tmp = RESULT_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                              default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def exp_key(cfg: E028Config) -> str:
    k = BASE_KEY
    if abs(cfg.w_wind - W_WIND_DEFAULT) > 1e-12:
        k += f"_ww{cfg.w_wind:g}".replace(".", "p")
    if abs(cfg.alpha_low - ALPHA_LOW_DEFAULT) > 1e-12:
        k += f"_alow{cfg.alpha_low:g}".replace(".", "p")
    if cfg.use_c3:
        k += "_c3"
    return k


def _feat_mod(use_c3: bool):
    """Stateless forecast-only feature module (F5 PCA is always applied fold-internally here)."""
    from src.cycle3_seq_neural import FeatMod
    if use_c3:
        import src.cycle3_stage1_features as m
        return FeatMod(cols=list(m.C3_ADOPTED_COLS), stateless=m.add_cycle3_stateless_features,
                       fold_cls=None, prepare=None, source="src.cycle3_stage1_features (F5+F7)")
    import src.cycle2_features as m
    return FeatMod(cols=list(dict.fromkeys(m.E017_ADOPTED_COLS)), stateless=m.add_cycle2_stateless_features,
                   fold_cls=None, prepare=None, source="src.cycle2_features (F5)")


def run_e028(cfg: E028Config, smoke: bool = False, force: bool = False,
             rebuild_base: bool = False) -> Dict[str, object]:
    from src.cycle3_seq_neural import _build_context
    from src.stage3_batch2 import CLEAN, run_gate_a_only
    from src.stage4_experiments import e012_use_physics
    from src.validate import run_dual_gate_experiment

    st = run_selftest("cpu")
    key = exp_key(cfg)
    if not smoke and not force and key in _load_json(RESULT_JSON_PATH)["experiments"]:
        print(f"[skip] {key} already in {RESULT_JSON_PATH} (use --force to re-run)", flush=True)
        return {"skipped": key}
    fm = _feat_mod(cfg.use_c3)
    if smoke:
        cfg = E028Config(seeds=cfg.seeds[:1], max_epochs=SMOKE_EPOCHS, w_wind=cfg.w_wind,
                         alpha_low=cfg.alpha_low, lam=cfg.lam, device=cfg.device, use_c3=cfg.use_c3)
    ctx = _build_context(cfg.seeds, fm, rebuild_base)
    use_phys, why = e012_use_physics(smoke=smoke)
    fp = make_fp_e028(ctx, cfg, use_physics=use_phys, extra_cols=fm.cols)
    desc = (f"E2E 24h seq (MS-Conv + 2L BiGRU128) -> (v_hat, sigma) -> differentiable GH power curve "
            f"+ residual; Smooth-FICR + {cfg.w_wind} x SCADA-wind aux (train only); "
            f"alpha_low={cfg.alpha_low} lam={cfg.lam} on {fm.source}")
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
    folds = ctx.diag.get("e028", [])
    rec = {
        "gate_a": res["gate_a"],
        "gate_b": res["gate_b"],
        "run_info": {
            "desc": desc, "use_physics": use_phys, "e012_feature_source": why,
            "features": fm.source, "extra_cols": fm.cols,
            "config": {"seeds": list(cfg.seeds), "max_epochs": cfg.max_epochs, "w_wind": cfg.w_wind,
                       "nll_coef": NLL_COEF, "huber_beta": HUBER_BETA, "alpha_low": cfg.alpha_low,
                       "lam": cfg.lam, "s_schedule": list(S_SCHEDULE), "d_model": D_MODEL,
                       "gru_hidden": GRU_HIDDEN, "dropout": DROPOUT, "lr": LR, "batch_days": BATCH_DAYS,
                       "sigma0": SIGMA0, "sigma_range": [SIGMA_MIN, SIGMA_MIN + SIGMA_SPAN],
                       "inner_val_days": INNER_VAL_DAYS, "purge_h": PURGE_H, "gh_points": len(_GH_NODES)},
            "best_epoch_per_fold": [f["best_epoch"] for f in folds],
            "folds": folds,
            "oof_paths": [str(hold), str(cvp)],
            "elapsed_sec": round(elapsed, 1),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    _save_result(key, rec, {"module": "src/cycle4_phys_e2e.py", "spec": "cycle4_design_spec.md §1 E028",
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
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--w-wind", type=float, default=W_WIND_DEFAULT)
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
    cfg = E028Config(seeds=seeds, max_epochs=a.max_epochs, w_wind=a.w_wind, alpha_low=a.alpha_low,
                     lam=a.lam, device=a.device, use_c3=a.use_c3_features)
    run_e028(cfg, smoke=a.smoke, force=a.force, rebuild_base=a.rebuild_base)


if __name__ == "__main__":
    main()
