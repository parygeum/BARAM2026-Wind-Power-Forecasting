"""Cycle 5 E034: 0-tree Differentiable-Physics End-to-End 24h 19-Quantile Sequence NN (PhysE2EQuantileSeqNet).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Spec: runs/cycle5/reports/cycle5_design_spec.md  §2.3 E034_phys_e2e_q19
 Reference: E028_end2end_phys_nn (src/cycle4_phys_e2e.py; identical fold prep / backbone / PC).
 Single change (D009): the E028 point head (y_hat = PC(v,sigma) + C*delta_r) becomes a
       STRUCTURALLY NON-CROSSING 19-quantile residual head on top of the same differentiable
       physics anchor, trained with pinball + median Smooth-FICR + SCADA-wind auxiliary loss.
       The full (N, 19) predictive distribution is persisted for the E035 mixture decision layer.

 [0] Context  cycle3_seq_neural._build_context + cycle2 F5 stateless (== E028 default)
              + F9 ridge cross features: runs/cycle5/metrics/f9_ridge_cache.parquet LEFT-merged
                on (forecast_kst_dtm[, group_id][, issue_dtm]) if the file exists (--no-f9 off).
                F9 is forecast-only/stateless (E032 cache); names are token-guarded (no SCADA,
                target, MOS, stage-1, pred/oof columns), row count asserted unchanged.
 [1] Fold prep  cycle4_phys_e2e.prepare_e028_frames(train_df, val_df)  (ALL fits on train_df)
              F5 PCA, FoldPhysicsTransformer (D014 LDAPS rho, D018 kappa, D019 UNISON 2023Q1-Q3),
              F3 directional speed-up -> v_anchor, dens; SCADA hub wind on TRAIN rows only (aux).
 [2] Preprocess / day assembly  cycle4_phys_e2e.build_fold_days -> PhysDays (N_days, 24, 3)
              2022 G3 labels NaN + outage -> M = 0; SCADA NaN / outage -> MW = 0; val days M=MW=0.
 [3] PhysE2EQuantileSeqNet
              Linear(D_in,192)-LN-GELU -> MultiScaleConv(k 3/5/7) -> 2L BiGRU(128) (+skip)
              -> LN-GELU-Linear(256, 3*(3+18))  [dv | raw_s | r_med | raw_gaps(18)] (zero-init W)
              v_hat  = clamp(v_anchor + dv, 0, 35);  sigma = 0.3 + 4 sigmoid(raw_s)  (sigma0 1.3)
              p_phys = DifferentiablePowerCurve_g(v_hat*dens, sigma*dens)   (7-pt Gauss-Hermite)
              gaps_j = softplus(raw_gaps_j) >= 0  (bias init: 0.06 * Normal z-spacing)
              r_k    = r_med + sum_{j<k} gaps_j - sum_{j<9} gaps_j     (k = 0..18, r_9 = r_med)
              q_k    = clamp(p_phys + C_g r_k, 0, C_g)  -> q_0 <= ... <= q_18 BY CONSTRUCTION
                       (cumsum of non-negatives + monotone clamp; no post-hoc sorting needed)
 [4] Loss     L = L_pinball + w_sficr * L_sficr_med + w_wind * L_wind
              L_pinball  : mean_k rho_tau_k((y - q_k)/C_g), cell weight M * (1 if y>=0.1C else
                           alpha_low=0.25)  (2022 G3 / outage / NaN cells weight 0)
              L_sficr_med: masked Smooth-FICR(q_50; WN/WF full-support omegas, s annealed
                           0.02->0.01->0.005, lam 0.5), w_sficr = 0.35
              L_wind     : SmoothL1(v_hat, v_scada, .5) + 0.1 GaussNLL(v_hat, sigma^2) on SCADA-valid
                           non-outage TRAIN cells (w_wind = 0.15, D022)
              AdamW(1e-3, wd 1e-4), OneCycle, batch 32 days, grad clip 1.0.
 [5] Epoch selection + point calibration (strictly nested, zero outer-val information)
              inner val = issue days >= last_issue - 59d of the OUTER train fold, inner train =
              forecast time < first inner-val hour - 48h; fold prep [1]-[2] re-fit on inner train.
              Every 5 epochs: q50 official mean Score (or mean pinball, --select-by) -> best_epoch;
              the inner-val (n, 19) quantiles at best_epoch are snapshotted and used for:
                CQR delta_k (cycle2.fit_cqr_deltas, per group, y>=0.1C rows)
                N_g / S_g annualised on outer-train non-outage labels
                alpha_g in ALPHA_SHRINK_GRID on inner official Score of
                    (1-a) q50_cal + a * bayes_optimal_from_quantiles(q_cal)
              Outer refit: full outer train for best_epoch x each seed; q averaged over seeds
              (Vincentisation keeps monotonicity) -> raw dist -> ctx.dist_store
              -> point = shrink(CQR(raw), Bayes)  (returned to run_dual_gate_experiment).
 [6] Outputs  ONLY runs/cycle5/{metrics,oofs}:
              metrics/cycle5_experiments.json (atomic merge-write; finished key skipped unless --force)
              oofs/dist_{key}_{holdout,cv}.parquet : forecast_kst_dtm, group_id, target_kwh, q05..q95
                                                   (RAW seed-averaged model quantiles; E035 input)
              oofs/oof_{key}_{holdout,cv}.parquet  : forecast_kst_dtm, group_id, target_kwh, pred_kwh
 [7] Reuse    make_fp_e034(ctx, cfg, ...) / predict_e034_quantiles(models, days) /
              attach_f9(df, f9) / load_f9() for src/cycle5_train_predict.py.

 Leakage boundary
   - SCADA is never an input column (cycle4 guards + F9 token guard); val days carry no labels/SCADA.
   - CQR / alpha_g / N_g / S_g / epoch are fit inside the outer train fold only (inner block).
   - Sequences never cross a forecast run (one day = one issue_dtm, D004).

 Applied decisions: D001 D002 D004 D008 D009 D014 D015 D018 D019 D020 D022 D024 D025 D030

 Run (.venv):
   python -m src.cycle5_dist_neural --selftest
   python -m src.cycle5_dist_neural --smoke                        # Gate A, seed 42, 6 ep, no write
   python -m src.cycle5_dist_neural --seeds 42,2024,2026 --max-epochs 30 --w-wind 0.15 \
          --alpha-low 0.25 --force                                 # key E034_phys_e2e_q19
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CAPACITY_KWH, EVAL_MIN_RATIO, ROOT_DIR, TARGET_COLS
from src.cycle2_quantile_pp import (
    ALPHA_SHRINK_GRID,
    HOURS_PER_YEAR,
    apply_cqr_deltas,
    bayes_optimal_from_quantiles,
    fit_cqr_deltas,
    make_quantile_levels,
)
from src.cycle3_seq_neural import ISSUE_COL, MultiScaleConv, T_LEN, _official_mean_score
from src.cycle4_phys_e2e import (
    ALPHA_LOW_DEFAULT,
    BATCH_DAYS,
    D_MODEL,
    DROPOUT,
    EVAL_EVERY,
    GRU_HIDDEN,
    HUBER_BETA,
    INNER_VAL_DAYS,
    LR,
    MIN_EPOCH,
    NLL_COEF,
    PURGE_H,
    SIGMA0,
    SIGMA_MIN,
    SIGMA_SPAN,
    V_MAX,
    W_WIND_DEFAULT,
    WEIGHT_DECAY,
    DifferentiablePowerCurve,
    PhysDays,
    _device,
    _label_arrays,
    _set_seed,
    assemble_phys_days,
    build_fold_days,
    prepare_e028_frames,
)
from src.features import PowerCurve, smooth_power_curve
from src.metrics import evaluate_group
from src.smooth_ficr import LAMBDA_DEFAULT, S_SCHEDULE, smooth_ficr_torch_loss, temperature

# ---------------------------------------------------------------------------
# 0. Constants / paths (Cycle 5 outputs only under runs/cycle5/{metrics,oofs})
# ---------------------------------------------------------------------------

CYCLE5_DIR = ROOT_DIR / "runs" / "cycle5"
METRICS_DIR = CYCLE5_DIR / "metrics"
OOFS_DIR = CYCLE5_DIR / "oofs"
RESULT_JSON_PATH = METRICS_DIR / "cycle5_experiments.json"
F9_CACHE_PATH = METRICS_DIR / "f9_ridge_cache.parquet"
BASE_KEY = "E034_phys_e2e_q19"

N_GROUPS = len(TARGET_COLS)
CAP_VEC = np.array([CAPACITY_KWH[g] for g in TARGET_COLS], dtype=np.float64)

QLEVELS = make_quantile_levels(19)                         # 0.05 .. 0.95
N_Q = len(QLEVELS)
MID = int(np.argmin(np.abs(QLEVELS - 0.5)))                # 9
Q_COLS = [f"q{int(round(a * 100)):02d}" for a in QLEVELS]  # q05 .. q95
assert N_Q == 19 and MID == 9 and Q_COLS[0] == "q05" and Q_COLS[-1] == "q95"

W_SFICR_DEFAULT = 0.35
GAP0 = 0.06                     # initial residual spread scale (fraction of C_g, ~ Normal sd)
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)
SMOKE_EPOCHS = 6
N_HEAD = 3 + (N_Q - 1)          # dv, raw_s, r_med, 18 gaps (per group)

_FORBIDDEN = {"target_kwh", "capacity_factor"}
_F9_KEYS = ("forecast_kst_dtm", "group_id", ISSUE_COL)
_F9_BAD_TOKENS = ("scada", "target", "_ws_mean", "power_kw", "mos", "v_hat", "base_kwh", "pred",
                  "oof", "capacity_factor", "resid", "label")


# ---------------------------------------------------------------------------
# 1. F9 ridge cross features (stateless E032 cache)
# ---------------------------------------------------------------------------

def load_f9(path=F9_CACHE_PATH) -> Optional[Tuple[pd.DataFrame, List[str], List[str]]]:
    """-> (frame, key_cols, feature_cols) or None if the cache is absent."""
    if not os.path.exists(path):
        return None
    f9 = pd.read_parquet(path)
    keys = [k for k in _F9_KEYS if k in f9.columns]
    assert "forecast_kst_dtm" in keys, f"F9 cache lacks forecast_kst_dtm: {list(f9.columns)[:8]}"
    num = [c for c in f9.columns if c not in keys and pd.api.types.is_numeric_dtype(f9[c])]
    dropped = [c for c in num if any(t in c.lower() for t in _F9_BAD_TOKENS)]
    cols = [c for c in num if c not in dropped]
    if dropped:
        print(f"[E034][F9] dropped {len(dropped)} guarded columns: {dropped[:8]}", flush=True)
    assert cols, "F9 cache has no usable numeric feature columns"
    f9 = f9[keys + cols].copy()
    for k in keys:
        if k != "group_id":
            f9[k] = pd.to_datetime(f9[k]).astype("datetime64[ns]")
    assert not f9.duplicated(keys).any(), f"F9 cache duplicated on {keys}"
    return f9, keys, cols


def attach_f9(df: pd.DataFrame, f9: pd.DataFrame, keys: Sequence[str],
              cols: Sequence[str]) -> Tuple[pd.DataFrame, List[str]]:
    """LEFT many-to-one merge of F9 cols not already in df (row count/order preserved)."""
    keys = [k for k in keys if k in df.columns]
    assert "forecast_kst_dtm" in keys
    new = [c for c in cols if c not in df.columns]
    if not new:
        return df, []
    left = df.copy()
    tmp = {}
    for k in keys:
        if k != "group_id":
            tmp[k] = left[k]
            left[k] = pd.to_datetime(left[k]).astype("datetime64[ns]")
    out = left.merge(f9[list(keys) + new], on=list(keys), how="left", validate="many_to_one")
    assert len(out) == len(df), "F9 merge changed the row count"
    out.index = df.index
    for k, v in tmp.items():
        out[k] = v.to_numpy()
    cov = float(out[new].notna().all(axis=1).mean())
    print(f"[E034][F9] +{len(new)} ridge cols on {keys} (full-row coverage {cov:.3f})", flush=True)
    return out, new


# ---------------------------------------------------------------------------
# 2. Model
# ---------------------------------------------------------------------------

def _softplus_inv(x: np.ndarray) -> np.ndarray:
    return np.log(np.expm1(x))


def _init_gaps() -> np.ndarray:
    from scipy.stats import norm
    z = norm.ppf(QLEVELS)
    return GAP0 * np.diff(z)                                  # (18,) > 0


class PhysE2EQuantileSeqNet(nn.Module):
    """(B,24,D_in) + anchor/dens (B,24,3) -> v_hat, sigma, p_phys (B,24,3), q (B,24,3,19) kWh."""

    def __init__(self, d_in: int, curves: Sequence[PowerCurve], dim: int = D_MODEL,
                 hidden: int = GRU_HIDDEN, dropout: float = DROPOUT) -> None:
        super().__init__()
        G = N_GROUPS
        self.in_proj = nn.Sequential(nn.Linear(d_in, dim), nn.LayerNorm(dim), nn.GELU())
        self.conv = MultiScaleConv(dim)
        self.gru = nn.GRU(dim, hidden, num_layers=2, batch_first=True, bidirectional=True,
                          dropout=dropout)
        self.skip = nn.Linear(dim, 2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.LayerNorm(2 * hidden), nn.GELU(), nn.Linear(2 * hidden, G * N_HEAD))
        nn.init.zeros_(self.head[-1].weight)
        b0 = torch.zeros(G * N_HEAD, dtype=torch.float64)
        p0 = (SIGMA0 - SIGMA_MIN) / SIGMA_SPAN
        b0[G:2 * G] = math.log(p0 / (1.0 - p0))                       # sigma0
        b0[3 * G:] = torch.from_numpy(np.tile(_softplus_inv(_init_gaps()), G))   # gaps (G, 18)
        with torch.no_grad():
            self.head[-1].bias.copy_(b0.float())
        self.pc = DifferentiablePowerCurve(curves)
        self.register_buffer("cap", torch.tensor(CAP_VEC, dtype=torch.float32))

    def forward(self, x: torch.Tensor, anchor: torch.Tensor, dens: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        G = N_GROUPS
        h = self.conv(self.in_proj(x))
        g, _ = self.gru(h)
        o = self.head(self.drop(g) + self.skip(h))
        dv, raw_s, r_med = o[..., :G], o[..., G:2 * G], o[..., 2 * G:3 * G]
        gaps = F.softplus(o[..., 3 * G:].reshape(*o.shape[:-1], G, N_Q - 1))
        c = torch.cat([torch.zeros_like(gaps[..., :1]), gaps.cumsum(-1)], dim=-1)   # (...,G,19)
        r_q = r_med.unsqueeze(-1) + c - c[..., MID:MID + 1]
        v_hat = (anchor + dv).clamp(0.0, V_MAX)
        sigma = SIGMA_MIN + SIGMA_SPAN * torch.sigmoid(raw_s)
        p_phys = self.pc(v_hat * dens, sigma * dens)
        cap = self.cap.to(x.dtype).view(G, 1)
        q = torch.minimum((p_phys.unsqueeze(-1) + cap * r_q).clamp_min(0.0), cap)
        return v_hat, sigma, p_phys, q


# ---------------------------------------------------------------------------
# 3. Loss
# ---------------------------------------------------------------------------

def pinball_weights(Y: torch.Tensor, M: torch.Tensor, C: torch.Tensor, alpha_low: float) -> torch.Tensor:
    """M * (1 if y >= 0.1 C else alpha_low)."""
    return M * torch.where(Y >= EVAL_MIN_RATIO * C, torch.ones_like(Y), torch.full_like(Y, alpha_low))


def masked_pinball(q: torch.Tensor, Y: torch.Tensor, C: torch.Tensor, PW: torch.Tensor,
                   taus: torch.Tensor) -> torch.Tensor:
    """Weighted mean over cells of mean_k rho_tau_k((y - q_k)/C)."""
    u = (Y.unsqueeze(-1) - q) / C.unsqueeze(-1)
    pl = torch.maximum(taus * u, (taus - 1.0) * u).mean(-1)
    return (pl * PW).sum() / PW.sum().clamp_min(1.0)


def wind_aux_loss(v_hat, sigma, VS, MW) -> torch.Tensor:
    vs_safe = torch.where(MW > 0, VS, v_hat.detach())        # masked cells: zero residual / grad
    hub = F.smooth_l1_loss(v_hat, vs_safe, beta=HUBER_BETA, reduction="none")
    nll = F.gaussian_nll_loss(v_hat, vs_safe, sigma * sigma, reduction="none")
    return ((hub + NLL_COEF * nll) * MW).sum() / MW.sum().clamp_min(1.0)


def q19_loss(v_hat, sigma, q, Y, C, WN, WF, M, VS, MW, taus, lam: float, s: float, w_wind: float,
             w_sficr: float, alpha_low: float):
    PW = pinball_weights(Y, M, C, alpha_low)
    l_pin = masked_pinball(q, Y, C, PW, taus)
    Lf = smooth_ficr_torch_loss(q[..., MID], Y, C, omega_n=WN, omega_f=WF, lam=lam, s=s, reduction="none")
    l_sf = (Lf * M).sum() / M.sum().clamp_min(1.0)
    l_w = wind_aux_loss(v_hat, sigma, VS, MW)
    return l_pin + w_sficr * l_sf + w_wind * l_w, (l_pin.detach(), l_sf.detach(), l_w.detach())


# ---------------------------------------------------------------------------
# 4. Training / prediction
# ---------------------------------------------------------------------------

_TENS = ("X", "A", "DN", "Y", "WN", "WF", "M", "VS", "MW")


def train_q19(days: PhysDays, curves: Sequence[PowerCurve], epochs: int, seed: int,
              w_wind: float = W_WIND_DEFAULT, w_sficr: float = W_SFICR_DEFAULT,
              alpha_low: float = ALPHA_LOW_DEFAULT, lam: float = LAMBDA_DEFAULT,
              batch_size: int = BATCH_DAYS, lr: float = LR, device: str = "auto",
              eval_cb: Optional[Callable[[nn.Module, torch.device, int], Dict[str, float]]] = None,
              eval_every: int = EVAL_EVERY) -> Tuple[nn.Module, Dict[int, Dict[str, float]]]:
    _set_seed(seed)
    dev = _device(device)
    model = PhysE2EQuantileSeqNet(days.X.shape[2], curves).to(dev)
    T = {k: torch.from_numpy(np.ascontiguousarray(getattr(days, k), dtype=np.float32)).to(dev)
         for k in _TENS}
    C = torch.from_numpy(CAP_VEC.astype(np.float32)).to(dev).view(1, 1, N_GROUPS)
    taus = torch.from_numpy(QLEVELS.astype(np.float32)).to(dev)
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
        acc = np.zeros(3)
        for st in range(0, n, batch_size):
            idx = torch.from_numpy(perm[st:st + batch_size]).to(dev)
            b = {k: T[k][idx] for k in _TENS}
            opt.zero_grad(set_to_none=True)
            v, sg, _, q = model(b["X"], b["A"], b["DN"])
            loss, parts = q19_loss(v, sg, q, b["Y"], C, b["WN"], b["WF"], b["M"], b["VS"], b["MW"],
                                   taus, lam, s_ep, w_wind, w_sficr, alpha_low)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            acc += np.array([float(p) for p in parts])
        if eval_cb is not None and ((ep + 1) % eval_every == 0 or (ep + 1) == epochs):
            r = dict(eval_cb(model, dev, ep + 1))
            r.update(tr_pin=acc[0] / steps, tr_sficr=acc[1] / steps, tr_wind=acc[2] / steps)
            hist[ep + 1] = r
    return model, hist


@torch.no_grad()
def predict_e034_quantiles(models: Union[nn.Module, Sequence[nn.Module]], days: PhysDays,
                           batch_size: int = 256) -> Dict[str, np.ndarray]:
    """Row-aligned (n_rows, 19) quantiles [kWh] averaged over models (+ v, s, p_phys means).

    Averaging quantile functions (Vincentisation) of non-crossing members stays non-crossing.
    """
    models = [models] if isinstance(models, nn.Module) else list(models)
    assert models
    N = len(days.X)
    d, t, g = days.row_d, days.row_t, days.row_g
    acc = {"q": 0.0, "v": 0.0, "s": 0.0, "p": 0.0}
    for m in models:
        m.eval()
        dev = next(m.parameters()).device
        out = {"q": np.empty((N, T_LEN, N_GROUPS, N_Q)), **{k: np.empty((N, T_LEN, N_GROUPS))
                                                            for k in ("v", "s", "p")}}
        for st in range(0, N, batch_size):
            sl = slice(st, st + batch_size)
            f = lambda a: torch.from_numpy(np.ascontiguousarray(a[sl], dtype=np.float32)).to(dev)  # noqa: E731
            v, s, p, q = m(f(days.X), f(days.A), f(days.DN))
            out["v"][sl], out["s"][sl], out["p"][sl], out["q"][sl] = (
                x_.double().cpu().numpy() for x_ in (v, s, p, q))
        for k in acc:
            acc[k] = acc[k] + out[k][d, t, g]
    res = {k: v / len(models) for k, v in acc.items()}
    cap = CAP_VEC[g][:, None]
    res["q"] = np.clip(np.maximum.accumulate(res["q"], axis=1), 0.0, cap)   # fp-noise guard only
    return res


# ---------------------------------------------------------------------------
# 5. Point calibration (inner-val CQR -> Bayes expected Score -> alpha_g shrinkage)
# ---------------------------------------------------------------------------

def annual_ns(y: np.ndarray, gid: np.ndarray, valid: np.ndarray) -> Dict[str, Tuple[float, float]]:
    """Annualised N_g (eval-hour count) and S_g (eval-hour label sum) from TRAIN labels."""
    out = {}
    for g in TARGET_COLS:
        gm = valid & (gid == g)
        cap = CAPACITY_KWH[g]
        ev = gm & (np.nan_to_num(y, nan=-1.0) >= EVAL_MIN_RATIO * cap)
        scale = HOURS_PER_YEAR / max(float(gm.sum()), 1.0)
        out[g] = (max(float(ev.sum()) * scale, 1.0), max(float(np.nansum(y[ev])) * scale, 1.0))
    return out


@dataclass
class PointCalib:
    deltas: Dict[str, np.ndarray]
    alpha_g: Dict[str, float]
    ns: Dict[str, Tuple[float, float]]
    diag: Dict[str, object]


def identity_calib(ns: Dict[str, Tuple[float, float]], why: str) -> PointCalib:
    return PointCalib({g: np.zeros(N_Q) for g in TARGET_COLS}, {g: 0.0 for g in TARGET_COLS}, ns,
                      {"identity": why})


def fit_point_calibration(y: np.ndarray, gid: np.ndarray, valid: np.ndarray, q_in: np.ndarray,
                          ns: Dict[str, Tuple[float, float]]) -> PointCalib:
    cap_r = np.array([CAPACITY_KWH[g] for g in gid])
    ev = valid & (np.nan_to_num(y, nan=-1.0) >= EVAL_MIN_RATIO * cap_r)
    if ev.sum() < 50:
        return identity_calib(ns, f"too few inner eval rows ({int(ev.sum())})")
    deltas, cdiag = fit_cqr_deltas(np.nan_to_num(y), q_in, gid, valid, QLEVELS)
    q_cal = apply_cqr_deltas(q_in, gid, deltas)
    alpha_g: Dict[str, float] = {}
    sc_g: Dict[str, Dict[str, float]] = {}
    for g in TARGET_COLS:
        gm = valid & (gid == g)
        if gm.sum() < 50 or (ev & gm).sum() < 10:
            alpha_g[g] = 0.0
            continue
        cap = CAPACITY_KWH[g]
        y_b = bayes_optimal_from_quantiles(q_cal[gm], QLEVELS, cap, *ns[g])
        y_m = q_cal[gm, MID]
        best_a, best_sc, raw_med = 0.0, -1e9, float(evaluate_group(y[gm], q_in[gm, MID], cap)["score"])
        for a in ALPHA_SHRINK_GRID:
            sc = float(evaluate_group(y[gm], np.clip((1 - a) * y_m + a * y_b, 0, cap), cap)["score"])
            if sc > best_sc + 1e-10:
                best_sc, best_a = sc, float(a)
        alpha_g[g] = best_a
        sc_g[g] = {"raw_q50": round(raw_med, 5), "best": round(best_sc, 5)}
    return PointCalib(deltas, alpha_g, ns, {**cdiag, "inner_score_g": sc_g})


def apply_point_calibration(q: np.ndarray, gid: np.ndarray, pc: PointCalib) -> Tuple[np.ndarray, np.ndarray]:
    """-> (point kWh, CQR-calibrated quantiles)."""
    q_cal = apply_cqr_deltas(q, gid, pc.deltas)
    out = np.zeros(len(q))
    for g in TARGET_COLS:
        gm = gid == g
        if not gm.any():
            continue
        cap = CAPACITY_KWH[g]
        a = pc.alpha_g[g]
        y_m = q_cal[gm, MID]
        if a > 0:
            y_b = bayes_optimal_from_quantiles(q_cal[gm], QLEVELS, cap, *pc.ns[g])
            out[gm] = np.clip((1 - a) * y_m + a * y_b, 0.0, cap)
        else:
            out[gm] = np.clip(y_m, 0.0, cap)
    return out, q_cal


# ---------------------------------------------------------------------------
# 6. Fold pipeline
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class E034Config:
    seeds: Tuple[int, ...] = DEFAULT_SEEDS
    max_epochs: int = 30
    w_wind: float = W_WIND_DEFAULT
    w_sficr: float = W_SFICR_DEFAULT
    alpha_low: float = ALPHA_LOW_DEFAULT
    lam: float = LAMBDA_DEFAULT
    device: str = "auto"
    use_f9: bool = True
    select_by: str = "score"          # 'score' (q50 official) | 'pinball'


def _row_pinball(y: np.ndarray, q: np.ndarray, cap: np.ndarray) -> np.ndarray:
    u = (y[:, None] - q) / cap[:, None]
    return np.maximum(QLEVELS * u, (QLEVELS - 1.0) * u).mean(1)


def select_epoch_and_calibrate(b, train_df: pd.DataFrame, cfg: E034Config, use_physics: bool,
                               extra_cols: Sequence[str]) -> Tuple[int, Dict[int, Dict[str, float]],
                                                                   Dict[str, object], PointCalib]:
    """Strictly nested inner block (+-48h purge) -> best_epoch + CQR/Bayes/alpha_g calibration."""
    iss = pd.to_datetime(train_df[ISSUE_COL])
    dt = pd.to_datetime(train_df["forecast_kst_dtm"])
    in_va = (iss >= iss.max() - pd.Timedelta(days=INNER_VAL_DAYS)).to_numpy()
    first_va = dt[in_va].min()
    in_tr = (dt < first_va - pd.Timedelta(hours=PURGE_H)).to_numpy() & ~in_va
    min_ep = min(MIN_EPOCH, max(1, cfg.max_epochs // 2))
    y_o, gid_o, valid_o, *_ = _label_arrays(train_df.reset_index(drop=True), b.outage_flags, cfg.alpha_low)
    ns = annual_ns(y_o, gid_o, valid_o)
    info: Dict[str, object] = {"inner_val_from": str(first_va), "n_inner_tr": int(in_tr.sum()),
                               "n_inner_va": int(in_va.sum())}
    if in_tr.sum() < 2000 or in_va.sum() < 500:
        return (max(min_ep, cfg.max_epochs // 2), {}, {**info, "fallback": True},
                identity_calib(ns, "inner fallback"))
    itr = train_df.loc[in_tr]
    iva_full = train_df.loc[in_va]
    assert dt[in_tr].max() + pd.Timedelta(hours=PURGE_H) < first_va, "inner purge violated"
    iva = iva_full.drop(columns=[c for c in _FORBIDDEN if c in iva_full.columns])
    ff = prepare_e028_frames(b, itr, iva, use_physics, extra_cols)
    d_tr, d_va, _ = build_fold_days(b, ff, cfg.alpha_low)
    lab = iva_full.reset_index(drop=True)
    y_va, gid_va, valid_va, *_ = _label_arrays(lab, b.outage_flags, cfg.alpha_low)
    cap_va = np.array([CAPACITY_KWH[g] for g in gid_va])
    ev_va = valid_va & (np.nan_to_num(y_va, nan=-1.0) >= EVAL_MIN_RATIO * cap_va)
    snaps: Dict[int, np.ndarray] = {}

    def _cb(m: nn.Module, dev: torch.device, ep: int) -> Dict[str, float]:
        q = predict_e034_quantiles(m, d_va)["q"]
        snaps[ep] = q
        sc = _official_mean_score(gid_va[valid_va], y_va[valid_va], q[valid_va, MID])
        pin = float(_row_pinball(y_va[ev_va], q[ev_va], cap_va[ev_va]).mean()) if ev_va.any() else float("nan")
        cov = float(np.mean((y_va[ev_va] >= q[ev_va, 1]) & (y_va[ev_va] <= q[ev_va, -2]))) \
            if ev_va.any() else float("nan")
        return {"score": sc, "pinball": pin, "cov80": cov}

    _, hist = train_q19(d_tr, ff.curves, cfg.max_epochs, cfg.seeds[0], w_wind=cfg.w_wind,
                        w_sficr=cfg.w_sficr, alpha_low=cfg.alpha_low, lam=cfg.lam, device=cfg.device,
                        eval_cb=_cb)
    ok = {e: r for e, r in hist.items() if e >= min_ep}
    if not ok:
        best = cfg.max_epochs
    elif cfg.select_by == "pinball":
        best = min(ok, key=lambda e: (ok[e]["pinball"], e))
    else:
        best = max(ok, key=lambda e: (ok[e]["score"], -e))
    best = int(best)
    q_best = snaps.get(best, snaps[max(snaps)])
    calib = fit_point_calibration(y_va, gid_va, valid_va, q_best, ns)
    return best, hist, info, calib


def _dist_store(ctx) -> List[Dict[str, object]]:
    if not hasattr(ctx, "dist_store") or ctx.dist_store is None:
        ctx.dist_store = []
    return ctx.dist_store


def make_fp_e034(ctx, cfg: E034Config, use_physics: bool = True,
                 extra_cols: Optional[Sequence[str]] = None, store_dist: bool = True) -> Callable:
    """Reusable fit_predict(train_df, val_df) -> calibrated Bayes point kWh (run_dual_gate_experiment).

    Side effect (store_dist): appends {"fold", "keys", "q", "q_cal", "point"} to ctx.dist_store in
    call order (Gate A first, then the 12 Gate B folds under run_dual_gate_experiment).
    """
    from src.stage3_batch2 import _finalize
    b = ctx.bctx
    extra = list(extra_cols) if extra_cols is not None else []
    fold_diag = ctx.diag.setdefault("e034", [])

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        for col in _FORBIDDEN:
            assert col not in val_df.columns, f"LEAK: '{col}' visible in val_df"
        t0 = time.perf_counter()
        best_ep, hist, inner, calib = select_epoch_and_calibrate(b, train_df, cfg, use_physics, extra)
        ff = prepare_e028_frames(b, train_df, val_df, use_physics, extra)
        keys = val_df[["forecast_kst_dtm", "group_id"]].reset_index(drop=True)
        assert (pd.to_datetime(ff.va["forecast_kst_dtm"]).to_numpy() ==
                pd.to_datetime(keys["forecast_kst_dtm"]).to_numpy()).all() and \
            (ff.va["group_id"].to_numpy() == keys["group_id"].to_numpy()).all(), "fold prep reordered val rows"
        d_tr, d_va, w_info = build_fold_days(b, ff, cfg.alpha_low)
        models = [train_q19(d_tr, ff.curves, best_ep, seed, w_wind=cfg.w_wind, w_sficr=cfg.w_sficr,
                            alpha_low=cfg.alpha_low, lam=cfg.lam, device=cfg.device)[0]
                  for seed in cfg.seeds]
        pr = predict_e034_quantiles(models, d_va)
        q = pr["q"]
        assert q.shape == (len(val_df), N_Q) and np.isfinite(q).all()
        assert np.all(np.diff(q, axis=1) >= 0), "quantile crossing in outer prediction"
        gid = keys["group_id"].to_numpy()
        point, q_cal = apply_point_calibration(q, gid, calib)
        out = _finalize(point, ff.va)
        if store_dist:
            _dist_store(ctx).append({"fold": len(fold_diag) + 1, "keys": keys, "q": q, "q_cal": q_cal,
                                     "point": out})
        rec = {"n_val": int(len(out)), "n_days_tr": int(len(d_tr.X)), "n_days_va": int(len(d_va.X)),
               "d_in": int(d_tr.X.shape[2]), "n_feats": len(ff.feats), "best_epoch": best_ep,
               "inner_hist": {str(k): {kk: round(float(vv), 5) for kk, vv in v.items()} for k, v in hist.items()},
               "inner": inner, "fold": ff.info, "weights": w_info,
               "calib": {"alpha_g": calib.alpha_g,
                         "delta_k_over_C": {g: np.round(calib.deltas[g] / CAPACITY_KWH[g], 5).tolist()
                                            for g in TARGET_COLS},
                         "ns": {g: [round(x, 2) for x in v] for g, v in calib.ns.items()}, **calib.diag},
               "val_sigma_mean": round(float(np.mean(pr["s"])), 4),
               "val_pi90_width_over_C": round(float(np.mean((q[:, -1] - q[:, 0]) / CAP_VEC[d_va.row_g])), 4),
               "sec": round(time.perf_counter() - t0, 1)}
        fold_diag.append(rec)
        inner_sc = {k: v.get("score") for k, v in rec["inner_hist"].items()}
        print(f"[E034] fold#{len(fold_diag)} days tr={rec['n_days_tr']} va={rec['n_days_va']} "
              f"D_in={rec['d_in']} best_ep={best_ep} inner={inner_sc} alpha_g={calib.alpha_g} "
              f"PI90/C={rec['val_pi90_width_over_C']} ({rec['sec']}s)", flush=True)
        return out

    return fit_predict


# ---------------------------------------------------------------------------
# 7. Distribution frames + diagnostics
# ---------------------------------------------------------------------------

def dist_frame(entries: Sequence[Dict[str, object]], ref: pd.DataFrame) -> pd.DataFrame:
    """ref (forecast_kst_dtm, group_id, target_kwh) LEFT-joined with stored q -> q05..q95."""
    parts = [pd.concat([e["keys"].reset_index(drop=True), pd.DataFrame(e["q"], columns=Q_COLS)], axis=1)
             for e in entries]
    d = pd.concat(parts, ignore_index=True)
    assert not d.duplicated(["forecast_kst_dtm", "group_id"]).any(), "duplicate dist rows"
    out = ref[["forecast_kst_dtm", "group_id", "target_kwh"]].reset_index(drop=True).merge(
        d, on=["forecast_kst_dtm", "group_id"], how="left", validate="one_to_one")
    assert len(out) == len(ref) and out[Q_COLS].notna().all().all(), "dist store incomplete"
    assert np.all(np.diff(out[Q_COLS].to_numpy(), axis=1) >= 0), "crossing in saved dist"
    return out


def dist_diagnostics(df: pd.DataFrame, outage_flags: pd.DataFrame) -> Dict[str, object]:
    from src.stage3_batch2 import _outage_mask
    y = df["target_kwh"].to_numpy(dtype=np.float64)
    gid = df["group_id"].to_numpy()
    cap = np.array([CAPACITY_KWH[g] for g in gid])
    valid = np.isfinite(y) & ~_outage_mask(df, outage_flags)
    ev = valid & (np.nan_to_num(y, nan=-1.0) >= EVAL_MIN_RATIO * cap)
    q = df[Q_COLS].to_numpy()
    if not ev.any():
        return {}
    cov = (y[ev, None] <= q[ev]).mean(0)
    return {"n_eval": int(ev.sum()),
            "pinball_over_C": round(float(_row_pinball(y[ev], q[ev], cap[ev]).mean()), 5),
            "cov_err_mean": round(float(np.mean(np.abs(cov - QLEVELS))), 4),
            "coverage": {c: round(float(v), 4) for c, v in zip(Q_COLS, cov)},
            "pi90_cov": round(float(np.mean((y[ev] >= q[ev, 0]) & (y[ev] <= q[ev, -1]))), 4),
            "pi90_width_over_C": round(float(np.mean((q[ev, -1] - q[ev, 0]) / cap[ev])), 4),
            "q50_score": round(_official_mean_score(gid[valid], y[valid], q[valid, MID]), 5)}


# ---------------------------------------------------------------------------
# 8. Selftest (synthetic, no data access)
# ---------------------------------------------------------------------------

def run_selftest(device: str = "cpu") -> Dict[str, object]:
    from src.cycle2_neural import NeuralTabularPreprocessor
    from src.cycle3_seq_neural import full_support_omegas
    from src.cycle4_phys_e2e import _synthetic_curves, _synthetic_frame
    t0 = time.perf_counter()
    curves = _synthetic_curves()
    rng = np.random.default_rng(1)
    dev = _device(device)

    # (i) DifferentiablePowerCurve == smooth_power_curve, and pinball+SFICR grads reach v_hat & sigma
    dpc = DifferentiablePowerCurve(curves).double()
    v = rng.uniform(-2.0, 30.0, size=(300, N_GROUPS))
    s = rng.uniform(0.0, 4.0, size=(300, N_GROUPS))
    ref = np.stack([smooth_power_curve(curves[g], v[:, g], s[:, g]) for g in range(N_GROUPS)], 1)
    pc_err = float(np.max(np.abs(dpc(torch.from_numpy(v), torch.from_numpy(s)).numpy() - ref)))
    assert pc_err < 1e-4, f"PC mismatch {pc_err}"
    vt = torch.tensor(rng.uniform(5.0, 11.0, size=(64, N_GROUPS)), requires_grad=True)
    sgt = torch.tensor(rng.uniform(0.5, 2.0, size=(64, N_GROUPS)), requires_grad=True)
    p = dpc(vt, sgt)
    Ct = torch.from_numpy(CAP_VEC).view(1, N_GROUPS)
    yt = torch.from_numpy(np.broadcast_to(0.6 * CAP_VEC, (64, N_GROUPS)).copy())
    c0 = np.concatenate([[0.0], _init_gaps().cumsum()])
    r = torch.from_numpy(c0 - c0[MID])                                    # init residual offsets (19,)
    qt = p.unsqueeze(-1) + Ct.unsqueeze(-1) * r
    taus64 = torch.from_numpy(QLEVELS)
    (masked_pinball(qt, yt, Ct, torch.ones_like(yt), taus64)
     + smooth_ficr_torch_loss(qt[..., MID], yt, Ct, lam=LAMBDA_DEFAULT, s=S_SCHEDULE[0])).backward()
    gv, gs = float(vt.grad.abs().sum()), float(sgt.grad.abs().sum())
    assert gv > 0 and gs > 0 and np.isfinite(gv) and np.isfinite(gs), (gv, gs)

    # (ii) masked pinball == numpy reference (alpha_low weighting on y < 0.1C cells)
    Yn = rng.uniform(0, 1, size=(4, 5, N_GROUPS)) * CAP_VEC * np.where(rng.uniform(size=(4, 5, N_GROUPS)) < .3, .05, 1)
    Mn = (rng.uniform(size=Yn.shape) < 0.8).astype(np.float64)
    Qn = np.sort(rng.uniform(0, 1, size=Yn.shape + (N_Q,)), -1) * CAP_VEC[:, None]
    PWt = pinball_weights(torch.from_numpy(Yn), torch.from_numpy(Mn), Ct.view(1, 1, -1), 0.25)
    got_pin = float(masked_pinball(torch.from_numpy(Qn), torch.from_numpy(Yn), Ct.view(1, 1, -1), PWt, taus64))
    wref = Mn * np.where(Yn >= EVAL_MIN_RATIO * CAP_VEC, 1.0, 0.25)
    u = (Yn[..., None] - Qn) / CAP_VEC[:, None]
    ref_pin = float((np.maximum(QLEVELS * u, (QLEVELS - 1) * u).mean(-1) * wref).sum() / wref.sum())
    assert abs(got_pin - ref_pin) < 1e-12, (got_pin, ref_pin)

    # (iii) assembly + masks on the synthetic frame (2022 G3 masked, SCADA gaps)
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
    v_sc[(gid == TARGET_COLS[2]) & (rng.uniform(size=len(df)) < 0.5)] = np.nan
    wind_ok = np.isfinite(v_sc)
    wind_ok[9] = False
    days = assemble_phys_days(df, x, anchor, dens, y, wN, wF, valid, v_sc, wind_ok)
    assert days.M[days.issues < np.datetime64("2022-12-30T13:00:00"), :, 2].sum() == 0, "2022 G3 masked"
    tt = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)  # noqa: E731
    C = tt(CAP_VEC).view(1, 1, N_GROUPS)
    taus = tt(QLEVELS)

    # (iv) zero-init: q50 == clip(PC~(anchor*dens, sigma0*dens)) == E028 zero-init; structural non-crossing
    torch.manual_seed(0)
    m0 = PhysE2EQuantileSeqNet(days.X.shape[2], curves).to(dev)
    p0 = predict_e034_quantiles(m0, days)
    ref0 = np.empty(len(df))
    for gi, g in enumerate(TARGET_COLS):
        mk = gid == g
        ref0[mk] = smooth_power_curve(curves[gi], np.clip(anchor[mk], 0, V_MAX) * dens[mk], SIGMA0 * dens[mk])
    ref0 = np.clip(ref0, 0, CAP_VEC[days.row_g])
    z_err = float(np.max(np.abs(p0["q"][:, MID] - ref0) / CAP_VEC[days.row_g]))
    assert z_err < 1e-5, f"zero-init q50 != physics anchor ({z_err})"
    m1 = PhysE2EQuantileSeqNet(days.X.shape[2], curves).to(dev)
    with torch.no_grad():
        nn.init.normal_(m1.head[-1].weight, std=0.5)                    # aggressive random head
        m1.head[-1].bias.normal_(0.0, 3.0)
    _, _, _, q_raw = m1(tt(days.X), tt(days.A), tt(days.DN))
    min_diff = float(q_raw.diff(dim=-1).min())
    assert min_diff >= 0.0, f"structural non-crossing violated: {min_diff}"
    assert float(q_raw.min()) >= 0 and bool((q_raw <= C.unsqueeze(-1) + 1e-3).all())

    # (v) gradient routing + masks: label-masked cells -> zero q grad; fully masked -> zero v/s grad
    with torch.no_grad():
        nn.init.normal_(m1.head[-1].weight, std=0.01)
        m1.head[-1].bias.copy_(PhysE2EQuantileSeqNet(days.X.shape[2], curves).head[-1].bias)
    v_h, s_h, p_h, q_h = m1(tt(days.X), tt(days.A), tt(days.DN))
    for t_ in (v_h, s_h, q_h):
        t_.retain_grad()
    loss, parts = q19_loss(v_h, s_h, q_h, tt(days.Y), C, tt(days.WN), tt(days.WF), tt(days.M), tt(days.VS),
                           tt(days.MW), taus, LAMBDA_DEFAULT, S_SCHEDULE[0], W_WIND_DEFAULT, W_SFICR_DEFAULT,
                           ALPHA_LOW_DEFAULT)
    loss.backward()
    gq, gvv, gss = (t_.grad.cpu().numpy() for t_ in (q_h, v_h, s_h))
    assert np.all(gq[days.M == 0] == 0), "label-masked cells must have zero quantile gradient"
    assert np.abs(gq[days.M == 1]).sum() > 0
    both0 = (days.M == 0) & (days.MW == 0)
    assert both0.any() and np.all(gvv[both0] == 0) and np.all(gss[both0] == 0)
    w_only = (days.M == 0) & (days.MW == 1)
    assert w_only.any() and np.abs(gvv[w_only]).sum() > 0, "SCADA aux must reach v_hat on wind-only cells"
    assert np.abs(gvv).sum() > 0 and np.abs(gss).sum() > 0
    assert all(torch.isfinite(q.grad).all() for q in m1.parameters() if q.grad is not None)
    Y2, VS2 = days.Y.copy(), days.VS.copy()
    Y2[days.M == 0], VS2[days.MW == 0] = 1e4, 99.0
    loss2, _ = q19_loss(v_h.detach(), s_h.detach(), q_h.detach(), tt(Y2), C, tt(days.WN), tt(days.WF),
                        tt(days.M), tt(VS2), tt(days.MW), taus, LAMBDA_DEFAULT, S_SCHEDULE[0],
                        W_WIND_DEFAULT, W_SFICR_DEFAULT, ALPHA_LOW_DEFAULT)
    assert abs(float(loss2) - float(loss)) < 1e-6, (float(loss2), float(loss))

    # (vi) CPU determinism + training moves the distribution + non-crossing after training
    ma, _ = train_q19(days, curves, 3, seed=42, device=device, batch_size=8)
    mb, _ = train_q19(days, curves, 3, seed=42, device=device, batch_size=8)
    pa, pb = predict_e034_quantiles(ma, days), predict_e034_quantiles(mb, days)
    det = max(float(np.max(np.abs(pa[k] - pb[k]))) for k in ("q", "v", "s", "p"))
    assert det == 0.0 or (dev.type == "cuda" and det < 1e-3), f"determinism failed: {det}"
    assert np.isfinite(pa["q"]).all() and np.max(np.abs(pa["q"] - p0["q"])) > 0
    assert np.all(np.diff(pa["q"], axis=1) >= 0)
    pm = predict_e034_quantiles([ma, m0], days)
    assert np.all(np.diff(pm["q"], axis=1) >= 0), "seed-averaged quantiles crossed"

    # (vii) point calibration path (CQR -> Bayes -> alpha_g) on synthetic quantiles
    ok = valid & np.isfinite(y)
    ns = annual_ns(y, gid, ok)
    calib = fit_point_calibration(y, gid, ok, pa["q"], ns)
    pt, q_cal = apply_point_calibration(pa["q"], gid, calib)
    assert pt.shape == (len(df),) and np.all(pt >= 0) and np.all(pt <= CAP_VEC[days.row_g] + 1e-9)
    assert np.all(np.diff(q_cal, axis=1) >= -1e-9)

    # (viii) F9 token guard + attach
    import tempfile
    f9 = pd.DataFrame({"forecast_kst_dtm": df["forecast_kst_dtm"].drop_duplicates().to_numpy()})
    f9["gfs_prmsl_W_minus_E"] = rng.normal(size=len(f9))
    f9["mos_v_hat"] = 1.0
    with tempfile.TemporaryDirectory() as td:                 # nothing written under runs/
        path = os.path.join(td, "f9.parquet")
        f9.to_parquet(path, index=False)
        lf = load_f9(path)
    assert lf is not None and lf[2] == ["gfs_prmsl_W_minus_E"], lf[2] if lf else None
    df9, new = attach_f9(df, *lf)
    assert new == ["gfs_prmsl_W_minus_E"] and len(df9) == len(df) and df9[new[0]].notna().all()
    assert (df9["forecast_kst_dtm"].to_numpy() == df["forecast_kst_dtm"].to_numpy()).all()

    dt = time.perf_counter() - t0
    print(f"[selftest] PASS in {dt:.2f}s | device={dev} | PC err64={pc_err:.2e} | grad|v|={gv:.3e} "
          f"grad|s|={gs:.3e} | pinball ref err={abs(got_pin - ref_pin):.1e} | zero-init q50 err={z_err:.1e} "
          f"| min dq (random head)={min_diff:.3e} | loss={float(loss):.5f} (pin {float(parts[0]):.5f} "
          f"sficr {float(parts[1]):.5f} wind {float(parts[2]):.4f}) | alpha_g={calib.alpha_g} "
          f"| det_diff={det:.1e}", flush=True)
    return {"device": str(dev), "pc_err": pc_err, "z_err": z_err, "min_dq": min_diff, "det_diff": det,
            "loss": float(loss), "sec": round(dt, 2)}


# ---------------------------------------------------------------------------
# 9. Checkpoint / driver
# ---------------------------------------------------------------------------

def _load_json(path) -> Dict[str, object]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("meta", {})
        data.setdefault("experiments", {})
        return data
    return {"meta": {}, "experiments": {}}


def _save_result(key: str, rec: Dict[str, object], meta: Dict[str, object]) -> None:
    """Atomic merge-write: re-read the shared Cycle 5 JSON right before replacing it."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_json(RESULT_JSON_PATH)
    data["experiments"][key] = rec
    data["meta"].setdefault("E034", {}).update(meta)
    tmp = RESULT_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                              default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def exp_key(cfg: E034Config) -> str:
    k = BASE_KEY
    if abs(cfg.w_wind - W_WIND_DEFAULT) > 1e-12:
        k += f"_ww{cfg.w_wind:g}".replace(".", "p")
    if abs(cfg.w_sficr - W_SFICR_DEFAULT) > 1e-12:
        k += f"_wsf{cfg.w_sficr:g}".replace(".", "p")
    if abs(cfg.alpha_low - ALPHA_LOW_DEFAULT) > 1e-12:
        k += f"_alow{cfg.alpha_low:g}".replace(".", "p")
    if cfg.select_by != "score":
        k += f"_sel{cfg.select_by}"
    if not cfg.use_f9:
        k += "_nof9"
    return k


def build_e034_context(cfg: E034Config, rebuild_base: bool = False):
    """E028 context (cycle2 F5 stateless) + optional F9 ridge cols -> (ctx, extra_cols, f9_info)."""
    from src.cycle3_seq_neural import _build_context
    from src.cycle4_phys_e2e import _feat_mod
    fm = _feat_mod(False)
    ctx = _build_context(cfg.seeds, fm, rebuild_base)
    extra = list(fm.cols)
    f9_info: Dict[str, object] = {"requested": cfg.use_f9, "path": str(F9_CACHE_PATH), "used": False}
    if cfg.use_f9:
        lf = load_f9()
        if lf is None:
            print(f"[E034][F9] WARNING: {F9_CACHE_PATH} not found -> running WITHOUT F9", flush=True)
        else:
            ctx.bctx.base, new = attach_f9(ctx.bctx.base, *lf)
            extra += [c for c in new if c not in extra]
            f9_info.update(used=bool(new), keys=lf[1], cols=new)
    ctx.dist_store = []
    return ctx, fm, extra, f9_info


def run_e034(cfg: E034Config, smoke: bool = False, force: bool = False,
             rebuild_base: bool = False) -> Dict[str, object]:
    from src.stage3_batch2 import CLEAN, run_gate_a_only
    from src.stage4_experiments import e012_use_physics
    from src.validate import run_dual_gate_experiment

    st = run_selftest("cpu")
    key = exp_key(cfg)
    if not smoke and not force and key in _load_json(RESULT_JSON_PATH)["experiments"]:
        print(f"[skip] {key} already in {RESULT_JSON_PATH} (use --force to re-run)", flush=True)
        return {"skipped": key}
    if smoke:
        cfg = E034Config(seeds=cfg.seeds[:1], max_epochs=SMOKE_EPOCHS, w_wind=cfg.w_wind,
                         w_sficr=cfg.w_sficr, alpha_low=cfg.alpha_low, lam=cfg.lam, device=cfg.device,
                         use_f9=cfg.use_f9, select_by=cfg.select_by)
    ctx, fm, extra, f9_info = build_e034_context(cfg, rebuild_base)
    use_phys, why = e012_use_physics(smoke=smoke)
    fp = make_fp_e034(ctx, cfg, use_physics=use_phys, extra_cols=extra)
    desc = (f"E2E 24h seq (MS-Conv + 2L BiGRU128) -> (v_hat, sigma) -> differentiable GH PC + "
            f"non-crossing 19-quantile residual head; pinball + {cfg.w_sficr} x SFICR(q50) + "
            f"{cfg.w_wind} x SCADA-wind aux (train only); alpha_low={cfg.alpha_low}; point = inner CQR "
            f"-> Bayes -> alpha_g; {fm.source}{' + F9 ridge' if f9_info['used'] else ''}")
    t0 = time.perf_counter()
    if smoke:
        ga = run_gate_a_only(ctx.bctx.base, ctx.bctx.outage_flags, fp,
                             f"{key} [SMOKE seed {cfg.seeds[0]}, {SMOKE_EPOCHS} ep]")
        from src.validate import make_holdout_split
        e = ctx.dist_store[0]
        hold = ctx.bctx.base.loc[make_holdout_split(ctx.bctx.base).val_mask,
                                 ["forecast_kst_dtm", "group_id", "target_kwh"]]
        dd = dist_diagnostics(dist_frame([e], hold), ctx.bctx.outage_flags)
        print(f"[SMOKE done] {key} in {time.perf_counter() - t0:.1f}s | Gate A Full="
              f"{ga['full']['overall']['score']:.4f} Clean={ga[CLEAN]['overall']['score']:.4f} | dist "
              f"{ {k: v for k, v in dd.items() if k != 'coverage'} } (no files written)", flush=True)
        return {"smoke": True, "key": key}

    print(f"\n[start] {key}: {desc} | seeds={list(cfg.seeds)}", flush=True)
    ctx.dist_store = []
    res = run_dual_gate_experiment(ctx.bctx.base, ctx.bctx.outage_flags, fp, f"{key}: {desc}")
    elapsed = time.perf_counter() - t0
    store = ctx.dist_store
    assert len(store) == 13, f"expected 1 holdout + 12 CV dist entries, got {len(store)}"
    dist_hold = dist_frame(store[:1], res["holdout_pred"])
    dist_cv = dist_frame(store[1:], res["cv_oof"])
    OOFS_DIR.mkdir(parents=True, exist_ok=True)
    paths = {"dist_holdout": OOFS_DIR / f"dist_{key}_holdout.parquet",
             "dist_cv": OOFS_DIR / f"dist_{key}_cv.parquet",
             "oof_holdout": OOFS_DIR / f"oof_{key}_holdout.parquet",
             "oof_cv": OOFS_DIR / f"oof_{key}_cv.parquet"}
    dist_hold.to_parquet(paths["dist_holdout"], index=False)
    dist_cv.to_parquet(paths["dist_cv"], index=False)
    res["holdout_pred"].to_parquet(paths["oof_holdout"], index=False)
    res["cv_oof"].to_parquet(paths["oof_cv"], index=False)
    folds = ctx.diag.get("e034", [])
    rec = {
        "gate_a": res["gate_a"],
        "gate_b": res["gate_b"],
        "dist_diag": {"holdout": dist_diagnostics(dist_hold, ctx.bctx.outage_flags),
                      "cv": dist_diagnostics(dist_cv, ctx.bctx.outage_flags)},
        "run_info": {
            "desc": desc, "use_physics": use_phys, "e012_feature_source": why,
            "features": fm.source, "extra_cols": extra, "f9": f9_info,
            "quantile_levels": QLEVELS.tolist(), "dist_columns": Q_COLS,
            "dist_note": "RAW seed-averaged model quantiles (no CQR); per-fold CQR deltas in folds[].calib",
            "config": {"seeds": list(cfg.seeds), "max_epochs": cfg.max_epochs, "w_wind": cfg.w_wind,
                       "w_sficr": cfg.w_sficr, "alpha_low": cfg.alpha_low, "lam": cfg.lam,
                       "select_by": cfg.select_by, "s_schedule": list(S_SCHEDULE), "nll_coef": NLL_COEF,
                       "huber_beta": HUBER_BETA, "d_model": D_MODEL, "gru_hidden": GRU_HIDDEN,
                       "dropout": DROPOUT, "lr": LR, "batch_days": BATCH_DAYS, "sigma0": SIGMA0,
                       "gap0": GAP0, "inner_val_days": INNER_VAL_DAYS, "purge_h": PURGE_H,
                       "alpha_shrink_grid": list(ALPHA_SHRINK_GRID)},
            "best_epoch_per_fold": [f["best_epoch"] for f in folds],
            "folds": folds,
            "paths": {k: str(v) for k, v in paths.items()},
            "elapsed_sec": round(elapsed, 1),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    _save_result(key, rec, {"module": "src/cycle5_dist_neural.py", "spec": "cycle5_design_spec.md §2.3 E034",
                            "selftest": st, "last_key": key})
    print(f"[done] {key} in {elapsed:.1f}s | Gate A Full={res['gate_a']['full']['overall']['score']:.4f} "
          f"Clean={res['gate_a'][CLEAN]['overall']['score']:.4f} | Gate B Full="
          f"{res['gate_b']['full']['overall']['score']:.4f} Clean={res['gate_b'][CLEAN]['overall']['score']:.4f}"
          f" | dist A pinball/C={rec['dist_diag']['holdout'].get('pinball_over_C')} "
          f"cov_err={rec['dist_diag']['holdout'].get('cov_err_mean')}", flush=True)
    return rec


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=str, default="42,2024,2026")
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--w-wind", type=float, default=W_WIND_DEFAULT)
    ap.add_argument("--w-sficr", type=float, default=W_SFICR_DEFAULT)
    ap.add_argument("--alpha-low", type=float, default=ALPHA_LOW_DEFAULT)
    ap.add_argument("--lam", type=float, default=LAMBDA_DEFAULT)
    ap.add_argument("--select-by", choices=["score", "pinball"], default="score")
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto")
    ap.add_argument("--no-f9", action="store_true")
    ap.add_argument("--rebuild-base", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        run_selftest("cpu")
        return
    seeds = tuple(int(s) for s in a.seeds.split(",") if s.strip())
    cfg = E034Config(seeds=seeds, max_epochs=a.max_epochs, w_wind=a.w_wind, w_sficr=a.w_sficr,
                     alpha_low=a.alpha_low, lam=a.lam, device=a.device, use_f9=not a.no_f9,
                     select_by=a.select_by)
    run_e034(cfg, smoke=a.smoke, force=a.force, rebuild_base=a.rebuild_base)


if __name__ == "__main__":
    main()
