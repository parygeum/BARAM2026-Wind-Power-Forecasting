"""Cycle 2 E019: Direct Smooth-FICR + Huber custom objective for the E-res stage-2 (spec §4.3).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference baseline: E014_eres_f346 (artifacts/stage4_experiments.json, read-only)
                     Gate A Clean 0.6496 / Gate B Clean 0.6417   (Clean = excl_partial_outage)
 Single change (D009): stage-2 objective  LightGBM regression_l1  ->  Smooth-FICR + Huber.
                     Features, E-res residual structure (init_score = base_kwh), row filters
                     (D024/D025 + D028), group weights w_g=(N_max/N_g)^0.5, LightGBM tree
                     hyper-parameters (_lgb_params) and seeds are byte-for-byte the E014 ones
                     (stage4_experiments._eres_prepare is reused unchanged).

 [A] Objective (normalised units; sample i, group g, p_i = raw score incl. init_score [kWh])
       e = (p - y)/C_g,  a = sqrt(e^2 + eps^2)                       eps   = 1e-3
       phi(a) = sig((a-0.06)/s) + 3 sig((a-0.08)/s)                   4 - phi -> pi(a) as s -> 0
       h_delta(e) = Huber                                             delta = 0.06
       L_i = lam/2 * wN_i * h_delta(e_i) + (1-lam)/2 * wF_i * phi(a_i)
       wN_i = 1/N_g, wF_i = y_i/(4 S_g)  (train-fold rows, y >= 0.1C), each rescaled to mean 1
              over the training rows, then multiplied by the E014 weight w_g (spec §4.3).
       grad(p)       = dL/dp            (exact, chain rule de/dp = 1/C_g)
       exact_hess(p) = d2L/dp2          (exact; non-convex for a > 0.06)
       gn_hess(p)    = Gauss-Newton PSD surrogate (DEFAULT):
                       1/C^2 [lam/2 wN max(1[|e|<=delta], eta) + (1-lam)/2 wF phi'(a)/a], eta=0.05
       --exact-hess  -> max(exact_hess, 1/C^2 * lam/2 * wN * eta)   (floored)
       LightGBM conditioning: grad/hess are multiplied by OBJ_SCALE = 2*C_REF^2 (one global
       constant, identical for every group -> Newton steps in kWh, Huber hess ~ lam*wN ~ O(1) per
       row so reg_lambda / min_child_weight behave like E014 L1 hess = w).
       Temperature annealing via the objective's own call counter (1 call = 1 boosting round):
       s = 0.02 (rounds [0, n/3)) -> 0.01 ([n/3, 2n/3)) -> 0.005 ([2n/3, n)).
       Raw-score check: on the FIRST call (no tree yet) preds MUST equal init_score = base_kwh
       (asserted every fit) -> proves preds include init_score.
       lam in {0.3, 0.5, 0.7}: default 0.5; --select-lambda -> per outer fold, inner 6-fold
       purged(+-48h) month-block OOF of stage-2 on the OUTER train fold only (1 seed), official
       mean group Score on non-outage labelled rows; ties -> closest to 0.5.
       smooth_ficr_torch_loss(...) = same formula in PyTorch autograd (E020 reuse).

 [B] --selftest (no data access; also run before --smoke / full runs)
       (i)   grad, exact_hess vs central finite differences (5-point stencil, h = 1e-5 in e
             units = 1e-5*C kWh) on an e-grid x s in {0.02, 0.01, 0.005} x lam in {.3,.5,.7};
             relative error < 1e-4 (Huber kink |e| = delta excluded); gn_hess > 0.
       (ii)  s = 1e-5: 4 - phi(a) == official step price pi(a) (|a - 0.06|, |a - 0.08| >= 1e-3).
       (iii) constant-prediction toy (y ~ quantile grid of N(0.6C, 0.04C)): argmin_c mean L
             (lam=0.5, s=0.005) within +-0.5%C of argmax_c official Score (src.metrics).
       (iv)  LightGBM mini fit with init_score: first-call preds == init_score, last-call preds
             == init_score + booster.predict(X, num_iteration=n-1), loss decreases.
       (+)   torch loss == numpy loss and autograd grad == analytic grad (if torch importable).

 [C] Experiment runner (dual gate, src.validate.run_dual_gate_experiment, D020)
       stage4._build_stage4_context  (stage3 base + F1/F2 + issue_dtm/F4/F6, stateless)
       [--features-c2]  src.cycle2_features (E017, optional) contract:
             E017_ADOPTED_COLS (or ADOPTED_COLS) : list[str]  (required)
             add_cycle2_stateless_features(df)   : forecast-only columns on the full base (opt.)
             Cycle2FoldTransformer().fit(train_df) / .transform(df) / .assert_disjoint(val_df)
                                                  : fold-fit columns (PCA etc., optional)
             adopted columns are appended to base_feats -> stage-1 AND stage-2 (as F4/F6 in E014)
       fold: [c2 fold transform] -> stage4._eres_prepare(EresSpec(use_phys, add_f346=True, 'lgb'))
             -> [lambda selection] -> stage-2 Smooth-FICR LightGBM (seed avg) -> clip [0, C]
       Checkpoint runs/cycle2/metrics/cycle2_experiments.json (atomic .tmp -> replace, re-read and
       merged right before every write so other Cycle 2 keys are never clobbered; finished keys
       skipped unless --force). OOF: runs/cycle2/oofs/oof_{key}_{holdout,cv}.parquet.
       Keys: E019_smooth_ficr[_lamsel | _lam0p3 | _lam0p7][_exacthess][_c2]
       --smoke: selftest + Gate A only, first seed, 200 trees, checkpoint untouched (D030).

 Leakage boundary
   - Everything fold-fitted (FoldPhysics, F3, stage-1 nested OOF, N_g/S_g/omegas, lambda) uses
     train_df rows only; val_df never carries target_kwh / capacity_factor (guard asserted in
     _eres_prepare). SCADA never becomes an input column (inherited from E014).
   - No early stopping, no validation-based tuning: lambda comes from inner OOF of train_df.
   - Monotone constraints are NOT passed (E014 L1 could not use them -> parity, D009).

 Applied decisions: D001 D002 D004 D008 D009 D014 D018 D019 D020 D022 D024 D025 D026 D028
                    D029 D030 D031

 Run:
   python -m src.smooth_ficr --selftest
   python -m src.smooth_ficr --smoke                         # pre-flight (Gate A, 1 seed, 200 trees)
   python -m src.smooth_ficr --seeds 42,2024,2026 --lam 0.5  # E019_smooth_ficr (dual gate)
   python -m src.smooth_ficr --select-lambda                 # E019_smooth_ficr_lamsel
   python -m src.smooth_ficr --exact-hess --force            # E019_smooth_ficr_exacthess
   python -m src.smooth_ficr --features-c2                   # E019_smooth_ficr_c2 (needs E017)
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, CAPACITY_KWH, EVAL_MIN_RATIO, ROOT_DIR, TARGET_COLS
from src.metrics import evaluate_group

# ---------------------------------------------------------------------------
# 0. Constants / paths (spec §1: Cycle 2 outputs only under runs/cycle2)
# ---------------------------------------------------------------------------

CYCLE2_DIR = ROOT_DIR / "runs" / "cycle2"
REPORTS_DIR = CYCLE2_DIR / "reports"
FIGURES_DIR = CYCLE2_DIR / "figures"
METRICS_DIR = CYCLE2_DIR / "metrics"
OOFS_DIR = CYCLE2_DIR / "oofs"
SUBMISSION_DIR = CYCLE2_DIR / "submission"
RESULT_JSON_PATH = METRICS_DIR / "cycle2_experiments.json"
STAGE4_JSON_PATH = ARTIFACTS_DIR / "stage4_experiments.json"   # read-only (E014 reference)
REF_KEY = "E014_eres_f346"
BASE_KEY = "E019_smooth_ficr"

DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)
SMOKE_N_ESTIMATORS = 200

TAU1, TAU2 = 0.06, 0.08          # FICR tiers (D001)
EPS = 1e-3                       # smooth |e|
DELTA = 0.06                     # Huber delta (D029 candidate)
ETA = 0.05                       # Gauss-Newton Huber floor
S_SCHEDULE: Tuple[float, ...] = (0.02, 0.01, 0.005)
LAMBDA_GRID: Tuple[float, ...] = (0.3, 0.5, 0.7)
LAMBDA_DEFAULT = 0.5
C_REF = max(CAPACITY_KWH.values())
OBJ_SCALE = 2.0 * C_REF ** 2     # global LightGBM conditioning constant (same for all groups)
INIT_CHECK_RTOL = 1e-9


# ---------------------------------------------------------------------------
# 1. Smooth-FICR + Huber: loss, exact derivatives, Gauss-Newton surrogate
# ---------------------------------------------------------------------------

def _sig(x: np.ndarray) -> np.ndarray:
    """Overflow-free logistic sigmoid."""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def temperature(it: int, n_rounds: int, schedule: Sequence[float] = S_SCHEDULE) -> float:
    """Annealed s for boosting round `it` (0-based): equal thirds 0.02 -> 0.01 -> 0.005."""
    k = min(len(schedule) - 1, (int(it) * len(schedule)) // max(int(n_rounds), 1))
    return float(schedule[k])


def phi_and_derivs(a: np.ndarray, s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """phi(a), phi'(a), phi''(a) of the sigmoid step penalty."""
    s1 = _sig((a - TAU1) / s)
    s2 = _sig((a - TAU2) / s)
    q1, q2 = s1 * (1.0 - s1), s2 * (1.0 - s2)
    phi = s1 + 3.0 * s2
    d1 = (q1 + 3.0 * q2) / s
    d2 = (q1 * (1.0 - 2.0 * s1) + 3.0 * q2 * (1.0 - 2.0 * s2)) / (s * s)
    return phi, d1, d2


def step_price(a: np.ndarray) -> np.ndarray:
    """Official FICR unit price pi(a) (D001)."""
    a = np.asarray(a, dtype=np.float64)
    return np.where(a <= TAU1, 4.0, np.where(a <= TAU2, 3.0, 0.0))


def huber(e: np.ndarray, delta: float = DELTA) -> np.ndarray:
    ae = np.abs(e)
    return np.where(ae <= delta, 0.5 * e * e, delta * (ae - 0.5 * delta))


def _e_a(p, y, C, eps):
    e = (np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)) / C
    return e, np.sqrt(e * e + eps * eps)


def smooth_ficr_loss(p, y, C, wN, wF, lam: float = LAMBDA_DEFAULT, s: float = S_SCHEDULE[-1],
                     eps: float = EPS, delta: float = DELTA) -> np.ndarray:
    """Per-row L_i = lam/2 wN h_delta(e) + (1-lam)/2 wF phi(a)  (normalised units)."""
    e, a = _e_a(p, y, C, eps)
    phi, _, _ = phi_and_derivs(a, s)
    return 0.5 * lam * wN * huber(e, delta) + 0.5 * (1.0 - lam) * wF * phi


def grad(p, y, C, wN, wF, lam: float = LAMBDA_DEFAULT, s: float = S_SCHEDULE[-1],
         eps: float = EPS, delta: float = DELTA) -> np.ndarray:
    """Exact dL/dp [1/kWh]."""
    e, a = _e_a(p, y, C, eps)
    _, d1, _ = phi_and_derivs(a, s)
    return (0.5 * lam * wN * np.clip(e, -delta, delta)
            + 0.5 * (1.0 - lam) * wF * d1 * e / a) / C


def exact_hess(p, y, C, wN, wF, lam: float = LAMBDA_DEFAULT, s: float = S_SCHEDULE[-1],
               eps: float = EPS, delta: float = DELTA) -> np.ndarray:
    """Exact d2L/dp2 (may be negative for a > 0.06)."""
    e, a = _e_a(p, y, C, eps)
    _, d1, d2 = phi_and_derivs(a, s)
    hub = (np.abs(e) <= delta).astype(np.float64)
    fic = d2 * (e * e) / (a * a) + d1 * (eps * eps) / (a ** 3)
    return (0.5 * lam * wN * hub + 0.5 * (1.0 - lam) * wF * fic) / (C * C)


def gn_hess(p, y, C, wN, wF, lam: float = LAMBDA_DEFAULT, s: float = S_SCHEDULE[-1],
            eps: float = EPS, delta: float = DELTA, eta: float = ETA) -> np.ndarray:
    """Gauss-Newton positive surrogate: Huber floor eta + convex upper part phi'(a)/a."""
    e, a = _e_a(p, y, C, eps)
    _, d1, _ = phi_and_derivs(a, s)
    hub = np.maximum((np.abs(e) <= delta).astype(np.float64), eta)
    return (0.5 * lam * wN * hub + 0.5 * (1.0 - lam) * wF * d1 / a) / (C * C)


def hess_floor(C, wN, lam: float, eta: float = ETA) -> np.ndarray:
    """h_min used with --exact-hess: max(exact_hess, h_min)."""
    return 0.5 * lam * wN * eta / (np.asarray(C, dtype=np.float64) ** 2)


def compute_omegas(y: np.ndarray, group_ids: np.ndarray, w: Optional[np.ndarray] = None,
                   tau_ratio: float = EVAL_MIN_RATIO) -> Tuple[np.ndarray, np.ndarray]:
    """wN = 1/N_g, wF = y/(4 S_g) on train rows (y >= tau), each rescaled to mean 1, times w_g."""
    y = np.asarray(y, dtype=np.float64)
    gid = np.asarray(group_ids)
    assert np.isfinite(y).all(), "compute_omegas: non-finite labels"
    caps = pd.Series(gid).map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    assert np.isfinite(caps).all(), "compute_omegas: unknown group_id"
    ev = y >= tau_ratio * caps
    wN = np.zeros_like(y)
    wF = np.zeros_like(y)
    for g in np.unique(gid):
        m = gid == g
        N = float(ev[m].sum())
        S = float(y[m & ev].sum())
        if N <= 0 or S <= 0:
            raise ValueError(f"compute_omegas: no eval rows for {g}")
        wN[m] = 1.0 / N
        wF[m] = np.where(ev[m], y[m] / (4.0 * S), 0.0)
    wN /= wN.mean()
    wF /= wF.mean()
    if w is not None:
        w = np.asarray(w, dtype=np.float64)
        assert w.shape == y.shape and np.isfinite(w).all()
        wN, wF = wN * w, wF * w
    return wN, wF


def smooth_ficr_torch_loss(pred, y, cap, omega_n=1.0, omega_f=1.0, lam: float = LAMBDA_DEFAULT,
                           s: float = S_SCHEDULE[-1], eps: float = EPS, delta: float = DELTA,
                           reduction: str = "mean"):
    """PyTorch autograd version of smooth_ficr_loss (identical formula; E020 reuse).

    pred / y [kWh] tensors, cap = C_g (tensor or float), omega_n / omega_f per-row weights
    (e.g. torch.as_tensor(compute_omegas(...)[k])). reduction in {'mean', 'sum', 'none'}.
    """
    import torch
    e = (pred - y) / cap
    a = torch.sqrt(e * e + eps * eps)
    phi = torch.sigmoid((a - TAU1) / s) + 3.0 * torch.sigmoid((a - TAU2) / s)
    ae = e.abs()
    h = torch.where(ae <= delta, 0.5 * e * e, delta * (ae - 0.5 * delta))
    L = 0.5 * lam * omega_n * h + 0.5 * (1.0 - lam) * omega_f * phi
    if reduction == "mean":
        return L.mean()
    if reduction == "sum":
        return L.sum()
    if reduction == "none":
        return L
    raise ValueError(f"Unknown reduction {reduction}")


# ---------------------------------------------------------------------------
# 2. LightGBM custom objective (raw score incl. init_score, annealed s)
# ---------------------------------------------------------------------------

class SmoothFicrObjective:
    """Callable fobj(preds, train_data) -> (grad, hess) for lightgbm.train.

    State (call counter -> temperature) survives lightgbm.train's params deepcopy because
    __deepcopy__ returns self. One call == one boosting round.
    """

    def __init__(self, y: np.ndarray, group_ids: np.ndarray, w: np.ndarray, init_score: np.ndarray,
                 lam: float, n_rounds: int, exact: bool = False, eta: float = ETA,
                 schedule: Sequence[float] = S_SCHEDULE, eps: float = EPS, delta: float = DELTA,
                 keep_last_preds: bool = False) -> None:
        self.y = np.ascontiguousarray(np.asarray(y, dtype=np.float64))
        self.gid = np.asarray(group_ids)
        self.C = pd.Series(self.gid).map(CAPACITY_KWH).to_numpy(dtype=np.float64)
        self.wN, self.wF = compute_omegas(self.y, self.gid, w)
        self.init = np.asarray(init_score, dtype=np.float64).ravel().copy()
        assert self.init.shape == self.y.shape and np.isfinite(self.init).all()
        assert 0.0 < lam < 1.0, "lam must keep both the Huber anchor and the FICR term"
        self.lam, self.n_rounds, self.exact = float(lam), int(n_rounds), bool(exact)
        self.eta, self.schedule, self.eps, self.delta = eta, tuple(schedule), eps, delta
        self.keep_last_preds = keep_last_preds
        self.calls = 0
        self.init_check: Optional[Dict[str, float]] = None
        self.trace: List[Dict[str, float]] = []
        self.last_preds: Optional[np.ndarray] = None
        k = max(self.n_rounds, 1)
        self._trace_at = {0, k // 3, (2 * k) // 3, k - 1}

    def __deepcopy__(self, memo):  # lightgbm.train deep-copies params
        return self

    def _kw(self, s: float) -> Dict[str, object]:
        return dict(y=self.y, C=self.C, wN=self.wN, wF=self.wF, lam=self.lam, s=s,
                    eps=self.eps, delta=self.delta)

    def __call__(self, preds: np.ndarray, train_data=None) -> Tuple[np.ndarray, np.ndarray]:
        p = np.asarray(preds, dtype=np.float64).ravel()
        assert p.shape == self.y.shape, f"preds shape {p.shape} != labels {self.y.shape}"
        assert np.isfinite(p).all(), "Non-finite raw score"
        it = self.calls
        if it == 0:
            # No tree yet -> LightGBM raw score MUST be exactly init_score (= base_kwh).
            dev = float(np.max(np.abs(p - self.init)))
            tol = INIT_CHECK_RTOL * max(1.0, float(np.max(np.abs(self.init))))
            assert dev <= tol, (f"LightGBM preds do not include init_score (max|preds-init|="
                                f"{dev:.3g} > {tol:.3g})")
            self.init_check = {"max_abs_dev": dev, "max_abs_init": float(np.max(np.abs(self.init)))}
        s = temperature(it, self.n_rounds, self.schedule)
        kw = self._kw(s)
        g = grad(p, **kw)
        if self.exact:
            h = np.maximum(exact_hess(p, **kw), hess_floor(self.C, self.wN, self.lam, self.eta))
        else:
            h = gn_hess(p, eta=self.eta, **kw)
        if it in self._trace_at:
            e = np.abs(p - self.y) / self.C
            self.trace.append({
                "it": it, "s": s,
                "loss": float(np.mean(smooth_ficr_loss(p, **kw))),
                "pct_le6": round(float(np.mean(e <= TAU1)), 5),
                "pct_le8": round(float(np.mean(e <= TAU2)), 5),
                "mae_over_C": round(float(np.mean(e)), 5),
                "neg_exact_hess_frac": round(float(np.mean(exact_hess(p, **kw) < 0)), 5),
            })
        if self.keep_last_preds:
            self.last_preds = p.copy()
        self.calls += 1
        return OBJ_SCALE * g, OBJ_SCALE * h

    def summary(self) -> Dict[str, object]:
        return {"lam": self.lam, "hess": "exact_floored" if self.exact else "gauss_newton",
                "n_rounds": self.n_rounds, "calls": self.calls, "init_check": self.init_check,
                "trace": self.trace}


def fit_smooth_ficr_lgb(X_tr: pd.DataFrame, y: np.ndarray, group_ids: np.ndarray, w: np.ndarray,
                        base_tr: np.ndarray, seed: int, lam: float, n_estimators: Optional[int],
                        exact: bool, params_override: Optional[Dict[str, object]] = None):
    """lightgbm.train with the E014 tree parameters and the Smooth-FICR objective."""
    import lightgbm as lgb
    from src.stage3_batch2 import _as_init_score, _cat_feature_arg, _lgb_params

    params = _lgb_params()
    n_rounds = int(n_estimators if n_estimators else params["n_estimators"])
    params.pop("n_estimators", None)
    params.pop("objective", None)
    params.update(params_override or {})
    init = _as_init_score(base_tr)
    obj = SmoothFicrObjective(y, group_ids, w, init, lam=lam, n_rounds=n_rounds, exact=exact)
    params["objective"] = obj
    params["seed"] = int(seed)
    ds = lgb.Dataset(X_tr, label=np.asarray(y, dtype=np.float64), init_score=init,
                     categorical_feature=_cat_feature_arg(X_tr), free_raw_data=True)
    booster = lgb.train(params, ds, num_boost_round=n_rounds)
    assert obj.calls == n_rounds, f"objective called {obj.calls}x for {n_rounds} rounds"
    return booster, obj


# ---------------------------------------------------------------------------
# 3. Self-tests (D030 pre-flight)
# ---------------------------------------------------------------------------

def _fd5(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, h: float) -> np.ndarray:
    """5-point central finite difference f'(x)."""
    return (f(x - 2 * h) - 8 * f(x - h) + 8 * f(x + h) - f(x + 2 * h)) / (12.0 * h)


def _rel_err(fd: np.ndarray, an: np.ndarray) -> float:
    floor = 1e-6 * float(np.max(np.abs(an)))
    return float(np.max(np.abs(fd - an) / np.maximum(np.abs(an), floor)))


def selftest_derivatives() -> Dict[str, float]:
    """(i) analytic grad / exact_hess vs central finite differences (rel err < 1e-4)."""
    C = CAPACITY_KWH["kpx_group_1"]
    y0 = 0.5 * C
    near = np.array([0.058, 0.059, 0.061, 0.062, 0.078, 0.079, 0.0795, 0.0805, 0.081, 0.082])
    e_grid = np.unique(np.concatenate([np.linspace(-0.15, 0.15, 601), near, -near]))
    h_e = 1e-5
    h = h_e * C                                      # 1e-5 in e-units == 0.216 kWh
    keep = np.abs(np.abs(e_grid) - DELTA) > 5 * h_e  # Huber kink (h'' jump) excluded
    p = y0 + e_grid[keep] * C
    n = len(p)
    y = np.full(n, y0)
    wN, wF = np.full(n, 1.3), np.full(n, 0.7)
    worst = {"grad": 0.0, "hess": 0.0}
    for s in S_SCHEDULE:
        for lam in LAMBDA_GRID:
            kw = dict(y=y, C=C, wN=wN, wF=wF, lam=lam, s=s)
            g_an = grad(p, **kw)
            g_fd = _fd5(lambda q: smooth_ficr_loss(q, **kw), p, h)
            h_an = exact_hess(p, **kw)
            h_fd = _fd5(lambda q: grad(q, **kw), p, h)
            rg, rh = _rel_err(g_fd, g_an), _rel_err(h_fd, h_an)
            assert rg < 1e-4, f"grad FD mismatch s={s} lam={lam}: rel {rg:.2e}"
            assert rh < 1e-4, f"exact_hess FD mismatch s={s} lam={lam}: rel {rh:.2e}"
            assert np.all(gn_hess(p, **kw) > 0), "gn_hess must be strictly positive"
            worst["grad"] = max(worst["grad"], rg)
            worst["hess"] = max(worst["hess"], rh)
    print(f"[selftest i] grad / exact_hess vs 5-pt central FD (h=1e-5*C kWh, {n} e-points x "
          f"{len(S_SCHEDULE)} s x {len(LAMBDA_GRID)} lam): max rel err grad={worst['grad']:.2e}, "
          f"hess={worst['hess']:.2e}  PASS", flush=True)
    return {"fd_max_rel_grad": worst["grad"], "fd_max_rel_hess": worst["hess"]}


def selftest_step_limit() -> Dict[str, float]:
    """(ii) s -> 1e-5: 4 - phi(a) equals the official step price pi(a)."""
    a = np.linspace(0.0, 0.3, 30001)
    a = a[(np.abs(a - TAU1) >= 1e-3) & (np.abs(a - TAU2) >= 1e-3)]
    phi, _, _ = phi_and_derivs(a, 1e-5)
    err = float(np.max(np.abs((4.0 - phi) - step_price(a))))
    assert err < 1e-9, f"4 - phi(a) != pi(a) at s=1e-5 (max err {err:.2e})"
    print(f"[selftest ii] s=1e-5: max|4-phi(a) - pi(a)| = {err:.2e} over {len(a)} points  PASS",
          flush=True)
    return {"step_limit_max_err": err}


def selftest_constant_toy() -> Dict[str, float]:
    """(iii) constant prediction: argmin mean Smooth-FICR loss vs argmax official Score."""
    from scipy.stats import norm
    g = "kpx_group_1"
    C = CAPACITY_KWH[g]
    n = 20000
    u = (np.arange(n) + 0.5) / n
    y = C * (0.60 + 0.04 * norm.ppf(u))               # deterministic quantile sample, all >= 0.1C
    gid = np.full(n, g)
    wN, wF = compute_omegas(y, gid)
    cand = C * np.round(np.arange(0.45, 0.75 + 1e-12, 0.0005), 6)
    score = np.array([evaluate_group(y, np.full(n, c), C)["score"] for c in cand])
    out: Dict[str, float] = {}
    for s in S_SCHEDULE:
        loss = np.array([np.mean(smooth_ficr_loss(np.full(n, c), y, C, wN, wF, lam=0.5, s=s))
                         for c in cand])
        out[f"argmin_loss_over_C_s{s}"] = float(cand[np.argmin(loss)] / C)
    c_score = float(cand[np.argmax(score)] / C)
    c_loss = out[f"argmin_loss_over_C_s{S_SCHEDULE[-1]}"]
    gap = abs(c_loss - c_score)
    assert gap <= 0.005, f"toy: argmin loss {c_loss:.4f}C vs argmax Score {c_score:.4f}C (gap {gap:.4f}C)"
    out.update({"argmax_score_over_C": c_score, "gap_over_C": gap})
    print(f"[selftest iii] constant toy: argmax Score = {c_score:.4f}C, argmin loss(s=0.005) = "
          f"{c_loss:.4f}C, gap = {gap:.4f}C <= 0.005C  PASS "
          f"(s=0.02: {out['argmin_loss_over_C_s0.02']:.4f}C, s=0.01: {out['argmin_loss_over_C_s0.01']:.4f}C)",
          flush=True)
    return out


def selftest_lgb_init_score() -> Dict[str, float]:
    """(iv) LightGBM custom objective receives raw score INCLUDING init_score."""
    import lightgbm as lgb
    rng = np.random.default_rng(7)
    g = "kpx_group_1"
    C = CAPACITY_KWH[g]
    n, n_rounds = 3000, 21
    X = rng.normal(size=(n, 4))
    y = np.clip(C * (0.5 + 0.15 * X[:, 0] + 0.03 * rng.normal(size=n)), 0.1 * C + 1.0, C)
    base = y + C * (0.06 * X[:, 1] + 0.03 * rng.normal(size=n))      # biased, learnable init
    gid = np.full(n, g)
    obj = SmoothFicrObjective(y, gid, np.ones(n), base, lam=0.5, n_rounds=n_rounds,
                              keep_last_preds=True)
    params = {"objective": obj, "num_leaves": 7, "learning_rate": 0.1, "min_data_in_leaf": 20,
              "seed": 0, "deterministic": True, "num_threads": 1, "verbose": -1}
    ds = lgb.Dataset(X, label=y, init_score=base, free_raw_data=False)
    booster = lgb.train(params, ds, num_boost_round=n_rounds)
    assert obj.calls == n_rounds, f"objective calls {obj.calls} != {n_rounds} (deepcopy state lost?)"
    assert obj.init_check is not None and obj.init_check["max_abs_dev"] <= 1e-6
    expect_last = base + booster.predict(X, num_iteration=n_rounds - 1)
    dev_last = float(np.max(np.abs(obj.last_preds - expect_last)))
    assert dev_last <= 1e-6 * C, f"last-call preds != init + trees (max dev {dev_last:.3g})"
    assert float(np.max(np.abs(obj.last_preds - (expect_last - base)))) > 0.1 * C, \
        "negative control: preds must NOT equal tree output without init_score"
    kw = dict(y=y, C=C, wN=obj.wN, wF=obj.wF, lam=0.5, s=S_SCHEDULE[-1])
    l0 = float(np.mean(smooth_ficr_loss(base, **kw)))
    l1 = float(np.mean(smooth_ficr_loss(base + booster.predict(X), **kw)))
    assert l1 < l0, f"training did not reduce the loss ({l0:.5f} -> {l1:.5f})"
    temps = [temperature(i, n_rounds) for i in range(n_rounds)]
    assert temps[0] == 0.02 and temps[n_rounds // 2] == 0.01 and temps[-1] == 0.005
    print(f"[selftest iv] LightGBM fobj: first-call |preds-init|max = {obj.init_check['max_abs_dev']:.1e}, "
          f"last-call |preds-(init+trees)|max = {dev_last:.1e} kWh, loss {l0:.5f} -> {l1:.5f}  PASS",
          flush=True)
    return {"lgb_init_dev": obj.init_check["max_abs_dev"], "lgb_last_dev": dev_last,
            "lgb_loss_init": l0, "lgb_loss_final": l1}


def selftest_torch() -> Dict[str, object]:
    """(+) torch loss / autograd == numpy loss / analytic grad (skipped if torch unavailable)."""
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        print(f"[selftest torch] skipped ({type(e).__name__})", flush=True)
        return {"torch": "skipped"}
    rng = np.random.default_rng(3)
    g = "kpx_group_3"
    C = CAPACITY_KWH[g]
    n = 500
    y = C * rng.uniform(0.1, 1.0, n)
    p = y + C * rng.normal(0, 0.07, n)
    wN, wF = compute_omegas(y, np.full(n, g), rng.uniform(0.5, 2.0, n))
    for s in S_SCHEDULE:
        pt = torch.tensor(p, dtype=torch.float64, requires_grad=True)
        L = smooth_ficr_torch_loss(pt, torch.tensor(y, dtype=torch.float64), C,
                                   torch.tensor(wN), torch.tensor(wF), lam=0.5, s=s, reduction="sum")
        L.backward()
        L_np = float(np.sum(smooth_ficr_loss(p, y, C, wN, wF, lam=0.5, s=s)))
        g_np = grad(p, y, C, wN, wF, lam=0.5, s=s)
        assert abs(float(L) - L_np) <= 1e-10 * max(1.0, abs(L_np)), "torch loss != numpy loss"
        assert np.allclose(pt.grad.numpy(), g_np, rtol=1e-8, atol=1e-14), "autograd != analytic grad"
    print("[selftest torch] smooth_ficr_torch_loss == numpy loss, autograd == analytic grad  PASS",
          flush=True)
    return {"torch": "pass"}


def run_selftest() -> Dict[str, object]:
    t0 = time.perf_counter()
    out: Dict[str, object] = {}
    out.update(selftest_derivatives())
    out.update(selftest_step_limit())
    out.update(selftest_constant_toy())
    out.update(selftest_lgb_init_score())
    out.update(selftest_torch())
    print(f"[selftest] ALL PASS in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# 4. E019 fold pipeline (E014 parity, objective swapped)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SficrConfig:
    lam: float = LAMBDA_DEFAULT
    select_lambda: bool = False
    exact_hess: bool = False
    n_estimators: Optional[int] = None     # None -> E014's 600


@dataclass
class C2Features:
    cols: List[str]
    stateless: Optional[Callable[[pd.DataFrame], pd.DataFrame]]
    fold_cls: Optional[type]
    source: str


def load_c2_features() -> C2Features:
    """Optional E017 adapter (src/cycle2_features.py); contract documented in the Workflow Map."""
    try:
        import src.cycle2_features as m  # type: ignore
    except ModuleNotFoundError as e:
        raise RuntimeError("--features-c2 needs src/cycle2_features.py (E017) which does not exist "
                           "yet") from e
    cols = getattr(m, "E017_ADOPTED_COLS", None) or getattr(m, "ADOPTED_COLS", None)
    if not cols:
        raise RuntimeError("src.cycle2_features must define E017_ADOPTED_COLS (adopted E017 columns)")
    cols = list(dict.fromkeys(cols))
    forbidden = {"target_kwh", "capacity_factor"}
    assert not (set(cols) & forbidden), "E017 adopted columns include target columns"
    return C2Features(cols=cols, stateless=getattr(m, "add_cycle2_stateless_features", None),
                      fold_cls=getattr(m, "Cycle2FoldTransformer", None),
                      source=getattr(m, "__file__", "src/cycle2_features.py"))


def _official_mean_score(group_ids: np.ndarray, y: np.ndarray, pred: np.ndarray) -> float:
    s = [evaluate_group(y[group_ids == g], pred[group_ids == g], CAPACITY_KWH[g])["score"]
         for g in TARGET_COLS if (group_ids == g).any()]
    return float(np.mean(s))


def _sficr_predict(fd, fit_df: pd.DataFrame, pred_df: pd.DataFrame, seeds: Sequence[int],
                   lam: float, cfg: SficrConfig, diag: Optional[List[Dict[str, object]]]) -> np.ndarray:
    """Seed-averaged base-inclusive Smooth-FICR stage-2 prediction (unclipped)."""
    from src.stage3_batch2 import _group_weights, _with_categoricals
    X_tr = _with_categoricals(fit_df, fd.feats2)
    X_va = _with_categoricals(pred_df, fd.feats2)
    y = fit_df["target_kwh"].to_numpy(dtype=np.float64)
    gid = fit_df["group_id"].to_numpy()
    w = _group_weights(gid)                                   # E014 w_g on the filtered rows
    base_tr = fit_df["base_kwh"].to_numpy(dtype=np.float64)
    base_va = pred_df["base_kwh"].to_numpy(dtype=np.float64)
    preds = []
    for seed in seeds:
        booster, obj = fit_smooth_ficr_lgb(X_tr, y, gid, w, base_tr, seed, lam,
                                           cfg.n_estimators, cfg.exact_hess)
        preds.append(base_va + booster.predict(X_va))         # predict() excludes init_score
        if diag is not None:
            diag.append({"seed": int(seed), **obj.summary()})
    return np.mean(preds, axis=0)


def select_lambda_inner(ctx, fd, cfg: SficrConfig) -> Tuple[float, Dict[str, float]]:
    """lambda = argmax official Score of inner 6-fold purged OOF on the OUTER train fold only."""
    from src.stage3_batch2 import _finalize, _outage_mask, inner_purged_month_blocks
    from src.stage3_experiments import _filter_train_fold
    b = ctx.bctx
    tr_all = fd.tr_all
    oof = {lam: np.full(len(tr_all), np.nan) for lam in LAMBDA_GRID}
    for fit_m, val_m in inner_purged_month_blocks(tr_all["forecast_kst_dtm"]):
        fit_rows = _filter_train_fold(tr_all.loc[fit_m], b.outage_flags, truncate=True)
        if len(fit_rows) < 500:
            raise ValueError(f"Inner stage-2 fit has only {len(fit_rows)} rows")
        pred_rows = tr_all.loc[val_m]
        for lam in LAMBDA_GRID:
            oof[lam][val_m] = _finalize(
                _sficr_predict(fd, fit_rows, pred_rows, b.seeds[:1], lam, cfg, None), pred_rows)
    y = tr_all["target_kwh"].to_numpy(dtype=np.float64)
    valid = np.isfinite(y) & ~_outage_mask(tr_all, b.outage_flags)
    gid = tr_all["group_id"].to_numpy()
    curve = {}
    for lam in LAMBDA_GRID:
        assert np.isfinite(oof[lam]).all(), "inner OOF incomplete"
        curve[lam] = _official_mean_score(gid[valid], y[valid], oof[lam][valid])
    best = sorted(LAMBDA_GRID, key=lambda l: (-round(curve[l], 10), abs(l - LAMBDA_DEFAULT)))[0]
    return float(best), {f"{l:.1f}": round(v, 5) for l, v in curve.items()}


def make_fp_e019(ctx, use_physics: bool, cfg: SficrConfig, c2: Optional[C2Features]):
    from src.stage3_batch2 import _finalize
    from src.stage4_experiments import EresSpec, _eres_prepare
    spec = EresSpec(use_physics=use_physics, add_f346=True, backend="lgb")   # E014 spec
    fold_diag = ctx.diag.setdefault("sficr", [])

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        if c2 is not None and c2.fold_cls is not None:
            for col in ("target_kwh", "capacity_factor"):
                assert col not in val_df.columns, f"LEAK: '{col}' visible in val_df"
            tfc = c2.fold_cls().fit(train_df)
            if hasattr(tfc, "assert_disjoint"):
                tfc.assert_disjoint(val_df)
            train_df, val_df = tfc.transform(train_df), tfc.transform(val_df)
        if c2 is not None:
            miss = [c for c in c2.cols if c not in train_df.columns or c not in val_df.columns]
            assert not miss, f"E017 adopted columns missing after transform: {miss}"
        fd = _eres_prepare(ctx, train_df, val_df, spec)
        lam, curve = cfg.lam, None
        if cfg.select_lambda:
            lam, curve = select_lambda_inner(ctx, fd, cfg)
        seed_diag: List[Dict[str, object]] = []
        p = _sficr_predict(fd, fd.tr, fd.va, ctx.seeds, lam, cfg, seed_diag)
        out = _finalize(p, fd.va)
        rec = {"n_val": int(len(out)), "n_train_stage2": int(len(fd.tr)), "lam": lam,
               "inner_score_by_lam": curve, "init_check_max_dev": max(
                   d["init_check"]["max_abs_dev"] for d in seed_diag),
               "trace_seed0": seed_diag[0]["trace"]}
        fold_diag.append(rec)
        last = seed_diag[0]["trace"][-1]
        print(f"[E019] fold#{len(fold_diag)} lam={lam} (inner {curve}) | train end s={last['s']} "
              f"pct<=6%={last['pct_le6']:.3f} pct<=8%={last['pct_le8']:.3f} "
              f"MAE/C={last['mae_over_C']:.4f} | init_check OK", flush=True)
        return out

    return fit_predict


# ---------------------------------------------------------------------------
# 5. Checkpoint / reporting
# ---------------------------------------------------------------------------

def _load_json(path) -> Dict[str, object]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("meta", {})
        data.setdefault("experiments", {})
        return data
    return {"meta": {}, "experiments": {}}


def _save_result(key: str, rec: Dict[str, object], meta: Dict[str, object]) -> None:
    """Atomic merge-write: re-read the shared Cycle 2 JSON right before replacing it."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_json(RESULT_JSON_PATH)
    data["experiments"][key] = rec
    data["meta"].setdefault("E019", {}).update(meta)
    tmp = RESULT_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def _oof_paths(key: str):
    return OOFS_DIR / f"oof_{key}_holdout.parquet", OOFS_DIR / f"oof_{key}_cv.parquet"


def exp_key(cfg: SficrConfig, features_c2: bool) -> str:
    k = BASE_KEY
    if cfg.select_lambda:
        k += "_lamsel"
    elif abs(cfg.lam - LAMBDA_DEFAULT) > 1e-12:
        k += f"_lam{cfg.lam:g}".replace(".", "p")
    if cfg.exact_hess:
        k += "_exacthess"
    if features_c2:
        k += "_c2"
    return k


def _print_table(keys: Sequence[str]) -> None:
    from src.stage3_batch2 import CLEAN
    ref = _load_json(STAGE4_JSON_PATH)["experiments"].get(REF_KEY)
    exps = _load_json(RESULT_JSON_PATH)["experiments"]
    rows = {f"{REF_KEY}(ref)": ref} if ref else {}
    rows.update({k: exps[k] for k in keys if k in exps})
    sc = lambda r, gt, v: float(r[gt][v]["overall"]["score"])  # noqa: E731
    gs = lambda r, g: float(r["gate_a"][CLEAN]["per_group"][g]["score"])  # noqa: E731
    ra = sc(ref, "gate_a", CLEAN) if ref else None
    rb = sc(ref, "gate_b", CLEAN) if ref else None
    print("\n" + "=" * 132)
    print("E019 SUMMARY  (Clean = excl_partial_outage; deltas vs E014_eres_f346)")
    print("=" * 132)
    hdr = (f"{'Experiment':34s} | {'A Full':7s} | {'A Clean':7s} | {'dA Cln':7s} | {'B Full':7s} | "
           f"{'B Clean':7s} | {'dB Cln':7s} | G1/G2/G3 A-Clean")
    print(hdr)
    print("-" * len(hdr))
    for k, r in rows.items():
        a, bb = sc(r, "gate_a", CLEAN), sc(r, "gate_b", CLEAN)
        da = f"{a - ra:+.4f}" if ra is not None else "   -   "
        db = f"{bb - rb:+.4f}" if rb is not None else "   -   "
        print(f"{k:34s} | {sc(r, 'gate_a', 'full'):.4f}  | {a:.4f}  | {da} | "
              f"{sc(r, 'gate_b', 'full'):.4f}  | {bb:.4f}  | {db} | "
              + " / ".join(f"{gs(r, g):.4f}" for g in TARGET_COLS))


# ---------------------------------------------------------------------------
# 6. Driver
# ---------------------------------------------------------------------------

def _build_context(seeds: Sequence[int], rebuild_base: bool, c2: Optional[C2Features]):
    from src.stage4_experiments import _build_stage4_context
    ctx = _build_stage4_context(seeds, rebuild_base)
    if c2 is not None:
        b = ctx.bctx
        if c2.stateless is not None:
            n0 = len(b.base)
            b.base = c2.stateless(b.base)
            assert len(b.base) == n0, "add_cycle2_stateless_features changed the row count"
        b.base_feats = list(b.base_feats) + [c for c in c2.cols if c not in b.base_feats]
        print(f"[E019] +E017 columns ({len(c2.cols)}) from {c2.source}: {c2.cols}", flush=True)
    return ctx


def run_e019(cfg: SficrConfig, seeds: Sequence[int] = DEFAULT_SEEDS, force: bool = False,
             smoke: bool = False, features_c2: bool = False, rebuild_base: bool = False,
             skip_selftest: bool = False) -> Dict[str, object]:
    from src.stage3_batch2 import CLEAN, run_gate_a_only
    from src.stage4_experiments import e012_use_physics
    from src.validate import run_dual_gate_experiment

    key = exp_key(cfg, features_c2)
    if not skip_selftest:
        run_selftest()
    c2 = load_c2_features() if features_c2 else None
    seeds = tuple(int(s) for s in seeds)

    if smoke:
        seeds = seeds[:1]
        cfg = replace(cfg, n_estimators=SMOKE_N_ESTIMATORS)
        ctx = _build_context(seeds, rebuild_base, c2)
        use_phys, why = e012_use_physics(smoke=True)
        fp = make_fp_e019(ctx, use_phys, cfg, c2)
        t0 = time.perf_counter()
        res = run_gate_a_only(ctx.bctx.base, ctx.bctx.outage_flags, fp,
                              f"{key} [SMOKE {SMOKE_N_ESTIMATORS} trees, seed {seeds[0]}]")
        print(f"[SMOKE done] {key} in {time.perf_counter() - t0:.1f}s | Gate A Clean = "
              f"{res[CLEAN]['overall']['score']:.4f} (1 seed, {SMOKE_N_ESTIMATORS} trees; checkpoint "
              f"untouched) | {why}", flush=True)
        return {"smoke": True, "key": key}

    if key in _load_json(RESULT_JSON_PATH)["experiments"] and not force:
        print(f"[skip] {key} already in {RESULT_JSON_PATH} (use --force to re-run)", flush=True)
        _print_table([key])
        return {"skipped": key}

    ctx = _build_context(seeds, rebuild_base, c2)
    use_phys, why = e012_use_physics(smoke=False)
    fp = make_fp_e019(ctx, use_phys, cfg, c2)
    desc = (f"E014 + stage-2 objective L1 -> Smooth-FICR+Huber (lam="
            f"{'inner-OOF select' if cfg.select_lambda else cfg.lam}, "
            f"{'exact floored' if cfg.exact_hess else 'Gauss-Newton'} hess, s {S_SCHEDULE})"
            + (" + E017 features" if c2 else ""))
    print(f"\n[start] {key}: {desc} | seeds={list(seeds)}", flush=True)
    t0 = time.perf_counter()
    res = run_dual_gate_experiment(ctx.bctx.base, ctx.bctx.outage_flags, fp, f"{key}: {desc}")
    elapsed = time.perf_counter() - t0
    OOFS_DIR.mkdir(parents=True, exist_ok=True)
    hold_path, cv_path = _oof_paths(key)
    res["holdout_pred"].to_parquet(hold_path, index=False)
    res["cv_oof"].to_parquet(cv_path, index=False)
    folds = ctx.diag.get("sficr", [])
    rec = {
        "gate_a": res["gate_a"],
        "gate_b": res["gate_b"],
        "run_info": {
            "desc": desc, "reference": REF_KEY, "use_physics": use_phys,
            "e012_feature_source": why, "add_f346": True,
            "objective": {"lam": None if cfg.select_lambda else cfg.lam,
                          "select_lambda": cfg.select_lambda, "lambda_grid": list(LAMBDA_GRID),
                          "hess": "exact_floored" if cfg.exact_hess else "gauss_newton",
                          "eps": EPS, "delta": DELTA, "eta": ETA, "s_schedule": list(S_SCHEDULE),
                          "obj_scale": OBJ_SCALE, "n_estimators": cfg.n_estimators or 600},
            "features_c2": c2.cols if c2 else None,
            "seeds": list(seeds), "stage1_seed": seeds[0],
            "diag": {"lam_per_fold": [f["lam"] for f in folds], "folds": folds},
            "oof_paths": [str(hold_path), str(cv_path)],
            "elapsed_sec": round(elapsed, 1),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    _save_result(key, rec, {"module": "src/smooth_ficr.py", "spec": "cycle2_design_spec.md §4.3",
                            "preprocessing": ["D024", "D025", "D026", "D028", "D029"]})
    print(f"[done] {key} in {elapsed:.1f}s | Gate A Clean = "
          f"{float(res['gate_a'][CLEAN]['overall']['score']):.4f} | Gate B Clean = "
          f"{float(res['gate_b'][CLEAN]['overall']['score']):.4f} | saved {RESULT_JSON_PATH.name} + OOF",
          flush=True)
    _print_table([key])
    return rec


def _parse_seeds(tokens: Sequence[str]) -> List[int]:
    out = [int(t) for tok in tokens for t in str(tok).split(",") if t.strip()]
    if not out:
        raise argparse.ArgumentTypeError("no seeds given")
    return out


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E019 Direct Smooth-FICR stage-2 objective (Cycle 2)")
    p.add_argument("--selftest", action="store_true", help="Run unit tests (i)-(iv) only and exit")
    p.add_argument("--smoke", action="store_true",
                   help="D030 pre-flight: selftest + Gate A only, first seed, 200 trees, no checkpoint")
    p.add_argument("--seeds", nargs="+", default=[",".join(map(str, DEFAULT_SEEDS))],
                   help="Stage-2 seeds, e.g. 42,2024,2026 (stage-1 uses the first)")
    p.add_argument("--lam", type=float, default=LAMBDA_DEFAULT, choices=list(LAMBDA_GRID),
                   help="Huber weight lambda (default 0.5)")
    p.add_argument("--select-lambda", action="store_true",
                   help="Select lambda per fold by inner 6-fold purged OOF (train fold only)")
    p.add_argument("--exact-hess", action="store_true",
                   help="Use floored exact Hessian instead of the Gauss-Newton surrogate")
    p.add_argument("--features-c2", action="store_true",
                   help="Add E017 adopted features from src/cycle2_features.py")
    p.add_argument("--force", action="store_true", help="Re-run a key already in the checkpoint")
    p.add_argument("--rebuild-base", action="store_true", help="Rebuild the stage3 base cache")
    p.add_argument("--skip-selftest", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


if __name__ == "__main__":
    _a = _parse_args()
    if _a.selftest:
        run_selftest()
    else:
        run_e019(SficrConfig(lam=_a.lam, select_lambda=_a.select_lambda, exact_hess=_a.exact_hess),
                 seeds=_parse_seeds(_a.seeds), force=_a.force, smoke=_a.smoke,
                 features_c2=_a.features_c2, rebuild_base=_a.rebuild_base,
                 skip_selftest=_a.skip_selftest)
