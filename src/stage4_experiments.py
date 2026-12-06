"""Stage 4 Experiments: E013 (Bayes FICR post-proc), E014 (F3/F4/F6 terrain physics),
E015 (CUDA XGBoost / CatBoost E-res-pooled stage-2).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference baseline: E012_eres_pooled (artifacts/stage3_batch2.json)
                     Gate A Clean 0.6496 / Gate B Clean 0.6391   (Clean = excl_partial_outage)

 [0] Load      stage3_batch2._build_context  -> base (D026 cache + F1/F2), outage flags,
               scada_hourly_wind.parquet (SCADA: fold statistics / stage-1 TARGET only, D008)
 [1] Stateless forecast-only features (safe pre-split; no target / SCADA read, asserted)
       issue_dtm  = (t - 1h).normalize() - 11h   (= D-1 13:00 KST data_available_kst_dtm, D004)
                    cross-checked vs train_long.lead_time_h (forecast - lead == issue) if present
       F4 add_f4_stability_features   : f4_dtheta_850_2, f4_ws850, f4_shear_850_10, f4_ws50_avg,
                                        f4_shear_50_10, f4_gust_span_50m, f4_log_vrate
                                        (theta_2 from LDAPS T2 / sp, theta_850 from GFS T850)
       F6 add_f6_issue_dynamics       : groupby(['group_id', 'issue_dtm']) ONLY (never crosses a
                                        forecast run): centred MA3/MA5, slope v(t+1)-v(t-1) for
                                        ldaps_ws10_near / gfs_ws100_near, sp(t+1)-sp(t-1),
                                        LDAPS 10 m direction sin/cos change. Boundary assert vs
                                        a run-agnostic shift.
 [2] Harness   src.validate.run_dual_gate_experiment(base, flags, fit_predict, name)
               Gate A 2024 holdout + Gate B purged(+-48h) 12-fold (D020); val_df has NO target.
 [3] Shared E-res fold pipeline (_eres_prepare, identical to E012 when add_f346=False):
       a. leak guards (target absent from val_df, train/val timestamps disjoint)
       b. FoldPhysicsTransformer.fit(train_df ONLY) -> rho_bar, ws_scale_g, PC_g (D014/D018/D019)
       c. [E014/E015] F3DirectionalSpeedup.fit(train_df ONLY): 12 x 30deg LDAPS-10m-direction
          sectors, S_g(s) = median(v_scada_g / ldaps_ws10_near) on non-outage, ldaps ws>=1 rows,
          sectors with < 50 rows shrink to the group median -> f3_dir_speedup_factor, f3_v_dir_hub
          (SCADA LEFT-merged from train timestamps only; assert_disjoint(val_df))
       d. nested_stage1_wind (D022 strict nested 6-fold purged OOF, seed = seeds[0]):
          forecast-only features (+F1/F2 per E012 choice, +F4/F6 if add_f346; F3 is SCADA-fold
          derived -> stage-2 only)  -> v_hat, sigma_hat -> base_kwh = smoothed PC_g
       e. stage-2 rows: D024/D025 outage removed + D028 y >= 0.1C truncation, w_g=(N_max/N_g)^0.5
 [4] Experiments (single change each vs E012, D009):
     E013_bayes_pp     E012 stage-2 (LGBM L1, init_score=base_kwh) unchanged, then Opus 2.2
                       Bayes-optimal point estimate. Post-processor fit ONLY inside train_df:
                         inner 6-fold purged(+-48h) CV of stage-2 (reusing [3d] v_hat/base_kwh)
                         -> y0_inner_oof, r = y - y0_inner_oof on non-outage labelled rows
                         buckets (g, y0/C decile, disagreement tercile) n>=30
                                 -> fallback (g, decile) n>=20 -> fallback g pool
                         N_g, S_g = annualised eval-hour count / eval-label sum of train_df
                       y_bayes = argmax_c E_r[ y/(4S) p(|c-y|/C) - |c-y|/(C N) ] (y>=tau),
                       tau = 0.10C, step = 0.0025C, prefix-sum exact vectorisation (chunk=256),
                       brute-force cross-check in --smoke.
                       Shrinkage: y_bayes_inner = PP(y0_inner_oof) with the SAME train pools;
                         alpha_g = argmax over {0,.1,.2,.3,.4,.5,.65,.8,1} of official group Score
                         of clip((1-a) y0_inner + a y_bayes_inner, 0, C) on train-fold non-outage
                         rows (ties -> smaller a); val: clip((1-alpha_g) y0_val + alpha_g y_bayes_val)
                         alpha_g logged per fold + run_info.diag.alpha_g_per_fold.
     E014_eres_f346    E012 + F3 (fold) + F4 + F6 (stateless). LGBM backend.
     E015_eres_cuda_xgb  E012 pipeline, stage-2 = XGBRegressor(reg:absoluteerror, device='cuda',
                       hist, enable_categorical) with base_margin=base_kwh (train AND predict).
     E015_eres_cuda_cat  stage-2 = CatBoostRegressor(MAE, task_type='GPU') with
                       Pool(baseline=base_kwh); GPU error -> logged CPU fallback.
                       E015 features: E014 set iff E014 > E012 on Gate A Clean OR Gate B Clean,
                       else E012 set (smoke: F3/F4/F6 included for code-path coverage).
                       Additivity check per fold: pred(base) - pred(0) must equal base_kwh
                       (else margin-ignored -> base + pred(0); anything else -> AssertionError).
 [5] Checkpoint artifacts/stage4_experiments.json (atomic) + oof_{key}_{holdout,cv}.parquet;
               finished keys skipped unless --force.
 [6] --smoke    Gate A only (1 outer fold), first seed only, checkpoint untouched (D030).

 CUDA (D030): E015 stage-2 runs on the RTX 5060 Laptop GPU (xgboost device='cuda',
              catboost task_type='GPU'). Stage-1 + E013/E014 stay on LightGBM CPU (E012 parity).

 Leakage boundary summary
   - SCADA never becomes an input column: it only enters (i) fold statistics (PC_g, ws_scale_g,
     F3 S_g) LEFT-merged from train_df timestamps and (ii) the stage-1 wind TARGET on train rows.
   - E013 residual pools / bucket edges / N_g / S_g use train_df rows only (inner OOF);
     validation predictions never influence any fitted quantity. No early stopping.
   - F4/F6 are forecast-only and computed inside a single forecast run (issue_dtm).
   - Known second-order optimism (documented, accepted per spec): E013 inner OOF reuses the
     outer-fold v_hat / PC_g / ws_scale_g (fit on the whole outer train fold), so inner
     residual pools may be slightly narrower than true out-of-sample residuals.

 Applied decisions: D001 D002 D004 D008 D009 D014 D018 D019 D020 D022 D024 D025 D026 D028
                    D029 D030 D031

 Run:
   python -m src.stage4_experiments --smoke                     # pre-flight (Gate A, 1 seed)
   python -m src.stage4_experiments                             # all, 3 seeds, resume
   python -m src.stage4_experiments --only E015_eres_cuda_xgb --force
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, CAPACITY_KWH, EVAL_MIN_RATIO, TARGET_COLS
from src.features import (
    FORECAST_PHYSICS_COLS,
    FoldPhysicsTransformer,
    feature_list,
)
from src.stage3_batch2 import (
    CLEAN,
    RESULT_JSON_PATH as BATCH2_JSON_PATH,
    STAGE2_ERES_COLS,
    BatchContext,
    _as_init_score,
    _assert_fold_guards,
    _build_context,
    _cat_feature_arg,
    _disagreement,
    _eres_base_kwh,
    _finalize,
    _group_weights,
    _lgb_params,
    _model_kwargs,
    _outage_mask,
    _scada_wind_target,
    _with_categoricals,
    inner_purged_month_blocks,
    nested_stage1_wind,
    run_gate_a_only,
)
from src.metrics import evaluate_group
from src.stage3_experiments import KEY_COLS, _filter_train_fold
from src.validate import run_dual_gate_experiment

# ---------------------------------------------------------------------------
# 0. Constants
# ---------------------------------------------------------------------------

RESULT_JSON_PATH = ARTIFACTS_DIR / "stage4_experiments.json"
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)
ALL_EXP_KEYS: Tuple[str, ...] = (
    "E013_bayes_pp", "E014_eres_f346", "E015_eres_cuda_xgb", "E015_eres_cuda_cat",
)
REF_KEY = "E012_eres_pooled"
TARGET_DROP = ("target_kwh", "capacity_factor")
HOURS_PER_YEAR = 8760.0

# --- E013 Bayes post-processing ---
BAYES_TAU_RATIO = EVAL_MIN_RATIO          # tau = 0.10 C (D001)
BAYES_STEP = 0.0025                       # candidate grid step (fraction of C)
BAYES_CHUNK = 256
BAYES_N_DECILES = 10
BAYES_N_TERCILES = 3
BAYES_MIN_FINE = 30                       # (g, decile, tercile) pool minimum
BAYES_MIN_DECILE = 20                     # (g, decile) pool minimum
BAYES_MIN_GROUP = 200
BAYES_INNER_SEEDS = 1                     # inner stage-2 OOF uses seeds[:1] (cost control)
BAYES_ALPHA_GRID: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0)
FICR_E1, FICR_E2 = 0.06, 0.08
FICR_TIE_TOL = 1e-9                       # e <= 0.06 (+tol) in BOTH fast and brute-force paths

# --- F3 ---
F3_N_SECTORS = 12
F3_MIN_SECTOR = 50
F3_MIN_LDAPS_WS = 1.0
F3_COLS: List[str] = ["f3_dir_speedup_factor", "f3_v_dir_hub"]

# --- F4 ---
_T2 = "ldaps_heightAboveGround_2_t_near"
_SP = "ldaps_surface_0_sp_near"
_U10 = "ldaps_heightAboveGround_10_10u_near"
_V10 = "ldaps_heightAboveGround_10_10v_near"
_T850 = "gfs_isobaricInhPa_850_t_near"
_U850 = "gfs_isobaricInhPa_850_u_near"
_V850 = "gfs_isobaricInhPa_850_v_near"
_MUMAX = "ldaps_heightAboveGround_50_50MUmax_near"
_MUMIN = "ldaps_heightAboveGround_50_50MUmin_near"
_MVMAX = "ldaps_heightAboveGround_50_50MVmax_near"
_MVMIN = "ldaps_heightAboveGround_50_50MVmin_near"
_VRATE = "gfs_planetaryBoundaryLayer_0_VRATE_near"
KAPPA = 0.286
F4_COLS: List[str] = [
    "f4_dtheta_850_2", "f4_ws850", "f4_shear_850_10", "f4_ws50_avg",
    "f4_shear_50_10", "f4_gust_span_50m", "f4_log_vrate",
]

# --- F6 ---
ISSUE_COL = "issue_dtm"
F6_WS_SRC = ["ldaps_ws10_near", "gfs_ws100_near"]
F6_COLS: List[str] = (
    [f"f6_{c}_{s}" for c in F6_WS_SRC for s in ("ma3", "ma5", "slope")]
    + ["f6_ldaps_sp_d2h", "f6_ldaps_dsin10", "f6_ldaps_dcos10"]
)
F46_COLS: List[str] = F4_COLS + F6_COLS

_FORBIDDEN = set(TARGET_DROP)

FitPredictFn = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


# ---------------------------------------------------------------------------
# 1. Stateless forecast-only features: issue time, F4, F6
# ---------------------------------------------------------------------------

def issue_dtm_from_forecast(dt: pd.Series) -> pd.Series:
    """Forecast run time: label window (t-1h, t] of day D -> issued D-1 13:00 KST (lead 12..35h)."""
    dt = pd.to_datetime(dt)
    iss = (dt - pd.Timedelta(hours=1)).dt.normalize() - pd.Timedelta(hours=11)
    lead = (dt - iss) / pd.Timedelta(hours=1)
    assert lead.between(12, 35).all(), "issue_dtm lead outside [12, 35] h"
    return iss


def _need(df: pd.DataFrame, cols: Sequence[str], what: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{what} requires columns {missing}")


def _met_dir_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Meteorological 'from' direction in [0, 360)."""
    return np.mod(np.degrees(np.arctan2(-u, -v)), 360.0)


def add_f4_stability_features(df: pd.DataFrame) -> pd.DataFrame:
    """F4: stability / vertical coupling. Row-wise, forecast-only, no state."""
    _need(df, [_T2, _SP, _T850, _U850, _V850, _MUMAX, _MUMIN, _MVMAX, _MVMIN, _VRATE,
               "ldaps_ws10_near"], "F4")
    out = df.copy()
    f = lambda c: out[c].to_numpy(dtype=np.float64)  # noqa: E731
    sp_hpa = f(_SP) / 100.0
    med_sp = float(np.nanmedian(sp_hpa))
    assert 700.0 < med_sp < 1050.0, f"LDAPS sp median {med_sp:.1f} hPa -> unit error?"
    theta_2 = f(_T2) * (1000.0 / sp_hpa) ** KAPPA
    theta_850 = f(_T850) * (1000.0 / 850.0) ** KAPPA
    ws10 = f("ldaps_ws10_near")
    ws850 = np.hypot(f(_U850), f(_V850))
    ws50_max = np.hypot(f(_MUMAX), f(_MVMAX))
    ws50_min = np.hypot(f(_MUMIN), f(_MVMIN))
    ws50_avg = 0.5 * (ws50_max + ws50_min)
    out["f4_dtheta_850_2"] = theta_850 - theta_2
    out["f4_ws850"] = ws850
    out["f4_shear_850_10"] = ws850 / (ws10 + 0.5)
    out["f4_ws50_avg"] = ws50_avg
    out["f4_shear_50_10"] = ws50_avg / (ws10 + 0.5)
    out["f4_gust_span_50m"] = ws50_max - ws50_min
    out["f4_log_vrate"] = np.log1p(np.clip(f(_VRATE), 0.0, None))
    return out


def _issue_shift(s: pd.DataFrame, gb, col: str, k: int) -> pd.Series:
    """Value of `col` at t-k h (k>0) / t+|k| h (k<0) inside the SAME (group, issue) run only."""
    sh_val = gb[col].shift(k).astype(np.float64)
    sh_dt = gb["forecast_kst_dtm"].shift(k)
    ok = (s["forecast_kst_dtm"] - sh_dt) == pd.Timedelta(hours=k)
    return sh_val.where(ok)


def _nan_mean(arrs: Sequence[pd.Series]) -> np.ndarray:
    a = np.vstack([x.to_numpy(dtype=np.float64) for x in arrs])
    cnt = np.isfinite(a).sum(0)
    tot = np.nansum(a, axis=0)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _central_diff(prev: pd.Series, cur: pd.Series, nxt: pd.Series) -> np.ndarray:
    """x(t+1)-x(t-1); at run edges one-sided 2*(x(t+1)-x(t)) or 2*(x(t)-x(t-1))."""
    p, c, n = (x.to_numpy(dtype=np.float64) for x in (prev, cur, nxt))
    out = n - p
    out = np.where(np.isfinite(out), out, 2.0 * (n - c))
    out = np.where(np.isfinite(out), out, 2.0 * (c - p))
    return out


def add_f6_issue_dynamics(df: pd.DataFrame) -> pd.DataFrame:
    """F6: within-run temporal dynamics. groupby(['group_id', issue_dtm]) is enforced."""
    _need(df, ["group_id", "forecast_kst_dtm", ISSUE_COL, _SP, _U10, _V10, *F6_WS_SRC], "F6")
    assert df.index.is_unique, "Input index must be unique"
    out = df.copy()
    out["forecast_kst_dtm"] = pd.to_datetime(out["forecast_kst_dtm"])
    orig_index = out.index
    s = out.sort_values(["group_id", ISSUE_COL, "forecast_kst_dtm"], kind="mergesort")
    wd = _met_dir_deg(s[_U10].to_numpy(dtype=np.float64), s[_V10].to_numpy(dtype=np.float64))
    s = s.assign(_wd_sin=np.sin(np.radians(wd)), _wd_cos=np.cos(np.radians(wd)))
    gb = s.groupby(["group_id", ISSUE_COL], sort=False)

    new: Dict[str, object] = {}
    for c in F6_WS_SRC:
        cur = s[c].astype(np.float64)
        p1, n1 = _issue_shift(s, gb, c, 1), _issue_shift(s, gb, c, -1)
        p2, n2 = _issue_shift(s, gb, c, 2), _issue_shift(s, gb, c, -2)
        new[f"f6_{c}_ma3"] = _nan_mean([p1, cur, n1])
        new[f"f6_{c}_ma5"] = _nan_mean([p2, p1, cur, n1, n2])
        new[f"f6_{c}_slope"] = _central_diff(p1, cur, n1)
    new["f6_ldaps_sp_d2h"] = _central_diff(
        _issue_shift(s, gb, _SP, 1), s[_SP].astype(np.float64), _issue_shift(s, gb, _SP, -1))
    for src, name in (("_wd_sin", "f6_ldaps_dsin10"), ("_wd_cos", "f6_ldaps_dcos10")):
        new[name] = _central_diff(_issue_shift(s, gb, src, 1), s[src], _issue_shift(s, gb, src, -1))

    # Boundary guard: where the run-agnostic previous row (same group, t-1h) belongs to another
    # issue, the within-run t-1 lookup MUST be empty.
    g_only = s.groupby("group_id", sort=False)
    prev_dt_any = g_only["forecast_kst_dtm"].shift(1)
    prev_iss_any = g_only[ISSUE_COL].shift(1)
    cross = ((s["forecast_kst_dtm"] - prev_dt_any) == pd.Timedelta(hours=1)) & (prev_iss_any != s[ISSUE_COL])
    p1_chk = _issue_shift(s, gb, F6_WS_SRC[0], 1)
    assert p1_chk[cross].isna().all(), "F6 LEAK: lag crossed a forecast-run boundary"

    s = pd.concat([s.drop(columns=["_wd_sin", "_wd_cos"]),
                   pd.DataFrame({k: np.asarray(v) for k, v in new.items()}, index=s.index)], axis=1)
    out = s.loc[orig_index]
    assert out.index.equals(orig_index), "Row order not restored"
    return out


def add_stage4_stateless_features(base: pd.DataFrame, train_long_path=None) -> pd.DataFrame:
    """issue_dtm (+ lead-time cross-check) -> F4 -> F6. Never reads target columns."""
    assert not (_FORBIDDEN & {_T2, _SP, _T850, _U850, _V850, _VRATE, *F6_WS_SRC})
    out = base.copy()
    out[ISSUE_COL] = issue_dtm_from_forecast(out["forecast_kst_dtm"])
    path = train_long_path or (ARTIFACTS_DIR / "train_long.parquet")
    try:
        tl = pd.read_parquet(path, columns=[*KEY_COLS, "lead_time_h"])
    except Exception as e:  # noqa: BLE001 - optional cross-check only
        print(f"[F6] lead_time_h cross-check skipped ({type(e).__name__}: {e})", flush=True)
    else:
        tl["forecast_kst_dtm"] = pd.to_datetime(tl["forecast_kst_dtm"])
        m = out[[*KEY_COLS, ISSUE_COL]].merge(tl, on=KEY_COLS, how="left", validate="one_to_one")
        ok = m["lead_time_h"].notna()
        iss2 = m.loc[ok, "forecast_kst_dtm"] - pd.to_timedelta(m.loc[ok, "lead_time_h"], unit="h")
        n_bad = int((iss2 != m.loc[ok, ISSUE_COL]).sum())
        assert n_bad == 0, f"issue_dtm != forecast - lead_time_h on {n_bad} rows"
        print(f"[F6] issue_dtm verified vs lead_time_h on {int(ok.sum())} rows", flush=True)
    out = add_f4_stability_features(out)
    out = add_f6_issue_dynamics(out)
    return out


# ---------------------------------------------------------------------------
# 2. F3: fold-internal directional terrain speed-up
# ---------------------------------------------------------------------------

class F3DirectionalSpeedup:
    """S_g(sector) = median(v_scada_g / ldaps_ws10_near) per 30deg LDAPS-10m sector (train fold)."""

    def __init__(self, n_sectors: int = F3_N_SECTORS, min_count: int = F3_MIN_SECTOR,
                 min_ws: float = F3_MIN_LDAPS_WS) -> None:
        self.n_sectors, self.min_count, self.min_ws = n_sectors, min_count, min_ws
        self.table_: Dict[str, np.ndarray] = {}
        self.global_: Dict[str, float] = {}
        self.info_: Dict[str, Dict[str, object]] = {}
        self._fit_times: Optional[np.ndarray] = None

    def _sector(self, df: pd.DataFrame) -> np.ndarray:
        u = df[_U10].to_numpy(dtype=np.float64)
        v = df[_V10].to_numpy(dtype=np.float64)
        d = _met_dir_deg(u, v)
        sec = np.floor(d / (360.0 / self.n_sectors)).astype(np.float64)
        sec = np.where(np.isfinite(d), np.clip(sec, 0, self.n_sectors - 1), np.nan)
        return sec

    def fit(self, train_df: pd.DataFrame, scada_hourly: pd.DataFrame,
            outage_flags: pd.DataFrame) -> "F3DirectionalSpeedup":
        _need(train_df, ["group_id", "forecast_kst_dtm", "ldaps_ws10_near", _U10, _V10], "F3.fit")
        tr = train_df.reset_index(drop=True)
        self._fit_times = np.unique(pd.to_datetime(tr["forecast_kst_dtm"]).to_numpy())
        v_sc = _scada_wind_target(tr, scada_hourly)          # LEFT merge from train timestamps
        out_m = _outage_mask(tr, outage_flags)
        v_ld = tr["ldaps_ws10_near"].to_numpy(dtype=np.float64)
        sec = self._sector(tr)
        gid = tr["group_id"].to_numpy()
        for g in TARGET_COLS:
            ok = (gid == g) & ~out_m & np.isfinite(v_sc) & np.isfinite(v_ld) & (v_ld >= self.min_ws)
            if ok.sum() < 100:
                raise ValueError(f"F3 {g}: only {int(ok.sum())} usable rows")
            ratio = v_sc[ok] / v_ld[ok]
            glob = float(np.median(ratio))
            tab = np.full(self.n_sectors, glob)
            counts = np.zeros(self.n_sectors, dtype=int)
            for k in range(self.n_sectors):
                mk = sec[ok] == k
                counts[k] = int(mk.sum())
                if counts[k] >= self.min_count:
                    tab[k] = float(np.median(ratio[mk]))
            self.table_[g], self.global_[g] = tab, glob
            self.info_[g] = {"global": glob, "table": tab.round(4).tolist(), "counts": counts.tolist()}
        return self

    def assert_disjoint(self, val_df: pd.DataFrame) -> None:
        assert self._fit_times is not None, "F3 not fitted"
        vt = pd.to_datetime(val_df["forecast_kst_dtm"]).to_numpy()
        assert not np.isin(vt, self._fit_times).any(), "F3 LEAK: val timestamps used in fit"

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self._fit_times is not None, "F3 not fitted"
        out = df.copy()
        sec = self._sector(out)
        gid = out["group_id"].to_numpy()
        fac = np.full(len(out), np.nan, dtype=np.float64)
        for g in TARGET_COLS:
            m = gid == g
            if not m.any():
                continue
            s = sec[m]
            idx = np.nan_to_num(s, nan=0).astype(int)
            fac[m] = np.where(np.isfinite(s), self.table_[g][idx], self.global_[g])
        out["f3_dir_speedup_factor"] = fac
        out["f3_v_dir_hub"] = out["ldaps_ws10_near"].to_numpy(dtype=np.float64) * fac
        return out


# ---------------------------------------------------------------------------
# 3. E013: Bayes-optimal FICR point estimate (Opus 2.2, stage 1 = residual bootstrap)
# ---------------------------------------------------------------------------

def _cand_grid(step: float) -> np.ndarray:
    n = int(round(1.0 / step))
    return np.arange(n + 1, dtype=np.float64) * step


def _bayes_chunk_objective(y0n: np.ndarray, rn: np.ndarray, cand: np.ndarray,
                           taun: float, N: float, Sn: float) -> np.ndarray:
    """Exact expected objective (n, G) via sorted pseudo-samples + prefix sums.

    Units normalised by C: y0n, rn, cand, taun, Sn. obj_c = mean_m 1{u_m>=tau} *
    [u_m * p(|c-u_m|) / (4 Sn) - |c-u_m| / N].
    rn MUST be sorted ascending -> U rows sorted (clip is monotone).
    """
    n, M, G = len(y0n), len(rn), len(cand)
    U = np.clip(y0n[:, None] + rn[None, :], 0.0, 1.0)                 # (n, M) row-sorted
    P = np.zeros((n, M + 1), dtype=np.float64)
    np.cumsum(U, axis=1, out=P[:, 1:])
    k0 = (U < taun).sum(axis=1)                                         # first masked index
    off = (np.arange(n, dtype=np.float64) * 4.0)[:, None]
    base_idx = (np.arange(n) * M)[:, None]
    flat = (U + off).ravel()
    k0c = k0[:, None]

    def ss(q: np.ndarray, side: str) -> np.ndarray:
        idx = np.searchsorted(flat, (q + off).ravel(), side=side).reshape(n, G) - base_idx
        return np.clip(idx, k0c, M)

    c = cand[None, :]
    take = lambda idx: np.take_along_axis(P, idx, axis=1)  # noqa: E731
    t1, t2 = FICR_E1 + FICR_TIE_TOL, FICR_E2 + FICR_TIE_TOL
    lo6, hi6 = ss(c - t1, "left"), ss(c + t1, "right")
    lo8, hi8 = ss(c - t2, "left"), ss(c + t2, "right")
    ic = ss(np.broadcast_to(c, (n, G)), "left")
    sum6 = take(hi6) - take(lo6)
    sum8 = take(hi8) - take(lo8)
    ficr = (4.0 * sum6 + 3.0 * (sum8 - sum6)) / (4.0 * Sn)
    Pk0 = np.take_along_axis(P, k0c, axis=1)
    P_ic = take(ic)
    abs_sum = c * (ic - k0c) - (P_ic - Pk0) + (P[:, [M]] - P_ic) - c * (M - ic)
    return (ficr - abs_sum / N) / M


def bayes_point(
    y0: np.ndarray,
    pools: Dict[int, np.ndarray],
    bucket_id: np.ndarray,
    C: float,
    N: float,
    S: float,
    tau: float,
    step: float = BAYES_STEP,
    chunk: int = BAYES_CHUNK,
) -> np.ndarray:
    """Opus 2.2 argmax_c E[score contribution]; pools = residual arrays [kWh] per bucket id."""
    y0 = np.asarray(y0, dtype=np.float64)
    bucket_id = np.asarray(bucket_id)
    assert y0.shape == bucket_id.shape and np.isfinite(y0).all()
    cand = _cand_grid(step)
    out = np.empty_like(y0)
    for b in np.unique(bucket_id):
        rn = np.sort(np.asarray(pools[int(b)], dtype=np.float64)) / C
        idx = np.flatnonzero(bucket_id == b)
        for s0 in range(0, len(idx), chunk):
            ii = idx[s0:s0 + chunk]
            obj = _bayes_chunk_objective(y0[ii] / C, rn, cand, tau / C, N, S / C)
            out[ii] = cand[obj.argmax(axis=1)] * C
    return out


def bayes_point_bruteforce(y0, pools, bucket_id, C, N, S, tau, step=BAYES_STEP):
    """Literal Opus 2.2 reference (small inputs only) -> (pred, obj per row (n, G))."""
    cand = _cand_grid(step) * C
    out = np.empty(len(y0))
    objs = np.empty((len(y0), len(cand)))
    for b in np.unique(bucket_id):
        idx = bucket_id == b
        ys = np.clip(y0[idx, None] + np.asarray(pools[int(b)])[None, :], 0, C)
        m = ys >= tau
        e = np.abs(cand[None, :, None] - ys[:, None, :]) / C
        p = np.where(e <= FICR_E1 + FICR_TIE_TOL, 4.0,
                     np.where(e <= FICR_E2 + FICR_TIE_TOL, 3.0, 0.0))
        obj = ((ys[:, None, :] * p / (4 * S) - e / N) * m[:, None, :]).mean(-1)
        out[idx] = cand[obj.argmax(1)]
        objs[idx] = obj
    return out, objs


def selftest_bayes_point(seed: int = 0) -> Dict[str, float]:
    """D030 pre-flight: fast prefix-sum implementation == brute-force reference."""
    rng = np.random.default_rng(seed)
    C = 21600.0
    pools = {0: rng.normal(0, 0.12 * C, 157), 1: rng.normal(0.02 * C, 0.05 * C, 64),
             2: np.concatenate([rng.normal(0, 0.2 * C, 90), [-C, C]])}
    y0 = rng.uniform(0, C, 300)
    bid = rng.integers(0, 3, 300)
    N, S, tau = 4000.0, 4000.0 * 0.45 * C, 0.1 * C
    fast = bayes_point(y0, pools, bid, C, N, S, tau, chunk=37)
    ref, objs = bayes_point_bruteforce(y0, pools, bid, C, N, S, tau)
    cand = _cand_grid(BAYES_STEP) * C
    k_fast = np.rint(fast / (BAYES_STEP * C)).astype(int)
    gap = objs.max(1) - objs[np.arange(len(y0)), k_fast]
    agree = float(np.mean(np.isclose(fast, ref)))
    assert np.all(gap <= 1e-9), f"bayes_point not optimal under brute-force objective (max gap {gap.max()})"
    assert agree >= 0.98, f"bayes_point agreement {agree:.3f} < 0.98"
    assert len(cand) == 401
    print(f"[selftest] bayes_point fast==bruteforce: agree={agree:.4f}, max obj gap={gap.max():.2e}",
          flush=True)
    return {"agree": agree, "max_gap": float(gap.max())}


@dataclass
class _GroupPP:
    C: float
    N: float
    S: float
    dec_edges: np.ndarray
    ter_edges: np.ndarray
    d_fill: float
    pools: Dict[int, np.ndarray]
    resolve: Dict[int, int]
    level_counts: Dict[str, int]


class BayesPostProcessor:
    """Residual-bootstrap Bayes post-processor fit on train-fold inner OOF only."""

    GROUP_KEY = 999

    def __init__(self, step: float = BAYES_STEP, tau_ratio: float = BAYES_TAU_RATIO,
                 chunk: int = BAYES_CHUNK) -> None:
        self.step, self.tau_ratio, self.chunk = step, tau_ratio, chunk
        self.groups_: Dict[str, _GroupPP] = {}

    def _buckets(self, gp: _GroupPP, y0: np.ndarray, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        d = np.where(np.isfinite(d), d, gp.d_fill)
        dec = np.searchsorted(gp.dec_edges, y0 / gp.C, side="right")
        ter = np.searchsorted(gp.ter_edges, d, side="right")
        return dec, ter

    def fit(self, group_ids: np.ndarray, y0_oof: np.ndarray, y_true: np.ndarray,
            disagree: np.ndarray, n_valid_hours: Dict[str, int]) -> "BayesPostProcessor":
        """y0_oof / y_true / disagree: valid (non-outage, labelled) inner-OOF rows of train_df."""
        assert np.isfinite(y0_oof).all() and np.isfinite(y_true).all()
        resid = y_true - y0_oof
        for g in TARGET_COLS:
            m = group_ids == g
            if m.sum() < BAYES_MIN_GROUP:
                raise ValueError(f"Bayes PP {g}: only {int(m.sum())} inner OOF rows")
            C = CAPACITY_KWH[g]
            y, u0, r, d = y_true[m], y0_oof[m] / C, resid[m], disagree[m]
            d_fill = float(np.nanmedian(d)) if np.isfinite(d).any() else 0.0
            d = np.where(np.isfinite(d), d, d_fill)
            # N_g, S_g: annualised expected eval-hour count / eval label sum (train fold only)
            ev = y >= self.tau_ratio * C
            scale = HOURS_PER_YEAR / float(n_valid_hours[g])
            N = float(ev.sum()) * scale
            S = float(y[ev].sum()) * scale
            assert N > 0 and S > 0, f"{g}: no eval hours in train fold"
            dec_edges = np.quantile(u0, np.linspace(0, 1, BAYES_N_DECILES + 1)[1:-1])
            ter_edges = np.quantile(d, np.linspace(0, 1, BAYES_N_TERCILES + 1)[1:-1])
            dec = np.searchsorted(dec_edges, u0, side="right")
            ter = np.searchsorted(ter_edges, d, side="right")
            pools: Dict[int, np.ndarray] = {self.GROUP_KEY: np.sort(r)}
            for k in range(BAYES_N_DECILES):
                dm = dec == k
                if dm.sum() >= BAYES_MIN_DECILE:
                    pools[100 + k] = np.sort(r[dm])
            resolve: Dict[int, int] = {}
            lv = {"fine": 0, "decile": 0, "group": 0}
            for k in range(BAYES_N_DECILES):
                for t in range(BAYES_N_TERCILES):
                    fid = k * BAYES_N_TERCILES + t
                    fm = (dec == k) & (ter == t)
                    if fm.sum() >= BAYES_MIN_FINE:
                        pools[fid] = np.sort(r[fm])
                        resolve[fid] = fid
                        lv["fine"] += 1
                    elif (100 + k) in pools:
                        resolve[fid] = 100 + k
                        lv["decile"] += 1
                    else:
                        resolve[fid] = self.GROUP_KEY
                        lv["group"] += 1
            self.groups_[g] = _GroupPP(C=C, N=N, S=S, dec_edges=dec_edges, ter_edges=ter_edges,
                                       d_fill=d_fill, pools=pools, resolve=resolve, level_counts=lv)
        return self

    def predict(self, group_ids: np.ndarray, y0: np.ndarray, disagree: np.ndarray) -> np.ndarray:
        y0 = np.asarray(y0, dtype=np.float64)
        out = y0.copy()
        for g, gp in self.groups_.items():
            m = group_ids == g
            if not m.any():
                continue
            dec, ter = self._buckets(gp, y0[m], disagree[m])
            fid = dec * BAYES_N_TERCILES + ter
            bid = np.array([gp.resolve[int(f)] for f in fid])
            out[m] = bayes_point(y0[m], gp.pools, bid, gp.C, gp.N, gp.S,
                                 tau=self.tau_ratio * gp.C, step=self.step, chunk=self.chunk)
        return out

    def summary(self) -> Dict[str, object]:
        return {g: {"N": round(gp.N, 1), "S_over_NC": round(gp.S / (gp.N * gp.C), 4),
                    "levels": gp.level_counts, "group_pool": len(gp.pools[self.GROUP_KEY])}
                for g, gp in self.groups_.items()}


# ---------------------------------------------------------------------------
# 4. Shared E-res fold pipeline + stage-2 backends
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EresSpec:
    use_physics: bool      # E012's F1/F2 + fold physics choice (from batch2 run_info)
    add_f346: bool         # E014: F3 (fold) + F4 + F6 (stateless)
    backend: str = "lgb"   # 'lgb' | 'xgb' | 'cat'


@dataclass
class Stage4Context:
    bctx: BatchContext
    diag: Dict[str, List[Dict[str, object]]] = field(default_factory=dict)
    cat_device: str = "GPU"   # sticky: switches to CPU after a GPU failure

    @property
    def seeds(self) -> Tuple[int, ...]:
        return self.bctx.seeds


@dataclass
class FoldData:
    tr_all: pd.DataFrame   # transformed outer-train rows (+ v_hat / sigma / base_kwh)
    tr: pd.DataFrame       # stage-2 training rows (D024/D025 + D028)
    va: pd.DataFrame
    feats2: List[str]


def _dedupe(cols: Sequence[str]) -> List[str]:
    return list(dict.fromkeys(cols))


def _eres_prepare(ctx: Stage4Context, train_df: pd.DataFrame, val_df: pd.DataFrame,
                  spec: EresSpec) -> FoldData:
    b = ctx.bctx
    _assert_fold_guards(train_df, val_df)
    tf = FoldPhysicsTransformer().fit(train_df, b.scada_hourly, b.outage_flags)
    tf.assert_disjoint(val_df)
    tr_all = tf.transform(train_df).reset_index(drop=True)
    va = tf.transform(val_df).reset_index(drop=True)
    if spec.add_f346:
        f3 = F3DirectionalSpeedup().fit(train_df, b.scada_hourly, b.outage_flags)
        f3.assert_disjoint(val_df)
        tr_all, va = f3.transform(tr_all), f3.transform(va)

    feats1 = feature_list(b.base_feats, False)
    if spec.use_physics:
        feats1 += [c for c in FORECAST_PHYSICS_COLS if c not in feats1]
    if spec.add_f346:
        feats1 += [c for c in F46_COLS if c not in feats1]       # F3 is SCADA-fold -> not stage-1
    s1 = nested_stage1_wind(b, tr_all, va, feats1, seed=b.seeds[0])
    tr_all["v_hat"], va["v_hat"] = s1["v_hat_tr"], s1["v_hat_va"]
    tr_all["v_hat_sigma"], va["v_hat_sigma"] = s1["sigma_tr"], s1["sigma_va"]
    tr_all["base_kwh"] = _eres_base_kwh(tf, tr_all, s1["v_hat_tr"], s1["sigma_tr"])
    va["base_kwh"] = _eres_base_kwh(tf, va, s1["v_hat_va"], s1["sigma_va"])

    tr = _filter_train_fold(tr_all, b.outage_flags, truncate=True)
    feats2 = feature_list(b.base_feats, spec.use_physics) + STAGE2_ERES_COLS
    if spec.add_f346:
        feats2 += F3_COLS + F46_COLS
    feats2 = _dedupe(feats2)
    assert not (set(feats2) & _FORBIDDEN) and ISSUE_COL not in feats2
    return FoldData(tr_all=tr_all, tr=tr, va=va, feats2=feats2)


def _resolve_additive(p_with: np.ndarray, p_zero: np.ndarray, base: np.ndarray,
                      tag: str) -> Tuple[np.ndarray, str]:
    """Verify how the library applied the base margin; return base-inclusive predictions."""
    d = p_with - p_zero
    tol = max(1.0, 1e-4 * float(np.max(np.abs(base))))
    if np.allclose(d, base, atol=tol, rtol=0):
        return p_with, "margin_included"
    if np.allclose(d, 0.0, atol=tol, rtol=0):
        return base + p_zero, "margin_ignored->base_added"
    raise AssertionError(f"{tag}: prediction is neither base+f nor f (max|d-base|="
                         f"{np.max(np.abs(d - base)):.3f})")


def _stage2_lgb(X_tr, y, w, base_tr, X_va, base_va, seed: int) -> np.ndarray:
    import lightgbm as lgb
    cols = list(X_tr.columns)
    m = lgb.LGBMRegressor(random_state=seed, **_model_kwargs(cols, _lgb_params()))
    m.fit(X_tr, y, sample_weight=w, init_score=_as_init_score(base_tr),
          categorical_feature=_cat_feature_arg(X_tr))
    return base_va + m.predict(X_va)  # predict() excludes init_score (E012 parity)


XGB_PARAMS = dict(
    objective="reg:absoluteerror", device="cuda", tree_method="hist", n_estimators=600,
    learning_rate=0.03, max_depth=6, min_child_weight=60, subsample=0.8, colsample_bytree=0.8,
    reg_lambda=5.0, enable_categorical=True,
)


def _stage2_xgb(ctx: Stage4Context, X_tr, y, w, base_tr, X_va, base_va, seed: int) -> np.ndarray:
    import xgboost as xgb
    m = xgb.XGBRegressor(random_state=seed, **XGB_PARAMS)
    m.fit(X_tr, y, sample_weight=w, base_margin=_as_init_score(base_tr), verbose=False)
    bva = _as_init_score(base_va)
    p_with = m.predict(X_va, base_margin=bva).astype(np.float64)
    p_zero = m.predict(X_va, base_margin=np.zeros_like(bva)).astype(np.float64)
    pred, mode = _resolve_additive(p_with, p_zero, bva, "xgb")
    ctx.diag.setdefault("xgb", []).append({"seed": seed, "margin_mode": mode,
                                           "device": m.get_params().get("device")})
    return pred


CAT_PARAMS = dict(
    loss_function="MAE", iterations=900, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
    verbose=0, allow_writing_files=False, boost_from_average=False,
)


def _cat_frame(X: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    X = X.copy()
    cats = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
    for c in cats:
        X[c] = X[c].astype(str)
    return X, cats


def _stage2_cat(ctx: Stage4Context, X_tr, y, w, base_tr, X_va, base_va, seed: int) -> np.ndarray:
    from catboost import CatBoostRegressor, Pool
    Xt, cats = _cat_frame(X_tr)
    Xv, _ = _cat_frame(X_va)
    btr, bva = _as_init_score(base_tr), _as_init_score(base_va)
    pool_tr = Pool(Xt, label=y, weight=w, baseline=btr, cat_features=cats)

    def _fit(device: str):
        m = CatBoostRegressor(task_type=device, random_seed=seed, **CAT_PARAMS)
        m.fit(pool_tr)
        return m

    fallback_err = None
    if ctx.cat_device == "GPU":
        try:
            m = _fit("GPU")
        except Exception as e:  # noqa: BLE001 - CatBoostError / CUDA errors -> explicit CPU fallback
            fallback_err = f"{type(e).__name__}: {e}"
            print(f"[WARN] CatBoost GPU failed ({fallback_err}) -> CPU fallback (sticky)", flush=True)
            ctx.cat_device = "CPU"
            m = _fit("CPU")
    else:
        m = _fit("CPU")
    p_with = np.asarray(m.predict(Pool(Xv, baseline=bva, cat_features=cats)), dtype=np.float64)
    p_zero = np.asarray(m.predict(Pool(Xv, cat_features=cats)), dtype=np.float64)
    pred, mode = _resolve_additive(p_with, p_zero, bva, "catboost")
    ctx.diag.setdefault("cat", []).append({"seed": seed, "margin_mode": mode,
                                           "device": ctx.cat_device, "gpu_error": fallback_err})
    return pred


def _stage2_predict(ctx: Stage4Context, fd: FoldData, backend: str,
                    fit_df: pd.DataFrame, pred_df: pd.DataFrame,
                    seeds: Sequence[int]) -> np.ndarray:
    """Seed-averaged base-inclusive stage-2 prediction for pred_df rows (unclipped)."""
    X_tr = _with_categoricals(fit_df, fd.feats2)
    X_va = _with_categoricals(pred_df, fd.feats2)
    y = fit_df["target_kwh"].to_numpy(dtype=np.float64)
    w = _group_weights(fit_df["group_id"].to_numpy())
    base_tr = fit_df["base_kwh"].to_numpy(dtype=np.float64)
    base_va = pred_df["base_kwh"].to_numpy(dtype=np.float64)
    preds = []
    for seed in seeds:
        if backend == "lgb":
            preds.append(_stage2_lgb(X_tr, y, w, base_tr, X_va, base_va, seed))
        elif backend == "xgb":
            preds.append(_stage2_xgb(ctx, X_tr, y, w, base_tr, X_va, base_va, seed))
        elif backend == "cat":
            preds.append(_stage2_cat(ctx, X_tr, y, w, base_tr, X_va, base_va, seed))
        else:
            raise ValueError(f"Unknown backend {backend}")
    return np.mean(preds, axis=0)


def make_fp_eres(ctx: Stage4Context, spec: EresSpec) -> FitPredictFn:
    """E014 / E015: E-res pooled with optional F3/F4/F6 and a pluggable stage-2 backend."""

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        fd = _eres_prepare(ctx, train_df, val_df, spec)
        p = _stage2_predict(ctx, fd, spec.backend, fd.tr, fd.va, ctx.seeds)
        return _finalize(p, fd.va)

    return fit_predict


def select_alpha_per_group(
    group_ids: np.ndarray, y0: np.ndarray, y_bayes: np.ndarray, y_true: np.ndarray,
    grid: Sequence[float] = None,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """alpha_g = argmax official group Score (src.metrics.evaluate_group) of
    clip((1-a) y0 + a y_bayes, 0, C) over train-fold valid (non-outage) inner-OOF rows.
    Ties -> smallest alpha (conservative)."""
    grid = list(BAYES_ALPHA_GRID if grid is None else grid)
    alphas: Dict[str, float] = {}
    curves: Dict[str, Dict[str, float]] = {}
    for g in TARGET_COLS:
        m = group_ids == g
        if not m.any():
            continue
        C = CAPACITY_KWH[g]
        scores = []
        for a in grid:
            yb = np.clip((1.0 - a) * y0[m] + a * y_bayes[m], 0.0, C)
            scores.append(float(evaluate_group(y_true[m], yb, C)["score"]))
        k = int(np.argmax(scores))          # first max -> smallest alpha on ties
        alphas[g] = float(grid[k])
        curves[g] = {f"{a:.2f}": round(s, 5) for a, s in zip(grid, scores)}
    return alphas, curves


def _caps(df: pd.DataFrame) -> np.ndarray:
    return df["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)


def make_fp_e013(ctx: Stage4Context, use_physics: bool) -> FitPredictFn:
    """E012 stage-2 + Bayes post-processing fit on train-fold inner OOF only."""
    spec = EresSpec(use_physics=use_physics, add_f346=False, backend="lgb")
    pp_diag = ctx.diag.setdefault("bayes", [])

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        b = ctx.bctx
        fd = _eres_prepare(ctx, train_df, val_df, spec)
        y0_va = _finalize(_stage2_predict(ctx, fd, "lgb", fd.tr, fd.va, ctx.seeds), fd.va)

        # --- inner OOF of stage-2 over the OUTER train fold (train_df rows only) ---
        tr_all = fd.tr_all
        inner_seeds = ctx.seeds[:BAYES_INNER_SEEDS]
        y0_inner = np.full(len(tr_all), np.nan, dtype=np.float64)
        for fit_m, val_m in inner_purged_month_blocks(tr_all["forecast_kst_dtm"]):
            fit_rows = _filter_train_fold(tr_all.loc[fit_m], b.outage_flags, truncate=True)
            if len(fit_rows) < 500:
                raise ValueError(f"Inner stage-2 fit has only {len(fit_rows)} rows")
            pred_rows = tr_all.loc[val_m]
            y0_inner[val_m] = _finalize(
                _stage2_predict(ctx, fd, "lgb", fit_rows, pred_rows, inner_seeds), pred_rows)
        assert np.isfinite(y0_inner).all(), "Inner stage-2 OOF incomplete"

        y_tr = tr_all["target_kwh"].to_numpy(dtype=np.float64)
        valid = np.isfinite(y_tr) & ~_outage_mask(tr_all, b.outage_flags)
        g_tr = tr_all["group_id"].to_numpy()
        n_valid = {g: int((valid & (g_tr == g)).sum()) for g in TARGET_COLS}
        pp = BayesPostProcessor().fit(g_tr[valid], y0_inner[valid], y_tr[valid],
                                      _disagreement(tr_all)[valid], n_valid)

        # --- alpha_g shrinkage: in-sample pools on inner OOF (train_df rows only) ---
        g_v, y0_v, yt_v = g_tr[valid], y0_inner[valid], y_tr[valid]
        yb_inner = pp.predict(g_v, y0_v, _disagreement(tr_all)[valid])
        alphas, alpha_curve = select_alpha_per_group(g_v, y0_v, yb_inner, yt_v)

        g_va = fd.va["group_id"].to_numpy()
        y_bayes_va = _finalize(pp.predict(g_va, y0_va, _disagreement(fd.va)), fd.va)
        a_va = pd.Series(g_va).map(alphas).to_numpy(dtype=np.float64)
        assert np.isfinite(a_va).all(), "alpha_g missing for a validation group"
        y_b = _finalize((1.0 - a_va) * y0_va + a_va * y_bayes_va, fd.va)

        shift = {g: float(np.mean(y_b[g_va == g] - y0_va[g_va == g])) for g in TARGET_COLS
                 if (g_va == g).any()}
        full_shift_c = {g: round(float(np.mean(y_bayes_va[g_va == g] - y0_va[g_va == g]))
                                 / CAPACITY_KWH[g], 5) for g in TARGET_COLS if (g_va == g).any()}
        shift_c = {g: round(v / CAPACITY_KWH[g], 5) for g, v in shift.items()}
        inner_mae_c = {g: round(float(np.mean(np.abs((y_tr - y0_inner)[valid & (g_tr == g)]))
                                      / CAPACITY_KWH[g]), 5) for g in TARGET_COLS}
        rec = {"n_val": int(len(g_va)), "mean_shift_kwh": {g: round(v, 1) for g, v in shift.items()},
               "mean_shift_over_C": shift_c, "full_bayes_shift_over_C": full_shift_c,
               "alpha_g": alphas, "inner_score_by_alpha": alpha_curve,
               "inner_oof_mae_over_C": inner_mae_c, "pp": pp.summary()}
        pp_diag.append(rec)
        print(f"[E013] fold#{len(pp_diag)} alpha_g = {alphas} | applied shift/C = {shift_c} "
              f"(alpha=1: {full_shift_c}) | "
              f"overall {float(np.mean(y_b - y0_va)):+.1f} kWh | inner OOF MAE/C = {inner_mae_c}",
              flush=True)
        return y_b

    return fit_predict


# ---------------------------------------------------------------------------
# 5. Reporting / checkpoint helpers
# ---------------------------------------------------------------------------

def _score(res: Dict[str, object], gate: str, view: str) -> float:
    return float(res[gate][view]["overall"]["score"])


def _group_score(res: Dict[str, object], gate: str, view: str, g: str) -> float:
    return float(res[gate][view]["per_group"][g]["score"])


def _load_json(path) -> Dict[str, object]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("meta", {})
        data.setdefault("experiments", {})
        return data
    return {"meta": {}, "experiments": {}}


def _save_checkpoint(data: Dict[str, object]) -> None:
    tmp = RESULT_JSON_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def _oof_paths(key: str):
    return ARTIFACTS_DIR / f"oof_{key}_holdout.parquet", ARTIFACTS_DIR / f"oof_{key}_cv.parquet"


def _load_ref() -> Optional[Dict[str, object]]:
    return _load_json(BATCH2_JSON_PATH)["experiments"].get(REF_KEY)


def e012_use_physics(smoke: bool) -> Tuple[bool, str]:
    ref = _load_ref()
    if ref is None or "use_physics" not in ref.get("run_info", {}):
        if smoke:
            return True, "smoke: E012 run_info unavailable -> physics features (code-path coverage)"
        raise RuntimeError(f"{REF_KEY} run_info.use_physics missing in {BATCH2_JSON_PATH.name}")
    up = bool(ref["run_info"]["use_physics"])
    return up, f"E012 run_info.use_physics={up} (exact E012 feature set)"


def select_e015_features(experiments: Dict[str, object], smoke: bool) -> Tuple[bool, str]:
    """E014 features iff E014 > E012 on Gate A Clean OR Gate B Clean."""
    if smoke:
        return True, "smoke: F3/F4/F6 included (code-path coverage)"
    ref, e014 = _load_ref(), experiments.get("E014_eres_f346")
    if ref is None or e014 is None:
        raise RuntimeError("E015 needs completed E014_eres_f346 (stage4) and E012_eres_pooled (batch2).")
    a_up = _score(e014, "gate_a", CLEAN) > _score(ref, "gate_a", CLEAN)
    b_up = _score(e014, "gate_b", CLEAN) > _score(ref, "gate_b", CLEAN)
    use = bool(a_up or b_up)
    return use, f"E014 vs E012: A_up={a_up}, B_up={b_up} -> {'E014 (+F3/F4/F6)' if use else 'E012'} features"


def _print_table(results: Dict[str, Dict[str, object]]) -> None:
    ref = _load_ref()
    rows = dict(results)
    if ref is not None:
        rows = {f"{REF_KEY}(ref)": ref, **rows}
    ref_a = _score(ref, "gate_a", CLEAN) if ref else None
    ref_b = _score(ref, "gate_b", CLEAN) if ref else None
    print("\n" + "=" * 140)
    print("STAGE 4 SUMMARY  (Clean = excl_partial_outage; deltas vs E012_eres_pooled)")
    print("=" * 140)
    hdr = (f"{'Experiment':24s} | {'A Full':7s} | {'A Clean':7s} | {'dA Cln':7s} | {'B Full':7s} | "
           f"{'B Clean':7s} | {'dB Cln':7s} | {'G1 A-Cln':8s} | {'G2 A-Cln':8s} | {'G3 A-Cln':8s}")
    print(hdr)
    print("-" * len(hdr))
    for k, r in rows.items():
        a, bb = _score(r, "gate_a", CLEAN), _score(r, "gate_b", CLEAN)
        da = f"{a - ref_a:+.4f}" if ref_a is not None else "   -   "
        db = f"{bb - ref_b:+.4f}" if ref_b is not None else "   -   "
        print(f"{k:24s} | {_score(r, 'gate_a', 'full'):.4f}  | {a:.4f}  | {da} | "
              f"{_score(r, 'gate_b', 'full'):.4f}  | {bb:.4f}  | {db} | "
              + " | ".join(f"{_group_score(r, 'gate_a', CLEAN, g):.4f}  " for g in TARGET_COLS))


# ---------------------------------------------------------------------------
# 6. Driver
# ---------------------------------------------------------------------------

def _build_stage4_context(seeds: Sequence[int], rebuild_base: bool) -> Stage4Context:
    bctx = _build_context(seeds, rebuild_base)
    base = add_stage4_stateless_features(bctx.base)
    assert len(base) == len(bctx.base)
    bctx.base = base
    print(f"[stage4 context] base={base.shape} | +F4={len(F4_COLS)} +F6={len(F6_COLS)} "
          f"(+F3={len(F3_COLS)} fold-fit)", flush=True)
    return Stage4Context(bctx=bctx)


def _make_experiment(key: str, ctx: Stage4Context, experiments: Dict[str, object],
                     smoke: bool) -> Tuple[FitPredictFn, str, Dict[str, object]]:
    use_phys, reason = e012_use_physics(smoke)
    info: Dict[str, object] = {"use_physics": use_phys, "e012_feature_source": reason}
    if key == "E013_bayes_pp":
        return (make_fp_e013(ctx, use_phys),
                f"E012 + Bayes FICR point (resid bootstrap, tau=0.1C, step={BAYES_STEP}C, "
                f"buckets dec x terc, inner 6-fold OOF)", info)
    if key == "E014_eres_f346":
        info["add_f346"] = True
        return (make_fp_eres(ctx, EresSpec(use_phys, True, "lgb")),
                "E012 + F3 dir speed-up (fold) + F4 stability + F6 within-run dynamics", info)
    add, why = select_e015_features(experiments, smoke)
    print(f"[{key}] {why}", flush=True)
    info.update({"add_f346": add, "feature_selection": why})
    if key == "E015_eres_cuda_xgb":
        info["xgb_params"] = XGB_PARAMS
        return (make_fp_eres(ctx, EresSpec(use_phys, add, "xgb")),
                "E-res pooled stage-2 = XGBoost CUDA reg:absoluteerror, base_margin=base_kwh", info)
    if key == "E015_eres_cuda_cat":
        info["cat_params"] = CAT_PARAMS
        return (make_fp_eres(ctx, EresSpec(use_phys, add, "cat")),
                "E-res pooled stage-2 = CatBoost GPU MAE, Pool baseline=base_kwh", info)
    raise KeyError(key)


def _diag_snapshot(ctx: Stage4Context, key: str) -> Dict[str, object]:
    if key == "E013_bayes_pp":
        folds = ctx.diag.get("bayes", [])
        return {"alpha_g_per_fold": [f["alpha_g"] for f in folds], "bayes_folds": folds}
    if key == "E015_eres_cuda_xgb":
        d = ctx.diag.get("xgb", [])
        return {"margin_modes": sorted({x["margin_mode"] for x in d}),
                "devices": sorted({str(x["device"]) for x in d})}
    if key == "E015_eres_cuda_cat":
        d = ctx.diag.get("cat", [])
        return {"margin_modes": sorted({x["margin_mode"] for x in d}),
                "devices": sorted({str(x["device"]) for x in d}),
                "gpu_errors": [x["gpu_error"] for x in d if x["gpu_error"]]}
    return {}


def run_stage4(
    only: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    force: bool = False,
    smoke: bool = False,
    rebuild_base: bool = False,
) -> Dict[str, object]:
    selected = [k for k in ALL_EXP_KEYS if (not only or k in only)]  # dependency order
    ckpt = _load_json(RESULT_JSON_PATH)
    experiments: Dict[str, object] = ckpt["experiments"]

    if smoke:
        selftest_bayes_point()
        seeds = tuple(seeds)[:1]
        ctx = _build_stage4_context(seeds, rebuild_base)
        for key in selected:
            ctx.diag.clear()
            fp, desc, _ = _make_experiment(key, ctx, experiments, smoke=True)
            t0 = time.perf_counter()
            res = run_gate_a_only(ctx.bctx.base, ctx.bctx.outage_flags, fp, f"{key}: {desc}")
            print(f"[SMOKE done] {key} in {time.perf_counter() - t0:.1f}s | "
                  f"Gate A Clean = {res[CLEAN]['overall']['score']:.4f} (1 seed; checkpoint untouched)"
                  f" | diag={json.dumps(_diag_snapshot(ctx, key), default=float)[:600]}", flush=True)
        return {"smoke": True}

    todo = [k for k in selected if force or k not in experiments]
    for k in selected:
        if k not in todo:
            print(f"[skip] {k} already in {RESULT_JSON_PATH.name} (use --force to re-run)", flush=True)

    if todo:
        ctx = _build_stage4_context(seeds, rebuild_base)
        ckpt["meta"].update({
            "reference": f"{REF_KEY} ({BATCH2_JSON_PATH.name})",
            "preprocessing": ["D024", "D025", "D026", "D028", "D029"],
            "f3_cols": F3_COLS, "f4_cols": F4_COLS, "f6_cols": F6_COLS,
            "bayes": {"tau_ratio": BAYES_TAU_RATIO, "step": BAYES_STEP, "chunk": BAYES_CHUNK,
                      "min_fine": BAYES_MIN_FINE, "min_decile": BAYES_MIN_DECILE,
                      "inner_seeds": BAYES_INNER_SEEDS},
        })
        for key in todo:
            ctx.diag.clear()
            fp, desc, info = _make_experiment(key, ctx, experiments, smoke=False)
            print(f"\n[start] {key}: {desc} | seeds={list(ctx.seeds)}", flush=True)
            t0 = time.perf_counter()
            res = run_dual_gate_experiment(ctx.bctx.base, ctx.bctx.outage_flags, fp, f"{key}: {desc}")
            elapsed = time.perf_counter() - t0
            hold_path, cv_path = _oof_paths(key)
            res["holdout_pred"].to_parquet(hold_path, index=False)
            res["cv_oof"].to_parquet(cv_path, index=False)
            experiments[key] = {
                "gate_a": res["gate_a"],
                "gate_b": res["gate_b"],
                "run_info": {
                    "desc": desc, **info,
                    "seeds": list(ctx.seeds),
                    "stage1_seed": ctx.seeds[0],
                    "diag": _diag_snapshot(ctx, key),
                    "elapsed_sec": round(elapsed, 1),
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            }
            _save_checkpoint(ckpt)
            print(f"[done] {key} in {elapsed:.1f}s | Gate A Clean = {_score(res, 'gate_a', CLEAN):.4f} | "
                  f"Gate B Clean = {_score(res, 'gate_b', CLEAN):.4f} | saved checkpoint + OOF", flush=True)

    done = {k: experiments[k] for k in ALL_EXP_KEYS if k in experiments}
    if done:
        _print_table(done)
    else:
        print("[summary] no completed experiments.", flush=True)
    return ckpt


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 4 (E013-E015) with checkpoint/resume")
    p.add_argument("--only", nargs="+", choices=list(ALL_EXP_KEYS), default=None,
                   help="Run only these keys (dependency order enforced; E015 needs E014 done)")
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
                   help="Stage-2 seeds to average (default: 42 2024 2026); stage-1 uses the first")
    p.add_argument("--force", action="store_true", help="Re-run keys already in the checkpoint")
    p.add_argument("--smoke", action="store_true",
                   help="D030 pre-flight: bayes self-test + Gate A only, first seed, no checkpoint")
    p.add_argument("--rebuild-base", action="store_true",
                   help="Rebuild artifacts/train_stage3_base.parquet")
    return p.parse_args(argv)


if __name__ == "__main__":
    _a = _parse_args()
    run_stage4(only=_a.only, seeds=_a.seeds, force=_a.force, smoke=_a.smoke,
               rebuild_base=_a.rebuild_base)
