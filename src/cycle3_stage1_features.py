"""Cycle 3 / E022 + E023: F7 24h trajectory features, multi-family Stage-1 hub wind (v2) and
Full-Support Smooth-FICR (D028 truncation removed) on top of the Cycle 2 E019 pipeline.

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference: E019_smooth_ficr (runs/cycle2/metrics/cycle2_experiments.json, read-only)
            E021 super-ensemble Gate A Clean 0.6667 / Gate B Clean 0.6589 (cycle3_design_spec §0)
 Spec:      runs/cycle3/reports/cycle3_design_spec.md  §1 (C3-D1..D4), §2 (E022, E023)
 Outputs:   ONLY runs/cycle3/{metrics,oofs}
              metrics/cycle3_experiments.json   (atomic merge-write; finished keys skipped unless --force)
              metrics/f7_spatial_cache.parquet  (+ _meta.json)  forecast-only F7 panel
              oofs/oof_{key}_{holdout,cv}.parquet

 [0] Forecast panels (forecast-only, whitelist asserted, no label / SCADA file ever opened)
       F5  : runs/cycle2/metrics/f5_f8_cache.parquet (Cycle 2 E017, read-only; must exist)
             -> F5_STATELESS + 16 raw grid speeds (PCA helper, never a feature)
       F7s : build_f7_spatial_cache() reads ONLY ldaps_{train,test}.csv u10/v10 (+meta) via
             cycle2_features._load_source (issue guard: data_available == D-1 13:00 KST)
             per hour: least-squares plane u = a + b x + c y over the 16 LDAPS grids (local
             equirectangular metres) -> vort = dv/dx - du/dy, div = du/dx + dv/dy  [1e-5 s^-1],
             ws spatial std over the 16 grids.
             per (hour, group): near-grid ws10 on the continuous train+test hourly axis ->
             midnight jump of issue I:  J(I) = ws(I+12h | issue I) - ws(I+11h | issue I-24h)
             (D004: lead-35 of the previous run is public at I; asserted issue(src) <= I),
             broadcast to all 24 hours of issue I. 2025-01-01 test run links to the 2024-12-31
             00:00 TRAIN forecast hour (forecast columns only); missing source -> NaN.
 [1] build_cycle3_base(df, split)  (stateless, safe before any split)
       + issue_dtm (if absent) + F5 stateless/raw (cache split == split) + F7:
         day (same issue_dtm, 24 h): f7_day_ws10_{mean,std,max,min,range}, f7_ws10_minus_daymean,
                                     f7_day_gfs100_{std,range}, f7_gfs100_minus_daymean
         within-issue lags/leads  : f7_ws10_t{m,p}{2,3,6}, f7_ws10_ramp6h = ws(t+3)-ws(t-3),
                                     f7_gfs100_t{m,p}3  (lookup keyed by (group, t+-k) AND equal
                                     issue_dtm -> never crosses a forecast run; asserted by lead)
         gust ratio               : f7_gust_ratio = gfs_surface_0_gust_near / max(gfs_ws100_near, 1)
         midnight / spatial       : f7_midnight_{ws,abs}_jump, f7_ldaps_{vort,vort_abs,div_abs,
                                     ws_spatial_std}   (LEFT merge of F7s, 1:1 asserted)
 [2] Harness  src.validate.run_dual_gate_experiment (Gate A 2024 holdout + Gate B purged 12-fold)
 [3] prepare_cycle3_fold(ctx, train_df, val_df, spec)   (everything fit on train_df ONLY)
       FoldPhysicsTransformer -> F3 -> F5 PCA (+ f5_ws10_idw_hub)        (assert_disjoint(val))
       stage-1 features = E014 feats1 + F5_STAGE1 + F7_COLS
       spec.stage1 == 'v1': stage3_batch2.nested_stage1_wind (E019 parity, single LightGBM)
       spec.stage1 == 'v2': nested_stage1_wind_v2 (E022b)
             same inner 6-fold purged(+-48h) month blocks inside the OUTER train fold (D022),
             3 families per inner fold: LGB regression (L2), LGB regression_l1 (== the v1
             model's objective; _lgb_params default), XGBoost reg:squarederror device='cuda'
             tree_method='hist' (CUDA error -> sticky CPU fallback, logged).
             blend weights w_f ~ 1/MSE_f of the inner OOF (train fold, non-outage SCADA rows)
             v_ens_std = std over families (val: mean over inner folds of per-fold std)
             sigma_hat: per group NNLS  |r| ~ c0 + c1 sigma_bucket(disagreement quartiles)
                        + c2 v_ens_std + c3 f7_day_ws10_std  -> sigma = sqrt(pi/2) * fit,
                        clipped to [0.25, 3] x residual std  (train-fold OOF residuals only)
             stage-2 extras: s1_v_ens_std, s1_v_l1_minus_l2
       base_kwh = Gauss-Hermite smoothed PC_g(v_hat, sigma_hat)   (stage3_batch2._eres_base_kwh)
       stage-2 rows: D024/D025 outage removed; + D028 y >= 0.1C truncation unless full_support
 [4] Stage-2 objective (src.smooth_ficr; lam = 0.5, GN hessian, s 0.02 -> 0.01 -> 0.005)
       truncated   : fit_smooth_ficr_lgb (byte-identical E019 path)
       full_support: FullSupportSmoothFicrObjective  (E023)
             y >= 0.1C : wN, wF exactly as compute_omegas on the eval rows (mean-1 over eval rows)
             y <  0.1C : wF = 0 (not FICR-evaluated), wN = alpha_low * wN_base  (downside anchor)
             group weight w_g = (N_max/N_g)^0.5 counted on eval rows (E019 parity)
 [5] Keys (D009 cumulative single changes)
       E022a_f57_sficr        E019(lam .5) + F5 + F7                 (stage-1 v1, D028 kept)
       E022b_s1v2_sficr       E022a + nested_stage1_wind_v2
       E023_fullsupport_sficr E022b + Full-Support Smooth-FICR alpha_low = 0.25 (--alpha-low)
       E023_fullsupport_a050  E022b + Full-Support alpha_low = 0.50
       run_info also stores the C3-D3 residual-bias table (by within-group pred-quintile).
 [6] CLI
       --selftest : F7 issue boundary / midnight jump / vort-div synthetic + real cache guards,
                    full-support omegas (wF == 0 on y < 0.1C) + objective grad + mini LGB fit,
                    CUDA XGB stage-1 smoke (fallback reported). No experiment checkpoint write.
       --smoke    : selftest + Gate A only, seed 42, 200 trees (stage-1 v2 and stage-2),
                    E022a/E022b/E023_fullsupport_sficr, checkpoint untouched.
       --only K1,K2 --seeds 42,2024,2026 --force --alpha-low 0.25

 Leakage boundary
   - F5/F7 are forecast-only (column whitelist + forbidden-token asserts); every F7 value comes
     from issue_dtm <= current issue_dtm (within-run lookups or the previous run's lead-35 hour).
   - SCADA only as stage-1 TARGET / fold statistics on train_df rows (D008/D022); val_df never has
     target columns (asserted). Stage-1 blend weights / sigma regression use train-fold OOF only.
   - No early stopping, no validation-driven choice inside a run.

 Applied decisions: D001 D002 D004 D008 D009 D014 D018 D019 D020 D022 D024 D025 D026 D028(E022)
                    D029 D030

 Run:
   .venv\\Scripts\\python.exe -m src.cycle3_stage1_features --selftest
   .venv\\Scripts\\python.exe -m src.cycle3_stage1_features --smoke
   .venv\\Scripts\\python.exe -m src.cycle3_stage1_features --only E022a_f57_sficr,E022b_s1v2_sficr --seeds 42,2024,2026
   .venv\\Scripts\\python.exe -m src.cycle3_stage1_features --only E023_fullsupport_sficr,E023_fullsupport_a050 --force
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import CAPACITY_KWH, EVAL_MIN_RATIO, LDAPS_TEST_PATH, LDAPS_TRAIN_PATH, ROOT_DIR, TARGET_COLS
from src.cycle2_features import (
    CACHE_PATH as F5F8_CACHE_PATH,
    F5_PCA,
    F5_RAW_WS,
    F5_STAGE1,
    F5_STAGE2,
    F5_STATELESS,
    GRID_MAP_PATH,
    R_EARTH,
    TRAIN_END,
    FoldF5PCATransformer,
    _L_U10,
    _L_V10,
    _META,
    _assert_forecast_only_cols,
    _json_default,
    _load_source,
    _pivot,
    load_or_build_f5f8_cache,
)
from src.features import FORECAST_PHYSICS_COLS, FoldPhysicsTransformer, feature_list
from src.smooth_ficr import (
    DELTA,
    LAMBDA_DEFAULT,
    OBJ_SCALE,
    S_SCHEDULE,
    SficrConfig,
    SmoothFicrObjective,
    compute_omegas,
    fit_smooth_ficr_lgb,
    grad as sficr_grad,
    smooth_ficr_loss,
)
from src.stage3_batch2 import (
    CLEAN,
    SIGMA_MIN_COUNT,
    STAGE1_OVERRIDE,
    STAGE2_ERES_COLS,
    _apply_sigma,
    _as_init_score,
    _assert_fold_guards,
    _cat_feature_arg,
    _disagreement,
    _eres_base_kwh,
    _finalize,
    _fit_sigma_buckets,
    _group_weights,
    _lgb_params,
    _outage_mask,
    _scada_wind_target,
    _stage1_X,
    _with_categoricals,
    inner_purged_month_blocks,
    nested_stage1_wind,
    run_gate_a_only,
)
from src.stage3_experiments import KEY_COLS, _filter_train_fold
from src.stage4_experiments import (
    F3_COLS,
    F46_COLS,
    ISSUE_COL,
    F3DirectionalSpeedup,
    FoldData,
    Stage4Context,
    _build_stage4_context,
    _dedupe,
    e012_use_physics,
    issue_dtm_from_forecast,
)

# ---------------------------------------------------------------------------
# 0. Paths / constants (Cycle 3 outputs only under runs/cycle3)
# ---------------------------------------------------------------------------

CYCLE3_DIR = ROOT_DIR / "runs" / "cycle3"
METRICS_DIR = CYCLE3_DIR / "metrics"
OOFS_DIR = CYCLE3_DIR / "oofs"
RESULT_JSON_PATH = METRICS_DIR / "cycle3_experiments.json"
F7_CACHE_PATH = METRICS_DIR / "f7_spatial_cache.parquet"
F7_CACHE_META_PATH = METRICS_DIR / "f7_spatial_cache_meta.json"
CYCLE2_JSON_PATH = ROOT_DIR / "runs" / "cycle2" / "metrics" / "cycle2_experiments.json"  # read-only
REF_KEY = "E019_smooth_ficr"
E021_REF = {"gate_a": 0.6667, "gate_b": 0.6589}

F7_CACHE_VERSION = "c3f7-v1"
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)
SMOKE_N_ESTIMATORS = 200
ALPHA_LOW_DEFAULT = 0.25
H_NS = 3_600_000_000_000
N_LDAPS_GRIDS = 16
VORT_SCALE = 1.0e5                       # vort / div reported in 1e-5 s^-1

_FORBIDDEN = {"target_kwh", "capacity_factor"}

# --- F7 column contract ---
_WS10, _GFS100, _GUST = "ldaps_ws10_near", "gfs_ws100_near", "gfs_surface_0_gust_near"
F7_DAY_COLS: List[str] = [
    "f7_day_ws10_mean", "f7_day_ws10_std", "f7_day_ws10_max", "f7_day_ws10_min", "f7_day_ws10_range",
    "f7_ws10_minus_daymean", "f7_day_gfs100_std", "f7_day_gfs100_range", "f7_gfs100_minus_daymean",
]
WS10_SHIFTS: Tuple[int, ...] = (2, -2, 3, -3, 6, -6)          # +k = t-k (lag), -k = t+k (lead)
GFS100_SHIFTS: Tuple[int, ...] = (3, -3)


def _shift_name(prefix: str, k: int) -> str:
    return f"f7_{prefix}_t{'m' if k > 0 else 'p'}{abs(k)}"


F7_LAG_COLS: List[str] = ([_shift_name("ws10", k) for k in WS10_SHIFTS] + ["f7_ws10_ramp6h"]
                          + [_shift_name("gfs100", k) for k in GFS100_SHIFTS])
F7_GUST_COLS: List[str] = ["f7_gust_ratio"]
F7_MIDNIGHT_COLS: List[str] = ["f7_midnight_ws_jump", "f7_midnight_abs_jump"]
F7_SPATIAL_COLS: List[str] = ["f7_ldaps_vort", "f7_ldaps_vort_abs", "f7_ldaps_div_abs",
                              "f7_ldaps_ws_spatial_std"]
F7_CACHE_FEATURE_COLS: List[str] = F7_MIDNIGHT_COLS + F7_SPATIAL_COLS
F7_HELPER_NEAR = "f7h_ldaps_ws10_near"                       # consistency helper, NEVER a feature
F7_COLS: List[str] = F7_DAY_COLS + F7_LAG_COLS + F7_GUST_COLS + F7_CACHE_FEATURE_COLS
F57_STATELESS_COLS: List[str] = list(F5_STATELESS) + F7_COLS  # F5_PCA / F5_HUB are fold-fit
F7_CACHE_COLS_WHITELIST = {"forecast_kst_dtm", "group_id", "split", ISSUE_COL, "cache_version",
                           F7_HELPER_NEAR, *F7_CACHE_FEATURE_COLS}

# --- Stage-1 v2 ---
S1_FAMILIES: Tuple[str, ...] = ("lgb_l2", "lgb_l1", "xgb_cuda")
S1V2_COLS: List[str] = ["s1_v_ens_std", "s1_v_l1_minus_l2"]
XGB_S1_PARAMS = dict(objective="reg:squarederror", tree_method="hist", n_estimators=500,
                     learning_rate=0.03, max_depth=7, min_child_weight=50, subsample=0.8,
                     colsample_bytree=0.8, reg_lambda=5.0)
SIGMA_CLIP = (0.25, 3.0)


def _ensure_dirs() -> None:
    for d in (METRICS_DIR, OOFS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _need(df: pd.DataFrame, cols: Sequence[str], what: str) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise KeyError(f"{what} requires columns {miss}")


def _ns(s) -> np.ndarray:
    return pd.to_datetime(pd.Series(s)).to_numpy().astype("datetime64[ns]")


# ---------------------------------------------------------------------------
# 1. F7 building blocks (pure numpy / pandas, unit-testable)
# ---------------------------------------------------------------------------

def within_issue_lookup(g: np.ndarray, t: np.ndarray, iss: np.ndarray, vals: np.ndarray,
                        k: int) -> np.ndarray:
    """Value at t-k (k > 0) / t+|k| (k < 0) of the SAME group AND the SAME issue_dtm, else NaN."""
    lut = pd.DataFrame({"g": g, "t": t, "iss_src": iss, "val": np.asarray(vals, dtype=np.float64)})
    q = pd.DataFrame({"g": g, "t": t - np.timedelta64(k, "h")})
    m = q.merge(lut, on=["g", "t"], how="left", validate="many_to_one")
    assert len(m) == len(q)
    ok = (m["iss_src"].to_numpy() == iss)                   # NaT -> False
    return np.where(ok, m["val"].to_numpy(dtype=np.float64), np.nan)


def add_f7_issue_trajectory(df: pd.DataFrame) -> pd.DataFrame:
    """F7 day aggregates, within-issue lags/leads and gust ratio (row order preserved)."""
    _need(df, ["group_id", "forecast_kst_dtm", ISSUE_COL, _WS10, _GFS100, _GUST], "F7")
    out = df.copy()
    g = out["group_id"].to_numpy()
    t = _ns(out["forecast_kst_dtm"])
    iss = _ns(out[ISSUE_COL])
    assert not pd.DataFrame({"g": g, "t": t}).duplicated().any(), "F7: duplicated (group, time)"
    assert (iss == _ns(issue_dtm_from_forecast(pd.Series(t)))).all(), "F7: issue_dtm != D-1 13:00 KST"
    lead = (t - iss) / np.timedelta64(1, "h")
    ws = out[_WS10].to_numpy(dtype=np.float64)
    gf = out[_GFS100].to_numpy(dtype=np.float64)

    key = pd.DataFrame({"g": g, "iss": iss, "ws": ws, "gf": gf})
    gb = key.groupby(["g", "iss"], sort=False)
    new: Dict[str, np.ndarray] = {}
    w_mean, w_std = gb["ws"].transform("mean").to_numpy(), gb["ws"].transform("std").to_numpy()
    w_max, w_min = gb["ws"].transform("max").to_numpy(), gb["ws"].transform("min").to_numpy()
    new["f7_day_ws10_mean"], new["f7_day_ws10_std"] = w_mean, w_std
    new["f7_day_ws10_max"], new["f7_day_ws10_min"] = w_max, w_min
    new["f7_day_ws10_range"] = w_max - w_min
    new["f7_ws10_minus_daymean"] = ws - w_mean
    g_mean = gb["gf"].transform("mean").to_numpy()
    new["f7_day_gfs100_std"] = gb["gf"].transform("std").to_numpy()
    new["f7_day_gfs100_range"] = gb["gf"].transform("max").to_numpy() - gb["gf"].transform("min").to_numpy()
    new["f7_gfs100_minus_daymean"] = gf - g_mean

    for src, pre, shifts in ((ws, "ws10", WS10_SHIFTS), (gf, "gfs100", GFS100_SHIFTS)):
        for k in shifts:
            v = within_issue_lookup(g, t, iss, src, k)
            # Run-boundary guard (lead 12..35 inside one issue): the source lead must stay in range
            src_lead = lead - k
            assert np.isnan(v[(src_lead < 12) | (src_lead > 35)]).all(), \
                f"F7 LEAK: {pre} shift {k} crossed a forecast-run boundary"
            new[_shift_name(pre, k)] = v
    new["f7_ws10_ramp6h"] = new[_shift_name("ws10", -3)] - new[_shift_name("ws10", 3)]
    new["f7_gust_ratio"] = out[_GUST].to_numpy(dtype=np.float64) / np.maximum(gf, 1.0)
    clash = [c for c in new if c in out.columns]
    assert not clash, f"F7 columns already present: {clash}"
    return pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)


def spatial_kinematics(U: np.ndarray, V: np.ndarray, lat: np.ndarray,
                       lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-hour plane fit over grids -> vorticity, divergence [1e-5 s^-1], spatial ws std."""
    phi = math.radians(float(np.mean(lat)))
    lam = math.radians(float(np.mean(lon)))
    x = R_EARTH * math.cos(phi) * (np.radians(lon) - lam)
    y = R_EARTH * (np.radians(lat) - phi)
    X = np.column_stack([np.ones_like(x), x, y])
    assert np.linalg.matrix_rank(X) == 3, "degenerate grid geometry"
    P = np.linalg.pinv(X).T                                    # (n, 3)
    bu, bv = U @ P, V @ P                                     # (T, 3): a, d/dx, d/dy
    vort = (bv[:, 1] - bu[:, 2]) * VORT_SCALE
    div = (bu[:, 1] + bv[:, 2]) * VORT_SCALE
    ws = np.hypot(U, V)
    cnt = np.isfinite(ws).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN hours -> NaN
            sstd = np.nanstd(ws, axis=1)
    sstd = np.where(cnt >= 2, sstd, np.nan)
    return vort, div, sstd


def midnight_jump(times: np.ndarray, iss: np.ndarray, ws: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """J(I) = ws(I+12h) - ws(I+11h) on a sorted unique hourly axis; broadcast to issue I rows.

    ws(I+11h) is lead 35 of issue I-24h (published before I, D004). Missing -> NaN.
    """
    t = np.asarray(times, dtype="datetime64[ns]")
    iss = np.asarray(iss, dtype="datetime64[ns]")
    assert np.all(np.diff(t.astype(np.int64)) > 0), "midnight_jump: time axis must be increasing"
    s = pd.Series(np.asarray(ws, dtype=np.float64), index=pd.DatetimeIndex(t))
    u_iss = np.unique(iss)
    t12 = u_iss + np.timedelta64(12, "h")
    tprev = u_iss + np.timedelta64(11, "h")
    src_iss = _ns(issue_dtm_from_forecast(pd.Series(tprev)))
    assert np.all(src_iss <= u_iss), "MIDNIGHT LEAK: source hour issued after the current run"
    assert np.all(src_iss == u_iss - np.timedelta64(24, "h")), "midnight source must be previous run"
    assert np.all(_ns(issue_dtm_from_forecast(pd.Series(t12))) == u_iss)
    j = s.reindex(pd.DatetimeIndex(t12)).to_numpy() - s.reindex(pd.DatetimeIndex(tprev)).to_numpy()
    jm = pd.Series(j, index=pd.DatetimeIndex(u_iss))
    out = jm.reindex(pd.DatetimeIndex(iss)).to_numpy()
    return out, {"n_issues": int(len(u_iss)), "n_issue_nan": int(np.isnan(j).sum())}


# ---------------------------------------------------------------------------
# 2. F7 spatial / midnight cache (forecast CSVs only)
# ---------------------------------------------------------------------------

def build_f7_spatial_cache() -> Tuple[pd.DataFrame, Dict[str, object]]:
    t0 = time.perf_counter()
    usecols = list(_META) + [_L_U10, _L_V10]
    _assert_forecast_only_cols(usecols, "F7 usecols")
    L, grids, lat, lon = _load_source((LDAPS_TRAIN_PATH, LDAPS_TEST_PATH), usecols, N_LDAPS_GRIDS,
                                      "LDAPS-F7")
    times = pd.DatetimeIndex(np.sort(L["forecast_kst_dtm"].unique()))
    t_ns = times.to_numpy().astype("datetime64[ns]")
    split_t = L.drop_duplicates("forecast_kst_dtm").set_index("forecast_kst_dtm")["split"].reindex(times)
    assert (split_t[times <= TRAIN_END] == "train").all() and (split_t[times > TRAIN_END] == "test").all()
    iss = _ns(issue_dtm_from_forecast(pd.Series(times)))
    U, V = _pivot(L, _L_U10, times, grids), _pivot(L, _L_V10, times, grids)
    vort, div, sstd = spatial_kinematics(U, V, lat, lon)
    gm = json.loads(GRID_MAP_PATH.read_text(encoding="utf-8"))["groups"]
    gidx = {int(gg): i for i, gg in enumerate(grids)}
    parts, meta_g = [], {}
    for g in TARGET_COLS:
        j = gidx[int(gm[g]["ldaps_nearest_id"])]
        ws_near = np.hypot(U[:, j], V[:, j])
        jump, info = midnight_jump(t_ns, iss, ws_near)
        parts.append(pd.DataFrame({
            "forecast_kst_dtm": t_ns, "group_id": g, "split": split_t.to_numpy(), ISSUE_COL: iss,
            F7_HELPER_NEAR: ws_near,
            "f7_midnight_ws_jump": jump, "f7_midnight_abs_jump": np.abs(jump),
            "f7_ldaps_vort": vort, "f7_ldaps_vort_abs": np.abs(vort), "f7_ldaps_div_abs": np.abs(div),
            "f7_ldaps_ws_spatial_std": sstd,
        }))
        meta_g[g] = {"ldaps_near": int(gm[g]["ldaps_nearest_id"]), **info}
    cache = pd.concat(parts, ignore_index=True)
    cache["cache_version"] = F7_CACHE_VERSION
    assert set(cache.columns) <= F7_CACHE_COLS_WHITELIST, \
        f"F7 cache non-whitelisted columns {sorted(set(cache.columns) - F7_CACHE_COLS_WHITELIST)}"
    _assert_forecast_only_cols([c for c in cache.columns if c != "group_id"], "F7 cache")
    meta = {"version": F7_CACHE_VERSION, "n_hours": int(len(times)),
            "n_train_hours": int((split_t == "train").sum()),
            "n_test_hours": int((split_t == "test").sum()),
            "vort_units": "1e-5 s^-1", "groups": meta_g,
            "nan_frac": {c: round(float(cache[c].isna().mean()), 5) for c in F7_CACHE_FEATURE_COLS},
            "built_sec": round(time.perf_counter() - t0, 1),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    return cache, meta


def load_or_build_f7_cache(rebuild: bool = False) -> Tuple[pd.DataFrame, Dict[str, object]]:
    _ensure_dirs()
    if F7_CACHE_PATH.exists() and F7_CACHE_META_PATH.exists() and not rebuild:
        cache = pd.read_parquet(F7_CACHE_PATH)
        meta = json.loads(F7_CACHE_META_PATH.read_text(encoding="utf-8"))
        if (meta.get("version") == F7_CACHE_VERSION and set(cache.columns) == F7_CACHE_COLS_WHITELIST
                and (cache["cache_version"] == F7_CACHE_VERSION).all()):
            cache["forecast_kst_dtm"] = pd.to_datetime(cache["forecast_kst_dtm"])
            print(f"[f7 cache] loaded {F7_CACHE_PATH.name}: {cache.shape}", flush=True)
            return cache, meta
        print("[f7 cache] stale -> rebuilding", flush=True)
    cache, meta = build_f7_spatial_cache()
    tmp = F7_CACHE_PATH.with_suffix(f".parquet.{os.getpid()}.tmp")
    cache.to_parquet(tmp, index=False)
    tmp.replace(F7_CACHE_PATH)
    _atomic_json(F7_CACHE_META_PATH, meta)
    print(f"[f7 cache] built {F7_CACHE_PATH.name}: {cache.shape} in {meta['built_sec']}s | "
          f"NaN {meta['nan_frac']}", flush=True)
    return cache, meta


def load_f5_cache() -> pd.DataFrame:
    """Cycle 2 F5 panel (read-only). Refuses to (re)build into runs/cycle2 from this module."""
    if not F5F8_CACHE_PATH.exists():
        raise FileNotFoundError(f"{F5F8_CACHE_PATH} missing -> run `python -m src.cycle2_features "
                                f"--selftest` first (Cycle 3 writes only to runs/cycle3)")
    cache, _ = load_or_build_f5f8_cache(rebuild=False)
    return cache


def _attach_cache(df: pd.DataFrame, cache: pd.DataFrame, cols: Sequence[str], split: str,
                  tag: str) -> pd.DataFrame:
    _assert_forecast_only_cols(list(cols), tag)
    clash = [c for c in cols if c in df.columns]
    assert not clash, f"{tag}: columns already in base: {clash}"
    c = cache.loc[cache["split"] == split, [*KEY_COLS, ISSUE_COL, *cols]].rename(
        columns={ISSUE_COL: "_c_issue"}).copy()
    b = df.copy()
    b["forecast_kst_dtm"] = pd.to_datetime(b["forecast_kst_dtm"])
    c["forecast_kst_dtm"] = pd.to_datetime(c["forecast_kst_dtm"]).astype(b["forecast_kst_dtm"].dtype)
    out = b.merge(c, on=KEY_COLS, how="left", validate="one_to_one", indicator=True)
    assert len(out) == len(b), f"{tag}: row count changed"
    n_miss = int((out["_merge"] != "both").sum())
    assert n_miss == 0, f"{tag}: {n_miss} base rows without cache rows (split={split})"
    a_iss = _ns(out[ISSUE_COL])
    assert (a_iss == _ns(out["_c_issue"])).all(), f"{tag}: issue_dtm mismatch base vs cache"
    out = out.drop(columns=["_merge", "_c_issue"])
    out.index = df.index
    return out


def build_cycle3_base(df: pd.DataFrame, split: str = "train", f5_cache: Optional[pd.DataFrame] = None,
                      f7_cache: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Stage-4 base (train or test schema) -> + issue_dtm + F5 stateless/raw + F7 (forecast-only).

    Reusable by E024 / E025 / cycle3_train_predict:  build_cycle3_base(test_df, split="test").
    """
    assert split in ("train", "test"), split
    t = pd.to_datetime(df["forecast_kst_dtm"])
    if split == "train":
        assert (t <= TRAIN_END).all(), "train split contains test-period hours"
    else:
        assert (t > TRAIN_END).all(), "test split contains train-period hours"
        for c in _FORBIDDEN:
            assert c not in df.columns, f"LEAK: '{c}' in test base"
    out = df.copy()
    if ISSUE_COL not in out.columns:
        out[ISSUE_COL] = issue_dtm_from_forecast(out["forecast_kst_dtm"])
    f5_cache = load_f5_cache() if f5_cache is None else f5_cache
    f7_cache = load_or_build_f7_cache()[0] if f7_cache is None else f7_cache
    f5_cols = [c for c in list(F5_STATELESS) + list(F5_RAW_WS) if c not in out.columns]
    if f5_cols:
        out = _attach_cache(out, f5_cache, f5_cols, split, "F5")
    out = add_f7_issue_trajectory(out)
    out = _attach_cache(out, f7_cache, F7_CACHE_FEATURE_COLS + [F7_HELPER_NEAR], split, "F7s")
    # consistency guard: cache near-grid ws10 == base ldaps_ws10_near (same grid, same formula)
    a, h = out[_WS10].to_numpy(dtype=np.float64), out[F7_HELPER_NEAR].to_numpy(dtype=np.float64)
    fin = np.isfinite(a) & np.isfinite(h)
    frac = float(np.mean(np.abs(a[fin] - h[fin]) <= 1e-3)) if fin.any() else 0.0
    if frac < 0.999:   # not a leak issue (both forecast-only) -> warn, keep running
        print(f"[WARN] F7 cache near-grid ws10 agrees with base ldaps_ws10_near on only "
              f"{frac:.4f} of rows (midnight jump uses the grid_mapping nearest LDAPS grid)", flush=True)
    out = out.drop(columns=[F7_HELPER_NEAR])
    # within-issue invariance of broadcast midnight jump
    jm = out.groupby(["group_id", ISSUE_COL])["f7_midnight_ws_jump"].nunique(dropna=True)
    assert (jm <= 1).all(), "midnight jump not constant within an issue"
    _assert_forecast_only_cols(F57_STATELESS_COLS, "F57")
    assert len(out) == len(df)
    return out


# ---------------------------------------------------------------------------
# 3. Stage-1 v2: multi-family nested OOF hub wind (E022b)
# ---------------------------------------------------------------------------

def _xgb_fit_predict(X_fit: pd.DataFrame, y: np.ndarray, X_preds: Sequence[pd.DataFrame], seed: int,
                     state: Dict[str, object], n_estimators: Optional[int] = None) -> List[np.ndarray]:
    """XGBoost CUDA (sticky CPU fallback). Returns predictions for each frame in X_preds."""
    import xgboost as xgb
    params = dict(XGB_S1_PARAMS)
    if n_estimators:
        params["n_estimators"] = int(n_estimators)

    def _fit(device: str):
        m = xgb.XGBRegressor(device=device, random_state=int(seed), **params)
        m.fit(X_fit, y, verbose=False)
        return m

    if state.get("device", "cuda") == "cuda":
        try:
            m = _fit("cuda")
        except Exception as e:  # noqa: BLE001 - XGBoostError / CUDA runtime -> explicit CPU fallback
            state["device"] = "cpu"
            state["fallback_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"[WARN] XGBoost CUDA failed ({state['fallback_error']}) -> CPU fallback (sticky)",
                  flush=True)
            m = _fit("cpu")
    else:
        m = _fit("cpu")
    state.setdefault("device", "cuda")
    return [np.asarray(m.predict(X), dtype=np.float64) for X in X_preds]


def _nnls_sigma(abs_r: np.ndarray, A: np.ndarray) -> np.ndarray:
    from scipy.optimize import nnls
    coef, _ = nnls(A, abs_r)
    return coef


def nested_stage1_wind_v2(ctx: "C3Context", tr_all: pd.DataFrame, va: pd.DataFrame,
                          feats1: Sequence[str], seed: int,
                          n_estimators: Optional[int] = None) -> Dict[str, object]:
    """D022 strict nested OOF, 3 families (LGB L2 / LGB L1 / XGB CUDA) + combined sigma_hat."""
    import lightgbm as lgb
    b = ctx.s4.bctx
    _assert_fold_guards(tr_all, va)
    y_ws = _scada_wind_target(tr_all, b.scada_hourly)                 # SCADA: train rows only
    ok = np.isfinite(y_ws) & ~_outage_mask(tr_all, b.outage_flags)
    X_tr, X_va = _stage1_X(tr_all, feats1), _stage1_X(va, feats1)
    dt_tr = tr_all["forecast_kst_dtm"].reset_index(drop=True)
    n_tr, n_va = len(tr_all), len(va)
    over = dict(STAGE1_OVERRIDE)
    if n_estimators:
        over["n_estimators"] = int(n_estimators)
    p_l2 = _lgb_params(**{**over, "objective": "regression"})
    p_l1 = _lgb_params(**over)                                          # == v1 (regression_l1)
    assert p_l1["objective"] == "regression_l1"

    oof = {f: np.full(n_tr, np.nan) for f in S1_FAMILIES}
    va_fold: Dict[str, List[np.ndarray]] = {f: [] for f in S1_FAMILIES}
    for fit_m, val_m in inner_purged_month_blocks(dt_tr):
        use = fit_m & ok
        if use.sum() < 500:
            raise ValueError(f"Inner stage-1 v2 fit has only {int(use.sum())} rows")
        Xf, yf, Xo = X_tr.loc[use], y_ws[use], X_tr.loc[val_m]
        for fam, prm in (("lgb_l2", p_l2), ("lgb_l1", p_l1)):
            m = lgb.LGBMRegressor(random_state=seed, **prm)
            m.fit(Xf, yf)
            oof[fam][val_m] = m.predict(Xo)
            va_fold[fam].append(m.predict(X_va))
        po, pv = _xgb_fit_predict(Xf, yf, (Xo, X_va), seed, ctx.xgb_state, n_estimators)
        oof["xgb_cuda"][val_m] = po
        va_fold["xgb_cuda"].append(pv)
    for f in S1_FAMILIES:
        assert np.isfinite(oof[f]).all(), f"stage-1 v2 OOF incomplete ({f})"

    mse = {f: float(np.mean((y_ws[ok] - oof[f][ok]) ** 2)) for f in S1_FAMILIES}
    inv = np.array([1.0 / max(mse[f], 1e-9) for f in S1_FAMILIES])
    wts = dict(zip(S1_FAMILIES, (inv / inv.sum()).tolist()))
    v_tr = sum(wts[f] * oof[f] for f in S1_FAMILIES)
    va_mean = {f: np.mean(va_fold[f], axis=0) for f in S1_FAMILIES}
    v_va = sum(wts[f] * va_mean[f] for f in S1_FAMILIES)
    ens_tr = np.std(np.vstack([oof[f] for f in S1_FAMILIES]), axis=0)
    ens_va = np.mean([np.std(np.vstack([va_fold[f][k] for f in S1_FAMILIES]), axis=0)
                      for k in range(len(va_fold["lgb_l1"]))], axis=0)
    d12_tr = oof["lgb_l1"] - oof["lgb_l2"]
    d12_va = va_mean["lgb_l1"] - va_mean["lgb_l2"]

    # sigma_hat: disagreement-quartile buckets (v1 logic) + ens std + 24h variability (NNLS)
    g_tr, g_va = tr_all["group_id"].to_numpy(), va["group_id"].to_numpy()
    d_tr, d_va = _disagreement(tr_all), _disagreement(va)
    r = y_ws - v_tr
    table = _fit_sigma_buckets(g_tr, d_tr, r, ok)
    sb_tr, sb_va = _apply_sigma(table, g_tr, d_tr), _apply_sigma(table, g_va, d_va)
    ds_tr = tr_all["f7_day_ws10_std"].to_numpy(dtype=np.float64)
    ds_va = va["f7_day_ws10_std"].to_numpy(dtype=np.float64)
    sig_tr, sig_va = sb_tr.copy(), sb_va.copy()
    coefs: Dict[str, object] = {}
    for g in TARGET_COLS:
        mt, mv = g_tr == g, g_va == g
        fill = float(np.nanmedian(ds_tr[mt])) if np.isfinite(ds_tr[mt]).any() else 0.0
        A_tr = np.column_stack([np.ones(mt.sum()), sb_tr[mt], ens_tr[mt], np.nan_to_num(ds_tr[mt], nan=fill)])
        A_va = np.column_stack([np.ones(mv.sum()), sb_va[mv], ens_va[mv], np.nan_to_num(ds_va[mv], nan=fill)])
        fit_rows = ok[mt] & np.isfinite(r[mt])
        overall = table[g][2]
        if fit_rows.sum() < SIGMA_MIN_COUNT:
            coefs[g] = "fallback(bucket)"
            continue
        c = _nnls_sigma(np.abs(r[mt][fit_rows]), A_tr[fit_rows])
        k = math.sqrt(math.pi / 2.0)
        lo, hi = SIGMA_CLIP[0] * overall, SIGMA_CLIP[1] * overall
        sig_tr[mt] = np.clip(k * (A_tr @ c), lo, hi)
        if mv.any():
            sig_va[mv] = np.clip(k * (A_va @ c), lo, hi)
        coefs[g] = [round(float(x), 5) for x in c]
    for a in (sig_tr, sig_va):
        assert np.isfinite(a).all(), "non-finite sigma_hat"
    rmse = {f: round(math.sqrt(mse[f]), 4) for f in S1_FAMILIES}
    rmse["blend"] = round(float(np.sqrt(np.mean(r[ok] ** 2))), 4)
    return {
        "v_hat_tr": v_tr, "v_hat_va": v_va, "sigma_tr": sig_tr, "sigma_va": sig_va,
        "ens_std_tr": ens_tr, "ens_std_va": ens_va, "l1ml2_tr": d12_tr, "l1ml2_va": d12_va,
        "diag": {"blend_w": {k: round(v, 4) for k, v in wts.items()}, "oof_rmse": rmse,
                 "sigma_nnls_coef[1,bucket,ens,daystd]": coefs,
                 "xgb_device": ctx.xgb_state.get("device"),
                 "mean_ens_std_tr": round(float(np.mean(ens_tr)), 4),
                 "mean_ens_std_va": round(float(np.mean(ens_va)), 4)},
    }


# ---------------------------------------------------------------------------
# 4. Full-Support Smooth-FICR (E023)
# ---------------------------------------------------------------------------

def eval_group_weights(group_ids: np.ndarray, ev: np.ndarray) -> np.ndarray:
    """w_g = (N_max/N_g)^0.5 with N_g counted on eval rows (y >= 0.1C) -> E019 parity."""
    gid = np.asarray(group_ids)
    wmap = pd.Series(_group_weights(gid[ev]), index=gid[ev]).groupby(level=0).first().to_dict()
    w = pd.Series(gid).map(wmap).to_numpy(dtype=np.float64)
    assert np.isfinite(w).all(), "group without eval rows"
    return w


def full_support_omegas(y: np.ndarray, group_ids: np.ndarray, w: Optional[np.ndarray],
                        alpha_low: float, tau_ratio: float = EVAL_MIN_RATIO) -> Tuple[np.ndarray, np.ndarray]:
    """Eval rows: identical to compute_omegas(eval rows); low rows: wF = 0, wN = alpha_low * wN_base."""
    assert alpha_low >= 0.0
    y = np.asarray(y, dtype=np.float64)
    gid = np.asarray(group_ids)
    assert np.isfinite(y).all(), "full_support_omegas: non-finite labels"
    caps = pd.Series(gid).map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    ev = y >= tau_ratio * caps
    wN, wF = np.zeros_like(y), np.zeros_like(y)
    for g in np.unique(gid):
        m = gid == g
        N, S = float(ev[m].sum()), float(y[m & ev].sum())
        if N <= 0 or S <= 0:
            raise ValueError(f"full_support_omegas: no eval rows for {g}")
        wN[m] = 1.0 / N
        wF[m] = np.where(ev[m], y[m] / (4.0 * S), 0.0)
    wN /= wN[ev].mean()
    wF /= wF[ev].mean()
    wN = np.where(ev, wN, alpha_low * wN)
    if w is not None:
        w = np.asarray(w, dtype=np.float64)
        assert w.shape == y.shape and np.isfinite(w).all()
        wN, wF = wN * w, wF * w
    assert np.all(wF[~ev] == 0.0), "wF must be 0 on y < 0.1C rows"
    return wN, wF


class FullSupportSmoothFicrObjective(SmoothFicrObjective):
    """SmoothFicrObjective with explicit full-support omegas (same GN hessian / annealing)."""

    def __init__(self, y, group_ids, w, init_score, lam: float, n_rounds: int, alpha_low: float,
                 **kw) -> None:
        super().__init__(y, group_ids, w, init_score, lam=lam, n_rounds=n_rounds, **kw)
        self.alpha_low = float(alpha_low)
        self.wN, self.wF = full_support_omegas(self.y, self.gid, w, self.alpha_low)
        self.ev = self.y >= EVAL_MIN_RATIO * self.C

    def summary(self) -> Dict[str, object]:
        out = super().summary()
        out.update({"alpha_low": self.alpha_low, "n_low_rows": int((~self.ev).sum()),
                    "n_eval_rows": int(self.ev.sum())})
        return out


def fit_full_support_lgb(X_tr: pd.DataFrame, y: np.ndarray, group_ids: np.ndarray, w: np.ndarray,
                         base_tr: np.ndarray, seed: int, lam: float, n_estimators: Optional[int],
                         alpha_low: float):
    """fit_smooth_ficr_lgb twin (E014/E019 tree params) with the full-support objective."""
    import lightgbm as lgb
    params = _lgb_params()
    n_rounds = int(n_estimators if n_estimators else params["n_estimators"])
    params.pop("n_estimators", None)
    params.pop("objective", None)
    init = _as_init_score(base_tr)
    obj = FullSupportSmoothFicrObjective(y, group_ids, w, init, lam=lam, n_rounds=n_rounds,
                                         alpha_low=alpha_low)
    params["objective"] = obj
    params["seed"] = int(seed)
    ds = lgb.Dataset(X_tr, label=np.asarray(y, dtype=np.float64), init_score=init,
                     categorical_feature=_cat_feature_arg(X_tr), free_raw_data=True)
    booster = lgb.train(params, ds, num_boost_round=n_rounds)
    assert obj.calls == n_rounds, f"objective called {obj.calls}x for {n_rounds} rounds"
    return booster, obj


# ---------------------------------------------------------------------------
# 5. Fold pipeline (exported: prepare_cycle3_fold)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class C3Spec:
    stage1: str = "v1"              # 'v1' (nested_stage1_wind) | 'v2' (nested_stage1_wind_v2)
    full_support: bool = False      # E023: D028 truncation removed, soft-weighted low rows
    alpha_low: float = ALPHA_LOW_DEFAULT
    f57: bool = True                # F5 + F7 features (all Cycle 3 keys)


@dataclass
class C3Context:
    s4: Stage4Context
    use_physics: bool
    sficr: SficrConfig = field(default_factory=SficrConfig)
    stage1_n_estimators: Optional[int] = None
    xgb_state: Dict[str, object] = field(default_factory=lambda: {"device": "cuda"})
    diag: Dict[str, List[Dict[str, object]]] = field(default_factory=dict)
    s1_cache: Dict[Tuple, Dict[str, object]] = field(default_factory=dict)

    @property
    def seeds(self) -> Tuple[int, ...]:
        return self.s4.seeds


@dataclass
class C3FoldData(FoldData):
    rec: Dict[str, object] = field(default_factory=dict)


def _fold_key(train_df: pd.DataFrame, val_df: pd.DataFrame, tag: Tuple) -> Tuple:
    tt, vt = pd.to_datetime(train_df["forecast_kst_dtm"]), pd.to_datetime(val_df["forecast_kst_dtm"])
    return (*tag, len(train_df), len(val_df), str(tt.min()), str(tt.max()), str(vt.min()), str(vt.max()))


def cycle3_stage1_features(b, use_physics: bool, f57: bool = True) -> List[str]:
    feats1 = feature_list(b.base_feats, False)
    if use_physics:
        feats1 += [c for c in FORECAST_PHYSICS_COLS if c not in feats1]
    feats1 += [c for c in F46_COLS if c not in feats1]
    if f57:
        feats1 += [c for c in list(F5_STAGE1) + F7_COLS if c not in feats1]
    return _dedupe(feats1)


def cycle3_stage2_features(b, use_physics: bool, spec: C3Spec) -> List[str]:
    feats2 = feature_list(b.base_feats, use_physics) + STAGE2_ERES_COLS + F3_COLS + F46_COLS
    if spec.f57:
        feats2 += list(F5_STAGE2) + F7_COLS
    if spec.stage1 == "v2":
        feats2 += S1V2_COLS
    return _dedupe(feats2)


def prepare_cycle3_fold(ctx: C3Context, train_df: pd.DataFrame, val_df: pd.DataFrame,
                        spec: C3Spec) -> C3FoldData:
    """Outer-fold preparation shared by E022/E023 (and reusable by E024/E025/predict)."""
    b = ctx.s4.bctx
    _assert_fold_guards(train_df, val_df)
    tf = FoldPhysicsTransformer().fit(train_df, b.scada_hourly, b.outage_flags)
    tf.assert_disjoint(val_df)
    tr_all = tf.transform(train_df).reset_index(drop=True)
    va = tf.transform(val_df).reset_index(drop=True)
    f3 = F3DirectionalSpeedup().fit(train_df, b.scada_hourly, b.outage_flags)
    f3.assert_disjoint(val_df)
    tr_all, va = f3.transform(tr_all), f3.transform(va)
    rec: Dict[str, object] = {"n_tr_all": int(len(tr_all)), "n_va": int(len(va)), "spec": spec.__dict__}
    if spec.f57:
        pca = FoldF5PCATransformer().fit(train_df)
        pca.assert_disjoint(val_df)
        tr_all, va = pca.transform(tr_all), pca.transform(va)
        for d in (tr_all, va):
            d["f5_ws10_idw_hub"] = (d["f5_ws10_idw"].to_numpy(dtype=np.float64)
                                    * d["group_id"].map(tf.ws_scale_).to_numpy(dtype=np.float64))
        rec["pca_explained"] = pca.explained_ratio_

    feats1 = cycle3_stage1_features(b, ctx.use_physics, spec.f57)
    assert not (set(feats1) & _FORBIDDEN) and ISSUE_COL not in feats1
    assert not any(c.startswith(("f5raw_", "diag_", "f7h_")) for c in feats1), "helper col in stage-1"
    key = _fold_key(train_df, val_df, (spec.stage1, spec.f57, ctx.stage1_n_estimators, b.seeds[0]))
    s1 = ctx.s1_cache.get(key)
    if s1 is None:
        if spec.stage1 == "v1":
            s1 = dict(nested_stage1_wind(b, tr_all, va, feats1, seed=b.seeds[0]))
        elif spec.stage1 == "v2":
            s1 = nested_stage1_wind_v2(ctx, tr_all, va, feats1, seed=b.seeds[0],
                                       n_estimators=ctx.stage1_n_estimators)
        else:
            raise ValueError(f"unknown stage1 {spec.stage1}")
        ctx.s1_cache[key] = s1
        rec["stage1_cache"] = "miss"
    else:
        rec["stage1_cache"] = "hit"
    assert len(s1["v_hat_tr"]) == len(tr_all) and len(s1["v_hat_va"]) == len(va)
    tr_all["v_hat"], va["v_hat"] = s1["v_hat_tr"], s1["v_hat_va"]
    tr_all["v_hat_sigma"], va["v_hat_sigma"] = s1["sigma_tr"], s1["sigma_va"]
    if spec.stage1 == "v2":
        tr_all["s1_v_ens_std"], va["s1_v_ens_std"] = s1["ens_std_tr"], s1["ens_std_va"]
        tr_all["s1_v_l1_minus_l2"], va["s1_v_l1_minus_l2"] = s1["l1ml2_tr"], s1["l1ml2_va"]
        rec["stage1_v2"] = s1["diag"]
    tr_all["base_kwh"] = _eres_base_kwh(tf, tr_all, s1["v_hat_tr"], s1["sigma_tr"])
    va["base_kwh"] = _eres_base_kwh(tf, va, s1["v_hat_va"], s1["sigma_va"])

    tr = _filter_train_fold(tr_all, b.outage_flags, truncate=not spec.full_support)
    feats2 = cycle3_stage2_features(b, ctx.use_physics, spec)
    assert not (set(feats2) & _FORBIDDEN) and ISSUE_COL not in feats2
    assert not any(c.startswith(("f5raw_", "diag_", "f7h_")) for c in feats2), "helper col in stage-2"
    miss = [c for c in feats2 if c not in tr.columns or c not in va.columns]
    assert not miss, f"stage-2 features missing: {miss}"
    cap = tr["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    rec.update({"n_feats1": len(feats1), "n_feats2": len(feats2), "n_stage2": int(len(tr)),
                "n_stage2_low": int((tr["target_kwh"].to_numpy() < EVAL_MIN_RATIO * cap).sum())})
    return C3FoldData(tr_all=tr_all, tr=tr, va=va, feats2=feats2, rec=rec)


def _stage2_sficr(ctx: C3Context, fd: C3FoldData, spec: C3Spec, seeds: Sequence[int],
                  diag: List[Dict[str, object]]) -> np.ndarray:
    X_tr = _with_categoricals(fd.tr, fd.feats2)
    X_va = _with_categoricals(fd.va, fd.feats2)
    y = fd.tr["target_kwh"].to_numpy(dtype=np.float64)
    gid = fd.tr["group_id"].to_numpy()
    base_tr = fd.tr["base_kwh"].to_numpy(dtype=np.float64)
    base_va = fd.va["base_kwh"].to_numpy(dtype=np.float64)
    lam, n_est = ctx.sficr.lam, ctx.sficr.n_estimators
    if spec.full_support:
        cap = pd.Series(gid).map(CAPACITY_KWH).to_numpy(dtype=np.float64)
        w = eval_group_weights(gid, y >= EVAL_MIN_RATIO * cap)
    else:
        w = _group_weights(gid)                                   # E019 parity
    preds = []
    for seed in seeds:
        if spec.full_support:
            booster, obj = fit_full_support_lgb(X_tr, y, gid, w, base_tr, seed, lam, n_est, spec.alpha_low)
        else:
            booster, obj = fit_smooth_ficr_lgb(X_tr, y, gid, w, base_tr, seed, lam, n_est, False)
        preds.append(base_va + booster.predict(X_va))             # predict() excludes init_score
        diag.append({"seed": int(seed), **obj.summary()})
    return np.mean(preds, axis=0)


def make_fp_c3(ctx: C3Context, spec: C3Spec, tag: str):
    folds = ctx.diag.setdefault("folds", [])

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        t0 = time.perf_counter()
        fd = prepare_cycle3_fold(ctx, train_df, val_df, spec)
        sd: List[Dict[str, object]] = []
        out = _finalize(_stage2_sficr(ctx, fd, spec, ctx.seeds, sd), fd.va)
        last = sd[0]["trace"][-1]
        fd.rec.update({"init_check_max_dev": max(d["init_check"]["max_abs_dev"] for d in sd),
                       "trace_seed0": sd[0]["trace"], "sec": round(time.perf_counter() - t0, 1)})
        folds.append(fd.rec)
        s1d = fd.rec.get("stage1_v2", {})
        print(f"[{tag}] fold#{len(folds)} n2={fd.rec['n_stage2']} (low {fd.rec['n_stage2_low']}) "
              f"feats {fd.rec['n_feats1']}/{fd.rec['n_feats2']} | s1 {fd.rec['stage1_cache']}"
              + (f" w={s1d.get('blend_w')} rmse={s1d.get('oof_rmse')} xgb={s1d.get('xgb_device')}"
                 if s1d else "")
              + f" | end pct<=6%={last['pct_le6']:.3f} MAE/C={last['mae_over_C']:.4f} "
              f"| {fd.rec['sec']}s", flush=True)
        return out

    return fit_predict


# ---------------------------------------------------------------------------
# 6. C3-D3 residual-bias diagnostic (validation predictions, after the run)
# ---------------------------------------------------------------------------

def c3d3_bias_table(pred: pd.DataFrame, flags: pd.DataFrame) -> Dict[str, object]:
    """Clean eval rows: mean / median (y - pred)/C by within-group predicted-CF quintile."""
    f = flags[[*KEY_COLS, "is_partial_outage"]].copy()
    f["forecast_kst_dtm"] = pd.to_datetime(f["forecast_kst_dtm"])
    p = pred.copy()
    p["forecast_kst_dtm"] = pd.to_datetime(p["forecast_kst_dtm"]).astype(f["forecast_kst_dtm"].dtype)
    m = p.merge(f, on=KEY_COLS, how="left", validate="one_to_one")
    cap = m["group_id"].map(CAPACITY_KWH).astype(np.float64)
    ev = (m["is_partial_outage"].fillna(0) == 0) & (m["target_kwh"] >= EVAL_MIN_RATIO * cap)
    m = m.loc[ev].copy()
    cap = cap.loc[ev]
    m["resid_cf"] = (m["target_kwh"] - m["pred_kwh"]) / cap
    m["q"] = m.groupby("group_id")["pred_kwh"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)) + 1
    out = {}
    for q, s in m.groupby("q"):
        out[f"Q{int(q)}"] = {"mean_resid_pctC": round(float(s["resid_cf"].mean() * 100), 2),
                             "median_resid_pctC": round(float(s["resid_cf"].median() * 100), 2),
                             "pct_le6": round(float((s["resid_cf"].abs() <= 0.06).mean() * 100), 1),
                             "n": int(len(s))}
    return out


# ---------------------------------------------------------------------------
# 7. Self-tests (D030 pre-flight)
# ---------------------------------------------------------------------------

def _expect_assert(fn, msg: str) -> None:
    try:
        fn()
    except AssertionError:
        return
    raise RuntimeError(f"guard did not fire: {msg}")


def selftest_f7_trajectory() -> Dict[str, object]:
    """Synthetic 3-day / 2-group panel: brute-force day stats, within-issue lookup, boundary NaN."""
    rng = np.random.default_rng(0)
    t = pd.date_range("2024-03-01 01:00", periods=72, freq="h")
    rows = []
    for g in ("kpx_group_1", "kpx_group_3"):
        rows.append(pd.DataFrame({"group_id": g, "forecast_kst_dtm": t,
                                  _WS10: rng.uniform(0, 15, len(t)), _GFS100: rng.uniform(0, 20, len(t)),
                                  _GUST: rng.uniform(0, 25, len(t))}))
    df = pd.concat(rows, ignore_index=True).sample(frac=1.0, random_state=1)   # shuffled order
    df[ISSUE_COL] = issue_dtm_from_forecast(df["forecast_kst_dtm"])
    out = add_f7_issue_trajectory(df)
    assert out.index.equals(df.index), "row order not preserved"
    n_checked = 0
    for (g, iss), s in out.groupby(["group_id", ISSUE_COL]):
        s = s.sort_values("forecast_kst_dtm")
        assert len(s) == 24
        ws, gf = s[_WS10].to_numpy(), s[_GFS100].to_numpy()
        assert np.allclose(s["f7_day_ws10_mean"], ws.mean()) and np.allclose(s["f7_day_ws10_std"], ws.std(ddof=1))
        assert np.allclose(s["f7_day_ws10_range"], ws.max() - ws.min())
        assert np.allclose(s["f7_day_gfs100_range"], gf.max() - gf.min())
        for i in range(24):
            for k in WS10_SHIFTS:
                j = i - k
                v = s[_shift_name("ws10", k)].iloc[i]
                if 0 <= j < 24:
                    assert np.isclose(v, ws[j]), f"lookup k={k} wrong"
                else:
                    assert np.isnan(v), f"lookup k={k} crossed issue boundary"
                n_checked += 1
        r6 = s["f7_ws10_ramp6h"].to_numpy()
        assert np.allclose(r6[3:21], ws[6:24] - ws[0:18]) and np.isnan(r6[:3]).all() and np.isnan(r6[21:]).all()
    # leak-perturbation: changing the NEXT issue must not change any F7 value of the current issue
    df2 = df.copy()
    nxt = pd.to_datetime(df2[ISSUE_COL]) == pd.to_datetime(df2[ISSUE_COL]).max()
    df2.loc[nxt, [_WS10, _GFS100]] += 100.0
    out2 = add_f7_issue_trajectory(df2)
    cols = F7_DAY_COLS + F7_LAG_COLS
    assert np.allclose(out.loc[~nxt, cols].to_numpy(), out2.loc[~nxt, cols].to_numpy(), equal_nan=True), \
        "F7 LEAK: a later issue changed earlier-issue features"
    bad = df.copy()
    bad[ISSUE_COL] = pd.to_datetime(bad[ISSUE_COL]) + pd.Timedelta(hours=1)
    _expect_assert(lambda: add_f7_issue_trajectory(bad), "wrong issue_dtm")
    print(f"[selftest F7] day stats + {n_checked} within-issue lookups brute-force OK, run boundary "
          f"NaN OK, next-issue perturbation invariant  PASS", flush=True)
    return {"f7_lookups_checked": n_checked}


def selftest_midnight_and_spatial() -> Dict[str, object]:
    t = pd.date_range("2024-03-01 01:00", periods=72, freq="h")
    tn = t.to_numpy().astype("datetime64[ns]")
    iss = _ns(issue_dtm_from_forecast(pd.Series(t)))
    ws = np.arange(72, dtype=np.float64) ** 1.5
    j, info = midnight_jump(tn, iss, ws)
    # issue 0 (2024-02-29 13:00): prev hour 2024-03-01 00:00 missing -> NaN
    assert np.isnan(j[:24]).all() and info["n_issue_nan"] == 1
    # issue 1: lead-12 hour = 2024-03-02 01:00 (index 24), prev = index 23
    assert np.allclose(j[24:48], ws[24] - ws[23]) and np.allclose(j[48:], ws[48] - ws[47])
    ws2 = ws.copy()
    ws2[25:47] += 50.0                     # perturb hours other than the two sources (idx 47 is prev of idx 48!)
    ws2[49:] += 50.0
    j2, _ = midnight_jump(tn, iss, ws2)
    assert np.allclose(j, j2, equal_nan=True), "midnight jump depends on non-source hours"
    # plane: u = a*y + c*x, v = bb*x  -> vort = bb - a, div = c
    lat = np.repeat(np.array([35.0, 35.1, 35.2, 35.3]), 4)
    lon = np.tile(np.array([128.0, 128.1, 128.2, 128.3]), 4)
    phi, lam0 = math.radians(lat.mean()), math.radians(lon.mean())
    x = R_EARTH * math.cos(phi) * (np.radians(lon) - lam0)
    y = R_EARTH * (np.radians(lat) - phi)
    a, bb, c = 2e-5, -3e-5, 1e-5
    U = (5.0 + a * y + c * x)[None, :].repeat(3, 0)
    V = (2.0 + bb * x)[None, :].repeat(3, 0)
    vort, div, sstd = spatial_kinematics(U, V, lat, lon)
    assert np.allclose(vort, (bb - a) * VORT_SCALE) and np.allclose(div, c * VORT_SCALE), "kinematics wrong"
    assert np.allclose(sstd, np.std(np.hypot(U[0], V[0])))
    print(f"[selftest F7s] midnight jump (prev-run lead 35 source, NaN when missing, source-only "
          f"dependence) + plane vort/div exact  PASS", flush=True)
    return {"midnight_synth": info}


def selftest_f7_cache(cache: pd.DataFrame, meta: Dict[str, object]) -> Dict[str, object]:
    assert set(cache.columns) == F7_CACHE_COLS_WHITELIST, "F7 cache columns != whitelist"
    _assert_forecast_only_cols([c for c in cache.columns if c != "group_id"], "F7 cache")
    out: Dict[str, object] = {}
    for g in TARGET_COLS:
        cg = cache[cache["group_id"] == g].sort_values("forecast_kst_dtm").reset_index(drop=True)
        t = _ns(cg["forecast_kst_dtm"])
        iss = _ns(cg[ISSUE_COL])
        assert np.all(np.diff(t.astype(np.int64)) > 0) and np.all(np.diff(iss.astype(np.int64)) >= 0)
        assert (iss == _ns(issue_dtm_from_forecast(pd.Series(t)))).all()
        nun = cg.groupby(ISSUE_COL)["f7_midnight_ws_jump"].nunique(dropna=True)
        assert (nun <= 1).all(), "jump not constant within issue"
        # brute-force recompute on the cached near-grid panel
        s = pd.Series(cg[F7_HELPER_NEAR].to_numpy(), index=pd.DatetimeIndex(t))
        u_iss = np.unique(iss)
        rng = np.random.default_rng(1)
        for I in rng.choice(u_iss, min(200, len(u_iss)), replace=False):
            exp = s.get(I + np.timedelta64(12, "h"), np.nan) - s.get(I + np.timedelta64(11, "h"), np.nan)
            got = cg.loc[iss == I, "f7_midnight_ws_jump"].iloc[0]
            assert (np.isnan(exp) and np.isnan(got)) or np.isclose(exp, got), f"{g}: jump mismatch at {I}"
        te = (cg["split"] == "test").to_numpy()
        if te.any():
            first = int(np.flatnonzero(te)[0])
            assert t[first] == np.datetime64(TRAIN_END + pd.Timedelta(hours=1))
            jt = float(cg.loc[first, "f7_midnight_ws_jump"])
            src_t = np.datetime64(TRAIN_END)
            assert (cg.loc[cg["forecast_kst_dtm"] == pd.Timestamp(TRAIN_END), "split"] == "train").all()
            out.setdefault("test_first_issue_jump", {})[g] = {
                "jump": round(jt, 4) if np.isfinite(jt) else None,
                "source_hour": str(pd.Timestamp(src_t)), "source_split": "train(forecast only)"}
            assert np.isfinite(jt), f"{g}: 2025-01-01 run jump not linked to 2024-12-31 train forecast"
    sp = cache.groupby("forecast_kst_dtm")[F7_SPATIAL_COLS].nunique(dropna=True)
    assert (sp <= 1).all().all(), "spatial fields must be identical across groups per hour"
    out["nan_frac"] = meta.get("nan_frac")
    tr = cache[(cache["split"] == "train") & (cache["group_id"] == TARGET_COLS[0])]
    out["vort_p50_p99"] = [round(float(np.nanpercentile(tr["f7_ldaps_vort_abs"], q)), 3) for q in (50, 99)]
    print(f"[selftest F7 cache] whitelist OK, jump brute-force OK, test 2025-01-01 linked to train "
          f"2025-01-01 00:00 forecast: {out.get('test_first_issue_jump')} | NaN {out['nan_frac']}  PASS",
          flush=True)
    return out


def selftest_full_support() -> Dict[str, object]:
    import lightgbm as lgb
    rng = np.random.default_rng(5)
    gid = np.repeat(np.array(TARGET_COLS), [3000, 2500, 2000])
    C = pd.Series(gid).map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    y = C * np.clip(rng.beta(1.2, 2.5, len(gid)), 0.0, 1.0)
    ev = y >= EVAL_MIN_RATIO * C
    assert (~ev).sum() > 300 and ev.sum() > 300
    w = eval_group_weights(gid, ev)
    w_ref = _group_weights(gid[ev])
    assert np.allclose(w[ev], w_ref), "eval group weights != E019 _group_weights on eval rows"
    out: Dict[str, object] = {}
    for al in (0.0, 0.25, 0.5):
        wN, wF = full_support_omegas(y, gid, w, al)
        rN, rF = compute_omegas(y[ev], gid[ev], w[ev])
        assert np.allclose(wN[ev], rN) and np.allclose(wF[ev], rF), "eval-row omegas != E019 omegas"
        assert np.all(wF[~ev] == 0.0), "wF must be 0 for y < 0.1C"
        wN1, _ = full_support_omegas(y, gid, w, 1.0)
        assert np.allclose(wN[~ev], al * wN1[~ev]), "low-row wN != alpha_low * wN_base"
        out[f"a{al}"] = {"mean_wN_low": round(float(wN[~ev].mean()), 4),
                         "mean_wN_eval": round(float(wN[ev].mean()), 4)}
    # objective: low rows receive only the Huber anchor gradient
    base = y + C * rng.normal(0, 0.08, len(y))
    obj = FullSupportSmoothFicrObjective(y, gid, w, base, lam=0.5, n_rounds=30, alpha_low=0.25,
                                         keep_last_preds=True)
    g_, h_ = obj(base.copy())
    e = (base - y) / C
    g_low = OBJ_SCALE * 0.5 * 0.5 * obj.wN * np.clip(e, -DELTA, DELTA) / C
    assert np.allclose(g_[~ev], g_low[~ev], rtol=1e-10, atol=1e-12), "low-row grad has FICR term"
    g_full = OBJ_SCALE * sficr_grad(base, y, C, obj.wN, obj.wF, lam=0.5, s=S_SCHEDULE[0])
    assert np.allclose(g_, g_full) and np.all(h_ > 0), "objective grad / GN hess mismatch"
    # mini LightGBM fit with init_score (init check + loss decrease)
    X = np.column_stack([y / C + rng.normal(0, 0.05, len(y)), rng.normal(size=len(y))])
    n_rounds = 30
    obj2 = FullSupportSmoothFicrObjective(y, gid, w, base, lam=0.5, n_rounds=n_rounds, alpha_low=0.25)
    params = {"objective": obj2, "num_leaves": 7, "learning_rate": 0.1, "min_data_in_leaf": 20,
              "seed": 0, "deterministic": True, "num_threads": 1, "verbose": -1}
    bst = lgb.train(params, lgb.Dataset(X, label=y, init_score=base), num_boost_round=n_rounds)
    assert obj2.calls == n_rounds and obj2.init_check["max_abs_dev"] <= 1e-6
    kw = dict(y=y, C=C, wN=obj2.wN, wF=obj2.wF, lam=0.5, s=S_SCHEDULE[-1])
    l0 = float(np.mean(smooth_ficr_loss(base, **kw)))
    l1 = float(np.mean(smooth_ficr_loss(base + bst.predict(X), **kw)))
    assert l1 < l0, f"full-support fit did not reduce loss {l0:.5f} -> {l1:.5f}"
    out["mini_fit_loss"] = [round(l0, 6), round(l1, 6)]
    print(f"[selftest E023] full-support omegas: eval rows == E019 omegas, wF(y<0.1C) == 0, "
          f"wN_low == alpha*wN_base; low-row grad == Huber anchor only; mini LGB fit loss "
          f"{l0:.5f} -> {l1:.5f}  PASS", flush=True)
    return out


def selftest_cuda_xgb() -> Dict[str, object]:
    rng = np.random.default_rng(11)
    X = pd.DataFrame(rng.normal(size=(4000, 12)), columns=[f"x{i}" for i in range(12)])
    X["turbine_type"] = (rng.uniform(size=4000) < 0.3).astype(np.int8)
    X.iloc[::17, 3] = np.nan
    y = 8.0 + 2.0 * X["x0"].fillna(0).to_numpy() + np.sin(X["x1"].to_numpy()) + rng.normal(0, 0.3, 4000)
    state: Dict[str, object] = {"device": "cuda"}
    t0 = time.perf_counter()
    (p,) = _xgb_fit_predict(X.iloc[:3000], y[:3000], (X.iloc[3000:],), 42, state, n_estimators=150)
    r = float(np.corrcoef(p, y[3000:])[0, 1])
    assert np.isfinite(p).all() and r > 0.8, f"XGB stage-1 smoke corr {r:.3f}"
    print(f"[selftest XGB] stage-1 XGBoost device={state['device']} "
          f"(fallback={state.get('fallback_error')}) corr={r:.3f} in {time.perf_counter() - t0:.1f}s  PASS",
          flush=True)
    return {"xgb_device": state["device"], "xgb_fallback_error": state.get("fallback_error"),
            "xgb_smoke_corr": round(r, 4)}


def run_selftest(rebuild_f7: bool = False) -> Dict[str, object]:
    t0 = time.perf_counter()
    out: Dict[str, object] = {}
    out.update(selftest_f7_trajectory())
    out.update(selftest_midnight_and_spatial())
    out.update(selftest_full_support())
    out.update(selftest_cuda_xgb())
    cache, meta = load_or_build_f7_cache(rebuild_f7)
    out["f7_cache"] = selftest_f7_cache(cache, meta)
    print(f"[selftest] ALL PASS in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# 8. Checkpoint / reporting
# ---------------------------------------------------------------------------

def _atomic_json(path, data: Dict[str, object]) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def _load_json(path) -> Dict[str, object]:
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        d.setdefault("meta", {})
        d.setdefault("experiments", {})
        return d
    return {"meta": {}, "experiments": {}}


def _save_result(key: str, rec: Dict[str, object], meta: Dict[str, object]) -> None:
    """Atomic merge-write: re-read the shared Cycle 3 JSON right before replacing it."""
    _ensure_dirs()
    data = _load_json(RESULT_JSON_PATH)
    data["experiments"][key] = rec
    data["meta"].setdefault("E022_E023", {}).update(meta)
    _atomic_json(RESULT_JSON_PATH, data)


def _score(r, gate, view=CLEAN) -> float:
    return float(r[gate][view]["overall"]["score"])


def _print_table(keys: Sequence[str]) -> None:
    ref = _load_json(CYCLE2_JSON_PATH)["experiments"].get(REF_KEY)
    exps = _load_json(RESULT_JSON_PATH)["experiments"]
    rows = ({f"{REF_KEY}(ref)": ref} if ref else {}) | {k: exps[k] for k in keys if k in exps}
    ra = _score(ref, "gate_a") if ref else None
    rb = _score(ref, "gate_b") if ref else None
    print("\n" + "=" * 140)
    print(f"E022/E023 SUMMARY (Clean = {CLEAN}; d vs {REF_KEY}; E021 ens ref A {E021_REF['gate_a']} / "
          f"B {E021_REF['gate_b']})")
    print("=" * 140)
    hdr = (f"{'Experiment':28s} | A Full  | A Clean | dA Cln  | B Full  | B Clean | dB Cln  | "
           f"G1/G2/G3 A-Clean")
    print(hdr)
    print("-" * len(hdr))
    for k, r in rows.items():
        a, bb = _score(r, "gate_a"), _score(r, "gate_b")
        da = f"{a - ra:+.4f}" if ra is not None else "   -   "
        db = f"{bb - rb:+.4f}" if rb is not None else "   -   "
        gs = " / ".join(f"{float(r['gate_a'][CLEAN]['per_group'][g]['score']):.4f}" for g in TARGET_COLS)
        print(f"{k:28s} | {_score(r, 'gate_a', 'full'):.4f}  | {a:.4f}  | {da} | "
              f"{_score(r, 'gate_b', 'full'):.4f}  | {bb:.4f}  | {db} | {gs}")


# ---------------------------------------------------------------------------
# 9. Driver
# ---------------------------------------------------------------------------

EXP_SPECS: Dict[str, Tuple[C3Spec, str]] = {
    "E022a_f57_sficr": (C3Spec("v1", False), "E019(lam .5) + F5 + F7 (stage-1 v1, D028 kept)"),
    "E022b_s1v2_sficr": (C3Spec("v2", False), "E022a + stage-1 v2 (LGB L2/L1 + XGB CUDA, sigma NNLS)"),
    "E023_fullsupport_sficr": (C3Spec("v2", True, ALPHA_LOW_DEFAULT),
                               "E022b + Full-Support Smooth-FICR (alpha_low 0.25)"),
    "E023_fullsupport_a050": (C3Spec("v2", True, 0.50), "E022b + Full-Support Smooth-FICR (alpha_low 0.50)"),
}
ALL_EXP_KEYS: Tuple[str, ...] = tuple(EXP_SPECS)
SMOKE_KEYS: Tuple[str, ...] = ("E022a_f57_sficr", "E022b_s1v2_sficr", "E023_fullsupport_sficr")


def _resolve_specs(alpha_low: float) -> Dict[str, Tuple[C3Spec, str]]:
    """--alpha-low applies to E023_fullsupport_sficr; non-default values get their own key."""
    specs = dict(EXP_SPECS)
    if abs(alpha_low - ALPHA_LOW_DEFAULT) > 1e-12:
        base = specs.pop("E023_fullsupport_sficr")[0]
        k = f"E023_fullsupport_a{int(round(alpha_low * 100)):03d}"
        specs[k] = (C3Spec(base.stage1, True, float(alpha_low)),
                    f"E022b + Full-Support Smooth-FICR (alpha_low {alpha_low:g})")
    return specs


def build_c3_context(seeds: Sequence[int], smoke: bool, rebuild_base: bool = False,
                     rebuild_f7: bool = False) -> C3Context:
    s4 = _build_stage4_context(tuple(seeds), rebuild_base)
    f5 = load_f5_cache()
    f7, _ = load_or_build_f7_cache(rebuild_f7)
    n0 = len(s4.bctx.base)
    s4.bctx.base = build_cycle3_base(s4.bctx.base, "train", f5, f7)
    assert len(s4.bctx.base) == n0
    use_phys, why = e012_use_physics(smoke)
    n_est = SMOKE_N_ESTIMATORS if smoke else None
    ctx = C3Context(s4=s4, use_physics=use_phys,
                    sficr=SficrConfig(lam=LAMBDA_DEFAULT, n_estimators=n_est),
                    stage1_n_estimators=n_est)
    print(f"[c3 context] base={s4.bctx.base.shape} | +F5={len(F5_STAGE2)} +F7={len(F7_COLS)} | "
          f"{why} | stage-2 trees={n_est or 600}", flush=True)
    return ctx


def run_cycle3_stage1(only: Optional[Sequence[str]] = None, seeds: Sequence[int] = DEFAULT_SEEDS,
                      force: bool = False, smoke: bool = False, selftest: bool = False,
                      alpha_low: float = ALPHA_LOW_DEFAULT, rebuild_base: bool = False,
                      rebuild_f7: bool = False) -> Dict[str, object]:
    _ensure_dirs()
    if selftest:
        return {"selftest": run_selftest(rebuild_f7)}
    specs = _resolve_specs(alpha_low)
    default = SMOKE_KEYS if smoke else tuple(specs)
    selected = [k for k in specs if k in (only or default)]
    unknown = [k for k in (only or []) if k not in specs]
    if unknown:
        raise ValueError(f"unknown keys {unknown}; choose from {list(specs)}")

    if smoke:
        run_selftest(rebuild_f7)
        seeds = tuple(seeds)[:1]
        ctx = build_c3_context(seeds, True, rebuild_base, False)
        for key in selected:
            spec, desc = specs[key]
            ctx.diag.clear()
            t0 = time.perf_counter()
            res = run_gate_a_only(ctx.s4.bctx.base, ctx.s4.bctx.outage_flags, make_fp_c3(ctx, spec, key),
                                  f"{key} [SMOKE {SMOKE_N_ESTIMATORS} trees, seed {seeds[0]}]: {desc}")
            print(f"[SMOKE done] {key} in {time.perf_counter() - t0:.1f}s | Gate A Clean = "
                  f"{res[CLEAN]['overall']['score']:.4f} (checkpoint untouched)", flush=True)
        return {"smoke": True, "keys": selected, "xgb_state": ctx.xgb_state}

    from src.validate import run_dual_gate_experiment
    done = _load_json(RESULT_JSON_PATH)["experiments"]
    todo = [k for k in selected if force or k not in done]
    for k in selected:
        if k not in todo:
            print(f"[skip] {k} already in {RESULT_JSON_PATH.name} (use --force)", flush=True)
    if todo:
        ctx = build_c3_context(seeds, False, rebuild_base, rebuild_f7)
        for key in todo:
            spec, desc = specs[key]
            ctx.diag.clear()
            print(f"\n[start] {key}: {desc} | seeds={list(ctx.seeds)}", flush=True)
            t0 = time.perf_counter()
            res = run_dual_gate_experiment(ctx.s4.bctx.base, ctx.s4.bctx.outage_flags,
                                           make_fp_c3(ctx, spec, key), f"{key}: {desc}")
            el = time.perf_counter() - t0
            hold, cv = OOFS_DIR / f"oof_{key}_holdout.parquet", OOFS_DIR / f"oof_{key}_cv.parquet"
            res["holdout_pred"].to_parquet(hold, index=False)
            res["cv_oof"].to_parquet(cv, index=False)
            folds = ctx.diag.get("folds", [])
            rec = {
                "gate_a": res["gate_a"], "gate_b": res["gate_b"],
                "run_info": {
                    "desc": desc, "spec": spec.__dict__, "reference": REF_KEY,
                    "use_physics": ctx.use_physics, "seeds": list(ctx.seeds), "stage1_seed": ctx.seeds[0],
                    "objective": {"lam": ctx.sficr.lam, "hess": "gauss_newton",
                                  "s_schedule": list(S_SCHEDULE), "n_estimators": ctx.sficr.n_estimators or 600},
                    "f7_cols": F7_COLS, "s1v2_cols": S1V2_COLS if spec.stage1 == "v2" else None,
                    "xgb_state": dict(ctx.xgb_state),
                    "c3d3_bias_gate_a": c3d3_bias_table(res["holdout_pred"], ctx.s4.bctx.outage_flags),
                    "c3d3_bias_gate_b": c3d3_bias_table(res["cv_oof"], ctx.s4.bctx.outage_flags),
                    "folds": [{k: v for k, v in f.items() if k != "trace_seed0"} | {
                        "trace_end": f["trace_seed0"][-1]} for f in folds],
                    "oof_paths": [str(hold), str(cv)],
                    "elapsed_sec": round(el, 1), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            }
            _save_result(key, rec, {"module": "src/cycle3_stage1_features.py",
                                    "spec": "cycle3_design_spec.md §2 E022/E023",
                                    "preprocessing": ["D024", "D025", "D026", "D028(E022 only)", "D029"]})
            print(f"[done] {key} in {el:.1f}s | A Clean {_score(res, 'gate_a'):.4f} | B Clean "
                  f"{_score(res, 'gate_b'):.4f} | bias A {rec['run_info']['c3d3_bias_gate_a']} | saved",
                  flush=True)
    _print_table(selected)
    return {"keys": selected}


def _split_list(vals: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not vals:
        return None
    return [x.strip() for v in vals for x in str(v).split(",") if x.strip()]


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cycle 3 E022 (F7 + stage-1 v2) / E023 (Full-Support SFICR)")
    p.add_argument("--only", nargs="+", default=None, help=f"comma/space list of {list(ALL_EXP_KEYS)}")
    p.add_argument("--seeds", nargs="+", default=[",".join(map(str, DEFAULT_SEEDS))])
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke", action="store_true", help="selftest + Gate A, seed 42, 200 trees")
    p.add_argument("--selftest", action="store_true", help="leak / omega / CUDA guards, then exit")
    p.add_argument("--alpha-low", type=float, default=ALPHA_LOW_DEFAULT,
                   help="alpha_low for E023_fullsupport_sficr (non-default -> key E023_fullsupport_aNNN)")
    p.add_argument("--rebuild-base", action="store_true")
    p.add_argument("--rebuild-f7-cache", action="store_true")
    a = p.parse_args(argv)
    a.only = _split_list(a.only)
    a.seeds = [int(s) for s in _split_list(a.seeds)]
    if a.alpha_low < 0:
        p.error("--alpha-low must be >= 0")
    return a


# Exported Cycle 3 feature contract for downstream modules (cycle3_seq_neural, cycle3_multifamily, predict)
C3_ADOPTED_COLS: List[str] = list(dict.fromkeys(list(F5_STAGE1) + list(F7_COLS)))


def add_cycle3_stateless_features(base: pd.DataFrame) -> pd.DataFrame:
    f5 = load_f5_cache()
    f7, _ = load_or_build_f7_cache(rebuild=False)
    return build_cycle3_base(base, split="train", f5_cache=f5, f7_cache=f7)


Cycle3FoldTransformer = None  # FoldF5PCATransformer already applied inside prepare_cycle3_fold


def eres_prepare_v2(s4_ctx: Stage4Context, train_df: pd.DataFrame, val_df: pd.DataFrame, spec) -> FoldData:
    c3_ctx = C3Context(s4=s4_ctx, use_physics=bool(spec.use_physics))
    return prepare_cycle3_fold(c3_ctx, train_df, val_df, C3Spec(stage1="v2", full_support=False, f57=True))


if __name__ == "__main__":
    _a = _parse_args()
    run_cycle3_stage1(only=_a.only, seeds=_a.seeds, force=_a.force, smoke=_a.smoke,
                      selftest=_a.selftest, alpha_low=_a.alpha_low, rebuild_base=_a.rebuild_base,
                      rebuild_f7=_a.rebuild_f7_cache)
