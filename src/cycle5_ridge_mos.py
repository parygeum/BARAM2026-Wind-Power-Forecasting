"""Cycle 5 / E032: F9 ridge-crossing NWP spatial features + MOS-v3 (scalar + 3-quantile + optional
vector) hub-wind correction on top of the Cycle 3 E023 Full-Support Smooth-FICR pipeline.

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference: E023_fullsupport_sficr (runs/cycle3/metrics/cycle3_experiments.json, read-only)
            Cycle 4 final E031 Gate A Clean 0.6716 / Gate B Clean 0.6669 (cycle5_design_spec)
 Spec:      runs/cycle5/reports/cycle5_design_spec.md  §1 (insights 1-2), §2 (E032)
 Outputs:   ONLY runs/cycle5/{metrics,oofs}
              metrics/f9_ridge_cache.parquet (+ _meta.json)  forecast-only hourly F9 panel
              metrics/cycle5_experiments.json   (atomic merge-write; finished keys skipped unless --force)
              oofs/oof_{key}_{holdout,cv}.parquet

 [0] F9 ridge panel  build_f9_cache()  (forecast CSVs ONLY, via cycle2_features._load_source:
     column whitelist + forbidden-token assert + issue guard data_available == D-1 13:00 KST)
       GFS 9 grids (Baekdudaegan macro ridge)     W {1,4,7} | R {2,5,8} | E {3,6,9}
                                                  N {1,2,3} | S {7,8,9}
         per grid FIRST: ws100 = hypot(100u,100v), ws850 = hypot(850u,850v), then zone means
         -> 19 cols f9_gfs_* (prmsl W-E / N-S / grad, ws100 W/R/E/W-E/R-WE/E/W, u100/v100 W-E,
            ws850 W-E / R-WE, gust E-W, t2 E-W, rh2 W-E, t850 E-W, VRATE E-W,
            foehn_idx = (t2_E - t2_W) * (rh2_W - rh2_E) / 100)
       LDAPS 16 grids (Gadeok-san micro ridge)    W slope {4,9} | Crest {1,5,6,11} | E slope {3,7,8,13}
         per grid FIRST: ws10 = hypot(10u,10v),
                         ws50 = 0.5*(hypot(50MUmax,50MVmax) + hypot(50MUmin,50MVmin)), then zone means
         -> 13 cols f9_ldaps_* (+ f9_cross_ridge_u_x_dp = u10_C * f9_gfs_prmsl_W_minus_E / 100)
       helpers f9h_ldaps_{u10,v10}_C (NWP crest wind vector, mos_wd_shift only; NEVER a feature)
       Every F9 value at hour t uses ONLY forecast rows of hour t (same run, lead 12..35) -> no
       cross-time / cross-run dependence (selftest perturbation proves it).
       attach_f9(df, split): LEFT many-to-one merge on forecast_kst_dtm restricted to cache split,
       100 % match + issue_dtm equality asserted.
 [1] build_cycle5_base(df, split)  = cycle3 build_cycle3_base (F5 stateless/raw + F7) + attach_f9
 [2] Harness  src.validate.run_dual_gate_experiment (Gate A 2024 holdout + Gate B purged 12-fold)
 [3] prepare_cycle5_fold(ctx, train_df, val_df, full_support=True, alpha_low=0.25)
       FoldPhysicsTransformer -> F3 -> F5 PCA (+ f5_ws10_idw_hub)       (all fit on train_df ONLY)
       stage-1 features = Cycle 3 feats1 (E014 + F5_STAGE1 + F7) + F9_COLS
       nested_mos_v3 (D022 strict nested: inner 6 purged(+-48h) month blocks INSIDE the outer train
       fold; SCADA = target on train rows only; val rows predicted by every inner model, averaged):
         (1) scalar v_hat: LGB L2 + LGB L1 + XGB CUDA reg:squarederror, 1/MSE blend on inner OOF
         (2) quantiles: ONE XGB CUDA model objective='reg:quantileerror',
             quantile_alpha=[0.1,0.5,0.9] -> mos_v_q10/q50/q90 (sorted, non-crossing), mos_v_iqr
         (3) vector: only if scada_hourly has a per-group wind-direction column (detected once in
             build_c5_context); targets u = ws sin(wd), v = ws cos(wd) (direction-from) -> LGB L2
             OOF -> mos_wd_sin, mos_wd_cos, mos_wd_shift (vs NWP crest 10 m direction).
             No direction column -> skipped, reason stored in run_info.wd_info.
         sigma_hat: per group NNLS |r| ~ c0 + c1 bucket_sigma + c2 ens_std + c3 f7_day_ws10_std
                    + c4 mos_v_iqr  -> sqrt(pi/2) * fit, clipped [0.25, 3] x residual std
       base_kwh = Gauss-Hermite smoothed PC_g(v_hat, sigma_hat) (stage3_batch2._eres_base_kwh)
       stage-1 result cached in ctx.s1_cache (E032 / E033 / cycle5_train_predict reuse)
       stage-2 rows: D024/D025 outage removed (full_support -> no D028 truncation)
 [4] Stage-2 = Cycle 3 _stage2_sficr (FullSupportSmoothFicrObjective, alpha_low .25, lam .5)
 [5] Keys (D009 single change vs E023_fullsupport_sficr)
       E032_ridge_mos_lgb  E023 + F9 (stage-1 & stage-2) + MOS-v3 (quantile/vector extras, iqr sigma)
 [6] CLI
       --selftest : synthetic F9 zone math + hour-locality perturbation, real cache whitelist /
                    forecast-only / split / issue guards, 100 % train/test key matching (F5 key
                    panel), XGB CUDA 3-quantile MOS smoke (coverage / non-crossing). No ckpt write.
       --smoke    : selftest + Gate A only, seed 42, 200 trees (stage-1 and stage-2), ckpt untouched
       --seeds 42,2024,2026 --force --alpha-low 0.25 --rebuild-f9-cache

 Leakage boundary
   - F9 is forecast-only (whitelisted raw columns, forbidden-token asserts, same-hour only).
   - SCADA only as stage-1 TARGET on train_df rows (D008/D022); val_df never has target columns.
   - Blend weights, quantile models, sigma NNLS: train-fold inner OOF only. No early stopping.

 Applied decisions: D001 D002 D004 D008 D009 D014 D018 D019 D020 D022 D024 D025 D026 D029 D030

 Run:
   .venv\\Scripts\\python.exe -m src.cycle5_ridge_mos --selftest
   .venv\\Scripts\\python.exe -m src.cycle5_ridge_mos --smoke
   .venv\\Scripts\\python.exe -m src.cycle5_ridge_mos --seeds 42,2024,2026 --force
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CAPACITY_KWH,
    EVAL_MIN_RATIO,
    GFS_TEST_PATH,
    GFS_TRAIN_PATH,
    LDAPS_TEST_PATH,
    LDAPS_TRAIN_PATH,
    ROOT_DIR,
    TARGET_COLS,
)
from src.cycle2_features import (
    F5_STAGE2,
    TRAIN_END,
    FoldF5PCATransformer,
    _META,
    _assert_forecast_only_cols,
    _load_source,
    _pivot,
)
from src.cycle3_stage1_features import (
    C3Context,
    C3FoldData,
    C3Spec,
    F7_COLS,
    S1V2_COLS,
    SIGMA_CLIP,
    _atomic_json,
    _fold_key,
    _load_json,
    _nnls_sigma,
    _stage2_sficr,
    _xgb_fit_predict,
    build_cycle3_base,
    c3d3_bias_table,
    cycle3_stage1_features,
    cycle3_stage2_features,
    load_f5_cache,
    load_or_build_f7_cache,
)
from src.features import GROUP_SCADA_COLS
from src.smooth_ficr import LAMBDA_DEFAULT, S_SCHEDULE, SficrConfig
from src.stage3_batch2 import (
    CLEAN,
    SIGMA_MIN_COUNT,
    STAGE1_OVERRIDE,
    _apply_sigma,
    _assert_fold_guards,
    _disagreement,
    _eres_base_kwh,
    _finalize,
    _fit_sigma_buckets,
    _lgb_params,
    _outage_mask,
    _scada_wind_target,
    _stage1_X,
    inner_purged_month_blocks,
    run_gate_a_only,
)
from src.stage3_experiments import _filter_train_fold
from src.stage4_experiments import (
    ISSUE_COL,
    F3DirectionalSpeedup,
    _build_stage4_context,
    _dedupe,
    e012_use_physics,
    issue_dtm_from_forecast,
)
from src.features import FoldPhysicsTransformer

# ---------------------------------------------------------------------------
# 0. Paths / constants (Cycle 5 outputs only under runs/cycle5/{metrics,oofs})
# ---------------------------------------------------------------------------

CYCLE5_DIR = ROOT_DIR / "runs" / "cycle5"
METRICS_DIR = CYCLE5_DIR / "metrics"
OOFS_DIR = CYCLE5_DIR / "oofs"
RESULT_JSON_PATH = METRICS_DIR / "cycle5_experiments.json"
F9_CACHE_PATH = METRICS_DIR / "f9_ridge_cache.parquet"
F9_CACHE_META_PATH = METRICS_DIR / "f9_ridge_cache_meta.json"
CYCLE3_JSON_PATH = ROOT_DIR / "runs" / "cycle3" / "metrics" / "cycle3_experiments.json"  # read-only
REF_KEY = "E023_fullsupport_sficr"
E031_REF = {"gate_a": 0.6716, "gate_b": 0.6669}

F9_CACHE_VERSION = "c5f9-v1"
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)
SMOKE_N_ESTIMATORS = 200
ALPHA_LOW_DEFAULT = 0.25
N_GFS_GRIDS, N_LDAPS_GRIDS = 9, 16
_FORBIDDEN = {"target_kwh", "capacity_factor"}

# --- grid zones (verified terrain, cycle5_design_spec §1) ---
GFS_ZONES: Dict[str, Tuple[int, ...]] = {"W": (1, 4, 7), "R": (2, 5, 8), "E": (3, 6, 9),
                                         "N": (1, 2, 3), "S": (7, 8, 9)}
LDAPS_ZONES: Dict[str, Tuple[int, ...]] = {"W": (4, 9), "C": (1, 5, 6, 11), "E": (3, 7, 8, 13)}

# --- raw forecast columns (whitelist) ---
_G = {"prmsl": "meanSea_0_prmsl", "u100": "heightAboveGround_100_100u", "v100": "heightAboveGround_100_100v",
      "u850": "isobaricInhPa_850_u", "v850": "isobaricInhPa_850_v", "gust": "surface_0_gust",
      "t2": "heightAboveGround_2_2t", "rh2": "heightAboveGround_2_2r", "t850": "isobaricInhPa_850_t",
      "vrate": "planetaryBoundaryLayer_0_VRATE"}
_L = {"u10": "heightAboveGround_10_10u", "v10": "heightAboveGround_10_10v",
      "mumax": "heightAboveGround_50_50MUmax", "mumin": "heightAboveGround_50_50MUmin",
      "mvmax": "heightAboveGround_50_50MVmax", "mvmin": "heightAboveGround_50_50MVmin",
      "prmsl": "meanSea_0_prmsl", "t2": "heightAboveGround_2_t", "r2": "heightAboveGround_2_r",
      "blh": "etc_0_blh", "xblws": "heightAboveGround_5_XBLWS"}

F9_GFS_COLS: List[str] = [
    "f9_gfs_prmsl_W_minus_E", "f9_gfs_prmsl_N_minus_S", "f9_gfs_prmsl_grad",
    "f9_gfs_ws100_W", "f9_gfs_ws100_R", "f9_gfs_ws100_E", "f9_gfs_ws100_W_minus_E",
    "f9_gfs_ws100_R_minus_WE", "f9_gfs_ws100_E_over_W", "f9_gfs_u100_W_minus_E", "f9_gfs_v100_W_minus_E",
    "f9_gfs_ws850_W_minus_E", "f9_gfs_ws850_R_minus_WE", "f9_gfs_gust_E_minus_W", "f9_gfs_t2_E_minus_W",
    "f9_gfs_rh2_W_minus_E", "f9_gfs_t850_E_minus_W", "f9_gfs_vrate_E_minus_W", "f9_gfs_foehn_idx",
]
F9_LDAPS_COLS: List[str] = [
    "f9_ldaps_ws10_W", "f9_ldaps_ws10_C", "f9_ldaps_ws10_E", "f9_ldaps_ws10_W_minus_E",
    "f9_ldaps_ws10_C_over_WE", "f9_ldaps_ws50_W_minus_E", "f9_ldaps_ws50_C_over_WE",
    "f9_ldaps_prmsl_W_minus_E", "f9_ldaps_t2_E_minus_W", "f9_ldaps_r2_W_minus_E",
    "f9_ldaps_blh_W_minus_E", "f9_ldaps_xblws_W_minus_E", "f9_cross_ridge_u_x_dp",
]
F9_COLS: List[str] = F9_GFS_COLS + F9_LDAPS_COLS
F9_HELPER_COLS: List[str] = ["f9h_ldaps_u10_C", "f9h_ldaps_v10_C"]          # never features
F9_CACHE_COLS_WHITELIST = {"forecast_kst_dtm", "split", ISSUE_COL, "cache_version",
                           *F9_COLS, *F9_HELPER_COLS}
RATIO_FLOOR = 0.5                                                              # m/s, ratio denominators

# --- MOS-v3 ---
MOS_QUANTILES: Tuple[float, ...] = (0.1, 0.5, 0.9)
MOS_Q_COLS: List[str] = ["mos_v_q10", "mos_v_q50", "mos_v_q90", "mos_v_iqr"]
MOS_WD_COLS: List[str] = ["mos_wd_sin", "mos_wd_cos", "mos_wd_shift"]
MOS_V3_EXTRA_COLS: List[str] = list(S1V2_COLS) + MOS_Q_COLS      # + MOS_WD_COLS iff ctx.wd_available
XGB_Q_PARAMS = dict(objective="reg:quantileerror", tree_method="hist", n_estimators=500,
                    learning_rate=0.03, max_depth=6, min_child_weight=50, subsample=0.8,
                    colsample_bytree=0.8, reg_lambda=5.0)
MOS_FAMILIES: Tuple[str, ...] = ("lgb_l2", "lgb_l1", "xgb_cuda")
# per-group SCADA wind-direction column candidates (degrees, direction-from); first hit wins
WD_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    g: (f"g{k}_wd_mean", f"g{k}_wd", f"g{k}_wd_circmean") for k, g in enumerate(TARGET_COLS, start=1)}


def _ensure_dirs() -> None:
    for d in (METRICS_DIR, OOFS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _ns(s) -> np.ndarray:
    return pd.to_datetime(pd.Series(s)).to_numpy().astype("datetime64[ns]")


def _wrap180(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------
# 1. F9 building blocks (pure numpy, unit-testable)
# ---------------------------------------------------------------------------

def _zone(A: np.ndarray, grids: np.ndarray, ids: Sequence[int]) -> np.ndarray:
    """Row-wise nanmean over the columns of A whose grid id is in ids (all-NaN row -> NaN)."""
    idx = [int(np.flatnonzero(grids == i)[0]) for i in ids]
    assert len(idx) == len(ids), f"zone ids {ids} not all present"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(A[:, idx], axis=1)


def gfs_f9_from_panels(P: Dict[str, np.ndarray], grids: np.ndarray) -> Dict[str, np.ndarray]:
    """P[name] = (T, 9) panels in grid order `grids`. Per-grid vector speed BEFORE zone means."""
    Z = lambda A, z: _zone(A, grids, GFS_ZONES[z])        # noqa: E731
    ws100 = np.hypot(P["u100"], P["v100"])
    ws850 = np.hypot(P["u850"], P["v850"])
    out: Dict[str, np.ndarray] = {}
    pWE = Z(P["prmsl"], "W") - Z(P["prmsl"], "E")
    pNS = Z(P["prmsl"], "N") - Z(P["prmsl"], "S")
    out["f9_gfs_prmsl_W_minus_E"], out["f9_gfs_prmsl_N_minus_S"] = pWE, pNS
    out["f9_gfs_prmsl_grad"] = np.hypot(pWE, pNS)
    wW, wR, wE = Z(ws100, "W"), Z(ws100, "R"), Z(ws100, "E")
    out["f9_gfs_ws100_W"], out["f9_gfs_ws100_R"], out["f9_gfs_ws100_E"] = wW, wR, wE
    out["f9_gfs_ws100_W_minus_E"] = wW - wE
    out["f9_gfs_ws100_R_minus_WE"] = wR - 0.5 * (wW + wE)
    out["f9_gfs_ws100_E_over_W"] = wE / np.maximum(wW, RATIO_FLOOR)
    out["f9_gfs_u100_W_minus_E"] = Z(P["u100"], "W") - Z(P["u100"], "E")
    out["f9_gfs_v100_W_minus_E"] = Z(P["v100"], "W") - Z(P["v100"], "E")
    sW, sR, sE = Z(ws850, "W"), Z(ws850, "R"), Z(ws850, "E")
    out["f9_gfs_ws850_W_minus_E"] = sW - sE
    out["f9_gfs_ws850_R_minus_WE"] = sR - 0.5 * (sW + sE)
    out["f9_gfs_gust_E_minus_W"] = Z(P["gust"], "E") - Z(P["gust"], "W")
    tE_W = Z(P["t2"], "E") - Z(P["t2"], "W")
    rW_E = Z(P["rh2"], "W") - Z(P["rh2"], "E")
    out["f9_gfs_t2_E_minus_W"], out["f9_gfs_rh2_W_minus_E"] = tE_W, rW_E
    out["f9_gfs_t850_E_minus_W"] = Z(P["t850"], "E") - Z(P["t850"], "W")
    out["f9_gfs_vrate_E_minus_W"] = Z(P["vrate"], "E") - Z(P["vrate"], "W")
    out["f9_gfs_foehn_idx"] = tE_W * rW_E / 100.0
    assert list(out) == F9_GFS_COLS
    return out


def ldaps_f9_from_panels(P: Dict[str, np.ndarray], grids: np.ndarray,
                         gfs_prmsl_w_minus_e: np.ndarray) -> Dict[str, np.ndarray]:
    """P[name] = (T, 16) panels. Returns 13 F9 LDAPS cols + 2 crest-vector helpers."""
    Z = lambda A, z: _zone(A, grids, LDAPS_ZONES[z])      # noqa: E731
    ws10 = np.hypot(P["u10"], P["v10"])
    ws50 = 0.5 * (np.hypot(P["mumax"], P["mvmax"]) + np.hypot(P["mumin"], P["mvmin"]))
    out: Dict[str, np.ndarray] = {}
    w, c, e = Z(ws10, "W"), Z(ws10, "C"), Z(ws10, "E")
    out["f9_ldaps_ws10_W"], out["f9_ldaps_ws10_C"], out["f9_ldaps_ws10_E"] = w, c, e
    out["f9_ldaps_ws10_W_minus_E"] = w - e
    out["f9_ldaps_ws10_C_over_WE"] = c / np.maximum(0.5 * (w + e), RATIO_FLOOR)
    w5, c5, e5 = Z(ws50, "W"), Z(ws50, "C"), Z(ws50, "E")
    out["f9_ldaps_ws50_W_minus_E"] = w5 - e5
    out["f9_ldaps_ws50_C_over_WE"] = c5 / np.maximum(0.5 * (w5 + e5), RATIO_FLOOR)
    out["f9_ldaps_prmsl_W_minus_E"] = Z(P["prmsl"], "W") - Z(P["prmsl"], "E")
    out["f9_ldaps_t2_E_minus_W"] = Z(P["t2"], "E") - Z(P["t2"], "W")
    out["f9_ldaps_r2_W_minus_E"] = Z(P["r2"], "W") - Z(P["r2"], "E")
    out["f9_ldaps_blh_W_minus_E"] = Z(P["blh"], "W") - Z(P["blh"], "E")
    out["f9_ldaps_xblws_W_minus_E"] = Z(P["xblws"], "W") - Z(P["xblws"], "E")
    u10c = Z(P["u10"], "C")
    out["f9_cross_ridge_u_x_dp"] = u10c * np.asarray(gfs_prmsl_w_minus_e, dtype=np.float64) / 100.0
    assert list(out) == F9_LDAPS_COLS
    out["f9h_ldaps_u10_C"], out["f9h_ldaps_v10_C"] = u10c, Z(P["v10"], "C")
    return out


# ---------------------------------------------------------------------------
# 2. F9 cache (forecast CSVs only) + attach
# ---------------------------------------------------------------------------

def _panels(raw: pd.DataFrame, cmap: Dict[str, str], times: pd.DatetimeIndex,
            grids: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: _pivot(raw, c, times, grids) for k, c in cmap.items()}


def build_f9_cache() -> Tuple[pd.DataFrame, Dict[str, object]]:
    t0 = time.perf_counter()
    g_use = list(_META) + list(_G.values())
    l_use = list(_META) + list(_L.values())
    _assert_forecast_only_cols(g_use + l_use, "F9 usecols")
    G, g_grids, _, _ = _load_source((GFS_TRAIN_PATH, GFS_TEST_PATH), g_use, N_GFS_GRIDS, "GFS-F9")
    L, l_grids, _, _ = _load_source((LDAPS_TRAIN_PATH, LDAPS_TEST_PATH), l_use, N_LDAPS_GRIDS, "LDAPS-F9")
    for zones, grids, tag in ((GFS_ZONES, g_grids, "GFS"), (LDAPS_ZONES, l_grids, "LDAPS")):
        need = {i for ids in zones.values() for i in ids}
        assert need <= set(int(x) for x in grids), f"{tag}: zone grid ids {sorted(need)} missing"
    times = pd.DatetimeIndex(np.sort(np.union1d(G["forecast_kst_dtm"].unique(),
                                                L["forecast_kst_dtm"].unique())))
    split = np.where(times <= TRAIN_END, "train", "test")
    for raw, tag in ((G, "GFS"), (L, "LDAPS")):           # file split == time split
        s = raw.drop_duplicates("forecast_kst_dtm").set_index("forecast_kst_dtm")["split"]
        exp = np.where(s.index <= TRAIN_END, "train", "test")
        assert (s.to_numpy() == exp).all(), f"{tag}: file split disagrees with TRAIN_END"
    gf = gfs_f9_from_panels(_panels(G, _G, times, g_grids), g_grids)
    lf = ldaps_f9_from_panels(_panels(L, _L, times, l_grids), l_grids, gf["f9_gfs_prmsl_W_minus_E"])
    t_ns = times.to_numpy().astype("datetime64[ns]")
    cache = pd.DataFrame({"forecast_kst_dtm": t_ns, "split": split,
                          ISSUE_COL: _ns(issue_dtm_from_forecast(pd.Series(times))), **gf, **lf})
    cache["cache_version"] = F9_CACHE_VERSION
    assert set(cache.columns) == F9_CACHE_COLS_WHITELIST, \
        f"F9 cache columns != whitelist: {sorted(set(cache.columns) ^ F9_CACHE_COLS_WHITELIST)}"
    _assert_forecast_only_cols(list(cache.columns), "F9 cache")
    assert not cache["forecast_kst_dtm"].duplicated().any()
    meta = {"version": F9_CACHE_VERSION, "n_hours": int(len(times)),
            "n_train_hours": int((split == "train").sum()), "n_test_hours": int((split == "test").sum()),
            "gfs_zones": {k: list(v) for k, v in GFS_ZONES.items()},
            "ldaps_zones": {k: list(v) for k, v in LDAPS_ZONES.items()},
            "gfs_hours_missing": int(len(times) - G["forecast_kst_dtm"].nunique()),
            "ldaps_hours_missing": int(len(times) - L["forecast_kst_dtm"].nunique()),
            "nan_frac": {c: round(float(cache[c].isna().mean()), 5) for c in F9_COLS},
            "built_sec": round(time.perf_counter() - t0, 1),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    return cache, meta


def load_or_build_f9_cache(rebuild: bool = False) -> Tuple[pd.DataFrame, Dict[str, object]]:
    _ensure_dirs()
    if F9_CACHE_PATH.exists() and F9_CACHE_META_PATH.exists() and not rebuild:
        cache = pd.read_parquet(F9_CACHE_PATH)
        meta = json.loads(F9_CACHE_META_PATH.read_text(encoding="utf-8"))
        if (meta.get("version") == F9_CACHE_VERSION and set(cache.columns) == F9_CACHE_COLS_WHITELIST
                and (cache["cache_version"] == F9_CACHE_VERSION).all()):
            cache["forecast_kst_dtm"] = pd.to_datetime(cache["forecast_kst_dtm"])
            print(f"[f9 cache] loaded {F9_CACHE_PATH.name}: {cache.shape}", flush=True)
            return cache, meta
        print("[f9 cache] stale -> rebuilding", flush=True)
    cache, meta = build_f9_cache()
    tmp = F9_CACHE_PATH.with_suffix(f".parquet.{os.getpid()}.tmp")
    cache.to_parquet(tmp, index=False)
    tmp.replace(F9_CACHE_PATH)
    _atomic_json(F9_CACHE_META_PATH, meta)
    print(f"[f9 cache] built {F9_CACHE_PATH.name}: {cache.shape} in {meta['built_sec']}s | "
          f"max NaN frac {max(meta['nan_frac'].values()):.4f}", flush=True)
    return cache, meta


def attach_f9(df: pd.DataFrame, split: str, cache: Optional[pd.DataFrame] = None,
              with_helpers: bool = True) -> pd.DataFrame:
    """Hour-level LEFT merge of F9 (cache rows of `split` only); 100 % match + issue equality asserted."""
    assert split in ("train", "test"), split
    cache = load_or_build_f9_cache()[0] if cache is None else cache
    cols = F9_COLS + (F9_HELPER_COLS if with_helpers else [])
    _assert_forecast_only_cols(cols, "F9 attach")
    clash = [c for c in cols if c in df.columns]
    assert not clash, f"F9 columns already in base: {clash}"
    c = cache.loc[cache["split"] == split, ["forecast_kst_dtm", ISSUE_COL, *cols]].rename(
        columns={ISSUE_COL: "_c9_issue"}).copy()
    b = df.copy()
    b["forecast_kst_dtm"] = pd.to_datetime(b["forecast_kst_dtm"])
    c["forecast_kst_dtm"] = pd.to_datetime(c["forecast_kst_dtm"]).astype(b["forecast_kst_dtm"].dtype)
    out = b.merge(c, on="forecast_kst_dtm", how="left", validate="many_to_one", indicator=True)
    assert len(out) == len(b), "F9: row count changed"
    n_miss = int((out["_merge"] != "both").sum())
    assert n_miss == 0, f"F9: {n_miss} rows without a {split} F9 cache hour"
    exp_iss = _ns(out[ISSUE_COL]) if ISSUE_COL in out.columns else _ns(
        issue_dtm_from_forecast(out["forecast_kst_dtm"]))
    assert (exp_iss == _ns(out["_c9_issue"])).all(), "F9: issue_dtm mismatch base vs cache"
    out = out.drop(columns=["_merge", "_c9_issue"])
    out.index = df.index
    return out


def build_cycle5_base(df: pd.DataFrame, split: str = "train", f5_cache: Optional[pd.DataFrame] = None,
                      f7_cache: Optional[pd.DataFrame] = None,
                      f9_cache: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Stage-4 base (train or test schema) -> Cycle 3 base (F5 + F7) -> + F9 (forecast-only).

    Reusable by E033 / E034 / cycle5_train_predict:  build_cycle5_base(test_df, split="test").
    """
    assert split in ("train", "test"), split
    if split == "test":
        for c in _FORBIDDEN:
            assert c not in df.columns, f"LEAK: '{c}' in test base"
    out = df
    if not all(c in out.columns for c in F7_COLS):
        out = build_cycle3_base(out, split, f5_cache, f7_cache)
    if not all(c in out.columns for c in F9_COLS):
        out = attach_f9(out, split, f9_cache)
    _assert_forecast_only_cols(F9_COLS, "F9")
    assert len(out) == len(df)
    return out


# ---------------------------------------------------------------------------
# 3. MOS-v3: scalar + quantile + (optional) vector hub wind, strict nested OOF (D022)
# ---------------------------------------------------------------------------

def _xgb_quantile_fit_predict(X_fit: pd.DataFrame, y: np.ndarray, X_preds: Sequence[pd.DataFrame],
                              seed: int, state: Dict[str, object],
                              n_estimators: Optional[int] = None) -> List[np.ndarray]:
    """ONE XGBoost multi-quantile model (CUDA, sticky CPU fallback) -> sorted (N, 3) per frame."""
    import xgboost as xgb
    params = dict(XGB_Q_PARAMS)
    if n_estimators:
        params["n_estimators"] = int(n_estimators)
    qa = np.asarray(MOS_QUANTILES, dtype=np.float64)

    def _fit(device: str):
        m = xgb.XGBRegressor(device=device, random_state=int(seed), quantile_alpha=qa, **params)
        m.fit(X_fit, y, verbose=False)
        return m

    if state.get("device", "cuda") == "cuda":
        try:
            m = _fit("cuda")
        except Exception as e:  # noqa: BLE001 - CUDA runtime -> explicit sticky CPU fallback
            state["device"] = "cpu"
            state["fallback_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"[WARN] XGBoost quantile CUDA failed ({state['fallback_error']}) -> CPU", flush=True)
            m = _fit("cpu")
    else:
        m = _fit("cpu")
    state.setdefault("device", "cuda")
    outs = []
    for X in X_preds:
        p = np.asarray(m.predict(X), dtype=np.float64).reshape(len(X), len(MOS_QUANTILES))
        outs.append(np.sort(p, axis=1))                                    # non-crossing
    return outs


def detect_scada_wd(scada_hourly: pd.DataFrame) -> Dict[str, object]:
    cols = {}
    for g in TARGET_COLS:
        hit = next((c for c in WD_CANDIDATES[g] if c in scada_hourly.columns), None)
        if hit is None:
            return {"available": False,
                    "reason": f"no per-group wind-direction column for {g} in scada_hourly_wind "
                              f"(tried {list(WD_CANDIDATES[g])}; columns={list(scada_hourly.columns)}) "
                              f"-> vector MOS skipped"}
        cols[g] = hit
    return {"available": True, "cols": cols}


def _scada_wind_vector_target(tr_all: pd.DataFrame, scada_hourly: pd.DataFrame,
                              wd_cols: Dict[str, str]) -> Tuple[np.ndarray, np.ndarray]:
    """(u, v) = ws * (sin wd, cos wd) (direction-from convention) for TRAIN rows only."""
    sc = scada_hourly.copy()
    sc["forecast_kst_dtm"] = pd.to_datetime(sc["forecast_kst_dtm"])
    keys = tr_all[["forecast_kst_dtm", "group_id"]].reset_index(drop=True).copy()
    keys["forecast_kst_dtm"] = pd.to_datetime(keys["forecast_kst_dtm"]).astype(sc["forecast_kst_dtm"].dtype)
    m = keys.merge(sc, on="forecast_kst_dtm", how="left", validate="many_to_one")
    u = np.full(len(keys), np.nan)
    v = np.full(len(keys), np.nan)
    for g in TARGET_COLS:
        mk = (m["group_id"] == g).to_numpy()
        ws = m.loc[mk, GROUP_SCADA_COLS[g][0]].to_numpy(dtype=np.float64)
        rad = np.radians(m.loc[mk, wd_cols[g]].to_numpy(dtype=np.float64) % 360.0)
        u[mk], v[mk] = ws * np.sin(rad), ws * np.cos(rad)
    return u, v


def _pinball(y: np.ndarray, q: np.ndarray, a: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1.0) * d)))


def nested_mos_v3(ctx: "C5Context", tr_all: pd.DataFrame, va: pd.DataFrame, feats1: Sequence[str],
                  seed: int, n_estimators: Optional[int] = None) -> Dict[str, object]:
    """D022 strict nested OOF: scalar 3-family blend + XGB 3-quantile + optional vector MOS."""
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
    p_l1 = _lgb_params(**over)
    assert p_l1["objective"] == "regression_l1"

    use_wd = bool(ctx.wd_info.get("available"))
    if use_wd:
        u_s, v_s = _scada_wind_vector_target(tr_all, b.scada_hourly, ctx.wd_info["cols"])
        ok_uv = ok & np.isfinite(u_s) & np.isfinite(v_s)

    oof = {f: np.full(n_tr, np.nan) for f in MOS_FAMILIES}
    va_fold: Dict[str, List[np.ndarray]] = {f: [] for f in MOS_FAMILIES}
    q_oof = np.full((n_tr, len(MOS_QUANTILES)), np.nan)
    q_va_fold: List[np.ndarray] = []
    uv_oof = np.full((n_tr, 2), np.nan)
    uv_va_fold: List[np.ndarray] = []
    for fit_m, val_m in inner_purged_month_blocks(dt_tr):
        use = fit_m & ok
        if use.sum() < 500:
            raise ValueError(f"Inner MOS-v3 fit has only {int(use.sum())} rows")
        Xf, yf, Xo = X_tr.loc[use], y_ws[use], X_tr.loc[val_m]
        for fam, prm in (("lgb_l2", p_l2), ("lgb_l1", p_l1)):
            m = lgb.LGBMRegressor(random_state=seed, **prm)
            m.fit(Xf, yf)
            oof[fam][val_m] = m.predict(Xo)
            va_fold[fam].append(m.predict(X_va))
        po, pv = _xgb_fit_predict(Xf, yf, (Xo, X_va), seed, ctx.xgb_state, n_estimators)
        oof["xgb_cuda"][val_m] = po
        va_fold["xgb_cuda"].append(pv)
        qo, qv = _xgb_quantile_fit_predict(Xf, yf, (Xo, X_va), seed, ctx.xgb_state, n_estimators)
        q_oof[val_m] = qo
        q_va_fold.append(qv)
        if use_wd:
            use_uv = fit_m & ok_uv
            pair_o, pair_v = [], []
            for tgt in (u_s, v_s):
                m = lgb.LGBMRegressor(random_state=seed, **p_l2)
                m.fit(X_tr.loc[use_uv], tgt[use_uv])
                pair_o.append(m.predict(Xo))
                pair_v.append(m.predict(X_va))
            uv_oof[val_m] = np.column_stack(pair_o)
            uv_va_fold.append(np.column_stack(pair_v))
    for f in MOS_FAMILIES:
        assert np.isfinite(oof[f]).all(), f"MOS-v3 OOF incomplete ({f})"
    assert np.isfinite(q_oof).all(), "MOS-v3 quantile OOF incomplete"

    # (1) scalar blend (1/MSE on inner OOF, train fold only)
    mse = {f: float(np.mean((y_ws[ok] - oof[f][ok]) ** 2)) for f in MOS_FAMILIES}
    inv = np.array([1.0 / max(mse[f], 1e-9) for f in MOS_FAMILIES])
    wts = dict(zip(MOS_FAMILIES, (inv / inv.sum()).tolist()))
    v_tr = sum(wts[f] * oof[f] for f in MOS_FAMILIES)
    va_mean = {f: np.mean(va_fold[f], axis=0) for f in MOS_FAMILIES}
    v_va = sum(wts[f] * va_mean[f] for f in MOS_FAMILIES)
    ens_tr = np.std(np.vstack([oof[f] for f in MOS_FAMILIES]), axis=0)
    ens_va = np.mean([np.std(np.vstack([va_fold[f][k] for f in MOS_FAMILIES]), axis=0)
                      for k in range(len(va_fold["lgb_l1"]))], axis=0)
    d12_tr = oof["lgb_l1"] - oof["lgb_l2"]
    d12_va = va_mean["lgb_l1"] - va_mean["lgb_l2"]

    # (2) quantiles
    q_va = np.sort(np.mean(q_va_fold, axis=0), axis=1)
    iqr_tr, iqr_va = q_oof[:, 2] - q_oof[:, 0], q_va[:, 2] - q_va[:, 0]
    assert (iqr_tr >= 0).all() and (iqr_va >= 0).all(), "quantile crossing"
    cover = float(np.mean((y_ws[ok] >= q_oof[ok, 0]) & (y_ws[ok] <= q_oof[ok, 2])))
    pin = {f"q{int(a * 100)}": round(_pinball(y_ws[ok], q_oof[ok, j], a), 4)
           for j, a in enumerate(MOS_QUANTILES)}

    # sigma_hat: bucket + ens std + 24h variability + quantile IQR (NNLS, train OOF only)
    g_tr, g_va = tr_all["group_id"].to_numpy(), va["group_id"].to_numpy()
    d_tr, d_va = _disagreement(tr_all), _disagreement(va)
    r = y_ws - v_tr
    table = _fit_sigma_buckets(g_tr, d_tr, r, ok)
    sb_tr, sb_va = _apply_sigma(table, g_tr, d_tr), _apply_sigma(table, g_va, d_va)
    ds_tr = tr_all["f7_day_ws10_std"].to_numpy(dtype=np.float64)
    ds_va = va["f7_day_ws10_std"].to_numpy(dtype=np.float64)
    sig_tr, sig_va = sb_tr.copy(), sb_va.copy()
    coefs: Dict[str, object] = {}
    k = math.sqrt(math.pi / 2.0)
    for g in TARGET_COLS:
        mt, mv = g_tr == g, g_va == g
        fill = float(np.nanmedian(ds_tr[mt])) if np.isfinite(ds_tr[mt]).any() else 0.0
        A_tr = np.column_stack([np.ones(mt.sum()), sb_tr[mt], ens_tr[mt],
                                np.nan_to_num(ds_tr[mt], nan=fill), iqr_tr[mt]])
        A_va = np.column_stack([np.ones(mv.sum()), sb_va[mv], ens_va[mv],
                                np.nan_to_num(ds_va[mv], nan=fill), iqr_va[mv]])
        fit_rows = ok[mt] & np.isfinite(r[mt])
        overall = table[g][2]
        if fit_rows.sum() < SIGMA_MIN_COUNT:
            coefs[g] = "fallback(bucket)"
            continue
        c = _nnls_sigma(np.abs(r[mt][fit_rows]), A_tr[fit_rows])
        lo, hi = SIGMA_CLIP[0] * overall, SIGMA_CLIP[1] * overall
        sig_tr[mt] = np.clip(k * (A_tr @ c), lo, hi)
        if mv.any():
            sig_va[mv] = np.clip(k * (A_va @ c), lo, hi)
        coefs[g] = [round(float(x), 5) for x in c]
    for a in (sig_tr, sig_va):
        assert np.isfinite(a).all(), "non-finite sigma_hat"

    res: Dict[str, object] = {
        "v_hat_tr": v_tr, "v_hat_va": v_va, "sigma_tr": sig_tr, "sigma_va": sig_va,
        "ens_std_tr": ens_tr, "ens_std_va": ens_va, "l1ml2_tr": d12_tr, "l1ml2_va": d12_va,
        "q_tr": q_oof, "q_va": q_va,
    }
    # (3) vector MOS -> direction features
    wd_diag: Dict[str, object] = {"used": use_wd}
    if use_wd:
        assert np.isfinite(uv_oof).all(), "vector MOS OOF incomplete"
        uv_va = np.mean(uv_va_fold, axis=0)
        for tag, uv, d in (("tr", uv_oof, tr_all), ("va", uv_va, va)):
            h = np.maximum(np.hypot(uv[:, 0], uv[:, 1]), 1e-6)
            mos_dir = np.degrees(np.arctan2(uv[:, 0], uv[:, 1]))
            nwp_dir = np.degrees(np.arctan2(-d["f9h_ldaps_u10_C"].to_numpy(dtype=np.float64),
                                            -d["f9h_ldaps_v10_C"].to_numpy(dtype=np.float64)))
            res[f"wd_{tag}"] = np.column_stack([uv[:, 0] / h, uv[:, 1] / h, _wrap180(mos_dir - nwp_dir)])
        okd = ok_uv
        wd_diag["uv_oof_rmse"] = [round(float(np.sqrt(np.mean((t[okd] - uv_oof[okd, j]) ** 2))), 4)
                                  for j, t in enumerate((u_s, v_s))]
    else:
        wd_diag["reason"] = ctx.wd_info.get("reason")
    rmse = {f: round(math.sqrt(mse[f]), 4) for f in MOS_FAMILIES}
    rmse["blend"] = round(float(np.sqrt(np.mean(r[ok] ** 2))), 4)
    res["diag"] = {"blend_w": {kk: round(vv, 4) for kk, vv in wts.items()}, "oof_rmse": rmse,
                   "q_cover_10_90": round(cover, 4), "q_pinball": pin,
                   "mean_iqr_tr": round(float(np.mean(iqr_tr)), 4),
                   "mean_iqr_va": round(float(np.mean(iqr_va)), 4),
                   "corr_absr_iqr": round(float(np.corrcoef(np.abs(r[ok]), iqr_tr[ok])[0, 1]), 4),
                   "sigma_nnls_coef[1,bucket,ens,daystd,iqr]": coefs,
                   "xgb_device": ctx.xgb_state.get("device"), "vector": wd_diag}
    return res


# ---------------------------------------------------------------------------
# 4. Context / fold pipeline (exported contract)
# ---------------------------------------------------------------------------

@dataclass
class C5Context(C3Context):
    wd_info: Dict[str, object] = field(default_factory=dict)

    @property
    def wd_available(self) -> bool:
        return bool(self.wd_info.get("available"))


def cycle5_stage1_features(ctx: C5Context) -> List[str]:
    return _dedupe(cycle3_stage1_features(ctx.s4.bctx, ctx.use_physics, True) + F9_COLS)


def cycle5_stage2_features(ctx: C5Context, spec: C3Spec) -> List[str]:
    extra = MOS_V3_EXTRA_COLS + (MOS_WD_COLS if ctx.wd_available else [])
    return _dedupe(cycle3_stage2_features(ctx.s4.bctx, ctx.use_physics, spec) + F9_COLS + extra)


def _assert_feats(feats: Sequence[str], what: str) -> None:
    assert not (set(feats) & _FORBIDDEN) and ISSUE_COL not in feats, f"{what}: forbidden column"
    bad = [c for c in feats if c.startswith(("f5raw_", "diag_", "f7h_", "f9h_"))]
    assert not bad, f"helper col in {what}: {bad}"


def prepare_cycle5_fold(ctx: C5Context, train_df: pd.DataFrame, val_df: pd.DataFrame,
                        full_support: bool = True, alpha_low: float = ALPHA_LOW_DEFAULT) -> C3FoldData:
    """Outer-fold preparation (everything fit on train_df only). Reused by E033 / predict."""
    b = ctx.s4.bctx
    spec = C3Spec(stage1="v2", full_support=bool(full_support), alpha_low=float(alpha_low), f57=True)
    _assert_fold_guards(train_df, val_df)
    for d, nm in ((train_df, "train_df"), (val_df, "val_df")):
        miss = [c for c in F9_COLS + F7_COLS if c not in d.columns]
        assert not miss, f"{nm} lacks F7/F9 columns (use build_cycle5_base): {miss[:5]}"
    tf = FoldPhysicsTransformer().fit(train_df, b.scada_hourly, b.outage_flags)
    tf.assert_disjoint(val_df)
    tr_all = tf.transform(train_df).reset_index(drop=True)
    va = tf.transform(val_df).reset_index(drop=True)
    f3 = F3DirectionalSpeedup().fit(train_df, b.scada_hourly, b.outage_flags)
    f3.assert_disjoint(val_df)
    tr_all, va = f3.transform(tr_all), f3.transform(va)
    pca = FoldF5PCATransformer().fit(train_df)
    pca.assert_disjoint(val_df)
    tr_all, va = pca.transform(tr_all), pca.transform(va)
    for d in (tr_all, va):
        d["f5_ws10_idw_hub"] = (d["f5_ws10_idw"].to_numpy(dtype=np.float64)
                                * d["group_id"].map(tf.ws_scale_).to_numpy(dtype=np.float64))
    rec: Dict[str, object] = {"n_tr_all": int(len(tr_all)), "n_va": int(len(va)), "spec": spec.__dict__,
                              "pca_explained": pca.explained_ratio_}

    feats1 = cycle5_stage1_features(ctx)
    _assert_feats(feats1, "stage-1")
    key = _fold_key(train_df, val_df, ("mos_v3", F9_CACHE_VERSION, ctx.stage1_n_estimators,
                                       b.seeds[0], ctx.wd_available))
    s1 = ctx.s1_cache.get(key)
    if s1 is None:
        s1 = nested_mos_v3(ctx, tr_all, va, feats1, seed=b.seeds[0], n_estimators=ctx.stage1_n_estimators)
        ctx.s1_cache[key] = s1
        rec["stage1_cache"] = "miss"
    else:
        rec["stage1_cache"] = "hit"
    assert len(s1["v_hat_tr"]) == len(tr_all) and len(s1["v_hat_va"]) == len(va)
    tr_all["v_hat"], va["v_hat"] = s1["v_hat_tr"], s1["v_hat_va"]
    tr_all["v_hat_sigma"], va["v_hat_sigma"] = s1["sigma_tr"], s1["sigma_va"]
    tr_all["s1_v_ens_std"], va["s1_v_ens_std"] = s1["ens_std_tr"], s1["ens_std_va"]
    tr_all["s1_v_l1_minus_l2"], va["s1_v_l1_minus_l2"] = s1["l1ml2_tr"], s1["l1ml2_va"]
    for d, q in ((tr_all, s1["q_tr"]), (va, s1["q_va"])):
        d["mos_v_q10"], d["mos_v_q50"], d["mos_v_q90"] = q[:, 0], q[:, 1], q[:, 2]
        d["mos_v_iqr"] = q[:, 2] - q[:, 0]
    if ctx.wd_available:
        for d, w in ((tr_all, s1["wd_tr"]), (va, s1["wd_va"])):
            d["mos_wd_sin"], d["mos_wd_cos"], d["mos_wd_shift"] = w[:, 0], w[:, 1], w[:, 2]
    rec["stage1_mos_v3"] = s1["diag"]
    tr_all["base_kwh"] = _eres_base_kwh(tf, tr_all, s1["v_hat_tr"], s1["sigma_tr"])
    va["base_kwh"] = _eres_base_kwh(tf, va, s1["v_hat_va"], s1["sigma_va"])

    tr = _filter_train_fold(tr_all, b.outage_flags, truncate=not spec.full_support)
    feats2 = cycle5_stage2_features(ctx, spec)
    _assert_feats(feats2, "stage-2")
    miss = [c for c in feats2 if c not in tr.columns or c not in va.columns]
    assert not miss, f"stage-2 features missing: {miss}"
    cap = tr["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    rec.update({"n_feats1": len(feats1), "n_feats2": len(feats2), "n_stage2": int(len(tr)),
                "n_stage2_low": int((tr["target_kwh"].to_numpy() < EVAL_MIN_RATIO * cap).sum())})
    return C3FoldData(tr_all=tr_all, tr=tr, va=va, feats2=feats2, rec=rec)


def build_c5_context(seeds: Sequence[int], smoke: bool = False, rebuild_base: bool = False,
                     rebuild_f9: bool = False) -> C5Context:
    s4 = _build_stage4_context(tuple(seeds), rebuild_base)
    f5 = load_f5_cache()
    f7, _ = load_or_build_f7_cache(False)
    f9, _ = load_or_build_f9_cache(rebuild_f9)
    n0 = len(s4.bctx.base)
    s4.bctx.base = build_cycle5_base(s4.bctx.base, "train", f5, f7, f9)
    assert len(s4.bctx.base) == n0
    use_phys, why = e012_use_physics(smoke)
    n_est = SMOKE_N_ESTIMATORS if smoke else None
    ctx = C5Context(s4=s4, use_physics=use_phys, sficr=SficrConfig(lam=LAMBDA_DEFAULT, n_estimators=n_est),
                    stage1_n_estimators=n_est, wd_info=detect_scada_wd(s4.bctx.scada_hourly))
    print(f"[c5 context] base={s4.bctx.base.shape} | +F5={len(F5_STAGE2)} +F7={len(F7_COLS)} "
          f"+F9={len(F9_COLS)} | {why} | trees={n_est or 600} | vector MOS: "
          f"{'ON ' + str(ctx.wd_info['cols']) if ctx.wd_available else 'SKIPPED - ' + ctx.wd_info['reason']}",
          flush=True)
    return ctx


def make_fp_c5(ctx: C5Context, full_support: bool, alpha_low: float, tag: str):
    folds = ctx.diag.setdefault("folds", [])
    spec = C3Spec(stage1="v2", full_support=full_support, alpha_low=alpha_low, f57=True)

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        t0 = time.perf_counter()
        fd = prepare_cycle5_fold(ctx, train_df, val_df, full_support, alpha_low)
        sd: List[Dict[str, object]] = []
        out = _finalize(_stage2_sficr(ctx, fd, spec, ctx.seeds, sd), fd.va)
        last = sd[0]["trace"][-1]
        fd.rec.update({"init_check_max_dev": max(d["init_check"]["max_abs_dev"] for d in sd),
                       "trace_seed0": sd[0]["trace"], "sec": round(time.perf_counter() - t0, 1)})
        folds.append(fd.rec)
        s1d = fd.rec["stage1_mos_v3"]
        print(f"[{tag}] fold#{len(folds)} n2={fd.rec['n_stage2']} (low {fd.rec['n_stage2_low']}) "
              f"feats {fd.rec['n_feats1']}/{fd.rec['n_feats2']} | s1 {fd.rec['stage1_cache']} "
              f"w={s1d['blend_w']} rmse={s1d['oof_rmse']} cover={s1d['q_cover_10_90']} "
              f"iqr~|r| r={s1d['corr_absr_iqr']} xgb={s1d['xgb_device']} | end pct<=6%="
              f"{last['pct_le6']:.3f} MAE/C={last['mae_over_C']:.4f} | {fd.rec['sec']}s", flush=True)
        return out

    return fit_predict


# ---------------------------------------------------------------------------
# 5. Self-tests (D030 pre-flight)
# ---------------------------------------------------------------------------

def selftest_f9_synthetic() -> Dict[str, object]:
    rng = np.random.default_rng(7)
    T = 50
    gg, lg = np.arange(1, 10), np.arange(1, 17)
    PG = {k: rng.normal(size=(T, 9)) * (500 if k == "prmsl" else 5) for k in _G}
    PL = {k: rng.normal(size=(T, 16)) * (500 if k in ("prmsl", "blh") else 5) for k in _L}
    PG["u100"][3, 0] = np.nan                                           # one missing grid value
    gf = gfs_f9_from_panels(PG, gg)
    lf = ldaps_f9_from_panels(PL, lg, gf["f9_gfs_prmsl_W_minus_E"])
    # brute force on row 3 (with NaN) and row 7
    for t in (3, 7):
        ws = [math.hypot(PG["u100"][t, i - 1], PG["v100"][t, i - 1]) for i in range(1, 10)]
        zw = np.nanmean([ws[i - 1] for i in GFS_ZONES["W"]])
        ze = np.nanmean([ws[i - 1] for i in GFS_ZONES["E"]])
        assert np.isclose(gf["f9_gfs_ws100_W_minus_E"][t], zw - ze), "ws100 zone math"
        pw = np.mean([PG["prmsl"][t, i - 1] for i in GFS_ZONES["W"]])
        pe = np.mean([PG["prmsl"][t, i - 1] for i in GFS_ZONES["E"]])
        pn = np.mean([PG["prmsl"][t, i - 1] for i in GFS_ZONES["N"]])
        ps = np.mean([PG["prmsl"][t, i - 1] for i in GFS_ZONES["S"]])
        assert np.isclose(gf["f9_gfs_prmsl_grad"][t], math.hypot(pw - pe, pn - ps))
        t2 = lambda z: np.mean([PG["t2"][t, i - 1] for i in GFS_ZONES[z]])      # noqa: E731
        rh = lambda z: np.mean([PG["rh2"][t, i - 1] for i in GFS_ZONES[z]])     # noqa: E731
        assert np.isclose(gf["f9_gfs_foehn_idx"][t], (t2("E") - t2("W")) * (rh("W") - rh("E")) / 100.0)
        ws50 = [0.5 * (math.hypot(PL["mumax"][t, i - 1], PL["mvmax"][t, i - 1])
                       + math.hypot(PL["mumin"][t, i - 1], PL["mvmin"][t, i - 1])) for i in range(1, 17)]
        z = {k: np.mean([ws50[i - 1] for i in LDAPS_ZONES[k]]) for k in "WCE"}
        assert np.isclose(lf["f9_ldaps_ws50_C_over_WE"][t], z["C"] / max(0.5 * (z["W"] + z["E"]), RATIO_FLOOR))
        uc = np.mean([PL["u10"][t, i - 1] for i in LDAPS_ZONES["C"]])
        assert np.isclose(lf["f9_cross_ridge_u_x_dp"][t], uc * (pw - pe) / 100.0)
    # vector-first: zone mean of speeds != speed of zone-mean vector
    vec_first = np.hypot(_zone(PG["u100"], gg, GFS_ZONES["W"]), _zone(PG["v100"], gg, GFS_ZONES["W"]))
    assert not np.allclose(gf["f9_gfs_ws100_W"], vec_first), "ws100 must be per-grid speed then zone mean"
    # hour locality: perturbing hour 10 changes only row 10
    PG2 = {k: v.copy() for k, v in PG.items()}
    PL2 = {k: v.copy() for k, v in PL.items()}
    for P in (PG2, PL2):
        for v in P.values():
            v[10] += 3.0
    gf2 = gfs_f9_from_panels(PG2, gg)
    lf2 = ldaps_f9_from_panels(PL2, lg, gf2["f9_gfs_prmsl_W_minus_E"])
    keep = np.arange(T) != 10
    for a, b in ((gf, gf2), (lf, lf2)):
        for c in a:
            assert np.allclose(a[c][keep], b[c][keep], equal_nan=True), f"F9 LEAK: {c} not hour-local"
    print(f"[selftest F9] zone math brute-force (NaN-robust), per-grid speed before zone mean, "
          f"hour-locality perturbation ({len(F9_COLS)} cols)  PASS", flush=True)
    return {"f9_synthetic": "PASS"}


def selftest_f9_cache(cache: pd.DataFrame, meta: Dict[str, object]) -> Dict[str, object]:
    assert set(cache.columns) == F9_CACHE_COLS_WHITELIST, "F9 cache columns != whitelist"
    _assert_forecast_only_cols(list(cache.columns), "F9 cache")
    leak_tokens = ("label", "scada", "target", "power", "kwh", "kpx", "capacity", "outage")
    bad = [c for c in cache.columns if any(t in c.lower() for t in leak_tokens)]
    assert not bad, f"F9 cache leak-like columns {bad}"
    t = _ns(cache["forecast_kst_dtm"])
    assert not pd.Series(t).duplicated().any() and np.all(np.diff(t.astype(np.int64)) > 0)
    assert (_ns(cache[ISSUE_COL]) == _ns(issue_dtm_from_forecast(cache["forecast_kst_dtm"]))).all()
    exp = np.where(pd.DatetimeIndex(t) <= TRAIN_END, "train", "test")
    assert (cache["split"].to_numpy() == exp).all(), "F9 split != TRAIN_END split"
    # 100 % key matching against the F5 key panel (train & test, built from the base keys)
    f5 = load_f5_cache()
    match: Dict[str, object] = {}
    for sp in ("train", "test"):
        keys = f5.loc[f5["split"] == sp, ["forecast_kst_dtm", "group_id"]].copy()
        a = attach_f9(keys, sp, cache)
        nn = float(a[F9_COLS].notna().all(axis=1).mean())
        match[sp] = {"rows": int(len(a)), "matched": 1.0, "all_f9_finite_frac": round(nn, 5)}
        assert len(a) > 0
    test_long = ARTIFACTS_DIR / "test_long.parquet"
    if test_long.exists():
        tl = pd.read_parquet(test_long, columns=["forecast_kst_dtm", "group_id"])
        attach_f9(tl, "test", cache)
        match["test_long"] = {"rows": int(len(tl)), "matched": 1.0}
    _expect_assert(lambda: attach_f9(f5.loc[f5["split"] == "test", ["forecast_kst_dtm", "group_id"]],
                                     "train", cache), "test keys must not match train cache rows")
    nanf = meta.get("nan_frac", {})
    worst = max(nanf.values()) if nanf else 0.0
    assert worst < 0.05, f"F9 NaN fraction too high: {worst}"
    print(f"[selftest F9 cache] whitelist / forecast-only / issue / split OK, key match {match}, "
          f"max NaN frac {worst:.4f}  PASS", flush=True)
    return {"f9_cache_match": match, "f9_max_nan_frac": worst}


def _expect_assert(fn, msg: str) -> None:
    try:
        fn()
    except AssertionError:
        return
    raise RuntimeError(f"guard did not fire: {msg}")


def selftest_xgb_quantile() -> Dict[str, object]:
    rng = np.random.default_rng(13)
    n = 6000
    X = pd.DataFrame(rng.normal(size=(n, 10)), columns=[f"x{i}" for i in range(10)])
    X["turbine_type"] = (rng.uniform(size=n) < 0.3).astype(np.int8)
    X.iloc[::19, 2] = np.nan
    scale = 0.5 + 1.5 * (X["x1"].to_numpy() > 0)                       # heteroscedastic
    y = 8.0 + 2.0 * X["x0"].to_numpy() + rng.normal(0, 1, n) * scale
    state: Dict[str, object] = {"device": "cuda"}
    t0 = time.perf_counter()
    (q,) = _xgb_quantile_fit_predict(X.iloc[:4500], y[:4500], (X.iloc[4500:],), 42, state, n_estimators=200)
    yt, st = y[4500:], scale[4500:]
    assert q.shape == (1500, 3) and np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
    cover = float(np.mean((yt >= q[:, 0]) & (yt <= q[:, 2])))
    iqr = q[:, 2] - q[:, 0]
    ratio = float(iqr[st > 1].mean() / iqr[st < 1].mean())
    assert 0.6 <= cover <= 0.95, f"quantile coverage {cover:.3f}"
    assert ratio > 1.5, f"IQR does not track heteroscedasticity ({ratio:.2f})"
    print(f"[selftest XGB-Q] 3-quantile MOS device={state['device']} (fallback={state.get('fallback_error')}) "
          f"cover10-90={cover:.3f} iqr_hi/lo={ratio:.2f} in {time.perf_counter() - t0:.1f}s  PASS", flush=True)
    return {"xgbq_device": state["device"], "xgbq_fallback_error": state.get("fallback_error"),
            "xgbq_cover": round(cover, 4), "xgbq_iqr_ratio": round(ratio, 3)}


def run_selftest(rebuild_f9: bool = False) -> Dict[str, object]:
    t0 = time.perf_counter()
    out: Dict[str, object] = {}
    out.update(selftest_f9_synthetic())
    cache, meta = load_or_build_f9_cache(rebuild_f9)
    out.update(selftest_f9_cache(cache, meta))
    out.update(selftest_xgb_quantile())
    sc = pd.read_parquet(ARTIFACTS_DIR / "scada_hourly_wind.parquet")
    wd = detect_scada_wd(sc.head(1))
    out["wd_info"] = wd
    print(f"[selftest] vector MOS: {'available ' + str(wd['cols']) if wd['available'] else wd['reason']}",
          flush=True)
    print(f"[selftest] ALL PASS in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# 6. Checkpoint / reporting / driver
# ---------------------------------------------------------------------------

def _save_result(key: str, rec: Dict[str, object], meta: Dict[str, object]) -> None:
    """Atomic merge-write: re-read the shared Cycle 5 JSON right before replacing it."""
    _ensure_dirs()
    data = _load_json(RESULT_JSON_PATH)
    data["experiments"][key] = rec
    data["meta"].setdefault("E032", {}).update(meta)
    _atomic_json(RESULT_JSON_PATH, data)


def _score(r, gate, view=CLEAN) -> float:
    return float(r[gate][view]["overall"]["score"])


def _print_table(keys: Sequence[str]) -> None:
    ref = _load_json(CYCLE3_JSON_PATH)["experiments"].get(REF_KEY)
    exps = _load_json(RESULT_JSON_PATH)["experiments"]
    rows = ({f"{REF_KEY}(ref)": ref} if ref else {}) | {k: exps[k] for k in keys if k in exps}
    ra = _score(ref, "gate_a") if ref else None
    rb = _score(ref, "gate_b") if ref else None
    print("\n" + "=" * 140)
    print(f"E032 SUMMARY (Clean = {CLEAN}; d vs {REF_KEY}; Cycle 4 E031 ref A {E031_REF['gate_a']} / "
          f"B {E031_REF['gate_b']})")
    print("=" * 140)
    hdr = f"{'Experiment':30s} | A Full  | A Clean | dA Cln  | B Full  | B Clean | dB Cln  | G1/G2/G3 A-Clean"
    print(hdr)
    print("-" * len(hdr))
    for k, r in rows.items():
        a, bb = _score(r, "gate_a"), _score(r, "gate_b")
        da = f"{a - ra:+.4f}" if ra is not None else "   -   "
        db = f"{bb - rb:+.4f}" if rb is not None else "   -   "
        gs = " / ".join(f"{float(r['gate_a'][CLEAN]['per_group'][g]['score']):.4f}" for g in TARGET_COLS)
        print(f"{k:30s} | {_score(r, 'gate_a', 'full'):.4f}  | {a:.4f}  | {da} | "
              f"{_score(r, 'gate_b', 'full'):.4f}  | {bb:.4f}  | {db} | {gs}")


EXP_KEY = "E032_ridge_mos_lgb"
EXP_DESC = "E023 (Full-Support SFICR a=.25, lam=.5) + F9 ridge-crossing NWP + MOS-v3 (quantile/vector, iqr sigma)"


def run_cycle5_ridge_mos(seeds: Sequence[int] = DEFAULT_SEEDS, force: bool = False, smoke: bool = False,
                         selftest: bool = False, alpha_low: float = ALPHA_LOW_DEFAULT,
                         rebuild_base: bool = False, rebuild_f9: bool = False) -> Dict[str, object]:
    _ensure_dirs()
    if selftest:
        return {"selftest": run_selftest(rebuild_f9)}
    key = EXP_KEY if abs(alpha_low - ALPHA_LOW_DEFAULT) < 1e-12 else \
        f"{EXP_KEY}_a{int(round(alpha_low * 100)):03d}"
    if smoke:
        run_selftest(rebuild_f9)
        seeds = tuple(seeds)[:1]
        ctx = build_c5_context(seeds, True, rebuild_base, False)
        t0 = time.perf_counter()
        res = run_gate_a_only(ctx.s4.bctx.base, ctx.s4.bctx.outage_flags,
                              make_fp_c5(ctx, True, alpha_low, key),
                              f"{key} [SMOKE {SMOKE_N_ESTIMATORS} trees, seed {seeds[0]}]: {EXP_DESC}")
        print(f"[SMOKE done] {key} in {time.perf_counter() - t0:.1f}s | Gate A Clean = "
              f"{res[CLEAN]['overall']['score']:.4f} (checkpoint untouched)", flush=True)
        return {"smoke": True, "key": key, "xgb_state": ctx.xgb_state, "wd_info": ctx.wd_info}

    from src.validate import run_dual_gate_experiment
    done = _load_json(RESULT_JSON_PATH)["experiments"]
    if key in done and not force:
        print(f"[skip] {key} already in {RESULT_JSON_PATH.name} (use --force)", flush=True)
    else:
        ctx = build_c5_context(seeds, False, rebuild_base, rebuild_f9)
        ctx.diag.clear()
        print(f"\n[start] {key}: {EXP_DESC} | seeds={list(ctx.seeds)}", flush=True)
        t0 = time.perf_counter()
        res = run_dual_gate_experiment(ctx.s4.bctx.base, ctx.s4.bctx.outage_flags,
                                       make_fp_c5(ctx, True, alpha_low, key), f"{key}: {EXP_DESC}")
        el = time.perf_counter() - t0
        hold, cv = OOFS_DIR / f"oof_{key}_holdout.parquet", OOFS_DIR / f"oof_{key}_cv.parquet"
        for df_, p in ((res["holdout_pred"], hold), (res["cv_oof"], cv)):
            tmp = p.with_suffix(f".parquet.{os.getpid()}.tmp")
            df_.to_parquet(tmp, index=False)
            tmp.replace(p)
        folds = ctx.diag.get("folds", [])
        rec = {
            "gate_a": res["gate_a"], "gate_b": res["gate_b"],
            "run_info": {
                "desc": EXP_DESC, "reference": REF_KEY, "alpha_low": alpha_low,
                "use_physics": ctx.use_physics, "seeds": list(ctx.seeds), "stage1_seed": ctx.seeds[0],
                "objective": {"lam": ctx.sficr.lam, "hess": "gauss_newton", "full_support": True,
                              "s_schedule": list(S_SCHEDULE), "n_estimators": ctx.sficr.n_estimators or 600},
                "f9_cols": F9_COLS, "mos_v3_cols": MOS_V3_EXTRA_COLS
                + (MOS_WD_COLS if ctx.wd_available else []),
                "f9_cache_version": F9_CACHE_VERSION, "wd_info": ctx.wd_info,
                "xgb_state": dict(ctx.xgb_state),
                "c3d3_bias_gate_a": c3d3_bias_table(res["holdout_pred"], ctx.s4.bctx.outage_flags),
                "c3d3_bias_gate_b": c3d3_bias_table(res["cv_oof"], ctx.s4.bctx.outage_flags),
                "folds": [{k: v for k, v in f.items() if k != "trace_seed0"} | {
                    "trace_end": f["trace_seed0"][-1]} for f in folds],
                "oof_paths": [str(hold), str(cv)],
                "elapsed_sec": round(el, 1), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        }
        _save_result(key, rec, {"module": "src/cycle5_ridge_mos.py", "spec": "cycle5_design_spec.md §2 E032",
                                "preprocessing": ["D024", "D025", "D026", "D029"]})
        print(f"[done] {key} in {el:.1f}s | A Clean {_score(res, 'gate_a'):.4f} | B Clean "
              f"{_score(res, 'gate_b'):.4f} | saved", flush=True)
    _print_table([key])
    return {"key": key}


def _split_list(vals: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not vals:
        return None
    return [x.strip() for v in vals for x in str(v).split(",") if x.strip()]


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cycle 5 E032 (F9 ridge NWP + MOS-v3 hub wind)")
    p.add_argument("--seeds", nargs="+", default=[",".join(map(str, DEFAULT_SEEDS))])
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke", action="store_true", help="selftest + Gate A, seed 42, 200 trees")
    p.add_argument("--selftest", action="store_true", help="F9 cache / leak / XGB-Q CUDA guards, then exit")
    p.add_argument("--alpha-low", type=float, default=ALPHA_LOW_DEFAULT)
    p.add_argument("--rebuild-base", action="store_true")
    p.add_argument("--rebuild-f9-cache", action="store_true")
    a = p.parse_args(argv)
    a.seeds = [int(s) for s in _split_list(a.seeds)]
    if a.alpha_low < 0:
        p.error("--alpha-low must be >= 0")
    return a


if __name__ == "__main__":
    _a = _parse_args()
    run_cycle5_ridge_mos(seeds=_a.seeds, force=_a.force, smoke=_a.smoke, selftest=_a.selftest,
                         alpha_low=_a.alpha_low, rebuild_base=_a.rebuild_base, rebuild_f9=_a.rebuild_f9_cache)
