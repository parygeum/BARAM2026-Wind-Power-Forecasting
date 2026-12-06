"""Cycle 2 / E017: spatial-field features F5, icing accumulation F8, UNISON high-wind stop
correction (E017c) on top of the E014 pipeline (stage4_experiments).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference (single-model): E014_eres_f346 (artifacts/stage4_experiments.json)
                           Gate A Clean 0.6496 / Gate B Clean 0.6417 (Clean = excl_partial_outage)

 [0] Forecast panel cache  runs/cycle2/metrics/f5_f8_cache.parquet (+ _meta.json)
       reads ONLY train/ldaps_train.csv, test/ldaps_test.csv, train/gfs_train.csv,
       test/gfs_test.csv with an explicit forecast-column whitelist (asserted: no label / SCADA
       file or column is ever opened). Rows = (forecast_kst_dtm, group_id, split=train|test).
       Guard: data_available_kst_dtm == issue_dtm_from_forecast(forecast_kst_dtm) for every row
              (D-1 13:00 KST, lead 12..35 h, D004), identical across grids.
     F5 stateless (per hour, per group):
       f5_ws_upstream     mean |V10_j| over LDAPS grids j whose bearing from the group centroid
                          is within +-45 deg of the near-grid 10 m 'from' direction
                          (empty -> +-67.5 deg -> near-grid speed). |V| per grid FIRST, then mean.
       f5_upstream_ratio  f5_ws_upstream / max(ldaps near ws10, 1 m/s)
       f5_vg_speed/sin/cos, f5_ageo_angle
                          GFS 9-grid prmsl least-squares plane p = a + b x + c y (local
                          equirectangular metres, pinv(X) computed once, all hours vectorised),
                          f = 2 Omega sin(phi_bar), rho = LDAPS near-grid density (D014),
                          u_g = -c/(rho f), v_g = b/(rho f); ageo = wrap(dir_g - dir_10m_near).
                          LDAPS 16-grid variant kept only as a diagnostic (--selftest compares
                          corr(|Vg|, GFS 850 hPa near ws) of both sources).
       f5_ws10_idw        info.xlsx 17 turbine coords -> 4 nearest LDAPS grids, w = d^-2
                          (haversine), v_k = sum w |V_j| (NaN-renormalised), group mean over turbines
       f5raw_ws10_gNN     16 grid speeds (PCA input helper; NEVER a model feature)
     F8 icing (LDAPS group near grid, continuous train(2022..2024)+test(2025) hourly axis):
       I = 1[T2 <= 274.15 K] * 1[RH2 >= 90 %] (RH raw, D027), D = I * max(0, 274.15 - T2),
       Z = 1[T2 <= 273.15] * (avg_lsprate*3600 + snol increment)  (snol mode auto-detected:
           accumulated -> within-run positive diff, else rate*3600)
       f8_ice_h24 / f8_ice_h48 = sum I over [t-23h, t] / [t-47h, t], f8_ice_dh24 = sum D (24 h),
       f8_frz_precip24 = sum Z (24 h), f8_h_since_ice = hours since last I=1 (cap 72, NaN when
       unknown after a gap). Window NaN unless every hour in it exists (1 h continuity guard).
       Availability (D004): every lag value comes from a run with issue <= current issue
       (issue monotone along time asserted + rolling-max check). Test Jan-1 windows are filled
       from 2024-12 TRAIN FORECAST rows (forecast columns only).
 [1] Context  stage4._build_stage4_context (E012 base + F1/F2 + issue_dtm + F4 + F6)
              + LEFT merge of cache[split == train] on (forecast_kst_dtm, group_id), 1:1 asserted.
 [2] Harness  validate.run_dual_gate_experiment (Gate A 2024 holdout + Gate B purged 12-fold).
 [3] Fold pipeline = E014 _eres_prepare + ONE change per experiment (D009):
       FoldPhysicsTransformer.fit(train) -> F3.fit(train)
       [F5] FoldF5PCATransformer.fit(train_df unique hours ONLY) -> f5_pc1..3 (z-score, eigh,
            loading-sum > 0 sign fix); assert_disjoint(val). f5_ws10_idw_hub = f5_ws10_idw *
            fold ws_scale_g (stage-2 only, like F3).
       nested_stage1_wind (D022) with E014 stage-1 features (+F5 stateless+PCA / +F8)
       base_kwh = smoothed PC_g(v_hat, sigma)
       [E017c] G3 only: PC*_g(v) = PC_g(v) * (1 - p_stop(v)); p_stop = logistic(site-median
            10-min wind ws_ref) on [14, 26) m/s fit on UNISON 10-min SCADA whose hour label
            ceil(kst_dtm) is in train_df G3 hours ONLY, I026 / I027 / maintenance turbine-days
            (computed on that train subset) excluded; assert_disjoint(val). Below 14 m/s p is
            tapered linearly to 0 at 10 m/s. VESTAS G1/G2 unchanged (C2-D3: VESTAS high-wind stop
            negligible). Gauss-Hermite 7 quadrature identical to features.smooth_power_curve.
       stage-2: LGBM L1, init_score=base_kwh, E014 hyper-parameters, w_g, D024/D025 + D028.
 [4] Experiments
       E017a   = E014 + F5            E017b   = E014 + F8           E017c = E014 + p_stop (G3)
       E017ab  = E014 + F5 + F8       E017abc = E014 + F5 + F8 + p_stop
 [5] Checkpoint runs/cycle2/metrics/cycle2_experiments.json (atomic .tmp -> replace, finished
     keys skipped unless --force; other modules' keys preserved)
     OOF runs/cycle2/oofs/oof_{key}_{holdout,cv}.parquet ; summary runs/cycle2/reports/
 [6] --selftest  F5/F8 leak + continuity + plane-fit + PCA guard + p_stop guard checks, LDAPS vs
                 GFS geostrophic correlation, then exit.
     --smoke     selftest + Gate A only, first seed, E017a/E017b/E017c (checkpoint untouched).

 Leakage boundary summary
   - F5/F8 stateless columns are built from forecast CSVs only (column whitelist asserted).
   - Fold-fit objects (PCA, ws_scale_g, PC_g, F3, p_stop) see train_df timestamps only and call
     assert_disjoint(val_df). SCADA enters only fold statistics / the stage-1 TARGET (D008/D022).
   - Note (E017c): high-wind stop hours are partial-outage hours, which the Clean view and the
     stage-2 training rows exclude (D024/D025) -> the expected effect is mainly in the Full view.

 Applied decisions: D001 D002 D004 D008 D009 D014 D018 D019 D020 D022 D024 D025 D026 D027 D028
                    D029 D030

 Run:
   python -m src.cycle2_features --selftest
   python -m src.cycle2_features --smoke
   python -m src.cycle2_features --only E017a,E017b,E017c,E017ab,E017abc --seeds 42,2024,2026
   python -m src.cycle2_features --only E017c --force
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CAPACITY_KWH,
    GFS_TEST_PATH,
    GFS_TRAIN_PATH,
    INFO_XLSX_PATH,
    LDAPS_TEST_PATH,
    LDAPS_TRAIN_PATH,
    ROOT_DIR,
    TARGET_COLS,
)
from src.features import (
    FORECAST_PHYSICS_COLS,
    R_DRY_AIR,
    FoldPhysicsTransformer,
    PowerCurve,
    _GH_NODES,
    _GH_WEIGHTS,
    feature_list,
    smooth_power_curve,
)
from src.stage3_batch2 import (
    CLEAN,
    STAGE2_ERES_COLS,
    _assert_fold_guards,
    _eres_base_kwh,
    _finalize,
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
    _met_dir_deg,
    _stage2_predict,
    e012_use_physics,
    issue_dtm_from_forecast,
)
from src.validate import run_dual_gate_experiment

# ---------------------------------------------------------------------------
# 0. Paths / constants
# ---------------------------------------------------------------------------

CYCLE2_DIR = ROOT_DIR / "runs" / "cycle2"
METRICS_DIR = CYCLE2_DIR / "metrics"
OOFS_DIR = CYCLE2_DIR / "oofs"
REPORTS_DIR = CYCLE2_DIR / "reports"
RESULT_JSON_PATH = METRICS_DIR / "cycle2_experiments.json"
CACHE_PATH = METRICS_DIR / "f5_f8_cache.parquet"
CACHE_META_PATH = METRICS_DIR / "f5_f8_cache_meta.json"
SUMMARY_MD_PATH = REPORTS_DIR / "cycle2_e017_summary.md"
DIAG_JSON_PATH = METRICS_DIR / "cycle2_diagnostics.json"
STAGE4_JSON_PATH = ARTIFACTS_DIR / "stage4_experiments.json"
GRID_MAP_PATH = ARTIFACTS_DIR / "grid_mapping.json"

CACHE_VERSION = "c2f-v1"
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)
ALL_EXP_KEYS: Tuple[str, ...] = ("E017a", "E017b", "E017c", "E017ab", "E017abc")
SMOKE_KEYS: Tuple[str, ...] = ("E017a", "E017b", "E017c")
REF_KEY = "E014_eres_f346"
TRAIN_END = pd.Timestamp("2025-01-01 00:00:00")      # last train label hour
G3 = "kpx_group_3"

_FORBIDDEN = {"target_kwh", "capacity_factor"}
_FORBIDDEN_TOKENS = ("label", "scada", "target", "power_kw", "kpx_group")

# --- raw forecast whitelist (forecast-only, asserted) ---
_META = ["forecast_kst_dtm", "data_available_kst_dtm", "grid_id", "latitude", "longitude"]
_L_U10, _L_V10 = "heightAboveGround_10_10u", "heightAboveGround_10_10v"
_L_T2, _L_RH2, _L_Q2 = "heightAboveGround_2_t", "heightAboveGround_2_r", "heightAboveGround_2_q"
_L_SP, _L_PRMSL = "surface_0_sp", "meanSea_0_prmsl"
_L_LSP, _L_SNOL = "surface_0_avg_lsprate", "surface_0_snol"
LDAPS_USECOLS = _META + [_L_U10, _L_V10, _L_T2, _L_RH2, _L_Q2, _L_SP, _L_PRMSL, _L_LSP, _L_SNOL]
_G_PRMSL, _G_U850, _G_V850 = "meanSea_0_prmsl", "isobaricInhPa_850_u", "isobaricInhPa_850_v"
GFS_USECOLS = _META + [_G_PRMSL, _G_U850, _G_V850]
FORECAST_FILES = {LDAPS_TRAIN_PATH, LDAPS_TEST_PATH, GFS_TRAIN_PATH, GFS_TEST_PATH}

# --- F5 ---
OMEGA = 7.2921e-5
R_EARTH = 6371000.0
UP_HALF1, UP_HALF2 = 45.0, 67.5
RATIO_MIN_WS = 1.0
IDW_K = 4
N_LDAPS_GRIDS, N_GFS_GRIDS, N_TURBINES = 16, 9, 17
F5_RAW_WS = [f"f5raw_ws10_g{j:02d}" for j in range(1, N_LDAPS_GRIDS + 1)]
F5_STATELESS = ["f5_ws_upstream", "f5_upstream_ratio", "f5_vg_speed", "f5_vg_sin", "f5_vg_cos",
                "f5_ageo_angle", "f5_ws10_idw"]
F5_PCA = ["f5_pc1", "f5_pc2", "f5_pc3"]
F5_HUB = ["f5_ws10_idw_hub"]
F5_STAGE1 = F5_STATELESS + F5_PCA                 # forecast-only (PCA unsupervised, fold-fit)
F5_STAGE2 = F5_STATELESS + F5_PCA + F5_HUB        # idw_hub uses SCADA-fold ws_scale_g
_DIAG_COLS = ["diag_vg_ldaps_speed", "diag_gfs_ws850_near", "diag_ldaps_ws10_near"]

# --- F8 ---
ICE_T_K, FRZ_T_K, ICE_RH = 274.15, 273.15, 90.0
H_SINCE_CAP = 72.0
F8_COLS = ["f8_ice_h24", "f8_ice_h48", "f8_ice_dh24", "f8_frz_precip24", "f8_h_since_ice"]

# --- E017c ---
PSTOP_FIT_LO, PSTOP_FIT_HI = 14.0, 26.0
PSTOP_TAPER_LO = 10.0
PSTOP_MAX = 0.95
PSTOP_MIN_ROWS = 300

FitPredictFn = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def _ensure_dirs() -> None:
    for d in (METRICS_DIR, OOFS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _assert_forecast_only_cols(cols: Sequence[str], what: str) -> None:
    bad = [c for c in cols if c in _FORBIDDEN or any(t in c.lower() for t in _FORBIDDEN_TOKENS)]
    assert not bad, f"{what}: forbidden (label/SCADA) columns {bad}"


# ---------------------------------------------------------------------------
# 1. Raw forecast loading (forecast-only whitelist)
# ---------------------------------------------------------------------------

def _read_forecast_csv(path, usecols: Sequence[str]) -> pd.DataFrame:
    assert path in FORECAST_FILES, f"LEAK GUARD: {path} is not a forecast file"
    _assert_forecast_only_cols(usecols, str(path))
    df = pd.read_csv(path, usecols=list(usecols), encoding="utf-8-sig")
    assert set(df.columns) == set(usecols)
    df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
    df["data_available_kst_dtm"] = pd.to_datetime(df["data_available_kst_dtm"])
    return df


def _load_source(paths: Sequence, usecols: Sequence[str], n_grids: int, tag: str):
    parts = []
    for split, p in zip(("train", "test"), paths):
        d = _read_forecast_csv(p, usecols)
        d["split"] = split
        parts.append(d)
    raw = pd.concat(parts, ignore_index=True)
    dup = raw.duplicated(["forecast_kst_dtm", "grid_id"]).sum()
    assert dup == 0, f"{tag}: {dup} duplicated (forecast, grid) rows across train/test"
    st = raw.groupby("forecast_kst_dtm")["split"].nunique()
    assert (st == 1).all(), f"{tag}: a forecast hour appears in both train and test"
    coords = raw.groupby("grid_id")[["latitude", "longitude"]].agg(["min", "max"])
    for c in ("latitude", "longitude"):
        assert np.allclose(coords[(c, "min")], coords[(c, "max")], atol=1e-6), f"{tag}: {c} not constant"
    grids = np.sort(raw["grid_id"].unique())
    assert len(grids) == n_grids, f"{tag}: expected {n_grids} grids, got {len(grids)}"
    lat = coords.loc[grids, ("latitude", "min")].to_numpy(dtype=np.float64)
    lon = coords.loc[grids, ("longitude", "min")].to_numpy(dtype=np.float64)
    # issue guard (D004): identical across grids and == D-1 13:00 KST
    iss = raw.groupby("forecast_kst_dtm")["data_available_kst_dtm"].agg(["min", "max"])
    assert (iss["min"] == iss["max"]).all(), f"{tag}: data_available differs across grids"
    exp = issue_dtm_from_forecast(pd.Series(iss.index))
    n_bad = int((exp.to_numpy() != iss["min"].to_numpy()).sum())
    assert n_bad == 0, f"{tag}: data_available != D-1 13:00 KST on {n_bad} hours"
    return raw, grids, lat, lon


def _pivot(raw: pd.DataFrame, col: str, times: pd.DatetimeIndex, grids: np.ndarray) -> np.ndarray:
    p = raw.pivot(index="forecast_kst_dtm", columns="grid_id", values=col)
    return p.reindex(index=times, columns=grids).to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. F5 / F8 building blocks (pure numpy, unit-testable)
# ---------------------------------------------------------------------------

def _haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R_EARTH * np.arcsin(np.sqrt(a))


def _bearing_deg(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Initial bearing from point 1 to points 2, deg clockwise from north in [0, 360)."""
    p1, p2 = math.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = math.cos(p1) * np.sin(p2) - math.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.mod(np.degrees(np.arctan2(x, y)), 360.0)


def _wrap180(a: np.ndarray) -> np.ndarray:
    return np.mod(np.asarray(a) + 180.0, 360.0) - 180.0


def upstream_speed(ws: np.ndarray, beta: np.ndarray, theta: np.ndarray,
                   v_near: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """ws (T, n) per-grid speeds (magnitude first), beta (n,) bearings, theta (T,) 'from' dir."""
    diff = np.abs(_wrap180(beta[None, :] - theta[:, None]))          # NaN theta -> NaN -> False
    fin = np.isfinite(ws)

    def mmean(mask):
        m = mask & fin
        cnt = m.sum(1)
        return np.where(cnt > 0, np.where(m, ws, 0.0).sum(1) / np.maximum(cnt, 1), np.nan), cnt

    m45, c45 = mmean(diff <= UP_HALF1)
    m67, c67 = mmean(diff <= UP_HALF2)
    out = np.where(c45 > 0, m45, np.where(c67 > 0, m67, v_near))
    info = {"n_45": int((c45 > 0).sum()), "n_67": int(((c45 == 0) & (c67 > 0)).sum()),
            "n_near_fallback": int(((c45 == 0) & (c67 == 0)).sum())}
    return out, info


def plane_geostrophic(P: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                      rho: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Least-squares plane p = a + b x + c y per hour; u_g = -c/(rho f), v_g = b/(rho f)."""
    phi = math.radians(float(np.mean(lat)))
    lam = math.radians(float(np.mean(lon)))
    x = R_EARTH * math.cos(phi) * (np.radians(lon) - lam)
    y = R_EARTH * (np.radians(lat) - phi)
    X = np.column_stack([np.ones_like(x), x, y])
    assert np.linalg.matrix_rank(X) == 3, "degenerate grid geometry for plane fit"
    coef = P @ np.linalg.pinv(X).T                                     # (T, 3): a, b, c
    f = 2.0 * OMEGA * math.sin(phi)
    ug = -coef[:, 2] / (rho * f)
    vg = coef[:, 1] / (rho * f)
    return ug, vg, f


def idw_weights(t_lat: np.ndarray, t_lon: np.ndarray, g_lat: np.ndarray, g_lon: np.ndarray,
                k: int = IDW_K) -> np.ndarray:
    """(n_turbines, n_grids) inverse-square-distance weights over the k nearest grids."""
    W = np.zeros((len(t_lat), len(g_lat)))
    for i, (a, b) in enumerate(zip(t_lat, t_lon)):
        d = _haversine_m(a, b, g_lat, g_lon)
        nn = np.argsort(d)[:k]
        w = 1.0 / np.maximum(d[nn], 1.0) ** 2
        W[i, nn] = w / w.sum()
    return W


def idw_speed(ws: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(T, n_turbines) NaN-renormalised IDW of per-grid speeds."""
    fin = np.isfinite(ws).astype(np.float64)
    num = np.nan_to_num(ws) @ W.T
    den = fin @ W.T
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _contiguous(tns: np.ndarray, w: int) -> np.ndarray:
    """ok[i] = rows i-w+1..i span exactly (w-1) hours (sorted unique hourly axis)."""
    ok = np.zeros(len(tns), dtype=bool)
    if len(tns) >= w:
        ok[w - 1:] = (tns[w - 1:] - tns[: len(tns) - w + 1]) == (w - 1) * 3_600_000_000_000
    return ok


def _rolling_sum(x: np.ndarray, tns: np.ndarray, w: int) -> np.ndarray:
    s = pd.Series(x).rolling(w, min_periods=w).sum().to_numpy()      # any NaN -> NaN
    return np.where(_contiguous(tns, w), s, np.nan)


def _hours_since(ind: np.ndarray, tns: np.ndarray, cap: float = H_SINCE_CAP) -> np.ndarray:
    out = np.full(len(ind), np.nan)
    h, run = np.nan, 0           # h: hours since last ice (NaN = unknown), run: contiguous length
    for i in range(len(ind)):
        if i == 0 or tns[i] - tns[i - 1] != 3_600_000_000_000:
            h, run = np.nan, 0   # gap -> history unknown
        run += 1
        if not np.isfinite(ind[i]):
            h = np.nan
        elif ind[i] > 0:
            h = 0.0
        elif np.isfinite(h):
            h = min(h + 1.0, cap)
        elif run >= cap + 1:
            h = cap              # >= cap contiguous ice-free hours observed
        out[i] = h
    return out


def snol_increment(snol: np.ndarray, iss_ns: np.ndarray, tns: np.ndarray) -> Tuple[np.ndarray, str]:
    """snol (T, n) -> hourly increment. Accumulated (within-run non-decreasing) -> positive
    within-run diff (first hour of a run -> 0); otherwise treated as a rate -> max(x,0)*3600."""
    same = np.zeros(len(tns), dtype=bool)
    same[1:] = (iss_ns[1:] == iss_ns[:-1]) & (np.diff(tns) == 3_600_000_000_000)
    d = np.full_like(snol, np.nan)
    d[1:] = snol[1:] - snol[:-1]
    dv = d[same][np.isfinite(d[same])]
    frac_neg = float(np.mean(dv < -1e-9)) if dv.size else 1.0
    frac_pos = float(np.mean(dv > 1e-9)) if dv.size else 0.0
    if frac_neg < 0.01 and frac_pos > 0.0:
        inc = np.where(same[:, None], np.clip(np.nan_to_num(d), 0.0, None), 0.0)
        return np.where(np.isfinite(snol), inc, np.nan), f"accumulated(neg={frac_neg:.4f},pos={frac_pos:.4f})"
    return np.clip(snol, 0.0, None) * 3600.0, f"rate(neg={frac_neg:.4f},pos={frac_pos:.4f})"


def f8_features(t2: np.ndarray, rh: np.ndarray, lsp: np.ndarray, snol_inc: np.ndarray,
                tns: np.ndarray, iss_ns: np.ndarray) -> Dict[str, np.ndarray]:
    """1-D arrays on a sorted unique hourly axis (may contain gaps)."""
    assert np.all(np.diff(tns) > 0), "F8: time axis must be strictly increasing"
    # D004: issue monotone along time -> every lag in a window has issue <= current issue
    assert np.all(np.diff(iss_ns) >= 0), "F8 LEAK: issue time decreases along forecast time"
    for w in (24, 48):
        rmax = pd.Series(iss_ns.astype(np.float64)).rolling(w, min_periods=1).max().to_numpy()
        assert np.all(rmax <= iss_ns.astype(np.float64)), "F8 LEAK: window uses a later issue"
    fin = np.isfinite(t2) & np.isfinite(rh)
    ind = np.where(fin, ((t2 <= ICE_T_K) & (rh >= ICE_RH)).astype(np.float64), np.nan)
    dose = ind * np.clip(ICE_T_K - t2, 0.0, None)
    frz = np.where(np.isfinite(t2), (t2 <= FRZ_T_K).astype(np.float64), np.nan)
    z = frz * (lsp * 3600.0 + snol_inc)
    return {
        "f8_ice_h24": _rolling_sum(ind, tns, 24),
        "f8_ice_h48": _rolling_sum(ind, tns, 48),
        "f8_ice_dh24": _rolling_sum(dose, tns, 24),
        "f8_frz_precip24": _rolling_sum(z, tns, 24),
        "f8_h_since_ice": _hours_since(ind, tns),
    }


def _ldaps_rho(sp: np.ndarray, t: np.ndarray, q: np.ndarray) -> np.ndarray:
    """D014: LDAPS-only density (same formula as features._ldaps_air_density)."""
    rho = sp / (R_DRY_AIR * t * (1.0 + 0.61 * q))
    med = float(np.nanmedian(rho))
    assert 0.85 <= med <= 1.45, f"LDAPS rho median {med:.3f} -> unit error?"
    return rho


def _load_turbines() -> pd.DataFrame:
    from src.stage2_eda import _parse_dms_pair       # same parser as grid_mapping.json (D5)
    raw = pd.read_excel(INFO_XLSX_PATH, header=3)
    df = raw.dropna(subset=["좌표(Google)"]).copy()
    df["KPX그룹"] = df["KPX그룹"].ffill().astype(int)
    df["group_id"] = df["KPX그룹"].map({1: "kpx_group_1", 2: "kpx_group_2", 3: "kpx_group_3"})
    xy = df["좌표(Google)"].apply(_parse_dms_pair)
    df["lat"] = [c[0] for c in xy]
    df["lon"] = [c[1] for c in xy]
    assert len(df) == N_TURBINES and df["group_id"].notna().all(), f"info.xlsx: {len(df)} turbines"
    assert df.groupby("group_id").size().to_dict() == {"kpx_group_1": 6, "kpx_group_2": 6,
                                                       "kpx_group_3": 5}
    return df[["group_id", "lat", "lon"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Cache builder
# ---------------------------------------------------------------------------

def build_f5f8_cache() -> Tuple[pd.DataFrame, Dict[str, object]]:
    t0 = time.perf_counter()
    gm = json.loads(GRID_MAP_PATH.read_text(encoding="utf-8"))["groups"]
    L, l_grids, l_lat, l_lon = _load_source((LDAPS_TRAIN_PATH, LDAPS_TEST_PATH), LDAPS_USECOLS,
                                            N_LDAPS_GRIDS, "LDAPS")
    G, g_grids, g_lat, g_lon = _load_source((GFS_TRAIN_PATH, GFS_TEST_PATH), GFS_USECOLS,
                                            N_GFS_GRIDS, "GFS")
    times = pd.DatetimeIndex(np.sort(L["forecast_kst_dtm"].unique()))
    tns = times.as_unit("ns").asi8                                     # explicit ns (pandas may parse 'us')
    split_t = L.drop_duplicates("forecast_kst_dtm").set_index("forecast_kst_dtm")["split"].reindex(times)
    assert (split_t[times <= TRAIN_END] == "train").all() and (split_t[times > TRAIN_END] == "test").all()
    iss = issue_dtm_from_forecast(pd.Series(times))
    iss_ns = pd.DatetimeIndex(iss).as_unit("ns").asi8

    u10, v10 = _pivot(L, _L_U10, times, l_grids), _pivot(L, _L_V10, times, l_grids)
    ws10 = np.hypot(u10, v10)                                          # magnitude per grid first
    t2, rh = _pivot(L, _L_T2, times, l_grids), _pivot(L, _L_RH2, times, l_grids)
    q2, sp = _pivot(L, _L_Q2, times, l_grids), _pivot(L, _L_SP, times, l_grids)
    l_prmsl = _pivot(L, _L_PRMSL, times, l_grids)
    lsp, snol = _pivot(L, _L_LSP, times, l_grids), _pivot(L, _L_SNOL, times, l_grids)
    snol_inc, snol_mode = snol_increment(snol, iss_ns, tns)
    g_prmsl = _pivot(G, _G_PRMSL, times, g_grids)
    g_u850, g_v850 = _pivot(G, _G_U850, times, g_grids), _pivot(G, _G_V850, times, g_grids)
    for nm, a in (("LDAPS prmsl", l_prmsl), ("GFS prmsl", g_prmsl)):
        med = float(np.nanmedian(a))
        assert 9.0e4 < med < 1.1e5, f"{nm} median {med:.0f} -> expected Pa"
    n_gfs_missing = int((~np.isfinite(g_prmsl)).any(1).sum())

    turb = _load_turbines()
    W = idw_weights(turb["lat"].to_numpy(), turb["lon"].to_numpy(), l_lat, l_lon)
    v_idw_turb = idw_speed(ws10, W)                                    # (T, 17)
    gidx = {int(g): i for i, g in enumerate(l_grids)}
    g_gidx = {int(g): i for i, g in enumerate(g_grids)}

    parts, meta_groups = [], {}
    for g in TARGET_COLS:
        info = gm[g]
        j = gidx[int(info["ldaps_nearest_id"])]
        jg = g_gidx[int(info["gfs_nearest_id"])]
        v_near = ws10[:, j]
        theta = _met_dir_deg(u10[:, j], v10[:, j])
        beta = _bearing_deg(float(info["centroid_lat"]), float(info["centroid_lon"]), l_lat, l_lon)
        v_up, up_info = upstream_speed(ws10, beta, theta, v_near)
        rho = _ldaps_rho(sp[:, j], t2[:, j], q2[:, j])
        ug, vg, f_cor = plane_geostrophic(g_prmsl, g_lat, g_lon, rho)
        ugl, vgl, _ = plane_geostrophic(l_prmsl, l_lat, l_lon, rho)
        dir_g = _met_dir_deg(ug, vg)
        tmask = (turb["group_id"] == g).to_numpy()
        f8 = f8_features(t2[:, j], rh[:, j], lsp[:, j], snol_inc[:, j], tns, iss_ns)
        d = pd.DataFrame({
            "forecast_kst_dtm": times, "group_id": g, "split": split_t.to_numpy(),
            ISSUE_COL: iss.to_numpy(),
            "f5_ws_upstream": v_up,
            "f5_upstream_ratio": v_up / np.maximum(v_near, RATIO_MIN_WS),
            "f5_vg_speed": np.hypot(ug, vg),
            "f5_vg_sin": np.sin(np.radians(dir_g)),
            "f5_vg_cos": np.cos(np.radians(dir_g)),
            "f5_ageo_angle": _wrap180(dir_g - theta),
            "f5_ws10_idw": np.nanmean(v_idw_turb[:, tmask], axis=1),
            **{c: ws10[:, k] for k, c in enumerate(F5_RAW_WS)},
            **f8,
            "diag_vg_ldaps_speed": np.hypot(ugl, vgl),
            "diag_gfs_ws850_near": np.hypot(g_u850[:, jg], g_v850[:, jg]),
            "diag_ldaps_ws10_near": v_near,
        })
        parts.append(d)
        meta_groups[g] = {"ldaps_near": int(info["ldaps_nearest_id"]),
                          "gfs_near": int(info["gfs_nearest_id"]),
                          "upstream": up_info, "beta_deg": np.round(beta, 1).tolist(),
                          "n_turbines": int(tmask.sum()), "coriolis_f": f_cor,
                          "idw_grid_ids": [[int(l_grids[k]) for k in np.flatnonzero(W[i])]
                                           for i in np.flatnonzero(tmask)]}
    cache = pd.concat(parts, ignore_index=True)
    cache["cache_version"] = CACHE_VERSION
    _assert_forecast_only_cols([c for c in cache.columns if c not in ("group_id",)], "cache")
    meta = {"version": CACHE_VERSION, "n_hours": int(len(times)),
            "n_train_hours": int((split_t == "train").sum()), "n_test_hours": int((split_t == "test").sum()),
            "snol_mode": snol_mode, "n_hours_gfs_prmsl_missing": n_gfs_missing,
            "groups": meta_groups, "built_sec": round(time.perf_counter() - t0, 1),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    return cache, meta


def load_or_build_f5f8_cache(rebuild: bool = False) -> Tuple[pd.DataFrame, Dict[str, object]]:
    _ensure_dirs()
    need = set(F5_STATELESS + F5_RAW_WS + F8_COLS + _DIAG_COLS + KEY_COLS + ["split", ISSUE_COL])
    if CACHE_PATH.exists() and CACHE_META_PATH.exists() and not rebuild:
        cache = pd.read_parquet(CACHE_PATH)
        meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
        if need.issubset(cache.columns) and meta.get("version") == CACHE_VERSION \
                and (cache["cache_version"] == CACHE_VERSION).all():
            cache["forecast_kst_dtm"] = pd.to_datetime(cache["forecast_kst_dtm"])
            print(f"[cache] loaded {CACHE_PATH.name}: {cache.shape} | snol={meta['snol_mode']}", flush=True)
            return cache, meta
        print("[cache] stale -> rebuilding", flush=True)
    cache, meta = build_f5f8_cache()
    tmp = CACHE_PATH.with_suffix(".parquet.tmp")
    cache.to_parquet(tmp, index=False)
    tmp.replace(CACHE_PATH)
    _atomic_json(CACHE_META_PATH, meta)
    print(f"[cache] built {CACHE_PATH.name}: {cache.shape} in {meta['built_sec']}s | "
          f"snol={meta['snol_mode']}", flush=True)
    return cache, meta


def attach_f5f8(base: pd.DataFrame, cache: pd.DataFrame) -> pd.DataFrame:
    """LEFT merge train-split stateless F5/F8 (+ PCA helper speeds) onto the train base."""
    cols = F5_STATELESS + F5_RAW_WS + F8_COLS
    _assert_forecast_only_cols(cols, "attach")
    clash = [c for c in cols if c in base.columns]
    assert not clash, f"columns already in base: {clash}"
    tr = cache.loc[cache["split"] == "train", [*KEY_COLS, ISSUE_COL, *cols]].rename(
        columns={ISSUE_COL: "_c_issue"})
    b = base.copy()
    b["forecast_kst_dtm"] = pd.to_datetime(b["forecast_kst_dtm"])
    tr["forecast_kst_dtm"] = tr["forecast_kst_dtm"].astype(b["forecast_kst_dtm"].dtype)  # same unit
    out = b.merge(tr, on=KEY_COLS, how="left", validate="one_to_one", indicator=True)
    assert len(out) == len(b), "row count changed"
    n_miss = int((out["_merge"] != "both").sum())
    assert n_miss == 0, f"{n_miss} base rows without forecast-cache rows"
    if ISSUE_COL in out.columns:
        a = pd.to_datetime(out[ISSUE_COL]).to_numpy().astype("datetime64[ns]")
        c = pd.to_datetime(out["_c_issue"]).to_numpy().astype("datetime64[ns]")
        assert (a == c).all(), "issue_dtm mismatch base vs cache"
    out = out.drop(columns=["_merge", "_c_issue"])
    out.index = base.index
    return out


# ---------------------------------------------------------------------------
# 4. Fold-fit objects: PCA (F5) and p_stop (E017c)
# ---------------------------------------------------------------------------

class FoldF5PCATransformer:
    """16-grid ws10 PCA fit on train-fold unique hours ONLY; sign: loading sum > 0."""

    def __init__(self, n_components: int = 3) -> None:
        self.k = n_components
        self.mean_ = self.std_ = self.components_ = None
        self.explained_ratio_: List[float] = []
        self._fit_times: Optional[np.ndarray] = None

    def fit(self, train_df: pd.DataFrame) -> "FoldF5PCATransformer":
        u = train_df.drop_duplicates("forecast_kst_dtm")
        self._fit_times = np.unique(pd.to_datetime(u["forecast_kst_dtm"]).to_numpy())
        X = u[F5_RAW_WS].to_numpy(dtype=np.float64)
        self.mean_ = np.nanmean(X, axis=0)
        self.std_ = np.maximum(np.nanstd(X, axis=0), 1e-6)
        Z = np.nan_to_num((X - self.mean_) / self.std_)
        cov = Z.T @ Z / max(len(Z) - 1, 1)
        ev, vec = np.linalg.eigh(cov)
        order = np.argsort(ev)[::-1][: self.k]
        comp = vec[:, order].T                                             # (k, 16)
        sgn = np.where(comp.sum(1) < 0, -1.0, 1.0)
        self.components_ = comp * sgn[:, None]
        self.explained_ratio_ = (ev[order] / ev.sum()).round(4).tolist()
        return self

    def assert_disjoint(self, val_df: pd.DataFrame) -> None:
        assert self._fit_times is not None, "PCA not fitted"
        vt = pd.to_datetime(val_df["forecast_kst_dtm"]).to_numpy()
        assert not np.isin(vt, self._fit_times).any(), "F5 PCA LEAK: val timestamps used in fit"

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.components_ is not None, "PCA not fitted"
        out = df.copy()
        Z = np.nan_to_num((out[F5_RAW_WS].to_numpy(dtype=np.float64) - self.mean_) / self.std_)
        S = Z @ self.components_.T
        for i, c in enumerate(F5_PCA):
            out[c] = S[:, i]
        return out


def load_unison_long() -> pd.DataFrame:
    """UNISON 10-min long table (cleaned as C2-D3) + hour label ceil(kst_dtm) + I026/I027 flags."""
    from src.cycle2_diagnostics import I026_START, I026_TURBINE, I027_WINDOWS, _long_format, load_scada
    udf, uturb = load_scada("unison")
    lf = _long_format(udf, uturb)
    lf["hour_label"] = lf["kst_dtm"].dt.ceil("h").astype("datetime64[ns]")  # (t-10m, t] in (H-1h, H]
    excl = (lf["turbine"] == I026_TURBINE) & (lf["kst_dtm"] >= I026_START)
    for a, b in I027_WINDOWS:
        excl |= (lf["kst_dtm"] > a) & (lf["kst_dtm"] <= b)
    lf["excl_i026_i027"] = excl.to_numpy()
    return lf[["kst_dtm", "hour_label", "day", "turbine", "ws", "ws_ref", "stop",
               "excl_i026_i027"]].reset_index(drop=True)


class PStopG3:
    """Train-fold logistic P(stop | v_site) for UNISON (G3) on [14, 26) m/s 10-min records."""

    def __init__(self) -> None:
        self.b0 = self.b1 = np.nan
        self.active = False
        self.info_: Dict[str, object] = {}
        self._fit_times: Optional[np.ndarray] = None

    def fit(self, train_df: pd.DataFrame, lf: pd.DataFrame) -> "PStopG3":
        from src.cycle2_diagnostics import _maint_mask
        from sklearn.linear_model import LogisticRegression
        t = pd.to_datetime(train_df.loc[train_df["group_id"] == G3, "forecast_kst_dtm"])
        self._fit_times = np.unique(t.to_numpy().astype("datetime64[ns]"))
        hl = lf["hour_label"].to_numpy().astype("datetime64[ns]")
        sub = lf[np.isin(hl, self._fit_times)]                          # train hours ONLY
        assert np.isin(sub["hour_label"].to_numpy().astype("datetime64[ns]"), self._fit_times).all()
        sub = sub[~sub["excl_i026_i027"].to_numpy()]
        sub = sub[~_maint_mask(sub).to_numpy()].reset_index(drop=True)   # maint on train subset
        rng = sub[(sub["ws_ref"] >= PSTOP_FIT_LO) & (sub["ws_ref"] < PSTOP_FIT_HI)]
        n, k = int(len(rng)), int(rng["stop"].sum()) if len(rng) else 0
        self.info_ = {"n_fit": n, "n_stop": k, "n_hours_used": int(sub["hour_label"].nunique())}
        if n < PSTOP_MIN_ROWS or rng["stop"].nunique() < 2:
            self.info_["status"] = "inactive(insufficient)"
            return self
        m = LogisticRegression(C=1e6, max_iter=1000)
        m.fit(rng[["ws_ref"]].to_numpy(), rng["stop"].to_numpy().astype(int))
        self.b0, self.b1 = float(m.intercept_[0]), float(m.coef_[0, 0])
        self.active = self.b1 > 0
        ge20 = rng[rng["ws_ref"] >= 20.0]
        self.info_.update({"status": "active" if self.active else "inactive(b1<=0)",
                           "b0": round(self.b0, 4), "b1": round(self.b1, 4),
                           "p14": round(float(self.p(np.array([14.0]))[0]), 4),
                           "p20": round(float(self.p(np.array([20.0]))[0]), 4),
                           "p22": round(float(self.p(np.array([22.0]))[0]), 4),
                           "emp_ge20": round(float(ge20["stop"].mean()), 4) if len(ge20) else None,
                           "n_ge20": int(len(ge20))})
        return self

    def assert_disjoint(self, val_df: pd.DataFrame) -> None:
        assert self._fit_times is not None, "p_stop not fitted"
        vt = pd.to_datetime(val_df["forecast_kst_dtm"]).to_numpy().astype("datetime64[ns]")
        assert not np.isin(vt, self._fit_times).any(), "E017c LEAK: val timestamps used in p_stop fit"

    def p(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)
        if not np.isfinite(self.b1) or self.b1 <= 0:
            return np.zeros_like(v)
        z = np.clip(self.b0 + self.b1 * np.nan_to_num(v), -50, 50)
        p = 1.0 / (1.0 + np.exp(-z))
        taper = np.clip((v - PSTOP_TAPER_LO) / (PSTOP_FIT_LO - PSTOP_TAPER_LO), 0.0, 1.0)
        return np.clip(np.nan_to_num(p * taper), 0.0, PSTOP_MAX)


def smooth_pc_pstop(pc: Callable[[np.ndarray], np.ndarray], v_eq: np.ndarray, s_eq: np.ndarray,
                    dens: np.ndarray, pstop: Optional[Callable[[np.ndarray], np.ndarray]]) -> np.ndarray:
    """E_Z[PC(u) (1 - p(u/dens))], u = v_eq + sigma Z (GH-7; == smooth_power_curve if p None)."""
    v = np.asarray(v_eq, dtype=np.float64)
    s = np.nan_to_num(np.maximum(np.asarray(s_eq, dtype=np.float64), 0.0), nan=0.0)
    u = v[:, None] + np.sqrt(2.0) * s[:, None] * _GH_NODES
    uc = np.clip(u, 0.0, None)
    vals = np.asarray(pc(uc.ravel()), dtype=np.float64).reshape(u.shape)
    if pstop is not None:
        vals = vals * (1.0 - pstop((uc / dens[:, None]).ravel()).reshape(u.shape))
    out = (vals * _GH_WEIGHTS).sum(axis=-1) / np.sqrt(np.pi)
    return np.where(np.isfinite(v), out, np.nan)


def _eres_base_kwh_pstop(tf: FoldPhysicsTransformer, df: pd.DataFrame, v_hat: np.ndarray,
                         sigma: np.ndarray, ps: PStopG3) -> np.ndarray:
    dens = tf.density_factor(df["ldaps_rho_near"].to_numpy(dtype=np.float64))
    v_eq, s_eq = v_hat * dens, sigma * dens
    out = np.full(len(df), np.nan)
    gid = df["group_id"].to_numpy()
    for g in TARGET_COLS:
        m = gid == g
        if m.any():
            pf = ps.p if (g == G3 and ps.active) else None
            out[m] = smooth_pc_pstop(tf.power_curve(g), v_eq[m], s_eq[m], dens[m], pf)
    assert np.isfinite(out).all(), "Non-finite E017c base"
    return out


# ---------------------------------------------------------------------------
# 5. Fold pipeline (E014 + one change)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class C2Spec:
    f5: bool
    f8: bool
    pstop: bool


EXP_SPECS: Dict[str, Tuple[C2Spec, str]] = {
    "E017a": (C2Spec(True, False, False), "E014 + F5 spatial field (upstream/geostrophic/PCA/IDW)"),
    "E017b": (C2Spec(False, True, False), "E014 + F8 icing accumulation (24/48 h)"),
    "E017c": (C2Spec(False, False, True), "E014 + G3 PC*(v)=PC(v)(1-p_stop(v)) base_kwh"),
    "E017ab": (C2Spec(True, True, False), "E014 + F5 + F8"),
    "E017abc": (C2Spec(True, True, True), "E014 + F5 + F8 + G3 p_stop base"),
}


@dataclass
class C2Context:
    s4: Stage4Context
    use_physics: bool
    unison_lf: Optional[pd.DataFrame]
    cache_meta: Dict[str, object]
    diag: Dict[str, List[Dict[str, object]]] = field(default_factory=dict)


def _c2_prepare(c2: C2Context, train_df: pd.DataFrame, val_df: pd.DataFrame, spec: C2Spec) -> FoldData:
    b = c2.s4.bctx
    _assert_fold_guards(train_df, val_df)
    tf = FoldPhysicsTransformer().fit(train_df, b.scada_hourly, b.outage_flags)
    tf.assert_disjoint(val_df)
    tr_all = tf.transform(train_df).reset_index(drop=True)
    va = tf.transform(val_df).reset_index(drop=True)
    f3 = F3DirectionalSpeedup().fit(train_df, b.scada_hourly, b.outage_flags)
    f3.assert_disjoint(val_df)
    tr_all, va = f3.transform(tr_all), f3.transform(va)
    rec: Dict[str, object] = {"n_tr": int(len(tr_all)), "n_va": int(len(va))}

    if spec.f5:
        pca = FoldF5PCATransformer().fit(train_df)
        pca.assert_disjoint(val_df)
        tr_all, va = pca.transform(tr_all), pca.transform(va)
        for d in (tr_all, va):
            d["f5_ws10_idw_hub"] = (d["f5_ws10_idw"].to_numpy(dtype=np.float64)
                                    * d["group_id"].map(tf.ws_scale_).to_numpy(dtype=np.float64))
        rec["pca_explained"] = pca.explained_ratio_

    feats1 = feature_list(b.base_feats, False)
    if c2.use_physics:
        feats1 += [c for c in FORECAST_PHYSICS_COLS if c not in feats1]
    feats1 += [c for c in F46_COLS if c not in feats1]
    if spec.f5:
        feats1 += [c for c in F5_STAGE1 if c not in feats1]
    if spec.f8:
        feats1 += [c for c in F8_COLS if c not in feats1]
    s1 = nested_stage1_wind(b, tr_all, va, feats1, seed=b.seeds[0])
    tr_all["v_hat"], va["v_hat"] = s1["v_hat_tr"], s1["v_hat_va"]
    tr_all["v_hat_sigma"], va["v_hat_sigma"] = s1["sigma_tr"], s1["sigma_va"]

    if spec.pstop:
        assert c2.unison_lf is not None, "E017c needs UNISON SCADA long table"
        ps = PStopG3().fit(train_df, c2.unison_lf)
        ps.assert_disjoint(val_df)
        tr_all["base_kwh"] = _eres_base_kwh_pstop(tf, tr_all, s1["v_hat_tr"], s1["sigma_tr"], ps)
        va["base_kwh"] = _eres_base_kwh_pstop(tf, va, s1["v_hat_va"], s1["sigma_va"], ps)
        ref_va = _eres_base_kwh(tf, va, s1["v_hat_va"], s1["sigma_va"])
        g3 = (va["group_id"] == G3).to_numpy()
        rec["pstop"] = ps.info_
        rec["pstop_val_base_shift_over_C_g3"] = (
            round(float(np.mean(va["base_kwh"].to_numpy()[g3] - ref_va[g3])) / CAPACITY_KWH[G3], 5)
            if g3.any() else None)
        assert np.allclose(va["base_kwh"].to_numpy()[~g3], ref_va[~g3]), "E017c changed VESTAS base"
    else:
        tr_all["base_kwh"] = _eres_base_kwh(tf, tr_all, s1["v_hat_tr"], s1["sigma_tr"])
        va["base_kwh"] = _eres_base_kwh(tf, va, s1["v_hat_va"], s1["sigma_va"])

    tr = _filter_train_fold(tr_all, b.outage_flags, truncate=True)
    feats2 = feature_list(b.base_feats, c2.use_physics) + STAGE2_ERES_COLS + F3_COLS + F46_COLS
    if spec.f5:
        feats2 += F5_STAGE2
    if spec.f8:
        feats2 += F8_COLS
    feats2 = _dedupe(feats2)
    assert not (set(feats2) & _FORBIDDEN) and ISSUE_COL not in feats2
    assert not any(c.startswith(("f5raw_", "diag_")) for c in feats1 + feats2), "helper col as feature"
    rec.update({"n_feats1": len(feats1), "n_feats2": len(feats2)})
    c2.diag.setdefault("folds", []).append(rec)
    return FoldData(tr_all=tr_all, tr=tr, va=va, feats2=feats2)


def make_fp_c2(c2: C2Context, spec: C2Spec) -> FitPredictFn:
    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        fd = _c2_prepare(c2, train_df, val_df, spec)
        p = _stage2_predict(c2.s4, fd, "lgb", fd.tr, fd.va, c2.s4.seeds)
        return _finalize(p, fd.va)
    return fit_predict


# ---------------------------------------------------------------------------
# 6. Self-test (D030 pre-flight)
# ---------------------------------------------------------------------------

def _corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 else float("nan")


def run_selftest(cache: pd.DataFrame, meta: Dict[str, object],
                 unison_lf: Optional[pd.DataFrame] = None) -> Dict[str, object]:
    out: Dict[str, object] = {}
    rng = np.random.default_rng(0)

    # (1) forecast-only columns
    _assert_forecast_only_cols([c for c in cache.columns if c != "group_id"], "cache")
    _assert_forecast_only_cols(LDAPS_USECOLS + GFS_USECOLS, "usecols")

    # (2) synthetic plane fit -> exact geostrophic recovery
    lat = np.array([37.0, 37.0, 37.0, 37.25, 37.25, 37.25, 37.5, 37.5, 37.5])
    lon = np.array([128.75, 129.0, 129.25] * 3)
    phi, lam = math.radians(lat.mean()), math.radians(lon.mean())
    x = R_EARTH * math.cos(phi) * (np.radians(lon) - lam)
    y = R_EARTH * (np.radians(lat) - phi)
    b_, c_ = 1.0e-3, -2.0e-3
    P = (101300.0 + b_ * x + c_ * y)[None, :].repeat(4, 0)
    rho = np.full(4, 1.1)
    ug, vg, f = plane_geostrophic(P, lat, lon, rho)
    assert np.allclose(ug, -c_ / (1.1 * f)) and np.allclose(vg, b_ / (1.1 * f)), "plane fit wrong"
    out["plane_fit_synthetic"] = {"ug": round(float(ug[0]), 3), "vg": round(float(vg[0]), 3)}

    # (3) upstream: wind FROM north (theta=0) -> grids due north are upstream
    beta = np.array([0.0, 30.0, 90.0, 180.0, 300.0])
    ws = np.array([[10.0, 8.0, 1.0, 1.0, 6.0]])
    vu, _ = upstream_speed(ws, beta, np.array([0.0]), np.array([5.0]))
    assert np.isclose(vu[0], 9.0), f"upstream mean {vu[0]} != 9"
    vu2, inf2 = upstream_speed(ws, np.array([60.0, 300.0, 180.0, 170.0, 190.0]), np.array([0.0]),
                               np.array([5.0]))
    assert np.isclose(vu2[0], 9.0) and inf2["n_67"] == 1, "+-67.5 fallback failed"

    # (4) F8 continuity + availability on synthetic axis with a gap
    tt = pd.date_range("2024-12-01 01:00", periods=60, freq="h").delete(30)
    tns = tt.as_unit("ns").asi8
    iss = pd.DatetimeIndex(issue_dtm_from_forecast(pd.Series(tt))).as_unit("ns").asi8
    t2 = np.full(len(tt), 270.0)
    f8 = f8_features(t2, np.full(len(tt), 95.0), np.zeros(len(tt)), np.zeros(len(tt)), tns, iss)
    assert np.isnan(f8["f8_ice_h24"][:23]).all() and f8["f8_ice_h24"][23] == 24
    assert np.isnan(f8["f8_ice_h24"][30:30 + 23]).all(), "window across a gap must be NaN"
    hs = _hours_since(np.r_[1.0, np.zeros(80)], np.arange(81) * 3_600_000_000_000)
    assert hs[0] == 0 and hs[5] == 5 and hs[80] == 72, "h_since_ice wrong"
    try:
        f8_features(t2, t2, t2, t2, tns, iss[::-1].copy())
        raise RuntimeError("issue guard did not fire")
    except AssertionError:
        pass

    # (5) real cache: brute-force F8 + train/test boundary + train rows independent of test
    for g in TARGET_COLS:
        cg = cache[cache["group_id"] == g].sort_values("forecast_kst_dtm").reset_index(drop=True)
        tns_g = cg["forecast_kst_dtm"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        assert np.all(np.diff(tns_g) > 0)
        iss_g = pd.to_datetime(cg[ISSUE_COL]).to_numpy().astype("datetime64[ns]").astype(np.int64)
        assert np.all(np.diff(iss_g) >= 0), "issue not monotone in cache"
        h48 = cg["f8_ice_h48"].to_numpy()
        h24 = cg["f8_ice_h24"].to_numpy()
        assert np.all((h48 >= h24) | ~np.isfinite(h48) | ~np.isfinite(h24))
        # brute force: I(t) = 1[h_since_ice == 0]; h24(t) == sum_{k<24} I(t-k) on contiguous windows
        hs_ = cg["f8_h_since_ice"].to_numpy()
        ind = np.where(np.isfinite(hs_), (hs_ == 0).astype(np.float64), np.nan)
        ok = _contiguous(tns_g, 24) & np.isfinite(h24)
        idx = rng.choice(np.flatnonzero(ok), min(300, int(ok.sum())), replace=False)
        bf = np.array([ind[i - 23:i + 1].sum() for i in idx])
        fin = np.isfinite(bf)
        assert np.allclose(bf[fin], h24[idx][fin]), f"{g}: f8_ice_h24 != brute force"
        trm = (cg["split"] == "train").to_numpy()
        for c in F8_COLS:
            a = cg.loc[trm, c].to_numpy()
            assert np.isfinite(a).sum() > 0.9 * trm.sum(), f"{g} {c}: too many NaN"
        te = np.flatnonzero(~trm)
        if len(te):
            first = int(te[0])
            assert first > 0 and trm[first - 1] and trm[:first].all(), "test rows must follow train"
            assert cg.loc[first, "forecast_kst_dtm"] == TRAIN_END + pd.Timedelta(hours=1)
            assert np.isfinite(cg.loc[first, "f8_ice_h24"]), "test Jan-1 window not filled from 2024-12"
            # window of the first test hour = 23 train-period (2024-12) forecast hours + itself
            bf0 = ind[first - 23:first + 1].sum()
            assert not np.isfinite(bf0) or np.isclose(bf0, cg.loc[first, "f8_ice_h24"])
            out.setdefault("test_jan1_f8", {})[g] = {c: float(cg.loc[first, c]) for c in F8_COLS}
    out["f8_nan_frac_train"] = {c: round(float(cache.loc[cache["split"] == "train", c].isna().mean()), 5)
                                for c in F8_COLS}

    # (6) PCA leak guard + sign fix
    g1 = cache[(cache["group_id"] == "kpx_group_1") & (cache["split"] == "train")]
    a_df, b_df = g1.iloc[:5000], g1.iloc[5000:6000]
    pca = FoldF5PCATransformer().fit(a_df)
    pca.assert_disjoint(b_df)
    assert np.all(pca.components_.sum(1) >= 0)
    try:
        pca.assert_disjoint(a_df.iloc[:10])
        raise RuntimeError("PCA leak guard did not fire")
    except AssertionError:
        pass
    out["pca_explained_ratio_sample"] = pca.explained_ratio_

    # (7) smooth_pc_pstop(p=None) == smooth_power_curve
    pc = PowerCurve(np.array([0, 3, 8, 12, 25.0]), np.array([0, 100, 8000, 21000, 21000.0]), 21000.0)
    v = rng.uniform(0, 25, 500)
    s = rng.uniform(0, 3, 500)
    d = rng.uniform(0.95, 1.05, 500)
    assert np.allclose(smooth_pc_pstop(pc, v, s, d, None), smooth_power_curve(pc, v, s))

    # (8) LDAPS vs GFS geostrophic correlation with GFS 850 hPa near-grid speed
    tr = cache[cache["split"] == "train"]
    corr = {}
    for g in TARGET_COLS:
        cg = tr[tr["group_id"] == g]
        w850 = cg["diag_gfs_ws850_near"].to_numpy()
        corr[g] = {"gfs9_vs_ws850": round(_corr(cg["f5_vg_speed"].to_numpy(), w850), 4),
                   "ldaps16_vs_ws850": round(_corr(cg["diag_vg_ldaps_speed"].to_numpy(), w850), 4),
                   "gfs9_vs_ldaps_ws10": round(_corr(cg["f5_vg_speed"].to_numpy(),
                                                     cg["diag_ldaps_ws10_near"].to_numpy()), 4),
                   "median_vg_gfs9": round(float(np.nanmedian(cg["f5_vg_speed"])), 2),
                   "median_vg_ldaps16": round(float(np.nanmedian(cg["diag_vg_ldaps_speed"])), 2)}
    mg = np.mean([v["gfs9_vs_ws850"] for v in corr.values()])
    ml = np.mean([v["ldaps16_vs_ws850"] for v in corr.values()])
    out["geostrophic_corr"] = corr
    out["geostrophic_source"] = "GFS9" if mg >= ml else "LDAPS16(better corr; F5 still uses GFS9 -> review)"
    print("[selftest] geostrophic |Vg| vs GFS 850 hPa near ws (train):", flush=True)
    for g, v in corr.items():
        print(f"    {g}: GFS9 r={v['gfs9_vs_ws850']:.4f} | LDAPS16 r={v['ldaps16_vs_ws850']:.4f} | "
              f"median |Vg| GFS9={v['median_vg_gfs9']} LDAPS16={v['median_vg_ldaps16']} m/s", flush=True)
    print(f"    -> mean r GFS9={mg:.4f} vs LDAPS16={ml:.4f} => {out['geostrophic_source']}", flush=True)

    out["upstream_fallback"] = {g: meta["groups"][g]["upstream"] for g in TARGET_COLS}
    out["snol_mode"] = meta.get("snol_mode")

    # (9) p_stop guard on a Gate-A-like split (train <= 2024-01-01 00:00)
    if unison_lf is not None:
        g3 = cache[(cache["group_id"] == G3) & (cache["split"] == "train")]
        trn = g3[g3["forecast_kst_dtm"] <= pd.Timestamp("2024-01-01 00:00:00")]
        val = g3[g3["forecast_kst_dtm"] > pd.Timestamp("2024-01-01 00:00:00")]
        ps = PStopG3().fit(trn, unison_lf)
        ps.assert_disjoint(val)
        try:
            ps.assert_disjoint(trn.iloc[:5])
            raise RuntimeError("p_stop leak guard did not fire")
        except AssertionError:
            pass
        assert ps.p(np.array([5.0, 9.9]))[0] == 0.0
        out["pstop_gateA_train"] = ps.info_
        print(f"[selftest] p_stop (G3, train<=2023): {ps.info_}", flush=True)

    print(f"[selftest] PASS | snol={out['snol_mode']} | PCA expl={out['pca_explained_ratio_sample']} | "
          f"F8 NaN frac={out['f8_nan_frac_train']}", flush=True)
    if "test_jan1_f8" in out:
        print(f"[selftest] test 2025-01-01 01:00 F8 (from 2024-12 forecasts): {out['test_jan1_f8']}",
              flush=True)
    return out


# ---------------------------------------------------------------------------
# 7. Checkpoint / reporting
# ---------------------------------------------------------------------------

def _atomic_json(path, data: Dict[str, object]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _load_ckpt() -> Dict[str, object]:
    if RESULT_JSON_PATH.exists():
        d = json.loads(RESULT_JSON_PATH.read_text(encoding="utf-8"))
        d.setdefault("meta", {})
        d.setdefault("experiments", {})
        return d
    return {"meta": {}, "experiments": {}}


def _score(res, gate, view) -> float:
    return float(res[gate][view]["overall"]["score"])


def _gscore(res, gate, view, g) -> float:
    return float(res[gate][view]["per_group"][g]["score"])


def _load_ref() -> Optional[Dict[str, object]]:
    if not STAGE4_JSON_PATH.exists():
        return None
    return json.loads(STAGE4_JSON_PATH.read_text(encoding="utf-8")).get("experiments", {}).get(REF_KEY)


def _verdict(key: str, r: Dict[str, object], ref: Optional[Dict[str, object]]) -> str:
    """Spec §5 gate (advisory only; adoption is the Main Lead's decision)."""
    if ref is None:
        return "n/a (no E014 ref)"
    da = _score(r, "gate_a", CLEAN) - _score(ref, "gate_a", CLEAN)
    db = _score(r, "gate_b", CLEAN) - _score(ref, "gate_b", CLEAN)
    dg3 = _gscore(r, "gate_a", CLEAN, G3) - _gscore(ref, "gate_a", CLEAN, G3)
    ok = da > 0 and db > 0 and max(da, db) >= 0.002 and dg3 >= -0.003
    if EXP_SPECS[key][0].pstop:
        ok = ok and dg3 > 0
    if max(da, db) > 0.02:
        return "AUDIT (delta > +0.02 -> leak audit first)"
    return "PASS-candidate" if ok else "no-pass"


def _table(results: Dict[str, Dict[str, object]]) -> str:
    ref = _load_ref()
    rows = ({f"{REF_KEY}(ref)": ref} if ref else {}) | dict(results)
    hdr = ("| exp | A Full | A Clean | dA Cln | B Full | B Clean | dB Cln | G1 A-Cln | G2 A-Cln | "
           "G3 A-Cln | verdict |")
    lines = [hdr, "|" + "---|" * 11]
    for k, r in rows.items():
        a, bb = _score(r, "gate_a", CLEAN), _score(r, "gate_b", CLEAN)
        da = f"{a - _score(ref, 'gate_a', CLEAN):+.4f}" if ref else "-"
        db = f"{bb - _score(ref, 'gate_b', CLEAN):+.4f}" if ref else "-"
        vd = _verdict(k, r, ref) if k in EXP_SPECS else "ref"
        lines.append(f"| {k} | {_score(r, 'gate_a', 'full'):.4f} | {a:.4f} | {da} | "
                     f"{_score(r, 'gate_b', 'full'):.4f} | {bb:.4f} | {db} | "
                     + " | ".join(f"{_gscore(r, 'gate_a', CLEAN, g):.4f}" for g in TARGET_COLS)
                     + f" | {vd} |")
    return "\n".join(lines)


def _diag_snapshot(c2: C2Context) -> Dict[str, object]:
    folds = c2.diag.get("folds", [])
    snap: Dict[str, object] = {"n_folds": len(folds)}
    if folds and "pca_explained" in folds[0]:
        snap["pca_explained_per_fold"] = [f["pca_explained"] for f in folds]
    if folds and "pstop" in folds[0]:
        snap["pstop_per_fold"] = [f["pstop"] for f in folds]
        snap["pstop_val_base_shift_over_C_g3"] = [f["pstop_val_base_shift_over_C_g3"] for f in folds]
    if folds:
        snap["n_feats"] = {"stage1": folds[0]["n_feats1"], "stage2": folds[0]["n_feats2"]}
    return snap


# ---------------------------------------------------------------------------
# 8. Driver
# ---------------------------------------------------------------------------

def _build_c2_context(seeds: Sequence[int], rebuild_base: bool, rebuild_cache: bool,
                      need_pstop: bool, smoke: bool) -> C2Context:
    cache, meta = load_or_build_f5f8_cache(rebuild_cache)
    s4 = _build_stage4_context(seeds, rebuild_base)
    s4.bctx.base = attach_f5f8(s4.bctx.base, cache)
    use_phys, why = e012_use_physics(smoke)
    print(f"[c2 context] base={s4.bctx.base.shape} | +F5={len(F5_STAGE2)} +F8={len(F8_COLS)} | "
          f"{why}", flush=True)
    lf = load_unison_long() if need_pstop else None
    return C2Context(s4=s4, use_physics=use_phys, unison_lf=lf, cache_meta=meta)


def run_cycle2_features(only: Optional[Sequence[str]] = None, seeds: Sequence[int] = DEFAULT_SEEDS,
                        force: bool = False, smoke: bool = False, selftest: bool = False,
                        rebuild_base: bool = False, rebuild_cache: bool = False) -> Dict[str, object]:
    _ensure_dirs()
    if selftest:
        cache, meta = load_or_build_f5f8_cache(rebuild_cache)
        st = run_selftest(cache, meta, load_unison_long())
        ck = _load_ckpt()
        ck["meta"]["e017_selftest"] = {**st, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        _atomic_json(RESULT_JSON_PATH, ck)
        return {"selftest": st}

    default = SMOKE_KEYS if smoke else ALL_EXP_KEYS
    selected = [k for k in ALL_EXP_KEYS if k in (only or default)]
    need_pstop = any(EXP_SPECS[k][0].pstop for k in selected)

    if smoke:
        seeds = tuple(seeds)[:1]
        c2 = _build_c2_context(seeds, rebuild_base, rebuild_cache, True, smoke=True)
        run_selftest(load_or_build_f5f8_cache(False)[0], c2.cache_meta, c2.unison_lf)
        for key in selected:
            c2.diag.clear()
            spec, desc = EXP_SPECS[key]
            t0 = time.perf_counter()
            res = run_gate_a_only(c2.s4.bctx.base, c2.s4.bctx.outage_flags, make_fp_c2(c2, spec),
                                  f"{key}: {desc}")
            print(f"[SMOKE done] {key} in {time.perf_counter() - t0:.1f}s | Gate A Clean = "
                  f"{res[CLEAN]['overall']['score']:.4f} | G3 Clean = "
                  f"{res[CLEAN]['per_group'][G3]['score']:.4f} (seed {seeds[0]}; checkpoint untouched)"
                  f" | diag={json.dumps(_diag_snapshot(c2), default=_json_default)[:600]}", flush=True)
        return {"smoke": True}

    ck = _load_ckpt()
    exps: Dict[str, object] = ck["experiments"]
    todo = [k for k in selected if force or k not in exps]
    for k in selected:
        if k not in todo:
            print(f"[skip] {k} already in {RESULT_JSON_PATH.name} (use --force)", flush=True)
    if todo:
        c2 = _build_c2_context(seeds, rebuild_base, rebuild_cache, need_pstop, smoke=False)
        ck["meta"]["e017"] = {"reference": f"{REF_KEY} ({STAGE4_JSON_PATH.name})",
                              "f5_cols": F5_STAGE2, "f8_cols": F8_COLS,
                              "pstop": {"fit_range": [PSTOP_FIT_LO, PSTOP_FIT_HI],
                                        "taper_lo": PSTOP_TAPER_LO, "regressor": "ws_ref (site median)"},
                              "cache_meta": c2.cache_meta}
        for key in todo:
            c2.diag.clear()
            spec, desc = EXP_SPECS[key]
            print(f"\n[start] {key}: {desc} | seeds={list(c2.s4.seeds)}", flush=True)
            t0 = time.perf_counter()
            res = run_dual_gate_experiment(c2.s4.bctx.base, c2.s4.bctx.outage_flags,
                                           make_fp_c2(c2, spec), f"{key}: {desc}")
            el = time.perf_counter() - t0
            res["holdout_pred"].to_parquet(OOFS_DIR / f"oof_{key}_holdout.parquet", index=False)
            res["cv_oof"].to_parquet(OOFS_DIR / f"oof_{key}_cv.parquet", index=False)
            exps[key] = {"gate_a": res["gate_a"], "gate_b": res["gate_b"],
                         "run_info": {"desc": desc, "spec": spec.__dict__,
                                      "use_physics": c2.use_physics, "seeds": list(c2.s4.seeds),
                                      "stage1_seed": c2.s4.seeds[0], "diag": _diag_snapshot(c2),
                                      "elapsed_sec": round(el, 1),
                                      "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}}
            _atomic_json(RESULT_JSON_PATH, ck)
            print(f"[done] {key} in {el:.1f}s | A Clean {_score(res, 'gate_a', CLEAN):.4f} | "
                  f"B Clean {_score(res, 'gate_b', CLEAN):.4f} | saved", flush=True)

    done = {k: exps[k] for k in ALL_EXP_KEYS if k in exps}
    if done:
        tbl = _table(done)
        print("\n" + tbl, flush=True)
        SUMMARY_MD_PATH.write_text(
            "# E017 (F5 / F8 / E017c) summary\n\nClean = excl_partial_outage; deltas vs "
            f"{REF_KEY}. Verdict = spec §5 gate (advisory; adoption by Main Lead).\n\n{tbl}\n",
            encoding="utf-8")
    return ck


def _split_list(vals: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not vals:
        return None
    return [x.strip() for v in vals for x in str(v).split(",") if x.strip()]


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cycle 2 E017 (F5/F8/E017c) with checkpoint/resume")
    p.add_argument("--only", nargs="+", default=None, help="e.g. E017a,E017b or E017a E017b")
    p.add_argument("--seeds", nargs="+", default=[",".join(map(str, DEFAULT_SEEDS))])
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke", action="store_true", help="selftest + Gate A only, first seed")
    p.add_argument("--selftest", action="store_true", help="F5/F8/p_stop guards, then exit")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--rebuild-base", action="store_true")
    a = p.parse_args(argv)
    a.only = _split_list(a.only)
    if a.only:
        bad = [k for k in a.only if k not in ALL_EXP_KEYS]
        if bad:
            p.error(f"unknown keys {bad}; choose from {list(ALL_EXP_KEYS)}")
    a.seeds = [int(s) for s in _split_list(a.seeds)]
    return a


# Adopted E017 feature contract for downstream Cycle 2 modules (smooth_ficr --features-c2, etc.)
E017_ADOPTED_COLS: List[str] = list(F5_STAGE1)  # E017a PASSED (+0.0049 A-Clean, +0.0020 B-Clean)


def add_cycle2_stateless_features(base: pd.DataFrame) -> pd.DataFrame:
    cache, _ = load_or_build_f5f8_cache(rebuild=False)
    return attach_f5f8(base, cache)


Cycle2FoldTransformer = FoldF5PCATransformer


if __name__ == "__main__":
    _a = _parse_args()
    run_cycle2_features(only=_a.only, seeds=_a.seeds, force=_a.force, smoke=_a.smoke,
                        selftest=_a.selftest, rebuild_base=_a.rebuild_base,
                        rebuild_cache=_a.rebuild_cache)
