"""Final 2025 training / prediction / submission for E016_bayes_global_2023fit.

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Locked ensemble (artifacts/stage5_ensemble.json, selected = E016_bayes_global_2023fit,
 weights + alpha fit on 2023 CV folds only, blind-validated on 2024):
     Gate A Full 0.6447 / Clean 0.6560 | Gate B Full 0.6389 / Clean 0.6521
     y_ens   = 0.80 * lgb_e014 + 0.15 * xgb_e015 + 0.05 * c2a_e011          (cat_e015 weight 0)
     y_final = clip(y_ens + 0.50 * (y_bayes_lgb_e014 - lgb_e014), 0, C_g)

 [0] Context  (TRAIN 2022-2024, all labelled hours)
       stage4_experiments._build_stage4_context(seeds)
         -> train_stage3_base.parquet (D026 cache) + F1/F2 (features.add_forecast_physics_features)
            + issue_dtm / F4 / F6 (stage4_experiments.add_stage4_stateless_features)
         -> outage_flags (D024/D025), scada_hourly_wind.parquet (SCADA: fold statistics and
            stage-1 TARGET only, never an input column; D008/D022)

 [1] build_test_stage4_base()  (TEST 2025, 8,760 h x 3 groups = 26,280 rows, no label)
       in : artifacts/test_long.parquet (grid means + mean vector WS + calendar + lead_time_h)
            test/ldaps_test.csv, test/gfs_test.csv  (raw, read-only)
            artifacts/grid_mapping.json -> per-group nearest LDAPS / GFS grid ids
       a. build_test_stage3_base: identical recipe to stage3_experiments.build_stage3_base
          (stage3_experiments._load_nearest_raw reused -> *_near columns + ws10/80/100_near)
       b. add_forecast_physics_features   F1 LDAPS density (D014) + F2 (t-1h, t] window (D002)
       c. add_stage4_stateless_features   issue_dtm (cross-checked vs test_long.lead_time_h),
                                          F4 stability, F6 within-run dynamics (groupby issue_dtm)
       d. guards: 26,280 unique (group, dtm) rows, timestamps == sample_submission, column set ==
          train base minus {target_kwh, capacity_factor} (+ forecast_id), no target column.
       NaN policy (I010, <= 3 LDAPS rows missing): forecast NaN is left as NaN -> GBDT native
          handling. Only init_score / margin inputs (v_hat, base_kwh) are forced finite
          (train-group median fallback, counted and logged).

 [2] prepare_full_fold(train 2022-2024, test 2025)   (one "outer fold": train -> test)
       a. _assert_fold_guards: target absent from test, timestamps disjoint
       b. FoldPhysicsTransformer.fit(train ONLY) -> rho_bar, ws_scale_g, PC_g
          (D014 LDAPS rho, D018 SCADA->label factor, D019 UNISON PC 2023Q1-Q3 only)
       c. F3DirectionalSpeedup.fit(train ONLY) -> f3_dir_speedup_factor, f3_v_dir_hub
       d. nested_stage1_wind (D022, inner 6-fold purged +-48h month blocks, seed = seeds[0]):
            train rows -> inner OOF v_hat ; test rows -> mean of the 6 inner models
            sigma_hat (group x disagreement quartile) -> base_kwh = smoothed PC_g (Gauss-Hermite)
       e. stage-2 training rows: D024/D025 outage removed + D028 y >= 0.10 C

 [3] Stage-2 models (seed-averaged; default seeds 42/2024/2026; --smoke: [42] + small trees)
       lgb_e014  LightGBM regression_l1 (D029) E-res pooled, init_score = base_kwh, F1-F6 features
       xgb_e015  XGBRegressor(reg:absoluteerror, device='cuda' [RTX 5060], hist,
                 enable_categorical, base_margin = base_kwh); additivity check
                 pred(base) - pred(0) == base (else margin-ignored -> base added, else Assert).
                 CUDA failure -> logged CPU fallback (D030 CUDA-first).
       c2a_e011  LightGBM pooled CF (C) L1 -> per-group fine-tune (A) via init_score
                 (E011 feature set = E010 / use_physics=True, fold physics from the same [2b] fit)

 [4] Bayes post-processing (E013 recipe applied to lgb_e014, fit on TRAIN rows only)
       inner 6-fold purged OOF of the lgb_e014 stage-2 over 2022-2024 (seeds[:1])
         -> residual pools BayesPostProcessor.fit (non-outage labelled rows)
         -> alpha_g = select_alpha_per_group on the same inner OOF (E013 parity: the E016
            'bayes_delta' was bayes_e013 - y0, and bayes_e013 already contained alpha_g)
       y_bayes_lgb = clip((1-alpha_g) * y0 + alpha_g * PP(y0), 0, C), y0 = lgb_e014(test)

 [5] Ensemble:  y_final = clip(0.80*lgb + 0.15*xgb + 0.05*c2a + 0.50*(y_bayes_lgb - lgb), 0, C)
       constants cross-checked against artifacts/stage5_ensemble.json (selected config).

 [6] Submission + verify_submission (6 checks, any failure -> AssertionError)
       submissions/final_submission.csv (utf-8-sig, index=False; --smoke -> _smoke_submission.csv)
       1) 8,760 rows, exact column list     2) forecast_id / forecast_kst_dtm == sample (string)
       3) NaN == 0, Inf == 0                 4) 0 <= pred <= C_g
       5) mean CF_g in [0.15, 0.55] (table vs 2022-2024 actual and baseline_submit.csv)
       6) monthly mean + distribution report -> artifacts/final_submission_report.md

 Leakage boundary summary
   - 2025 test rows never contribute to any fitted statistic (rho_bar, ws_scale, PC_g, F3 table,
     stage-1/2 models, sigma buckets, Bayes pools, alpha_g): all fit on 2022-2024 train rows.
   - SCADA is only a fold statistic / stage-1 target on train timestamps (LEFT merge, D008).
   - F2 lag / F6 within-run dynamics are computed separately on train and test frames
     (no cross-period lag); test F2 at 2025-01-01 01:00 uses the standard no-previous fallback.
   - Ensemble weights / damped alpha were selected on 2023 CV OOF only (stage5, D020 blind).

 Applied decisions: D001 D002 D004 D007 D008 D009 D014 D018 D019 D020 D022 D024 D025 D026
                    D028 D029 D030 D031 D032

 Run:
   python -m src.train_predict --smoke                  # pre-flight: 1 seed, small trees
   python -m src.train_predict                          # final: seeds 42 2024 2026
   python -m src.train_predict --seeds 42 7 --output C:\\WIndAi\\submissions\\try.csv
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CAPACITY_KWH,
    GFS_TEST_PATH,
    LDAPS_TEST_PATH,
    ROOT_DIR,
    SAMPLE_SUBMISSION_PATH,
    SUBMISSIONS_DIR,
    TARGET_COLS,
)
from src.features import (
    FORECAST_PHYSICS_COLS,
    FoldPhysicsTransformer,
    add_forecast_physics_features,
    feature_list,
    smooth_power_curve,
)
from src.stage3_batch2 import (
    FINETUNE_OVERRIDE,
    STAGE2_ERES_COLS,
    _as_init_score,
    _assert_fold_guards,
    _cat_feature_arg,
    _disagreement,
    _finalize,
    _group_weights,
    _lgb_params,
    _model_kwargs,
    _outage_mask,
    _with_categoricals,
    inner_purged_month_blocks,
    nested_stage1_wind,
)
from src.stage3_experiments import (
    CAL_COLS,
    KEY_COLS,
    MEAN_VEC_WS_COLS,
    NON_FEATURE_COLS,
    _filter_train_fold,
    _load_nearest_raw,
)
from src.stage4_experiments import (
    DEFAULT_SEEDS,
    F3_COLS,
    F46_COLS,
    ISSUE_COL,
    XGB_PARAMS,
    BayesPostProcessor,
    F3DirectionalSpeedup,
    Stage4Context,
    _build_stage4_context,
    _dedupe,
    _resolve_additive,
    add_stage4_stateless_features,
    select_alpha_per_group,
    selftest_bayes_point,
)

# ---------------------------------------------------------------------------
# 0. Constants
# ---------------------------------------------------------------------------

TEST_LONG_PATH = ARTIFACTS_DIR / "test_long.parquet"
GRID_MAPPING_PATH = ARTIFACTS_DIR / "grid_mapping.json"
STAGE5_JSON_PATH = ARTIFACTS_DIR / "stage5_ensemble.json"
BASELINE_SUBMIT_PATH = ROOT_DIR / "baseline_submit.csv"

FINAL_SUBMISSION_PATH = SUBMISSIONS_DIR / "final_submission.csv"
SMOKE_SUBMISSION_PATH = SUBMISSIONS_DIR / "_smoke_submission.csv"
REPORT_PATH = ARTIFACTS_DIR / "final_submission_report.md"
SMOKE_REPORT_PATH = ARTIFACTS_DIR / "_smoke_final_submission_report.md"
RUN_JSON_PATH = ARTIFACTS_DIR / "final_predict_run.json"
SMOKE_RUN_JSON_PATH = ARTIFACTS_DIR / "_smoke_final_predict_run.json"
COMPONENTS_PATH = ARTIFACTS_DIR / "test_pred_components.parquet"
SMOKE_COMPONENTS_PATH = ARTIFACTS_DIR / "_smoke_test_pred_components.parquet"

SELECTED_KEY = "E016_bayes_global_2023fit"
ENSEMBLE_WEIGHTS: Dict[str, float] = {"lgb_e014": 0.80, "xgb_e015": 0.15, "c2a_e011": 0.05}
BAYES_DAMP_ALPHA = 0.50
BAYES_INNER_SEEDS = 1            # E013 parity: inner stage-2 OOF uses seeds[:1]

N_TEST_HOURS = 8760
SUB_COLS = ["forecast_id", "forecast_kst_dtm", *TARGET_COLS]
CF_RANGE = (0.15, 0.55)
TARGET_DROP = ("target_kwh", "capacity_factor")

SMOKE_TREES = 120                # --smoke: stage-2 / C trees
SMOKE_FT_TREES = 60              # --smoke: C->A fine-tune trees


@dataclass
class RunConfig:
    seeds: Tuple[int, ...]
    smoke: bool
    lgb_override: Dict[str, object] = field(default_factory=dict)
    xgb_override: Dict[str, object] = field(default_factory=dict)
    ft_override: Dict[str, object] = field(default_factory=dict)

    @classmethod
    def make(cls, seeds: Sequence[int], smoke: bool) -> "RunConfig":
        seeds = tuple(int(s) for s in seeds)
        if smoke:
            return cls(seeds=seeds[:1], smoke=True,
                       lgb_override={"n_estimators": SMOKE_TREES},
                       xgb_override={"n_estimators": SMOKE_TREES},
                       ft_override={"n_estimators": SMOKE_FT_TREES})
        return cls(seeds=seeds, smoke=False)


# ---------------------------------------------------------------------------
# 1. 2025 test feature pipeline (train-identical schema)
# ---------------------------------------------------------------------------

def _grid_ids() -> Tuple[Dict[str, int], Dict[str, int]]:
    gm = json.loads(GRID_MAPPING_PATH.read_text(encoding="utf-8"))
    ldaps = {g: int(gm["groups"][g]["ldaps_nearest_id"]) for g in TARGET_COLS}
    gfs = {g: int(gm["groups"][g]["gfs_nearest_id"]) for g in TARGET_COLS}
    return ldaps, gfs


def build_test_stage3_base(test_long: pd.DataFrame) -> pd.DataFrame:
    """Same recipe as stage3_experiments.build_stage3_base, but on 2025 test (no target)."""
    for c in TARGET_DROP:
        assert c not in test_long.columns, f"test_long unexpectedly has '{c}'"
    ldaps_ids, gfs_ids = _grid_ids()
    print(f"[test] nearest grids LDAPS={ldaps_ids} GFS={gfs_ids}", flush=True)

    mean_cols = [c for c in test_long.columns
                 if (c.startswith("ldaps_") or c.startswith("gfs_")) and c not in NON_FEATURE_COLS]
    miss_ws = [c for c in MEAN_VEC_WS_COLS if c not in mean_cols]
    miss_cal = [c for c in CAL_COLS if c not in test_long.columns]
    if miss_ws or miss_cal:
        raise KeyError(f"test_long missing mean WS {miss_ws} / calendar {miss_cal}")

    base = test_long[["forecast_id", "forecast_kst_dtm", "group_id", *CAL_COLS, *mean_cols]].copy()
    base["forecast_kst_dtm"] = pd.to_datetime(base["forecast_kst_dtm"])
    base["capacity_kwh"] = base["group_id"].map(CAPACITY_KWH).astype(np.float64)

    ldaps_near = _load_nearest_raw(LDAPS_TEST_PATH, "ldaps", list(ldaps_ids.values()))
    gfs_near = _load_nearest_raw(GFS_TEST_PATH, "gfs", list(gfs_ids.values()))

    parts = []
    for g in TARGET_COLS:
        sub = base[base["group_id"] == g]
        n0 = len(sub)
        sub = sub.merge(
            ldaps_near[ldaps_near["grid_id"] == ldaps_ids[g]].drop(columns=["grid_id"]),
            on="forecast_kst_dtm", how="left", validate="one_to_one",
        ).merge(
            gfs_near[gfs_near["grid_id"] == gfs_ids[g]].drop(columns=["grid_id"]),
            on="forecast_kst_dtm", how="left", validate="one_to_one",
        )
        assert len(sub) == n0, f"Row count changed during nearest-grid merge for {g}"
        parts.append(sub)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["group_id", "forecast_kst_dtm"], kind="mergesort").reset_index(drop=True)


def build_test_stage4_base(train_base: pd.DataFrame,
                           sample: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """[1] test_long + raw test CSVs -> stage3 base -> F1/F2 -> issue_dtm/F4/F6 (train schema)."""
    test_long = pd.read_parquet(TEST_LONG_PATH)
    test_long["forecast_kst_dtm"] = pd.to_datetime(test_long["forecast_kst_dtm"])
    te = build_test_stage3_base(test_long)
    te = add_forecast_physics_features(te)
    te = add_stage4_stateless_features(te, train_long_path=TEST_LONG_PATH)

    # --- guards: shape / keys / timestamps ---
    assert len(te) == N_TEST_HOURS * len(TARGET_COLS), f"test rows {len(te)} != 26,280"
    assert not te.duplicated(KEY_COLS).any(), "Duplicated (forecast_kst_dtm, group_id) in test"
    if sample is None:
        sample = pd.read_csv(SAMPLE_SUBMISSION_PATH, encoding="utf-8-sig", dtype=str)
    s_dt = pd.to_datetime(sample["forecast_kst_dtm"]).to_numpy()
    for g in TARGET_COLS:
        t_dt = np.sort(te.loc[te["group_id"] == g, "forecast_kst_dtm"].to_numpy())
        assert np.array_equal(t_dt, np.sort(s_dt)), f"{g}: test timestamps != sample_submission"

    # --- guards: schema identical to train base (minus target, plus forecast_id) ---
    tr_cols = set(train_base.columns) - set(TARGET_DROP)
    te_cols = set(te.columns)
    missing, extra = sorted(tr_cols - te_cols), sorted(te_cols - tr_cols)
    assert not missing, f"Test base missing train columns: {missing[:20]}"
    assert extra == ["forecast_id"], f"Unexpected extra test columns: {extra}"
    for c in TARGET_DROP:
        assert c not in te.columns, f"LEAK: '{c}' in test base"
    bad_dtype = [c for c in tr_cols
                 if c not in ("forecast_kst_dtm", "group_id", ISSUE_COL, "manufacturer")
                 and pd.api.types.is_numeric_dtype(train_base[c])
                 and not pd.api.types.is_numeric_dtype(te[c])]
    assert not bad_dtype, f"Numeric train columns non-numeric in test: {bad_dtype[:10]}"

    n_nan = te.select_dtypes("number").isna().sum()
    n_nan = n_nan[n_nan > 0]
    print(f"[test] stage4 base {te.shape} | numeric cols with NaN: {len(n_nan)} "
          f"(max {int(n_nan.max()) if len(n_nan) else 0} rows; GBDT-native, I010)", flush=True)
    return te


# ---------------------------------------------------------------------------
# 2. Full-train (2022-2024) -> test (2025) fold preparation
# ---------------------------------------------------------------------------

@dataclass
class FullFold:
    tr_all: pd.DataFrame          # transformed train rows (+ v_hat / sigma / base_kwh)
    tr: pd.DataFrame              # stage-2 training rows (D024/D025 + D028)
    te: pd.DataFrame              # transformed test rows
    feats2: List[str]             # E014 / E015 stage-2 features
    feats_c2a: List[str]          # E011 features (use_physics=True)
    info: Dict[str, object]


def _finite_fallback(arr: np.ndarray, gid: np.ndarray, fallback: Dict[str, float],
                     tag: str) -> Tuple[np.ndarray, int]:
    out = np.asarray(arr, dtype=np.float64).copy()
    bad = ~np.isfinite(out)
    n_bad = int(bad.sum())
    if n_bad:
        for g in TARGET_COLS:
            m = bad & (gid == g)
            if m.any():
                fb = fallback.get(g, 0.0)
                out[m] = fb if np.isfinite(fb) else 0.0
        print(f"[WARN] {tag}: {n_bad} non-finite values -> train-group median fallback", flush=True)
    assert np.isfinite(out).all(), f"{tag}: still non-finite after fallback"
    return out, n_bad


def _group_median(values: np.ndarray, gid: np.ndarray) -> Dict[str, float]:
    res = {}
    for g in TARGET_COLS:
        v = values[(gid == g) & np.isfinite(values)]
        res[g] = float(np.median(v)) if len(v) else 0.0
    return res


def _safe_base_kwh(tf: FoldPhysicsTransformer, df: pd.DataFrame, v_hat: np.ndarray,
                   sigma: np.ndarray) -> np.ndarray:
    """stage3_batch2._eres_base_kwh without the hard assert (NaN handled by caller)."""
    dens = tf.density_factor(df["ldaps_rho_near"].to_numpy(dtype=np.float64))  # NaN rho -> 1.0
    v_eq = v_hat * dens
    s_eq = np.nan_to_num(sigma * dens, nan=0.0)
    out = np.full(len(df), np.nan, dtype=np.float64)
    gid = df["group_id"].to_numpy()
    for g in TARGET_COLS:
        m = gid == g
        if m.any():
            out[m] = smooth_power_curve(tf.power_curve(g), v_eq[m], s_eq[m])
    return out


def prepare_full_fold(ctx: Stage4Context, train_df: pd.DataFrame, test_df: pd.DataFrame,
                      stage1_seed: int) -> FullFold:
    """[2] Exactly stage4_experiments._eres_prepare(EresSpec(True, True, *)) with test as 'val'."""
    b = ctx.bctx
    _assert_fold_guards(train_df, test_df)
    tf = FoldPhysicsTransformer().fit(train_df, b.scada_hourly, b.outage_flags)
    tf.assert_disjoint(test_df)
    tr_all = tf.transform(train_df).reset_index(drop=True)
    te = tf.transform(test_df).reset_index(drop=True)
    f3 = F3DirectionalSpeedup().fit(train_df, b.scada_hourly, b.outage_flags)
    f3.assert_disjoint(test_df)
    tr_all, te = f3.transform(tr_all), f3.transform(te)

    feats1 = feature_list(b.base_feats, False)
    feats1 += [c for c in FORECAST_PHYSICS_COLS if c not in feats1]
    feats1 += [c for c in F46_COLS if c not in feats1]          # F3 is SCADA-fold -> stage-2 only
    t0 = time.perf_counter()
    s1 = nested_stage1_wind(b, tr_all, te, feats1, seed=stage1_seed)
    print(f"[stage1] nested 6-fold wind model done in {time.perf_counter() - t0:.1f}s", flush=True)

    g_tr, g_te = tr_all["group_id"].to_numpy(), te["group_id"].to_numpy()
    v_tr, nb_vtr = _finite_fallback(s1["v_hat_tr"], g_tr, {}, "v_hat(train)")
    v_med = _group_median(v_tr, g_tr)
    v_te, nb_vte = _finite_fallback(s1["v_hat_va"], g_te, v_med, "v_hat(test)")
    sig_med = _group_median(np.asarray(s1["sigma_tr"], dtype=np.float64), g_tr)
    sig_tr, _ = _finite_fallback(s1["sigma_tr"], g_tr, sig_med, "sigma(train)")
    sig_te, nb_ste = _finite_fallback(s1["sigma_va"], g_te, sig_med, "sigma(test)")

    base_tr_raw = _safe_base_kwh(tf, tr_all, v_tr, sig_tr)
    base_med = _group_median(base_tr_raw, g_tr)
    base_tr, nb_btr = _finite_fallback(base_tr_raw, g_tr, base_med, "base_kwh(train)")
    base_te, nb_bte = _finite_fallback(_safe_base_kwh(tf, te, v_te, sig_te), g_te, base_med,
                                       "base_kwh(test)")
    tr_all["v_hat"], te["v_hat"] = v_tr, v_te
    tr_all["v_hat_sigma"], te["v_hat_sigma"] = sig_tr, sig_te
    tr_all["base_kwh"], te["base_kwh"] = base_tr, base_te
    for d, nm in ((tr_all, "train"), (te, "test")):
        for c in STAGE2_ERES_COLS:
            assert np.isfinite(d[c].to_numpy(dtype=np.float64)).all(), f"non-finite {c} ({nm})"

    tr = _filter_train_fold(tr_all, b.outage_flags, truncate=True)    # D024/D025 + D028
    assert len(tr) > 1000, f"Stage-2 train rows too few: {len(tr)}"
    feats2 = _dedupe(feature_list(b.base_feats, True) + STAGE2_ERES_COLS + F3_COLS + F46_COLS)
    feats_c2a = feature_list(b.base_feats, True)
    for fl in (feats2, feats_c2a):
        assert not (set(fl) & set(TARGET_DROP)) and ISSUE_COL not in fl and "forecast_id" not in fl
        miss = [c for c in fl if c not in te.columns]
        assert not miss, f"Test frame missing features {miss[:10]}"

    info = {
        "n_train_all": int(len(tr_all)), "n_stage2_train": int(len(tr)), "n_test": int(len(te)),
        "n_feats1": len(feats1), "n_feats2": len(feats2), "n_feats_c2a": len(feats_c2a),
        "fold_physics": tf.fit_summary(), "f3": f3.info_,
        "nonfinite_fallbacks": {"v_hat_train": nb_vtr, "v_hat_test": nb_vte, "sigma_test": nb_ste,
                                "base_train": nb_btr, "base_test": nb_bte},
        "base_kwh_test_mean_over_C": {g: round(float(base_te[g_te == g].mean() / CAPACITY_KWH[g]), 4)
                                      for g in TARGET_COLS},
    }
    print(f"[fold] train_all={len(tr_all)} stage2_train={len(tr)} test={len(te)} | "
          f"feats1={len(feats1)} feats2={len(feats2)} c2a={len(feats_c2a)} | "
          f"base/C test={info['base_kwh_test_mean_over_C']}", flush=True)
    return FullFold(tr_all=tr_all, tr=tr, te=te, feats2=feats2, feats_c2a=feats_c2a, info=info)


# ---------------------------------------------------------------------------
# 3. Stage-2 model backends
# ---------------------------------------------------------------------------

def _eres_arrays(fit_df: pd.DataFrame, pred_df: pd.DataFrame, feats: Sequence[str]):
    X_tr = _with_categoricals(fit_df, feats)
    X_te = _with_categoricals(pred_df, feats)
    y = fit_df["target_kwh"].to_numpy(dtype=np.float64)
    w = _group_weights(fit_df["group_id"].to_numpy())
    base_tr = fit_df["base_kwh"].to_numpy(dtype=np.float64)
    base_te = pred_df["base_kwh"].to_numpy(dtype=np.float64)
    return X_tr, X_te, y, w, base_tr, base_te


def predict_lgb_eres(fit_df: pd.DataFrame, pred_df: pd.DataFrame, feats: Sequence[str],
                     seeds: Sequence[int], override: Dict[str, object]) -> np.ndarray:
    """lgb_e014: LightGBM L1, init_score = base_kwh; returns base-inclusive (unclipped) mean."""
    import lightgbm as lgb
    X_tr, X_te, y, w, base_tr, base_te = _eres_arrays(fit_df, pred_df, feats)
    cols, cat_arg = list(X_tr.columns), _cat_feature_arg(X_tr)
    preds = []
    for seed in seeds:
        m = lgb.LGBMRegressor(random_state=seed, **_model_kwargs(cols, _lgb_params(**override)))
        m.fit(X_tr, y, sample_weight=w, init_score=_as_init_score(base_tr), categorical_feature=cat_arg)
        preds.append(base_te + m.predict(X_te))      # predict() excludes init_score (E012 parity)
    return np.mean(preds, axis=0)


def predict_xgb_eres(fit_df: pd.DataFrame, pred_df: pd.DataFrame, feats: Sequence[str],
                     seeds: Sequence[int], override: Dict[str, object],
                     diag: List[Dict[str, object]]) -> np.ndarray:
    """xgb_e015: CUDA XGBoost reg:absoluteerror with base_margin = base_kwh (+ margin check)."""
    import xgboost as xgb
    X_tr, X_te, y, w, base_tr, base_te = _eres_arrays(fit_df, pred_df, feats)
    btr, bte = _as_init_score(base_tr), _as_init_score(base_te)
    params = {**XGB_PARAMS, **override}
    preds = []
    device = str(params.get("device", "cuda"))   # sticky: switches to 'cpu' after a CUDA failure
    for seed in seeds:
        err = None
        try:
            m = xgb.XGBRegressor(random_state=seed, **{**params, "device": device})
            m.fit(X_tr, y, sample_weight=w, base_margin=btr, verbose=False)
        except Exception as e:  # noqa: BLE001 - CUDA unavailable -> explicit, logged CPU fallback
            err = f"{type(e).__name__}: {e}"
            print(f"[WARN] XGBoost {device} failed ({err[:200]}) -> CPU fallback", flush=True)
            device = "cpu"
            m = xgb.XGBRegressor(random_state=seed, **{**params, "device": device})
            m.fit(X_tr, y, sample_weight=w, base_margin=btr, verbose=False)
        p_with = m.predict(X_te, base_margin=bte).astype(np.float64)
        p_zero = m.predict(X_te, base_margin=np.zeros_like(bte)).astype(np.float64)
        pred, mode = _resolve_additive(p_with, p_zero, bte, "xgb")
        diag.append({"seed": seed, "device": device, "margin_mode": mode, "error": err,
                     "n_estimators": params["n_estimators"], "xgb_version": xgb.__version__})
        preds.append(pred)
    return np.mean(preds, axis=0)


def predict_c2a(fit_df: pd.DataFrame, pred_df: pd.DataFrame, feats: Sequence[str],
                seeds: Sequence[int], c_override: Dict[str, object],
                ft_override: Dict[str, object]) -> np.ndarray:
    """c2a_e011: pooled CF L1 (C) -> per-group fine-tune (A) via init_score (E011 parity)."""
    import lightgbm as lgb
    X_tr = _with_categoricals(fit_df, feats)
    X_te = _with_categoricals(pred_df, feats)
    cols, cat_arg = list(X_tr.columns), _cat_feature_arg(X_tr)
    cap_tr = fit_df["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    cap_te = pred_df["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    y_cf = fit_df["target_kwh"].to_numpy(dtype=np.float64) / cap_tr
    w = _group_weights(fit_df["group_id"].to_numpy())
    g_tr, g_te = fit_df["group_id"].to_numpy(), pred_df["group_id"].to_numpy()
    ft_params = {**FINETUNE_OVERRIDE, **ft_override}

    p_seed = []
    for seed in seeds:
        mc = lgb.LGBMRegressor(random_state=seed, **_model_kwargs(cols, _lgb_params(**c_override)))
        mc.fit(X_tr, y_cf, sample_weight=w, categorical_feature=cat_arg)
        cf_tr, cf_te = mc.predict(X_tr), mc.predict(X_te)
        out = cf_te.copy()
        for g in TARGET_COLS:
            mt, mv = g_tr == g, g_te == g
            if not mv.any():
                continue
            if not mt.any():
                raise ValueError(f"Empty train rows for {g}")
            mf = lgb.LGBMRegressor(
                random_state=seed,
                **_model_kwargs(cols, _lgb_params(g3=(g == "kpx_group_3"), **ft_params)),
            )
            mf.fit(X_tr.loc[mt], y_cf[mt], init_score=_as_init_score(cf_tr[mt]),
                   categorical_feature=cat_arg)
            out[mv] = cf_te[mv] + mf.predict(X_te.loc[mv])
        p_seed.append(out * cap_te)
    return np.mean(p_seed, axis=0)


# ---------------------------------------------------------------------------
# 4. Bayes post-processing on lgb_e014 (train-only inner OOF)
# ---------------------------------------------------------------------------

def bayes_target_for_lgb(ctx: Stage4Context, fd: FullFold, y0_te: np.ndarray,
                         cfg: RunConfig) -> Tuple[np.ndarray, Dict[str, object]]:
    """E013 recipe: inner 6-fold purged OOF of lgb_e014 -> pools -> alpha_g -> y_bayes(test)."""
    b = ctx.bctx
    tr_all = fd.tr_all
    inner_seeds = cfg.seeds[:BAYES_INNER_SEEDS]
    y0_inner = np.full(len(tr_all), np.nan, dtype=np.float64)
    t0 = time.perf_counter()
    for k, (fit_m, val_m) in enumerate(inner_purged_month_blocks(tr_all["forecast_kst_dtm"])):
        fit_rows = _filter_train_fold(tr_all.loc[fit_m], b.outage_flags, truncate=True)
        if len(fit_rows) < 500:
            raise ValueError(f"Inner stage-2 fold {k} has only {len(fit_rows)} rows")
        pred_rows = tr_all.loc[val_m]
        y0_inner[val_m] = _finalize(
            predict_lgb_eres(fit_rows, pred_rows, fd.feats2, inner_seeds, cfg.lgb_override), pred_rows)
    assert np.isfinite(y0_inner).all(), "Inner stage-2 OOF incomplete"
    print(f"[bayes] inner 6-fold lgb_e014 OOF done in {time.perf_counter() - t0:.1f}s", flush=True)

    y_tr = tr_all["target_kwh"].to_numpy(dtype=np.float64)
    valid = np.isfinite(y_tr) & ~_outage_mask(tr_all, b.outage_flags)
    g_tr = tr_all["group_id"].to_numpy()
    d_tr = _disagreement(tr_all)
    n_valid = {g: int((valid & (g_tr == g)).sum()) for g in TARGET_COLS}
    pp = BayesPostProcessor().fit(g_tr[valid], y0_inner[valid], y_tr[valid], d_tr[valid], n_valid)

    yb_inner = pp.predict(g_tr[valid], y0_inner[valid], d_tr[valid])
    alphas, curves = select_alpha_per_group(g_tr[valid], y0_inner[valid], yb_inner, y_tr[valid])

    g_te = fd.te["group_id"].to_numpy()
    assert np.isfinite(y0_te).all(), "y0 (lgb_e014 test) non-finite"
    y_bayes_full = _finalize(pp.predict(g_te, y0_te, _disagreement(fd.te)), fd.te)
    a_te = pd.Series(g_te).map(alphas).to_numpy(dtype=np.float64)
    assert np.isfinite(a_te).all(), "alpha_g missing for a test group"
    y_bayes = _finalize((1.0 - a_te) * y0_te + a_te * y_bayes_full, fd.te)

    shift_c = {g: round(float(np.mean(y_bayes[g_te == g] - y0_te[g_te == g])) / CAPACITY_KWH[g], 5)
               for g in TARGET_COLS}
    inner_mae_c = {g: round(float(np.mean(np.abs((y_tr - y0_inner)[valid & (g_tr == g)])))
                            / CAPACITY_KWH[g], 5) for g in TARGET_COLS}
    info = {"alpha_g": alphas, "inner_score_by_alpha": curves, "inner_oof_mae_over_C": inner_mae_c,
            "test_mean_shift_over_C(before damp)": shift_c, "pp": pp.summary()}
    print(f"[bayes] alpha_g={alphas} | test mean shift/C (pre-damp)={shift_c} | "
          f"inner OOF MAE/C={inner_mae_c}", flush=True)
    return y_bayes, info


# ---------------------------------------------------------------------------
# 5. Ensemble config check + orchestration
# ---------------------------------------------------------------------------

def check_ensemble_constants() -> Dict[str, object]:
    """Cross-check hard-coded E016 constants vs artifacts/stage5_ensemble.json (if present)."""
    assert abs(sum(ENSEMBLE_WEIGHTS.values()) - 1.0) < 1e-9, "Ensemble weights must sum to 1"
    if not STAGE5_JSON_PATH.exists():
        print(f"[WARN] {STAGE5_JSON_PATH.name} not found -> using hard-coded E016 constants", flush=True)
        return {"checked": False}
    js = json.loads(STAGE5_JSON_PATH.read_text(encoding="utf-8"))
    assert js.get("selected") == SELECTED_KEY, f"stage5 selected={js.get('selected')} != {SELECTED_KEY}"
    cfg = js["results"][SELECTED_KEY]["config"]
    for g in TARGET_COLS:
        wmap = dict(zip(cfg["models"], cfg["weights"][g]))
        for mname, wv in wmap.items():
            exp = ENSEMBLE_WEIGHTS.get(mname, 0.0)
            assert abs(float(wv) - exp) < 1e-6, f"{g}/{mname}: json {wv} != code {exp}"
        assert abs(float(cfg["alpha"][g]) - BAYES_DAMP_ALPHA) < 1e-9, f"{g}: alpha mismatch"
    print(f"[config] E016 constants match {STAGE5_JSON_PATH.name}: {ENSEMBLE_WEIGHTS}, "
          f"alpha={BAYES_DAMP_ALPHA}", flush=True)
    return {"checked": True, "selected": SELECTED_KEY}


def train_and_predict_2025(cfg: RunConfig) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """[0]-[5] -> (long predictions incl. components, train base for CF reference, run info)."""
    t_all = time.perf_counter()
    cfg_check = check_ensemble_constants()
    if cfg.smoke:
        selftest_bayes_point()

    ctx = _build_stage4_context(cfg.seeds, rebuild_base=False)
    train_df = ctx.bctx.base
    test_df = build_test_stage4_base(train_df)
    fd = prepare_full_fold(ctx, train_df, test_df, stage1_seed=cfg.seeds[0])
    te = fd.te
    run: Dict[str, object] = {"seeds": list(cfg.seeds), "smoke": cfg.smoke,
                              "config_check": cfg_check, "fold": fd.info}

    t0 = time.perf_counter()
    lgb_p = _finalize(predict_lgb_eres(fd.tr, te, fd.feats2, cfg.seeds, cfg.lgb_override), te)
    print(f"[lgb_e014] done in {time.perf_counter() - t0:.1f}s", flush=True)

    t0 = time.perf_counter()
    xgb_diag: List[Dict[str, object]] = []
    xgb_p = _finalize(predict_xgb_eres(fd.tr, te, fd.feats2, cfg.seeds, cfg.xgb_override, xgb_diag), te)
    print(f"[xgb_e015] done in {time.perf_counter() - t0:.1f}s | devices="
          f"{sorted({d['device'] for d in xgb_diag})} margin={sorted({d['margin_mode'] for d in xgb_diag})}",
          flush=True)

    t0 = time.perf_counter()
    c2a_p = _finalize(predict_c2a(fd.tr, te, fd.feats_c2a, cfg.seeds, cfg.lgb_override,
                                  cfg.ft_override), te)
    print(f"[c2a_e011] done in {time.perf_counter() - t0:.1f}s", flush=True)

    y_bayes, bayes_info = bayes_target_for_lgb(ctx, fd, lgb_p, cfg)

    y_ens = (ENSEMBLE_WEIGHTS["lgb_e014"] * lgb_p + ENSEMBLE_WEIGHTS["xgb_e015"] * xgb_p
             + ENSEMBLE_WEIGHTS["c2a_e011"] * c2a_p)
    y_final = _finalize(y_ens + BAYES_DAMP_ALPHA * (y_bayes - lgb_p), te)
    assert np.isfinite(y_final).all(), "Non-finite final predictions"

    out = te[["forecast_id", "forecast_kst_dtm", "group_id"]].copy()
    out["lgb_e014"], out["xgb_e015"], out["c2a_e011"] = lgb_p, xgb_p, c2a_p
    out["bayes_lgb_e014"], out["y_ens"], out["pred_kwh"] = y_bayes, y_ens, y_final

    gid = out["group_id"].to_numpy()
    comp = {g: {c: round(float(out.loc[gid == g, c].mean() / CAPACITY_KWH[g]), 4)
                for c in ("lgb_e014", "xgb_e015", "c2a_e011", "bayes_lgb_e014", "y_ens", "pred_kwh")}
            for g in TARGET_COLS}
    print(f"[ensemble] mean CF per component: {comp}", flush=True)
    run.update({"xgb": xgb_diag, "bayes": bayes_info, "component_mean_cf": comp,
                "weights": ENSEMBLE_WEIGHTS, "bayes_damp_alpha": BAYES_DAMP_ALPHA,
                "elapsed_sec": round(time.perf_counter() - t_all, 1),
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    return out, train_df, run


# ---------------------------------------------------------------------------
# 6. Submission writing + 6-point verification
# ---------------------------------------------------------------------------

def make_submission(pred_long: pd.DataFrame, path: Path) -> pd.DataFrame:
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH, encoding="utf-8-sig", dtype=str)
    pl = pred_long.copy()
    pl["forecast_id"] = pl["forecast_id"].astype(str)
    wide = pl.pivot(index="forecast_id", columns="group_id", values="pred_kwh").reset_index()
    dt_map = pl.drop_duplicates("forecast_id").set_index("forecast_id")["forecast_kst_dtm"]

    sub = sample[["forecast_id", "forecast_kst_dtm"]].merge(wide, on="forecast_id", how="left",
                                                           validate="one_to_one")
    chk = pd.to_datetime(sub["forecast_kst_dtm"]).to_numpy()
    assert np.array_equal(chk, pd.to_datetime(sub["forecast_id"].map(dt_map)).to_numpy()), \
        "forecast_id -> forecast_kst_dtm mapping differs from sample_submission"
    for g in TARGET_COLS:
        v = np.round(sub[g].to_numpy(dtype=np.float64), 3)
        sub[g] = np.clip(v, 0.0, CAPACITY_KWH[g])
    sub = sub[SUB_COLS]
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[submit] wrote {path} ({len(sub)} rows)", flush=True)
    return sub


def _month_label(dt_str: pd.Series) -> pd.Series:
    """Label-window month (D002: hour 00:00 belongs to the previous day/month)."""
    return (pd.to_datetime(dt_str) - pd.Timedelta(hours=1)).dt.to_period("M").astype(str)


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                 else str(v) for v in row.to_numpy()]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def verify_submission(path: Path, report_path: Path,
                      train_cf: Optional[Dict[str, float]] = None,
                      run_info: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """6-point integrity check (AssertionError on any failure) + markdown report."""
    sub = pd.read_csv(path, encoding="utf-8-sig", dtype={"forecast_id": str, "forecast_kst_dtm": str})
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH, encoding="utf-8-sig", dtype=str)
    checks: Dict[str, str] = {}

    # 1) rows / columns
    assert len(sub) == N_TEST_HOURS, f"[1] rows {len(sub)} != {N_TEST_HOURS}"
    assert list(sub.columns) == SUB_COLS, f"[1] columns {list(sub.columns)} != {SUB_COLS}"
    checks["1_rows_columns"] = f"PASS ({len(sub)} rows, {SUB_COLS})"

    # 2) forecast_id / forecast_kst_dtm identical to sample
    assert sub["forecast_id"].equals(sample["forecast_id"]), "[2] forecast_id differs from sample"
    assert sub["forecast_kst_dtm"].equals(sample["forecast_kst_dtm"]), "[2] forecast_kst_dtm differs"
    checks["2_keys_match_sample"] = "PASS (100% identical strings, same order)"

    vals = sub[TARGET_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    # 3) NaN / Inf
    n_nan, n_inf = int(np.isnan(vals).sum()), int(np.isinf(vals).sum())
    assert n_nan == 0 and n_inf == 0, f"[3] NaN={n_nan}, Inf={n_inf}"
    checks["3_no_nan_inf"] = "PASS (NaN=0, Inf=0)"

    # 4) range [0, C_g]
    for j, g in enumerate(TARGET_COLS):
        lo, hi = float(vals[:, j].min()), float(vals[:, j].max())
        assert lo >= 0.0 and hi <= CAPACITY_KWH[g], f"[4] {g} range [{lo}, {hi}] outside [0, {CAPACITY_KWH[g]}]"
    checks["4_range"] = "PASS (all within [0, C_g])"

    # 5) mean CF plausibility + comparison table
    base = None
    if BASELINE_SUBMIT_PATH.exists():
        base = pd.read_csv(BASELINE_SUBMIT_PATH, encoding="utf-8-sig")
        ok = (len(base) == N_TEST_HOURS and "forecast_id" in base.columns
              and all(g in base.columns for g in TARGET_COLS))
        if ok:  # align row-by-row to the submission by forecast_id
            base["forecast_id"] = base["forecast_id"].astype(str)
            base = sub[["forecast_id"]].merge(base[["forecast_id", *TARGET_COLS]], on="forecast_id",
                                              how="left", validate="one_to_one")
            ok = not base[TARGET_COLS].isna().any().any()
        if not ok:
            print(f"[WARN] {BASELINE_SUBMIT_PATH.name} not alignable to submission -> comparison skipped")
            base = None
    cf_rows = {}
    for j, g in enumerate(TARGET_COLS):
        C = CAPACITY_KWH[g]
        cf = float(vals[:, j].mean() / C)
        cf_rows[g] = {
            "final_cf": cf,
            "train_2022_2024_actual_cf": float(train_cf[g]) if train_cf else np.nan,
            "baseline_submit_cf": float(base[g].mean() / C) if base is not None else np.nan,
            "in_range": "PASS" if CF_RANGE[0] <= cf <= CF_RANGE[1] else "FAIL",
        }
    cf_tab = pd.DataFrame(cf_rows).T
    cf_tab.index.name = "group"
    print("\n[verify] mean capacity factor comparison\n" + cf_tab.to_string(), flush=True)
    bad = [g for g, r in cf_rows.items() if r["in_range"] != "PASS"]
    assert not bad, f"[5] mean CF outside {CF_RANGE} for {bad}"
    checks["5_cf_range"] = f"PASS (all mean CF in {CF_RANGE})"

    # 6) monthly + distribution report
    month = _month_label(sub["forecast_kst_dtm"])
    mon = pd.DataFrame({g: sub.groupby(month)[g].mean() for g in TARGET_COLS})
    if base is not None:
        bmon = pd.DataFrame({g: base.groupby(month.to_numpy())[g].mean() for g in TARGET_COLS})
        for g in TARGET_COLS:
            mon[f"{g}_baseline"] = bmon[g]
            mon[f"{g}_ratio"] = mon[g] / bmon[g].replace(0, np.nan)
    mon.index.name = "label_month"

    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    dist_rows = {}
    for j, g in enumerate(TARGET_COLS):
        C = CAPACITY_KWH[g]
        srcs = [("final", vals[:, j])]
        if base is not None:
            srcs.append(("baseline", base[g].to_numpy(dtype=np.float64)))
        for nm, v in srcs:
            r = {f"p{int(q * 100):02d}/C": float(np.quantile(v, q) / C) for q in qs}
            r["mean/C"] = float(v.mean() / C)
            r["share>=0.1C"] = float((v >= 0.1 * C).mean())
            r["share==0"] = float((v <= 0.0).mean())
            dist_rows[f"{g} {nm}"] = r
    dist = pd.DataFrame(dist_rows).T
    dist.index.name = "series"
    corr = {}
    if base is not None:
        corr = {g: round(float(np.corrcoef(vals[:, j], base[g].to_numpy(dtype=np.float64))[0, 1]), 4)
                for j, g in enumerate(TARGET_COLS)}
    checks["6_report"] = f"PASS ({report_path})"

    lines = [
        "# Final Submission Report (E016_bayes_global_2023fit)",
        "",
        f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Submission: `{path}`",
        f"- Ensemble: y = clip(0.80 lgb_e014 + 0.15 xgb_e015 + 0.05 c2a_e011 + "
        f"{BAYES_DAMP_ALPHA:.2f} (bayes_lgb - lgb), 0, C)",
    ]
    if run_info:
        lines += [f"- Seeds: {run_info.get('seeds')} | smoke: {run_info.get('smoke')} | "
                  f"elapsed: {run_info.get('elapsed_sec')} s",
                  f"- XGB devices / margin: "
                  f"{sorted({d['device'] for d in run_info.get('xgb', [])})} / "
                  f"{sorted({d['margin_mode'] for d in run_info.get('xgb', [])})}",
                  f"- Bayes alpha_g (inner): {run_info.get('bayes', {}).get('alpha_g')}",
                  f"- Non-finite fallbacks: {run_info.get('fold', {}).get('nonfinite_fallbacks')}"]
    lines += ["", "## Integrity checks", ""] + [f"- {k}: {v}" for k, v in checks.items()]
    lines += ["", "## Mean capacity factor", "", _md_table(cf_tab)]
    if run_info and run_info.get("component_mean_cf"):
        comp = pd.DataFrame(run_info["component_mean_cf"]).T
        comp.index.name = "group"
        lines += ["", "## Component mean CF (test 2025)", "", _md_table(comp)]
    lines += ["", "## Monthly mean generation [kWh] (label month)", "", _md_table(mon, "{:.1f}")]
    lines += ["", "## Distribution (fraction of capacity)", "", _md_table(dist)]
    if corr:
        lines += ["", f"- Pearson corr(final, baseline_submit): {corr}"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[verify] all 6 checks PASS -> report {report_path}", flush=True)
    return {"checks": checks, "cf": cf_rows, "corr_vs_baseline": corr}


# ---------------------------------------------------------------------------
# 7. Driver
# ---------------------------------------------------------------------------

def run(seeds: Sequence[int] = DEFAULT_SEEDS, smoke: bool = False,
        output: Optional[str] = None) -> Dict[str, object]:
    cfg = RunConfig.make(seeds, smoke)
    out_path = Path(output) if output else (SMOKE_SUBMISSION_PATH if smoke else FINAL_SUBMISSION_PATH)
    report_path = SMOKE_REPORT_PATH if smoke else REPORT_PATH
    print(f"[run] seeds={list(cfg.seeds)} smoke={smoke} -> {out_path}", flush=True)

    pred_long, train_df, run_info = train_and_predict_2025(cfg)
    (SMOKE_COMPONENTS_PATH if smoke else COMPONENTS_PATH).parent.mkdir(parents=True, exist_ok=True)
    pred_long.to_parquet(SMOKE_COMPONENTS_PATH if smoke else COMPONENTS_PATH, index=False)

    make_submission(pred_long, out_path)
    y = train_df["target_kwh"].to_numpy(dtype=np.float64)
    gid = train_df["group_id"].to_numpy()
    train_cf = {g: float(np.nanmean(y[gid == g]) / CAPACITY_KWH[g]) for g in TARGET_COLS}
    ver = verify_submission(out_path, report_path, train_cf=train_cf, run_info=run_info)

    run_info.update({"output": str(out_path), "report": str(report_path), "verify": ver})
    rj = SMOKE_RUN_JSON_PATH if smoke else RUN_JSON_PATH
    tmp = rj.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(run_info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(rj)
    print(f"[done] {out_path} | run info {rj.name} | {run_info['elapsed_sec']} s", flush=True)
    return run_info


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E016 final 2022-2024 retrain -> 2025 submission")
    p.add_argument("--smoke", action="store_true",
                   help="D030 pre-flight: first seed only + small trees, writes _smoke_* outputs")
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
                   help="Stage-2 seeds to average (default: 42 2024 2026); stage-1 uses the first")
    p.add_argument("--output", type=str, default=None,
                   help="Submission CSV path (default: submissions/final_submission.csv)")
    return p.parse_args(argv)


if __name__ == "__main__":
    _a = _parse_args()
    run(seeds=_a.seeds, smoke=_a.smoke, output=_a.output)
