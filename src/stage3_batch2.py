"""Stage 3 Batch 2 Experiments: E010 (F1+F2 physics), E011 (C->A transfer), E012 (E-res pooled).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference baseline: E009_lgb_l1 (artifacts/stage3_batch1.json)
                     Gate A Clean 0.6334 / Gate B Clean 0.6280   (Clean = excl_partial_outage)

 [0] Load      train_long, outage_flags (validate.load_preprocessed), stage3 base (D026 cache),
               scada_hourly_wind.parquet (SCADA: fold statistics / stage-1 TARGET only, D008)
 [1] Features  base_feats = get_stage3_feature_cols(base)        (exact E009 feature set)
               base      += add_forecast_physics_features(base)   (F1 rho, F2 win/ramp; stateless,
                                                                   forecast-only -> safe pre-split)
 [2] Harness   src.validate.run_dual_gate_experiment(base, flags, fit_predict, name)
               Gate A 2024 holdout + Gate B purged(+-48h) 12-fold (D020); val_df has NO target.
 [3] Inside every fit_predict(train_df, val_df):
       a. leak guards: target absent from val_df, train/val timestamps disjoint
       b. FoldPhysicsTransformer.fit(train_df ONLY) -> rho_bar, ws_scale_g, PC_g (D014/D018/D019)
          + assert_disjoint(val_df) ; transform(train), transform(val)
       c. train-fold filter: D024/D025 outage rows removed, D028 y >= 0.1C truncation
       d. model with D029 objective regression_l1, seeds averaged (default 42/2024/2026)
 [4] Experiments (single change each, D009):
     E010_lgb_f1f2  E009 per-group L1 LGBM + F1/F2 + fold physics features,
                    monotone +1 on v_eq_cap18 / p_exp_kwh / p_exp_win_kwh is DISABLED: LightGBM
                    4.7.0 rejects monotone_constraints with regression_l1 (_model_kwargs drops it)
     E011_c_to_a    Pooled C: CF=y/C, L1, w_g=(N_max/N_g)^0.5, group_id/manufacturer categorical
                    -> per-group fine-tune (init_score = C prediction, lr 0.015, 250 trees).
                    Feature set auto-selected: E010 features iff E010 beats E009 on Gate A Clean
                    OR Gate B Clean, otherwise E009 base features.
     E012_eres_pooled  Strict Nested OOF (D022) inside each OUTER train fold:
                    stage-1 SCADA wind L1 LGBM (VESTAS+UNISON pooled, turbine_type, outage rows
                    excluded from fit) over 6-fold purged(+-48h) month blocks
                      train rows -> inner OOF v_hat ; val rows -> mean of the 6 inner models
                    sigma_hat(x) = std of inner-OOF wind residuals per group x disagreement quartile
                    base_kwh = smooth_power_curve(PC_g, v_hat_eq, sigma_eq)    (Gauss-Hermite 7)
                    stage-2 pooled L1 LGBM, kWh scale, init_score=base_kwh, group_id cat, w_g.
 [5] Checkpoint artifacts/stage3_batch2.json (atomic) + oof_{key}_{holdout,cv}.parquet per exp;
               skip already-finished keys unless --force.
 [6] --smoke    Gate A only, 1 seed, nothing written to the checkpoint (D030 pre-flight check).

 Leakage boundary summary
   - SCADA is never a model input column. It enters only (i) fold statistics fit on train_df
     timestamps (LEFT merge from train_df) and (ii) stage-1 wind TARGET on train_df rows.
   - Validation rows receive v_hat only from models whose fit rows are all train_df rows.
   - No early stopping (fixed rounds) -> validation never influences training.

 Applied decisions: D001 D002 D008 D014 D018 D019 D020 D022 D024 D025 D026 D028 D029 D030

 Run:
   python -m src.stage3_batch2 --smoke                    # pre-flight (Gate A, 1 seed)
   python -m src.stage3_batch2                            # all, 3 seeds, resume
   python -m src.stage3_batch2 --only E011_c_to_a --force
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CAPACITY_KWH,
    GROUP_MANUFACTURER,
    PURGE_HOURS,
    TARGET_COLS,
)
from src.features import (
    FOLD_PHYSICS_COLS,
    FORECAST_PHYSICS_COLS,
    GROUP_SCADA_COLS,
    MONOTONE_INC_COLS,
    FoldPhysicsTransformer,
    add_forecast_physics_features,
    feature_list,
    smooth_power_curve,
)
from src.metrics import format_metrics_summary
from src.stage3_experiments import (
    KEY_COLS,
    RESULT_JSON_PATH as BATCH1_JSON_PATH,
    _filter_train_fold,
    get_stage3_feature_cols,
    load_or_build_stage3_base,
)
from src.validate import (
    _evaluate_with_dual_outage,
    load_preprocessed,
    make_holdout_split,
    run_dual_gate_experiment,
)

# ---------------------------------------------------------------------------
# 0. Constants
# ---------------------------------------------------------------------------

RESULT_JSON_PATH = ARTIFACTS_DIR / "stage3_batch2.json"
SCADA_HOURLY_PATH = ARTIFACTS_DIR / "scada_hourly_wind.parquet"
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)
ALL_EXP_KEYS: Tuple[str, ...] = ("E010_lgb_f1f2", "E011_c_to_a", "E012_eres_pooled")
REF_KEY = "E009_lgb_l1"
CLEAN = "excl_partial_outage"
TARGET_DROP = ("target_kwh", "capacity_factor")

GROUP_W_GAMMA = 0.5
INNER_N_SPLITS = 6
SIGMA_N_QUANTILES = 4
SIGMA_MIN_COUNT = 30

CAT_GROUP = "group_cat"
CAT_MANUF = "manufacturer_cat"
STAGE1_EXTRA = "turbine_type"  # 0 = VESTAS, 1 = UNISON
STAGE2_ERES_COLS = ["v_hat", "v_hat_sigma", "base_kwh"]

FitPredictFn = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


# ---------------------------------------------------------------------------
# 1. LightGBM parameter sets (E009-identical where applicable)
# ---------------------------------------------------------------------------

def _lgb_params(g3: bool = False, **override: object) -> Dict[str, object]:
    """E009_lgb_l1 parameters (D029 regression_l1); G3 gets stronger regularisation."""
    params: Dict[str, object] = dict(
        objective="regression_l1",
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=15 if g3 else 31,
        min_child_samples=80 if g3 else 50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        n_jobs=-1,
        verbose=-1,
    )
    params.update(override)
    return params


FINETUNE_OVERRIDE = dict(learning_rate=0.015, n_estimators=250)
STAGE1_OVERRIDE = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=50)


def _monotone(cols: Sequence[str]) -> List[int]:
    return [1 if c in MONOTONE_INC_COLS else 0 for c in cols]


# LightGBM 4.7.0 does not support monotone_constraints with regression_l1 (and other
# non-smooth objectives: quantile / huber also reject them) -> raises LightGBMError.
# For those objectives the constraint is NOT passed; the physics features
# (v_eq_cap18 / v_eq_excess18 / p_exp_kwh / p_exp_win_kwh) are still used, unconstrained.
_MONOTONE_UNSUPPORTED_OBJECTIVES = {"regression_l1", "l1", "mae", "mean_absolute_error",
                                    "quantile", "huber"}


def _model_kwargs(cols: Sequence[str], params: Dict[str, object]) -> Dict[str, object]:
    """params + monotone_constraints only when the objective supports them."""
    kw = dict(params)
    if str(params.get("objective")) not in _MONOTONE_UNSUPPORTED_OBJECTIVES:
        mono = _monotone(cols)
        if any(mono):
            kw["monotone_constraints"] = mono
    return kw


def _cat_feature_arg(X: pd.DataFrame) -> object:
    """Explicit categorical columns (pandas category dtype) instead of relying on 'auto'."""
    cats = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
    return cats if cats else "auto"


def _as_init_score(a: np.ndarray) -> np.ndarray:
    """init_score must be a finite contiguous float64 1-D array of the training length."""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64).ravel())
    assert np.isfinite(a).all(), "Non-finite init_score"
    return a


# ---------------------------------------------------------------------------
# 2. Shared fold utilities and leak guards
# ---------------------------------------------------------------------------

@dataclass
class BatchContext:
    base: pd.DataFrame            # stage3 base + forecast physics (F1/F2)
    outage_flags: pd.DataFrame
    scada_hourly: pd.DataFrame
    base_feats: List[str]         # exact E009 feature set
    seeds: Tuple[int, ...]


def _assert_fold_guards(train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    """Target invisible in val; train/val timestamps disjoint (harness gates are time splits)."""
    for c in TARGET_DROP:
        assert c not in val_df.columns, f"LEAK: '{c}' visible in val_df"
    tt = pd.to_datetime(train_df["forecast_kst_dtm"]).to_numpy()
    vt = pd.to_datetime(val_df["forecast_kst_dtm"]).to_numpy()
    assert not np.isin(vt, tt).any(), "LEAK: train/val share timestamps"


def _with_categoricals(df: pd.DataFrame, feats: Sequence[str]) -> pd.DataFrame:
    """feats + fixed-category group_id / manufacturer columns (same categories in every fold)."""
    X = df[list(feats)].copy()
    X[CAT_GROUP] = pd.Categorical(df["group_id"].to_numpy(), categories=list(TARGET_COLS))
    manuf = df["group_id"].map(GROUP_MANUFACTURER).to_numpy()
    X[CAT_MANUF] = pd.Categorical(manuf, categories=sorted(set(GROUP_MANUFACTURER.values())))
    assert not X[CAT_GROUP].isna().any(), "Unknown group_id"
    return X


def _group_weights(group_ids: np.ndarray, gamma: float = GROUP_W_GAMMA) -> np.ndarray:
    """w_g = (N_max / N_g)^gamma computed on the (filtered) training rows."""
    vc = pd.Series(group_ids).value_counts()
    n_max = float(vc.max())
    wmap = {g: (n_max / float(n)) ** gamma for g, n in vc.items()}
    return pd.Series(group_ids).map(wmap).to_numpy(dtype=np.float64)


def _prepare_fold(
    ctx: BatchContext,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    use_physics: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], Optional[FoldPhysicsTransformer]]:
    """Returns (train_all_transformed, train_filtered, val_transformed, feats, transformer)."""
    _assert_fold_guards(train_df, val_df)
    tf: Optional[FoldPhysicsTransformer] = None
    tr_all, va = train_df, val_df
    if use_physics:
        tf = FoldPhysicsTransformer().fit(train_df, ctx.scada_hourly, ctx.outage_flags)
        tf.assert_disjoint(val_df)
        tr_all = tf.transform(train_df)
        va = tf.transform(val_df)
    feats = feature_list(ctx.base_feats, use_physics)
    tr = _filter_train_fold(tr_all, ctx.outage_flags, truncate=True)  # D024/D025 + D028
    assert len(tr) > 0, "Empty filtered train fold"
    return tr_all, tr, va, feats, tf


def _finalize(preds: np.ndarray, val_df: pd.DataFrame) -> np.ndarray:
    cap = val_df["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    assert np.isfinite(preds).all(), "Non-finite predictions"
    return np.clip(preds, 0.0, cap)


# ---------------------------------------------------------------------------
# 3. E010: per-group L1 LGBM + F1/F2 physics + monotone constraints
# ---------------------------------------------------------------------------

def make_fp_e010(ctx: BatchContext) -> FitPredictFn:
    import lightgbm as lgb

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        _, tr, va, feats, _ = _prepare_fold(ctx, train_df, val_df, use_physics=True)
        preds = np.zeros(len(va), dtype=np.float64)
        for g in TARGET_COLS:
            va_mask = (va["group_id"] == g).to_numpy()
            if not va_mask.any():
                continue
            tr_g = tr[tr["group_id"] == g]
            if len(tr_g) == 0:
                raise ValueError(f"Empty train fold for {g}")
            y = tr_g["target_kwh"].to_numpy(dtype=np.float64)
            p_seed = []
            for seed in ctx.seeds:
                m = lgb.LGBMRegressor(random_state=seed,
                                      **_model_kwargs(feats, _lgb_params(g3=(g == "kpx_group_3"))))
                m.fit(tr_g[feats], y)
                p_seed.append(m.predict(va.loc[va_mask, feats]))
            preds[va_mask] = np.mean(p_seed, axis=0)
        return _finalize(preds, va)

    return fit_predict


# ---------------------------------------------------------------------------
# 4. E011: pooled CF model (C) -> per-group fine-tune (A) via init_score
# ---------------------------------------------------------------------------

def make_fp_e011(ctx: BatchContext, use_physics: bool) -> FitPredictFn:
    import lightgbm as lgb

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        _, tr, va, feats, _ = _prepare_fold(ctx, train_df, val_df, use_physics=use_physics)
        X_tr = _with_categoricals(tr, feats)
        X_va = _with_categoricals(va, feats)
        cols = list(X_tr.columns)
        cat_arg = _cat_feature_arg(X_tr)
        cap_tr = tr["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
        cap_va = va["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
        y_cf = tr["target_kwh"].to_numpy(dtype=np.float64) / cap_tr
        w = _group_weights(tr["group_id"].to_numpy())
        g_tr = tr["group_id"].to_numpy()
        g_va = va["group_id"].to_numpy()

        p_seed = []
        for seed in ctx.seeds:
            # --- C: pooled capacity-factor model ---
            mc = lgb.LGBMRegressor(random_state=seed, **_model_kwargs(cols, _lgb_params()))
            mc.fit(X_tr, y_cf, sample_weight=w, categorical_feature=cat_arg)
            cf_tr = mc.predict(X_tr)
            cf_va = mc.predict(X_va)
            # --- A: per-group fine-tune continuing from C ---
            out = cf_va.copy()
            for g in TARGET_COLS:
                mt, mv = g_tr == g, g_va == g
                if not mv.any():
                    continue
                if not mt.any():
                    raise ValueError(f"Empty train fold for {g}")
                mf = lgb.LGBMRegressor(
                    random_state=seed,
                    **_model_kwargs(cols, _lgb_params(g3=(g == "kpx_group_3"), **FINETUNE_OVERRIDE)),
                )
                # init_score set -> LightGBM skips boost_from_average and continues from C
                mf.fit(X_tr.loc[mt], y_cf[mt], init_score=_as_init_score(cf_tr[mt]),
                       categorical_feature=cat_arg)
                out[mv] = cf_va[mv] + mf.predict(X_va.loc[mv])  # predict() excludes init_score
            p_seed.append(out * cap_va)
        return _finalize(np.mean(p_seed, axis=0), va)

    return fit_predict


# ---------------------------------------------------------------------------
# 5. E012: Strict Nested OOF stage-1 wind -> smoothed PC base -> pooled residual LGBM
# ---------------------------------------------------------------------------

def _label_month(dt: pd.Series) -> np.ndarray:
    """Month of the label window (t-1h, t] (D002: 00:00 belongs to the previous day/month)."""
    return (pd.to_datetime(dt) - pd.Timedelta(hours=1)).dt.to_period("M").astype(str).to_numpy()


def inner_purged_month_blocks(
    dt: pd.Series,
    n_splits: int = INNER_N_SPLITS,
    purge_hours: int = PURGE_HOURS,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """6 contiguous month blocks over the OUTER train fold, +-purge_hours purged from inner fit."""
    dtv = pd.to_datetime(dt).reset_index(drop=True)
    months = _label_month(dtv)
    uniq = np.array(sorted(set(months)))
    if len(uniq) < n_splits:
        raise ValueError(f"Only {len(uniq)} months for {n_splits} inner folds")
    purge = pd.Timedelta(hours=purge_hours)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for chunk in np.array_split(uniq, n_splits):
        va = np.isin(months, chunk)
        lo, hi = dtv[va].min(), dtv[va].max()
        fit = ~((dtv >= lo - purge) & (dtv <= hi + purge)).to_numpy()
        assert not (fit & va).any(), "Inner fold overlap"
        fit_t, va_t = dtv[fit], dtv[va]
        assert fit_t.empty or not np.isin(va_t.to_numpy(), fit_t.to_numpy()).any(), "Inner timestamp leak"
        splits.append((fit, va))
    cover = np.sum([v.astype(int) for _, v in splits], axis=0)
    assert np.all(cover == 1), "Inner CV must validate every outer-train row exactly once"
    return splits


def _scada_wind_target(train_df: pd.DataFrame, scada_hourly: pd.DataFrame) -> np.ndarray:
    """Group SCADA hourly mean wind for TRAIN rows only (stage-1 target, D008/D022)."""
    sc = scada_hourly.copy()
    sc["forecast_kst_dtm"] = pd.to_datetime(sc["forecast_kst_dtm"])
    keys = train_df[["forecast_kst_dtm", "group_id"]].reset_index(drop=True)
    m = keys.merge(sc, on="forecast_kst_dtm", how="left", validate="many_to_one")
    assert len(m) == len(keys)
    y = np.full(len(keys), np.nan, dtype=np.float64)
    for g in TARGET_COLS:
        mask = (m["group_id"] == g).to_numpy()
        y[mask] = m.loc[mask, GROUP_SCADA_COLS[g][0]].to_numpy(dtype=np.float64)
    return y


def _outage_mask(df: pd.DataFrame, outage_flags: pd.DataFrame) -> np.ndarray:
    m = df[KEY_COLS].reset_index(drop=True).merge(
        outage_flags[[*KEY_COLS, "is_full_outage", "is_partial_outage"]],
        on=KEY_COLS, how="left", validate="one_to_one",
    )
    return ((m["is_full_outage"].fillna(0) == 1) | (m["is_partial_outage"].fillna(0) == 1)).to_numpy()


def _stage1_X(df: pd.DataFrame, feats: Sequence[str]) -> pd.DataFrame:
    X = df[list(feats)].reset_index(drop=True).copy()
    X[STAGE1_EXTRA] = (df["group_id"].map(GROUP_MANUFACTURER) == "UNISON").astype(np.int8).to_numpy()
    return X


def _disagreement(df: pd.DataFrame) -> np.ndarray:
    """LDAPS-vs-GFS forecast disagreement (F7 proxy) used to bucket sigma_hat."""
    d = np.abs(df["ldaps_ws10_near"].to_numpy(dtype=np.float64) - df["gfs_ws100_near"].to_numpy(dtype=np.float64))
    alt = np.abs(df["ldaps_ws10_mean"].to_numpy(dtype=np.float64) - df["gfs_ws100_mean"].to_numpy(dtype=np.float64))
    return np.where(np.isfinite(d), d, alt)


def _fit_sigma_buckets(
    group_ids: np.ndarray, disagree: np.ndarray, resid: np.ndarray, ok: np.ndarray,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Per group: quartile edges of disagreement + residual std per bucket (train OOF only)."""
    table: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    for g in TARGET_COLS:
        m = ok & (group_ids == g) & np.isfinite(disagree) & np.isfinite(resid)
        if m.sum() < SIGMA_MIN_COUNT:
            raise ValueError(f"{g}: too few OOF residuals ({int(m.sum())}) for sigma_hat")
        overall = float(np.std(resid[m], ddof=1))
        edges = np.quantile(disagree[m], np.linspace(0, 1, SIGMA_N_QUANTILES + 1)[1:-1])
        b = np.searchsorted(edges, disagree[m], side="right")
        stds = np.full(SIGMA_N_QUANTILES, overall)
        for k in range(SIGMA_N_QUANTILES):
            rk = resid[m][b == k]
            if len(rk) >= SIGMA_MIN_COUNT:
                stds[k] = float(np.std(rk, ddof=1))
        table[g] = (edges, stds, overall)
    return table


def _apply_sigma(
    table: Dict[str, Tuple[np.ndarray, np.ndarray, float]], group_ids: np.ndarray, disagree: np.ndarray,
) -> np.ndarray:
    out = np.full(len(group_ids), np.nan, dtype=np.float64)
    for g, (edges, stds, overall) in table.items():
        m = group_ids == g
        if not m.any():
            continue
        d = disagree[m]
        b = np.searchsorted(edges, np.nan_to_num(d, nan=np.nanmedian(d) if np.isfinite(d).any() else 0.0),
                            side="right")
        out[m] = stds[b]
    return out


def nested_stage1_wind(
    ctx: BatchContext,
    tr_all: pd.DataFrame,
    va: pd.DataFrame,
    feats1: Sequence[str],
    seed: int,
) -> Dict[str, np.ndarray]:
    """D022 strict nested OOF for the stage-1 SCADA wind model inside ONE outer train fold.

    Returns v_hat / sigma for every row of tr_all (inner OOF) and va (mean of 6 inner models).
    """
    import lightgbm as lgb

    _assert_fold_guards(tr_all, va)
    y_ws = _scada_wind_target(tr_all, ctx.scada_hourly)            # SCADA: train rows only
    ok = np.isfinite(y_ws) & ~_outage_mask(tr_all, ctx.outage_flags)  # outage excluded (D024/D025)
    X_tr = _stage1_X(tr_all, feats1)
    X_va = _stage1_X(va, feats1)
    dt_tr = tr_all["forecast_kst_dtm"].reset_index(drop=True)

    oof = np.full(len(tr_all), np.nan, dtype=np.float64)
    va_preds: List[np.ndarray] = []
    for fit_m, val_m in inner_purged_month_blocks(dt_tr):
        use = fit_m & ok
        if use.sum() < 500:
            raise ValueError(f"Inner stage-1 fit has only {int(use.sum())} rows")
        m = lgb.LGBMRegressor(random_state=seed, **_lgb_params(**STAGE1_OVERRIDE))
        m.fit(X_tr.loc[use], y_ws[use])
        oof[val_m] = m.predict(X_tr.loc[val_m])
        va_preds.append(m.predict(X_va))
    assert np.isfinite(oof).all(), "Inner OOF did not cover all outer-train rows"
    v_hat_va = np.mean(va_preds, axis=0)

    g_tr = tr_all["group_id"].to_numpy()
    g_va = va["group_id"].to_numpy()
    d_tr, d_va = _disagreement(tr_all), _disagreement(va)
    table = _fit_sigma_buckets(g_tr, d_tr, y_ws - oof, ok)
    return {
        "v_hat_tr": oof,
        "v_hat_va": v_hat_va,
        "sigma_tr": _apply_sigma(table, g_tr, d_tr),
        "sigma_va": _apply_sigma(table, g_va, d_va),
    }


def _eres_base_kwh(
    tf: FoldPhysicsTransformer, df: pd.DataFrame, v_hat: np.ndarray, sigma: np.ndarray,
) -> np.ndarray:
    """base = PC~_g(v_hat_eq, sigma_eq); PC_g already includes the D018 kappa factor."""
    dens = tf.density_factor(df["ldaps_rho_near"].to_numpy(dtype=np.float64))
    v_eq, s_eq = v_hat * dens, sigma * dens
    out = np.full(len(df), np.nan, dtype=np.float64)
    gid = df["group_id"].to_numpy()
    for g in TARGET_COLS:
        m = gid == g
        if m.any():
            out[m] = smooth_power_curve(tf.power_curve(g), v_eq[m], s_eq[m])
    assert np.isfinite(out).all(), "Non-finite E-res base"
    return out


def make_fp_e012(ctx: BatchContext, use_physics: bool) -> FitPredictFn:
    import lightgbm as lgb

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        _assert_fold_guards(train_df, val_df)
        # PC / rho_bar always needed for E-res base (fit on outer train fold only)
        tf = FoldPhysicsTransformer().fit(train_df, ctx.scada_hourly, ctx.outage_flags)
        tf.assert_disjoint(val_df)
        tr_all = tf.transform(train_df).reset_index(drop=True)
        va = tf.transform(val_df).reset_index(drop=True)

        # Stage-1 uses forecast-only features (no fold-physics / SCADA-derived columns)
        feats1 = feature_list(ctx.base_feats, False)
        if use_physics:
            feats1 += [c for c in FORECAST_PHYSICS_COLS if c not in feats1]
        s1 = nested_stage1_wind(ctx, tr_all, va, feats1, seed=ctx.seeds[0])

        tr_all["v_hat"], va["v_hat"] = s1["v_hat_tr"], s1["v_hat_va"]
        tr_all["v_hat_sigma"], va["v_hat_sigma"] = s1["sigma_tr"], s1["sigma_va"]
        tr_all["base_kwh"] = _eres_base_kwh(tf, tr_all, s1["v_hat_tr"], s1["sigma_tr"])
        va["base_kwh"] = _eres_base_kwh(tf, va, s1["v_hat_va"], s1["sigma_va"])

        # Stage-2 training rows: D024/D025 + D028 (after stage-1 so OOF covers all rows)
        tr = _filter_train_fold(tr_all, ctx.outage_flags, truncate=True)
        feats2 = feature_list(ctx.base_feats, use_physics) + STAGE2_ERES_COLS
        X_tr = _with_categoricals(tr, feats2)
        X_va = _with_categoricals(va, feats2)
        cols = list(X_tr.columns)
        cat_arg = _cat_feature_arg(X_tr)
        y = tr["target_kwh"].to_numpy(dtype=np.float64)
        w = _group_weights(tr["group_id"].to_numpy())
        base_tr = tr["base_kwh"].to_numpy(dtype=np.float64)
        base_va = va["base_kwh"].to_numpy(dtype=np.float64)

        p_seed = []
        for seed in ctx.seeds:
            m = lgb.LGBMRegressor(random_state=seed, **_model_kwargs(cols, _lgb_params()))
            m.fit(X_tr, y, sample_weight=w, init_score=_as_init_score(base_tr),
                  categorical_feature=cat_arg)
            p_seed.append(base_va + m.predict(X_va))  # predict() excludes init_score
        return _finalize(np.mean(p_seed, axis=0), va)

    return fit_predict


# ---------------------------------------------------------------------------
# 6. Reporting / checkpoint helpers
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
    return _load_json(BATCH1_JSON_PATH)["experiments"].get(REF_KEY)


def select_feature_variant(experiments: Dict[str, object], smoke: bool) -> Tuple[bool, str]:
    """E011/E012 feature set: E010 iff E010 > E009 on Gate A Clean OR Gate B Clean."""
    ref, e010 = _load_ref(), experiments.get("E010_lgb_f1f2")
    if ref is None or e010 is None:
        if smoke:
            return True, "smoke: E010/E009 result unavailable -> physics features (code-path coverage)"
        raise RuntimeError("E011/E012 need completed E010_lgb_f1f2 (batch2) and E009_lgb_l1 (batch1).")
    a_up = _score(e010, "gate_a", CLEAN) > _score(ref, "gate_a", CLEAN)
    b_up = _score(e010, "gate_b", CLEAN) > _score(ref, "gate_b", CLEAN)
    use = bool(a_up or b_up)
    return use, f"E010 vs E009: A_up={a_up}, B_up={b_up} -> {'E010' if use else 'E009'} features"


def _print_table(results: Dict[str, Dict[str, object]]) -> None:
    ref = _load_ref()
    rows = dict(results)
    if ref is not None:
        rows = {f"{REF_KEY}(ref)": ref, **rows}
    ref_a = _score(ref, "gate_a", CLEAN) if ref else None
    ref_b = _score(ref, "gate_b", CLEAN) if ref else None
    print("\n" + "=" * 140)
    print("STAGE 3 BATCH 2 SUMMARY  (Clean = excl_partial_outage; deltas vs E009_lgb_l1)")
    print("=" * 140)
    hdr = (f"{'Experiment':22s} | {'A Full':7s} | {'A Clean':7s} | {'dA Cln':7s} | {'B Full':7s} | "
           f"{'B Clean':7s} | {'dB Cln':7s} | {'G1 A-Cln':8s} | {'G2 A-Cln':8s} | {'G3 A-Cln':8s}")
    print(hdr)
    print("-" * len(hdr))
    for k, r in rows.items():
        a, b = _score(r, "gate_a", CLEAN), _score(r, "gate_b", CLEAN)
        da = f"{a - ref_a:+.4f}" if ref_a is not None else "   -   "
        db = f"{b - ref_b:+.4f}" if ref_b is not None else "   -   "
        print(f"{k:22s} | {_score(r, 'gate_a', 'full'):.4f}  | {a:.4f}  | {da} | "
              f"{_score(r, 'gate_b', 'full'):.4f}  | {b:.4f}  | {db} | "
              + " | ".join(f"{_group_score(r, 'gate_a', CLEAN, g):.4f}  " for g in TARGET_COLS))


# ---------------------------------------------------------------------------
# 7. Smoke runner (Gate A only, D030 pre-flight)
# ---------------------------------------------------------------------------

def run_gate_a_only(
    base: pd.DataFrame, outage_flags: pd.DataFrame, fp: FitPredictFn, name: str,
) -> Dict[str, object]:
    hold = make_holdout_split(base)
    tr = base.loc[hold.train_mask].copy()
    va = base.loc[hold.val_mask].copy()
    drop = [c for c in TARGET_DROP if c in va.columns]
    pred = fp(tr, va.drop(columns=drop))
    assert pred.shape == (len(va),), f"Prediction shape {pred.shape} != {(len(va),)}"
    va["pred_kwh"] = pred
    res = _evaluate_with_dual_outage(va, outage_flags)
    print(f"\n[SMOKE] {name}")
    print(format_metrics_summary(res["full"], "Gate A: 2024 Holdout (Full)"))
    print(format_metrics_summary(res[CLEAN], "Gate A: 2024 Holdout (Clean)"))
    return res


# ---------------------------------------------------------------------------
# 8. Driver
# ---------------------------------------------------------------------------

def _build_context(seeds: Sequence[int], rebuild_base: bool) -> BatchContext:
    train_long, _, outage_flags = load_preprocessed()
    outage_flags = outage_flags.copy()
    outage_flags["forecast_kst_dtm"] = pd.to_datetime(outage_flags["forecast_kst_dtm"])
    base = load_or_build_stage3_base(train_long, rebuild=rebuild_base)
    base_feats = get_stage3_feature_cols(base)            # exact E009 set (before augmentation)
    base = add_forecast_physics_features(base)             # F1/F2 (stateless, forecast-only)
    scada = pd.read_parquet(SCADA_HOURLY_PATH)
    scada["forecast_kst_dtm"] = pd.to_datetime(scada["forecast_kst_dtm"])
    print(f"[context] base={base.shape} | E009 feats={len(base_feats)} | "
          f"+F1/F2={len(FORECAST_PHYSICS_COLS)} | +fold physics={len(FOLD_PHYSICS_COLS)} | "
          f"seeds={list(seeds)}", flush=True)
    return BatchContext(base=base, outage_flags=outage_flags, scada_hourly=scada,
                        base_feats=base_feats, seeds=tuple(int(s) for s in seeds))


def _make_experiment(
    key: str, ctx: BatchContext, experiments: Dict[str, object], smoke: bool,
) -> Tuple[FitPredictFn, str, Dict[str, object]]:
    if key == "E010_lgb_f1f2":
        return (make_fp_e010(ctx),
                "E009 L1 per-group + F1/F2 + fold physics (monotone off: LightGBM L1 unsupported)",
                {"use_physics": True})
    use_phys, reason = select_feature_variant(experiments, smoke)
    print(f"[{key}] {reason}", flush=True)
    info = {"use_physics": use_phys, "feature_selection": reason}
    if key == "E011_c_to_a":
        return (make_fp_e011(ctx, use_phys),
                f"C->A: pooled CF L1 (w_g gamma={GROUP_W_GAMMA}) -> per-group fine-tune lr0.015x250",
                info)
    return (make_fp_e012(ctx, use_phys),
            "E-res pooled: nested 6-fold stage-1 wind -> smoothed PC base (init_score) -> pooled L1 kWh",
            info)


def run_stage3_batch2(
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
        seeds = tuple(seeds)[:1]
        ctx = _build_context(seeds, rebuild_base)
        for key in selected:
            fp, desc, _ = _make_experiment(key, ctx, experiments, smoke=True)
            t0 = time.perf_counter()
            res = run_gate_a_only(ctx.base, ctx.outage_flags, fp, f"{key}: {desc}")
            print(f"[SMOKE done] {key} in {time.perf_counter() - t0:.1f}s | "
                  f"Gate A Clean = {res[CLEAN]['overall']['score']:.4f} (1 seed; checkpoint untouched)",
                  flush=True)
        return {"smoke": True}

    todo = [k for k in selected if force or k not in experiments]
    for k in selected:
        if k not in todo:
            print(f"[skip] {k} already in {RESULT_JSON_PATH.name} (use --force to re-run)", flush=True)

    if todo:
        ctx = _build_context(seeds, rebuild_base)
        ckpt["meta"].update({
            "reference": f"{REF_KEY} ({BATCH1_JSON_PATH.name})",
            "preprocessing": ["D024", "D025", "D026", "D028", "D029"],
            "e009_feature_cols": ctx.base_feats,
            "forecast_physics_cols": FORECAST_PHYSICS_COLS,
            "fold_physics_cols": FOLD_PHYSICS_COLS,
            "monotone_inc_cols": MONOTONE_INC_COLS,
        })

        for key in todo:
            fp, desc, info = _make_experiment(key, ctx, experiments, smoke=False)
            print(f"\n[start] {key}: {desc} | seeds={list(ctx.seeds)}", flush=True)
            t0 = time.perf_counter()
            res = run_dual_gate_experiment(ctx.base, ctx.outage_flags, fp, f"{key}: {desc}")
            elapsed = time.perf_counter() - t0
            hold_path, cv_path = _oof_paths(key)
            res["holdout_pred"].to_parquet(hold_path, index=False)
            res["cv_oof"].to_parquet(cv_path, index=False)
            experiments[key] = {
                "gate_a": res["gate_a"],
                "gate_b": res["gate_b"],
                "run_info": {
                    "desc": desc,
                    **info,
                    "seeds": list(ctx.seeds),
                    "stage1_seed": ctx.seeds[0] if key == "E012_eres_pooled" else None,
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
    p = argparse.ArgumentParser(description="Stage 3 Batch 2 (E010-E012) with checkpoint/resume")
    p.add_argument("--only", nargs="+", choices=list(ALL_EXP_KEYS), default=None,
                   help="Run only these experiment keys (default: all, dependency order enforced)")
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
                   help="LightGBM seeds to average (default: 42 2024 2026)")
    p.add_argument("--force", action="store_true", help="Re-run keys already in the checkpoint")
    p.add_argument("--smoke", action="store_true",
                   help="D030 pre-flight: Gate A only, first seed only, checkpoint untouched")
    p.add_argument("--rebuild-base", action="store_true",
                   help="Rebuild artifacts/train_stage3_base.parquet")
    return p.parse_args(argv)


if __name__ == "__main__":
    _a = _parse_args()
    run_stage3_batch2(only=_a.only, seeds=_a.seeds, force=_a.force, smoke=_a.smoke,
                      rebuild_base=_a.rebuild_base)
