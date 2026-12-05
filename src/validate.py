"""Dual-Gate Validation Harness (T12, D020) and Stage 1 Baselines (E001, E002).

Gate A: 2024 Holdout (2022-2023 train -> 2024 val), dual-reported:
        (1) Full 2024, (2) Excl. I026 (2024Q4 Group 3 partial outage).
Gate B: 2023-2024 Purged (+/-48h buffer) 12-Fold Monthly Block CV (12 two-month blocks),
        evaluating full 2023-2024 OOF predictions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from src.config import (
    ARTIFACTS_DIR,
    CAPACITY_KWH,
    HOLDOUT_START,
    MONTHLY_CV_START,
    PURGE_HOURS,
    RANDOM_SEED,
    TARGET_COLS,
)
from src.metrics import evaluate_long, format_metrics_summary


@dataclass(frozen=True)
class FoldSpec:
    name: str
    train_mask: np.ndarray
    val_mask: np.ndarray


def load_preprocessed() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load cached train_long, test_long, and outage_flags from artifacts/."""
    train_long = pd.read_parquet(ARTIFACTS_DIR / "train_long.parquet")
    test_long = pd.read_parquet(ARTIFACTS_DIR / "test_long.parquet")
    outage_flags = pd.read_parquet(ARTIFACTS_DIR / "outage_flags.parquet")
    return train_long, test_long, outage_flags


def make_holdout_split(df_long: pd.DataFrame) -> FoldSpec:
    """Gate A: 2022-2023 train -> 2024 holdout (strictly chronological)."""
    dt = pd.to_datetime(df_long["forecast_kst_dtm"])
    cutoff = pd.Timestamp(HOLDOUT_START)
    train_mask = (dt < cutoff).to_numpy()
    val_mask = (dt >= cutoff).to_numpy()
    return FoldSpec(name="holdout_2024", train_mask=train_mask, val_mask=val_mask)


def make_purged_monthly_cv_splits(
    df_long: pd.DataFrame,
    purge_hours: int = PURGE_HOURS,
) -> List[FoldSpec]:
    """Gate B: 2023-2024 Purged (+/-48h) 12-Fold Monthly Block CV (2-month blocks).

    2022 rows remain in train for all folds (Group 1 & 2 weather/labels),
    while each of the 12 two-month blocks in 2023-2024 serves once as validation.
    Rows within +/- purge_hours of each validation block boundary are excluded from train.
    """
    dt = pd.to_datetime(df_long["forecast_kst_dtm"])
    cv_start = pd.Timestamp(MONTHLY_CV_START)
    purge_delta = pd.Timedelta(hours=purge_hours)

    # 12 chronological 2-month blocks covering 2023-01 .. 2024-12
    # Note: year-end hour '2025-01-01 00:00:00' belongs to 2024-12 (D002: (23:00, 00:00])
    block_starts = [
        pd.Timestamp(f"{yr}-{mo:02d}-01 01:00:00")
        for yr in (2023, 2024)
        for mo in (1, 3, 5, 7, 9, 11)
    ]
    block_ends = block_starts[1:] + [pd.Timestamp("2025-01-01 00:00:00") + pd.Timedelta(hours=1)]

    folds: List[FoldSpec] = []
    for i, (b_start, b_end) in enumerate(zip(block_starts, block_ends), start=1):
        val_mask = ((dt >= b_start) & (dt < b_end)).to_numpy()
        # Exclude [b_start - purge, b_end - 1h + purge] from training
        last_val_ts = b_end - pd.Timedelta(hours=1)
        purge_mask = ((dt >= (b_start - purge_delta)) & (dt <= (last_val_ts + purge_delta))).to_numpy()
        train_mask = ~purge_mask
        assert not np.any(train_mask & val_mask), f"Overlap in fold {i}!"
        folds.append(
            FoldSpec(
                name=f"cv_fold_{i:02d}_{b_start.strftime('%Y%m')}",
                train_mask=train_mask,
                val_mask=val_mask,
            )
        )

    # Verify every 2023-2024 row is validated exactly once
    cv_region = (dt >= cv_start).to_numpy()
    val_counts = np.sum([f.val_mask.astype(int) for f in folds], axis=0)
    assert np.all(val_counts[cv_region] == 1), "Purged CV does not cover 2023-2024 exactly once!"
    assert np.all(val_counts[~cv_region] == 0), "Purged CV leaked into 2022!"
    return folds


def _evaluate_with_dual_outage(
    eval_df: pd.DataFrame,
    outage_flags: pd.DataFrame,
) -> Dict[str, object]:
    """Compute official metrics on Full validation and Excl. I026 (2024Q4 G3) / Excl. Partial Outage."""
    merged = eval_df.merge(
        outage_flags[["forecast_kst_dtm", "group_id", "is_partial_outage", "is_i026_2024q4_g3"]],
        on=["forecast_kst_dtm", "group_id"],
        how="left",
        validate="one_to_one",
    )
    res_full = evaluate_long(merged)
    res_no_i026 = evaluate_long(merged[merged["is_i026_2024q4_g3"] == 0])
    res_no_partial = evaluate_long(merged[merged["is_partial_outage"] == 0])
    return {
        "full": res_full,
        "excl_i026_2024q4_g3": res_no_i026,
        "excl_partial_outage": res_no_partial,
    }


def run_dual_gate_experiment(
    df_long: pd.DataFrame,
    outage_flags: pd.DataFrame,
    fit_predict_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
    exp_name: str,
) -> Dict[str, object]:
    """Run a model function through Gate A (2024 Holdout) and Gate B (Purged 12-Fold CV)."""
    # Gate A: 2024 Holdout (strip target columns from val_df passed to model to prevent leakage)
    target_drop_cols = [c for c in ("target_kwh", "capacity_factor") if c in df_long.columns]
    holdout = make_holdout_split(df_long)
    tr_a = df_long.loc[holdout.train_mask].copy()
    va_a = df_long.loc[holdout.val_mask].copy()
    va_a["pred_kwh"] = fit_predict_fn(tr_a, va_a.drop(columns=target_drop_cols))
    gate_a = _evaluate_with_dual_outage(va_a, outage_flags)

    # Gate B: 2023-2024 Purged 12-Fold Monthly Block CV
    folds = make_purged_monthly_cv_splits(df_long)
    oof_parts = []
    for fold in folds:
        tr_f = df_long.loc[fold.train_mask].copy()
        va_f = df_long.loc[fold.val_mask].copy()
        va_f["pred_kwh"] = fit_predict_fn(tr_f, va_f.drop(columns=target_drop_cols))
        oof_parts.append(va_f[["forecast_kst_dtm", "group_id", "target_kwh", "pred_kwh"]])
    oof_df = pd.concat(oof_parts, ignore_index=True)
    gate_b = _evaluate_with_dual_outage(oof_df, outage_flags)

    print(f"\n==================== {exp_name} ====================")
    print(format_metrics_summary(gate_a["full"], "Gate A: 2024 Holdout (Full)"))
    print(format_metrics_summary(gate_a["excl_i026_2024q4_g3"], "Gate A: 2024 Holdout (Excl. I026 2024Q4 G3)"))
    print(format_metrics_summary(gate_b["full"], "Gate B: 2023-2024 Purged 12-Fold CV (Full)"))
    print(format_metrics_summary(gate_b["excl_i026_2024q4_g3"], "Gate B: 2023-2024 Purged 12-Fold CV (Excl. I026)"))

    return {
        "exp_name": exp_name,
        "gate_a": gate_a,
        "gate_b": gate_b,
        "holdout_pred": va_a[["forecast_kst_dtm", "group_id", "target_kwh", "pred_kwh"]],
        "cv_oof": oof_df,
    }


# ---------------------------------------------------------------------------
# Stage 1 Baselines (E001: Month x Hour Mean, E002: baseline_rf.py Mirror)
# ---------------------------------------------------------------------------

def fit_predict_e001_month_hour_mean(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
    """E001: Simple baseline predicting group x month x hour mean from train fold."""
    preds = np.zeros(len(val_df), dtype=np.float64)
    for g in TARGET_COLS:
        tr_g = train_df[(train_df["group_id"] == g) & train_df["target_kwh"].notna()]
        va_mask = (val_df["group_id"] == g).to_numpy()
        va_g = val_df.loc[va_mask]

        global_mean = float(tr_g["target_kwh"].mean())
        mh_mean = tr_g.groupby(["month", "hour"])["target_kwh"].mean()

        mapped = (
            va_g[["month", "hour"]]
            .merge(mh_mean.rename("pred"), on=["month", "hour"], how="left")["pred"]
            .fillna(global_mean)
            .to_numpy(dtype=np.float64)
        )
        preds[va_mask] = np.clip(mapped, 0.0, CAPACITY_KWH[g])
    return preds


def _get_baseline_rf_feature_cols(df: pd.DataFrame) -> List[str]:
    """Select exact baseline_rf.py feature subset (calendar 9 + raw LDAPS/GFS means)."""
    cal_cols = [
        "month", "day", "hour", "dayofweek", "is_weekend",
        "hour_sin", "hour_cos", "month_sin", "month_cos",
    ]
    # Exclude newly engineered vector wind speeds (_ws10, _ws80, _ws100) for exact E000 mirror
    extra_ws = {"ldaps_ws10_mean", "gfs_ws10_mean", "gfs_ws80_mean", "gfs_ws100_mean"}
    weather_cols = [
        c for c in df.columns
        if (c.startswith("ldaps_") or c.startswith("gfs_")) and c not in extra_ws
    ]
    return cal_cols + weather_cols


def fit_predict_e002_baseline_rf(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
    """E002: Exact baseline_rf.py mirror with fold-internal median imputation (no leakage)."""
    feat_cols = _get_baseline_rf_feature_cols(train_df)
    preds = np.zeros(len(val_df), dtype=np.float64)

    for g in TARGET_COLS:
        tr_g = train_df[(train_df["group_id"] == g) & train_df["target_kwh"].notna()]
        va_mask = (val_df["group_id"] == g).to_numpy()
        va_g = val_df.loc[va_mask]

        # Strict fold-internal imputer (fixes baseline_rf.py pre-split leakage)
        imputer = SimpleImputer(strategy="median")
        X_tr = imputer.fit_transform(tr_g[feat_cols])
        X_va = imputer.transform(va_g[feat_cols])
        y_tr = tr_g["target_kwh"].to_numpy(dtype=np.float64)

        model = RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=8,
            max_features="sqrt",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        model.fit(X_tr, y_tr)
        p = np.clip(model.predict(X_va), 0.0, CAPACITY_KWH[g])
        preds[va_mask] = p
    return preds


def run_stage1_baselines() -> Dict[str, object]:
    """Run E001 and E002 on Dual-Gate validation, verify determinism, and save summary JSON."""
    train_long, _, outage_flags = load_preprocessed()

    res_e001 = run_dual_gate_experiment(
        train_long, outage_flags, fit_predict_e001_month_hour_mean, "E001: Month x Hour Mean"
    )
    res_e002 = run_dual_gate_experiment(
        train_long, outage_flags, fit_predict_e002_baseline_rf, "E002: Baseline RF Mirror"
    )

    # Determinism check on Gate A (re-run E002 holdout once)
    holdout = make_holdout_split(train_long)
    tr_a = train_long.loc[holdout.train_mask].copy()
    va_a = train_long.loc[holdout.val_mask].copy()
    va_a["pred_kwh"] = fit_predict_e002_baseline_rf(tr_a, va_a)
    recheck_score = evaluate_long(va_a)["overall"]["score"]
    orig_score = res_e002["gate_a"]["full"]["overall"]["score"]
    assert abs(recheck_score - orig_score) < 1e-12, f"Non-deterministic E002: {orig_score} vs {recheck_score}"
    print(f"\n[Determinism Check PASSED] E002 Gate A Score = {orig_score:.6f} == {recheck_score:.6f}")

    summary = {
        "E001": {"gate_a": res_e001["gate_a"], "gate_b": res_e001["gate_b"]},
        "E002": {"gate_a": res_e002["gate_a"], "gate_b": res_e002["gate_b"]},
    }
    (ARTIFACTS_DIR / "stage1_baselines.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    res_e002["holdout_pred"].to_parquet(ARTIFACTS_DIR / "oof_e002_holdout.parquet", index=False)
    res_e002["cv_oof"].to_parquet(ARTIFACTS_DIR / "oof_e002_cv.parquet", index=False)
    return summary


if __name__ == "__main__":
    run_stage1_baselines()
