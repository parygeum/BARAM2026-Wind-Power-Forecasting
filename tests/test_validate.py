"""Unit tests for Dual-Gate validation splits and purge-buffer leakage prevention (D020)."""
import numpy as np
import pandas as pd

from src.config import HOLDOUT_START, MONTHLY_CV_START, PURGE_HOURS, TARGET_COLS
from src.validate import make_holdout_split, make_purged_monthly_cv_splits


def _dummy_long_df() -> pd.DataFrame:
    dts = pd.date_range("2022-01-01 01:00:00", "2025-01-01 00:00:00", freq="1h")
    parts = [pd.DataFrame({"forecast_kst_dtm": dts, "group_id": g}) for g in TARGET_COLS]
    return pd.concat(parts, ignore_index=True)


def test_holdout_split_strictly_chronological():
    df = _dummy_long_df()
    fold = make_holdout_split(df)
    assert not np.any(fold.train_mask & fold.val_mask)
    assert np.all(fold.train_mask | fold.val_mask)
    max_tr = df.loc[fold.train_mask, "forecast_kst_dtm"].max()
    min_va = df.loc[fold.val_mask, "forecast_kst_dtm"].min()
    assert max_tr < min_va
    assert min_va == pd.Timestamp(HOLDOUT_START)


def test_purged_monthly_cv_48h_buffer_and_exact_coverage():
    df = _dummy_long_df()
    folds = make_purged_monthly_cv_splits(df, purge_hours=PURGE_HOURS)
    assert len(folds) == 12

    for f in folds:
        assert not np.any(f.train_mask & f.val_mask)
        tr_dts = df.loc[f.train_mask, "forecast_kst_dtm"]
        va_dts = df.loc[f.val_mask, "forecast_kst_dtm"]
        va_min, va_max = va_dts.min(), va_dts.max()

        # No training timestamp may lie within +/- PURGE_HOURS of [va_min, va_max]
        in_purge = (tr_dts >= va_min - pd.Timedelta(hours=PURGE_HOURS)) & (
            tr_dts <= va_max + pd.Timedelta(hours=PURGE_HOURS)
        )
        assert not in_purge.any(), f"Purge violation in {f.name}"

    # Every 2023-2024 row validated exactly once; 2022 rows validated 0 times
    cv_region = (df["forecast_kst_dtm"] >= pd.Timestamp(MONTHLY_CV_START)).to_numpy()
    counts = np.sum([f.val_mask.astype(int) for f in folds], axis=0)
    assert np.all(counts[cv_region] == 1)
    assert np.all(counts[~cv_region] == 0)
