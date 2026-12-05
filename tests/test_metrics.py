"""Unit tests for official BARAM 2026 metrics (T13, D001)."""
import numpy as np
import pandas as pd
import pytest

from src.metrics import evaluate_all_groups, evaluate_group, evaluate_long


def test_perfect_prediction():
    cap = 21600.0
    y_true = np.array([2160.0, 10000.0, 21600.0])
    y_pred = y_true.copy()
    m = evaluate_group(y_true, y_pred, cap)
    assert m["score"] == pytest.approx(1.0, abs=1e-12)
    assert m["nmae"] == pytest.approx(0.0, abs=1e-12)
    assert m["ficr"] == pytest.approx(1.0, abs=1e-12)
    assert m["pct_le_6"] == pytest.approx(1.0)
    assert m["n_eval"] == 3


def test_below_10pct_capacity_excluded():
    cap = 21000.0  # 10% threshold = 2100.0
    # First two rows are < 2100 -> must be excluded even with huge errors
    y_true = np.array([0.0, 2099.9, 2100.0, 10500.0])
    y_pred = np.array([21000.0, 21000.0, 2100.0, 10500.0])
    m = evaluate_group(y_true, y_pred, cap)
    assert m["n_eval"] == 2
    assert m["score"] == pytest.approx(1.0, abs=1e-12)
    assert m["nmae"] == pytest.approx(0.0, abs=1e-12)
    assert m["ficr"] == pytest.approx(1.0, abs=1e-12)


def test_ficr_exact_boundaries_and_output_weighting():
    cap = 10000.0  # 10% = 1000
    # Row 0: y=2000, err=600 -> 6.0% -> price 4
    # Row 1: y=4000, err=800 -> 8.0% -> price 3
    # Row 2: y=6000, err=801 -> 8.01% -> price 0
    y_true = np.array([2000.0, 4000.0, 6000.0])
    y_pred = np.array([2600.0, 3200.0, 6801.0])
    m = evaluate_group(y_true, y_pred, cap)

    expected_nmae = (0.06 + 0.08 + 0.0801) / 3.0
    expected_ficr = (2000.0 * 4.0 + 4000.0 * 3.0 + 6000.0 * 0.0) / ((2000.0 + 4000.0 + 6000.0) * 4.0)
    expected_score = 0.5 * (1.0 - expected_nmae) + 0.5 * expected_ficr

    assert m["nmae"] == pytest.approx(expected_nmae, abs=1e-12)
    assert m["ficr"] == pytest.approx(expected_ficr, abs=1e-12)
    assert m["score"] == pytest.approx(expected_score, abs=1e-12)
    assert m["pct_le_6"] == pytest.approx(1.0 / 3.0)
    assert m["pct_6_to_8"] == pytest.approx(1.0 / 3.0)
    assert m["pct_gt_8"] == pytest.approx(1.0 / 3.0)


def test_nan_labels_ignored():
    cap = 21600.0
    y_true = np.array([np.nan, 5000.0, 10000.0])
    y_pred = np.array([1000.0, 5000.0, 10000.0])
    m = evaluate_group(y_true, y_pred, cap)
    assert m["n_valid"] == 2
    assert m["n_eval"] == 2
    assert m["score"] == pytest.approx(1.0)


def test_nan_prediction_on_eval_row_raises():
    cap = 21600.0
    y_true = np.array([5000.0, 10000.0])
    y_pred = np.array([np.nan, 10000.0])
    with pytest.raises(ValueError, match="Non-finite prediction"):
        evaluate_group(y_true, y_pred, cap)


def test_three_group_simple_average_and_long_parity():
    # Group 1: perfect (score 1.0), Group 2: perfect (score 1.0), Group 3: 10% error (nmae=0.1, ficr=0 -> score=0.45)
    df_true = pd.DataFrame({
        "kpx_group_1": [5000.0, 10000.0],
        "kpx_group_2": [5000.0, 10000.0],
        "kpx_group_3": [np.nan, 10000.0],  # fewer eval rows, still equal 1/3 weight
    })
    df_pred = pd.DataFrame({
        "kpx_group_1": [5000.0, 10000.0],
        "kpx_group_2": [5000.0, 10000.0],
        "kpx_group_3": [0.0, 12100.0],  # |2100|/21000 = 0.10 -> price 0
    })
    res_wide = evaluate_all_groups(df_true, df_pred)
    expected_score = (1.0 + 1.0 + 0.45) / 3.0
    assert res_wide["overall"]["score"] == pytest.approx(expected_score, abs=1e-12)

    # Check long format gives identical result
    rows = []
    for g in ["kpx_group_1", "kpx_group_2", "kpx_group_3"]:
        for yt, yp in zip(df_true[g], df_pred[g]):
            rows.append({"group_id": g, "target_kwh": yt, "pred_kwh": yp})
    res_long = evaluate_long(pd.DataFrame(rows))
    assert res_long["overall"]["score"] == pytest.approx(res_wide["overall"]["score"], abs=1e-12)
