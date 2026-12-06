"""Pre-run unit & leakage tests for Stage 3 Batch 2 (src/features.py, D030 Gate)."""
import numpy as np
import pandas as pd
import pytest

from src.features import (
    FoldPhysicsTransformer,
    add_forecast_physics_features,
    smooth_power_curve,
)


def _make_sample_df() -> pd.DataFrame:
    dts = pd.to_datetime([
        "2023-01-01 01:00:00",
        "2023-01-01 02:00:00",
        "2023-01-01 05:00:00",  # 3h gap -> must NOT smear _win / _ramp
    ])
    return pd.DataFrame({
        "forecast_kst_dtm": dts,
        "group_id": ["kpx_group_1"] * 3,
        "ldaps_surface_0_sp_near": [90700.0, 90700.0, 90700.0],
        "ldaps_heightAboveGround_2_t_near": [275.0, 275.0, 275.0],
        "ldaps_heightAboveGround_2_q_near": [0.004, 0.004, 0.004],
        "ldaps_surface_0_sp_mean": [90700.0, 90700.0, 90700.0],
        "ldaps_heightAboveGround_2_t_mean": [275.0, 275.0, 275.0],
        "ldaps_heightAboveGround_2_q_mean": [0.004, 0.004, 0.004],
        "ldaps_ws10_near": [4.0, 8.0, 12.0],
        "ldaps_ws10_mean": [4.0, 8.0, 12.0],
        "gfs_ws100_near": [5.0, 7.0, 9.0],
        "gfs_ws100_mean": [5.0, 7.0, 9.0],
    })


def test_f1_ldaps_air_density_and_f2_window_gap_safety():
    df = _make_sample_df()
    out = add_forecast_physics_features(df)
    # Physical air density at ~907 hPa, 275 K should be ~1.147 kg/m^3
    assert 1.10 < out["ldaps_rho_near"].iloc[0] < 1.20
    # Row 0 (no prev): _win = raw, _ramp = 0
    assert out["ldaps_ws10_near_win"].iloc[0] == pytest.approx(4.0)
    assert out["ldaps_ws10_near_ramp"].iloc[0] == pytest.approx(0.0)
    # Row 1 (exact 1h diff): _win = 0.5*(4+8)=6.0, _ramp = 4.0
    assert out["ldaps_ws10_near_win"].iloc[1] == pytest.approx(6.0)
    assert out["ldaps_ws10_near_ramp"].iloc[1] == pytest.approx(4.0)
    # Row 2 (3h gap): must NOT smear across gap -> _win = 12.0, _ramp = 0.0
    assert out["ldaps_ws10_near_win"].iloc[2] == pytest.approx(12.0)
    assert out["ldaps_ws10_near_ramp"].iloc[2] == pytest.approx(0.0)


def test_smooth_power_curve_jensen_convex_effect():
    # For convex f(v) = v^3, E[f(v + N(0, sigma^2))] > f(v)
    pc = lambda v: np.clip(v ** 3, 0.0, 21600.0)
    v = np.array([5.0, 8.0])
    s = np.array([1.5, 1.5])
    smoothed = smooth_power_curve(pc, v, s)
    assert np.all(smoothed > pc(v))


def test_fold_physics_transformer_disjoint_guard():
    t = FoldPhysicsTransformer()
    t.fitted_ = True
    t._fit_times = pd.DatetimeIndex([pd.Timestamp("2023-06-01 01:00:00")])
    val_ok = pd.DataFrame({"forecast_kst_dtm": [pd.Timestamp("2024-01-01 01:00:00")]})
    t.assert_disjoint(val_ok)  # should pass

    val_leak = pd.DataFrame({"forecast_kst_dtm": [pd.Timestamp("2023-06-01 01:00:00")]})
    with pytest.raises(AssertionError):
        t.assert_disjoint(val_leak)
