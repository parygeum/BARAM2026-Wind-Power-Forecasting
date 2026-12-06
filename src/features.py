"""Forecast-time physics features (F1/F2) and fold-internal physics transformer (E010~E012).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 [1] add_forecast_physics_features(df)                      -- STATELESS, forecast-only
       in : stage3 base (group_id, forecast_kst_dtm, LDAPS/GFS *_near / *_mean columns)
       out: + ldaps_rho_near, ldaps_rho_mean                 (F1, D014: LDAPS only)
            + {x}_prev1h, {x}_win, {x}_ramp for x in WINDOW_SRC_COLS   (F2, D002)
       leak boundary: uses ONLY forecast columns at t and t-1h. t-1h forecast was issued
            by the same or the previous run, both public before D-1 13:00 KST (D004/D008).
            No label / SCADA column is read (asserted).
       {x}_win = 0.5*(x(t-1h)+x(t)) only when the previous row of the SAME group is
            exactly 1h earlier; otherwise fallback {x}_win = x(t), {x}_ramp = 0.

 [2] FoldPhysicsTransformer.fit(train_df, scada_hourly, outage_flags)   -- TRAIN FOLD ONLY
       in : outer-fold train_df (output of [1]), hourly SCADA (artifacts/scada_hourly_wind),
            outage flags (D024/D025)
       fit: rho_bar          = mean(ldaps_rho_near over train_df)
            ws_scale_g       = median(v_scada_g / ldaps_ws10_near)    (non-outage, LDAPS>=1 m/s)
            PC_g(v_eq)       = 0.5 m/s bin medians of SCADA kWh * SCADA_TO_LABEL_FACTOR[g] (D018)
                               vs density-equivalent SCADA wind v*(rho/rho_bar)^(1/3),
                               cumulative-max monotone + linear interpolation, clipped [0, C]
                               UNISON (G3): only 2023Q1~Q3 hours that are ALSO in train_df (D019)
       leak boundary: SCADA is joined by LEFT merge FROM train_df timestamps -> no SCADA row of
            a validation hour can enter any statistic (D008/D022). Fit timestamps are stored and
            `assert_disjoint(val_df)` must be called by the caller before transforming val.
            SCADA never becomes an input column (only fold statistics) (D008).

 [3] FoldPhysicsTransformer.transform(df)                   -- train / val / test
       out: v_hub_est = ldaps_ws10_near * ws_scale_g
            v_eq      = v_hub_est * (ldaps_rho_near / rho_bar)^(1/3)
            v_eq_cap18 = min(v_eq, 18),  v_eq_excess18 = max(v_eq - 18, 0)
            p_exp_kwh = PC_g(v_eq),  p_exp_win_kwh = 0.5*(PC_g(v_eq(t-1h)) + PC_g(v_eq(t)))  (F2)
       needs only forecast columns (+ the *_prev1h columns from [1]); no target/SCADA access.

 [4] smooth_power_curve(pc_fn, v_hat, sigma)               -- E-res helper (E012)
       E[PC(v_hat + sigma*Z)], Z~N(0,1), 7-point Gauss-Hermite quadrature (Jensen correction).

Applied decisions: D002 (label window (t-1h, t]), D004/D008 (availability, SCADA not a
feature), D014 (LDAPS-only density), D018 (SCADA->label factor), D019 (UNISON PC 2023Q1-Q3),
D022 (fold-internal fit), D024/D025 (outage rows excluded from fits), D030 (workflow map,
assert guards).
=====================================================================================
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import (
    CAPACITY_KWH,
    GROUP_MANUFACTURER,
    SCADA_TO_LABEL_FACTOR,
    TARGET_COLS,
)

__all__ = [
    "R_DRY_AIR",
    "WINDOW_SRC_COLS",
    "FORECAST_PHYSICS_COLS",
    "FOLD_PHYSICS_COLS",
    "MONOTONE_INC_COLS",
    "add_forecast_physics_features",
    "PowerCurve",
    "fit_empirical_power_curve",
    "smooth_power_curve",
    "FoldPhysicsTransformer",
]

# ---------------------------------------------------------------------------
# 0. Constants
# ---------------------------------------------------------------------------

R_DRY_AIR = 287.05  # J/(kg K)

# LDAPS raw variables (D014: density from LDAPS sp / 2m t / 2m q only; never GFS pressure)
_LDAPS_SP = "ldaps_surface_0_sp"
_LDAPS_T2 = "ldaps_heightAboveGround_2_t"
_LDAPS_Q2 = "ldaps_heightAboveGround_2_q"

# F2 window sources (D002)
WINDOW_SRC_COLS: List[str] = [
    "ldaps_ws10_near",
    "ldaps_ws10_mean",
    "gfs_ws100_near",
    "gfs_ws100_mean",
    "ldaps_rho_near",
]
PREV_SUFFIX = "_prev1h"

# Columns added by [1] that are model features (the *_prev1h helpers are NOT features:
# they are linear duplicates of win/ramp and exist only so [3] works on disjoint fold slices).
FORECAST_PHYSICS_COLS: List[str] = (
    ["ldaps_rho_near", "ldaps_rho_mean"]
    + [f"{c}_win" for c in WINDOW_SRC_COLS]
    + [f"{c}_ramp" for c in WINDOW_SRC_COLS]
)
# Columns added by [3]
FOLD_PHYSICS_COLS: List[str] = [
    "v_hub_est", "v_eq", "v_eq_cap18", "v_eq_excess18", "p_exp_kwh", "p_exp_win_kwh",
]
# +1 monotone constraint targets (strategy 3.2-A); v_eq_excess18 stays unconstrained (I017)
MONOTONE_INC_COLS: List[str] = ["v_eq_cap18", "p_exp_kwh", "p_exp_win_kwh"]

V_EQ_CAP = 18.0

# Columns that must never be read by the stateless feature builder
_FORBIDDEN_INPUT_COLS = {"target_kwh", "capacity_factor"}

# Group -> (SCADA hourly wind col, SCADA hourly kWh col)
GROUP_SCADA_COLS: Dict[str, tuple] = {
    "kpx_group_1": ("g1_ws_mean", "g1_scada_kwh"),
    "kpx_group_2": ("g2_ws_mean", "g2_scada_kwh"),
    "kpx_group_3": ("g3_ws_mean", "g3_scada_kwh"),
}

# D019: UNISON power curve window = 2023Q1~Q3 label hours, i.e. (2023-01-01 00:00, 2023-10-01 00:00]
UNISON_PC_START = pd.Timestamp("2023-01-01 01:00:00")
UNISON_PC_END_INCL = pd.Timestamp("2023-10-01 00:00:00")

# Plausible air density range [kg/m3] at ~900 hPa site (unit sanity guard for sp[Pa], t[K], q[kg/kg])
_RHO_SANE_RANGE = (0.85, 1.45)


# ---------------------------------------------------------------------------
# 1. Stateless forecast-time features (F1 + F2)
# ---------------------------------------------------------------------------

def _ldaps_air_density(df: pd.DataFrame, suffix: str) -> pd.Series:
    """F1 (D014): rho = sp / (R_d * T * (1 + 0.61 q)) from LDAPS only."""
    sp_c, t_c, q_c = f"{_LDAPS_SP}_{suffix}", f"{_LDAPS_T2}_{suffix}", f"{_LDAPS_Q2}_{suffix}"
    missing = [c for c in (sp_c, t_c, q_c) if c not in df.columns]
    if missing:
        raise KeyError(f"LDAPS density inputs missing: {missing}")
    sp = df[sp_c].astype(np.float64)
    t = df[t_c].astype(np.float64)
    q = df[q_c].astype(np.float64)
    rho = sp / (R_DRY_AIR * t * (1.0 + 0.61 * q))
    med = float(np.nanmedian(rho.to_numpy())) if rho.notna().any() else np.nan
    assert np.isnan(med) or (_RHO_SANE_RANGE[0] <= med <= _RHO_SANE_RANGE[1]), (
        f"ldaps_rho_{suffix} median {med:.3f} outside {_RHO_SANE_RANGE} -> unit error in sp/t/q?"
    )
    return rho


def add_forecast_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """[1] Add F1 (LDAPS density) and F2 ((t-1h, t] window / ramp) features. No fitted state.

    Returns a new DataFrame with the original row order and index preserved.
    """
    for c in ("group_id", "forecast_kst_dtm"):
        if c not in df.columns:
            raise KeyError(f"add_forecast_physics_features requires column '{c}'")
    assert df.index.is_unique, "Input index must be unique (order is restored by index)."
    assert not (set(WINDOW_SRC_COLS) & _FORBIDDEN_INPUT_COLS), "Target column in window sources!"

    out = df.copy()
    out["forecast_kst_dtm"] = pd.to_datetime(out["forecast_kst_dtm"])
    dup = out.duplicated(subset=["group_id", "forecast_kst_dtm"]).sum()
    if dup:
        raise ValueError(f"{dup} duplicated (group_id, forecast_kst_dtm) rows")

    # --- F1: LDAPS air density (near grid + grid mean) ---
    out["ldaps_rho_near"] = _ldaps_air_density(out, "near")
    out["ldaps_rho_mean"] = _ldaps_air_density(out, "mean")

    missing = [c for c in WINDOW_SRC_COLS if c not in out.columns]
    if missing:
        raise KeyError(f"F2 window source columns missing: {missing}")

    # --- F2: exact 1h-adjacent lag within each group ---
    orig_index = out.index
    s = out.sort_values(["group_id", "forecast_kst_dtm"], kind="mergesort")
    gb = s.groupby("group_id", sort=False)
    prev_dt = gb["forecast_kst_dtm"].shift(1)
    is_adj = (s["forecast_kst_dtm"] - prev_dt) == pd.Timedelta(hours=1)

    new_cols: Dict[str, pd.Series] = {}
    for c in WINDOW_SRC_COLS:
        x = s[c].astype(np.float64)
        prev = gb[c].shift(1).astype(np.float64).where(is_adj)
        has_prev = prev.notna() & x.notna()
        new_cols[f"{c}{PREV_SUFFIX}"] = prev
        new_cols[f"{c}_win"] = pd.Series(np.where(has_prev, 0.5 * (prev + x), x), index=s.index)
        new_cols[f"{c}_ramp"] = pd.Series(np.where(has_prev, x - prev, 0.0), index=s.index)
    s = pd.concat([s, pd.DataFrame(new_cols, index=s.index)], axis=1)

    out = s.loc[orig_index]
    assert out.index.equals(orig_index), "Row order not restored"
    return out


# ---------------------------------------------------------------------------
# 2. Empirical power curve + Gaussian smoothing
# ---------------------------------------------------------------------------

class PowerCurve:
    """Monotone piecewise-linear power curve PC(v) [kWh/h, label scale]; flat beyond last knot."""

    def __init__(self, v_knots: np.ndarray, p_knots: np.ndarray, cap_kwh: float) -> None:
        v_knots = np.asarray(v_knots, dtype=np.float64)
        p_knots = np.asarray(p_knots, dtype=np.float64)
        assert v_knots.ndim == 1 and v_knots.shape == p_knots.shape and len(v_knots) >= 2
        assert np.all(np.diff(v_knots) > 0), "Power curve knots must be strictly increasing"
        assert np.all(np.diff(p_knots) >= -1e-9), "Power curve must be monotone non-decreasing"
        self.v_knots = v_knots
        self.p_knots = np.clip(p_knots, 0.0, cap_kwh)
        self.cap_kwh = float(cap_kwh)

    def __call__(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)
        out = np.interp(np.clip(np.nan_to_num(v, nan=0.0), 0.0, None), self.v_knots, self.p_knots)
        return np.where(np.isfinite(v), out, np.nan)

    def to_dict(self) -> Dict[str, list]:
        return {"v": self.v_knots.round(3).tolist(), "p": self.p_knots.round(1).tolist()}


def fit_empirical_power_curve(
    v: np.ndarray,
    p_kwh: np.ndarray,
    cap_kwh: float,
    bin_width: float = 0.5,
    min_count: int = 10,
) -> PowerCurve:
    """0.5 m/s bin medians -> cumulative-max monotone -> PowerCurve with (0, 0) anchor."""
    v = np.asarray(v, dtype=np.float64)
    p = np.asarray(p_kwh, dtype=np.float64)
    ok = np.isfinite(v) & np.isfinite(p) & (v >= 0.0)
    v, p = v[ok], p[ok]
    if len(v) < 100:
        raise ValueError(f"Too few rows ({len(v)}) to fit a power curve")

    b = np.floor(v / bin_width).astype(np.int64)
    tab = pd.DataFrame({"b": b, "p": p}).groupby("b")["p"].agg(["median", "size"])
    tab = tab[tab["size"] >= min_count].sort_index()
    if len(tab) < 5:
        raise ValueError(f"Too few populated bins ({len(tab)}) to fit a power curve")

    centers = (tab.index.to_numpy(dtype=np.float64) + 0.5) * bin_width
    med = np.maximum.accumulate(np.clip(tab["median"].to_numpy(dtype=np.float64), 0.0, cap_kwh))
    v_knots = np.concatenate([[0.0], centers])
    p_knots = np.concatenate([[0.0], med])
    return PowerCurve(v_knots, p_knots, cap_kwh)


_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(7)


def smooth_power_curve(
    pc_fn: Callable[[np.ndarray], np.ndarray],
    v_hat: np.ndarray,
    sigma: np.ndarray | float,
) -> np.ndarray:
    """[4] E_Z[PC(v_hat + sigma*Z)], Z~N(0,1) via 7-point Gauss-Hermite quadrature.

    sigma <= 0 reduces to PC(v_hat). Wind speeds are clipped at 0 inside the integral.
    """
    v = np.asarray(v_hat, dtype=np.float64)
    s = np.maximum(np.broadcast_to(np.asarray(sigma, dtype=np.float64), v.shape), 0.0)
    s = np.nan_to_num(s, nan=0.0)
    u = v[..., None] + np.sqrt(2.0) * s[..., None] * _GH_NODES  # (..., 7)
    vals = np.asarray(pc_fn(np.clip(u, 0.0, None).ravel()), dtype=np.float64).reshape(u.shape)
    out = (vals * _GH_WEIGHTS).sum(axis=-1) / np.sqrt(np.pi)
    return np.where(np.isfinite(v), out, np.nan)


# ---------------------------------------------------------------------------
# 3. Fold-internal physics transformer (fit on train fold only)
# ---------------------------------------------------------------------------

class FoldPhysicsTransformer:
    """[2]+[3] Train-fold-only rho_bar / ws_scale_g / PC_g -> v_eq & P_exp features."""

    def __init__(
        self,
        bin_width: float = 0.5,
        min_bin_count: int = 10,
        ws_scale_min_ldaps: float = 1.0,
    ) -> None:
        self.bin_width = bin_width
        self.min_bin_count = min_bin_count
        self.ws_scale_min_ldaps = ws_scale_min_ldaps
        self.fitted_: bool = False
        self.rho_bar_: float = np.nan
        self.ws_scale_: Dict[str, float] = {}
        self.power_curves_: Dict[str, PowerCurve] = {}
        self.fit_info_: Dict[str, Dict[str, object]] = {}
        self._fit_times: Optional[np.ndarray] = None

    # ----- fit ---------------------------------------------------------------
    def fit(
        self,
        train_df: pd.DataFrame,
        scada_hourly: pd.DataFrame,
        outage_flags: pd.DataFrame,
    ) -> "FoldPhysicsTransformer":
        for c in ("group_id", "forecast_kst_dtm", "ldaps_ws10_near", "ldaps_rho_near"):
            if c not in train_df.columns:
                raise KeyError(f"FoldPhysicsTransformer.fit requires '{c}' (run add_forecast_physics_features)")

        tr = train_df[["group_id", "forecast_kst_dtm", "ldaps_ws10_near", "ldaps_rho_near"]].copy()
        tr["forecast_kst_dtm"] = pd.to_datetime(tr["forecast_kst_dtm"])
        self._fit_times = np.unique(tr["forecast_kst_dtm"].to_numpy())

        # --- rho_bar (train fold, forecast-only) ---
        self.rho_bar_ = float(np.nanmean(tr["ldaps_rho_near"].to_numpy(dtype=np.float64)))
        assert _RHO_SANE_RANGE[0] <= self.rho_bar_ <= _RHO_SANE_RANGE[1], f"rho_bar={self.rho_bar_}"

        sc = scada_hourly.copy()
        sc["forecast_kst_dtm"] = pd.to_datetime(sc["forecast_kst_dtm"])
        assert not sc.duplicated("forecast_kst_dtm").any(), "Duplicated SCADA hours"
        fl = outage_flags[["forecast_kst_dtm", "group_id", "is_full_outage", "is_partial_outage"]].copy()
        fl["forecast_kst_dtm"] = pd.to_datetime(fl["forecast_kst_dtm"])

        for g in TARGET_COLS:
            ws_col, kwh_col = GROUP_SCADA_COLS[g]
            tr_g = tr[tr["group_id"] == g]
            if len(tr_g) == 0:
                raise ValueError(f"No train rows for {g}")
            # LEFT merge FROM train timestamps: SCADA of non-train hours can never enter (D008/D022)
            m = (
                tr_g.merge(sc[["forecast_kst_dtm", ws_col, kwh_col]], on="forecast_kst_dtm",
                           how="left", validate="one_to_one")
                .merge(fl[fl["group_id"] == g].drop(columns=["group_id"]), on="forecast_kst_dtm",
                       how="left", validate="one_to_one")
            )
            assert len(m) == len(tr_g)
            assert m["forecast_kst_dtm"].isin(self._fit_times).all(), "SCADA row outside train fold!"
            outage = (m["is_full_outage"].fillna(0) == 1) | (m["is_partial_outage"].fillna(0) == 1)
            v_sc = m[ws_col].to_numpy(dtype=np.float64)
            p_sc = m[kwh_col].to_numpy(dtype=np.float64) * SCADA_TO_LABEL_FACTOR[g]  # D018
            v_ld = m["ldaps_ws10_near"].to_numpy(dtype=np.float64)
            rho = m["ldaps_rho_near"].to_numpy(dtype=np.float64)

            # --- ws_scale_g ---
            ok_s = (~outage.to_numpy()) & np.isfinite(v_sc) & np.isfinite(v_ld) & (v_ld >= self.ws_scale_min_ldaps)
            if ok_s.sum() < 100:
                raise ValueError(f"{g}: only {ok_s.sum()} rows for ws_scale")
            self.ws_scale_[g] = float(np.median(v_sc[ok_s] / v_ld[ok_s]))

            # --- PC_g on density-equivalent SCADA wind ---
            ok_p = (~outage.to_numpy()) & np.isfinite(v_sc) & np.isfinite(p_sc)
            if GROUP_MANUFACTURER[g] == "UNISON":  # D019
                dt = m["forecast_kst_dtm"]
                ok_p &= ((dt >= UNISON_PC_START) & (dt <= UNISON_PC_END_INCL)).to_numpy()
            dens = np.where(np.isfinite(rho), (rho / self.rho_bar_) ** (1.0 / 3.0), 1.0)
            v_eq_sc = v_sc * dens
            self.power_curves_[g] = fit_empirical_power_curve(
                v_eq_sc[ok_p], p_sc[ok_p], CAPACITY_KWH[g],
                bin_width=self.bin_width, min_count=self.min_bin_count,
            )
            self.fit_info_[g] = {
                "ws_scale": self.ws_scale_[g],
                "n_ws_scale_rows": int(ok_s.sum()),
                "n_pc_rows": int(ok_p.sum()),
                "pc_vmax_knot": float(self.power_curves_[g].v_knots[-1]),
                "pc_pmax": float(self.power_curves_[g].p_knots[-1]),
            }

        self.fitted_ = True
        return self

    # ----- guards / helpers ---------------------------------------------------
    def assert_disjoint(self, val_df: pd.DataFrame) -> None:
        """Leak guard: no validation timestamp may have been used during fit."""
        assert self.fitted_ and self._fit_times is not None, "Transformer not fitted"
        vt = pd.to_datetime(val_df["forecast_kst_dtm"]).to_numpy()
        overlap = np.isin(vt, self._fit_times)
        assert not overlap.any(), f"LEAK: {int(overlap.sum())} val rows share timestamps with fit fold"

    def equivalent_speed(self, v: np.ndarray, rho: np.ndarray) -> np.ndarray:
        """v * (rho / rho_bar)^(1/3); missing rho -> no density correction."""
        assert self.fitted_, "Transformer not fitted"
        v = np.asarray(v, dtype=np.float64)
        rho = np.asarray(rho, dtype=np.float64)
        dens = np.where(np.isfinite(rho), (rho / self.rho_bar_) ** (1.0 / 3.0), 1.0)
        return v * dens

    def density_factor(self, rho: np.ndarray) -> np.ndarray:
        assert self.fitted_, "Transformer not fitted"
        rho = np.asarray(rho, dtype=np.float64)
        return np.where(np.isfinite(rho), (rho / self.rho_bar_) ** (1.0 / 3.0), 1.0)

    def power_curve(self, g: str) -> PowerCurve:
        assert self.fitted_, "Transformer not fitted"
        return self.power_curves_[g]

    # ----- transform ----------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.fitted_, "Transformer not fitted"
        need = [
            "group_id", "ldaps_ws10_near", "ldaps_rho_near",
            f"ldaps_ws10_near{PREV_SUFFIX}", f"ldaps_rho_near{PREV_SUFFIX}",
        ]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise KeyError(f"transform requires {missing} (run add_forecast_physics_features)")

        out = df.copy()
        cols = {c: np.full(len(out), np.nan, dtype=np.float64) for c in FOLD_PHYSICS_COLS}
        gid = out["group_id"].to_numpy()
        for g in TARGET_COLS:
            idx = np.flatnonzero(gid == g)
            if len(idx) == 0:
                continue
            sub = out.iloc[idx]
            scale = self.ws_scale_[g]
            pc = self.power_curves_[g]

            v_hub = sub["ldaps_ws10_near"].to_numpy(dtype=np.float64) * scale
            v_eq = self.equivalent_speed(v_hub, sub["ldaps_rho_near"].to_numpy())
            p_exp = pc(v_eq)

            v_hub_prev = sub[f"ldaps_ws10_near{PREV_SUFFIX}"].to_numpy(dtype=np.float64) * scale
            v_eq_prev = self.equivalent_speed(v_hub_prev, sub[f"ldaps_rho_near{PREV_SUFFIX}"].to_numpy())
            p_prev = pc(v_eq_prev)
            has_prev = np.isfinite(p_prev) & np.isfinite(p_exp)

            cols["v_hub_est"][idx] = v_hub
            cols["v_eq"][idx] = v_eq
            cols["v_eq_cap18"][idx] = np.minimum(v_eq, V_EQ_CAP)
            cols["v_eq_excess18"][idx] = np.maximum(v_eq - V_EQ_CAP, 0.0)
            cols["p_exp_kwh"][idx] = p_exp
            cols["p_exp_win_kwh"][idx] = np.where(has_prev, 0.5 * (p_prev + p_exp), p_exp)

        for c, arr in cols.items():
            out[c] = arr
        return out

    def fit_summary(self) -> Dict[str, object]:
        assert self.fitted_, "Transformer not fitted"
        return {"rho_bar": self.rho_bar_, "groups": self.fit_info_}


def feature_list(base_feats: Sequence[str], use_physics: bool) -> List[str]:
    """E009 base features (+ F1/F2 forecast features + fold physics features if use_physics)."""
    feats = list(base_feats)
    if use_physics:
        feats += [c for c in FORECAST_PHYSICS_COLS + FOLD_PHYSICS_COLS if c not in feats]
    assert not (set(feats) & _FORBIDDEN_INPUT_COLS), "Target leaked into feature list"
    assert not any(c.endswith(PREV_SUFFIX) for c in feats), "*_prev1h helper columns are not features"
    assert len(feats) == len(set(feats)), "Duplicate feature columns"
    return feats
