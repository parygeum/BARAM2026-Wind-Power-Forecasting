"""Cycle 2 pre-flight diagnostics: C2-D1 (stop timeline), C2-D2 (adversarial validation),
C2-D3 (UNISON high-wind early-stop curve P(stop|v)).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Outputs (Cycle 2 symmetric layout, runs/cycle2/):
   runs/cycle2/reports/cycle2_diagnostics_report.md
   runs/cycle2/metrics/cycle2_diagnostics.json
 Nothing else is written. Raw files (train/, test/) and artifacts/ caches are READ-ONLY.

 [0] Load & clean 10-min SCADA (analysis only - never a model input, D008)
       VESTAS  power < -50 or > 5000 -> NaN (I001)
       UNISON  power > 840 -> NaN (D017),  wd % 360 (I013)
       month of a 10-min record kst_dtm=t (interval (t-10m, t]) = period(t - 1s)   (D002 rule)
       ws_ref  = per-manufacturer site median wind (robust to a stopped turbine's own anemometer)

 [1] C2-D1  per-turbine x month stop timeline (R2: 2025 availability risk)
       stop% (own)  = #{P<=1 kWh/10m & ws_own>=6} / #{P valid & ws_own>=6}       (primary)
       stop% (ref)  = same with ws_ref>=6                                          (robust)
       longest consecutive P<=1 run per month [h] (valid rows only; gap > 6h breaks a run)
       LONG_STOP  : stop%_ref >= 50 (n_high_ref >= 36) or longest run >= 72h
       ELEVATED   : stop%_own >= 20 (n_high_own >= 36)
       focus months 2024-10 / 2024-11 / 2024-12 + tail-stop at end of SCADA (ongoing into 2025?)
       group availability A_g,m = 1 - mean_k(stop%_ref)/100

 [2] C2-D2  adversarial validation 2022-2024 (train) vs 2025 (test)
       rows     : representative group kpx_group_1 only (weather is shared) -> 26,304h vs 8,760h
       features : numeric ldaps_*_mean / gfs_*_mean common to artifacts/train_stage3_base.parquet
                  and artifacts/test_long.parquet (calendar / lead time excluded)
       split    : StratifiedGroupKFold(5, shuffle, seed 42), group = day block floor(t - 1h)
       model    : LightGBM binary classifier -> OOF AUC, fold AUCs, gain importance Top-15
       extras   : LDAPS-only / GFS-only AUC + gain share (source decomposition),
                  reference AUC 2024 vs 2022-2023 (natural year-to-year drift),
                  mean OOF p(test) by train year (which year looks most like 2025),
                  KS / standardized mean diff / p90 of Top-15, wind p50/p90 by year

 [3] C2-D3  UNISON P(stop | v), v in [14, 26) m/s, 1 m/s bins, 2023-2024 10-min SCADA
       stop = P <= 1 kWh/10m; Wilson 95% CI; logistic fit sigma(b0 + b1 v), v50 = -b0/b1
       variants: all | excl_I026 (wtg01 >= 2024-10) | excl_I026_I027_maint
                 maint = turbine-day with >= 90% stops among 6 <= ws_ref < 14 rows (n >= 12)
       I018 split (2023Q1-Q3 vs 2023Q4~ quantized) and VESTAS reference curve

 [4] Write markdown report + JSON, print console summary.

 Leakage note: this module is a pure diagnostic. SCADA is used only for analysis statistics
 over the training period; test-period data used is forecast weather only (C2-D2). No model,
 feature, or statistic produced here is fed into a predictor without a separate, fold-internal
 experiment (see runs/cycle2/reports/cycle2_design_spec.md).

 Applied decisions/issues: D002 D008 D017 D020(day-block grouping spirit) D030 I001 I013 I017
                           I018 I026 I027

 Run:
   python -m src.cycle2_diagnostics                # all three diagnostics
   python -m src.cycle2_diagnostics --only D1,D3   # subset
   python -m src.cycle2_diagnostics --smoke        # fast (D2: 100 trees, 3 folds)
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    PARTIAL_OUTAGE_POWER_KWH10M,
    RANDOM_SEED,
    ROOT_DIR,
    SCADA_UNISON_PATH,
    SCADA_VESTAS_PATH,
    UNISON_POWER_MAX,
    VESTAS_POWER_MAX,
    VESTAS_POWER_MIN,
)

# ---------------------------------------------------------------------------
# 0. Constants / paths
# ---------------------------------------------------------------------------

CYCLE2_DIR = ROOT_DIR / "runs" / "cycle2"
REPORTS_DIR = CYCLE2_DIR / "reports"
METRICS_DIR = CYCLE2_DIR / "metrics"
REPORT_PATH = REPORTS_DIR / "cycle2_diagnostics_report.md"
JSON_PATH = METRICS_DIR / "cycle2_diagnostics.json"

TRAIN_BASE_PATH = ARTIFACTS_DIR / "train_stage3_base.parquet"
TEST_LONG_PATH = ARTIFACTS_DIR / "test_long.parquet"

STOP_KWH10M = PARTIAL_OUTAGE_POWER_KWH10M          # 1.0 kWh / 10 min
HIGH_WS = 6.0                                       # m/s (OUTAGE_HIGH_WS_MS)
MIN_HIGH_ROWS = 36                                  # 6 h of 10-min rows for a reliable month %
LONG_STOP_PCT = 50.0
ELEVATED_PCT = 20.0
LONG_RUN_H = 72.0
RUN_GAP_BREAK_H = 6.0
FOCUS_MONTHS = ("2024-10", "2024-11", "2024-12")

REP_GROUP = "kpx_group_1"
EXPECTED_N_TRAIN, EXPECTED_N_TEST = 26304, 8760
ADV_TOPK = 15

D3_BINS = np.arange(14.0, 27.0, 1.0)                # edges 14..26 -> 12 bins
I026_TURBINE = "unison_wtg01"
I026_START = pd.Timestamp("2024-10-01 00:10:00")
I027_WINDOWS = (
    (pd.Timestamp("2024-01-22 00:00:00"), pd.Timestamp("2024-01-25 00:00:00")),
    (pd.Timestamp("2024-02-21 00:00:00"), pd.Timestamp("2024-02-24 00:00:00")),
)
I018_QUANT_START = pd.Timestamp("2023-10-01 00:10:00")
MAINT_WS_LO, MAINT_WS_HI, MAINT_STOP_RATIO, MAINT_MIN_ROWS = 6.0, 14.0, 0.90, 12

_FORBIDDEN = {"target_kwh", "capacity_factor"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def _clean_nans(obj):
    """Recursively turn float NaN/inf into None so json.dump emits valid JSON."""
    if isinstance(obj, dict):
        return {str(k): _clean_nans(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_nans(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _fmt(v, nd: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "—"
        return f"{v:.{nd}f}"
    return str(v)


def _md_table(rows: Sequence[Dict[str, object]], cols: Sequence[str], nd: int = 3) -> str:
    if not rows:
        return "_(no rows)_\n"
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_fmt(r.get(c), nd) for c in cols) + " |")
    return "\n".join(out) + "\n"


def _wilson(k: float, n: float, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


# ---------------------------------------------------------------------------
# [0] SCADA loading / cleaning
# ---------------------------------------------------------------------------

def load_scada(kind: str) -> Tuple[pd.DataFrame, List[str]]:
    """Return cleaned wide 10-min SCADA (+ ws_ref, month) and turbine prefixes."""
    if kind == "vestas":
        df = pd.read_csv(SCADA_VESTAS_PATH, encoding="utf-8-sig")
        turbines = [f"vestas_wtg{i:02d}" for i in range(1, 13)]
    elif kind == "unison":
        df = pd.read_csv(SCADA_UNISON_PATH, encoding="utf-8-sig")
        turbines = [f"unison_wtg{i:02d}" for i in range(1, 6)]
    else:
        raise ValueError(kind)
    df["kst_dtm"] = pd.to_datetime(df["kst_dtm"])
    df = df.sort_values("kst_dtm", kind="mergesort").reset_index(drop=True)
    assert not df["kst_dtm"].duplicated().any(), f"{kind}: duplicated kst_dtm"

    pcols = [f"{t}_power_kw10m" for t in turbines]
    wcols = [f"{t}_ws" for t in turbines]
    if kind == "vestas":
        bad = (df[pcols] < VESTAS_POWER_MIN) | (df[pcols] > VESTAS_POWER_MAX)     # I001
    else:
        bad = df[pcols] > UNISON_POWER_MAX                                         # D017
        dcols = [f"{t}_wd" for t in turbines]
        df[dcols] = df[dcols] % 360.0                                              # I013
    df.attrs["n_power_nulled"] = int(bad.to_numpy().sum())
    df[pcols] = df[pcols].mask(bad)

    df["ws_ref"] = df[wcols].median(axis=1, skipna=True)
    df["month"] = (df["kst_dtm"] - pd.Timedelta(seconds=1)).dt.to_period("M").astype(str)
    return df, turbines


# ---------------------------------------------------------------------------
# [1] C2-D1 stop timeline
# ---------------------------------------------------------------------------

def _stop_runs(ts: pd.Series, stopped: pd.Series) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive stop runs on valid rows. Each run = (first_ts - 10min, last_ts]."""
    ts = ts.to_numpy()
    st = stopped.to_numpy(dtype=bool)
    if len(ts) == 0:
        return []
    gap_break = np.zeros(len(ts), dtype=bool)
    gap_break[1:] = (ts[1:] - ts[:-1]) > np.timedelta64(int(RUN_GAP_BREAK_H * 3600), "s")
    runs = []
    start = None
    prev = None
    for i in range(len(ts)):
        if st[i] and (start is None or gap_break[i]):
            if start is not None:
                runs.append((start, prev))
            start = ts[i]
        elif not st[i] and start is not None:
            runs.append((start, prev))
            start = None
        prev = ts[i]
    if start is not None:
        runs.append((start, prev))
    ten = np.timedelta64(10, "m")
    return [(pd.Timestamp(a - ten), pd.Timestamp(b)) for a, b in runs]


def _longest_run_by_month(runs, months: Sequence[str]) -> Dict[str, float]:
    out = {m: 0.0 for m in months}
    for a, b in runs:
        if (b - a) < pd.Timedelta(hours=1):
            continue
        for m in months:
            p = pd.Period(m, "M")
            ms, me = p.start_time, (p + 1).start_time
            lo, hi = max(a, ms), min(b, me)
            if hi > lo:
                out[m] = max(out[m], (hi - lo).total_seconds() / 3600.0)
    return out


def diag_d1_stop_timeline(scada: Dict[str, Tuple[pd.DataFrame, List[str]]]) -> Dict[str, object]:
    rows: List[Dict[str, object]] = []
    tails: List[Dict[str, object]] = []
    for kind, (df, turbines) in scada.items():
        months = sorted(df["month"].unique())
        data_end = df["kst_dtm"].max()
        for t in turbines:
            p = df[f"{t}_power_kw10m"]
            w = df[f"{t}_ws"]
            valid = p.notna()
            stop = valid & (p <= STOP_KWH10M)
            hi_own = valid & (w >= HIGH_WS)
            hi_ref = valid & (df["ws_ref"] >= HIGH_WS)
            agg = pd.DataFrame({
                "month": df["month"],
                "n_rows": 1,
                "n_power_nan": (~valid).astype(int),
                "n_high_own": hi_own.astype(int),
                "n_stop_own": (hi_own & stop).astype(int),
                "n_high_ref": hi_ref.astype(int),
                "n_stop_ref": (hi_ref & stop).astype(int),
            }).groupby("month").sum()

            vmask = valid.to_numpy()
            runs = _stop_runs(df.loc[vmask, "kst_dtm"], stop[vmask])
            longest = _longest_run_by_month(runs, months)

            for m, r in agg.iterrows():
                pct_own = 100.0 * r.n_stop_own / r.n_high_own if r.n_high_own > 0 else float("nan")
                pct_ref = 100.0 * r.n_stop_ref / r.n_high_ref if r.n_high_ref > 0 else float("nan")
                long_flag = (
                    (r.n_high_ref >= MIN_HIGH_ROWS and pct_ref >= LONG_STOP_PCT)
                    or longest.get(m, 0.0) >= LONG_RUN_H
                )
                elev_flag = r.n_high_own >= MIN_HIGH_ROWS and pct_own >= ELEVATED_PCT
                rows.append({
                    "manufacturer": kind, "turbine": t, "month": m,
                    "n_rows": int(r.n_rows), "power_nan_pct": 100.0 * r.n_power_nan / r.n_rows,
                    "n_high_own": int(r.n_high_own), "stop_pct_own": pct_own,
                    "n_high_ref": int(r.n_high_ref), "stop_pct_ref": pct_ref,
                    "longest_stop_run_h": longest.get(m, 0.0),
                    "flag": "LONG_STOP" if long_flag else ("ELEVATED" if elev_flag else ""),
                })

            # tail: is the turbine stopped (or silent) at the end of the SCADA record?
            prod = valid & (p > STOP_KWH10M)
            last_prod = df.loc[prod, "kst_dtm"].max() if prod.any() else pd.NaT
            last_valid = df.loc[valid, "kst_dtm"].max() if valid.any() else pd.NaT
            tail_h = (data_end - last_prod).total_seconds() / 3600.0 if pd.notna(last_prod) else float("nan")
            # high-wind hours (ref) since last production, if any
            if pd.notna(last_prod):
                after = df["kst_dtm"] > last_prod
                tail_hi_ref_h = float(((df["ws_ref"] >= HIGH_WS) & after).sum()) / 6.0
            else:
                tail_hi_ref_h = float("nan")
            tails.append({
                "manufacturer": kind, "turbine": t,
                "data_end": data_end, "last_productive": last_prod, "last_valid_power": last_valid,
                "tail_stop_h": tail_h, "tail_high_wind_ref_h": tail_hi_ref_h,
                "stopped_at_end": bool(np.isfinite(tail_h) and tail_h >= 24.0 and tail_hi_ref_h >= 6.0),
            })

    tl = pd.DataFrame(rows)
    focus = tl[tl["month"].isin(FOCUS_MONTHS)].copy()
    focus_rows = focus.sort_values(["month", "manufacturer", "turbine"]).to_dict("records")
    flagged = focus[focus["flag"] != ""].sort_values(["month", "turbine"]).to_dict("records")

    # all-period LONG_STOP months (for the whole timeline overview)
    long_all = tl[tl["flag"] == "LONG_STOP"].sort_values(["turbine", "month"])
    long_all_rows = long_all[["turbine", "month", "stop_pct_own", "stop_pct_ref",
                              "longest_stop_run_h"]].to_dict("records")

    # group availability per month (ref-wind based)
    gmap = {**{f"vestas_wtg{i:02d}": "kpx_group_1" for i in range(1, 7)},
            **{f"vestas_wtg{i:02d}": "kpx_group_2" for i in range(7, 13)},
            **{f"unison_wtg{i:02d}": "kpx_group_3" for i in range(1, 6)}}
    tl["group_id"] = tl["turbine"].map(gmap)
    avail = (
        tl.assign(av=1.0 - tl["stop_pct_ref"] / 100.0)
        .groupby(["group_id", "month"])["av"].mean().unstack("group_id").sort_index()
    )
    avail_rows = [{"month": m, **{g: float(v) for g, v in r.items()}} for m, r in avail.iterrows()]

    # wide pivot (turbine x month, stop%_own) for heatmap-style overview
    pivot = tl.pivot_table(index="turbine", columns="month", values="stop_pct_own")
    return {
        "definition": {
            "stop": f"power <= {STOP_KWH10M} kWh/10m",
            "high_wind": f"ws >= {HIGH_WS} m/s (own anemometer; 'ref' = manufacturer site median)",
            "long_stop": f"stop_pct_ref >= {LONG_STOP_PCT} (n_high_ref >= {MIN_HIGH_ROWS}) "
                         f"or longest run >= {LONG_RUN_H} h",
            "elevated": f"stop_pct_own >= {ELEVATED_PCT} (n_high_own >= {MIN_HIGH_ROWS})",
            "month_rule": "period(kst_dtm - 1s) (10-min interval end convention, D002)",
        },
        "n_power_nulled": {k: v[0].attrs.get("n_power_nulled", 0) for k, v in scada.items()},
        "focus_months": list(FOCUS_MONTHS),
        "focus_table": focus_rows,
        "focus_flagged": flagged,
        "long_stop_all_months": long_all_rows,
        "tail_status": tails,
        "group_availability_by_month": avail_rows,
        "stop_pct_own_pivot": {t: {m: (None if pd.isna(v) else float(v)) for m, v in r.items()}
                               for t, r in pivot.iterrows()},
    }


# ---------------------------------------------------------------------------
# [2] C2-D2 adversarial validation
# ---------------------------------------------------------------------------

def _load_adv_frames() -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    tr = pd.read_parquet(TRAIN_BASE_PATH)
    te = pd.read_parquet(TEST_LONG_PATH)
    for d in (tr, te):
        d["forecast_kst_dtm"] = pd.to_datetime(d["forecast_kst_dtm"])
    tr = tr[tr["group_id"] == REP_GROUP].sort_values("forecast_kst_dtm").reset_index(drop=True)
    te = te[te["group_id"] == REP_GROUP].sort_values("forecast_kst_dtm").reset_index(drop=True)
    assert not (_FORBIDDEN & set(te.columns)), "test frame must not carry targets"

    def _cands(d: pd.DataFrame) -> set:
        return {
            c for c in d.columns
            if (c.startswith("ldaps_") or c.startswith("gfs_")) and c.endswith("_mean")
            and pd.api.types.is_numeric_dtype(d[c])
        }

    feats = sorted(_cands(tr) & _cands(te))
    # drop constants (in either set) - they carry no shift information
    feats = [c for c in feats if tr[c].nunique(dropna=True) > 1 or te[c].nunique(dropna=True) > 1]
    assert feats, "no common ldaps_/gfs_ *_mean features between train base and test_long"
    assert not (_FORBIDDEN & set(feats))
    return tr, te, feats


def _adv_cv(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_splits: int,
            n_estimators: int, seed: int = RANDOM_SEED) -> Dict[str, object]:
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    gain = np.zeros(X.shape[1])
    fold_auc = []
    for tr_idx, va_idx in cv.split(X, y, groups):
        assert not (set(groups[tr_idx]) & set(groups[va_idx])), "day block split leaked"
        clf = lgb.LGBMClassifier(
            n_estimators=n_estimators, learning_rate=0.05, num_leaves=31, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        clf.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = clf.predict_proba(X.iloc[va_idx])[:, 1]
        fold_auc.append(float(roc_auc_score(y[va_idx], oof[va_idx])))
        gain += clf.booster_.feature_importance(importance_type="gain")
    assert np.isfinite(oof).all()
    gain_share = gain / gain.sum() if gain.sum() > 0 else gain
    return {
        "auc": float(roc_auc_score(y, oof)),
        "fold_auc": fold_auc,
        "fold_auc_std": float(np.std(fold_auc)),
        "oof": oof,
        "gain_share": pd.Series(gain_share, index=X.columns).sort_values(ascending=False),
    }


def diag_d2_adversarial(smoke: bool = False) -> Dict[str, object]:
    from scipy.stats import ks_2samp

    tr, te, feats = _load_adv_frames()
    n_tr, n_te = len(tr), len(te)
    warn = []
    if (n_tr, n_te) != (EXPECTED_N_TRAIN, EXPECTED_N_TEST):
        warn.append(f"row counts {n_tr}/{n_te} != expected {EXPECTED_N_TRAIN}/{EXPECTED_N_TEST}")

    X = pd.concat([tr[feats], te[feats]], ignore_index=True).astype(np.float32)
    y = np.r_[np.zeros(n_tr, dtype=int), np.ones(n_te, dtype=int)]
    dt = pd.concat([tr["forecast_kst_dtm"], te["forecast_kst_dtm"]], ignore_index=True)
    day = (dt - pd.Timedelta(hours=1)).dt.floor("D")
    groups = pd.factorize(day)[0]
    assert pd.Series(y).groupby(groups).nunique().max() == 1, "a day block mixes train and test"

    n_splits, n_est = (3, 100) if smoke else (5, 400)

    res_all = _adv_cv(X, y, groups, n_splits, n_est)
    src = np.array(["LDAPS" if c.startswith("ldaps_") else "GFS" for c in feats])
    l_cols = [c for c, s in zip(feats, src) if s == "LDAPS"]
    g_cols = [c for c, s in zip(feats, src) if s == "GFS"]
    res_l = _adv_cv(X[l_cols], y, groups, n_splits, n_est) if l_cols else None
    res_g = _adv_cv(X[g_cols], y, groups, n_splits, n_est) if g_cols else None

    # reference: 2024 vs 2022-2023 inside train (natural year-to-year drift)
    yr_tr = (tr["forecast_kst_dtm"] - pd.Timedelta(hours=1)).dt.year.to_numpy()
    y_ref = (yr_tr == 2024).astype(int)
    g_ref = groups[:n_tr]
    res_ref = _adv_cv(X.iloc[:n_tr].reset_index(drop=True), y_ref, g_ref, n_splits, n_est)

    # mean OOF p(test) per train year
    p_tr = res_all["oof"][:n_tr]
    year_sim = {int(yy): float(p_tr[yr_tr == yy].mean()) for yy in sorted(np.unique(yr_tr))}

    share = res_all["gain_share"]
    src_share = {"LDAPS": float(share[[c for c in share.index if c.startswith("ldaps_")]].sum()),
                 "GFS": float(share[[c for c in share.index if c.startswith("gfs_")]].sum())}

    top = []
    for rank, (c, s) in enumerate(share.head(ADV_TOPK).items(), start=1):
        a, b = tr[c].dropna().to_numpy(), te[c].dropna().to_numpy()
        pooled_sd = math.sqrt(0.5 * (a.var() + b.var())) if len(a) and len(b) else float("nan")
        top.append({
            "rank": rank, "feature": c, "source": "LDAPS" if c.startswith("ldaps_") else "GFS",
            "gain_share": float(s),
            "train_mean": float(a.mean()), "test_mean": float(b.mean()),
            "train_p90": float(np.percentile(a, 90)), "test_p90": float(np.percentile(b, 90)),
            "smd": float((b.mean() - a.mean()) / pooled_sd) if pooled_sd and pooled_sd > 0 else float("nan"),
            "ks": float(ks_2samp(a, b).statistic),
        })

    # wind level check by year (incl. 2025)
    wind_cols = [c for c in ("ldaps_ws10_mean", "gfs_ws100_mean") if c in feats]
    yr_all = (dt - pd.Timedelta(hours=1)).dt.year.to_numpy()
    yr_all = np.where(y == 1, 2025, yr_all)  # 2026-01-01 00:00 belongs to 2025 by (t-1h)
    wind_by_year = []
    for yy in sorted(np.unique(yr_all)):
        m = yr_all == yy
        row = {"year": int(yy), "n_hours": int(m.sum())}
        for c in wind_cols:
            v = X.loc[m, c].to_numpy(dtype=np.float64)
            row[f"{c}_p50"] = float(np.nanpercentile(v, 50))
            row[f"{c}_p90"] = float(np.nanpercentile(v, 90))
        wind_by_year.append(row)

    auc = res_all["auc"]
    verdict = ("no action (AUC <= 0.60)" if auc <= 0.60 else
               "moderate shift: check extrapolation of top features in E017 (0.60 < AUC <= 0.75)"
               if auc <= 0.75 else
               "strong shift: register density-ratio weighting candidate after E021 (AUC > 0.75)")
    return {
        "rep_group": REP_GROUP, "n_train": n_tr, "n_test": n_te, "n_features": len(feats),
        "n_ldaps_features": len(l_cols), "n_gfs_features": len(g_cols),
        "split": f"StratifiedGroupKFold({n_splits}, shuffle, seed={RANDOM_SEED}), group=day block",
        "n_estimators": n_est, "warnings": warn,
        "auc_all": auc, "fold_auc_all": res_all["fold_auc"], "fold_auc_std_all": res_all["fold_auc_std"],
        "auc_ldaps_only": res_l["auc"] if res_l else None,
        "auc_gfs_only": res_g["auc"] if res_g else None,
        "auc_ref_2024_vs_2022_23": res_ref["auc"],
        "auc_excess_over_ref": auc - res_ref["auc"],
        "gain_share_by_source": src_share,
        "mean_oof_p_test_by_train_year": year_sim,
        "most_2025_like_train_year": max(year_sim, key=year_sim.get) if year_sim else None,
        "top_features": top,
        "wind_by_year": wind_by_year,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# [3] C2-D3 UNISON P(stop | v)
# ---------------------------------------------------------------------------

def _long_format(df: pd.DataFrame, turbines: Sequence[str]) -> pd.DataFrame:
    parts = []
    for t in turbines:
        parts.append(pd.DataFrame({
            "kst_dtm": df["kst_dtm"].to_numpy(),
            "turbine": t,
            "ws": df[f"{t}_ws"].to_numpy(dtype=np.float64),
            "ws_ref": df["ws_ref"].to_numpy(dtype=np.float64),
            "power": df[f"{t}_power_kw10m"].to_numpy(dtype=np.float64),
        }))
    lf = pd.concat(parts, ignore_index=True)
    lf = lf[lf["ws"].notna() & lf["power"].notna()].reset_index(drop=True)
    lf["stop"] = lf["power"] <= STOP_KWH10M
    lf["day"] = (lf["kst_dtm"] - pd.Timedelta(seconds=1)).dt.floor("D")
    return lf


def _maint_mask(lf: pd.DataFrame) -> pd.Series:
    """Turbine-days that look like maintenance: >=90% stops in the normal-operation wind band."""
    band = (lf["ws_ref"] >= MAINT_WS_LO) & (lf["ws_ref"] < MAINT_WS_HI)
    g = lf[band].groupby(["turbine", "day"])["stop"].agg(["mean", "size"])
    bad = g[(g["mean"] >= MAINT_STOP_RATIO) & (g["size"] >= MAINT_MIN_ROWS)].index
    key = pd.MultiIndex.from_frame(lf[["turbine", "day"]])
    return pd.Series(key.isin(bad), index=lf.index)


def _bin_curve(lf: pd.DataFrame, ws_col: str = "ws") -> List[Dict[str, object]]:
    sub = lf[(lf[ws_col] >= D3_BINS[0]) & (lf[ws_col] < D3_BINS[-1])]
    b = pd.cut(sub[ws_col], D3_BINS, right=False)
    agg = sub.groupby(b, observed=False)["stop"].agg(["size", "sum"])
    out = []
    for iv, r in agg.iterrows():
        n, k = int(r["size"]), int(r["sum"])
        lo, hi = _wilson(k, n)
        out.append({"bin": f"[{iv.left:.0f},{iv.right:.0f})", "v_mid": float(iv.mid), "n": n,
                    "n_stop": k, "p_stop": (k / n) if n else float("nan"),
                    "ci_lo": lo, "ci_hi": hi})
    return out


def _logit_fit(lf: pd.DataFrame) -> Dict[str, float]:
    sub = lf[(lf["ws"] >= D3_BINS[0]) & (lf["ws"] < D3_BINS[-1])]
    if sub["stop"].nunique() < 2 or len(sub) < 50:
        return {"b0": float("nan"), "b1": float("nan"), "v50": float("nan"), "n": int(len(sub))}
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6, max_iter=1000)
    m.fit(sub[["ws"]].to_numpy(), sub["stop"].to_numpy().astype(int))
    b0, b1 = float(m.intercept_[0]), float(m.coef_[0, 0])
    return {"b0": b0, "b1": b1, "v50": (-b0 / b1) if b1 != 0 else float("nan"), "n": int(len(sub)),
            "p_at_20": float(1 / (1 + math.exp(-(b0 + b1 * 20.0)))),
            "p_at_22": float(1 / (1 + math.exp(-(b0 + b1 * 22.0))))}


def diag_d3_unison_pstop(scada: Dict[str, Tuple[pd.DataFrame, List[str]]]) -> Dict[str, object]:
    udf, uturb = scada["unison"]
    lf = _long_format(udf, uturb)
    lf = lf[(lf["kst_dtm"] > pd.Timestamp("2023-01-01 00:00:00"))
            & (lf["kst_dtm"] <= pd.Timestamp("2025-01-01 00:00:00"))].reset_index(drop=True)

    is_i026 = (lf["turbine"] == I026_TURBINE) & (lf["kst_dtm"] >= I026_START)
    is_i027 = pd.Series(False, index=lf.index)
    for a, b in I027_WINDOWS:
        is_i027 |= (lf["kst_dtm"] > a) & (lf["kst_dtm"] <= b)
    is_maint = _maint_mask(lf)

    variants = {
        "all": lf,
        "excl_I026": lf[~is_i026],
        "excl_I026_I027_maint": lf[~is_i026 & ~is_i027 & ~is_maint],
    }
    curves = {k: _bin_curve(v) for k, v in variants.items()}
    fits = {k: _logit_fit(v) for k, v in variants.items()}

    main = variants["excl_I026_I027_maint"]
    quant = main["kst_dtm"] >= I018_QUANT_START
    i018 = {"2023Q1-Q3": _bin_curve(main[~quant]), "2023Q4-2024": _bin_curve(main[quant])}
    by_ref_ws = _bin_curve(main, ws_col="ws_ref")

    per_turbine = {}
    for t in uturb:
        sub = main[(main["turbine"] == t) & (main["ws"] >= 20.0) & (main["ws"] < 26.0)]
        per_turbine[t] = {"n_ge20": int(len(sub)),
                          "p_stop_ge20": float(sub["stop"].mean()) if len(sub) else float("nan")}

    # VESTAS reference (2022-2024, maintenance-excluded)
    vdf, vturb = scada["vestas"]
    vlf = _long_format(vdf, vturb)
    vlf = vlf[~_maint_mask(vlf)]
    vestas_curve = _bin_curve(vlf)

    ge20 = main[(main["ws"] >= 20.0) & (main["ws"] < 26.0)]
    k, n = int(ge20["stop"].sum()), int(len(ge20))
    lo, hi = _wilson(k, n)
    return {
        "period": "UNISON 2023-01-01 00:10 .. 2025-01-01 00:00 (10-min records)",
        "stop_def": f"power <= {STOP_KWH10M} kWh/10m",
        "bins": "1 m/s, [14, 26)",
        "n_excluded": {"I026": int(is_i026.sum()), "I027": int(is_i027.sum()),
                       "maint_turbine_days_rows": int(is_maint.sum())},
        "curves": curves,
        "logistic": fits,
        "ge20_main": {"n": n, "n_stop": k, "p_stop": (k / n) if n else float("nan"),
                      "ci_lo": lo, "ci_hi": hi,
                      "e017c_trigger": bool(np.isfinite(lo) and lo >= 0.30)},
        "i018_split": i018,
        "curve_by_site_ref_ws": by_ref_ws,
        "per_turbine_ge20": per_turbine,
        "vestas_reference": vestas_curve,
    }


# ---------------------------------------------------------------------------
# [4] report
# ---------------------------------------------------------------------------

def _report_md(res: Dict[str, object]) -> str:
    L: List[str] = []
    L.append("# Cycle 2 선행 진단 리포트 (C2-D1 / C2-D2 / C2-D3)\n")
    L.append(f"> 생성: `python -m src.cycle2_diagnostics` · {res['meta']['generated_at']} · "
             f"소요 {res['meta']['elapsed_s']:.1f}s{' · **SMOKE**' if res['meta']['smoke'] else ''}\n")
    L.append("> 순수 진단 모듈: SCADA는 학습 기간 분석 통계로만 사용, 어떤 산출물도 모델 입력으로 직접 사용하지 않음(D008).\n")

    d1 = res.get("C2_D1")
    if d1:
        L.append("\n## C2-D1 호기별·월별 정지 타임라인 (R2)\n")
        L.append(f"- 정지 정의: {d1['definition']['stop']}, 고풍속: {d1['definition']['high_wind']}")
        L.append(f"- LONG_STOP: {d1['definition']['long_stop']} / ELEVATED: {d1['definition']['elevated']}")
        L.append(f"- 정제로 NaN 처리된 출력 값: {d1['n_power_nulled']}\n")
        L.append("### 2024-10 ~ 2024-12 플래그 호기\n")
        L.append(_md_table(d1["focus_flagged"], ["month", "turbine", "flag", "n_high_own",
                                                 "stop_pct_own", "stop_pct_ref",
                                                 "longest_stop_run_h", "power_nan_pct"], 1))
        L.append("\n### 학습 종료 시점 정지 지속 여부 (2025 이월 위험)\n")
        L.append(_md_table(d1["tail_status"], ["turbine", "last_productive", "tail_stop_h",
                                               "tail_high_wind_ref_h", "stopped_at_end"], 1))
        L.append("\n### 2024Q4 전 호기 월별 정지율\n")
        L.append(_md_table(d1["focus_table"], ["month", "turbine", "n_high_own", "stop_pct_own",
                                               "stop_pct_ref", "longest_stop_run_h", "flag"], 1))
        L.append("\n### 그룹별 월 가용률 A = 1 − mean(stop%_ref)/100 (최근 6개월)\n")
        L.append(_md_table(d1["group_availability_by_month"][-6:],
                           ["month", "kpx_group_1", "kpx_group_2", "kpx_group_3"], 3))
        L.append("\n### 전 기간 LONG_STOP 호기-월\n")
        L.append(_md_table(d1["long_stop_all_months"], ["turbine", "month", "stop_pct_own",
                                                        "stop_pct_ref", "longest_stop_run_h"], 1))

    d2 = res.get("C2_D2")
    if d2:
        L.append("\n## C2-D2 Adversarial Validation (2022–2024 vs 2025)\n")
        L.append(f"- 표본: `{d2['rep_group']}` 시각 Train {d2['n_train']:,}h vs Test {d2['n_test']:,}h, "
                 f"공통 피처 {d2['n_features']}개 (LDAPS {d2['n_ldaps_features']}, GFS {d2['n_gfs_features']})")
        L.append(f"- 분할: {d2['split']}, trees={d2['n_estimators']}")
        if d2["warnings"]:
            L.append(f"- ⚠ {d2['warnings']}")
        L.append(f"- **AUC (all) = {d2['auc_all']:.4f}** (fold std {d2['fold_auc_std_all']:.4f}) · "
                 f"LDAPS-only {_fmt(d2['auc_ldaps_only'], 4)} · GFS-only {_fmt(d2['auc_gfs_only'], 4)}")
        L.append(f"- 대조군 AUC (2024 vs 2022–23) = {d2['auc_ref_2024_vs_2022_23']:.4f} → "
                 f"초과분 {d2['auc_excess_over_ref']:+.4f}")
        L.append(f"- Gain 점유율: LDAPS {d2['gain_share_by_source']['LDAPS']:.3f} / "
                 f"GFS {d2['gain_share_by_source']['GFS']:.3f}")
        L.append(f"- 학습 연도별 평균 OOF p(test): {d2['mean_oof_p_test_by_train_year']} → "
                 f"2025와 가장 유사: **{d2['most_2025_like_train_year']}**")
        L.append(f"- 판정: **{d2['verdict']}**\n")
        L.append("### Top-15 분포 이동 피처\n")
        L.append(_md_table(d2["top_features"], ["rank", "feature", "source", "gain_share",
                                                "train_mean", "test_mean", "train_p90",
                                                "test_p90", "smd", "ks"], 3))
        L.append("\n### 연도별 풍속 수준\n")
        cols = list(d2["wind_by_year"][0].keys()) if d2["wind_by_year"] else []
        L.append(_md_table(d2["wind_by_year"], cols, 2))

    d3 = res.get("C2_D3")
    if d3:
        L.append("\n## C2-D3 UNISON 고풍속 조기 정지 곡선 P(stop|v) (I017)\n")
        L.append(f"- 기간: {d3['period']}, 정지: {d3['stop_def']}, 구간: {d3['bins']}")
        L.append(f"- 제외 행: {d3['n_excluded']}")
        g = d3["ge20_main"]
        L.append(f"- **v ≥ 20 m/s (main 변형)**: n={g['n']:,}, P(stop)={_fmt(g['p_stop'])} "
                 f"[{_fmt(g['ci_lo'])}, {_fmt(g['ci_hi'])}] → E017c 트리거: **{g['e017c_trigger']}**")
        for k, f in d3["logistic"].items():
            L.append(f"- logistic[{k}]: b0={_fmt(f['b0'])}, b1={_fmt(f['b1'])}, v50={_fmt(f['v50'], 2)} m/s, "
                     f"p(20)={_fmt(f.get('p_at_20'))}, p(22)={_fmt(f.get('p_at_22'))}")
        cols = ["bin", "n", "n_stop", "p_stop", "ci_lo", "ci_hi"]
        for k, c in d3["curves"].items():
            L.append(f"\n### 변형 `{k}`\n")
            L.append(_md_table(c, cols, 3))
        for k, c in d3["i018_split"].items():
            L.append(f"\n### I018 분리: {k} (main 변형)\n")
            L.append(_md_table(c, cols, 3))
        L.append("\n### 사이트 중앙값 풍속 기준 구간화 (main 변형)\n")
        L.append(_md_table(d3["curve_by_site_ref_ws"], cols, 3))
        L.append("\n### 호기별 v ≥ 20 m/s 정지율 (main 변형)\n")
        L.append(_md_table([{"turbine": t, **v} for t, v in d3["per_turbine_ge20"].items()],
                           ["turbine", "n_ge20", "p_stop_ge20"], 3))
        L.append("\n### VESTAS 대조 곡선 (2022–2024, 정비 제외)\n")
        L.append(_md_table(d3["vestas_reference"], cols, 3))
    return "\n".join(L) + "\n"


def _console_summary(res: Dict[str, object]) -> None:
    print("=" * 78)
    print("CYCLE 2 DIAGNOSTICS SUMMARY")
    print("=" * 78)
    d1 = res.get("C2_D1")
    if d1:
        print("[C2-D1] flagged turbines in 2024-10..12:")
        if not d1["focus_flagged"]:
            print("   (none)")
        for r in d1["focus_flagged"]:
            print(f"   {r['month']} {r['turbine']:<14} {r['flag']:<9} stop_own={_fmt(r['stop_pct_own'], 1)}% "
                  f"stop_ref={_fmt(r['stop_pct_ref'], 1)}% longest={r['longest_stop_run_h']:.1f}h")
        ongoing = [t["turbine"] for t in d1["tail_status"] if t["stopped_at_end"]]
        print(f"   stopped at end of SCADA (-> 2025 carry-over risk): {ongoing or 'none'}")
    d2 = res.get("C2_D2")
    if d2:
        print(f"[C2-D2] AUC all={d2['auc_all']:.4f} | LDAPS={_fmt(d2['auc_ldaps_only'], 4)} "
              f"GFS={_fmt(d2['auc_gfs_only'], 4)} | ref(2024 vs 22-23)={d2['auc_ref_2024_vs_2022_23']:.4f}")
        print(f"   gain share LDAPS/GFS = {d2['gain_share_by_source']['LDAPS']:.3f}/"
              f"{d2['gain_share_by_source']['GFS']:.3f}; most 2025-like year = {d2['most_2025_like_train_year']}")
        for r in d2["top_features"][:5]:
            print(f"   #{r['rank']:<2} {r['feature']:<45} gain={r['gain_share']:.3f} "
                  f"smd={_fmt(r['smd'], 2)} ks={_fmt(r['ks'], 3)}")
        print(f"   verdict: {d2['verdict']}")
    d3 = res.get("C2_D3")
    if d3:
        g = d3["ge20_main"]
        f = d3["logistic"]["excl_I026_I027_maint"]
        print(f"[C2-D3] UNISON v>=20: P(stop)={_fmt(g['p_stop'])} [{_fmt(g['ci_lo'])},{_fmt(g['ci_hi'])}] "
              f"n={g['n']} | v50={_fmt(f['v50'], 2)} m/s | E017c trigger={g['e017c_trigger']}")
    print(f"-> {REPORT_PATH}")
    print(f"-> {JSON_PATH}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def run_diagnostics(only: Optional[Sequence[str]] = None, smoke: bool = False) -> Dict[str, object]:
    t0 = time.time()
    todo = {s.strip().upper() for s in (only or ["D1", "D2", "D3"])}
    unknown = todo - {"D1", "D2", "D3"}
    if unknown:
        raise ValueError(f"unknown diagnostics: {unknown}")

    res: Dict[str, object] = {}
    scada = None
    if todo & {"D1", "D3"}:
        print("[0] loading SCADA ...", flush=True)
        scada = {"vestas": load_scada("vestas"), "unison": load_scada("unison")}
    if "D1" in todo:
        print("[1] C2-D1 stop timeline ...", flush=True)
        res["C2_D1"] = diag_d1_stop_timeline(scada)
    if "D2" in todo:
        print("[2] C2-D2 adversarial validation ...", flush=True)
        res["C2_D2"] = diag_d2_adversarial(smoke=smoke)
    if "D3" in todo:
        print("[3] C2-D3 UNISON P(stop|v) ...", flush=True)
        res["C2_D3"] = diag_d3_unison_pstop(scada)

    res["meta"] = {"generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "elapsed_s": time.time() - t0, "smoke": smoke, "only": sorted(todo)}

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    payload = _clean_nans(json.loads(json.dumps(res, default=_json_default)))
    tmp = JSON_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(JSON_PATH)
    REPORT_PATH.write_text(_report_md(res), encoding="utf-8")
    _console_summary(res)
    return res


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Cycle 2 diagnostics (C2-D1/D2/D3)")
    ap.add_argument("--only", type=str, default=None, help="comma list of D1,D2,D3")
    ap.add_argument("--smoke", action="store_true", help="fast D2 (3 folds, 100 trees)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = _parse_args()
    run_diagnostics(only=a.only.split(",") if a.only else None, smoke=a.smoke)
