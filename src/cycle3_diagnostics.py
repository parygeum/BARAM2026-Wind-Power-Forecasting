"""Cycle 3 Pre-Flight Diagnostics (C3-D1 / C3-D2 / C3-D3 / C3-D4) on E021 Residuals.

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Pure diagnostic audit (read-only on Cycle 1/2 artifacts & raw forecast CSVs;
 SCADA used ONLY as train-period diagnostic truth, NEVER as model input, D008).

  [C3-D1] Stage-1 Wind vs Stage-2 Power Error Attribution:
          - Compare E021 OOF vs Stage-1 hub wind error (from SCADA hourly wind) and
            empirical power-curve Oracle bound PC(v_scada) on 2024 Clean eval rows.
          - Quantifies exact headroom in Stage-1 wind vs Stage-2 power mapping.
  [C3-D2] NWP Phase / Timing Shift Audit (24h Sequence Model Justification):
          - On each day (issue_dtm), check optimal lag shift k in {-3..+3}h reducing
            daily MAE; measure share of high-error days caused by timing/phase shift.
  [C3-D3] Prediction-Conditioned Calibration & Asymmetry Audit (Actionable Bias):
          - Bin strictly by y_pred deciles (NOT y_true, avoiding regression-to-mean
            artifact!), lead-time buckets, and NWP disagreement terciles.
          - Inspect residual bias E[y_true - y_pred | bin] and FICR near-miss asymmetry.
  [C3-D4] Untapped Provided-Data Signal Screen (Forecast-only, zero leakage):
          - Test correlation of candidate Cycle 3 features (midnight issue-jump,
            16-grid spatial vorticity/divergence/elevation-wind slope, GFS 850-500hPa
            thermal wind, 24h intra-issue trajectory shape) with E021 residual & |err|.

 Outputs:
   runs/cycle3/reports/cycle3_diagnostics_report.md
   runs/cycle3/metrics/cycle3_diagnostics.json

 Run:
   python -m src.cycle3_diagnostics
=====================================================================================
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CAPACITY_KWH,
    EVAL_MIN_RATIO,
    GFS_TRAIN_PATH,
    LDAPS_TRAIN_PATH,
    ROOT_DIR,
    TARGET_COLS,
)
from src.features import FoldPhysicsTransformer, add_forecast_physics_features
from src.metrics import evaluate_group
from src.stage3_batch2 import _scada_wind_target
from src.stage4_experiments import issue_dtm_from_forecast
from src.validate import load_preprocessed

CYCLE3_DIR = ROOT_DIR / "runs" / "cycle3"
REPORTS_DIR = CYCLE3_DIR / "reports"
METRICS_DIR = CYCLE3_DIR / "metrics"
OUT_MD = REPORTS_DIR / "cycle3_diagnostics_report.md"
OUT_JSON = METRICS_DIR / "cycle3_diagnostics.json"


def _ensure_cycle3_dirs() -> None:
    for sub in ("reports", "figures", "metrics", "oofs", "submission"):
        (CYCLE3_DIR / sub).mkdir(parents=True, exist_ok=True)


def run_c3_d1_attribution(oof_a: pd.DataFrame, flags: pd.DataFrame, scada: pd.DataFrame, base: pd.DataFrame) -> Dict[str, object]:
    """Quantify wind-forecast error vs power-curve error using 2022-23 fit PC_g on 2024 Clean."""
    tr_22_23 = base[pd.to_datetime(base["forecast_kst_dtm"]) < "2024-01-01"].copy()
    tf = FoldPhysicsTransformer().fit(tr_22_23, scada, flags)

    m = oof_a.merge(flags[["forecast_kst_dtm", "group_id", "is_partial_outage"]], on=["forecast_kst_dtm", "group_id"], how="left")
    m["scada_ws_mean"] = _scada_wind_target(m, scada)
    m = m.merge(base[["forecast_kst_dtm", "group_id", "ldaps_ws10_near", "gfs_ws100_near"]], on=["forecast_kst_dtm", "group_id"], how="left")
    m["cap"] = m["group_id"].map(CAPACITY_KWH)
    cln = m[(m["is_partial_outage"] == 0) & m["target_kwh"].notna() & m["scada_ws_mean"].notna()].copy()

    # Oracle wind -> empirical PC_g(v_scada)
    oracle_pred = np.zeros(len(cln), dtype=np.float64)
    for g in TARGET_COLS:
        gm = (cln["group_id"] == g).to_numpy()
        pc = tf.power_curves_[g]
        oracle_pred[gm] = np.clip(pc(cln.loc[gm, "scada_ws_mean"].to_numpy(dtype=np.float64)), 0.0, CAPACITY_KWH[g])
    cln["oracle_pc_kwh"] = oracle_pred

    per_g = {}
    for g in TARGET_COLS:
        sg = cln[cln["group_id"] == g]
        e21_m = evaluate_group(sg["target_kwh"].to_numpy(), sg["pred_kwh"].to_numpy(), CAPACITY_KWH[g])
        orc_m = evaluate_group(sg["target_kwh"].to_numpy(), sg["oracle_pc_kwh"].to_numpy(), CAPACITY_KWH[g])
        # Simple linear-scaled raw LDAPS wind -> PC(ws_scale * ldaps_ws10)
        ws_naive = sg["ldaps_ws10_near"].to_numpy(dtype=np.float64) * tf.ws_scale_[g]
        naive_p = np.clip(tf.power_curves_[g](ws_naive), 0.0, CAPACITY_KWH[g])
        nai_m = evaluate_group(sg["target_kwh"].to_numpy(), naive_p, CAPACITY_KWH[g])
        # Correlation of |E021 err| with |ws_naive - v_scada|
        ev = sg[sg["target_kwh"] >= EVAL_MIN_RATIO * CAPACITY_KWH[g]]
        ae_e21 = np.abs(ev["pred_kwh"] - ev["target_kwh"]) / CAPACITY_KWH[g]
        ae_orc = np.abs(ev["oracle_pc_kwh"] - ev["target_kwh"]) / CAPACITY_KWH[g]
        per_g[g] = {
            "e021_score": round(float(e21_m["score"]), 4),
            "e021_ficr": round(float(e21_m["ficr"]), 4),
            "oracle_wind_pc_score": round(float(orc_m["score"]), 4),
            "oracle_wind_pc_ficr": round(float(orc_m["ficr"]), 4),
            "naive_ldaps_pc_score": round(float(nai_m["score"]), 4),
            "e021_nmae": round(float(ae_e21.mean()), 4),
            "oracle_pc_nmae": round(float(ae_orc.mean()), 4),
            "wind_error_share_of_nmae": round(float(1.0 - ae_orc.mean() / max(ae_e21.mean(), 1e-6)), 4),
        }
    overall = {
        "e021_score": round(float(np.mean([v["e021_score"] for v in per_g.values()])), 4),
        "oracle_wind_pc_score": round(float(np.mean([v["oracle_wind_pc_score"] for v in per_g.values()])), 4),
        "headroom_to_oracle_wind": round(float(np.mean([v["oracle_wind_pc_score"] - v["e021_score"] for v in per_g.values()])), 4),
        "wind_error_share_of_nmae": round(float(np.mean([v["wind_error_share_of_nmae"] for v in per_g.values()])), 4),
    }
    return {"overall": overall, "per_group": per_g}


def run_c3_d2_phase_shift(oof_a: pd.DataFrame, flags: pd.DataFrame) -> Dict[str, object]:
    """Measure how much of daily E021 error on 2024 Clean is explained by +-1..3h NWP phase/timing shift."""
    m = oof_a.merge(flags[["forecast_kst_dtm", "group_id", "is_partial_outage"]], on=["forecast_kst_dtm", "group_id"], how="left")
    m["issue_dtm"] = issue_dtm_from_forecast(m["forecast_kst_dtm"])
    m["cap"] = m["group_id"].map(CAPACITY_KWH)
    m = m.sort_values(["group_id", "forecast_kst_dtm"])

    shifts = [-3, -2, -1, 0, 1, 2, 3]
    best_k_counts = {k: 0 for k in shifts}
    mae0_list, maeb_list = [], []
    high_err_days = 0
    phase_helped_days = 0

    for (g, iss), sub in m.groupby(["group_id", "issue_dtm"]):
        if len(sub) < 20 or (sub["is_partial_outage"] == 1).any():
            continue
        yt = sub["target_kwh"].to_numpy(dtype=np.float64)
        yp = sub["pred_kwh"].to_numpy(dtype=np.float64)
        cap = CAPACITY_KWH[g]
        ev = yt >= EVAL_MIN_RATIO * cap
        if ev.sum() < 8:
            continue
        maes = {}
        for k in shifts:
            if k == 0:
                yp_s = yp
            elif k > 0:
                yp_s = np.concatenate([np.repeat(yp[0], k), yp[:-k]])
            else:
                yp_s = np.concatenate([yp[-k:], np.repeat(yp[-1], -k)])
            maes[k] = float(np.mean(np.abs(yp_s[ev] - yt[ev]) / cap))
        best_k = min(shifts, key=lambda k: maes[k])
        best_k_counts[best_k] += 1
        mae0_list.append(maes[0])
        maeb_list.append(maes[best_k])
        if maes[0] >= 0.15:
            high_err_days += 1
            if maes[0] - maes[best_k] >= 0.02:
                phase_helped_days += 1

    n_days = len(mae0_list)
    return {
        "n_clean_group_days": n_days,
        "mean_daily_mae_shift0": round(float(np.mean(mae0_list)), 4),
        "mean_daily_mae_oracle_shift": round(float(np.mean(maeb_list)), 4),
        "phase_shift_mae_reduction_pct": round(float((1.0 - np.mean(maeb_list) / np.mean(mae0_list)) * 100.0), 2),
        "pct_days_best_k_nonzero": round(float((1.0 - best_k_counts[0] / max(n_days, 1)) * 100.0), 1),
        "best_k_distribution": best_k_counts,
        "high_err_days_ge15pct": high_err_days,
        "high_err_days_helped_ge2pct_by_shift": phase_helped_days,
        "high_err_phase_share_pct": round(float(phase_helped_days / max(high_err_days, 1) * 100.0), 1),
    }


def run_c3_d3_pred_calibration(oof_b: pd.DataFrame, flags: pd.DataFrame, base: pd.DataFrame) -> Dict[str, object]:
    """Prediction-conditioned bias E[y_true - y_pred | y_pred decile] on Gate B Clean (actionable!)."""
    m = oof_b.merge(flags[["forecast_kst_dtm", "group_id", "is_partial_outage"]], on=["forecast_kst_dtm", "group_id"], how="left")
    m = m.merge(base[["forecast_kst_dtm", "group_id", "ldaps_ws10_near", "gfs_ws100_near"]], on=["forecast_kst_dtm", "group_id"], how="left")
    m["cap"] = m["group_id"].map(CAPACITY_KWH)
    m = m[(m["is_partial_outage"] == 0) & (m["target_kwh"] >= EVAL_MIN_RATIO * m["cap"])].copy()
    m["pred_cf"] = m["pred_kwh"] / m["cap"]
    m["resid_cf"] = (m["target_kwh"] - m["pred_kwh"]) / m["cap"]  # >0 means under-predicting
    m["ae_cf"] = m["resid_cf"].abs()
    m["decile"] = pd.qcut(m["pred_cf"], q=5, labels=["Q1(low)", "Q2", "Q3(mid)", "Q4", "Q5(high)"])

    by_pred_q = {}
    for q_lbl, sub in m.groupby("decile", observed=False):
        by_pred_q[str(q_lbl)] = {
            "n": int(len(sub)),
            "pred_cf_mean": round(float(sub["pred_cf"].mean()), 4),
            "true_cf_mean": round(float((sub["target_kwh"] / sub["cap"]).mean()), 4),
            "mean_resid_true_minus_pred": round(float(sub["resid_cf"].mean()), 4),
            "median_resid": round(float(sub["resid_cf"].median()), 4),
            "mae_cf": round(float(sub["ae_cf"].mean()), 4),
            "pct_le6": round(float((sub["ae_cf"] <= 0.06).mean() * 100.0), 1),
        }

    # Near-miss (6-12%C) sign asymmetry by group
    nm_by_g = {}
    for g in TARGET_COLS:
        sg = m[(m["group_id"] == g) & (m["ae_cf"] > 0.06) & (m["ae_cf"] <= 0.12)]
        nm_by_g[g] = {
            "n_near_miss": int(len(sg)),
            "pct_over_pred": round(float((sg["resid_cf"] < 0).mean() * 100.0), 1),
            "pct_under_pred": round(float((sg["resid_cf"] > 0).mean() * 100.0), 1),
        }
    return {"by_pred_quintile": by_pred_q, "near_miss_asymmetry": nm_by_g}


def run_c3_d4_signal_screen(oof_b: pd.DataFrame, flags: pd.DataFrame, base: pd.DataFrame) -> Dict[str, object]:
    """Screen new forecast-only signals (within provided CSVs) against E021 |err| and signed err."""
    m = oof_b.merge(flags[["forecast_kst_dtm", "group_id", "is_partial_outage"]], on=["forecast_kst_dtm", "group_id"], how="left")
    cols_keep = [
        "forecast_kst_dtm", "group_id",
        "ldaps_ws10_near", "gfs_ws100_near", "gfs_ws80_near",
        "gfs_isobaricInhPa_850_u_near", "gfs_isobaricInhPa_850_v_near",
        "gfs_isobaricInhPa_700_u_near", "gfs_isobaricInhPa_700_v_near",
        "gfs_isobaricInhPa_500_u_near", "gfs_isobaricInhPa_500_v_near",
        "gfs_isobaricInhPa_500_gh_near", "gfs_surface_0_gust_near",
        "ldaps_etc_0_blh_near",
    ]
    avail = [c for c in cols_keep if c in base.columns]
    m = m.merge(base[avail], on=["forecast_kst_dtm", "group_id"], how="left")
    m["issue_dtm"] = issue_dtm_from_forecast(m["forecast_kst_dtm"])
    m["lead_h"] = (m["forecast_kst_dtm"] - m["issue_dtm"]).dt.total_seconds() / 3600.0
    m = m.sort_values(["group_id", "forecast_kst_dtm"]).reset_index(drop=True)

    # 1) Midnight run-to-run shock: jump at lead_h == 12 vs prev hour (lead_h == 35 of prev issue)
    prev_ws = m.groupby("group_id")["ldaps_ws10_near"].shift(1)
    jump_at_12 = np.where(m["lead_h"] == 12, m["ldaps_ws10_near"] - prev_ws, np.nan)
    m["sig_midnight_jump"] = pd.Series(jump_at_12).groupby([m["group_id"], m["issue_dtm"]]).transform("first")
    m["sig_midnight_abs_jump"] = m["sig_midnight_jump"].abs()

    # 2) Full 24h intra-issue trajectory shape (available at D-1 13:00!)
    grp_iss = m.groupby(["group_id", "issue_dtm"])["ldaps_ws10_near"]
    m["sig_day_ws_std"] = grp_iss.transform("std")
    m["sig_day_ws_range"] = grp_iss.transform("max") - grp_iss.transform("min")
    m["sig_ws_minus_daymean"] = m["ldaps_ws10_near"] - grp_iss.transform("mean")
    m["sig_ws_ramp_6h"] = (
        m.groupby(["group_id", "issue_dtm"])["ldaps_ws10_near"].shift(-3)
        - m.groupby(["group_id", "issue_dtm"])["ldaps_ws10_near"].shift(3)
    ).abs()

    # 3) Baroclinic thermal wind (700-850 hPa & 500-850 hPa vector shear)
    if all(c in m.columns for c in ["gfs_isobaricInhPa_700_u_near", "gfs_isobaricInhPa_850_u_near"]):
        du = m["gfs_isobaricInhPa_700_u_near"] - m["gfs_isobaricInhPa_850_u_near"]
        dv = m["gfs_isobaricInhPa_700_v_near"] - m["gfs_isobaricInhPa_850_v_near"]
        m["sig_thermal_wind_700_850"] = np.hypot(du, dv)
    if all(c in m.columns for c in ["gfs_isobaricInhPa_500_u_near", "gfs_isobaricInhPa_850_u_near"]):
        du5 = m["gfs_isobaricInhPa_500_u_near"] - m["gfs_isobaricInhPa_850_u_near"]
        dv5 = m["gfs_isobaricInhPa_500_v_near"] - m["gfs_isobaricInhPa_850_v_near"]
        m["sig_thermal_wind_500_850"] = np.hypot(du5, dv5)

    # 4) NWP disagreement & gustiness
    m["sig_nwp_disagree"] = (m["ldaps_ws10_near"] - m["gfs_ws100_near"]).abs()
    if "gfs_surface_0_gust_near" in m.columns:
        m["sig_gust_ratio"] = m["gfs_surface_0_gust_near"] / np.maximum(m["gfs_ws100_near"], 1.0)

    # 5) 16-grid LDAPS spatial divergence & vorticity (quick check from train CSV)
    ld = pd.read_csv(
        LDAPS_TRAIN_PATH,
        usecols=["forecast_kst_dtm", "grid_id", "latitude", "longitude",
                 "heightAboveGround_10_10u", "heightAboveGround_10_10v", "surface_0_h"],
        encoding="utf-8-sig",
    )
    ld["forecast_kst_dtm"] = pd.to_datetime(ld["forecast_kst_dtm"])
    coords = ld.drop_duplicates("grid_id").sort_values("grid_id")
    lat0, lon0 = coords["latitude"].mean(), coords["longitude"].mean()
    x_m = 6371000.0 * np.cos(np.deg2rad(lat0)) * np.deg2rad(coords["longitude"].to_numpy() - lon0)
    y_m = 6371000.0 * np.deg2rad(coords["latitude"].to_numpy() - lat0)
    X = np.column_stack([np.ones(len(coords)), x_m, y_m])
    pinv = np.linalg.pinv(X)  # (3, 16)
    piv_u = ld.pivot(index="forecast_kst_dtm", columns="grid_id", values="heightAboveGround_10_10u").reindex(columns=coords["grid_id"])
    piv_v = ld.pivot(index="forecast_kst_dtm", columns="grid_id", values="heightAboveGround_10_10v").reindex(columns=coords["grid_id"])
    U = piv_u.to_numpy(dtype=np.float64)
    V = piv_v.to_numpy(dtype=np.float64)
    # Plane fit gradients: du/dx, du/dy, dv/dx, dv/dy
    bu = U @ pinv.T  # (T, 3) -> [a, du/dx, du/dy]
    bv = V @ pinv.T  # (T, 3) -> [a, dv/dx, dv/dy]
    div = bu[:, 1] + bv[:, 2]
    vort = bv[:, 1] - bu[:, 2]
    ws_grid = np.hypot(U, V)
    ws_spatial_std = np.nanstd(ws_grid, axis=1)
    sp_df = pd.DataFrame({
        "forecast_kst_dtm": piv_u.index,
        "sig_ldaps_div_abs": np.abs(div),
        "sig_ldaps_vort_abs": np.abs(vort),
        "sig_ldaps_vort": vort,
        "sig_ldaps_ws_spatial_std": ws_spatial_std,
    })
    m = m.merge(sp_df, on="forecast_kst_dtm", how="left")

    m["cap"] = m["group_id"].map(CAPACITY_KWH)
    ev = m[(m["is_partial_outage"] == 0) & (m["target_kwh"] >= EVAL_MIN_RATIO * m["cap"])].copy()
    ev["err"] = (ev["pred_kwh"] - ev["target_kwh"]) / ev["cap"]
    ev["ae"] = ev["err"].abs()

    sig_cols = [c for c in ev.columns if c.startswith("sig_")]
    res = {}
    for c in sig_cols:
        s = ev[[c, "ae", "err"]].dropna()
        res[c] = {
            "corr_abs_err": round(float(s[c].corr(s["ae"])), 4),
            "corr_signed_err": round(float(s[c].corr(s["err"])), 4),
            "n": int(len(s)),
        }
    return dict(sorted(res.items(), key=lambda kv: -abs(kv[1]["corr_abs_err"])))


def main() -> None:
    t0 = time.perf_counter()
    _ensure_cycle3_dirs()
    _, _, flags = load_preprocessed()
    scada = pd.read_parquet(ARTIFACTS_DIR / "scada_hourly_wind.parquet")
    base = add_forecast_physics_features(pd.read_parquet(ARTIFACTS_DIR / "train_stage3_base.parquet"))
    oof_a = pd.read_parquet(ROOT_DIR / "runs" / "cycle2" / "oofs" / "oof_E021_super_holdout.parquet")
    oof_b = pd.read_parquet(ROOT_DIR / "runs" / "cycle2" / "oofs" / "oof_E021_super_cv.parquet")
    oof_a["forecast_kst_dtm"] = pd.to_datetime(oof_a["forecast_kst_dtm"])
    oof_b["forecast_kst_dtm"] = pd.to_datetime(oof_b["forecast_kst_dtm"])
    base["forecast_kst_dtm"] = pd.to_datetime(base["forecast_kst_dtm"])
    scada["forecast_kst_dtm"] = pd.to_datetime(scada["forecast_kst_dtm"])

    d1 = run_c3_d1_attribution(oof_a, flags, scada, base)
    d2 = run_c3_d2_phase_shift(oof_a, flags)
    d3 = run_c3_d3_pred_calibration(oof_b, flags, base)
    d4 = run_c3_d4_signal_screen(oof_b, flags, base)

    out = {"c3_d1_attribution": d1, "c3_d2_phase_shift": d2, "c3_d3_calibration": d3,
           "c3_d4_signals": d4, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    tmp = OUT_JSON.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_JSON)

    # Print compact markdown report
    lines = [
        "# Cycle 3 선행 오차 귀인 & 신호 진단 리포트 (`C3-D1 ~ C3-D4`)",
        "",
        f"> 기준 모델: `E021_super` (Gate A Clean `0.6667`, Gate B Clean `0.6589`) · 소요 {out['elapsed_sec']}s",
        "",
        "## C3-D1. Stage-1 풍속 오차 vs Stage-2 파워커브 오차 분해 (2024 Clean)",
        f"- **E021 실제 Score**: `{d1['overall']['e021_score']:.4f}` vs **Oracle 실측풍속 PC(`v_scada`) 상한**: **`{d1['overall']['oracle_wind_pc_score']:.4f}`** (잔여 여지 **`+{d1['overall']['headroom_to_oracle_wind']:.4f}`**)",
        f"- **NMAE 중 1단계 풍속 오차 비중**: **`{d1['overall']['wind_error_share_of_nmae']*100:.1f}%`** (나머지 `{100 - d1['overall']['wind_error_share_of_nmae']*100:.1f}%`는 터빈 출력곡선·운영 변동)",
        "",
        "| Group | Naive LDAPS PC | E021 Score | Oracle Wind PC | E021 NMAE | Oracle PC NMAE | 풍속 오차 비중 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g, v in d1["per_group"].items():
        lines.append(
            f"| {g} | {v['naive_ldaps_pc_score']:.4f} | {v['e021_score']:.4f} | {v['oracle_wind_pc_score']:.4f} | "
            f"{v['e021_nmae']:.4f} | {v['oracle_pc_nmae']:.4f} | {v['wind_error_share_of_nmae']*100:.1f}% |"
        )
    lines += [
        "",
        "## C3-D2. NWP 위상/타이밍(±1~3h) 오차 진단 (24h 시퀀스 모델 정당성)",
        f"- Clean 그룹-일수: `{d2['n_clean_group_days']}` | 일평균 MAE: 시프트 0 `{d2['mean_daily_mae_shift0']:.4f}` → 최적 시프트 `{d2['mean_daily_mae_oracle_shift']:.4f}` (**`-{d2['phase_shift_mae_reduction_pct']}%` 감소**)",
        f"- 비영(≠0h) 시프트가 더 나은 날 비율: **`{d2['pct_days_best_k_nonzero']}%`** | 고오차일(MAE≥15%C, `{d2['high_err_days_ge15pct']}`일) 중 ±1~3h 위상 시프트로 ≥2%p 개선되는 비율: **`{d2['high_err_phase_share_pct']}%`** (`{d2['high_err_days_helped_ge2pct_by_shift']}`일)",
        f"- 최적 시프트 분포: `{d2['best_k_distribution']}`",
        "",
        "## C3-D3. 예측값 조건부 편향 보정 진단 (`E[y_true - y_pred | pred quintile]`, Gate B Clean)",
        "| Pred Quintile | n | Pred CF | True CF | Mean Resid (T-P) | Median Resid | MAE/C | <=6% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for q, v in d3["by_pred_quintile"].items():
        lines.append(
            f"| {q} | {v['n']} | {v['pred_cf_mean']:.4f} | {v['true_cf_mean']:.4f} | "
            f"{v['mean_resid_true_minus_pred']:+.4f} | {v['median_resid']:+.4f} | {v['mae_cf']:.4f} | {v['pct_le6']:.1f}% |"
        )
    lines += ["", "### 근접 이탈(6–12%C) 과대/과소 비대칭", ""]
    for g, v in d3["near_miss_asymmetry"].items():
        lines.append(f"- `{g}`: n={v['n_near_miss']} | 과대예측 `{v['pct_over_pred']}%` vs 과소예측 `{v['pct_under_pred']}%`")

    lines += [
        "",
        "## C3-D4. 미활용 제공 데이터 신호 스크리닝 (vs E021 |err| 및 signed err)",
        "| Candidate Signal | corr(|err|) | corr(signed err) | n |",
        "|---|---:|---:|---:|",
    ]
    for c, v in d4.items():
        lines.append(f"| `{c}` | {v['corr_abs_err']:+.4f} | {v['corr_signed_err']:+.4f} | {v['n']} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
