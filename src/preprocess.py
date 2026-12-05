"""Stage 1 preprocessing pipeline (T10, T11) strictly following D001-D023.

Produces cached parquet artifacts under C:\\WIndAi\\artifacts\\:
  - train_long.parquet       : (forecast_kst_dtm x group_id) weather + targets (no SCADA!)
  - test_long.parquet        : (forecast_kst_dtm x group_id) weather + forecast_id
  - scada_hourly_wind.parquet: separate train-only SCADA hourly wind & power sums (NEVER merge as raw input!)
  - outage_flags.parquet     : separate train-only full/partial outage flags per (forecast_kst_dtm x group_id)
  - preprocess_report.md     : T11 before/after integrity & correlation report
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CAPACITY_KWH,
    GFS_TEST_PATH,
    GFS_TRAIN_PATH,
    GROUP_MANUFACTURER,
    GROUP_TURBINES,
    LDAPS_DROP_CONST_COLS,
    LDAPS_TEST_PATH,
    LDAPS_TRAIN_PATH,
    OUTAGE_HIGH_WS_MS,
    PARTIAL_OUTAGE_POWER_KWH10M,
    PARTIAL_OUTAGE_WS_MS,
    SAMPLE_SUBMISSION_PATH,
    SCADA_UNISON_PATH,
    SCADA_VESTAS_PATH,
    TARGET_COLS,
    TRAIN_LABELS_PATH,
    UNISON_POWER_MAX,
    VESTAS_POWER_MAX,
    VESTAS_POWER_MIN,
)


def _calendar_features(dt: pd.Series) -> pd.DataFrame:
    dt = pd.to_datetime(dt)
    out = pd.DataFrame(index=dt.index)
    out["month"] = dt.dt.month.astype(np.int16)
    out["day"] = dt.dt.day.astype(np.int16)
    out["hour"] = dt.dt.hour.astype(np.int16)
    out["dayofweek"] = dt.dt.dayofweek.astype(np.int16)
    out["dayofyear"] = dt.dt.dayofyear.astype(np.int16)
    out["is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype(np.int8)
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)
    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
    return out


def aggregate_weather_df(df: pd.DataFrame, prefix: str, drop_const: bool = True) -> pd.DataFrame:
    """Aggregate multi-grid weather forecasts by forecast_kst_dtm.

    Also computes grid-level vector wind speeds BEFORE averaging (Wind_domain.md §3)
    and verifies lead_time_h in [12, 35].
    """
    df = df.copy()
    df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
    df["data_available_kst_dtm"] = pd.to_datetime(df["data_available_kst_dtm"])

    # Lead time in hours (D002 / A4: must be 12..35h)
    lead_h = (df["forecast_kst_dtm"] - df["data_available_kst_dtm"]).dt.total_seconds() / 3600.0
    if ((lead_h < 12.0) | (lead_h > 35.0)).any():
        raise ValueError(
            f"Lead time out of [12, 35]h in {prefix}: min={lead_h.min()}, max={lead_h.max()}"
        )
    df["_lead_time_h"] = lead_h

    # Grid-level vector wind speed before spatial aggregation
    if prefix == "ldaps":
        df["_ws10"] = np.hypot(df["heightAboveGround_10_10u"], df["heightAboveGround_10_10v"])
    elif prefix == "gfs":
        df["_ws10"] = np.hypot(df["heightAboveGround_10_10u"], df["heightAboveGround_10_10v"])
        df["_ws80"] = np.hypot(df["heightAboveGround_80_u"], df["heightAboveGround_80_v"])
        df["_ws100"] = np.hypot(df["heightAboveGround_100_100u"], df["heightAboveGround_100_100v"])

    meta_cols = {"forecast_kst_dtm", "data_available_kst_dtm", "grid_id", "latitude", "longitude"}
    const_drop = set(LDAPS_DROP_CONST_COLS) if (drop_const and prefix == "ldaps") else set()
    raw_value_cols = [
        c for c in df.columns if c not in meta_cols and c not in const_drop and not c.startswith("_")
    ]
    extra_cols = [c for c in df.columns if c.startswith("_")]

    grouped = df.groupby("forecast_kst_dtm", sort=True)
    agg_raw = grouped[raw_value_cols].mean()
    agg_raw.columns = [f"{prefix}_{c}_mean" for c in agg_raw.columns]

    agg_extra = grouped[extra_cols].mean()
    agg_extra.columns = [
        f"{prefix}_lead_time_h" if c == "_lead_time_h" else f"{prefix}{c}_mean"
        for c in agg_extra.columns
    ]

    out = pd.concat([agg_raw, agg_extra], axis=1).reset_index()
    return out


def process_scada(
    vestas_path: Path = SCADA_VESTAS_PATH,
    unison_path: Path = SCADA_UNISON_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Clean 10-min SCADA and aggregate to (t-1h, t] hourly wind & power sums.

    Returns:
      - scada_hourly: hourly wind speeds and group power sums (strictly separate from input features!)
      - turbine_hourly_power: per-turbine hourly kWh (for partial outage flag detection)
      - stats: cleaning counts for T11 report
    """
    stats: Dict[str, int] = {}

    # 1. VESTAS (12 turbines: G1=1..6, G2=7..12)
    vdf = pd.read_csv(vestas_path, encoding="utf-8-sig")
    vdf["kst_dtm"] = pd.to_datetime(vdf["kst_dtm"])
    vdf["hour_kst_dtm"] = vdf["kst_dtm"].dt.ceil("1h")

    v_pcols = [f"vestas_wtg{i:02d}_power_kw10m" for i in range(1, 13)]
    v_wcols = [f"vestas_wtg{i:02d}_ws" for i in range(1, 13)]

    v_raw_out = ((vdf[v_pcols] < VESTAS_POWER_MIN) | (vdf[v_pcols] > VESTAS_POWER_MAX)).sum().sum()
    stats["vestas_power_outliers_nulled"] = int(v_raw_out)
    vdf[v_pcols] = vdf[v_pcols].mask(
        (vdf[v_pcols] < VESTAS_POWER_MIN) | (vdf[v_pcols] > VESTAS_POWER_MAX)
    )

    # 1-hour sum only when all 6 ten-minute readings are valid (I004, D007)
    v_grp = vdf.groupby("hour_kst_dtm", sort=True)
    v_p_sum = v_grp[v_pcols].sum(min_count=6)
    v_ws_mean = v_grp[v_wcols].mean()

    # 2. UNISON (5 turbines: G3=1..5)
    udf = pd.read_csv(unison_path, encoding="utf-8-sig")
    udf["kst_dtm"] = pd.to_datetime(udf["kst_dtm"])
    udf["hour_kst_dtm"] = udf["kst_dtm"].dt.ceil("1h")

    u_pcols = [f"unison_wtg{i:02d}_power_kw10m" for i in range(1, 6)]
    u_wcols = [f"unison_wtg{i:02d}_ws" for i in range(1, 6)]
    u_dcols = [f"unison_wtg{i:02d}_wd" for i in range(1, 6)]

    u_raw_out = (udf[u_pcols] > UNISON_POWER_MAX).sum().sum()
    stats["unison_power_outliers_nulled"] = int(u_raw_out)
    udf[u_pcols] = udf[u_pcols].mask(udf[u_pcols] > UNISON_POWER_MAX)
    # Normalize UNISON wind direction -180..180 -> 0..360 (I013)
    udf[u_dcols] = udf[u_dcols] % 360.0

    u_grp = udf.groupby("hour_kst_dtm", sort=True)
    u_p_sum = u_grp[u_pcols].sum(min_count=6)
    u_ws_mean = u_grp[u_wcols].mean()

    # Combine hourly summary table
    idx = v_p_sum.index.union(u_p_sum.index).sort_values()
    scada_hourly = pd.DataFrame(index=idx)
    scada_hourly.index.name = "forecast_kst_dtm"

    g1_pcols = [f"{t}_power_kw10m" for t in GROUP_TURBINES["kpx_group_1"]]
    g2_pcols = [f"{t}_power_kw10m" for t in GROUP_TURBINES["kpx_group_2"]]
    g3_pcols = [f"{t}_power_kw10m" for t in GROUP_TURBINES["kpx_group_3"]]

    g1_wcols = [f"{t}_ws" for t in GROUP_TURBINES["kpx_group_1"]]
    g2_wcols = [f"{t}_ws" for t in GROUP_TURBINES["kpx_group_2"]]
    g3_wcols = [f"{t}_ws" for t in GROUP_TURBINES["kpx_group_3"]]

    # Group hourly power sum requires all turbines in the group to have valid 1h sums
    scada_hourly["g1_scada_kwh"] = v_p_sum[g1_pcols].sum(axis=1, min_count=6).reindex(idx)
    scada_hourly["g2_scada_kwh"] = v_p_sum[g2_pcols].sum(axis=1, min_count=6).reindex(idx)
    scada_hourly["g3_scada_kwh"] = u_p_sum[g3_pcols].sum(axis=1, min_count=5).reindex(idx)

    scada_hourly["vestas_ws_mean"] = v_ws_mean[v_wcols].mean(axis=1).reindex(idx)
    scada_hourly["unison_ws_mean"] = u_ws_mean[u_wcols].mean(axis=1).reindex(idx)
    scada_hourly["g1_ws_mean"] = v_ws_mean[g1_wcols].mean(axis=1).reindex(idx)
    scada_hourly["g2_ws_mean"] = v_ws_mean[g2_wcols].mean(axis=1).reindex(idx)
    scada_hourly["g3_ws_mean"] = u_ws_mean[g3_wcols].mean(axis=1).reindex(idx)

    turbine_hourly_power = pd.concat([v_p_sum.reindex(idx), u_p_sum.reindex(idx)], axis=1)
    return scada_hourly.reset_index(), turbine_hourly_power.reset_index().rename(
        columns={"hour_kst_dtm": "forecast_kst_dtm"}
    ), stats


def build_outage_flags(
    labels_df: pd.DataFrame,
    scada_hourly: pd.DataFrame,
    turbine_hourly_power: pd.DataFrame,
) -> pd.DataFrame:
    """Build train-period full and partial outage flags per (forecast_kst_dtm x group_id)."""
    sh = scada_hourly.set_index("forecast_kst_dtm")
    tp = turbine_hourly_power.set_index("forecast_kst_dtm")
    lb = labels_df.set_index("forecast_kst_dtm")

    ws_map = {
        "kpx_group_1": "g1_ws_mean",
        "kpx_group_2": "g2_ws_mean",
        "kpx_group_3": "g3_ws_mean",
    }

    rows = []
    for g in TARGET_COLS:
        t_pcols = [f"{t}_power_kw10m" for t in GROUP_TURBINES[g]]
        n_total = len(t_pcols)

        g_ws = sh[ws_map[g]].reindex(lb.index)
        g_y = lb[g]
        g_tp = tp[t_pcols].reindex(lb.index)

        high_wind = g_ws >= PARTIAL_OUTAGE_WS_MS
        # Turbine considered stopped if 1h sum <= 6 * 1.0 kWh during high wind
        stopped_mask = (g_tp <= 6.0 * PARTIAL_OUTAGE_POWER_KWH10M) & high_wind.to_numpy()[:, None]
        n_stopped = stopped_mask.sum(axis=1).astype(np.int16)

        is_full_outage = (g_y.notna() & (g_y <= 1.0) & (g_ws >= OUTAGE_HIGH_WS_MS)).astype(np.int8)
        is_partial_outage = (
            (n_stopped >= 1) & (n_stopped < n_total) & (is_full_outage == 0)
        ).astype(np.int8)
        is_i026_period = (
            (g == "kpx_group_3") & (lb.index >= pd.Timestamp("2024-10-01 01:00:00"))
        ).astype(np.int8)

        rows.append(
            pd.DataFrame(
                {
                    "forecast_kst_dtm": lb.index,
                    "group_id": g,
                    "n_turbines_total": n_total,
                    "n_turbines_stopped_high_wind": n_stopped,
                    "is_full_outage": is_full_outage.to_numpy(),
                    "is_partial_outage": is_partial_outage.to_numpy(),
                    "is_i026_2024q4_g3": is_i026_period,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def run_preprocess(save_artifacts: bool = True) -> Dict[str, object]:
    """Run full Stage 1 preprocessing and emit T11 comparison report."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load labels & sample submission
    labels_raw = pd.read_csv(TRAIN_LABELS_PATH, encoding="utf-8-sig")
    labels_raw["forecast_kst_dtm"] = pd.to_datetime(labels_raw["kst_dtm"])
    labels_clean = labels_raw[["forecast_kst_dtm", *TARGET_COLS]].copy()

    clip_counts = {}
    for g in TARGET_COLS:
        over = int((labels_clean[g] > CAPACITY_KWH[g]).sum())
        clip_counts[g] = over
        labels_clean[g] = labels_clean[g].clip(lower=0.0, upper=CAPACITY_KWH[g])

    sub_sample = pd.read_csv(SAMPLE_SUBMISSION_PATH, encoding="utf-8-sig")
    sub_sample["forecast_kst_dtm"] = pd.to_datetime(sub_sample["forecast_kst_dtm"])

    # 2. Aggregate LDAPS & GFS (train & test)
    ldaps_tr = pd.read_csv(LDAPS_TRAIN_PATH, encoding="utf-8-sig")
    gfs_tr = pd.read_csv(GFS_TRAIN_PATH, encoding="utf-8-sig")
    ldaps_te = pd.read_csv(LDAPS_TEST_PATH, encoding="utf-8-sig")
    gfs_te = pd.read_csv(GFS_TEST_PATH, encoding="utf-8-sig")

    w_tr = aggregate_weather_df(ldaps_tr, "ldaps", drop_const=True).merge(
        aggregate_weather_df(gfs_tr, "gfs", drop_const=True),
        on="forecast_kst_dtm",
        how="outer",
        validate="one_to_one",
    )
    w_te = aggregate_weather_df(ldaps_te, "ldaps", drop_const=True).merge(
        aggregate_weather_df(gfs_te, "gfs", drop_const=True),
        on="forecast_kst_dtm",
        how="outer",
        validate="one_to_one",
    )

    # Unify single lead_time_h column (combine_first for outer-merge safety)
    w_tr["lead_time_h"] = w_tr["ldaps_lead_time_h"].combine_first(w_tr["gfs_lead_time_h"])
    w_te["lead_time_h"] = w_te["ldaps_lead_time_h"].combine_first(w_te["gfs_lead_time_h"])
    w_tr = w_tr.drop(columns=["ldaps_lead_time_h", "gfs_lead_time_h"])
    w_te = w_te.drop(columns=["ldaps_lead_time_h", "gfs_lead_time_h"])

    # Add calendar features
    w_tr = pd.concat([w_tr, _calendar_features(w_tr["forecast_kst_dtm"])], axis=1)
    w_te = pd.concat([w_te, _calendar_features(w_te["forecast_kst_dtm"])], axis=1)

    # 3. Build long-format train & test tables (forecast_kst_dtm x group_id)
    train_wide = labels_clean.merge(w_tr, on="forecast_kst_dtm", how="left", validate="one_to_one")
    test_wide = sub_sample[["forecast_id", "forecast_kst_dtm"]].merge(
        w_te, on="forecast_kst_dtm", how="left", validate="one_to_one"
    )

    weather_feat_cols = [c for c in w_tr.columns if c != "forecast_kst_dtm"]

    train_long_parts = []
    test_long_parts = []
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]
        mfg = GROUP_MANUFACTURER[g]

        tr_g = train_wide[["forecast_kst_dtm", *weather_feat_cols]].copy()
        tr_g["group_id"] = g
        tr_g["manufacturer"] = mfg
        tr_g["capacity_kwh"] = cap
        tr_g["target_kwh"] = train_wide[g].to_numpy()
        tr_g["capacity_factor"] = tr_g["target_kwh"] / cap
        train_long_parts.append(tr_g)

        te_g = test_wide[["forecast_id", "forecast_kst_dtm", *weather_feat_cols]].copy()
        te_g["group_id"] = g
        te_g["manufacturer"] = mfg
        te_g["capacity_kwh"] = cap
        test_long_parts.append(te_g)

    train_long = pd.concat(train_long_parts, ignore_index=True)
    test_long = pd.concat(test_long_parts, ignore_index=True)

    # 4. Separate SCADA hourly wind & outage flags (train only)
    scada_hourly, turbine_hourly_power, scada_stats = process_scada()
    outage_flags = build_outage_flags(labels_clean, scada_hourly, turbine_hourly_power)

    # 5. T11 before/after integrity & SCADA-label correlation verification
    sh_chk = labels_clean.merge(scada_hourly, on="forecast_kst_dtm", how="left")
    corr_report = {}
    ratio_report = {}
    for g, sc_col in [
        ("kpx_group_1", "g1_scada_kwh"),
        ("kpx_group_2", "g2_scada_kwh"),
        ("kpx_group_3", "g3_scada_kwh"),
    ]:
        valid = sh_chk[g].notna() & sh_chk[sc_col].notna()
        corr_report[g] = float(sh_chk.loc[valid, g].corr(sh_chk.loc[valid, sc_col]))
        pos = valid & (sh_chk[sc_col] > 100.0)
        ratio_report[g] = float((sh_chk.loc[pos, g] / sh_chk.loc[pos, sc_col]).median())

    outage_summary = (
        outage_flags.groupby("group_id")[
            ["is_full_outage", "is_partial_outage", "is_i026_2024q4_g3"]
        ]
        .sum()
        .to_dict(orient="index")
    )

    report_lines = [
        "# T11 전처리 전후 비교 및 정합성 검증 리포트",
        "",
        "## 1. 테이블 크기 및 결측 현황",
        f"- `train_long`: {train_long.shape[0]:,}행 × {train_long.shape[1]}열 (26,304시간 × 3그룹)",
        f"- `test_long`: {test_long.shape[0]:,}행 × {test_long.shape[1]}열 (8,760시간 × 3그룹)",
        f"- `scada_hourly_wind` (별도 저장, 피처 미혼입): {scada_hourly.shape[0]:,}행 × {scada_hourly.shape[1]}열",
        f"- `outage_flags` (별도 저장, 학습 구간만): {outage_flags.shape[0]:,}행 × {outage_flags.shape[1]}열",
        f"- 학습 기상 피처 결측 셀 총합: {int(train_long[weather_feat_cols].isna().sum().sum())}",
        f"- 테스트 기상 피처 결측 셀 총합: {int(test_long[weather_feat_cols].isna().sum().sum())} (I010 극소 결측)",
        f"- 리드타임 범위: 학습 {w_tr['lead_time_h'].min():.0f}~{w_tr['lead_time_h'].max():.0f}h / 테스트 {w_te['lead_time_h'].min():.0f}~{w_te['lead_time_h'].max():.0f}h",
        "",
        "## 2. 정제 처리 건수 (규칙 반영 확인)",
        f"- VESTAS SCADA 이상치(`< -50` 또는 `> 5,000`) NaN 처리 (I001): **{scada_stats['vestas_power_outliers_nulled']:,}건**",
        f"- UNISON SCADA 이상치(`> 840`) NaN 처리 (D017): **{scada_stats['unison_power_outliers_nulled']:,}건**",
        f"- 라벨 설비용량 초과 클리핑 (I007): {clip_counts}",
        f"- LDAPS 상수 컬럼 제외 (I019): `{LDAPS_DROP_CONST_COLS}`",
        "",
        "## 3. 정제 후 SCADA 합 vs 라벨 정합성 (핵심 관계 유지 검증)",
    ]
    for g in TARGET_COLS:
        report_lines.append(
            f"- `{g}`: Pearson 상관 = **{corr_report[g]:.5f}** | 중앙값 비율(라벨/SCADA) = **{ratio_report[g]:.4f}**"
        )
    report_lines.extend(["", "## 4. 정지 플래그 집계 (학습 기간 전체, 시간 단위)"])
    for g, d in outage_summary.items():
        report_lines.append(
            f"- `{g}`: 전체 정지(`is_full_outage`)={int(d['is_full_outage'])}h | "
            f"부분 정지(`is_partial_outage`)={int(d['is_partial_outage'])}h | "
            f"I026(2024Q4 G3)={int(d['is_i026_2024q4_g3'])}h"
        )
    report_md = "\n".join(report_lines) + "\n"

    if save_artifacts:
        train_long.to_parquet(ARTIFACTS_DIR / "train_long.parquet", index=False)
        test_long.to_parquet(ARTIFACTS_DIR / "test_long.parquet", index=False)
        scada_hourly.to_parquet(ARTIFACTS_DIR / "scada_hourly_wind.parquet", index=False)
        outage_flags.to_parquet(ARTIFACTS_DIR / "outage_flags.parquet", index=False)
        (ARTIFACTS_DIR / "preprocess_report.md").write_text(report_md, encoding="utf-8")

    return {
        "train_long": train_long,
        "test_long": test_long,
        "scada_hourly": scada_hourly,
        "outage_flags": outage_flags,
        "report_md": report_md,
        "corr_report": corr_report,
        "ratio_report": ratio_report,
    }


if __name__ == "__main__":
    out = run_preprocess(save_artifacts=True)
    print(out["report_md"])
