"""Stage 2 Targeted EDA: B5, D5, D6, E1-E3, and E002 FICR error decomposition (Q1-Q10)."""
from __future__ import annotations

import json
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CAPACITY_KWH,
    GFS_TRAIN_PATH,
    INFO_XLSX_PATH,
    LDAPS_TRAIN_PATH,
    TARGET_COLS,
    TRAIN_LABELS_PATH,
)
from src.metrics import evaluate_group


def _parse_dms_pair(s: str) -> Tuple[float, float]:
    """Parse Google DMS coordinate string like `37°16'55.61"N 128°57'02.10"E` -> (lat, lon)."""
    matches = re.findall(r"(\d+)°(\d+)'([\d.]+)\"([NSEW])", str(s))
    if len(matches) != 2:
        raise ValueError(f"Cannot parse DMS coordinate: {s}")
    vals = []
    for d, m, sec, hemi in matches:
        dec = float(d) + float(m) / 60.0 + float(sec) / 3600.0
        if hemi in ("S", "W"):
            dec = -dec
        vals.append(dec)
    return vals[0], vals[1]


def _haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(a))


def analyze_d5_spatial_mapping() -> Tuple[Dict[str, object], List[str]]:
    """D5: Parse info.xlsx turbine coordinates and map nearest LDAPS/GFS grids per group."""
    raw = pd.read_excel(INFO_XLSX_PATH, header=3)
    df = raw.dropna(subset=["좌표(Google)"]).copy()
    df["KPX그룹"] = df["KPX그룹"].ffill().astype(int)
    df["group_id"] = df["KPX그룹"].map({1: "kpx_group_1", 2: "kpx_group_2", 3: "kpx_group_3"})
    coords = df["좌표(Google)"].apply(_parse_dms_pair)
    df["lat"] = [c[0] for c in coords]
    df["lon"] = [c[1] for c in coords]

    ldaps_g = (
        pd.read_csv(LDAPS_TRAIN_PATH, usecols=["grid_id", "latitude", "longitude", "surface_0_h"], nrows=32, encoding="utf-8-sig")
        .drop_duplicates("grid_id")
        .sort_values("grid_id")
        .reset_index(drop=True)
    )
    gfs_g = (
        pd.read_csv(GFS_TRAIN_PATH, usecols=["grid_id", "latitude", "longitude"], nrows=18, encoding="utf-8-sig")
        .drop_duplicates("grid_id")
        .sort_values("grid_id")
        .reset_index(drop=True)
    )

    mapping: Dict[str, object] = {"groups": {}, "ldaps_grids": ldaps_g.to_dict(orient="records"), "gfs_grids": gfs_g.to_dict(orient="records")}
    lines = ["## 1. D5: 터빈–기상 격자 공간 매핑 (`info.xlsx` 17기 기준)"]

    for g in TARGET_COLS:
        sub = df[df["group_id"] == g]
        c_lat, c_lon = float(sub["lat"].mean()), float(sub["lon"].mean())

        l_dist = _haversine_km(c_lat, c_lon, ldaps_g["latitude"].to_numpy(), ldaps_g["longitude"].to_numpy())
        g_dist = _haversine_km(c_lat, c_lon, gfs_g["latitude"].to_numpy(), gfs_g["longitude"].to_numpy())

        l_order = np.argsort(l_dist)
        g_order = np.argsort(g_dist)

        l_top3 = [
            {
                "grid_id": int(ldaps_g.loc[i, "grid_id"]),
                "dist_km": round(float(l_dist[i]), 3),
                "elev_m": round(float(ldaps_g.loc[i, "surface_0_h"]), 1),
            }
            for i in l_order[:3]
        ]
        g_top3 = [
            {"grid_id": int(gfs_g.loc[i, "grid_id"]), "dist_km": round(float(g_dist[i]), 3)}
            for i in g_order[:3]
        ]
        mapping["groups"][g] = {
            "centroid_lat": round(c_lat, 6),
            "centroid_lon": round(c_lon, 6),
            "n_turbines": int(len(sub)),
            "ldaps_top3": l_top3,
            "gfs_top3": g_top3,
            "ldaps_nearest_id": l_top3[0]["grid_id"],
            "gfs_nearest_id": g_top3[0]["grid_id"],
        }
        lines.append(
            f"- `{g}` 중심({c_lat:.4f}N, {c_lon:.4f}E, {len(sub)}기): "
            f"LDAPS 최근접 `grid_id={l_top3[0]['grid_id']}` ({l_top3[0]['dist_km']} km, 고도 {l_top3[0]['elev_m']} m) / "
            f"상위3={[x['grid_id'] for x in l_top3]} | "
            f"GFS 최근접 `grid_id={g_top3[0]['grid_id']}` ({g_top3[0]['dist_km']} km)"
        )

    (ARTIFACTS_DIR / "grid_mapping.json").write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    return mapping, lines


def analyze_b5_stuck_values() -> List[str]:
    """B5: Longest consecutive identical non-zero value runs in train_labels.csv."""
    lb = pd.read_csv(TRAIN_LABELS_PATH, encoding="utf-8-sig")
    lines = ["", "## 2. B5: 라벨 고정값(Stuck Value) 점검 (0 제외 연속 동일값)"]
    for g in TARGET_COLS:
        s = lb[g]
        # Identify runs of identical non-null, positive values
        valid = s.notna() & (s > 0)
        run_id = (s != s.shift(1)).cumsum()
        runs = s[valid].groupby(run_id[valid]).agg(["count", "first"])
        max_len = int(runs["count"].max()) if len(runs) else 0
        ge4 = int((runs["count"] >= 4).sum()) if len(runs) else 0
        top3 = runs.sort_values("count", ascending=False).head(3)
        top_str = ", ".join([f"{int(r['count'])}h(값={r['first']:.1f})" for _, r in top3.iterrows()])
        lines.append(f"- `{g}`: 최장 연속 동일 양수 = **{max_len}h**, 4시간 이상 연속 건수 = {ge4}건 (상위: {top_str})")
    return lines


def analyze_d6_forecast_vs_scada(train_long: pd.DataFrame, scada: pd.DataFrame) -> List[str]:
    """D6: Forecast wind speed vs SCADA real wind speed correlation & bias."""
    w = train_long[train_long["group_id"] == "kpx_group_1"][
        ["forecast_kst_dtm", "ldaps_ws10_mean", "gfs_ws10_mean", "gfs_ws80_mean", "gfs_ws100_mean"]
    ].merge(scada[["forecast_kst_dtm", "vestas_ws_mean", "unison_ws_mean"]], on="forecast_kst_dtm", how="left")

    lines = ["", "## 3. D6: 예보 풍속 vs SCADA 실측 허브(117 m) 풍속 편향 분석"]
    for sc_col, label in [("vestas_ws_mean", "VESTAS 실측"), ("unison_ws_mean", "UNISON 실측")]:
        sub = w.dropna(subset=[sc_col])
        lines.append(f"### {label} (평균 {sub[sc_col].mean():.2f} m/s, n={len(sub):,})")
        for fc_col in ["ldaps_ws10_mean", "gfs_ws10_mean", "gfs_ws80_mean", "gfs_ws100_mean"]:
            corr = sub[fc_col].corr(sub[sc_col])
            bias = (sub[fc_col] - sub[sc_col]).mean()
            ratio = sub[sc_col].mean() / sub[fc_col].mean()
            lines.append(
                f"  - `{fc_col}`: 상관=**{corr:.4f}** | 예보평균={sub[fc_col].mean():.2f} | "
                f"편향(예보-실측)={bias:+.2f} m/s | 실측/예보 비={ratio:.3f}"
            )
    return lines


def analyze_e1_e2_distribution_shift(train_long: pd.DataFrame, test_long: pd.DataFrame) -> List[str]:
    """E1 & E2: Year-by-year (2022-2024) and 2025 Test weather & target shift."""
    w_tr = train_long[train_long["group_id"] == "kpx_group_1"].copy()
    w_tr["year"] = pd.to_datetime(w_tr["forecast_kst_dtm"]).dt.year
    # Fix 2025-01-01 00:00 belonging to 2024
    w_tr.loc[w_tr["forecast_kst_dtm"] == pd.Timestamp("2025-01-01 00:00:00"), "year"] = 2024

    w_te = test_long[test_long["group_id"] == "kpx_group_1"].copy()
    w_te["year"] = 2025

    comb = pd.concat([w_tr, w_te], ignore_index=True)
    lines = ["", "## 4. E1 & E2: 연도별(2022–2024) 및 테스트(2025) 분포 시프트"]
    lines.append("| 연도 | ldaps_ws10 평균(p90) | gfs_ws100 평균(p90) | ldaps_t 평균(K) | ldaps_sp 평균(Pa) |")
    lines.append("|---|---|---|---|---|")
    for yr in [2022, 2023, 2024, 2025]:
        s = comb[comb["year"] == yr]
        lines.append(
            f"| {yr} | {s['ldaps_ws10_mean'].mean():.2f} ({s['ldaps_ws10_mean'].quantile(0.9):.2f}) "
            f"| {s['gfs_ws100_mean'].mean():.2f} ({s['gfs_ws100_mean'].quantile(0.9):.2f}) "
            f"| {s['ldaps_heightAboveGround_2_t_mean'].mean():.2f} "
            f"| {s['ldaps_surface_0_sp_mean'].mean():.0f} |"
        )

    # Yearly mean capacity factor per group (E1 + E3)
    tl = train_long.copy()
    tl["year"] = pd.to_datetime(tl["forecast_kst_dtm"]).dt.year
    tl.loc[tl["forecast_kst_dtm"] == pd.Timestamp("2025-01-01 00:00:00"), "year"] = 2024
    lines.append("")
    lines.append("### 연도별 그룹 이용률(Capacity Factor) 평균 및 평가대상 비율")
    for g in TARGET_COLS:
        sg = tl[tl["group_id"] == g]
        parts = []
        for yr in [2022, 2023, 2024]:
            sy = sg[(sg["year"] == yr) & sg["target_kwh"].notna()]
            if len(sy) == 0:
                parts.append(f"{yr}: 결측")
            else:
                cf = sy["capacity_factor"].mean()
                ev = (sy["target_kwh"] >= 0.1 * CAPACITY_KWH[g]).mean() * 100
                parts.append(f"{yr}: CF={cf:.3f} (평가 {ev:.1f}%)")
        lines.append(f"- `{g}`: " + " | ".join(parts))
    return lines


def analyze_e002_error_decomposition(train_long: pd.DataFrame) -> List[str]:
    """Decompose E002 Gate A (2024 Holdout) errors across groups, Q1, Q2, Q3, Q4, Q7, Q8."""
    oof = pd.read_parquet(ARTIFACTS_DIR / "oof_e002_holdout.parquet")
    df = oof.merge(
        train_long[
            [
                "forecast_kst_dtm", "group_id", "month", "hour", "lead_time_h",
                "ldaps_ws10_mean", "gfs_ws10_mean", "gfs_ws100_mean",
                "ldaps_heightAboveGround_2_t_mean", "ldaps_heightAboveGround_2_r_mean",
                "ldaps_surface_0_ncpcp_mean",
            ]
        ],
        on=["forecast_kst_dtm", "group_id"],
        how="left",
    )
    df["cap"] = df["group_id"].map(CAPACITY_KWH)
    df["bias_pct"] = (df["pred_kwh"] - df["target_kwh"]) / df["cap"] * 100.0
    df["abs_err_pct"] = df["bias_pct"].abs()
    df["ws_diff"] = (df["ldaps_ws10_mean"] - df["gfs_ws10_mean"]).abs()

    # Hourly wind speed ramp (per group sorted by time)
    df = df.sort_values(["group_id", "forecast_kst_dtm"]).reset_index(drop=True)
    df["ws100_ramp"] = df.groupby("group_id")["gfs_ws100_mean"].diff().abs()

    lines = ["", "## 5. E002 (2024 Holdout) FICR 오차 분해 (G1 vs G2 vs G3 및 Q1~Q8)"]

    # Group bias & quarterly breakdown
    lines.append("### 5.1 그룹별 편향(예측-실측, % of Cap) 및 분기별 Score")
    df["quarter"] = ((df["month"] - 1) // 3) + 1
    for g in TARGET_COLS:
        sg = df[df["group_id"] == g]
        ev = sg[sg["target_kwh"] >= 0.1 * CAPACITY_KWH[g]]
        q_scores = []
        for q in [1, 2, 3, 4]:
            sq = sg[sg["quarter"] == q]
            m = evaluate_group(sq["target_kwh"], sq["pred_kwh"], CAPACITY_KWH[g])
            q_scores.append(f"Q{q}:{m['score']:.3f}(FICR {m['ficr']:.3f})")
        lines.append(
            f"- `{g}`: 평균편향={ev['bias_pct'].mean():+.2f}%p (중앙값 {ev['bias_pct'].median():+.2f}%p) | "
            + " / ".join(q_scores)
        )

    def _bucket_table(title: str, series_bin: pd.Series) -> None:
        lines.append(f"\n### {title}")
        lines.append("| 구간 | 평가시간(합) | Score(3그룹평균) | 1-NMAE | FICR | <=6% 비율 | 평균편향(%Cap) |")
        lines.append("|---|---|---|---|---|---|---|")
        for b in series_bin.dropna().unique():
            sub = df[series_bin == b]
            sc_list, nm_list, fi_list, le6_list, bias_list = [], [], [], [], []
            n_tot = 0
            for g in TARGET_COLS:
                sg = sub[sub["group_id"] == g]
                m = evaluate_group(sg["target_kwh"], sg["pred_kwh"], CAPACITY_KWH[g])
                if m["n_eval"] > 0:
                    sc_list.append(m["score"])
                    nm_list.append(m["one_minus_nmae"])
                    fi_list.append(m["ficr"])
                    le6_list.append(m["pct_le_6"])
                    n_tot += m["n_eval"]
                    ev = sg[sg["target_kwh"] >= 0.1 * CAPACITY_KWH[g]]
                    bias_list.append(ev["bias_pct"].mean())
            if sc_list:
                lines.append(
                    f"| {b} | {n_tot:,} | **{np.mean(sc_list):.4f}** | {np.mean(nm_list):.4f} "
                    f"| **{np.mean(fi_list):.4f}** | {np.mean(le6_list)*100:.1f}% | {np.mean(bias_list):+.2f}%p |"
                )

    # Q1: GFS 100m wind speed bins
    ws_bins = pd.cut(df["gfs_ws100_mean"], bins=[-1, 4, 8, 12, 16, 100], labels=["<4m/s", "4-8m/s", "8-12m/s", "12-16m/s", ">=16m/s"])
    _bucket_table("5.2 Q1: GFS 100m 풍속 구간별 성능", ws_bins)

    # Q2: LDAPS vs GFS wind disagreement quartiles
    diff_bins = pd.qcut(df["ws_diff"], q=4, labels=["Q1(일치)", "Q2", "Q3", "Q4(불일치큼)"])
    _bucket_table("5.3 Q2: LDAPS–GFS 10m 풍속 불일치 사분위별 성능", diff_bins)

    # Q3: Lead time buckets
    lt_bins = pd.cut(df["lead_time_h"], bins=[11, 17, 23, 29, 36], labels=["12-17h", "18-23h", "24-29h", "30-35h"])
    _bucket_table("5.4 Q3: 리드타임별 성능", lt_bins)

    # Q4: Hourly wind ramp
    ramp_bins = pd.cut(df["ws100_ramp"], bins=[-1, 0.5, 1.5, 3.0, 100], labels=["안정(<0.5)", "완만(0.5-1.5)", "변화(1.5-3.0)", "급변(>=3.0)"])
    _bucket_table("5.5 Q4: 시간당 100m 풍속 변화(램프)별 성능", ramp_bins)

    # Q7: Day vs Night
    dn_bins = np.where((df["hour"] >= 7) & (df["hour"] <= 18), "주간(07-18h)", "야간(19-06h)")
    _bucket_table("5.6 Q7: 주야간 성능", pd.Series(dn_bins, index=df.index))

    # Q8: Icing proxy
    icing = (
        (df["ldaps_heightAboveGround_2_t_mean"] < 275.15)
        & (df["ldaps_heightAboveGround_2_r_mean"] > 85.0)
        & (df["ldaps_surface_0_ncpcp_mean"] > 0.05)
    )
    _bucket_table("5.7 Q8: 착빙 의심 조건(T<2C & RH>85% & 강수>0.05)별 성능", pd.Series(np.where(icing, "착빙의심", "일반"), index=df.index))

    return lines


def run_stage2_eda() -> str:
    train_long = pd.read_parquet(ARTIFACTS_DIR / "train_long.parquet")
    test_long = pd.read_parquet(ARTIFACTS_DIR / "test_long.parquet")
    scada = pd.read_parquet(ARTIFACTS_DIR / "scada_hourly_wind.parquet")

    _, lines_d5 = analyze_d5_spatial_mapping()
    lines_b5 = analyze_b5_stuck_values()
    lines_d6 = analyze_d6_forecast_vs_scada(train_long, scada)
    lines_e12 = analyze_e1_e2_distribution_shift(train_long, test_long)
    lines_err = analyze_e002_error_decomposition(train_long)

    report = "\n".join(["# Stage 2 타깃 중심 EDA 리포트 (B5, D5, D6, E1–E3, Q1–Q10)", ""] + lines_d5 + lines_b5 + lines_d6 + lines_e12 + lines_err) + "\n"
    (ARTIFACTS_DIR / "stage2_eda_report.md").write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    print(run_stage2_eda())
