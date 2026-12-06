"""Generate 4 publication-grade 300-DPI figures & exact stats for the BARAM 2026 Technical Report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, CAPACITY_KWH, ROOT_DIR, SUBMISSIONS_DIR, TARGET_COLS
from src.metrics import evaluate_group

# Configure Korean font cleanly on Windows
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

FIG_DIR = ARTIFACTS_DIR / "report_figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fig1_progression() -> None:
    """Fig 1: Monotonic Score & FICR progression from E001 to E016 across Dual-Gate."""
    labels = [
        "E001\n월·시평균", "E002\nRF기준선", "E004\n부분정지제외", "E007-ref\n전처리통합",
        "E007\nLGB L2", "E008\ny≥10%절단", "E009\nLGB L1", "E012\nE-res", "E014\n+F3/4/6", "E016\n최종앙상블"
    ]
    a_full = [0.4336, 0.5770, 0.5940, 0.6080, 0.6199, 0.6246, 0.6326, 0.6437, 0.6437, 0.6447]
    a_cln  = [np.nan, np.nan, np.nan, 0.5986, 0.6165, 0.6221, 0.6334, 0.6496, 0.6496, 0.6560]
    b_full = [0.4299, 0.5726, 0.5878, 0.5967, 0.6065, 0.6169, 0.6239, 0.6314, 0.6333, 0.6389]
    b_cln  = [np.nan, np.nan, np.nan, 0.5931, 0.6069, 0.6185, 0.6280, 0.6391, 0.6417, 0.6521]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.plot(x, a_full, marker="o", lw=2.2, color="#2563eb", label="Gate A: 2024 Holdout (Full)")
    ax.plot(x, a_cln,  marker="s", lw=2.4, color="#059669", label="Gate A: 2024 Holdout (Clean)")
    ax.plot(x, b_full, marker="^", lw=1.8, ls="--", color="#64748b", label="Gate B: Purged 12-Fold CV (Full)")
    ax.plot(x, b_cln,  marker="D", lw=2.0, ls="--", color="#7c3aed", label="Gate B: Purged 12-Fold CV (Clean)")
    ax.axhline(0.5883, color="#d97706", ls=":", lw=1.5, label="기존 Public LB 기준선 (E000: 0.5883)")

    # Key annotations
    ax.annotate("0.5770", (1, 0.5770), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8.5, fontweight="bold", color="#1e40af")
    ax.annotate("0.5940\n(+0.017)", (2, 0.5940), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#1e40af")
    ax.annotate("0.6334", (6, 0.6334), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#065f46")
    ax.annotate("0.6496", (7, 0.6496), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#065f46")
    ax.annotate("0.6560 ★\n(CV 0.6521)", (9, 0.6560), textcoords="offset points", xytext=(-18, 9), ha="center", fontsize=9, fontweight="bold", color="#065f46")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.41, 0.685)
    ax.set_ylabel("Official Score = 0.5(1-NMAE) + 0.5·FICR", fontsize=9.5, fontweight="bold")
    ax.set_title("Figure 1. 가설 주도 단일 변경 실험에 따른 이중 게이트 Score 상승 궤적 (E001 → E016)", fontsize=11, fontweight="bold", pad=10)
    ax.grid(True, axis="y", alpha=0.35, ls="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", edgecolor="#e2e8f0")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_progression.png", dpi=300)
    plt.close(fig)


def fig2_error_distribution() -> dict:
    """Fig 2: Signed error rate distribution (% of Capacity) on eval hours: E002 vs E016."""
    e002 = pd.read_parquet(ARTIFACTS_DIR / "oof_e002_holdout.parquet")
    e016 = pd.read_parquet(ARTIFACTS_DIR / "oof_E016_ensemble_holdout.parquet")
    outage = pd.read_parquet(ARTIFACTS_DIR / "outage_flags.parquet")
    outage["forecast_kst_dtm"] = pd.to_datetime(outage["forecast_kst_dtm"])

    stats = {}
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3), sharey=True)
    bins = np.linspace(-40, 40, 41)

    for ax, g, title in zip(axes, TARGET_COLS, ["그룹 1 (VESTAS 1-6)", "그룹 2 (VESTAS 7-12)", "그룹 3 (UNISON 1-5)"]):
        cap = CAPACITY_KWH[g]
        m2 = e002[e002["group_id"] == g].merge(outage, on=["forecast_kst_dtm", "group_id"], how="left")
        m16 = e016[e016["group_id"] == g].merge(outage, on=["forecast_kst_dtm", "group_id"], how="left")

        # Clean eval hours (y >= 0.10*C & non-partial-outage)
        ev2 = m2[(m2["target_kwh"] >= 0.10 * cap) & (m2["is_partial_outage"] == 0)]
        ev16 = m16[(m16["target_kwh"] >= 0.10 * cap) & (m16["is_partial_outage"] == 0)]

        err2 = (ev2["pred_kwh"] - ev2["target_kwh"]) / cap * 100.0
        err16 = (ev16["pred_kwh"] - ev16["target_kwh"]) / cap * 100.0

        stats[g] = {
            "e002_bias": float(err2.mean()),
            "e002_median": float(err2.median()),
            "e002_le6": float((err2.abs() <= 6.0).mean() * 100),
            "e016_bias": float(err16.mean()),
            "e016_median": float(err16.median()),
            "e016_le6": float((err16.abs() <= 6.0).mean() * 100),
        }

        ax.hist(err2.clip(-40, 40), bins=bins, density=True, alpha=0.45, color="#94a3b8", label=f"E002 (편향 {err2.mean():+.1f}%p)")
        ax.hist(err16.clip(-40, 40), bins=bins, density=True, alpha=0.55, color="#059669", label=f"E016 (편향 {err16.mean():+.1f}%p)")
        ax.axvspan(-6, 6, color="#dbeafe", alpha=0.45, zorder=0)
        ax.axvline(-6, color="#2563eb", ls="--", lw=1.0)
        ax.axvline(6, color="#2563eb", ls="--", lw=1.0)
        ax.axvline(0, color="#0f172a", ls="-", lw=0.8, alpha=0.6)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("예측 오차율 (예측 - 실측, % of Cap)", fontsize=8)
        ax.legend(fontsize=7.3, loc="upper left", frameon=True, facecolor="white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("밀도 (Density)", fontsize=8.5, fontweight="bold")
    fig.suptitle("Figure 2. 평가 대상(≥10% Clean) 오차율 분포 및 음의 편향 해소 비교 (E002 vs E016, 파란 음영 = ±6% FICR 4원 구간)", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_error_dist.png", dpi=300)
    plt.close(fig)
    return stats


def fig3_group_and_wind_gain() -> None:
    """Fig 3: Per-group Score & FICR comparison (E002 vs E009 vs E012 vs E016)."""
    groups = ["그룹 1\n(VESTAS 1-6)", "그룹 2\n(VESTAS 7-12)", "그룹 3\n(UNISON 1-5)"]
    e002_s = [0.5724, 0.6131, 0.5454]
    e009_s = [0.6501, 0.6710, 0.5790]
    e012_s = [0.6631, 0.6762, 0.6094]
    e016_s = [0.6723, 0.6768, 0.6188]

    e002_f = [0.2745, 0.3539, 0.2430]
    e009_f = [0.4023, 0.4435, 0.3167]
    e012_f = [0.4378, 0.4655, 0.3430]  # compute exact from E012 clean below if needed
    # Load exact Clean FICR from JSONs
    s3b2 = json.loads((ARTIFACTS_DIR / "stage3_batch2.json").read_text(encoding="utf-8"))
    s5 = json.loads((ARTIFACTS_DIR / "stage5_ensemble.json").read_text(encoding="utf-8"))
    e012_f = [s3b2["experiments"]["E012_eres_pooled"]["gate_a"]["excl_partial_outage"]["per_group"][g]["ficr"] for g in TARGET_COLS]
    e016_f = [s5["results"]["E016_bayes_global_2023fit"]["gate_a"]["excl_partial_outage"]["per_group"][g]["ficr"] for g in TARGET_COLS]

    x = np.arange(3)
    w = 0.19
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))

    for ax, vals, ylabel, title, ylim in [
        (ax1, [e002_s, e009_s, e012_s, e016_s], "Official Score", "(a) 그룹별 Score 진화 (Gate A Clean)", (0.48, 0.72)),
        (ax2, [e002_f, e009_f, e012_f, e016_f], "FICR (6%/8% 보상비율)", "(b) 그룹별 FICR 돌파 (Gate A Clean)", (0.18, 0.52)),
    ]:
        colors = ["#94a3b8", "#3b82f6", "#7c3aed", "#059669"]
        names = ["E002 (RF 기준)", "E009 (LGB L1+절단)", "E012 (E-res)", "E016 (최종 앙상블)"]
        for i, (v, c, n) in enumerate(zip(vals, colors, names)):
            bars = ax.bar(x + (i - 1.5) * w, v, width=w, color=c, label=n)
            if i in (0, 3):
                for b in bars:
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(groups, fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.35, ls="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white")
    fig.suptitle("Figure 3. 그룹별 Score 및 핵심 병목(FICR)의 단계적 개선 — 특히 그룹 3의 전이 효과 검증", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_group_ficr.png", dpi=300)
    plt.close(fig)


def fig4_2025_submission_profile() -> None:
    """Fig 4: 2025 Final Submission vs Baseline vs 2022-2024 Actual Monthly Capacity Factor."""
    final_sub = pd.read_csv(SUBMISSIONS_DIR / "final_submission.csv", encoding="utf-8-sig")
    base_sub = pd.read_csv(ROOT_DIR / "baseline_submit.csv", encoding="utf-8-sig")
    labels = pd.read_csv(ROOT_DIR / "train" / "train_labels.csv", encoding="utf-8-sig")

    final_sub["month"] = pd.to_datetime(final_sub["forecast_kst_dtm"]).dt.month
    base_sub["month"] = pd.to_datetime(base_sub["forecast_kst_dtm"]).dt.month
    labels["month"] = pd.to_datetime(labels["kst_dtm"]).dt.month

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=True)
    months = np.arange(1, 13)
    for ax, g, title in zip(axes, TARGET_COLS, ["그룹 1 (21.6 MW)", "그룹 2 (21.6 MW)", "그룹 3 (21.0 MW)"]):
        cap = CAPACITY_KWH[g]
        act_m = labels.groupby("month")[g].mean() / cap
        bas_m = base_sub.groupby("month")[g].mean() / cap
        fin_m = final_sub.groupby("month")[g].mean() / cap

        ax.plot(months, act_m.values, marker="o", lw=1.6, ls=":", color="#64748b", label="2022-24 실측 평균")
        ax.plot(months, bas_m.values, marker="^", lw=1.6, ls="--", color="#d97706", label="2025 베이스라인")
        ax.plot(months, fin_m.values, marker="s", lw=2.2, color="#059669", label="2025 최종 제출(E016)")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xticks([1, 3, 5, 7, 9, 11])
        ax.set_xlabel("월 (Month)", fontsize=8)
        ax.grid(True, alpha=0.3, ls="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("월평균 설비이용률 (CF)", fontsize=8.5, fontweight="bold")
    axes[0].legend(fontsize=7.2, loc="upper center", frameon=True, facecolor="white")
    fig.suptitle("Figure 4. 2025년 최종 제출 예측의 월별 이용률 계절성 및 물리적 일관성 검증 (동절기 강풍·하절기 약풍 일치)", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_submission_monthly.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig1_progression()
    stats = fig2_error_distribution()
    fig3_group_and_wind_gain()
    fig4_2025_submission_profile()
    print("Saved 4 figures to:", FIG_DIR)
    print("E002 vs E016 Clean Error Shift Stats:", json.dumps(stats, indent=2))
