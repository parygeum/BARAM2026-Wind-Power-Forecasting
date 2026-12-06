"""Generate Cycle 2 Publication-Grade Figures (300 DPI) & Academic Technical Report (HTML + PDF).

Outputs (all inside runs/cycle2/):
  - runs/cycle2/figures/fig_c2_01_progression.png
  - runs/cycle2/figures/fig_c2_02_smooth_ficr.png
  - runs/cycle2/figures/fig_c2_03_diversity_corr.png
  - runs/cycle2/figures/fig_c2_04_2025_comparison.png
  - runs/cycle2/reports/BARAM2026_Cycle2_Technical_Report.html
  - runs/cycle2/reports/BARAM2026_Cycle2_Technical_Report.pdf

Run:
  python -m src.build_cycle2_report
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT_DIR, TARGET_COLS

CYCLE2_DIR = ROOT_DIR / "runs" / "cycle2"
FIG_DIR = CYCLE2_DIR / "figures"
REP_DIR = CYCLE2_DIR / "reports"
MET_DIR = CYCLE2_DIR / "metrics"
SUB_DIR = CYCLE2_DIR / "submission"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def build_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ens = json.loads((MET_DIR / "cycle2_ensemble.json").read_text(encoding="utf-8"))
    diag = json.loads((MET_DIR / "cycle2_diagnostics.json").read_text(encoding="utf-8"))

    # --- Fig 1: Full Progression E001 -> E016 (C1) -> E017a..E021 (C2) ---
    stages = [
        ("E001\n월x시 평균", 0.4336, 0.4299, 0.149),
        ("E002\nRF 기준선", 0.5770, 0.5726, 0.313),
        ("E004\n정지 제외", 0.5940, 0.5880, 0.335),
        ("E009\nLGB L1", 0.6334, 0.6280, 0.388),
        ("E014\nE-res+F346", 0.6496, 0.6417, 0.4149),
        ("E016\n1차 최종", 0.6560, 0.6521, 0.4343),
        ("E017a\n+F5 공간장", 0.6545, 0.6437, 0.4234),
        ("E018\nCQR 분위PP", 0.6588, 0.6547, 0.4420),
        ("E020\nPyTorch\nResNet", 0.6519, 0.6509, 0.4375),
        ("E019\nSmooth-FICR", 0.6654, 0.6527, 0.4471),
        ("E019+F5\n(lam=0.3)", 0.6669, 0.6527, 0.4499),
        ("E021\n2차 최종\nSuper-Ens", 0.6667, 0.6589, 0.4528),
    ]
    labels = [s[0] for s in stages]
    ga = [s[1] for s in stages]
    gb = [s[2] for s in stages]
    ficr = [s[3] for s in stages]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.8), dpi=300, gridspec_kw={"height_ratios": [1.3, 1]})
    ax1.plot(x, ga, "-o", color="#1d4ed8", lw=2.4, ms=6, label="Gate A Clean (2024 Holdout)")
    ax1.plot(x, gb, "-s", color="#0f766e", lw=2.2, ms=5.5, label="Gate B Clean (2023-24 12-Fold CV)")
    ax1.axvline(5.5, color="#94a3b8", ls="--", lw=1.2)
    ax1.text(2.5, 0.675, "Cycle 1 (Stage 1-5)", ha="center", fontsize=9.5, color="#475569", fontweight="bold")
    ax1.text(8.5, 0.675, "Cycle 2 (E017-E021)", ha="center", fontsize=9.5, color="#1e3a8a", fontweight="bold")
    for i in [1, 5, 7, 9, 11]:
        ax1.annotate(f"{ga[i]:.4f}", (x[i], ga[i]), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=8.2, fontweight="bold", color="#1d4ed8")
    ax1.annotate(f"{gb[11]:.4f}", (x[11], gb[11]), textcoords="offset points", xytext=(0, -14),
                 ha="center", fontsize=8.2, fontweight="bold", color="#0f766e")
    ax1.set_ylim(0.41, 0.69)
    ax1.set_ylabel("공식 Score (Clean)", fontsize=10, fontweight="bold")
    ax1.set_title("BARAM 2026 전 주기 성능 진화: Cycle 1 (E001-E016) -> Cycle 2 (E017-E021)", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="lower right", frameon=True, fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([""] * len(labels))

    colors = ["#94a3b8"] * 6 + ["#3b82f6", "#0ea5e9", "#8b5cf6", "#f59e0b", "#ea580c", "#dc2626"]
    bars = ax2.bar(x, ficr, color=colors, width=0.62, edgecolor="#1e293b", linewidth=0.5)
    ax2.axvline(5.5, color="#94a3b8", ls="--", lw=1.2)
    for b, v in zip(bars, ficr):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.8)
    ax2.set_ylim(0.10, 0.52)
    ax2.set_ylabel("Gate A Clean FICR", fontsize=10, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_c2_01_progression.png", dpi=300)
    plt.close(fig)

    # --- Fig 2: Smooth-FICR Annealing & Per-Group FICR Breakthrough ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    a_grid = np.linspace(0.0, 0.14, 600)
    pi_true = np.where(a_grid <= 0.06, 4.0, np.where(a_grid <= 0.08, 3.0, 0.0))
    ax1.step(a_grid * 100, pi_true, where="post", color="#0f172a", lw=2.2, label="공식 단가 pi(a)")
    for s, col, ls in [(0.02, "#60a5fa", ":"), (0.01, "#2563eb", "--"), (0.005, "#dc2626", "-")]:
        s1 = 1.0 / (1.0 + np.exp(-(a_grid - 0.06) / s))
        s2 = 1.0 / (1.0 + np.exp(-(a_grid - 0.08) / s))
        ax1.plot(a_grid * 100, 4.0 - (s1 + 3.0 * s2), color=col, ls=ls, lw=2.0, label=f"4 - phi(a), s={s}")
    ax1.axvline(6.0, color="#64748b", ls=":", lw=1)
    ax1.axvline(8.0, color="#64748b", ls=":", lw=1)
    ax1.set_xlabel("정규화 절대 오차율 |y_hat - y| / C (%)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("정산 단가 / 미분가능 근사치", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Smooth-FICR 온도 어닐링 (s: 0.02 -> 0.01 -> 0.005)", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.5, loc="lower left")
    ax1.grid(alpha=0.3)

    groups = ["Group 1\n(VESTAS 1-6)", "Group 2\n(VESTAS 7-12)", "Group 3\n(UNISON 1-5)"]
    f_e014 = [0.4437, 0.4565, 0.3446]
    f_e016 = [0.4650, 0.4718, 0.3661]
    f_e019 = [0.4730, 0.4910, 0.3774]
    f_e021 = [0.4864, 0.4865, 0.3855]
    # Use exact values from ensemble json if present
    ind = ens["individual_models"]
    f_e014 = [ind["c1_lgb_e014"]["gate_a"]["excl_partial_outage"]["per_group"][g]["ficr"] for g in TARGET_COLS]
    f_e019 = [ind["E019_smooth_ficr"]["gate_a"]["excl_partial_outage"]["per_group"][g]["ficr"] for g in TARGET_COLS]
    f_e021 = [ens["candidates"]["E021_super_pure_2023fit"]["gate_a"]["excl_partial_outage"]["per_group"][g]["ficr"] for g in TARGET_COLS]
    gx = np.arange(3)
    w = 0.24
    ax2.bar(gx - w, f_e014, w, label="E014 (L1 기준)", color="#94a3b8")
    ax2.bar(gx, f_e019, w, label="E019 (Smooth-FICR)", color="#f59e0b")
    ax2.bar(gx + w, f_e021, w, label="E021 (2차 최종)", color="#dc2626")
    for idx in range(3):
        ax2.text(gx[idx] + w, f_e021[idx] + 0.007, f"{f_e021[idx]:.3f}", ha="center", fontsize=8.3, fontweight="bold", color="#dc2626")
        ax2.text(gx[idx] - w, f_e014[idx] + 0.007, f"{f_e014[idx]:.3f}", ha="center", fontsize=8.0, color="#475569")
    ax2.set_ylim(0.30, 0.54)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(groups, fontsize=9)
    ax2.set_ylabel("Gate A Clean FICR", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) 그룹별 FICR 도약 (E014 -> E019 -> E021)", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.5, loc="upper right")
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_c2_02_smooth_ficr.png", dpi=300)
    plt.close(fig)

    # --- Fig 3: Error Correlation Matrix & E021 3-Pillar Weights ---
    sel_models = ["c1_lgb_e014", "c1_xgb_e015", "E017a", "E018_qpp_q9", "E019_smooth_ficr", "E020_resnet_sficr"]
    short_names = ["C1 LGB\n(E014)", "C1 XGB\n(E015)", "C2 F5\n(E017a)", "C2 CQR\n(E018)", "C2 SFICR\n(E019)", "C2 ResNet\n(E020)"]
    corr = ens["error_corr_gate_a_clean"]
    mat = np.array([[corr[r][c] for c in sel_models] for r in sel_models], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300, gridspec_kw={"width_ratios": [1.35, 1]})
    im = ax1.imshow(mat, cmap="YlGnBu", vmin=0.80, vmax=1.00)
    ax1.set_xticks(range(len(short_names)))
    ax1.set_yticks(range(len(short_names)))
    ax1.set_xticklabels(short_names, fontsize=8.2)
    ax1.set_yticklabels(short_names, fontsize=8.2)
    for i in range(len(short_names)):
        for j in range(len(short_names)):
            ax1.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                     color="white" if mat[i, j] > 0.93 else "#0f172a", fontsize=8.2, fontweight="bold")
    ax1.set_title("(a) Gate A Clean 예측 잔차 상관계수 (이종 계열 다양성)", fontsize=10.5, fontweight="bold")
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    w_labels = ["E019 Smooth-FICR\n(직접 목적함수 GBDT)", "E018 CQR Quantile\n(샘플별 베이즈 PP)", "E020 PyTorch ResNet\n(비트리 신경망)"]
    w_vals = [50, 25, 25]
    w_cols = ["#f59e0b", "#0ea5e9", "#8b5cf6"]
    ax2.pie(w_vals, labels=w_labels, colors=w_cols, autopct="%1.0f%%", startangle=140,
            textprops={"fontsize": 8.8}, wedgeprops={"edgecolor": "white", "linewidth": 1.8})
    ax2.set_title("(b) E021 Super-Ensemble 가중치\n(2023 CV 단독 선택, alpha=0.0)", fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_c2_03_diversity_corr.png", dpi=300)
    plt.close(fig)

    # --- Fig 4: 2025 Monthly Forecast Profile (Cycle 2 vs Cycle 1) ---
    sub_c2 = pd.read_csv(SUB_DIR / "cycle2_submission.csv", encoding="utf-8-sig")
    sub_c1 = pd.read_csv(ROOT_DIR / "runs" / "cycle1" / "submission" / "final_submission.csv", encoding="utf-8-sig")
    m_lbl = (pd.to_datetime(sub_c2["forecast_kst_dtm"]) - pd.Timedelta(seconds=1)).dt.strftime("%m")
    mc2 = sub_c2.groupby(m_lbl)[TARGET_COLS].mean()
    mc1 = sub_c1.groupby(m_lbl)[TARGET_COLS].mean()

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), dpi=300, sharey=True)
    titles = ["Group 1 (VESTAS 1-6)", "Group 2 (VESTAS 7-12)", "Group 3 (UNISON 1-5)"]
    months = [f"{int(m)}월" for m in mc2.index]
    xm = np.arange(12)
    for ax, g, t in zip(axes, TARGET_COLS, titles):
        ax.plot(xm, mc1[g].to_numpy() / 1000.0, "--o", color="#64748b", lw=1.8, ms=4.5, label="Cycle 1 (E016)")
        ax.plot(xm, mc2[g].to_numpy() / 1000.0, "-s", color="#dc2626", lw=2.2, ms=5.0, label="Cycle 2 (E021)")
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.set_xticks(xm[::2])
        ax.set_xticklabels(months[::2], fontsize=8.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper center")
    axes[0].set_ylabel("월평균 시간당 발전량 (MWh)", fontsize=9.5, fontweight="bold")
    fig.suptitle("2025년 테스트 예측 월별 프로파일 비교: Cycle 2 (E021) vs Cycle 1 (E016)", fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_c2_04_2025_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[figures] Generated 4 Cycle 2 300-DPI figures in runs/cycle2/figures/")


def build_html_and_pdf() -> None:
    REP_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REP_DIR / "BARAM2026_Cycle2_Technical_Report.html"
    pdf_path = REP_DIR / "BARAM2026_Cycle2_Technical_Report.pdf"

    f1 = (FIG_DIR / "fig_c2_01_progression.png").as_uri()
    f2 = (FIG_DIR / "fig_c2_02_smooth_ficr.png").as_uri()
    f3 = (FIG_DIR / "fig_c2_03_diversity_corr.png").as_uri()
    f4 = (FIG_DIR / "fig_c2_04_2025_comparison.png").as_uri()

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>BARAM 2026 Cycle 2 Technical Report</title>
<style>
  @page {{ size: A4; margin: 16mm 15mm 16mm 15mm; }}
  body {{ font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif; color: #0f172a; line-height: 1.55; font-size: 9.6pt; margin: 0; }}
  h1 {{ font-size: 16.5pt; color: #0f172a; border-bottom: 2.5px solid #1e3a8a; padding-bottom: 6px; margin-top: 0; }}
  h2 {{ font-size: 12.2pt; color: #1e3a8a; border-left: 4px solid #1e3a8a; padding-left: 8px; margin-top: 16px; margin-bottom: 7px; page-break-after: avoid; }}
  h3 {{ font-size: 10.3pt; color: #334155; margin-top: 10px; margin-bottom: 4px; page-break-after: avoid; }}
  .meta {{ font-size: 8.6pt; color: #475569; margin-bottom: 12px; }}
  .abstract {{ background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid #0284c7; padding: 10px 12px; border-radius: 4px; margin-bottom: 14px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 10px 0 14px 0; }}
  .kpi {{ background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 5px; padding: 8px; text-align: center; }}
  .kpi .val {{ font-size: 14pt; font-weight: 800; color: #1d4ed8; }}
  .kpi .lbl {{ font-size: 8pt; color: #334155; }}
  .kpi .sub {{ font-size: 7.5pt; color: #0f766e; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; margin: 8px 0 12px 0; font-size: 8.4pt; }}
  th {{ background: #1e3a8a; color: white; padding: 5px 6px; text-align: center; font-weight: 600; }}
  td {{ border: 1px solid #cbd5e1; padding: 4.5px 6px; text-align: right; }}
  td:first-child, th:first-child {{ text-align: left; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  tr.win {{ background: #fef3c7 !important; font-weight: 700; }}
  .fig {{ text-align: center; margin: 10px 0 12px 0; page-break-inside: avoid; }}
  .fig img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 3px; }}
  .cap {{ font-size: 8.2pt; color: #475569; margin-top: 4px; }}
  .box {{ background: #fffbeb; border: 1px solid #fde68a; border-left: 4px solid #d97706; padding: 8px 10px; border-radius: 4px; margin: 8px 0; font-size: 8.8pt; }}
  ul {{ margin: 4px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<h1>BARAM 2026 풍력발전량 예측 — 2차 심층 분석 기술 보고서 (Cycle 2: E017–E021)</h1>
<div class="meta">
  대상 단지: 태백 가덕산 풍력단지 3개 KPX 그룹 (64.2 MW) · 작성일: 2026-12-06 · 기준 아카이브: <code>runs/cycle2/</code> · 불변 규칙: D001–D037 (무누수 이중 게이트)
</div>

<div class="abstract">
  <b>초록 (Abstract)</b> — 1차 분석(Cycle 1, <code>E016</code>)은 SCADA 기반 정지 필터링, Strict Nested OOF 2단계 허브 풍속 전이(E-res), 물리 지형 피처(F1–F4, F6) 및 감쇠 베이즈 후처리를 통해 Gate A Clean <code>0.6560</code> / Gate B Clean <code>0.6521</code>을 달성하였다. 그러나 (1) L1 손실과 절벽형 정산 지표 FICR 간의 목적함수 불일치, (2) 버킷 평균 잔차 풀에 의존한 사후 보정의 한계, (3) 16개 국지 격자의 공간장 미활용, (4) GBDT 단일 계열 편중이 구조적 병목으로 남아 있었다. 본 2차 분석(Cycle 2)에서는 3대 선행 진단(<code>C2-D1/D2/D3</code>)을 바탕으로 ① 공간장 피처(<code>E017a</code>), ② Conformalized Quantile Regression 기반 샘플별 기대 Score 최대화(<code>E018</code>), ③ 온도 어닐링·Gauss-Newton 헤시안 기반 <b>Direct Smooth-FICR 커스텀 목적함수(<code>E019</code>)</b>, ④ 비트리 <b>PyTorch Tabular ResNet + Smooth-FICR(<code>E020</code>)</b>을 단일 가설(D009) 원칙 하에 검증하였다. 2023년 CV 단독으로 가중치를 선택하고 2024년 Holdout에 1회 블라인드 평가한 최종 3-계열 Super-Ensemble(<code>E021</code> = 0.50·E019 + 0.25·E018 + 0.25·E020)은 <b>Gate A Clean 0.6667 (+0.0107 vs C1, FICR 0.4528)</b> 및 <b>Gate B Clean 0.6589 (+0.0068 vs C1, G3 0.6301)</b>을 달성하며 2025년 최종 제출본(<code>cycle2_submission.csv</code>, 6/6 자동 검증 PASS)을 완성하였다.
</div>

<div class="kpi-grid">
  <div class="kpi"><div class="lbl">Gate A Clean (2024 블라인드)</div><div class="val">0.6667</div><div class="sub">+0.0107 vs C1 E016</div></div>
  <div class="kpi"><div class="lbl">Gate B Clean (12-Fold CV)</div><div class="val">0.6589</div><div class="sub">+0.0068 vs C1 E016</div></div>
  <div class="kpi"><div class="lbl">Gate A Clean FICR</div><div class="val">0.4528</div><div class="sub">+0.0185 vs C1 (0.4343)</div></div>
  <div class="kpi"><div class="lbl">Group 3 Clean (A / B)</div><div class="val">0.6311 / 0.6301</div><div class="sub">+0.0123 vs C1 G3</div></div>
</div>

<h2>1. Cycle 1 잔여 과제 및 선행 정밀 진단 (C2-D1 / C2-D2 / C2-D3)</h2>
<p>Cycle 2 본 모델링에 앞서 3가지 구조적 리스크를 정량 진단하였다(<code>src/cycle2_diagnostics.py</code>, SCADA는 학습 기간 통계 전용, D008 준수).</p>
<ul>
  <li><b>C2-D1 (2025년 초 가용률 이월 리스크)</b>: 17기 전체의 월별 정지 타임라인 분석 결과, VESTAS 12기는 모두 정상 가동 상태로 2024년을 마감했으나 <b><code>unison_wtg01</code>이 2024-12-02 07:40 이후 연말까지 99.7%(712.3시간 연속) 정지</b>하여 12월 Group 3 가용률이 <code>0.773</code>으로 급락하였다. 이에 정상 가정 기본 제출본(<code>cycle2_submission.csv</code>) 외에 2025년 1월 G3 가용률 보정 후보(<code>cycle2_submission_avail.csv</code>)를 LB 비교용으로 별도 분리 생성하였다.</li>
  <li><b>C2-D2 (Adversarial Validation: 2022–2024 vs 2025)</b>: 일 단위 블록 StratifiedGroupKFold(5) 결과 전체 AUC = <code>0.7095</code>로, 자연 연간 변동 대조군(2024 vs 2022–23, AUC <code>0.7368</code>)보다 오히려 낮아(초과분 <code>-0.0274</code>) 심각한 공변량 이동은 없었다. LDAPS 단독 AUC(<code>0.6476</code>, gain 25%)가 GFS(<code>0.7078</code>, gain 75%)보다 안정적이며, 학습 연도 중 2025년과 가장 유사한 연도는 <b>2023년</b>으로 판명되어 2023 CV 기반 앙상블 선택의 타당성을 뒷받침하였다.</li>
  <li><b>C2-D3 (UNISON 고풍속 조기 정지 곡선)</b>: I026/I027/정비 제외 후 UNISON <code>v ≥ 20 m/s</code> 정지 확률은 <b><code>0.588</code> (Wilson 95% CI [0.553, 0.622], n=782, v<sub>50</sub>=21.84 m/s)</b>로 확정되어 <code>E017c</code> 실험 트리거를 충족하였다.</li>
</ul>

<div class="fig">
  <img src="{f1}" alt="Cycle 1 to Cycle 2 Progression">
  <div class="cap">그림 1. BARAM 2026 전 주기(E001–E021) 이중 게이트 공식 Score 및 Gate A Clean FICR 진화 추이.</div>
</div>

<h2>2. 단일 가설 기반 Cycle 2 실험 설계 및 결과 (E017–E020)</h2>
<table>
  <thead>
    <tr>
      <th>실험 ID</th><th>단일 변경 내용 (vs E014 기준)</th><th>A Full</th><th>A Clean</th><th>ΔA Clean</th><th>B Full</th><th>B Clean</th><th>ΔB Clean</th><th>G1 / G2 / G3 (A-Cln)</th><th>판정</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>E014 (C1 기준)</td><td>LGB L1 E-res + F1–F4, F6</td><td>0.6437</td><td>0.6496</td><td>+0.0000</td><td>0.6333</td><td>0.6417</td><td>+0.0000</td><td>0.6660 / 0.6721 / 0.6107</td><td>기준선</td></tr>
    <tr><td>E016 (C1 최종)</td><td>0.80 LGB + 0.15 XGB + 0.05 C→A + 0.50 Bayes</td><td>0.6447</td><td>0.6560</td><td>+0.0064</td><td>0.6389</td><td>0.6521</td><td>+0.0104</td><td>0.6723 / 0.6768 / 0.6188</td><td>C1 우승</td></tr>
    <tr><td><b>E017a (F5)</b></td><td>상류풍속·GFS 지균풍·16격자 PCA·호기 IDW</td><td>0.6483</td><td>0.6545</td><td><b>+0.0049</b></td><td>0.6357</td><td>0.6437</td><td><b>+0.0020</b></td><td>0.6722 / 0.6795 / 0.6118</td><td><b>채택</b></td></tr>
    <tr><td>E017b (F8)</td><td>착빙 누적 24/48h (발행시각 가드)</td><td>0.6425</td><td>0.6486</td><td>-0.0010</td><td>0.6317</td><td>0.6401</td><td>-0.0016</td><td>0.6654 / 0.6704 / 0.6100</td><td>기각</td></tr>
    <tr><td>E017c (Pstop)</td><td>G3 PC*(v)=PC(v)(1-p_stop(v)) 보정</td><td>0.6399</td><td>0.6448</td><td>-0.0048</td><td>0.6320</td><td>0.6397</td><td>-0.0019</td><td>0.6655 / 0.6721 / 0.5968</td><td>기각</td></tr>
    <tr><td><b>E018 (CQR PP)</b></td><td>9-분위수 CQR 보정 + 샘플별 베이즈 최대화</td><td>0.6430</td><td>0.6588</td><td><b>+0.0092</b></td><td>0.6389</td><td><b>0.6547</b></td><td><b>+0.0130</b></td><td>0.6761 / 0.6692 / 0.6310</td><td><b>채택</b></td></tr>
    <tr><td><b>E019 (SFICR)</b></td><td>L1 → Direct Smooth-FICR+Huber (lam=0.5)</td><td>0.6512</td><td>0.6654</td><td><b>+0.0158</b></td><td>0.6403</td><td>0.6527</td><td><b>+0.0110</b></td><td>0.6794 / 0.6886 / 0.6281</td><td><b>핵심 채택</b></td></tr>
    <tr><td><b>E019+F5 (0.3)</b></td><td>Direct Smooth-FICR (lam=0.3) + F5 공간장</td><td><b>0.6528</b></td><td><b>0.6669</b></td><td><b>+0.0173</b></td><td>0.6397</td><td>0.6527</td><td><b>+0.0110</b></td><td>0.6804 / 0.6886 / 0.6317</td><td><b>채택</b></td></tr>
    <tr><td><b>E020 (ResNet)</b></td><td>PyTorch Tabular ResNet + Smooth-FICR</td><td>0.6323</td><td>0.6519</td><td><b>+0.0023</b></td><td>0.6347</td><td>0.6509</td><td><b>+0.0092</b></td><td>0.6670 / 0.6579 / 0.6308</td><td><b>채택(다양성)</b></td></tr>
    <tr class="win"><td><b>E021 (2차 최종)</b></td><td>0.50·E019 + 0.25·E018 + 0.25·E020 (2023 선택)</td><td>0.6509</td><td>0.6667</td><td>+0.0171</td><td><b>0.6439</b></td><td><b>0.6589</b></td><td>+0.0172</td><td><b>0.6853 / 0.6837 / 0.6311</b></td><td><b>최종 우승</b></td></tr>
  </tbody>
</table>

<h3>2.1 핵심 돌파구 ①: Direct Smooth-FICR 커스텀 목적함수 (E019)</h3>
<p>공식 평가 지표의 6%/8% 절벽형 정산 단가를 <code>phi(a) = sigmoid((a-0.06)/s) + 3·sigmoid((a-0.08)/s)</code>로 매끄럽게 근사하고 Huber 앵커(<code>delta=0.06</code>)와 결합한 목적함수를 구현하였다. 비볼록 영역(<code>a &gt; 0.06</code>)의 뉴턴 스텝 발산을 막기 위해 양정치 Gauss-Newton 대리 헤시안과 온도 어닐링(<code>s: 0.02 → 0.01 → 0.005</code>)을 적용하고, 5점 중앙 유한차분(상대오차 <code>1.03e-8 / 3.39e-8</code>) 및 LightGBM <code>init_score</code> 포함 단위 테스트를 통과하였다. 그 결과 사후 보정 없이 <b>단일 모델만으로 Gate A Clean <code>0.6654</code>(+0.0158) / F5 결합 시 <code>0.6669</code>(+0.0173)</b>를 기록하며 Cycle 1 최종 앙상블을 압도하였다.</p>

<div class="fig">
  <img src="{f2}" alt="Smooth-FICR Annealing and Group FICR">
  <div class="cap">그림 2. (a) Smooth-FICR 시그모이드 온도 어닐링 형상 및 (b) 그룹별 Gate A Clean FICR 도약 (E014 → E019 → E021).</div>
</div>

<div class="page-break"></div>

<h3>2.2 핵심 돌파구 ②: 공간장(E017a), CQR 분위수 베이즈 PP(E018), 비트리 신경망(E020)</h3>
<ul>
  <li><b>E017a (F5 공간장 채택) vs E017b/c 기각</b>: 상류 풍속·지균풍·16격자 PCA(폴드 내부 fit)·17기 IDW 보간을 추가한 <code>E017a</code>는 모든 뷰와 3개 그룹에서 일관 상승(<code>+0.0049 / +0.0020</code>)하였다. 반면 착빙 누적(<code>E017b</code>)과 강풍 정지 사전 감쇠(<code>E017c</code>)는 고풍속 정상 출력까지 과도 감쇠시켜 기각되었다.</li>
  <li><b>E018 (9-분위수 CQR + 샘플별 기대 Score 최대화)</b>: 폴드 내부 6-fold purged inner OOF로 분위수별 CQR 오프셋 <code>delta_k</code>를 보정(경험 커버리지 오차 <code>0.0000</code>)한 뒤, 역CDF 200점 적분으로 샘플별 최적 정산점을 도출하였다. 단일 모델 기준 <b>Gate B Clean 최고점(<code>0.6547</code>, +0.0130)</b>을 기록하였다.</li>
  <li><b>E020 (PyTorch Tabular ResNet + Smooth-FICR)</b>: 폴드 내부 QuantileTransformer, GFS 운량 0–1 통일(D015), 내부 마지막 2개월 블록(±48h purge) 에폭 선택을 거쳐 완전 비트리 신경망을 구축하였다. 단독으로 <b>Gate B Clean <code>0.6509</code></b>를 달성했으며, GBDT 계열과의 잔차 상관계수가 낮아 앙상블 분산 감소에 핵심적으로 기여하였다.</li>
</ul>

<h2>3. 무누수 3-계열 Super-Ensemble (E021) 및 2025년 최종 제출 검증</h2>
<p>Cycle 1·2의 모든 OOF(11개 후보)를 정렬한 뒤, <b>2023년 CV 행만</b>을 사용하여 단체(simplex) 좌표 상승(0.05 격자, 0.05 미만 성분 제거)으로 가중치를 확정하였다. 2023 CV 단독 선택 결과, 3가지 이종 패러다임이 균형 있게 결합된 <b><code>0.50·E019_smooth_ficr + 0.25·E018_qpp_q9 + 0.25·E020_resnet_sficr</code> (사후 시프트 alpha=0.0)</b>가 우승하였고, 2024년 Gate A에 1회 블라인드 평가한 결과 <b>Clean <code>0.6667</code> / Full <code>0.6509</code></b>, 12-Fold Gate B에서 <b>Clean <code>0.6589</code> / Full <code>0.6439</code></b>로 전 구간 신기록을 경신하였다.</p>

<div class="fig">
  <img src="{f3}" alt="Residual Correlation and Ensemble Weights">
  <div class="cap">그림 3. (a) 모델 계열 간 예측 잔차 상관계수 히트맵(비트리 ResNet·CQR 분위수·Smooth-FICR의 상호 보완성) 및 (b) E021 최종 가중치.</div>
</div>

<div class="fig">
  <img src="{f4}" alt="2025 Monthly Forecast Comparison">
  <div class="cap">그림 4. 2025년 테스트 예측의 월별 평균 발전량 비교 (Cycle 2 E021 vs Cycle 1 E016). 전 그룹 상관 0.992–0.995로 물리 정합성 유지.</div>
</div>

<div class="box">
  <b>최종 제출 6항목 자동 검증 완료 (<code>runs/cycle2/submission/cycle2_submission.csv</code>)</b><br>
  ① 행/열 <code>8,760 × 5</code> 일치 · ② <code>forecast_id</code>/<code>forecast_kst_dtm</code> 완전 일치 · ③ NaN/Inf <code>0건</code> · ④ 물리 범위 <code>[0, C_g]</code> 준수 · ⑤ 2025년 평균 이용률 <code>G1 0.4309 / G2 0.4527 / G3 0.4004</code> (Cycle 1 대비 상관 <code>0.9941 / 0.9951 / 0.9920</code>) · ⑥ 월별/성분별 검증 리포트 생성 완료. (선택적 R2 가용률 후보본: <code>cycle2_submission_avail.csv</code> 별도 보관)
</div>

<h2>4. 결론 및 향후 확장 제언</h2>
<p>본 2차 분석은 <b>평가 지표(FICR)와 학습 목적함수의 직접 정렬(E019)</b>, <b>보정된 조건부 분포 기반 의사결정(E018)</b>, 그리고 <b>비트리 신경망 다양성(E020)</b>의 결합이 풍력 발전량 예측 정산 성능을 획기적으로 끌어올림을 이중 게이트 블라인드 검증으로 입증하였다. 향후 추가 개선이 필요하다면 (1) F5 공간장을 E018·E020에도 일괄 통합한 3-계열 재학습, (2) 2025년 1분기 Public LB 피드백을 활용한 <code>unison_wtg01</code> 가용률 이월 여부 판별, (3) 19-분위수 확장(CUDA 다중출력 ResNet)을 우선 검토할 수 있다.</p>

</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")
    print(f"[report] Wrote HTML -> {html_path}")

    chrome_candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    chrome = next((p for p in chrome_candidates if Path(p).exists()), None)
    assert chrome is not None, "Chrome/Edge headless browser not found"
    cmd = [
        chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
        "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.as_uri(),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 10_000, f"PDF failed: {r.stderr}"
    print(f"[report] Rendered PDF ({pdf_path.stat().st_size / 1024:.1f} KB) -> {pdf_path}")


if __name__ == "__main__":
    # Clean up temporary smoke artifacts in submission/
    for tmp_f in ("_smoke_cycle2_submission.csv", "_smoke_cycle2_report.md"):
        p = SUB_DIR / tmp_f
        if p.exists():
            p.unlink()
    build_figures()
    build_html_and_pdf()
