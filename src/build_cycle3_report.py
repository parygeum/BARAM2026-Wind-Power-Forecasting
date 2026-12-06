"""Generate Cycle 3 Publication-Grade Figures (300 DPI) & Academic Technical Report (HTML + PDF).

Outputs (all inside runs/cycle3/):
  - runs/cycle3/figures/fig_c3_01_progression.png
  - runs/cycle3/figures/fig_c3_02_diagnostics_to_gains.png
  - runs/cycle3/figures/fig_c3_03_4family_diversity.png
  - runs/cycle3/figures/fig_c3_04_2025_profile.png
  - runs/cycle3/reports/BARAM2026_Cycle3_Technical_Report.html
  - runs/cycle3/reports/BARAM2026_Cycle3_Technical_Report.pdf

Run:
  python -m src.build_cycle3_report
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

CYCLE3_DIR = ROOT_DIR / "runs" / "cycle3"
FIG_DIR = CYCLE3_DIR / "figures"
REP_DIR = CYCLE3_DIR / "reports"
MET_DIR = CYCLE3_DIR / "metrics"
SUB_DIR = CYCLE3_DIR / "submission"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def build_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ens = json.loads((MET_DIR / "cycle3_ensemble.json").read_text(encoding="utf-8"))
    exps = json.loads((MET_DIR / "cycle3_experiments.json").read_text(encoding="utf-8"))["experiments"]

    # --- Fig 1: Full Cycle 1 -> Cycle 2 -> Cycle 3 Progression ---
    stages = [
        ("E002\nRF 기준선", 0.5770, 0.5726, 0.2905),
        ("E004\n정지 제외", 0.5940, 0.5878, 0.3214),
        ("E009\nLGB L1", 0.6334, 0.6280, 0.3880),
        ("E014\nE-res+F346", 0.6496, 0.6417, 0.4149),
        ("E016\n1차 최종", 0.6560, 0.6521, 0.4343),
        ("E019\nSmooth-FICR", 0.6654, 0.6527, 0.4471),
        ("E021\n2차 최종", 0.6667, 0.6589, 0.4528),
        ("E022b\nS1v2+F57", 0.6660, 0.6554, 0.4470),
        ("E023\nFull-Supp\nLGB", 0.6672, 0.6559, 0.4493),
        ("E024\nCUDA XGB\nSFICR", 0.6622, 0.6548, 0.4398),
        ("E025\n24h BiGRU\nSeq NN", 0.6643, 0.6535, 0.4578),
        ("E026\n3차 최종\n4-Family", 0.6713, 0.6617, 0.4612),
    ]
    labels = [s[0] for s in stages]
    ga = [s[1] for s in stages]
    gb = [s[2] for s in stages]
    ficr = [s[3] for s in stages]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 6.8), dpi=300, gridspec_kw={"height_ratios": [1.3, 1]})
    ax1.plot(x, ga, "-o", color="#1d4ed8", lw=2.4, ms=6, label="Gate A Clean (2024 블라인드)")
    ax1.plot(x, gb, "-s", color="#0f766e", lw=2.2, ms=5.5, label="Gate B Clean (2023-24 12-Fold CV)")
    ax1.axvline(4.5, color="#94a3b8", ls="--", lw=1.1)
    ax1.axvline(6.5, color="#94a3b8", ls="--", lw=1.1)
    ax1.axhline(0.6700, color="#dc2626", ls=":", lw=1.0, alpha=0.6)
    ax1.text(2.0, 0.677, "Cycle 1", ha="center", fontsize=9.2, color="#475569", fontweight="bold")
    ax1.text(5.5, 0.677, "Cycle 2", ha="center", fontsize=9.2, color="#0369a1", fontweight="bold")
    ax1.text(9.0, 0.677, "Cycle 3 (Track 2)", ha="center", fontsize=9.2, color="#b91c1c", fontweight="bold")
    for i in [0, 4, 6, 8, 10, 11]:
        ax1.annotate(f"{ga[i]:.4f}", (x[i], ga[i]), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=8.1, fontweight="bold", color="#1d4ed8")
    ax1.annotate(f"{gb[11]:.4f}", (x[11], gb[11]), textcoords="offset points", xytext=(0, -14),
                 ha="center", fontsize=8.2, fontweight="bold", color="#0f766e")
    ax1.set_ylim(0.56, 0.686)
    ax1.set_ylabel("공식 Score (Clean)", fontsize=10, fontweight="bold")
    ax1.set_title("BARAM 2026 전 주기 성능 진화: Cycle 1 -> Cycle 2 -> Cycle 3 (0.6713 / 0.6617 돌파)", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="lower right", frameon=True, fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([""] * len(labels))

    cols_bar = ["#94a3b8"] * 5 + ["#3b82f6", "#0284c7", "#f59e0b", "#ea580c", "#10b981", "#7c3aed", "#dc2626"]
    bars = ax2.bar(x, ficr, color=cols_bar, width=0.62, edgecolor="#1e293b", linewidth=0.5)
    ax2.axvline(4.5, color="#94a3b8", ls="--", lw=1.1)
    ax2.axvline(6.5, color="#94a3b8", ls="--", lw=1.1)
    for b, v in zip(bars, ficr):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", fontsize=7.8)
    ax2.set_ylim(0.25, 0.50)
    ax2.set_ylabel("Gate A Clean FICR", fontsize=10, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_c3_01_progression.png", dpi=300)
    plt.close(fig)

    # --- Fig 2: C3-D1 Wind Attribution & C3-D3 Bias Reduction (E021 vs E023) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    grps = ["Group 1", "Group 2", "Group 3"]
    wind_share = [70.1, 69.9, 73.1]
    pc_share = [29.9, 30.1, 26.9]
    gx = np.arange(3)
    ax1.bar(gx, wind_share, 0.52, label="1단계 풍속 오차 (71.1%)", color="#2563eb")
    ax1.bar(gx, pc_share, 0.52, bottom=wind_share, label="출력곡선/운영 변동 (28.9%)", color="#cbd5e1")
    for i in range(3):
        ax1.text(gx[i], wind_share[i] / 2, f"{wind_share[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    ax1.set_xticks(gx)
    ax1.set_xticklabels(grps, fontsize=9.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("전체 NMAE 중 오차 비중 (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) C3-D1 오차 귀인 (E021 0.667 vs Oracle풍속 0.907)", fontsize=10.2, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.3)
    ax1.grid(axis="y", alpha=0.3)

    qs = ["Q1(저)", "Q2", "Q3(중)", "Q4", "Q5(고)"]
    e21_med = [-1.51, -3.84, -5.14, -6.20, -2.75]  # C3-D3 Gate B Clean
    e23_med = [-0.93, -2.42, -3.59, -5.45, -0.69]  # E023 Full-Support Gate A Clean
    qx = np.arange(5)
    w = 0.34
    ax2.bar(qx - w / 2, e21_med, w, label="E021 (D028 절단)", color="#94a3b8")
    ax2.bar(qx + w / 2, e23_med, w, label="E023 (Full-Support a=0.25)", color="#dc2626")
    ax2.axhline(0, color="#0f172a", lw=1.0)
    ax2.axhline(-6.0, color="#d97706", ls="--", lw=1.1, label="FICR 6% 경계선")
    ax2.set_xticks(qx)
    ax2.set_xticklabels(qs, fontsize=9)
    ax2.set_ylabel("예측 분위별 중앙 잔차 (True - Pred, %C)", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) C3-D3 과대예측 편향 해소 (E021 -> E023)", fontsize=10.2, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="lower left")
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_c3_02_diagnostics_to_gains.png", dpi=300)
    plt.close(fig)

    # --- Fig 3: 4-Family Residual Correlation Heatmap & E026 Weights ---
    fam_keys = ["E023_fullsupport_sficr", "E024_xgb_cuda_c3", "E025_seq_bigru", "c2_E018_qpp_q9"]
    fam_lbls = ["E023 LGB\nFull-Supp", "E024 CUDA\nXGB SFICR", "E025 24h\nBiGRU NN", "E018 CQR\nQuantile PP"]
    corr = ens["error_corr_gate_a_clean"]
    mat = np.array([[corr[r][c] for c in fam_keys] for r in fam_keys], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300, gridspec_kw={"width_ratios": [1.25, 1]})
    im = ax1.imshow(mat, cmap="YlGnBu", vmin=0.75, vmax=1.00)
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    ax1.set_xticklabels(fam_lbls, fontsize=8.8)
    ax1.set_yticklabels(fam_lbls, fontsize=8.8)
    for i in range(4):
        for j in range(4):
            ax1.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                     color="white" if mat[i, j] > 0.91 else "#0f172a", fontsize=9.2, fontweight="bold")
    ax1.set_title("(a) 4대 직교 계열 Gate A Clean 잔차 상관계수", fontsize=10.3, fontweight="bold")
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    w_lbls = ["E024 CUDA XGB\nSmooth-FICR (40%)", "E025 24h BiGRU\nSeq NN (35%)", "E018 CQR\nQuantile PP (20%)", "E023 LGB\nFull-Supp (5%)"]
    w_vals = [40, 35, 20, 5]
    w_cols = ["#10b981", "#7c3aed", "#0ea5e9", "#f59e0b"]
    ax2.pie(w_vals, labels=w_lbls, colors=w_cols, autopct="%1.0f%%", startangle=135,
            textprops={"fontsize": 8.6}, wedgeprops={"edgecolor": "white", "linewidth": 1.8})
    ax2.set_title("(b) E026 4-Family Super-Ensemble\n(2023 CV 전역 심플렉스 1,771점 탐색)", fontsize=10.3, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_c3_03_4family_diversity.png", dpi=300)
    plt.close(fig)

    # --- Fig 4: 2025 Monthly Profile (C3 vs C2 vs C1) ---
    sub_c3 = pd.read_csv(SUB_DIR / "cycle3_submission.csv", encoding="utf-8-sig")
    sub_c2 = pd.read_csv(ROOT_DIR / "runs" / "cycle2" / "submission" / "cycle2_submission.csv", encoding="utf-8-sig")
    sub_c1 = pd.read_csv(ROOT_DIR / "runs" / "cycle1" / "submission" / "final_submission.csv", encoding="utf-8-sig")
    m_lbl = (pd.to_datetime(sub_c3["forecast_kst_dtm"]) - pd.Timedelta(seconds=1)).dt.strftime("%m")
    mc3 = sub_c3.groupby(m_lbl)[TARGET_COLS].mean()
    mc2 = sub_c2.groupby(m_lbl)[TARGET_COLS].mean()
    mc1 = sub_c1.groupby(m_lbl)[TARGET_COLS].mean()

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), dpi=300, sharey=True)
    titles = ["Group 1 (VESTAS 1-6)", "Group 2 (VESTAS 7-12)", "Group 3 (UNISON 1-5)"]
    months = [f"{int(m)}월" for m in mc3.index]
    xm = np.arange(12)
    for ax, g, t in zip(axes, TARGET_COLS, titles):
        ax.plot(xm, mc1[g].to_numpy() / 1000.0, ":^", color="#94a3b8", lw=1.4, ms=3.8, label="Cycle 1 (E016)")
        ax.plot(xm, mc2[g].to_numpy() / 1000.0, "--o", color="#2563eb", lw=1.7, ms=4.2, label="Cycle 2 (E021)")
        ax.plot(xm, mc3[g].to_numpy() / 1000.0, "-s", color="#dc2626", lw=2.2, ms=4.8, label="Cycle 3 (E026)")
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.set_xticks(xm[::2])
        ax.set_xticklabels(months[::2], fontsize=8.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.8, loc="upper center")
    axes[0].set_ylabel("월평균 시간당 발전량 (MWh)", fontsize=9.5, fontweight="bold")
    fig.suptitle("2025년 테스트 예측 월별 프로파일: Cycle 3 (E026) vs Cycle 2 (E021) vs Cycle 1 (E016)", fontsize=11.3, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_c3_04_2025_profile.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[figures] Generated 4 Cycle 3 300-DPI figures in runs/cycle3/figures/")


def build_html_and_pdf() -> None:
    REP_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REP_DIR / "BARAM2026_Cycle3_Technical_Report.html"
    pdf_path = REP_DIR / "BARAM2026_Cycle3_Technical_Report.pdf"

    f1 = (FIG_DIR / "fig_c3_01_progression.png").as_uri()
    f2 = (FIG_DIR / "fig_c3_02_diagnostics_to_gains.png").as_uri()
    f3 = (FIG_DIR / "fig_c3_03_4family_diversity.png").as_uri()
    f4 = (FIG_DIR / "fig_c3_04_2025_profile.png").as_uri()

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>BARAM 2026 Cycle 3 Technical Report</title>
<style>
  @page {{ size: A4; margin: 15mm 14mm 15mm 14mm; }}
  body {{ font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif; color: #0f172a; line-height: 1.54; font-size: 9.4pt; margin: 0; }}
  h1 {{ font-size: 16pt; color: #0f172a; border-bottom: 2.5px solid #991b1b; padding-bottom: 6px; margin-top: 0; }}
  h2 {{ font-size: 11.8pt; color: #991b1b; border-left: 4px solid #991b1b; padding-left: 8px; margin-top: 15px; margin-bottom: 6px; page-break-after: avoid; }}
  h3 {{ font-size: 10pt; color: #334155; margin-top: 9px; margin-bottom: 4px; page-break-after: avoid; }}
  .meta {{ font-size: 8.5pt; color: #475569; margin-bottom: 10px; }}
  .abstract {{ background: #fef2f2; border: 1px solid #fecaca; border-left: 4px solid #dc2626; padding: 9px 12px; border-radius: 4px; margin-bottom: 12px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 8px 0 12px 0; }}
  .kpi {{ background: #fff7ed; border: 1px solid #fed7aa; border-radius: 5px; padding: 7px; text-align: center; }}
  .kpi .val {{ font-size: 13.8pt; font-weight: 800; color: #c2410c; }}
  .kpi .lbl {{ font-size: 7.9pt; color: #334155; }}
  .kpi .sub {{ font-size: 7.4pt; color: #0f766e; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; margin: 7px 0 11px 0; font-size: 8.2pt; }}
  th {{ background: #1e293b; color: white; padding: 4.5px 5px; text-align: center; font-weight: 600; }}
  td {{ border: 1px solid #cbd5e1; padding: 4px 5px; text-align: right; }}
  td:first-child, th:first-child {{ text-align: left; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  tr.win {{ background: #fef3c7 !important; font-weight: 700; }}
  .fig {{ text-align: center; margin: 9px 0 11px 0; page-break-inside: avoid; }}
  .fig img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 3px; }}
  .cap {{ font-size: 8.1pt; color: #475569; margin-top: 3px; }}
  .box {{ background: #f0fdf4; border: 1px solid #bbf7d0; border-left: 4px solid #16a34a; padding: 8px 10px; border-radius: 4px; margin: 8px 0; font-size: 8.6pt; }}
  ul {{ margin: 4px 0 7px 18px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<h1>BARAM 2026 풍력발전량 예측 — 3차 심층 분석 기술 보고서 (Cycle 3 Track 2: E022–E026)</h1>
<div class="meta">
  대상 단지: 태백 가덕산 풍력단지 3개 KPX 그룹 (64.2 MW) · 트랙: 제공 데이터 내부 극한 고도화 (외부 API 0) · 작성일: 2026-12-06 · 아카이브: <code>runs/cycle3/</code>
</div>

<div class="abstract">
  <b>초록 (Abstract)</b> — Cycle 2 최종 모델(<code>E021</code>, Gate A Clean <code>0.6667</code> / Gate B Clean <code>0.6589</code>)에 대한 4대 오차 귀인 진단(<code>C3-D1~D4</code>)을 수행한 결과, 잔여 NMAE의 <b>71.1%가 1단계 허브 풍속 오차</b>(Oracle 상한 <code>0.9068</code>), 고오차일의 <b>65.9%가 ±1~3시간 NWP 위상/타이밍 시프트</b>, 중·고출력 예측 구간(<code>Q3–Q4</code>)에 <b>-5.1~-6.2%C의 체계적 과대예측 편향(D028 절단 선택 편향)</b>이 존재함을 규명하였다. 본 Cycle 3(Track 2)에서는 이 4대 결함을 정면 타격하는 ① F7 24시간 궤적·자정점프·16격자 와도/발산 및 다계열 Stage-1 풍속(<code>E022b</code>), ② <b>Full-Support Smooth-FICR(<code>E023</code>, 단일 모델 역대 최고 <code>0.6672 / 0.6559</code>)</b>, ③ <b>RTX 5060 CUDA XGBoost Direct Smooth-FICR(<code>E024</code>)</b>, ④ <b>24시간 3-그룹 공동 시퀀스 신경망 1D-CNN+BiGRU(<code>E025</code>, 단일 FICR 역대 최고 <code>0.4578</code>, G3 <code>0.6397</code>)</b>를 구축하였다. 2023 CV 단독 4-계열 전역 심플렉스 탐색(1,771점)으로 확정한 최종 Super-Ensemble(<code>E026</code>)은 2024 블라인드 <b>Gate A Clean 0.6713 (+0.0046 vs C2, FICR 0.4612)</b> 및 <b>Gate B Clean 0.6617 (+0.0028 vs C2)</b>을 달성하며 <code>0.670 / 0.660 / FICR 0.460</code> 세 벽을 동시에 돌파하였다.
</div>

<div class="kpi-grid">
  <div class="kpi"><div class="lbl">Gate A Clean (2024 블라인드)</div><div class="val">0.6713</div><div class="sub">+0.0046 vs C2 (+0.0943 vs RF)</div></div>
  <div class="kpi"><div class="lbl">Gate B Clean (12-Fold CV)</div><div class="val">0.6617</div><div class="sub">+0.0028 vs C2 (0.660 돌파)</div></div>
  <div class="kpi"><div class="lbl">Gate A Clean FICR</div><div class="val">0.4612</div><div class="sub">G1 0.491 / G2 0.497 / G3 0.395</div></div>
  <div class="kpi"><div class="lbl">Group 3 Clean (A / B)</div><div class="val">0.6361 / 0.6304</div><div class="sub">+0.0173 vs C1 G3 (0.6188)</div></div>
</div>

<h2>1. Cycle 2 잔여 결함 진단 (`C3-D1 ~ C3-D4`) → 가설 도출</h2>
<ul>
  <li><b>C3-D1 (풍속 오차 귀인 71.1%)</b>: 실측 SCADA 풍속을 경험적 파워커브에 투입한 Oracle 상한은 <code>0.9068</code>(NMAE <code>0.0345</code>)으로, <code>E021</code> NMAE의 71.1%(G3 73.1%)가 1단계 풍속 오차에서 기인 → <b><code>E022b</code> 다계열 Stage-1(LGB L2 + LGB L1 + XGB CUDA 1/MSE 블렌딩 + NNLS 불확실성)</b>로 직결.</li>
  <li><b>C3-D2 (위상/타이밍 오차 65.9%)</b>: 2024 Clean 일자의 80.4%가 ±1~3h 시프트 시 MAE 감소(평균 -16.5%), 고오차일 129일 중 85일(65.9%)이 위상 오차 → <b><code>E025</code> 24시간 3-그룹 공동 1D-Dilated-CNN(k=3,5,7) + 2-Layer BiGRU 시퀀스 신경망</b>으로 직결.</li>
  <li><b>C3-D3 (Q3–Q4 과대예측 편향 -5.1~-6.2%C)</b>: <code>y ≥ 0.10C</code> 강제 절단(D028)이 저출력 하방 실현을 잘라내는 선택 편향을 유발 → <b><code>E023</code> Full-Support Smooth-FICR</b>(<code>y &lt; 0.10C</code> 정상 행에 <code>wF=0, wN=0.25·wN_base</code> 하방 앵커 부여)로 <code>Q3/Q4/Q5</code> 중앙 잔차를 <code>-5.14/-6.20/-2.75%C → -3.59/-5.45/-0.69%C</code>로 축소.</li>
  <li><b>C3-D4 (미활용 제공 신호)</b>: 24h 일중 풍속 범위(<code>+0.1188</code>)·표준편차(<code>+0.1159</code>)·6h 램프·자정 발행본 점프·16격자 와도/발산(F7 25피처)을 <code>f7_spatial_cache.parquet</code>로 무누수 구축.</li>
</ul>

<div class="fig">
  <img src="{f1}" alt="Cycle 1 to Cycle 3 Progression">
  <div class="cap">그림 1. BARAM 2026 전 주기(Cycle 1 → Cycle 2 → Cycle 3) 공식 Score 및 Gate A Clean FICR 진화 추이.</div>
</div>

<h2>2. Cycle 3 실험 결과 총괄 (`E022 ~ E026`)</h2>
<table>
  <thead>
    <tr>
      <th>실험 ID</th><th>핵심 변경 (D009)</th><th>A Full</th><th>A Clean</th><th>A FICR</th><th>B Full</th><th>B Clean</th><th>B FICR</th><th>G1 / G2 / G3 (A-Cln)</th><th>판정</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>E021 (C2 최종)</td><td>0.50·E019 + 0.25·E018 + 0.25·E020</td><td>0.6509</td><td>0.6667</td><td>0.4528</td><td>0.6439</td><td>0.6589</td><td>0.4434</td><td>0.6853 / 0.6837 / 0.6311</td><td>C2 우승</td></tr>
    <tr><td>E022a_f57_sficr</td><td>E019 + F5 + F7 24h 궤적·와도/발산</td><td>0.6498</td><td>0.6647</td><td>0.4448</td><td>0.6410</td><td>0.6537</td><td>0.4303</td><td>0.6777 / 0.6881 / 0.6283</td><td>중간 단계</td></tr>
    <tr><td>E022b_s1v2_sficr</td><td>E022a + Stage-1 다계열 v2 (LGB+XGB)</td><td>0.6514</td><td>0.6660</td><td>0.4470</td><td>0.6419</td><td>0.6554</td><td>0.4332</td><td>0.6785 / 0.6928 / 0.6268</td><td>채택</td></tr>
    <tr><td><b>E023_fullsupport</b></td><td><b>E022b + Full-Support (alpha_low=0.25)</b></td><td>0.6522</td><td><b>0.6672</b></td><td>0.4493</td><td>0.6426</td><td><b>0.6559</b></td><td>0.4342</td><td>0.6801 / <b>0.6938</b> / 0.6278</td><td><b>단일 최고</b></td></tr>
    <tr><td>E024_xgb_cuda</td><td>RTX 5060 CUDA XGB Smooth-FICR (F5)</td><td>0.6508</td><td>0.6630</td><td>0.4423</td><td>0.6392</td><td>0.6514</td><td>0.4261</td><td>0.6760 / 0.6897 / 0.6233</td><td>참고</td></tr>
    <tr><td><b>E024_xgb_cuda_c3</b></td><td><b>CUDA XGB Smooth-FICR + F5/F7 + S1v2</b></td><td>0.6488</td><td>0.6622</td><td>0.4398</td><td>0.6420</td><td><b>0.6548</b></td><td>0.4320</td><td>0.6749 / 0.6925 / 0.6194</td><td><b>채택(40%)</b></td></tr>
    <tr><td><b>E025_seq_bigru</b></td><td><b>24h 3-Group 1D-CNN+BiGRU (F5)</b></td><td>0.6479</td><td><b>0.6643</b></td><td><b>0.4578</b></td><td>0.6390</td><td>0.6535</td><td>0.4400</td><td>0.6798 / 0.6734 / <b>0.6397</b></td><td><b>채택(35%)</b></td></tr>
    <tr><td>E025_seq_bigru_c3</td><td>24h BiGRU + F5/F7 + S1v2 (D_in=711)</td><td>0.6364</td><td>0.6554</td><td>0.4451</td><td>0.6400</td><td><b>0.6554</b></td><td>0.4433</td><td>0.6646 / 0.6682 / 0.6334</td><td>참고(B 강점)</td></tr>
    <tr class="win"><td><b>E026 (3차 최종)</b></td><td><b>4-Family 2023 전역 심플렉스 (0.40/0.35/0.20/0.05)</b></td><td><b>0.6557</b></td><td><b>0.6713</b></td><td><b>0.4612</b></td><td><b>0.6470</b></td><td><b>0.6617</b></td><td><b>0.4481</b></td><td><b>0.6882 / 0.6896 / 0.6361</b></td><td><b>최종 우승</b></td></tr>
  </tbody>
</table>

<div class="fig">
  <img src="{f2}" alt="Diagnostics to Gains">
  <div class="cap">그림 2. (a) C3-D1 NMAE 오차 귀인(71.1% 풍속 오차) 및 (b) E023 Full-Support의 Q1–Q5 과대예측 편향 축소 효과.</div>
</div>

<div class="page-break"></div>

<h2>3. 4대 직교 계열 Super-Ensemble (`E026`) & 과적합 방지 교훈 (`D038`)</h2>
<p>11개 후보 전체에 탐욕 좌표 상승을 돌리면 다중공선 트리 복제본에 가중치가 쏠려 2024 블라인드 성능이 저하(<code>0.6687</code>)되었고, 2023년 단독 자유 아핀 보정은 연도 특이 편향 과적합으로 2024에서 <code>-0.0066</code> 하락하였다. 이에 <b>4개 직교 아키텍처 대표(CUDA XGBoost 40% + 24h BiGRU 시퀀스 NN 35% + CQR 분위수 베이즈 PP 20% + Full-Support LightGBM 5%)</b>에 대해 <b>2023 CV 단독 전역 1,771점 심플렉스 탐색</b>을 적용한 결과, 2023 CV 자체(<code>0.6438 vs 0.6423</code>)와 2024 블라인드(<b><code>0.6713</code></b>), 12-Fold CV(<b><code>0.6617</code></b>) 모두에서 전 구간 최고점을 달성하였다.</p>

<div class="fig">
  <img src="{f3}" alt="4-Family Diversity and Weights">
  <div class="cap">그림 3. (a) 4대 직교 계열 간 예측 잔차 상관계수 히트맵 및 (b) E026 2023 CV 전역 심플렉스 최종 가중치.</div>
</div>

<div class="fig">
  <img src="{f4}" alt="2025 Monthly Profile Comparison">
  <div class="cap">그림 4. 2025년 테스트 예측 월별 프로파일 비교 (Cycle 3 E026 vs Cycle 2 E021 vs Cycle 1 E016). C2 대비 상관 0.9946–0.9964 유지.</div>
</div>

<div class="box">
  <b>3차 최종 제출 6항목 자동 검증 PASS (<code>runs/cycle3/submission/cycle3_submission.csv</code>)</b><br>
  ① <code>8,760 × 5</code> 일치 · ② <code>forecast_id</code>/<code>forecast_kst_dtm</code> 완전 일치 · ③ NaN/Inf <code>0건</code> · ④ <code>[0, C_g]</code> 준수 · ⑤ 2025년 평균 이용률 <code>G1 0.4298 / G2 0.4530 / G3 0.3989</code> (Cycle 2 대비 상관 <code>0.9961 / 0.9964 / 0.9946</code>) · ⑥ 월별/4-계열 검증 리포트 생성 완료. (선택적 R2 가용률 후보본 <code>cycle3_submission_avail.csv</code> 병행 보존)
</div>

<h2>4. Track 2 천장 진단 및 Cycle 4 제언</h2>
<p>Cycle 1(<code>0.6560</code>) → Cycle 2(<code>0.6667, +0.0107</code>) → Cycle 3(<code>0.6713, +0.0046</code>)으로 제공 데이터 내부에서의 구조적 개선은 뚜렷한 수확 체감 구간에 진입하였다. <code>C3-D1</code>이 입증한 잔여 오차의 71.1%(LDAPS·GFS 동시 오차)를 추가로 돌파하려면, Cycle 4에서는 (1) <b>Track 1 외부 기상 데이터(ECMWF IFS 과거 D-1 예보 + 기상청 ASOS 태백/대관령 D-1 12시 관측 앵커, D003/D004 준수)</b> 도입으로 기상 정보량 자체를 확장하거나, (2) <b>제공 데이터 극한 추가 실험</b>으로서 24h PatchTST/Transformer 시퀀스 모델 + Stage-1 자체의 24h BiGRU 풍속 시퀀스 예측(현재 Stage-1은 표 기반)을 검토할 수 있다.</p>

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
    r = subprocess.run([
        chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
        "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.as_uri(),
    ], capture_output=True, text=True)
    assert r.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 10_000, f"PDF failed: {r.stderr}"
    print(f"[report] Rendered PDF ({pdf_path.stat().st_size / 1024:.1f} KB) -> {pdf_path}")


if __name__ == "__main__":
    for tmp_f in ("_smoke_cycle3_submission.csv", "_smoke_cycle3_report.md"):
        p = SUB_DIR / tmp_f
        if p.exists():
            p.unlink()
    build_figures()
    build_html_and_pdf()
