# Cycle 2 Archive (`runs/cycle2/`) — FINAL (2026-12-06)

BARAM 2026 풍력발전량 예측 2차 심층 분석(Cycle 2: `C2-D1/D2/D3`, `E017 ~ E021`)의 모든 최종 산출물이 Cycle 1(`runs/cycle1/`)과 완전 대칭 구조로 정리되어 있습니다.

## 핵심 성과 (`E021_super_pure_2023fit`, 2023 CV 단독 선택 → 2024 블라인드 검증)
- **조합**: `0.50 × E019_smooth_ficr + 0.25 × E018_qpp_q9 + 0.25 × E020_resnet_sficr` (`alpha = 0.0`)
- **Gate A (2024 Holdout Blind)**: Clean **`0.6667`** (vs Cycle 1 `E016` **`+0.0107`**, FICR **`0.4528`**) | Full **`0.6509`**
  - 그룹별 A-Clean: `G1 0.6853 / G2 0.6837 / G3 0.6311`
- **Gate B (2023–2024 Purged 12-Fold CV)**: Clean **`0.6589`** (vs Cycle 1 `E016` **`+0.0068`**, FICR **`0.4434`**) | Full **`0.6439`**
  - 그룹별 B-Clean: `G1 0.6691 / G2 0.6775 / G3 0.6301`

## 디렉터리 구조
- `reports/`:
  - `cycle2_design_spec.md` — Cycle 2 정밀 설계서
  - `cycle2_diagnostics_report.md` — `C2-D1/D2/D3` 선행 진단 리포트
  - `cycle2_e017_summary.md` — `E017a/b/c` 피처 Ablation 요약
  - `BARAM2026_Cycle2_Technical_Report.html` / `.pdf` — Cycle 2 학술 기술 보고서 (1.3 MB)
- `figures/`: 300 DPI PNG 4종 (`fig_c2_01_progression.png` ~ `fig_c2_04_2025_comparison.png`)
- `metrics/`: `cycle2_diagnostics.json`, `cycle2_experiments.json`, `cycle2_ensemble.json`, `cycle2_predict_run.json`, `f5_f8_cache.parquet`
- `oofs/`: `E017a/b/c`, `E018_qpp_q9`, `E019_smooth_ficr*`, `E020_resnet_sficr`, `E021_super` Gate A/B OOF Parquet (18개)
- `submission/`:
  - `cycle2_submission.csv` — **2차 최종 제출본** (8,760행, 6/6 자동 검증 PASS)
  - `cycle2_submission_avail.csv` — 선택적 R2(`C2-D1` `unison_wtg01` 12월 정지 이월) 1월 G3×0.80 비교 후보본
  - `cycle2_test_pred_components.parquet` — 3개 모델 성분별 2025 예측치
  - `cycle2_submission_report.md` — 6항목 검증 및 Cycle 1 대비 월별/그룹별 비교 리포트
