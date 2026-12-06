# Cycle 3 Archive (`runs/cycle3/`) — Track 2 FINAL (2026-12-06)

BARAM 2026 풍력발전량 예측 3차 심층 분석(Cycle 3 Track 2: 제공 데이터 내부 극한 고도화, `C3-D1~D4`, `E022 ~ E026`)의 모든 최종 산출물이 `runs/cycle1/`, `runs/cycle2/`와 완전 대칭 구조로 정리되어 있습니다.

## 핵심 성과 (`E026_4family_exact_2023fit`, 2023 CV 전역 심플렉스 선택 → 2024 블라인드 검증)
- **조합 (4대 직교 계열)**: `0.40 × E024_xgb_cuda_c3 + 0.35 × E025_seq_bigru + 0.20 × c2_E018_qpp_q9 + 0.05 × E023_fullsupport_sficr`
- **Gate A (2024 Holdout Blind)**: Clean **`0.6713`** (vs C2 `E021` **`+0.0046`**, vs C1 `E016` **`+0.0153`**, **FICR `0.4612`**) | Full **`0.6557`**
  - 그룹별 A-Clean: `G1 0.6882 / G2 0.6896 / G3 0.6361`
- **Gate B (2023–2024 Purged 12-Fold CV)**: Clean **`0.6617`** (vs C2 `E021` **`+0.0028`**, **FICR `0.4481`**) | Full **`0.6470`**
  - 그룹별 B-Clean: `G1 0.6709 / G2 0.6837 / G3 0.6304`

## 디렉터리 구조
- `reports/`:
  - `cycle3_diagnostics_report.md` — `C3-D1 ~ C3-D4` 오차 귀인(71.1% 풍속)·위상(65.9%)·편향(Q3-Q4)·신호 진단
  - `cycle3_design_spec.md` — Cycle 3 Track 2 설계서 (`E022 ~ E026`)
  - `BARAM2026_Cycle3_Technical_Report.html` / `.pdf` — Cycle 3 학술 기술 보고서 (1.2 MB)
- `figures/`: 300 DPI PNG 4종 (`fig_c3_01_progression.png` ~ `fig_c3_04_2025_profile.png`)
- `metrics/`: `cycle3_diagnostics.json`, `cycle3_experiments.json`, `cycle3_ensemble.json`, `cycle3_predict_run.json`, `f7_spatial_cache.parquet`
- `oofs/`: `E022a/b`, `E023_fullsupport_sficr`, `E024_xgb_cuda*`, `E025_seq_bigru*`, `E026_super` Gate A/B OOF Parquet (16개)
- `submission/`:
  - `cycle3_submission.csv` — **3차 최종 제출본** (8,760행, 6/6 자동 검증 PASS)
  - `cycle3_submission_avail.csv` — 선택적 R2(`unison_wtg01` 12월 정지 이월) 1월 G3×0.80 비교 후보본
  - `cycle3_test_pred_components.parquet` — 4-계열 성분별 2025 예측치
  - `cycle3_submission_report.md` — 6항목 검증 및 Cycle 2/Cycle 1 대비 월별·그룹별 비교 리포트
