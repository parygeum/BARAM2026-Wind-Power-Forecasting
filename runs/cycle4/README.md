# Cycle 4 Archive (`runs/cycle4/`) — Extreme Provided-Data Multi-Paradigm FINAL (2026-12-07)

외부 데이터 없이 제공 데이터 내부에서 탐색 가능한 모델링 스펙트럼의 극한(`E027 ~ E031`)과 전체 프로젝트(Cycle 0 ~ Cycle 4, `E000 ~ E031`) 종합 회고 보고서를 정리한 아카이브입니다.

## 핵심 성과 (`E031_5family_exact_2023fit`, 2023 CV 전역 심플렉스 선택 → 2024 블라인드 검증)
- **조합 (초이종 3-패러다임)**: `0.50 × E030_cat_mq9_cqr` (CatBoost 대칭 트리 9-분위수 동시 추정 + CQR 베이즈 PP) + `0.45 × E028_end2end_phys_nn` (0-트리 미분가능 Gauss-Hermite 물리 결합 End-to-End 24h NN) + `0.05 × c3_E024_xgb_cuda_c3` (RTX 5060 CUDA XGBoost Smooth-FICR)
- **Gate A (2024 Holdout Blind)**: Clean **`0.6716`** (FICR **`0.4626`**, `G1 0.6916 / G2 0.6847 / G3 0.6385` [G3 FICR **`0.4004`** 돌파!]) | Full `0.6536`
- **Gate B (2023–2024 Purged 12-Fold CV)**: Clean **`0.6669`** (vs C3 `E026` **`+0.0052`**, **FICR `0.4588`**, `G1 0.6760 / G2 0.6857 / G3 0.6390`) | Full **`0.6504`** (`0.650` 돌파!)
- *(참고: 2023 CV `0.0001` 차이인 4-계열 `E031_all_diverse`는 Gate A Clean `0.6734` / Gate B Clean `0.6668` 도달; 무누수 원칙 D044에 따라 2023 최고점 `E031_5family_exact` 공식 채택)*

## 디렉터리 구조
- `reports/`:
  - `cycle4_design_spec.md` — Cycle 4 다중 패러다임 설계서
  - `BARAM2026_Cycle4_Technical_Report.html` / `.pdf` — Cycle 4 기술 보고서 (959 KB)
  - **`BARAM2026_Grand_Retrospective_Report.html` / `.pdf`** — **전체 분석(Cycle 0~4, E000~E031) 종합 회고 학술 보고서 (1.2 MB)**
- `figures/`: 300 DPI PNG 5종 (`fig_c4_01_grand_trajectory.png` ~ `fig_c4_05_2025_all_cycles.png`)
- `metrics/`: `cycle4_experiments.json`, `cycle4_ensemble.json`, `cycle4_predict_run.json`
- `oofs/`: `E027_seq_transformer`, `E028_end2end_phys_nn`, `E030_cat_mq9_cqr`, `E031_grand` Gate A/B OOF Parquet (8개)
- `submission/`:
  - `cycle4_submission.csv` — **4차 최종 제출본** (8,760행, 6/6 자동 검증 PASS)
  - `cycle4_submission_avail.csv` — 선택적 R2(`unison_wtg01` 12월 정지 이월) 1월 G3×0.80 후보본
  - `cycle4_test_pred_components.parquet` — 성분별 2025 예측치
  - `cycle4_submission_report.md` — 6항목 검증 및 Cycle 1–4 비교 리포트
