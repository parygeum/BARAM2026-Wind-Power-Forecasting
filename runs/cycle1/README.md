# Cycle 1 Archive (1차 분석 완결 결과물)

- **기간 / 범위**: Stage 0 ~ Stage 5 (`E000 ~ E016`, `FINAL`, 결정 `D001 ~ D033`)
- **최종 성과**: Gate A Clean **`0.6560`** (Full `0.6447`, vs `E002` `+0.0677`) / Gate B Clean **`0.6521`** (Full `0.6389`) / FICR `0.2905 → 0.4343`
- **최종 조합**: `0.80 × LightGBM E014(E-res + F3/F4/F6) + 0.15 × XGBoost CUDA E015 + 0.05 × LightGBM C→A E011 + 0.50 × Bayes FICR Shift`

## 폴더 구조
- `reports/` : 최종 학술 기술 보고서(`BARAM2026_Technical_Report.pdf/.html`), 시각화 대시보드(`BARAM2026_Project_Overview.html`), 단계별 EDA·전처리·Opus 전략·제출 검증 리포트
- `figures/` : 300-DPI 실측 Figure 4종 (`fig1_progression.png` ~ `fig4_submission_monthly.png`)
- `metrics/` : Stage 1~5 전체 실험 JSON (`stage1_baselines.json` ~ `stage5_ensemble.json`, `final_predict_run.json`, `grid_mapping.json`)
- `oofs/` : 모든 실험의 Gate A / Gate B OOF 예측 파켓 (`oof_*.parquet`)
- `submission/` : 2025년 최종 제출 파일 (`final_submission.csv`, 8,760행 6/6 검증 PASS) 및 모델별 테스트 성분 예측
