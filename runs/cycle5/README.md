# Cycle 5 Archive (`runs/cycle5/`) — 1st-Place Insight Fusion & Unified Mixture Decision Layer (Completed)

대회 1등 인사이트(**능선 양측 NWP 공간정보 + 117m 허브 높이 SCADA MOS 보정 + 이질 모델 예측분포 혼합 + 기대 평가점수 최대화 최종 의사결정 Layer**)를 Cycle 1–4 성과와 정밀 절충·융합하여 **제공 데이터 전용(외부 데이터 0)**으로 모든 평가지표 역대 최고치를 동시 경신한 아카이브입니다.

## 핵심 성과 요약

| 지표 | Cycle 4 최종 (`E031`) | Cycle 5 최종 (`E035/E036`) | 변화폭 (vs C4) | vs 단순 혼합 중앙값 (`0.6617`) |
|---|---:|---:|---:|---:|
| **Gate A Clean (2024 블라인드)** | `0.6716` | **`0.6775`** | **`+0.0059`** | **`+0.0158`** |
| **Gate A Full (2024 전체)** | `0.6536` | **`0.6548`** | `+0.0012` | `+0.0038` |
| **Gate A Clean FICR** | `0.4626` | **`0.4736`** | **`+0.0110`** | **`+0.0386`** |
| **Gate B Clean (2023–24 12-Fold CV)** | `0.6669` | **`0.6682`** | **`+0.0013`** | **`+0.0154`** |
| **Gate B Full** | `0.6504` | **`0.6514`** | `+0.0010` | `+0.0092` |
| **`kpx_group_3` Gate A Clean** | `0.6385` | **`0.6539`** | **`+0.0154`** | **`+0.0403`** |

## 디렉터리 구조

- `reports/`:
  - `BARAM2026_Cycle5_Technical_Report.pdf` / `.html` — Cycle 5 기술 보고서 (1등 인사이트 절충 매트릭스 + 전 주기 총괄)
  - `cycle5_design_spec.md` — Cycle 5 설계 명세 및 C5-D1 사전 감사 결과
- `figures/`: 300 DPI 출판 품질 시각화 4종 (`fig_c5_01_grand_arc.png` ~ `fig_c5_04_2025_uncertainty_profile.png`)
- `metrics/`: `f9_ridge_cache.parquet`, `cycle5_experiments.json`, `cycle5_decision_layer.json`, `cycle5_ablation.json`, `cycle5_predict_run.json`
- `oofs/`: 4대 직교 모델 OOF(`oof_*_{holdout,cv}.parquet`) 및 네이티브 19-분위수 분포(`dist_*_{holdout,cv}.parquet`) + `oof_E035_mixture_decision_{holdout,cv}.parquet`
- `submission/`:
  - `cycle5_submission.csv` — 2025년 최종 제출본 (`8,760 × 5`, `utf-8-sig`, 6/6 자동 검증 PASS)
  - `cycle5_submission_avail.csv` — 선택적 R2 1월 G3 가용률 민감도 후보본
  - `cycle5_submission_report.md` & `cycle5_test_pred_components.parquet`
