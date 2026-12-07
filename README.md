# BARAM 2026 풍력발전량 예측 프로젝트 (태백 가덕산 3개 발전단지)

> **“오차의 꼬리를 따라간 5번의 여정”** — 외부 데이터 없이 대회 제공 데이터(LDAPS·GFS·SCADA·KPX)만으로 5개 사이클을 완주하며 **2024 블라인드 0.6775 / 2년 교차검증 0.6682 / 정산 비율(FICR) 0.4736**을 달성한 풍력발전량 예측 프로젝트입니다.

---

## 1. 최종 핵심 성과 요약

| 사이클 | 핵심 돌파구 | Gate A (2024 블라인드) | Gate B (2년 교차검증 ±48h Purge) | 정산 비율 (FICR) |
|---|---|---:|---:|---:|
| **기준선** | 기본 모델 | 0.5770 | — | 0.2905 |
| **Cycle 1** | 부분 정지 분리 · LDAPS 공기밀도 · 물리 발전곡선 + 잔차 학습 | 0.6560 | 0.6521 | 0.4343 |
| **Cycle 2** | 6%/8% 맞춤형 시그모이드 손실(어닐링) · 주변 16격자 바람장 · CQR 보정 | 0.6667 | 0.6589 | 0.4528 |
| **Cycle 3** | 24시간 시퀀스 신경망(`1D-CNN + BiGRU`) · 저출력 소프트 앵커 | 0.6713 | 0.6617 | 0.4612 |
| **Cycle 4** | 0-트리 종단간 물리 신경망(`PhysE2ESeqNet`) · CatBoost 대칭 트리 | 0.6716 | 0.6669 | 0.4620 |
| **Cycle 5 (최종)** | **백두대간 능선 양측 32변수 + 117m 허브 풍속 분포 + 4대 계열 19Q 확률 분포 의사결정 레이어** | **0.6775** | **0.6682** | **0.4736** |

- **2025년 최종 예측 제출**: [`runs/cycle5/submission/cycle5_submission.csv`](./runs/cycle5/submission/cycle5_submission.csv) (8,760시간, 6/6 자동 검증 PASS)
- **단위 · 무누수 테스트**: `pytest tests/` **11/11 PASS**

---

## 2. 발표 자료 및 기술 보고서 바로가기

- **최종 발표 슬라이드 (PDF · 30장, 본편 22장 + Appendix 8장)**: [`docs/BARAM2026_Story_Presentation.pdf`](./docs/BARAM2026_Story_Presentation.pdf)
- **인터랙티브 발표 슬라이드 (HTML · 브라우저 시연용)**: [`docs/BARAM2026_Story_Presentation.html`](./docs/BARAM2026_Story_Presentation.html)
- **발표 대본 & Appendix Q&A 마스터 가이드 (PDF · 16p)**: [`docs/BARAM2026_Presentation_Script.pdf`](./docs/BARAM2026_Presentation_Script.pdf)
- **최종 Cycle 5 기술 보고서 (PDF)**: [`runs/cycle5/reports/BARAM2026_Cycle5_Technical_Report.pdf`](./runs/cycle5/reports/BARAM2026_Cycle5_Technical_Report.pdf)
- **프로젝트 마스터 로그**: [`PROJECT_MASTER.md`](./PROJECT_MASTER.md) · [`logs/experiment_log.md`](./logs/experiment_log.md) · [`logs/decision_log.md`](./logs/decision_log.md)

---

## 3. 소스 코드 구성 (`src/` 41개 · `tests/` 3개)

| 작업 단계 | 포함 모듈 | 주요 역할 |
|---|---|---|
| **00. 공통 인프라·전처리·검증** | `src/config.py`, `metrics.py`, `preprocess.py`, `features.py`, `validate.py`, `smooth_ficr.py` | 시간 정렬, LDAPS 공기밀도, 정지 플래그, 이중 게이트(±48h Purge), 어닐링 손실 |
| **01. Cycle 1 (기준선·물리잔차)** | `src/stage2_eda.py`, `stage2~4_experiments.py`, `stage5_ensemble.py`, `train_predict.py` | EDA, 물리 발전곡선 뼈대 + 잔차 학습 |
| **02. Cycle 2 (맞춤형손실·CQR)** | `src/cycle2_features.py`, `cycle2_diagnostics.py`, `cycle2_neural.py`, `cycle2_quantile_pp.py`, `cycle2_ensemble.py`, `cycle2_train_predict.py` | 16격자 바람장, TabularResNet/MLP, 등각 분위수 보정(CQR) |
| **03. Cycle 3 (24h 시퀀스 NN)** | `src/cycle3_diagnostics.py`, `cycle3_stage1_features.py`, `cycle3_seq_neural.py`, `cycle3_multifamily.py`, `cycle3_ensemble.py`, `cycle3_train_predict.py` | 잔여 오차 해부(71.1% 풍속·65.9% 시간밀림), `1D-CNN+BiGRU` |
| **04. Cycle 4 (0-트리·대칭트리)** | `src/cycle4_phys_e2e.py`, `cycle4_transformer.py`, `cycle4_cqr_cat.py`, `cycle4_ensemble.py`, `cycle4_train_predict.py` | 0-트리 종단간 물리 신경망, CatBoost 대칭 트리 |
| **05. Cycle 5 (최종 돌파)** | `src/cycle5_ridge_mos.py`, `cycle5_dist_trees.py`, `cycle5_dist_neural.py`, `cycle5_decision_layer.py`, `cycle5_train_predict.py` | 백두대간 능선 양측 32변수, 4대 계열 19Q, 확률 분포 의사결정 레이어 |
| **06. 보고서·시각화** | `src/build_report_figures.py`, `build_cycle2~5_report.py` | 사이클별 그래프 및 기술 보고서 자동 생성 |
| **07. 단위·무누수 검증 테스트** | `tests/` (3개 파일) | 공식 지표·전처리·누수 방지 자동 테스트 (`pytest`) |

> **원데이터·정제데이터 참고**: 대회 원본 CSV(`train/`·`test/`, 약 325 MB)와 대용량 정제 Parquet/CSV는 GitHub 단일 파일 100 MB 제한으로 저장소에서 제외되었으며, 원데이터 배치 후 `python -m src.preprocess`로 100% 동일하게 재현됩니다.

---

## 4. 개발·검증 작업환경 스펙 및 재현 실행

- **OS / Hardware**: `Windows 11 (10.0.26300)` · `AMD Ryzen 7 250 (16 logical cores)` · `31.3 GB RAM`
- **Python / 핵심 라이브러리**: `Python 3.14.3` · `torch 2.12.0` · `lightgbm 4.7.0` · `xgboost 3.4.1` · `catboost 1.2.10` · `numpy 2.4.2` · `pandas 3.0.1` · `scikit-learn 1.8.0` · `pyarrow 25.0.0` · `pytest 9.1.1` (상세 목록: [`requirements.txt`](./requirements.txt))

```powershell
# 1) 가상환경 구성 및 패키지 설치
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2) 단위·무누수 검증 테스트
pytest tests/

# 3) 전처리 및 최종 Cycle 5 파이프라인 실행
python -m src.preprocess
python -m src.cycle5_ridge_mos
python -m src.cycle5_dist_trees
python -m src.cycle5_dist_neural
python -m src.cycle5_decision_layer
python -m src.cycle5_train_predict
```
