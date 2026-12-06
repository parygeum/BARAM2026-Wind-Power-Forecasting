# BARAM 2026 — Cycle 3 정밀 분석 설계서 (`cycle3_design_spec.md`, Track 2: 제공 데이터 극한 고도화)

> **작성일**: 2026-12-06 · **트랙**: Track 2 (제공 데이터 100% 내부 고도화, 외부 API 미사용)
> **기준선 (Baseline)**: Cycle 2 최종 `E021_super_pure_2023fit` (`0.50·E019 + 0.25·E018 + 0.25·E020`)
>   - **Gate A Clean (2024 블라인드)**: **`0.6667`** (Full `0.6509`, FICR `0.4528`, `G1 0.6853 / G2 0.6837 / G3 0.6311`)
>   - **Gate B Clean (12-Fold CV)**: **`0.6589`** (Full `0.6439`, FICR `0.4434`, `G1 0.6691 / G2 0.6775 / G3 0.6301`)
> **불변 규칙**: D001–D037 전부 유지 (SCADA 입력 금지·Strict Nested OOF, 이중 게이트, 단일 가설 D009, Workflow Map+사전 검증+CUDA 우선 D030, 모든 산출물은 `runs/cycle3/`에만 저장).

---

## 1. 선행 진단(`C3-D1 ~ C3-D4`)이 밝혀낸 `E021`의 4대 구조적 결함

`src/cycle3_diagnostics.py` 실행 결과(`runs/cycle3/reports/cycle3_diagnostics_report.md`), 제공 데이터 내부에서 아직 회수되지 않은 4개의 대형 결함/여지가 정량 확인되었다.

| 진단 ID | 실측 발견 내용 (`E021` 기준) | 핵심 원인 | Cycle 3 직접 해법 |
|---|---|---|---|
| **C3-D1** | **전체 NMAE의 `71.1%`가 1단계 풍속 오차** (`E021 0.6667` vs Oracle 실측풍속 PC 상한 **`0.9068`**, G3는 `73.1%`) | 현재 1단계 허브 풍속 모델이 **1-seed L2 LightGBM 단일 모델**이며 F5 공간장·24h 궤적·다계열 앙상블이 전혀 없음 | **`E022`**: 1단계 허브 풍속 다계열 고도화 (F5+F7 + LGB/XGB_CUDA/CatBoost + 조건부 분산 `sigma_hat`) |
| **C3-D2** | **고오차일(`MAE≥15%C`)의 `65.9%`(85/129일)가 `±1~3h` 위상(타이밍) 오차**, 비영 시프트가 더 나은 날 `80.4%` (`-16.49%` MAE 감소 여지) | 현 모델이 전부 `t±1h`만 보는 표(Tabular) 모델이라 하루 24시간 전선 통과 궤적 전체를 보지 못함 | **`E023`**: **F7 24h 전체 궤적 피처** + **24h 시퀀스 공동 신경망 (1D-CNN + BiGRU + 3-Group Joint Smooth-FICR)** |
| **C3-D3** | **`y_pred` 기준 중·고출력 구간에 체계적 과대예측 편향**: `Q3` 중앙잔차 `-5.14%C`, **`Q4` 평균잔차 `-8.54%C` / 중앙잔차 `-6.20%C`**(6% FICR 경계 직외부!), 근접이탈 58~61%가 과대예측 | ① D028 `y≥0.1C` 절단 학습이 동일 예보 `X`의 하방 실현을 잘라내는 선택 편향 유발 + ② Smooth-FICR의 `y_true` 가중이 상방 편향을 증폭 | **`E024`**: **D028 절단 해제/완화 + Smooth-FICR 실측가중 하방 편향 보정** (평가 임계 미만 행에 `w_FICR=0, w_NMAE>0` 부여하여 선택 편향 원천 제거!) |
| **C3-D4** | 미활용 제공 신호 중 **24h 궤적 피처(`sig_day_ws_range` `+0.1188`, `sig_day_ws_std` `+0.1159`, `sig_ws_minus_daymean` `+0.0823`, `sig_ws_ramp_6h` `+0.0728`)**와 `gust_ratio`, `midnight_jump`, `ldaps_vort`가 `E021` 잔차와 유의 상관 | `F6`가 `t±1h`에만 국한되어 있고, 자정 발행본 경계 점프(`lead 12h − prev 35h`)와 전 격자 와도/발산이 누락 | **`E022`~`E025`** 전 모델에 **F5(채택) + F7(24h 궤적 · 자정점프 · 돌풍비 · 와도/발산)** 통합 |

---

## 2. Cycle 3 실험 설계 (`E022 ~ E026`, 단일 가설·누적 검증)

### `E022` — F7 24h 궤적·자정점프 피처 & Stage-1 허브 풍속 다계열 고도화 (`src/cycle3_stage1_features.py`)
- **가설**: NMAE의 71.1%를 차지하는 1단계 허브 풍속(`v_hat`)에 F5 공간장 + F7(24h 전구간 궤적: `day_ws_mean/std/max/min/range`, `ws_minus_daymean`, `t±2h/±3h/±6h` 풍속·기압·풍향 차분, `midnight_jump`, `gust_ratio`, 16격자 와도·발산)을 투입하고, 1단계 모델을 **LGB(L1+L2) + XGBoost CUDA(RTX 5060)** 다계열 Nested 6-Fold OOF로 업그레이드하며, 모델 간 불일치 + 24h 변동성(`day_ws_std`)으로 `sigma_hat`을 정밀화하면 `base_kwh` 정확도와 최종 Score가 모두 상승한다.
- **Ablation (D009)**:
  - `E022a`: `E019_smooth_ficr` 위에 **F5 + F7 피처만** 추가 (Stage-1 기존 유지) → 순수 F7 기여 측정.
  - `E022b`: `E022a` + **고도화 Stage-1 다계열 Nested OOF 풍속(`LGB + XGB_CUDA`, L1/L2 혼합)** → 순수 Stage-1 업그레이드 기여 측정.
- **누수 가드**: F7은 동일 `issue_dtm` 내 24시간 및 이전 발행본(`issue_dtm <= 현재`)만 사용(발행시각 assert). Stage-1 다계열 OOF는 엄격히 외부 train fold 내부 6-fold purged(±48h)로만 생성(D022).

### `E023` — D028 절단 선택 편향 해소: Full-Support Smooth-FICR (`src/cycle3_unbiased_sficr.py`)
- **가설 (`C3-D3` 직결)**: Cycle 2 `E019`가 `Q3–Q4`에서 `-5.1%C ~ -6.2%C` 과대예측된 핵심 원인은 `y >= 0.10*C` 절단 학습(D028)으로 인해 "바람이 셀 것으로 예보됐으나 실제 저출력인 하방 꼬리"가 학습에서 누락됐기 때문이다. **전체 정상 학습 행(D024/D025 정지만 제외, `y < 0.10*C` 행 유지)**을 학습에 포함하되, Smooth-FICR 손실에서 `y >= 0.10*C` 행에는 공식 `wN + wF`를, `y < 0.10*C` 행에는 작은 하방 앵커 가중치(`alpha_low * wN`, `wF = 0`, `alpha_low ∈ {0.1, 0.25, 0.5}`)를 부여하면 `Q3–Q4` 과대예측 편향이 해소되고 `<= 6%` FICR 적중률이 급상승한다.
- **검증**: `E023_fullsupport_sficr` (단일 변경: D028 hard truncation → soft-weighted full support) + `C3-D3` 잔차 편향 감소 확인.

### `E024` — Smooth-FICR 다계열 확장 (RTX 5060 CUDA XGBoost Smooth-FICR + CatBoost + F5/F7 CQR Quantile) (`src/cycle3_multifamily.py`)
- **가설**: Cycle 2의 최강 목적함수(Smooth-FICR)를 LightGBM 외 **RTX 5060 CUDA XGBoost 커스텀 목적함수(Gauss-Newton 헤시안, 온도 어닐링)**로 이식하고, `E018` CQR 분위수 PP에도 채택된 F5+F7 및 고도화 Stage-1을 통합하면 단일 성능과 앙상블 다양성이 동시 상승한다.
- **실험 키**:
  - `E024_xgb_cuda_sficr`: RTX 5060 CUDA XGBoost + Smooth-FICR 커스텀 목적함수 + F5/F7 + 고도화 Stage-1.
  - `E024_qpp_f57`: 9-분위수(또는 13-분위수) CQR + 샘플별 기대 Score 최대화 + F5/F7 + 고도화 Stage-1.

### `E025` — 24시간 시퀀스 공동 신경망 (`1D-CNN + BiGRU + 3-Group Joint Smooth-FICR`) (`src/cycle3_seq_neural.py`)
- **가설 (`C3-D2` 직결)**: 하루 24시간(`lead 12..35h`) × 3개 그룹의 시계열 예보 및 `base_kwh`를 `(B, 24, D)` 시퀀스로 입력받는 **1D-Dilated-CNN + BiGRU** 모델은 전선 통과 타이밍 오차(`±1~3h`, 고오차일의 65.9%)와 3개 그룹 동시 상관(`r=0.80`)을 직접 학습하여 표 기반 ResNet(`E020`)보다 높은 성능과 강력한 비트리 다양성을 제공한다.
- **설계**:
  - 입력: `(N_days, 24, D_features)` (F1–F7 + `base_kwh` + 3그룹 공용/개별 채널), train-fold QuantileTransformer + D015 운량 0–1 통일.
  - 아키텍처: Multi-scale 1D Conv (kernel 3, 5, 7) → 2-layer BiGRU (hidden 128) → Residual Linear Head → `(B, 24, 3)` 용량 정규화 잔차 출력.
  - 손실: Direct Smooth-FICR (PyTorch autograd, 온도 어닐링) + 내부 마지막 2개월(±48h purge) 에폭 선택.

### `E026` — Cycle 1+2+3 무누수 Super-Ensemble + 예측구간 조건부 캘리브레이션 → 3차 제출 (`src/cycle3_ensemble.py`, `src/cycle3_train_predict.py`)
- **가설**: `E022 ~ E025`의 채택 모델들을 Cycle 2 우승 성분들과 2023 CV 단독으로 결합하고, **폴드 내부 OOF 기반 단조/구간별 편향 캘리브레이션(`C3-D3` 기반 미세 보정, 2023 CV에서만 적합)**을 선택적으로 검증하면 `E021` (`0.6667 / 0.6589`)을 양 게이트에서 돌파한다.
- **채택 게이트**: 2024 블라인드 **Gate A Clean > `0.6667`** AND **Gate B Clean > `0.6589`** (목표 **`0.672 ~ 0.680+`**).
- **최종 산출**: `runs/cycle3/submission/cycle3_submission.csv` (6/6 자동 검증) + 3차 300 DPI 시각화 + 학술 PDF 보고서 (`runs/cycle3/reports/BARAM2026_Cycle3_Technical_Report.pdf`).

---

## 3. 실행 순서 및 산출물 구조 (`runs/cycle3/`)

```text
C:\WIndAi\runs\cycle3\
├── README.md
├── reports\     # cycle3_design_spec.md, cycle3_diagnostics_report.md, BARAM2026_Cycle3_Technical_Report.{html,pdf}
├── figures\     # fig_c3_01..04 (300 DPI)
├── metrics\     # cycle3_diagnostics.json, cycle3_experiments.json, cycle3_ensemble.json, cycle3_predict_run.json
├── oofs\        # oof_E022* ~ oof_E026*_{holdout,cv}.parquet
└── submission\  # cycle3_submission.csv, cycle3_test_pred_components.parquet, cycle3_submission_report.md
```

| 순서 | 모듈 | 핵심 목표 | 예상 소요 |
|---:|---|---|---|
| 1 | `src/cycle3_diagnostics.py` (`C3-D1~D4`) | 오차 귀인 & 신호 스크리닝 | **완료 (1.6s)** |
| 2 | `src/cycle3_stage1_features.py` (`E022a`, `E022b`) | F7 24h 궤적 + Stage-1 다계열 풍속 업그레이드 | ~25분 |
| 3 | `src/cycle3_unbiased_sficr.py` (`E023`) | D028 선택 편향 해소 Full-Support Smooth-FICR | ~15분 |
| 4 | `src/cycle3_multifamily.py` (`E024_xgb_cuda_sficr`, `E024_qpp_f57`) | CUDA XGB Smooth-FICR + F5/F7 CQR 분위수 | ~30분 |
| 5 | `src/cycle3_seq_neural.py` (`E025_seq_bigru`) | 24h 1D-CNN + BiGRU 3-그룹 공동 시퀀스 NN | ~15분 |
| 6 | `src/cycle3_ensemble.py` + `src/cycle3_train_predict.py` (`E026`) | 2023 단독 선택 → 2024 블라인드 + 2025 제출 + 보고서 | ~15분 |
