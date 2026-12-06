# BARAM 2026 — Cycle 4 정밀 분석 설계서 (`cycle4_design_spec.md`, 제공 데이터 극한 다중 패러다임)

> **작성일**: 2026-12-06 · **트랙**: Track 2 극한 연장 (외부 데이터 0, 제공 데이터 내부 아키텍처·목적함수·분포 모델링 전 스펙트럼 탐색)
> **기준선**: Cycle 3 최종 `E026_4family_exact_2023fit` (`0.40·E024_xgb_c3 + 0.35·E025_seq_bigru + 0.20·E018_qpp + 0.05·E023_lgb`)
>   - **Gate A Clean (2024 블라인드)**: **`0.6713`** (Full `0.6557`, FICR **`0.4612`**, `G1 0.6882 / G2 0.6896 / G3 0.6361`)
>   - **Gate B Clean (12-Fold CV)**: **`0.6617`** (Full `0.6470`, FICR **`0.4481`**, `G1 0.6709 / G2 0.6837 / G3 0.6304`)
> **불변 규칙**: D001–D041 전부 유지 (SCADA 입력 금지·Strict Nested OOF, 이중 게이트, 단일 가설 D009, D030 사전 검증, D038 직교 계열 전역 심플렉스·자유 아핀 금지).

---

## 1. Cycle 4 발상 확장 — 4가지 완전히 새로운 모델링 스펙트럼

| 실험 ID | 새로운 패러다임 / 귀납 편향 | 기존 모델 대비 본질적 차별점 | 구현 모듈 |
|---|---|---|---|
| **`E027_seq_transformer`** | **24h Temporal Self-Attention Transformer + 3-Group Joint Head** | `E025`의 국소 컨볼루션·순환(BiGRU)과 달리 **24시간 전 구간 전역 어텐션**으로 하루 전체 전선 이동·일변화·장거리 리드타임 관계를 직접 포착 | `src/cycle4_transformer.py` |
| **`E028_end2end_phys_nn`** | **미분가능 물리 결합 End-to-End 24h 풍속→출력 시퀀스 신경망** | 기존 고정 2단계(`표 기반 Stage-1 → 동결 PC → Stage-2`)의 분리를 깨고, **24h 시퀀스 NN이 허브 풍속 `(v_hat, sigma)`(SCADA 보조 감독, D022)과 미분가능 Gauss-Hermite `E[PC(v)]` + 잔차를 Smooth-FICR로 End-to-End 동시 학습** | `src/cycle4_phys_e2e.py` |
| **`E030_cat_mq19_cqr`** | **대칭 트리(CatBoost Oblivious Trees) 단일 모델 19-분위수 동시 추정 + CQR 베이즈 PP** | 기존 9개 개별 LightGBM 분위수(`E018`) 대신 **CatBoost `MultiQuantile:0.05..0.95` 단일 모델**로 19-분위 전체를 대칭 트리에서 동시 예측 → 분위 교차 억제 + 10배 고속화 + Oblivious Tree 다양성 확보 (F5+F7+S1v2 통합) | `src/cycle4_cqr_cat.py` |
| **`E029_lgb_q9_c3`** | **F5+F7+Stage-1 v2 업그레이드 LightGBM CQR 베이즈 PP** | `E026`에서 20% 비중을 차지했던 `c2_E018_qpp_q9`에 Cycle 3 승리 피처(F5+F7+S1v2) 이식 | `src/cycle4_cqr_cat.py` |
| **`E031_grand_ensemble`** | **5대 직교 계열 전역 심플렉스 Super-Ensemble (2023 CV 단독 선택 → 2024 블라인드)** | XGB CUDA Smooth-FICR · LightGBM Full-Support · 24h 시퀀스 NN(BiGRU/Transformer/E2E Phys) · CatBoost 19Q Oblivious CQR · LGB CQR의 5-계열 결합 | `src/cycle4_ensemble.py`, `src/cycle4_train_predict.py` |

---

## 2. Cycle 4 최종 산출물 (`runs/cycle4/`)
- `runs/cycle4/submission/cycle4_submission.csv` (6/6 자동 검증, `E031` > `E026` 시 신규 최고본 승격; 미달 시 `E026` 대비 정직한 천장 판정 기록)
- `runs/cycle4/reports/BARAM2026_Cycle4_Technical_Report.pdf` — Cycle 4 기술 보고서
- **`runs/cycle4/reports/BARAM2026_Grand_Retrospective_Report.pdf`** — **전체 분석(Cycle 0 ~ Cycle 4, `E000 ~ E031`) 종합 회고 학술 보고서**
