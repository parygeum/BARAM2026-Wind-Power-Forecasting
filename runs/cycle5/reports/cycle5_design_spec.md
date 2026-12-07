# BARAM 2026 — Cycle 5 정밀 분석 설계서 (`cycle5_design_spec.md`: 1등 인사이트 × Cycle 1–4 융합)

> **작성일**: 2026-12-07 · **트랙**: 제공 데이터 극한 완성 (외부 데이터 0)
> **기준선**: Cycle 4 최종 `E031_5family_exact_2023fit` (Gate A Clean **`0.6716`**, Gate B Clean **`0.6669`**, FICR **`0.4626 / 0.4588`**)

---

## 1. 대회 1등 인사이트 vs 우리 Cycle 1–4 정밀 절충 분석

| 1등 핵심 인사이트 | 우리 Cycle 1–4 기구현 | **발견된 구조적 공백 (Cycle 5 발상의 전환점)** |
|---|---|---|
| **① 능선 양측 NWP 공간정보** | `F5`(상류풍·지균풍·PCA·IDW), `F7`(와도·발산) | GFS 9격자가 **영서 내륙(`1,4,7`: ~93.8kPa) vs 태백 능선(`2,5,8`: 93.5kPa) vs 영동 동해안(`3,6,9`: 102.7kPa 해수면!)**으로 백두대간 능선 양측을 가로지르고, LDAPS 16격자도 **서사면(`4,9`) vs 능선 마루(`1,5,6,11`, 993–1001m) vs 동사면(`3,7,8,13`, 869–934m)**을 형성하는데, 이를 **명시적 능선 교차 대비(`W−E` 기압차·푄 온도/습도차·풍속차)**로 추출하지 않음! 사전 감사(`C5-D1`) 결과 `gfs_ws100_W_minus_E`(`r=-0.1009`), `gfs_rh2_W_minus_E`(`+0.0899`), `gfs_prmsl_W_minus_E`(`+0.0896`), `gfs_t2_E_minus_W`(`+0.0802`)가 이미 최적화된 `E031` 잔차와 **0.08~0.10의 대형 잔여 상관** 보유 확인! |
| **② 117m SCADA 허브 풍속 MOS 보정** | `E012` / `E022b` 스칼라 풍속 MOS (`v_hat`) | 스칼라 풍속만 보정하고 **허브 풍향 벡터 `(u_hub, v_hub)` MOS**와 **허브 풍속 확률분포 `(v_q10, v_q50, v_q90)`**는 미구현 → 능선 채널링 풍향 편향 및 비대칭 풍속 불확실성 누락 |
| **③ 이종 모델들의 '예측분포' 결합** | `E021`/`E026`/`E031`에서 각 모델의 **점추정치**를 사후 가중 평균 | 비볼록 절벽 지표(FICR 6%/8%)에서는 **점추정의 평균 ≠ 혼합분포의 베이즈 최적점**! 모델 간 불일치(epistemic spread) + 모델 내부 불확실성(aleatoric quantile spread)을 **분포 차원에서 먼저 결합(`F_mix = Σ w_m F_m`)**해야 함 |
| **④ 기대 평가점수 최대화 최종 의사결정 Layer** | `E018`/`E030` 개별 모델 내부에서만 따로 적용 | 모든 이종 계열(CUDA XGB 19Q + CatBoost Oblivious 19Q + 24h 미분물리 End-to-End 19Q NN + Full-Support LGB)의 **보정된 예측분포를 하나로 혼합한 뒤, 맨 마지막에 단 한 번 기대 평가점수 최대화 의사결정 Layer**를 통과시키는 일관된 end-to-end 구조로 재설계 |

---

## 2. Cycle 5 파이프라인 (`E032 ~ E036`, `runs/cycle5/`)

1. **`E032_ridge_mos_lgb`** (`src/cycle5_ridge_mos.py`):
   - **F9 능선 양측 교차 물리 피처** (GFS 영서/능선/영동 + LDAPS 서사면/마루/동사면 + 풍상/풍하 정렬 + 양간지풍 푄 지수, `runs/cycle5/metrics/f9_ridge_cache.parquet` 무누수 캐시).
   - **MOS-v3 벡터·확률 허브 풍속 보정** (Strict Nested 6-Fold Purged OOF): 스칼라 `v_hat_mos` + 벡터 `(u_hat_mos, v_hat_mos)` → `mos_wd_sin/cos/shift` + RTX 5060 CUDA XGB 3-분위수 `(v_q10, v_q50, v_q90, v_iqr)` → 비대칭 풍속 불확실성 반영 `base_kwh`.
2. **`E033_xgb_cuda_q19` & `E033_cat_obliv_q19`** (`src/cycle5_dist_trees.py`):
   - **RTX 5060 CUDA XGBoost 3.4 단일 모델 19-분위수(`reg:quantileerror`, `0.05..0.95`)** + **CatBoost 대칭트리 단일 모델 19-분위수(`MultiQuantile`)** — 모두 F5+F7+F9+MOS-v3 기반.
   - 각 폴드의 **전체 19-분위수 예측분포 `(N, 19)`**를 `runs/cycle5/oofs/dist_{key}_{holdout,cv}.parquet`로 직접 저장!
3. **`E034_phys_e2e_q19`** (`src/cycle5_dist_neural.py`):
   - Cycle 4 핵심 직교 축인 **0-트리 미분가능 물리 End-to-End 24h 시퀀스 NN**에 **F9 능선 양측 피처**를 결합하고, 출력 헤드를 **19-분위수 분포 `(B, 24, 3, 19)`**로 확장 (Pinball + 비교차 + SCADA 풍속 보조감독 + 중앙값 Smooth-FICR) → 순수 비트리 신경망 19-분위수 분포 저장!
4. **`E035_mixture_decision_layer`** (`src/cycle5_decision_layer.py`):
   - 모든 이종 계열의 19-분위수 분포(CQR 보정) + 점추정 모델의 이분산 컨포멀 분포를 **분포 차원에서 혼합(`F_mix = Σ w_m F_m`, 온도 스케일링 `τ`)**한 뒤, **최종 기대 평가점수 최대화 의사결정 Layer**를 2023 CV 단독으로 최적화 → 2024 블라인드 Gate A & 12-Fold Gate B 검증!
   - 동일 모델 풀에서 **(a) 점추정 앙상블 vs (b) 분포 혼합 → 기대점수 의사결정 Layer**의 직접 대조표 제공.
5. **`E036_cycle5_final`** (`src/cycle5_train_predict.py` + `src/build_cycle5_report.py`):
   - 2022–2024 전체 재학습 → `runs/cycle5/submission/cycle5_submission.csv` (6/6 PASS) + Cycle 5 PDF 보고서 & 1등 인사이트 절충 성과 최종 정리.
