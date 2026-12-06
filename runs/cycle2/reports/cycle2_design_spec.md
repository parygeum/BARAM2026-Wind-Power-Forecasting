# BARAM 2026 — Cycle 2 정밀 분석 설계서 (`cycle2_design_spec.md`)

> **작성**: Code & Analysis Specialist (`claude -p --model opus`) · 2026-12-06
> **채택 권한**: 본 문서는 *설계 제안*이다. 실험 채택·기각(`logs/experiment_log.md`), 의사결정 확정(`logs/decision_log.md`), 커밋은 Main Lead(Antigravity)가 D030 사전 검증 후 수행한다.
> **계승 기준**: AGENTS.md §3 불변 규칙(D001~D033) 전부 유지. 특히 D008/D022(SCADA 입력 금지·Strict Nested OOF), D014(LDAPS 공기밀도), D020(이중 게이트), D024/D025(정지 학습 제외), D028(`y ≥ 0.1C` 절단), D009(단일 가설), D030(Workflow Map + 사전 검증 + CUDA 우선).

---

## 0. 요약 (One-Page)

| 항목 | 내용 |
|---|---|
| **기준선 (Baseline)** | Cycle 1 최종 `E016_bayes_global` = `0.80·E014(LGB) + 0.15·E015(XGB CUDA) + 0.05·E011(C→A)` + `0.50·감쇠 Bayes 시프트` → **Gate A Clean `0.6560` / Gate B Clean `0.6521`** (Full `0.6447` / `0.6389`) |
| **단일 모델 기준선** | `E014_eres_f346` (LGB L1 E-res + F3/F4/F6) → Gate A Clean `0.6496` / Gate B Clean `0.6417` (E017·E019·E020 단일 변경의 비교 기준) |
| **Cycle 2 목표** | Gate A/B Clean 모두 **`0.665 ~ 0.675+`** (특히 FICR `0.434 → 0.46+`) |
| **선행 진단** | `C2-D1` 정지 타임라인(R2), `C2-D2` Adversarial Validation(2022–24 vs 2025), `C2-D3` UNISON `P(stop\|v)` → `src/cycle2_diagnostics.py` |
| **실험** | `E017` 공간장 F5 + 착빙 F8 → `E018` 19-분위수 2단계 베이즈 PP → `E019` Direct Smooth-FICR 손실 → `E020` PyTorch Tabular ResNet/MLP → `E021` Super-Ensemble & 제출 |
| **최종 산출물** | `runs/cycle2/submission/cycle2_submission.csv` (8,760행, 6/6 자동 검증) |

---

## 1. 산출물 디렉터리 (Cycle 1과 완전 대칭)

```text
C:\WIndAi\runs\cycle2\
├── README.md
├── reports\      # cycle2_design_spec.md (본 문서), cycle2_diagnostics_report.md,
│                 # E017~E021 실험 리포트(md), Cycle 2 최종 기술 보고서(HTML/PDF)
├── figures\      # 300 DPI PNG (fig_c2_*.png): 정지 타임라인 히트맵, AV 중요도, P(stop|v),
│                 # 분위수 보정(PIT) 곡선, Smooth-FICR 손실 형상, Super-Ensemble 가중치
├── metrics\      # cycle2_diagnostics.json, cycle2_experiments.json (E017~E020 체크포인트),
│                 # cycle2_ensemble.json (E021), cycle2_predict_run.json
├── oofs\         # oof_{E0xx_key}_{holdout,cv}.parquet  (Gate A / Gate B OOF)
└── submission\   # cycle2_submission.csv, cycle2_test_pred_components.parquet,
                  # cycle2_submission_report.md (6항목 자동 검증 결과)
```

**규칙**
1. Cycle 2 코드는 `artifacts/`의 Cycle 1 캐시(`train_stage3_base.parquet`, `test_long.parquet`, `scada_hourly_wind.parquet`, `outage_flags.parquet`, `grid_mapping.json`, `oof_E0xx_*.parquet`)를 **읽기 전용**으로 재사용하고, 새 산출물은 **오직 `runs/cycle2/` 하위**에만 쓴다.
2. 경로 상수는 신규 모듈 상단에 `CYCLE2_DIR = ROOT_DIR / "runs" / "cycle2"` 및 하위 5개 디렉터리로 정의하며 `src/config.py`는 수정하지 않는다(소유권 분리).
3. 실험 체크포인트 JSON은 Cycle 1과 동일하게 atomic write(`.tmp` → `replace`) + 완료 키 skip(`--force`로 재실행).
4. 제출 CSV는 `utf-8-sig`, 코드 생성 전용, `sample_submission.csv`와 행 수·컬럼·`forecast_id`·`forecast_kst_dtm`·결측 0·범위 `[0, C]` 6항목 검증 통과 필수.

---

## 2. 공통 표기 및 평가 수식

- 그룹 $g \in \{1,2,3\}$, 설비용량 $C_g$ (21,600 / 21,600 / 21,000 kWh), 평가 임계 $\tau_g = 0.1C_g$.
- 평가 대상 집합 $\mathcal{E}_g = \{i : y_i \ge \tau_g\}$, $N_g = |\mathcal{E}_g|$, $S_g = \sum_{i\in\mathcal{E}_g} y_i$.
- 정규화 오차 $e_i = (\hat y_i - y_i)/C_g$, 절대 오차율 $a_i = |e_i|$.
- 단가 $\pi(a) = 4\cdot\mathbb{1}[a\le0.06] + 3\cdot\mathbb{1}[0.06<a\le0.08]$.
- 그룹 점수 $\text{Score}_g = \tfrac12\big(1 - \tfrac1{N_g}\sum_{\mathcal{E}_g} a_i\big) + \tfrac12 \cdot \frac{\sum_{\mathcal{E}_g} y_i\,\pi(a_i)}{4 S_g}$, 최종 = 3그룹 단순 평균 (D001).
- **Clean** = `excl_partial_outage` 보고 뷰(D020/D025). 채택 판정은 **Clean 우선, Full 병기**.

---

## 3. 선행 진단 (`src/cycle2_diagnostics.py`)

### 3.1 `C2-D1` — 호기별·월별 정지 타임라인 (R2: 2025년 가용률 리스크)

| 항목 | 정의 |
|---|---|
| 입력 | `train/scada_vestas_train.csv` (12기), `train/scada_unison_train.csv` (5기), 10분 해상도 |
| 정제 | VESTAS 출력 `< −50` 또는 `> 5,000` → NaN (I001); UNISON 출력 `> 840` → NaN (D017); UNISON 풍향 `% 360` (I013) |
| 월 귀속 | 10분 레코드 `kst_dtm = t`는 구간 `(t−10m, t]` → 월 = `period(t − 1s)` (D002와 동일한 종료 시각 규칙) |
| 정지율 (주 지표) | $\text{stop\%}_{k,m} = 100\cdot\dfrac{\#\{P_{k,t}\le 1\,\text{kWh},\ v^{\text{own}}_{k,t}\ge 6\}}{\#\{P_{k,t}\ \text{valid},\ v^{\text{own}}_{k,t}\ge 6\}}$ (호기 $k$, 월 $m$) |
| 정지율 (강건 지표) | 풍속 기준을 **제조사 사이트 중앙값 풍속** $v^{\text{ref}}_t = \text{median}_k v_{k,t}$로 대체 (정지 호기 자체 풍속계 편향·결측 방지) |
| 장기 정지 | 출력 ≤ 1 kWh 연속 구간(유효 레코드 간 간격 > 6h면 분리)의 월별 최장 길이 [h]; 월 정지율 ≥ 50% 또는 최장 연속 ≥ 72h → `LONG_STOP` |
| R2 핵심 산출 | **2024-10/11/12** 각 월의 `LONG_STOP`/`ELEVATED(≥20%)` 호기, 학습 종료 시점(2025-01-01 00:00)까지 **진행 중인 정지 여부**(`tail_stop_h`), 그룹별 월 가용률 $A_{g,m} = 1 - \overline{\text{stop\%}^{\text{ref}}}/100$ |
| 의사결정 연결 | 2024-12 말까지 이어지는 정지 호기가 있으면 → (a) 정상 가정 제출(기본) vs (b) 2025년 1~2월 가용률 보정 제출 $\hat y' = \hat y\cdot A_{g}$를 **Public LB 비교용 후보로만** 준비 (검증 데이터가 없으므로 자체 게이트로 채택 불가 → Main Lead 결정 사항). |

### 3.2 `C2-D2` — Adversarial Validation (2022–2024 Train vs 2025 Test)

- **표본**: 대표 그룹 `kpx_group_1` 시각만 사용 (기상 피처는 그룹 공통 격자 평균) → Train 26,304h vs Test 8,760h.
- **피처**: `train_stage3_base.parquet` ∩ `test_long.parquet` 공통 `ldaps_*_mean`, `gfs_*_mean` (격자 평균 원본 + 벡터 풍속). 캘린더·리드타임 제외(기상 분포 이동만 측정).
- **분할**: `StratifiedGroupKFold(5, shuffle, seed=42)`, group = **일 단위 블록** $\lfloor(t-1h)\rfloor_{\text{day}}$ → 같은 날의 자기상관 시각이 Train/Val에 걸치지 않음.
- **분류기**: LightGBM(`n_estimators=400, lr=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, colsample=0.8`).
- **산출**: OOF AUC(± fold std), Top-15 gain 중요도(+ Train/Test 평균·p90, KS 통계, 표준화 평균차), **LDAPS vs GFS 분해** = (i) gain 점유율 합, (ii) LDAPS-only / GFS-only 분류기 AUC.
- **대조군**: 같은 프로토콜로 `2024 vs 2022–2023` AUC(연간 자연 변동 기준선). 2025 AUC가 이 기준선보다 유의하게 높을 때만 "실질적 covariate shift"로 판정.
- **연도 유사도**: Train 행의 OOF $p(\text{test})$ 연도별 평균 → 2025와 가장 유사한 학습 연도 식별 (E021 가중치 선택 연도 근거).
- **판정 규칙**: AUC ≤ 0.60 → 조치 불필요 / 0.60–0.75 → Top 변수에 대한 E017 피처의 단조 외삽 점검 / > 0.75 → (별도 결정 시) density-ratio 가중치 $w = p/(1-p)$ (clip [0.5, 2]) 실험을 E021 이후 후보로 등록.

### 3.3 `C2-D3` — UNISON 고풍속 조기 정지 곡선 $P(\text{stop}\mid v)$ (I017 정량화)

- **표본**: UNISON 2023–2024 10분 레코드, 자기 풍속계 $v\in[14,26)$, 1 m/s 구간, 정지 = 출력 ≤ 1 kWh/10m.
- **변형 3종**: `all` / `excl_I026` (1호기 2024-10-01 이후 제외) / `excl_I026_I027_maint` (+ I027 동시정지 2건 + 정비성 호기-일: 정상 운전 풍속대 $6\le v^{\text{ref}}<14$ 레코드 중 정지율 ≥ 90%, n ≥ 12).
- **산출**: 구간별 $n$, $n_\text{stop}$, $\hat p$, Wilson 95% CI, 로지스틱 적합 $\hat p(v)=\sigma(\beta_0+\beta_1 v)$와 $v_{50}=-\beta_0/\beta_1$, VESTAS 대조 곡선.
- **주의**: 2023Q4~ 출력 100단위 양자화(I018)는 정격 근방(≥14 m/s)에서 0 판정에 영향이 거의 없으나, 양자화 기간 분리 비교를 리포트에 병기.
- **활용 (E017c 후보)**: 폴드 내부에서만 적합한 $\hat p_g(v)$로 기대 출력 보정 $\text{PC}^{*}_g(v)=\text{PC}_g(v)\,(1-\hat p_g(v))$ → `base_kwh` 평활 시 사용 (SCADA는 폴드 통계로만 사용, D008/D022).

---

## 4. 실험 설계 (E017 ~ E021)

### 4.0 공통 파이프라인 (Cycle 1 계승)

```text
stage3 base (D026 near + mean) → F1/F2 (features.py) → issue_dtm/F4/F6 (stage4)
 → [E017: + F5/F8]
 → 이중 게이트 하네스 (validate.run_dual_gate_experiment; Gate A 2024 holdout, Gate B purged ±48h 12-fold)
 → 폴드 내부: FoldPhysicsTransformer.fit(train) → F3 fit(train) → nested_stage1_wind (D022 6-fold OOF)
   → base_kwh = 평활 PC_g(v̂, σ̂) → stage-2 (D024/D025 제외 + D028 절단, w_g=(N_max/N_g)^0.5)
 → [E018: 분위수 + 베이즈 PP] / [E019: Smooth-FICR 목적] / [E020: Neural 잔차]
 → OOF 저장 runs/cycle2/oofs → E021 Super-Ensemble
```
3-seed(42, 2024, 2026) 평균, `--smoke`(Gate A, 1 seed) 사전 통과 필수(D030).

### 4.1 `E017` — 공간장 F5 + 착빙 누적 F8

**단일 가설**: "최근접 격자 + 16격자 평균만으로는 산악 지형 유입류(상류)·종관 강제력·공간 패턴을 표현하지 못하며, 이를 명시적 피처로 추가하면 고출력 구간 오차가 줄어든다." 기준 = E014. 단, D009 준수를 위해 **E017a(F5 only) → E017b(F8 only) → E017(F5+F8, 둘 다 개별 채택 시)** 의 3단 Ablation으로 실행한다.

**F5 공간장 (모두 forecast-only, PCA만 폴드 내부 fit)**

1. **상류 풍속** `f5_ws_upstream`, `f5_upstream_ratio`
   - 그룹 중심 $(\phi_g,\lambda_g)$(grid_mapping.json)에서 각 LDAPS 격자 $j$의 방위각 $\beta_{gj}$ (북=0°, 시계방향).
   - 근접 격자 10 m 바람의 기상학적 풍향 $\theta_t=\operatorname{atan2}(-u,-v)$ (바람이 불어오는 방향).
   - 상류 격자 집합 $U_{g,t}=\{j:\ |\,(\beta_{gj}-\theta_t+180)\bmod 360-180\,|\le 45^\circ\}$ (공집합 시 ±67.5°로 확장, 그래도 공집합이면 근접 격자).
   - $v^{\text{up}}_{g,t}=\frac1{|U|}\sum_{j\in U}\sqrt{u_{jt}^2+v_{jt}^2}$ (**격자별 크기 선계산 후 평균**), 비율 $v^{\text{up}}/v^{\text{near}}$ (분모 ≥ 1 m/s clip).
2. **평면 적합 지균풍** `f5_vg_speed`, `f5_vg_sin`, `f5_vg_cos`, `f5_ageo_angle`
   - 격자 좌표를 국지 등장방형 투영 $x_j=R\cos\bar\phi\,(\lambda_j-\bar\lambda)$, $y_j=R(\phi_j-\bar\phi)$ [m].
   - 시각별 최소제곱 평면 $p_j = a_t + b_t x_j + c_t y_j + \varepsilon_j$ (해면기압 `prmsl` [Pa]); 설계행렬 $X$가 시간 불변이므로 $(X^\top X)^{-1}X^\top$ 1회 계산 후 행렬곱으로 전 시각 벡터화.
   - $f = 2\Omega\sin\bar\phi$ ($\Omega=7.2921\times10^{-5}$ s⁻¹, $\bar\phi\approx37.28^\circ \Rightarrow f\approx8.84\times10^{-5}$), $\rho$ = LDAPS 공기밀도(D014).
   - $u_g = -\dfrac{c_t}{\rho f}$, $v_g = \dfrac{b_t}{\rho f}$, $|V_g|=\sqrt{u_g^2+v_g^2}$, 비지균 각 $= $ 지균풍향 − 10 m 풍향 (wrap ±180°).
   - **두 소스 비교**: LDAPS 16격자(스팬 ≈ 5 km, 지형 노이즈 큼) vs **GFS 9격자(스팬 ≈ 50 km, 종관 기울기에 적합)**. 기압 **기울기**는 GFS 사용 가능(D014는 밀도 계산에만 LDAPS 강제). 스모크에서 $|V_g|$와 GFS 850 hPa 풍속 상관이 더 높은 소스를 채택하고 결정 근거를 리포트에 기록.
3. **16격자 풍속 PCA** `f5_pc1..3` — 행렬 $W\in\mathbb{R}^{T\times16}$ (격자별 10 m 벡터 풍속). **train fold에서만** 평균·표준편차·고유벡터 적합(D022 정신), val/test는 transform만. 부호 고정: 각 성분 loading 합이 양수가 되도록.
4. **호기별 IDW 보간** `f5_ws10_idw`, `f5_ws10_idw_hub`
   - `info.xlsx`의 `좌표(Google)` 17기 좌표(정적 메타, 입력 허용). 호기 $k$의 최근접 LDAPS 4격자에 대해 $w_{kj}=d_{kj}^{-2}/\sum d^{-2}$ (Haversine).
   - $v^{\text{IDW}}_{k,t}=\sum_j w_{kj}|V_{jt}|$, 그룹 피처 = 소속 호기 평균 $\frac1{n_g}\sum_{k\in g} v^{\text{IDW}}_{k,t}$; 허브 외삽은 F1과 동일한 폴드 `ws_scale_g` 사용(폴드 내부).

**F8 착빙 누적 (forecast-only)**

- 시각별 착빙 조건 $I_t = \mathbb{1}[T_{2m}\le 274.15\text{K}]\cdot\mathbb{1}[RH_{2m}\ge 90\%]$ (LDAPS 근접 격자; RH 원본 유지 D027).
- 착빙 강도(냉습 도시) $D_t = I_t\cdot\max(0,\ 274.15 - T_{2m})$, 결빙 강수 $Z_t = \mathbb{1}[T_{2m}\le273.15]\cdot(\text{avg\_lsprate}+\text{snol 증분})$.
- 피처: `f8_ice_h24`$=\sum_{k=0}^{23}I_{t-k}$, `f8_ice_h48`, `f8_ice_dh24`$=\sum_{k=0}^{23}D_{t-k}$, `f8_frz_precip24`, `f8_h_since_ice` (cap 72h).
- **가용성 증명**: 시각 $t-k$의 값은 그 시각을 담당하는 예보 발행본(발행 시각 ≤ 현재 발행 D-1 13:00 KST)에서 온다 → 이전 발행본은 모두 예측 시점 이전에 공개되었으므로 누수 없음(D004). 테스트 1월 1일 초반 누적을 위해 **2024-12 학습 예보를 테스트 예보 앞에 연결**(예보 피처만, 라벨·SCADA 미접근; assert).
- 연속성 가드: 누적 창 내 시각 간격 ≠ 1h면 해당 창 NaN(트리 모델 결측 분기 허용).

**E017c (조건부, C2-D3 결과 의존)**: $\text{PC}^*_g=\text{PC}_g(1-\hat p_g(v))$ 고풍속 정지 확률 반영 base_kwh. C2-D3에서 UNISON $v\ge20$ 구간 $\hat p$ CI 하한 ≥ 0.3일 때만 실행.

### 4.2 `E018` — 19-분위수 조건부 분포 → 샘플별 기대 Score 최대화 (2단계 베이즈 PP)

**단일 가설**: "E013/E016의 (그룹×십분위×불일치 삼분위) 버킷 잔차 풀은 샘플별 비대칭 불확실성을 평균화한다. 샘플별 조건부 분포를 직접 추정해 기대 Score를 최대화하면 FICR가 더 오른다." 기준 = E014 + E013형 PP(α 선택 포함)와 동일 stage-2, **PP의 분포 원천만 교체**.

**Stage 1 — 조건부 분위수 예측 (`E-res-pooled`)**
- $\alpha_k = 0.05k,\ k=1..19$. 각 $\alpha_k$에 대해 LightGBM `objective="quantile", alpha=α_k`, `init_score = base_kwh`(E-res 잔차 구조), 피처·가중치·행 필터는 E014 stage-2와 동일.
- 핀볼 손실 $\rho_\alpha(r)=r(\alpha-\mathbb{1}[r<0])$, $r=y-q$.
- **비교차 보정**: 샘플별 $\{q_k\}$ 정렬(Chernozhukov rearrangement) 후 $[0, C_g]$ clip.
- **비용 제어**: 19개 모델 × 3시드 × (1+12)폴드 → 시드 1개 + `n_estimators` = E014의 0.6배, 또는 LightGBM CPU 병렬 `n_jobs`. 대안: 단일 다중 출력 MLP(E020 인프라) 핀볼 동시 학습 — 시간 초과 시 대체 경로.

**Stage 2a — 보정 (Conformalized Quantile Regression, 폴드 내부)**
- 외부 train fold 내부 6-fold purged(±48h) inner OOF로 $\{q^{\text{in}}_k\}$ 생성(E013 inner 구조 재사용).
- 분위수별 가산 보정 $\delta_k = \operatorname{Quantile}_{\alpha_k}\big(y - q^{\text{in}}_k\big)$ (non-outage, $y\ge\tau$ 행, 그룹별, n<200이면 pooled) → $\tilde q_k = q_k + \delta_k$, 재정렬.
- 진단: inner PIT 히스토그램, 경험적 커버리지 $|\hat\alpha_k-\alpha_k|$ 평균 리포트.

**Stage 2b — 샘플별 기대 Score 최대화**
- 조건부 CDF $F_i$: 점 $(\tilde q_{i,k},\alpha_k)$를 단조 선형 보간, 꼬리는 $(0,\ 0)$ 및 $(C_g,\ 1)$ 앵커로 선형 연장.
- 역CDF 균등 격자 $u_m=(m-\tfrac12)/M,\ M=200$ → 표본 $y_{i,m}=F_i^{-1}(u_m)$.
- 후보 $c \in \{0, 0.0025C, \dots, C\}$ (E013 격자 재사용):
$$
\hat y_i^{\text{B}} = \arg\max_c\ \frac1M\sum_{m}\mathbb{1}[y_{i,m}\ge\tau_g]\left(\frac{y_{i,m}\,\pi(|c-y_{i,m}|/C_g)}{4 S_g} - \frac{|c-y_{i,m}|}{C_g N_g}\right)
$$
  ($N_g, S_g$ = train fold 연환산값, E013과 동일). 구현은 `stage4_experiments._bayes_chunk_objective`의 prefix-sum 벡터화를 **풀 = 샘플별 표본**으로 일반화(청크 256, `selftest` brute-force 대조).
- **수축(shrinkage)**: $\hat y = \operatorname{clip}\big((1-a_g)\hat y^{\text{med}} + a_g\hat y^{\text{B}}, 0, C\big)$, $\hat y^{\text{med}} = \tilde q_{0.5}$ 또는 E014 L1 점추정 중 inner Score 우위 쪽, $a_g\in\{0,.1,\dots,1\}$ inner OOF에서 그룹별 선택(동률 → 작은 값).

**누수 차단**: 분위수 모델·$\delta_k$·$N_g,S_g$·$a_g$ 모두 train fold(inner OOF)에서만; val은 transform만. early stopping 금지.

### 4.3 `E019` — Direct Smooth-FICR 커스텀 목적함수

**단일 가설**: "L1은 FICR의 6%/8% 절벽과 실측 가중을 반영하지 못한다. 공식 Score를 미분 가능하게 근사한 손실로 stage-2를 직접 학습하면 사후 시프트 없이 FICR이 오른다." 기준 = E014(stage-2 L1) → **목적함수만 교체**.

**정의** (샘플 $i$, 그룹 $g$, 예측 $p_i$ = raw score + `init_score=base_kwh` [kWh])

- $e_i=(p_i-y_i)/C_g$, 평활 절댓값 $a_i=\sqrt{e_i^2+\varepsilon^2}$ ($\varepsilon=10^{-3}$).
- 시그모이드 계단 페널티 (온도 $s$):
$$ \phi(a)=\sigma\!\left(\frac{a-0.06}{s}\right)+3\,\sigma\!\left(\frac{a-0.08}{s}\right),\qquad 4-\phi(a)\xrightarrow{s\to0}\pi(a) $$
- Huber: $h_\delta(e)=\tfrac12 e^2\ (|e|\le\delta)$, $\delta(|e|-\tfrac12\delta)$ (else), $\delta=0.06$ (D029 Huber 후보값).
- **결합 손실** (Score의 $\tfrac12(1-\text{NMAE})+\tfrac12\text{FICR}$ 대응):
$$ L_i = \underbrace{\frac{\lambda}{2N_g}\,h_\delta(e_i)}_{\text{NMAE 대리}} + \underbrace{\frac{1-\lambda}{2}\cdot\frac{y_i}{4S_g}\,\phi(a_i)}_{\text{FICR 손실}} $$
  $N_g,S_g$는 train fold의 학습 행($y\ge\tau$, D028 절단과 일치)에서 계산. 실제 구현은 그룹 간 크기 균형을 위해 $\kappa_g$로 정규화: $\omega^{N}_{i}=1/N_g$, $\omega^{F}_{i}=y_i/(4S_g)$를 각각 학습 행 평균 1로 재스케일 후 기존 가중치 $w_g=(N_{\max}/N_g)^{0.5}$ 곱.

**정확한 1차·2차 도함수** ($\sigma_1=\sigma((a-0.06)/s)$, $\sigma_2=\sigma((a-0.08)/s)$)

$$\phi'(a)=\frac1s\big[\sigma_1(1-\sigma_1)+3\sigma_2(1-\sigma_2)\big]$$
$$\phi''(a)=\frac1{s^2}\big[\sigma_1(1-\sigma_1)(1-2\sigma_1)+3\sigma_2(1-\sigma_2)(1-2\sigma_2)\big]$$
$$\frac{\partial a}{\partial e}=\frac{e}{a},\qquad \frac{\partial^2 a}{\partial e^2}=\frac{\varepsilon^2}{a^3}$$
$$\frac{\partial\phi}{\partial e}=\phi'(a)\frac{e}{a},\qquad \frac{\partial^2\phi}{\partial e^2}=\phi''(a)\frac{e^2}{a^2}+\phi'(a)\frac{\varepsilon^2}{a^3}$$
$$\frac{\partial h_\delta}{\partial e}=\operatorname{clip}(e,-\delta,\delta),\qquad \frac{\partial^2 h_\delta}{\partial e^2}=\mathbb{1}[|e|\le\delta]$$

예측 $p$(kWh)에 대한 연쇄법칙 ($\partial e/\partial p = 1/C_g$):
$$ g_i=\frac{\partial L_i}{\partial p_i}=\frac1{C_g}\Big[\tfrac{\lambda}{2}\omega^N_i\,\operatorname{clip}(e_i,\pm\delta)+\tfrac{1-\lambda}{2}\omega^F_i\,\phi'(a_i)\tfrac{e_i}{a_i}\Big] $$
$$ H_i=\frac{\partial^2 L_i}{\partial p_i^2}=\frac1{C_g^2}\Big[\tfrac{\lambda}{2}\omega^N_i\,\mathbb{1}[|e_i|\le\delta]+\tfrac{1-\lambda}{2}\omega^F_i\Big(\phi''(a_i)\tfrac{e_i^2}{a_i^2}+\phi'(a_i)\tfrac{\varepsilon^2}{a_i^3}\Big)\Big] $$

**수치 안정화 (GBDT 뉴턴 스텝용)**
- $\phi''$는 $a>0.06$ 부근에서 음수 → 비볼록. **Gauss-Newton 양정치 대리** $H^{+}_i=\frac1{C_g^2}\big[\tfrac\lambda2\omega^N_i\max(\mathbb{1}[|e|\le\delta],\eta)+\tfrac{1-\lambda}2\omega^F_i\,\phi'(a_i)/a_i\big]$ 를 기본 사용 ($\eta=0.05$; $\phi'/a$는 $\partial^2\phi/\partial e^2$의 볼록 성분 상계), 정확 헤시안은 `--exact-hess` 옵션 + `max(H, h_min)` 바닥값으로 비교.
- **온도 어닐링**: $s$ = 0.02 → 0.01 → 0.005 (부스팅 라운드 1/3씩, LightGBM은 커스텀 목적 내 iteration 카운터), 초기에 넓은 기울기 신호 확보.
- 기울기 소실 대비: $\lambda$가 Huber 경로를 항상 유지($\lambda\in\{0.3,0.5,0.7\}$, inner OOF Score로 선택; 기본 0.5).
- `init_score = base_kwh`: LightGBM 커스텀 목적함수의 `preds`는 init 포함 raw score임을 단위 테스트로 확인.
- **단위 테스트**: (i) 해석적 $g,H$ vs 중앙 유한차분 (상대오차 < 1e-4, $s$ 3종 × $e$ 격자), (ii) $s\to0$에서 $\phi$가 계단 단가와 일치, (iii) 상수 예측 장난감 문제에서 손실 최소점이 brute-force 기대 Score 최대점과 ±0.5%C 이내.

### 4.4 `E020` — 비트리 Neural 다양성 (PyTorch Tabular ResNet/MLP)

**단일 가설**: "GBDT 계열과 오차 상관이 낮은 연속 함수 근사기를 추가하면 앙상블 분산이 줄어 Score가 오른다." 기준 = E014(단독) 및 E016+E020(앙상블 기여, 2023 CV 가중치).

- **타깃**: $r_i=(y_i-\text{base\_kwh}_i)/C_g$ (E-res 잔차, 용량 정규화). 예측 $\hat y=\operatorname{clip}(\text{base\_kwh}+C_g\hat r, 0, C_g)$.
- **입력**: E014 피처(+E017 채택 시 F5/F8). 수치 → `QuantileTransformer(normal, n_quantiles=1000)` **train fold fit**; 결측 → train fold 중앙값 + 결측 지시자; 운량은 0–1 통일(D015, NN 투입 조건); 그룹 → 임베딩(dim 4).
- **아키텍처**: Tabular ResNet — `Linear(d,256)` → 3×[`BN → ReLU → Linear(256,512) → Dropout(0.15) → Linear(512,256)` + skip] → `BN → ReLU → Linear(256,1)`; 대조 MLP(512-256-128). 
- **손실**: SmoothL1(β=0.01) 기본(D029 L1 정렬), 대안으로 E019 Smooth-FICR을 PyTorch autograd로 그대로 이식(동일 수식).
- **학습**: AdamW(lr 2e-3, wd 1e-4), OneCycle, batch 512, 에폭 수는 **train fold 내부 마지막 2개월 블록(±48h purge) 검증으로 선택한 고정값**(외부 val로 early stopping 금지), 5 seeds 평균, D024/D025/D028 행 필터 동일, 샘플 가중 $w_g$.
- **CPU/CUDA 조건**: 현 `.venv` torch `2.12.0+cpu`. 학습 행 ≈ 55k × 피처 ≈ 200 → ResNet 1 에폭 CPU ≈ 1–3 s, 1 실험(13 폴드 × 5 seeds × ~60 에폭) ≈ 20–40분 → **CPU 기본**. 다음 중 하나면 CUDA wheel 전환 제안: (a) 1 실험 CPU 소요 > 60분, (b) 폭 ≥ 512 다층·분위수 다중 출력(E018 대체 경로), (c) HPO > 20 trials. 전환 시 RTX 5060(Blackwell, sm_120) → **CUDA 12.8+ 빌드(`cu128`) 필수**, Python 3.14 wheel 제공 여부 확인 후 별도 venv(`.venv-cu`)에 설치해 기존 환경 오염 방지(D023), `decision_log` 기록 후 진행. CPU/GPU 결과 차이 ≤ 1e-3 Score 재현성 확인.
- **결정론**: `torch.manual_seed`, `torch.use_deterministic_algorithms(True)`(CPU), `num_threads` 고정.

### 4.5 `E021` — Cycle 1 + Cycle 2 Super-Ensemble → 제출

**단일 가설**: "Cycle 2 채택 모델들을 Cycle 1 구성요소와 함께 단일 Score 기준으로 블렌딩하면 E016을 넘는다."

- **후보 풀**: E014(LGB), E015_xgb, E011(C→A), [채택 시] E017/E019/E020, 그리고 PP 경로 {E016형 감쇠 Bayes, E018 분위수 Bayes}.
- **가중치 선택 (2023 CV 단독)**: Gate B OOF 중 **2023년 폴드 행만** 사용. 단체(simplex) 가중치 $w\ge0,\ \sum w=1$를 공식 Score 최대화로 탐색(좌표 하강 0.05 격자 → Nelder-Mead 미세), PP 감쇠 $a$와 PP 종류는 같은 2023 데이터에서 동시 선택. 정규화: 가중치 < 0.05 성분 제거 후 재탐색(과적합 억제).
- **블라인드 검증**: 선택된 구성 그대로 **2024 Gate A Holdout**에 1회 평가(재튜닝 금지). 채택 조건: Gate A Clean > 0.6560 **그리고** Gate B Clean(2024 블록 포함 전체) > 0.6521, G3 ≥ 0.619 − 0.003.
- **C2-D2 연계**: AV 연도 유사도에서 2024가 2025와 가장 유사하면 블라인드 검증 결과에 가중을 두고 보고서에 근거 명시.
- **최종 재학습·제출**: 2022–2024 전체 재학습(정지 제외 규칙 일관, 3 seeds, CUDA 우선) → `runs/cycle2/submission/cycle2_submission.csv` + 6항목 자동 검증 + `cycle2_test_pred_components.parquet` + E016 제출 대비 월별·그룹별 분포 변화 리포트. (선택) C2-D1 가용률 보정 변형본은 `cycle2_submission_avail.csv`로 별도 생성, 채택은 Main Lead 판단.

---

## 5. 실험 총괄표

| ID | 단일 변경 가설 | 비교 기준 | 누수 차단 장치 | 예상 소요 (CPU/GPU) | 채택 Gate |
|---|---|---|---|---|---|
| **C2-D1** | (진단) 2024Q4 장기 정지 호기가 2025년 초까지 지속될 위험 정량화 | — | 학습 기간 SCADA만, 분석 전용(입력 피처 아님) | ~1분 | 정보 제공 → R2 변형 제출 여부 Main Lead 결정 |
| **C2-D2** | (진단) 2025 예보 분포 이동 변수 식별 | 2024 vs 2022–23 대조 AUC | 라벨·SCADA 미사용, 일 단위 그룹 분할 | ~2–4분 | AUC 판정 규칙(§3.2) |
| **C2-D3** | (진단) UNISON $P(\text{stop}\mid v)$ 정량화 | VESTAS 대조 | 학습 기간 SCADA만 | ~1분 | E017c 실행 여부(CI 하한 ≥ 0.3 @ ≥20 m/s) |
| **E017a** | 상류·지균풍·PCA·IDW 공간장(F5) 추가 | E014 | PCA·`ws_scale_g` train fold fit; 나머지 stateless forecast-only; assert(타깃/SCADA 컬럼 미접근) | ~40–60분 (3 seeds × 13 fits) | ΔA_Clean > 0 **且** ΔB_Clean > 0, max(Δ) ≥ +0.002, ΔG3 ≥ −0.003 |
| **E017b** | 착빙 누적(F8 24/48h) 추가 | E014 (또는 E017a 채택 시 E017a) | 이전 발행본만 사용(발행 시각 assert), train→test 예보 연결은 예보 컬럼만 | ~40–60분 | 동일 |
| **E017c** | $\text{PC}\cdot(1-\hat p(v))$ 고풍속 정지 보정 (조건부) | E017 채택본 | $\hat p(v)$ train fold SCADA만, `assert_disjoint(val)` | ~40분 | 동일 + G3 단독 ΔClean > 0 |
| **E018** | 19-분위수 샘플별 분포로 Bayes PP 대체 | E014 + E013형 PP | 분위수/CQR δ/N_g,S_g/a_g 모두 inner OOF(train fold), early stop 금지 | ~2.5–4h (CPU, 19 q × 1 seed); 축소판 ~1.5h | Bayes PP 대비 ΔA_Clean·ΔB_Clean > 0, 커버리지 오차 평균 < 0.03 |
| **E019** | stage-2 목적함수 L1 → Smooth-FICR+Huber | E014 | λ, s 스케줄 inner OOF 선택; 유한차분 단위 테스트 통과 필수 | ~50–80분 | E014 대비 Gate 기준 + **E016(PP 포함)과의 앙상블 기여** 병기 |
| **E020** | PyTorch Tabular ResNet 잔차 모델 | E014 단독 / E016 앙상블 기여 | QuantileTransformer·결측값·에폭 수 train fold 내부 결정, 외부 val early stop 금지 | CPU ~20–40분 / CUDA ~5–10분 | 단독 ≥ E014 − 0.01 **且** E016+E020 2023 CV 가중 > 0 & 2024 블라인드 Δ > 0 |
| **E021** | Cycle 1+2 Super-Ensemble + 최종 PP | E016 (0.6560/0.6521) | 가중치·PP 2023 CV만 선택 → 2024 블라인드 1회 평가 | 블렌딩 ~5분 + 재학습 ~10–30분 | A_Clean > 0.6560 且 B_Clean > 0.6521, G3 ≥ 0.616, 제출 6/6 PASS |

**공통 판정 보조 규칙**: (1) 3-seed 표준편차 > |Δ|면 "보류(재측정)". (2) Full 뷰가 Clean 개선과 반대 방향으로 −0.005 이상이면 정지 처리 상호작용 감사. (3) 결과가 과도하게 좋으면(Δ > +0.02 단일 변경) 누수 감사(Main Lead + 읽기 전용 리뷰) 선행.

---

## 6. 누수 체크리스트 (모든 Cycle 2 모듈 공통 assert)

1. `val_df`/`test_df`에 `target_kwh`, `capacity_factor` 부재 (`_assert_fold_guards` 재사용).
2. train/val 타임스탬프 교집합 0, Gate B ±48h purge 유지.
3. SCADA는 (i) 폴드 통계(PC_g, ws_scale_g, F3 S_g, E017c $\hat p$)와 (ii) stage-1 풍속 타깃에만, train_df 타임스탬프 LEFT merge로만 진입.
4. 폴드 적합 객체(PCA, QuantileTransformer, 분위수 모델, CQR δ, Bayes 풀, λ/s/a_g, NN 에폭)는 `fit(train_df)` 후 `transform(val)`만.
5. 누적·이동 창 피처(F6/F8)는 예보 발행 시각 ≤ 현재 발행 시각인 값만 사용 (`issue_dtm` 비교 assert).
6. Ensemble 가중치·PP 하이퍼파라미터는 2023 CV 행만으로 선택, 2024 Holdout은 1회 블라인드.
7. 제출 생성 시 원본(`train/`, `test/`, `sample_submission.csv`) 쓰기 금지, `runs/cycle2/submission/`에만 출력.

---

## 7. 실행 순서 및 일정 (권장)

| 순서 | 작업 | 산출 | 선행 |
|---|---|---|---|
| 1 | `python -m src.cycle2_diagnostics` (C2-D1/D2/D3) | `reports/cycle2_diagnostics_report.md`, `metrics/cycle2_diagnostics.json` | — |
| 2 | `src/cycle2_features.py` (F5/F8 + 단위·누수 테스트) → `E017a/b(/c)` | `metrics/cycle2_experiments.json`, `oofs/oof_E017*` | 1 |
| 3 | `src/smooth_ficr.py` (목적함수 + 유한차분 테스트) → `E019` | 〃 | 2 |
| 4 | `src/cycle2_quantile_pp.py` → `E018` | 〃 | 2 (피처 확정) |
| 5 | `src/cycle2_neural.py` → `E020` (CPU, 조건 충족 시 CUDA 전환 결정) | 〃 | 2 |
| 6 | `src/cycle2_ensemble.py` + `src/cycle2_train_predict.py` → `E021` | `metrics/cycle2_ensemble.json`, `submission/cycle2_submission.csv` | 3–5 |
| 7 | 로그 3종·`PROJECT_MASTER.md`·Cycle 2 기술 보고서 | `reports/` | 6 (Main Lead) |

모듈 파일명은 제안이며 실제 소유권 배정은 Main Lead가 위임 시 명시한다.

---

## 8. 리스크 및 대응

| 리스크 | 영향 | 대응 |
|---|---|---|
| E018 19-분위수 학습 비용 | 일정 지연 | 1 seed·축소 트리 / 9-분위수 축소판 선행 / MLP 다중 출력 대체 |
| Smooth-FICR 비볼록 → 학습 불안정 | E019 실패 | Gauss-Newton 헤시안, 온도 어닐링, λ ≥ 0.3 Huber 앵커 |
| LDAPS 16격자 지균풍 노이즈 | F5 무효 | GFS 9격자 기울기로 대체(스모크 비교) |
| 2025 분포 이동(강풍 꼬리) | 일반화 저하 | C2-D2 Top 변수 외삽 점검, E017c 고풍속 정지 보정, 2024 유사도 근거 가중 |
| 2025 초 정지 지속(R2) | 체계적 과대예측 | C2-D1 결과로 가용률 보정 변형 제출본 준비(채택은 LB 피드백 기반 Main Lead 결정) |
| 앙상블 과적합 | 2024 블라인드 하락 | 2023 단독 선택 + 소성분 제거 + 블라인드 1회 원칙 |
