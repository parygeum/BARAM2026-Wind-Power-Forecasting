# 변수 인벤토리 (T5)

모든 데이터 파일의 변수를 한 곳에 정리합니다. 변수마다 단위, 시간 정의, 예측 시점 사용 가능 여부, 용도를 적었습니다.

## 표기 기준

| 열 | 값 | 의미 |
|---|---|---|
| 단위 근거 | 공식 문서 | 기상청 「UM모델 Grib파일 정보」(`um_var_inf.pdf`, 2014-07-28) UM 국지모델(l015) 표에 적힌 단위 |
| | 공식 문서 (GFS) | gribstream GFS 변수 카탈로그 (https://gribstream.com/models/gfs, 카탈로그 API `/api/v2/catalog/datasets/gfs/parameters`) |
| | 명세 | `data_description.md` 또는 `info.xlsx`에 적힌 값 |
| | 검증 | 다른 데이터와 대조해 확인한 값 |
| | 범위 추정 | 관측 값 범위로 추정한 값 (`Wind_domain.md` 11절) |
| | 미확인 | 근거가 부족함 |
| 예측 시점 사용 | 가능 | 예측 시점(전날 13:00 KST)에 존재함. 입력 피처로 쓸 수 있음 |
| | 불가 | 예측 시점에 존재하지 않음. 입력 피처로 쓰면 누수 |
| | 분석용 | 입력 피처로는 불가. 학습 데이터 분석, 파워 커브 추정, 검증에만 사용 |
| 용도 | 피처 후보 / 키 / 타깃 / 보조 / 제외 | |

---

## 1. 키와 시간 컬럼

| 파일 | 변수 | 의미 | 단위·형식 | 시간 정의 | 예측 시점 사용 | 용도 |
|---|---|---|---|---|---|---|
| LDAPS, GFS | `forecast_kst_dtm` | 예보 대상 시각 | KST `YYYY-MM-DD HH:MM:SS` | 라벨 `kst_dtm`과 같은 시각으로 매칭 (D002) | 가능 | 키, 캘린더 피처 생성 |
| LDAPS, GFS | `data_available_kst_dtm` | 예보 사용 가능 시각 (전날 13:00) | KST | 리드타임 = 대상 시각 − 가용 시각 = 12~35시간 (검증) | 가능 | 리드타임 피처, 누수 점검 |
| LDAPS, GFS | `grid_id` | 격자 ID | 정수 | — | 가능 | 키 (격자 집계·선택) |
| LDAPS, GFS | `latitude`, `longitude` | 격자 좌표 | 도(°) | 고정값 | 가능 | 격자–터빈 거리 계산 |
| `train_labels.csv` | `kst_dtm` | 발전량 집계 구간의 종료 시각 | KST | 구간 `(t−1h, t]` (명세 + 검증) | — | 키 |
| SCADA | `kst_dtm` | 계측 시각 | KST, 10분 간격 | 10분 구간의 종료 시각 (검증: 우측 구간 합이 라벨과 일치) | — | 키 |
| `sample_submission.csv` | `forecast_id` | 제출 행 ID | 문자열 | — | — | 키 (변경 금지) |

---

## 2. 타깃과 메타 정보

| 파일 | 변수 | 의미 | 단위 | 단위 근거 | 예측 시점 사용 | 용도 | 관련 이슈 |
|---|---|---|---|---|---|---|---|
| `train_labels.csv` | `kpx_group_1~3` | 그룹별 1시간 발전량 | kWh | 명세 | 불가 | 타깃 | I006, I007, I008, I009 |
| `info.xlsx` | `KPX그룹`, `호기`, `제작사`, `모델명` | 터빈 소속과 기종 | — | 명세 | 가능 (정적) | 보조 (매핑, D006) | — |
| `info.xlsx` | `좌표(Google)` | 터빈 위치 | 도·분·초 | 명세 | 가능 (정적) | 보조 (최근접 격자 선택) | — |
| `info.xlsx` | `Hub Height(m)` | 허브 높이 | m | 명세 | 가능 (정적) | 보조 (고도 보정: 전 기종 117 m) | — |
| `info.xlsx` | `Rotor Diameter(m)` | 로터 직경 | m | 명세 | 가능 (정적) | 보조 | — |
| `info.xlsx` | `설비용량(MW)`, `그룹설비용량(MW)` | 터빈·그룹 설비용량 | MW | 명세 | 가능 (정적) | 보조 (정규화, 클리핑) | — |

---

## 3. LDAPS 기상 예보 (16개 격자)

예측 시점 사용은 모두 **가능**입니다. 단위는 기상청 공식 문서(`um_var_inf.pdf`)의 **UM 국지모델(l015, 1.5 km)** 표로 확인했습니다. 대회 데이터 LDAPS가 이 국지모델입니다.

| 변수 | GRIB 약어 (공식 설명) | 단위 | 단위 근거 | 시간 정의 | 용도 | 관련 이슈 |
|---|---|---|---|---|---|---|
| `heightAboveGround_10_10u`, `_10v` | UGRD, VGRD (U/V-Component of Wind) | m/s | 공식 문서 | 대상 시각 값 | 피처 후보 (풍속·풍향 파생) | — |
| `heightAboveGround_50_50MUmax`, `MUmin`, `MVmax`, `MVmin` | 50MUmax/min, 50MVmax/min (50m-Wind U/V-Component) | m/s | 공식 문서 | 시간 내 극값 (명세) | 피처 후보 (난류·돌풍 지표) | I010 (테스트 결측) |
| `heightAboveGround_5_XBLWS`, `YBLWS` | XBLWS, YBLWS (**X/Y-Comp of Surf & BL Wind Stress**) | **N/m²** | 공식 문서 | 대상 시각 값 | 피처 후보 (지표 마찰·난류 지표). **바람이 아니라 바람 응력** | I021 해결 |
| `heightAboveGround_2_t` | TMP (Temperature) | K | 공식 문서 | 대상 시각 값 | 피처 후보 (공기밀도) | 아래 참고 ① |
| `heightAboveGround_2_dpt` | DPT (Dew Point Temperature) | K | 공식 문서 | 대상 시각 값 | 피처 후보 (착빙 조건) | — |
| `heightAboveGround_2_r` | RH (Relative Humidity) | % | 공식 문서 | 대상 시각 값 | 피처 후보 | I015 (100% 초과) |
| `heightAboveGround_2_q` | SPFH (Specific Humidity) | kg/kg | 공식 문서 | 대상 시각 값 | 피처 후보 (공기밀도) | — |
| `surface_0_sp` | PRES (Surface Pressure) | Pa | 공식 문서 | 대상 시각 값 | 피처 후보 (공기밀도, **GFS보다 적합**) | — |
| `meanSea_0_prmsl` | PRMSL (Pressure Reduced to MSL) | Pa | 공식 문서 | 대상 시각 값 | 피처 후보 (종관 패턴) | — |
| `etc_0_blh` | HPBL (Planetary Boundary Layer Height) | m | 공식 문서 | 대상 시각 값 | 피처 후보 (대기 안정도) | — |
| `surface_0_NDNSW` | NDNSW (Net Down Surface SW Flux) | W/m² | 공식 문서 | 대상 시각 기준 (일변화 확인) | 피처 후보 (안정도 프록시) | — |
| `surface_0_NDNLW` | NDNLW (Net Down Surface LW Rad Flux) | W/m² | 공식 문서 | 대상 시각 기준 | 피처 후보 | — |
| `heightAboveGround_2_SWDIR`, `SWDIF` | SWDIR, SWDIF (Direct / Diffuse SW Flux on Rho Levels) | W/m² | 공식 문서 | 대상 시각 기준 | 피처 후보 (NDNSW와 중복 가능성 높음) | — |
| `etc_0_hcc`, `mcc`, `lcc`, `VLCDC` | HCDC, MCDC, LCDC, VLCDC (High / Medium / Low / Very Low Cloud Cover) | **데이터 값은 비율 0–1** (공식 문서 단위는 %) | 공식 문서 + 데이터 확인 | 대상 시각 값 | 피처 후보. **값이 0–1로 저장되어 있으므로 0–1 비율로 사용** | I016, 아래 참고 ② |
| `surface_0_avg_lsprate` | LSPRATE (Large Scale Precipitation Rate) | kg/m²/s | 공식 문서 | 1시간 평균 (검증: `ncpcp`와 일치) | 피처 후보 | — |
| `surface_0_lssrate` | LSSRATE (Large Scale Snowfall Rate) | **m/s** | 공식 문서 | 미확인 | 피처 후보 (착빙·적설). **강수율과 단위가 다름에 주의** | — |
| `surface_0_ncpcp` | NCPCP (Large-Scale Precipitation, non-convective) | kg/m² (= mm) | 공식 문서 | **1시간 누적** (검증: `avg_lsprate × 3600`과 비율 0.999) | 피처 후보 (`avg_lsprate`와 중복) | — |
| `surface_0_snol` | SNOL (**Large-Scale Snow**) | kg/m² | 공식 문서 | 미확인 (강설량) | 피처 후보. **명세의 "적설 관련 변수"는 쌓인 눈이 아니라 대규모 강설량** | — |
| `surface_0_SNOM` | SNOM (Snow Melt) | kg/m² | 공식 문서 | 미확인 | 피처 후보 | 수치 오차 수준 음수 |
| `surface_0_lsm` | LAND (Land Cover, 0 = sea, 1 = land) | 무차원 (0/1) | 공식 문서 | 고정값 | **제외** (모든 격자 1) | I019 |
| `surface_0_h` | DIST (Orography) | m | 공식 문서 (변수 의미로 대응) | 고정값 (격자별 869–1,001 m) | 보조 (격자 선택). 격자 평균하면 상수라 피처 의미 없음 | 아래 참고 ③ |

**참고**
- ① 공식 문서의 UM 지면 기온은 "1.5 m above ground"로 적혀 있고, 대회 데이터 컬럼명은 `heightAboveGround_2`입니다. 단위(K)는 같으므로 사용에 지장은 없습니다. 실제 높이가 1.5 m인지 2 m인지는 기상청 원자료로만 확인할 수 있습니다.
- ② 공식 문서 단위는 %인데 데이터 값은 0~1(최댓값 정확히 1)입니다. 대회 제공 과정에서 비율로 변환된 것으로 보입니다. 값 범위가 명확하므로 0~1 비율로 사용합니다.
- ③ 컬럼명 `surface_0_h`는 공식 약어와 직접 대응하지 않습니다. 의미(지표면 고도)와 값 범위로 DIST(Orography)에 대응시켰습니다.
- 대회 명세(`data_description.md`)와 공식 문서가 다른 변수: `XBLWS`/`YBLWS`(명세: 경계층 바람 → 공식: 바람 응력), `surface_0_snol`(명세: 적설 관련 변수 → 공식: 대규모 강설량). **공식 문서 기준으로 해석합니다.**

---

## 4. GFS 기상 예보 (9개 격자)

예측 시점 사용은 모두 **가능**입니다. 단위와 시간 정의는 gribstream GFS 변수 카탈로그로 확인했습니다.

**적용 결정 (2026-11-30)**: 리셋 구간 변수는 1시간 값으로 복원하지 않고 원본을 씁니다 (D013). 공기밀도는 LDAPS로만 계산합니다 (D014).

**GFS 시간 정의 규칙 (공식 문서)**: 일부 변수는 "리셋 구간" 기준입니다. 예보 시작 후 `h`시간 값의 구간은 `6 × floor((h−1)/6)`시간부터 `h`시간까지로, 길이가 1~6시간입니다. KST 09:00 초기화이므로 대상 시각의 초기화 후 시간 `h`는 16~39입니다.

| 변수 | 공식 이름 (레벨) | 단위 | 단위 근거 | 시간 정의 | 용도 | 관련 이슈 |
|---|---|---|---|---|---|---|
| `heightAboveGround_10_10u`, `_10v` | UGRD, VGRD (10 m above ground) | m/s | 공식 문서 | 대상 시각 값 | 피처 후보 | — |
| `heightAboveGround_80_u`, `_v` | UGRD, VGRD (80 m above ground) | m/s | 공식 문서 | 대상 시각 값 | 피처 후보 (허브 117 m에 가까움) | — |
| `heightAboveGround_100_100u`, `_100v` | UGRD, VGRD (100 m above ground) | m/s | 공식 문서 | 대상 시각 값 | **핵심 피처 후보** (허브 높이에 가장 가까움) | — |
| `heightAboveGround_2_2t` | TMP (2 m above ground) | K | 공식 문서 | 대상 시각 값 | 피처 후보 | — |
| `heightAboveGround_2_2d` | DPT (2 m above ground) | K | 공식 문서 | 대상 시각 값 | 피처 후보 | — |
| `heightAboveGround_2_2r` | RH (2 m above ground) | % | 공식 문서 | 대상 시각 값 | 피처 후보 | — |
| `heightAboveGround_2_2sh` | SPFH (2 m above ground) | kg/kg | 공식 문서 | 대상 시각 값 | 피처 후보 | — |
| `planetaryBoundaryLayer_0_u`, `_v` | UGRD, VGRD (planetary boundary layer) | m/s | 공식 문서 | 대상 시각 값 | 피처 후보 | — |
| `planetaryBoundaryLayer_0_VRATE` | VRATE (**Ventilation Rate**, planetary boundary layer) | **m²/s** | 공식 문서 | 대상 시각 값 | 피처 후보 (혼합층 깊이 × 수송 풍속. 대기 혼합 지표). **명세의 "수직 속도"는 잘못된 설명** | I021 해결 |
| `surface_0_dswrf` | DSWRF (surface) | W/m² | 공식 문서 | **리셋 구간 평균** (1~6시간, 공식 문서) | 피처 후보. 순간값이 아님에 주의 | — |
| `surface_0_dlwrf` | DLWRF (surface) | W/m² | 공식 문서 | 공식 문서에 명시 없음 | 피처 후보 | — |
| `surface_0_prate` | PRATE (surface) | kg/m²/s | 공식 문서 | 공식 문서: 리셋 구간 평균. **데이터 검증과 맞지 않음** (아래 참고 ②) | 피처 후보 | I024 |
| `surface_0_tp` | APCP (Total Precipitation, surface) | kg/m² (= mm) | 공식 문서 | **6시간 리셋 누적** (공식 문서 + 데이터 검증, 아래 참고 ①) | 피처 후보. 구간 길이(1~6시간)에 따라 의미가 달라지지만 **원본 유지** (복원 효과 미미, D013) | I020 해결 |
| `surface_0_sp` | PRES (surface) | Pa | 공식 문서 | 대상 시각 값 | 피처 후보 (지형이 낮게 표현되어 현장 기압보다 높음) | — |
| `meanSea_0_prmsl` | PRMSL (mean sea level) | Pa | 공식 문서 | 대상 시각 값 | 피처 후보 | — |
| `surface_0_gust` | GUST (surface) | m/s | 공식 문서 | 대상 시각 값 | 피처 후보 (cut-out 위험) | — |
| `lowCloudLayer_0_lcc`, `middleCloudLayer_0_mcc`, `highCloudLayer_0_hcc` | LCDC, MCDC, HCDC (low / middle / high cloud layer) | % (0–100) | 공식 문서 + 데이터 확인 | **리셋 구간 평균** (공식 문서) | 피처 후보 | I016 |
| `atmosphere_0_tcc` | TCDC (entire atmosphere) | % (0–100) | 공식 문서 + 데이터 확인 | **리셋 구간 평균** (공식 문서) | 피처 후보 | I016 |
| `isobaricInhPa_850_t`, `700_t`, `500_t` | TMP (850 / 700 / 500 mb) | K | 공식 문서 | 대상 시각 값 | 피처 후보 (안정도) | — |
| `isobaricInhPa_850_u/v`, `700_u/v`, `500_u/v` | UGRD, VGRD (850 / 700 / 500 mb) | m/s | 공식 문서 | 대상 시각 값 | 피처 후보 (종관 패턴) | — |
| `isobaricInhPa_850_r` | RH (850 mb) | % | 공식 문서 | 대상 시각 값 | 피처 후보 | — |
| `isobaricInhPa_500_gh` | HGT (500 mb) | gpm | 공식 문서 | 대상 시각 값 | 피처 후보 (종관 패턴) | — |

**참고**
- ① **`tp` 리셋 검증**: 같은 예보 내에서 `tp`가 줄어드는 시점이 초기화 후 19, 25, 31, 37시간에 몰려 있습니다. 공식 문서의 리셋 시점(6시간마다, 구간 시작 18·24·30·36시간)과 정확히 일치합니다. 1시간 강수는 같은 리셋 구간 안에서 직전 시간과의 차이로 구합니다(구간 첫 시간은 값 그대로).
- ② **`prate` 시간 정의 불일치**: 공식 문서대로 `prate`가 리셋 구간 평균이라면 `tp ÷ (prate × 3600)`이 구간 길이(1~6)와 같아야 합니다. 실제 중앙값은 1.7, 3.1, 4.3, 5.4, 6.3, 7.3으로 구간 길이와 비례하지만 약 1시간 더 깁니다. 데이터 제공 과정에서 다른 선택자(예: 순간값)를 썼을 가능성이 있어, 시간 정의는 확인 필요로 둡니다. 단위(kg/m²/s)는 확정입니다.
- 운량 단위는 GFS(%)와 LDAPS(0–1 비율)가 다릅니다. 두 모델을 함께 쓸 때 단위를 맞춥니다.

---

## 5. SCADA (학습 기간만 존재)

예측 시점 사용은 모두 **분석용**입니다. 평가 기간(2025년)에는 존재하지 않으므로 입력 피처로 쓸 수 없습니다 (D008).

| 파일 | 변수 | 의미 | 단위 | 단위 근거 | 시간 정의 | 용도 | 관련 이슈 |
|---|---|---|---|---|---|---|---|
| VESTAS | `vestas_wtg01~12_power_kw10m` | 터빈별 10분 출력 | kWh / 10분 | 검증 (6개 합 = 라벨, D007) | 10분 구간 종료 시각 | 파워 커브 추정, 라벨 정합성 | I001, I002 |
| VESTAS | `vestas_wtg01~12_ws` | 터빈 풍속 | m/s | 범위 추정 | 10분 값 | 파워 커브 추정, 예보 편향 분석 | — |
| VESTAS | `vestas_wtg01~12_wd` | 터빈 풍향 | ° (0~360) | 범위 추정 | 10분 값 | 예보 풍향 검증 | — |
| UNISON | `unison_wtg01~05_power_kw10m` | 터빈별 10분 출력 | kWh / 10분 | 검증 | 10분 구간 종료 시각 | 파워 커브 추정, 라벨 정합성 | I003, I004, I005, I018 |
| UNISON | `unison_wtg01~05_ws` | 터빈 풍속 | m/s | 범위 추정 | 10분 값 | 파워 커브 추정 | I014 |
| UNISON | `unison_wtg01~05_wd` | 터빈 풍향 | ° (**−180~180**) | 범위 추정 | 10분 값 | 예보 풍향 검증 | I013, I014 |

---

## 6. 파생 변수 (예측 시점 사용 가능)

입력 데이터에서 만들 수 있는 변수입니다. 원천 변수가 예측 시점에 사용 가능하므로 파생 변수도 사용 가능합니다.

| 파생 변수 | 원천 | 비고 |
|---|---|---|
| 풍속 `sqrt(u² + v²)` | 각 고도 U/V | 격자 평균 전에 계산해야 함 (U/V를 먼저 평균하면 풍속이 작아짐) |
| 풍향 (sin, cos) | 각 고도 U/V | 순환 변수 |
| 허브 높이(117 m) 풍속 | 80 m, 100 m 풍속 (GFS), shear 지수 | 고도 보정 |
| 풍속 세제곱, 파워 커브 변환값 | 허브 풍속 + 실측 파워 커브 (D010) | |
| 공기밀도 `ρ = p / (R_d · T_v)` | LDAPS 기압, 기온, 비습 | 단위 K, Pa (범위 추정이지만 다른 해석의 여지가 없음) |
| 리드타임 | `forecast − data_available` | 12~35시간 |
| 캘린더 (시, 월, 연중 일수의 sin·cos) | `forecast_kst_dtm` | |
| LDAPS–GFS 차이 | 두 모델의 같은 개념 변수 | 운량은 단위 통일 후 |

---

## 7. 남은 확인 사항 (2026-11-30 기준)

| 항목 | 상태 | 근거 |
|---|---|---|
| 테스트 데이터 단위·격자 | 해결 | 학습과 범위·격자·좌표 일치 (D012) |
| GFS `dswrf`, 운량 시간 정의 | 해결 | 공식 문서: 리셋 구간 평균. 원본 유지 (D013) |
| GFS `tp` 시간 정의 | 해결 | 공식 문서 + 데이터 검증: 6시간 리셋 누적. 원본 유지 (D013) |
| GFS `prate` 시간 정의 | 미확정, 원본 유지 | 영향 경미 (D016) |
| LDAPS 복사 시간 정의 (순간값 / 1시간 평균) | 미확정, 원본 유지 | 일사량 최대 13시는 1시간 평균(구간 종료 표기)과 맞음. 트리 모델 기준 영향 경미 (D013과 같은 판단) |

**완료 기준 점검 (3단계)**
- 모든 입력 변수에 예측 시점 사용 여부가 표시됨 → 충족
- 모든 변수의 단위가 공식 문서로 확정됨 (LDAPS: 기상청 문서, GFS: gribstream 카탈로그) → 충족
- 시간 정의가 미확정인 변수 2개(`prate`, LDAPS 복사)는 영향이 경미하다고 판정하여 원본 사용 → 다음 단계 진행에 지장 없음
