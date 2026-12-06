# T11 전처리 전후 비교 및 정합성 검증 리포트

## 1. 테이블 크기 및 결측 현황
- `train_long`: 78,912행 × 85열 (26,304시간 × 3그룹)
- `test_long`: 26,280행 × 84열 (8,760시간 × 3그룹)
- `scada_hourly_wind` (별도 저장, 피처 미혼입): 26,304행 × 9열
- `outage_flags` (별도 저장, 학습 구간만): 78,912행 × 7열
- 학습 기상 피처 결측 셀 총합: 0
- 테스트 기상 피처 결측 셀 총합: 132 (I010 극소 결측)
- 리드타임 범위: 학습 12~35h / 테스트 12~35h

## 2. 정제 처리 건수 (규칙 반영 확인)
- VESTAS SCADA 이상치(`< -50` 또는 `> 5,000`) NaN 처리 (I001): **868건**
- UNISON SCADA 이상치(`> 840`) NaN 처리 (D017): **2건**
- 라벨 설비용량 초과 클리핑 (I007): {'kpx_group_1': 0, 'kpx_group_2': 0, 'kpx_group_3': 38}
- LDAPS 상수 컬럼 제외 (I019): `['surface_0_lsm']`

## 3. 정제 후 SCADA 합 vs 라벨 정합성 (핵심 관계 유지 검증)
- `kpx_group_1`: Pearson 상관 = **0.99984** | 중앙값 비율(라벨/SCADA) = **0.9849**
- `kpx_group_2`: Pearson 상관 = **0.99982** | 중앙값 비율(라벨/SCADA) = **0.9886**
- `kpx_group_3`: Pearson 상관 = **0.99722** | 중앙값 비율(라벨/SCADA) = **0.9993**

## 4. 정지 플래그 집계 (학습 기간 전체, 시간 단위)
- `kpx_group_1`: 전체 정지(`is_full_outage`)=236h | 부분 정지(`is_partial_outage`)=3392h | I026(2024Q4 G3)=0h
- `kpx_group_2`: 전체 정지(`is_full_outage`)=272h | 부분 정지(`is_partial_outage`)=1804h | I026(2024Q4 G3)=0h
- `kpx_group_3`: 전체 정지(`is_full_outage`)=97h | 부분 정지(`is_partial_outage`)=1702h | I026(2024Q4 G3)=2208h
