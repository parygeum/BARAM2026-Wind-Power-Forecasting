# AGENTS.md — BARAM 2026 풍력발전량 예측 프로젝트 협업 규약

이 문서는 `C:\WIndAi` 프로젝트에서 **메인 에이전트(Antigravity)**가 전체 분석·개발·검증을 주도하고, 필요 시 **보조 에이전트(`claude -p`, Claude Code CLI)**와 안전하고 재현 가능하게 협업하기 위한 운영 규약입니다.

> 참고: 기존 `CLAUDE.md`는 워크스페이스에 존재하지 않았으며, 본 `AGENTS.md`가 프로젝트의 단일 에이전트 운영 기준(Single Source of Truth) 역할을 합니다.

---

## 1. 역할 분담 (Lead vs Specialist)

| 구분 | 담당 에이전트 | 핵심 책임 |
|---|---|---|
| **Main Lead (오케스트레이터)** | **Antigravity** | 프로젝트 전체 계획 수립 및 일정 관리, 디렉터리/파이프라인 설계, 전처리·검증 하네스·모델 코드 작성 및 실행, 데이터 누수 감사, 실험 결과 검증, `logs/` 및 `docs/` 최종 갱신, 사용자 보고 및 의사결정 요청 |
| **On-Demand Specialist (보조 협업)** | **`claude -p` (Claude Code CLI)** | 메인 에이전트가 명시적으로 위임하는 **독립적·국소적 작업** 수행: (1) 코드/통계/누수 독립 리뷰(Second Opinion), (2) 물리·기상 도메인 피처 아이디어 및 수식 검증, (3) 오차 분석 리포트 초안·가설 도출, (4) 격리된 유틸리티/테스트 모듈 초안 작성 |

### 협업 원칙
1. **단일 지휘권**: 파일 최종 반영, 실험 채택/기각(`logs/experiment_log.md`), 의사결정 확정(`logs/decision_log.md`)은 반드시 **Antigravity**가 검증 후 수행합니다.
2. **비충돌 편집(Disjoint Ownership)**: `claude -p`를 호출할 때는 원칙적으로 **읽기 전용 분석/리뷰 모드**로 호출하거나, 수정 대상 파일/범위를 단일 파일로 엄격히 제한합니다. 메인 에이전트와 동시에 같은 파일을 수정하지 않습니다.
3. **검증 없는 수용 금지**: `claude -p`가 제안한 코드, 수식, 가설은 메인 에이전트가 실제 데이터·검증 하네스로 재실행/검증한 뒤에만 반영합니다.

---

## 2. `claude -p` 호출 규약 (Windows 환경)

설치 확인 경로: `C:\Users\박근형\.local\bin\claude.EXE` (Claude Code CLI)

### 언제 호출하는가
- **Gate 리뷰**: `preprocess.py`, `metrics.py`, `validate.py` 완성 직후 데이터 누수·시간 정렬·지표 산식 엣지케이스 교차 감사
- **피처/모델 브레인스토밍**: FICR 6%/8% 구간 돌파를 위한 도메인 피처, 손실함수, 후처리 아이디어 2차 검토
- **오차 분석 심층 진단**: 검증 오차 요약표(CSV/MD)를 넘겨 원인 가설 및 다음 단일 실험 제안 요청
- **독립 테스트 작성**: 지표 단위 테스트, 스키마 검증 테스트 초안 생성

### 호출 패턴 (비대화형 Headless)
```powershell
# 1) 읽기 전용 코드/누수 리뷰 (권장 기본 패턴)
claude -p "C:\WIndAi\src\preprocess.py와 logs\decision_log.md를 읽고 (1) 데이터 누수 위험, (2) D001~D019 규칙 위반 여부, (3) 엣지케이스 버그를 파일:라인 근거와 함께 bullet으로 보고하라. 파일은 수정하지 말 것."

# 2) 오차 분석 기반 가설 도출 (구조화 출력)
claude -p "docs\ANALYSIS_PLAN.md와 logs\experiment_log.md, 최근 오차 요약 결과를 검토하고, FICR 개선을 위한 단일 변경 실험 가설 3개를 우선순위와 예상 효과·위험과 함께 제안하라."

# 3) 격리된 테스트/보조 스크립트 초안 (stdout 출력 후 메인이 검토·저장)
claude -p "src\metrics.py의 Score/NMAE/FICR 함수를 검증할 pytest 단위 테스트 코드를 출력하라. 파일은 직접 쓰지 말고 코드 블록만 출력할 것."
```

### 위임 프롬프트 필수 포함 항목
1. **참조할 정확한 파일 경로** (전체 탐색 최소화)
2. **준수할 핵심 제약** (예: D008 누수 경계, D014 LDAPS 공기밀도)
3. **출력 형식** (예: 근거 파일·라인 포함, 수정 금지 여부)

---

## 3. 프로젝트 불변 규칙 (Project Invariants)

모든 에이전트(Antigravity 및 `claude -p`)는 아래 확정 규칙(`logs/decision_log.md` 기준)을 위반할 수 없습니다.

### 3.1 평가 지표 및 최적화 목표 (D001)
- `Score = 0.5 × (1 − NMAE) + 0.5 × FICR` (3개 그룹 단순 평균)
- **평가 대상**: 실측 발전량 ≥ 설비용량 10%인 시간대만 평가 (`kpx_group_1, 2`: 2,160 kWh, `kpx_group_3`: 21,000 kWh의 10% = 2,100 kWh)
- **FICR**: `Σ(실측 × 단가) / Σ(실측 × 4)` (오차율 ≤ 6% → 4, ≤ 8% → 3, 초과 → 0)
- **핵심 병목**: 베이스라인 기준 `1 − NMAE ≈ 0.864`, `FICR ≈ 0.313` → **고출력 시간대의 6%/8% 오차율 경계 돌파**가 최우선 과제.

### 3.2 시간 정렬 및 누수 방지 (D002, D004, D007, D008)
- **시간 정렬**: 라벨 `kst_dtm = t`는 `(t−1h, t]` 1시간 합계이며, 기상 예보 `forecast_kst_dtm = t`와 매칭(KST 기준, 리드타임 12~35시간).
- **가용 시점 경계**: 예측 시점(전날 13:00 KST)에 존재하는 정보만 입력 피처로 사용. 재분석/사후 관측/평가 기간 SCADA는 입력 피처 절대 금지.
- **SCADA 활용 제한**: SCADA는 입력 피처 금지. 파워 커브 추정, 정제/정지 플래그 판별, (사용자 승인 시) 학습 구간 내 1단계 풍속 모델 타깃으로만 사용. **검증 구간 SCADA는 어떤 통계·학습에도 절대 혼입 금지.**
- **통계량 산출 원칙**: 결측 중앙값, 정규화, 파워 커브, 1단계 모델 등 모든 학습 통계는 반드시 **각 폴드의 학습 구간(train fold)에서만** fit.

### 3.3 데이터/물리 확정 규칙 (D012~D019)
- **공기밀도(D014)**: 반드시 **LDAPS** 기압·기온·비습으로 계산(GFS 기압은 지형 차이로 밀도가 4.4% 과대추정됨).
- **운량(D015)**: LDAPS(0–1)와 GFS(0–100%)를 결합하거나 선형/신경망에 넣을 때만 0–1로 통일.
- **GFS 리셋 변수(D013)**: `tp`, `dswrf`, 운량 등은 기본 원본 유지(선형/물리 모델에서 직접 사용 시 재검토).
- **상수·이상치**: `ldaps` `surface_0_lsm` 제외(I019), VESTAS SCADA `< -50` 또는 `> 5,000` NaN(I001), UNISON SCADA `> 840` NaN(D017), UNISON 풍향 `% 360`(I013), UNISON 파워 커브는 **2023Q1–Q3만 사용**(D019, 2023Q4~ 양자화 이슈 I018), 그룹 3 라벨 `> 21,000` 클리핑(I007).
- **라벨/SCADA 계수(D018)**: 라벨 자체는 보정하지 않으며, SCADA 기반 추정치를 라벨 스케일로 변환할 때만 적용(그룹 1: 0.986, 그룹 2: 0.989, 그룹 3: 1.00).

### 3.4 실험 및 기록 규율 (D009)
- **단일 가설 원칙**: 실험 1회 = 가설 1개 = 변경 1개.
- **원본 불변**: `train/`, `test/`, `info.xlsx`, `sample_submission.csv`는 읽기 전용으로 취급하며 절대 수정·덮어쓰기 금지.
- **로그 동기화**:
  - 의사결정 변경 시 → `logs/decision_log.md`
  - 데이터 문제 발견/해결 시 → `logs/data_issue_log.md`
  - 검증 실험 실행 시 → `logs/experiment_log.md`
- **제출 파일 생성**: 반드시 코드로 생성(`utf-8-sig`), 엑셀 재저장 금지, `sample_submission.csv`와 행 수(8,760)·컬럼·`forecast_id`·`forecast_kst_dtm`·결측 0·범위 `[0, 설비용량]` 자동 검증 통과 필수.

---

## 4. 목표 디렉터리 구조 및 환경 정보

### 권장 디렉터리 구조 (점진적 정리)
```text
C:\WIndAi\
├── AGENTS.md                   # 에이전트 협업 규약 (본 문서)
├── docs\
│   └── ANALYSIS_PLAN.md        # 향후 단계별 분석·모델링 실행 계획
├── logs\                       # decision_log.md, data_issue_log.md, experiment_log.md
├── src\                        # 모듈화된 실행 코드
│   ├── config.py               # 경로, 설비용량, 시드, 확정 상수
│   ├── metrics.py              # 공식 Score, NMAE, FICR 및 단위 검증
│   ├── preprocess.py           # 원본 → 정제 long-format 테이블 + SCADA 풍속/정지 플래그
│   ├── features.py             # 물리·시공간·불일치·1단계 풍속 피처 생성
│   ├── validate.py             # 공통 검증 하네스 (2024 holdout + 월 블록 CV + 이중 보고)
│   └── train_predict.py        # 학습·앙상블·제출 파일 생성 및 자동 검증
├── tests\                      # 지표/전처리/누수 단위 테스트
├── artifacts\                  # 전처리 캐시(.parquet), OOF 예측, 피처 중요도, 오차 리포트
├── submissions\                # 버전별 제출 CSV (git ignore 대상)
├── train\  test\  info.xlsx  sample_submission.csv  # 원본 데이터 (읽기 전용)
```

### 로컬 실행 환경 참고
- **사용자 Python**: `C:\Users\박근형\AppData\Local\Python\bin\python.exe` (Python 3.14, `numpy`, `pandas`, `scipy`, `scikit-learn`, `torch`, `openpyxl`, `pyarrow` 설치됨 / `lightgbm`, `xgboost`, `catboost`, `optuna` 미설치 — Stage 0에서 설치 필요)
- **터미널 PATH 주의**: Windows 사용자/시스템 `PATH`에 `C:\Windows\System32` 및 `C:\Windows\System32\WindowsPowerShell\v1.0`이 누락된 경우 에이전트 셸 실행(`run_command`)이 실패하므로 최우선으로 복구 필요.
- **버전 관리**: 현재 `.git` 미초기화 상태 → 코드 작성 전 `git init` 및 대용량 데이터(`.csv`, `.xlsx`, `.parquet`) `.gitignore` 등록 권장.
