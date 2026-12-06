# Cycle 2 Workspace (2차 정밀 분석 — 후속 6대 과제 기반)

- **출발 기준선**: Cycle 1 최종 `E016_bayes_global` (Gate A Clean **`0.6560`** / Gate B Clean **`0.6521`**)
- **목표**: 1차 보고서 6장에서 도출된 6대 후속 과제(정지 타임라인·Adversarial Validation·공간장 F5/IDW/착빙 F8·19-분위수 2단계 베이즈 후처리·Direct Smooth-FICR·PyTorch CUDA Neural 다양성)를 1차의 무누수 이중 게이트 + D030 사전 검증 체계 위에서 정밀 구현·검증하여 `0.665 ~ 0.675+` 도약

## 폴더 구조 (Cycle 1과 완전 대칭)
- `reports/` : 2차 분석 정밀 설계서(`cycle2_design_spec.md`), 선행 진단 리포트(`cycle2_diagnostics_report.md`), 2차 최종 기술 보고서 PDF/HTML
- `figures/` : 2차 분석 실측 Figure (300 DPI)
- `metrics/` : 2차 분석 진단 및 실험 JSON (`cycle2_diagnostics.json`, `E017 ~ E021`)
- `oofs/` : 2차 분석 모델별 Gate A / Gate B OOF 파켓
- `submission/` : 2차 최종 제출 파일 (`cycle2_submission.csv`) 및 자동 검증 리포트
