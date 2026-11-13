# HairSeg 종합 기술 보고서 (2026-11-12)

프로젝트 시작부터 2026-11-11 야간 자동 실험 종료(16:57 UTC)까지의 모든 학습·평가 결과를 정리한 보고서입니다. **새 학습·새 추론 없이** 기존 로그·CSV·JSON·저장된 예측 마스크만 읽어 작성했습니다. 기존 파일은 하나도 수정하지 않았습니다.

## 파일 안내
| 파일 | 내용 |
|---|---|
| `index.html` | 브라우저용 시각화 대시보드. 더블클릭하면 열립니다(서버·인터넷 필요 없음, 다크/라이트 전환) |
| `REPORT.md` | 전체 상세 기술 보고서 (A–I 절) |
| `NEXT_EXPERIMENTS.md` | 우선순위별 다음 실험 계획 (승인 전 초안) |
| `assets/charts/c01–c11.png` | 그래프 11개 |
| `assets/cases/*.jpg` | 원본·정답·U-Net++·최종 예측 비교 16건 [Test] |
| `assets/data/analysis.json` | 그룹별 점수, bootstrap CI, Fine-tuning 그룹 분석, 픽셀 분석 집계 |
| `assets/data/pixel_per_image.json` | Test 1,000장 × 4개 모델의 이미지별 픽셀 분석(J, F, 경계 정밀도/재현율, FP/FN, 부위별) |
| `assets/data/cases.json` | 사례 선정 목록과 점수 |

## REPORT.md 목차
0. 핵심 요약
A. 프로젝트 개요 — 목적, MIRO 활용(사양 문서 없음 명시), J&F 0.90의 의미, 현재 격차
B. 데이터셋 분석 — 구성, 형식, 전처리·증강, 분할과 누수, 한계
C. 학습 환경과 모델 구조 — T4 환경, 모델 3종, 하이퍼파라미터, 시간·자원
D. 전체 실험 결과 비교 — Val/Test 구분 표(14행), CI
E. 야간 자동 실험 상세 — Ensemble·TTA, 가중치 0.7/0.3, 임계값 0.55, 후처리, Fine-tuning 5회, 실패 원인(사실/가설 구분), Early stopping, 최종 선택, Test CI
F. 오류 분석 — F < J 이유, 부위별 오류, 조건별 성능, 개선·악화 사례, 데이터셋별 차이, 서비스 실패 유형
G. 시각화 목록
H. 개선 전략 요약
I. 재현 정보와 파일 출처

## 표기 규칙
- **[Val]** = Validation 1,000장, **[Test]** = Test 1,000장. 측정하지 않은 값은 "—".
- ✅ 사실(파일로 확인) · 🔶 가설(검증 안 됨) · 💡 제안.
- 모든 점수: 공식 `eval_methods.py` (MODULE 2.0.0, METRIC jf3-v1, 경계 ±3 px).

## 재생성
분석 스크립트(CPU 전용, 모델 로드 없음): `scripts/analyze.py` → `scripts/charts.py` 순서로 `/anaconda/envs/ML/bin/python`으로 실행. 입력은 `final_eval/**/masks`, `experiments/overnight_20261111/final/final_selected_test_*/masks`, 각 `per_image.csv`, `epochs.csv`, `stage1/results.csv`입니다.
