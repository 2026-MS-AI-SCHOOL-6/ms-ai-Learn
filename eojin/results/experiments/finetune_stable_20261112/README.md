# finetune_stable_20261112 — 안정적인 U-Net++ Fine-tuning 재검증

목적: 2026-11-11 야간 Fine-tuning 5회가 모두 실패한 원인을 검증하고, 같은 시작점에서 "안정적인 재시작"(A)과 그 위의 Boundary Loss(B)를 공정하게 비교한다. **Test 데이터는 사용하지 않는다.** 결과 요약은 `SUMMARY.md`.

## 폴더
| 경로 | 내용 |
|---|---|
| `code/finetune_stable.py` | 학습 스크립트 (A/B 공통, `--loss`만 다름) |
| `code/boundary_loss.py` | 야간 실험의 경계 가중 Loss를 그대로 복사(원본 sha256 `dcb5ab66…`, import 한 줄만 변경) |
| `code/run_ab.sh` | A → B 순차 실행(A가 OOM/NaN/환경 불일치로 실패하면 B를 시작하지 않음) |
| `code/data_diagnostics.py` | 데이터 읽기 전용 진단 (CPU) |
| `code/compare.py` | Val 전용 사후 비교 (per-image 짝 비교, 경계 분석, 그림) |
| `configs/` | 실험별 전체 설정(JSON) |
| `logs/` | 실행 로그, GPU 사전 점검 |
| `runs/<name>/` | `epochs.csv`, `status.json`, `validation/<epoch>/per_image.csv,summary.json` |
| `checkpoints/<name>/` | `best.pt`(실행 내 Val 최고 Epoch), `last.pt` — 원본 체크포인트는 읽기만 함 |
| `diagnostics/` | 가중치 이동 거리, 데이터 분포·주석·누수 진단 |
| `comparison/` | 비교 JSON·CSV·그림 |
| `results.csv` | 실험별 요약 한 줄씩 |
| `smoke/` | 사전 smoke test 기록(체크포인트는 삭제, 16장 Val이라 점수 의미 없음) |

## 설계 (기록에서 정한 값)
| 항목 | 2026-11-11 야간 FT | 이번 A/B | 근거 |
|---|---|---|---|
| 시작점 | U-Net++ best.pt (Epoch 28) | 동일 | |
| Optimizer 상태 | **새 AdamW** (모멘트 0) | **best.pt의 AdamW 상태 복원**(step 55,978) | best.pt에 optimizer·scheduler·amp_scaler·RNG가 모두 저장되어 있음 |
| AMP scaler | 새로 생성 | best.pt에서 복원 | |
| 최고 학습률 | 3e-5 / 6e-5 | **3.42e-6** | best.pt를 만든 Epoch 28의 학습률(epochs.csv) |
| 최소 학습률 | lr×0.02 | **1e-6** | 원 학습의 eta_min |
| 스케줄 | Epoch 단위 cosine, 워밍업 없음 | **step 단위**: 250 step 선형 워밍업(0.1×→1×) 후 cosine | 원 학습 마지막 2 Epoch의 lr 범위(3.4e-6→1.3e-6)를 다시 따라감 |
| Epoch | 계획 8–10, 실제 4 | **8** (약 70분) | 실험당 90분 제한(88분 내부 예산) |
| Early stopping | patience 4, 기준 = 시작점 | **없음** (모든 Epoch 실행, 실행 내 최고를 best.pt로 저장) | 이전엔 Epoch 4에서 cosine 후반을 못 봄 |
| 데이터 순서·증강 | 원 계획의 Epoch 31– | **동일 (Epoch 31–38)** | 이전 ft01/ft02와 Epoch 1–4 데이터가 완전히 같아 원인 분리 가능 |
| BN | running stats 고정, affine 학습 | 동일 | |
| Loss | ft02 CE+Dice / ft01 경계 α4 r3 | A = CE+Dice, B = 경계 α4 r3 | A↔ft02, B↔ft01은 **학습 절차만 다름** |
| seed / batch / AMP | 2026 / 4 / fp16 | 동일 | |
| 평가 | 공식 Val 1,000장 | 동일 + 시작 전 재현 확인 | |

안전장치: 손실 비유한 값이면 즉시 중단(`non_finite_loss`), CUDA OOM·시간 초과는 `status.json`에 사유 기록 후 종료.

## 진행 상태 (2026-11-12)
- 실험 A: 완료(8 Epoch, 68분).
- 실험 B: **보류**. 사용자 지시("아직 시작하지 않은 실험은 진단 결과 확인 때까지 보류")에 따라 A 실행 중에 `runs/B_boundary_a4_r3_lr3.4e-6/HOLD.txt` 가드를 만들어 시작을 막음. `run_ab.sh`가 B를 호출했지만 GPU 사용 전에 `FileExistsError`로 즉시 종료됨(`status.json`의 failed는 이 가드에 의한 것이며 학습 실패가 아님). 실행 방법은 HOLD.txt 참고.
- 추가 진단: `diagnostics/CONVERGENCE_DIAGNOSIS.md` (추론 전용 Train/Val Loss·J&F 측정 포함).
