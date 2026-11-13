| 구성 | valid J&F | test J | test F | test J&F | 장당 추론 시간 (test) | 채택 |
|---|---|---|---|---|---|---|
| SAM3 (기준선, zeroshot) | – | 0.867 | 0.688 | 0.777 | – | – |
| B2 단독 | 0.856 | 0.924 | 0.804 | 0.864 | 31 ms | O (최종) |
| B2 + TTA | 0.859 | 0.926 | 0.809 | 0.867 | 121 ms | X |
| B2 + Guided Filter (TTA 없음) | 0.855 | 0.923 | 0.803 | 0.863 | 31 ms | X |
| B2 + TTA + Guided Filter | 0.858 | 0.925 | 0.808 | 0.866 | 123 ms | X |
| B2 + TTA + CascadePSP (fast) | 0.843 | 0.918 | 0.788 | 0.853 | 1638 ms | X |
| B2 + TTA + CascadePSP (full) | 0.831 | 0.911 | 0.770 | 0.841 | 1984 ms | X |

- zeroshot: SAM3 test 점수(학습 없음). SegFormer-B2는 사전학습(ADE20K)에 머리카락 클래스가 없어 출력층을 새로 만들었으므로 제로샷 점수를 낼 수 없음.
- Guided Filter (r, eps): B2 + Guided Filter (TTA 없음) = (2, 0.0001), B2 + TTA + Guided Filter = (2, 0.0001) — val 16조합 중 최고
- 채택 규칙: 앞 단계 대비 val J&F +0.01 이상 & em.compare 유의(95% 범위가 0 위) & 장당 500ms 이하. 최종 조합: B2 단독
- 채택은 val로만 정했고, test는 판정 고정 후 한 번만 채점함.
- 평가 지표·라벨의 한계: CascadePSP 경계는 사진의 명암 경계 위에 더 붙지만(val 경계 위 밝기 변화 104~109, B2 87, 정답 82), 정답 라벨은 머리 덩어리 윤곽을 매끈하게 그려 F(±3px)에서 손해를 본다. 실제 경계를 더 정확히 찾았는지는 이 측정으로 알 수 없다 (boundary_alignment.md).
- 어려운 사진(tags 있음 300장) / 쉬운 사진(700장) test J&F: B2 단독 0.840 / 0.874, B2 + TTA 0.842 / 0.878.
