# DeepLabV3+ vs SAM3 Zero-shot: Test 1,000 images

SAM3 is the zero-shot reference model and DeepLabV3+ is the fine-tuned model. They are different models, so differences are between models, not before and after training.

## Overall scores

| Model | N | J | F | J&F |
|---|---|---|---|---|
| DeepLabV3+ (Fine-tuned) | 1000 | 0.9152 | 0.7826 | 0.8489 |
| SAM3 (Zero-shot reference) | 1000 | 0.8670 | 0.6888 | 0.7779 |

## Selection rules

Cases are illustrative and not a random sample. Each image appears in one category only.

- good, low: highest and lowest mean J&F of the two models.
- average: mean J&F closest to the median of all 1,000 images.
- tight_margin: highest `pad_ratio`, the share of the frame with no photo around the head.
- complex_hair: longest scored ground-truth outline relative to hair area, with hair area at least 10%.
  The dataset has no hairstyle label, so this is an approximation.

## Selected cases

| Category | # | ID | Tags | Padded | DL J | DL F | DL J&F | SAM3 J | SAM3 F | SAM3 J&F | Figure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| good | 1 | celebamask-hq_06993 | - | 30.5% | 0.982 | 0.950 | 0.966 | 0.977 | 0.972 | 0.975 | [image](cases/good/01_celebamask-hq_06993.png) |
| good | 2 | celebamask-hq_15259 | bangs | 24.2% | 0.982 | 0.982 | 0.982 | 0.978 | 0.936 | 0.957 | [image](cases/good/02_celebamask-hq_15259.png) |
| good | 3 | lapa_4037118315_1 | - | 3.4% | 0.979 | 0.995 | 0.987 | 0.948 | 0.950 | 0.949 | [image](cases/good/03_lapa_4037118315_1.png) |
| good | 4 | celebamask-hq_05358 | receding_bald;beard | 2.8% | 0.941 | 0.999 | 0.970 | 0.931 | 0.992 | 0.961 | [image](cases/good/04_celebamask-hq_05358.png) |
| good | 5 | celebamask-hq_09195 | - | 7.0% | 0.952 | 0.995 | 0.973 | 0.939 | 0.976 | 0.957 | [image](cases/good/05_celebamask-hq_09195.png) |
| average | 1 | celebamask-hq_15065 | - | 30.5% | 0.948 | 0.751 | 0.850 | 0.866 | 0.742 | 0.804 | [image](cases/average/01_celebamask-hq_15065.png) |
| average | 2 | celebamask-hq_24872 | - | 30.5% | 0.925 | 0.820 | 0.872 | 0.871 | 0.692 | 0.781 | [image](cases/average/02_celebamask-hq_24872.png) |
| average | 3 | celebamask-hq_23543 | receding_bald | 30.5% | 0.951 | 0.822 | 0.886 | 0.909 | 0.625 | 0.767 | [image](cases/average/03_celebamask-hq_23543.png) |
| average | 4 | celebamask-hq_16850 | - | 26.3% | 0.947 | 0.810 | 0.879 | 0.920 | 0.629 | 0.774 | [image](cases/average/04_celebamask-hq_16850.png) |
| average | 5 | celebamask-hq_18381 | - | 25.2% | 0.931 | 0.885 | 0.908 | 0.877 | 0.616 | 0.747 | [image](cases/average/05_celebamask-hq_18381.png) |
| low | 1 | celebamask-hq_21617 | receding_bald;eyeglasses;beard | 27.2% | 0.733 | 0.598 | 0.665 | 0.000 | 0.000 | 0.000 | [image](cases/low/01_celebamask-hq_21617.png) |
| low | 2 | celebamask-hq_21255 | eyeglasses;beard | 12.7% | 0.617 | 0.294 | 0.455 | 0.355 | 0.245 | 0.300 | [image](cases/low/02_celebamask-hq_21255.png) |
| low | 3 | celebamask-hq_27258 | - | 20.5% | 0.697 | 0.358 | 0.528 | 0.452 | 0.246 | 0.349 | [image](cases/low/03_celebamask-hq_27258.png) |
| low | 4 | lapa_2139464166_0 | - | 11.1% | 0.326 | 0.428 | 0.377 | 0.691 | 0.387 | 0.539 | [image](cases/low/04_lapa_2139464166_0.png) |
| low | 5 | celebamask-hq_25455 | receding_bald | 30.5% | 0.757 | 0.313 | 0.535 | 0.694 | 0.161 | 0.428 | [image](cases/low/05_celebamask-hq_25455.png) |
| tight_margin | 1 | lapa_10942273234_2 | - | 41.5% | 0.825 | 0.522 | 0.674 | 0.818 | 0.409 | 0.614 | [image](cases/tight_margin/01_lapa_10942273234_2.png) |
| tight_margin | 2 | lapa_13611155985_0 | - | 38.6% | 0.978 | 0.972 | 0.975 | 0.951 | 0.888 | 0.919 | [image](cases/tight_margin/02_lapa_13611155985_0.png) |
| tight_margin | 3 | lapa_7050290683_0 | - | 37.3% | 0.902 | 0.830 | 0.866 | 0.836 | 0.661 | 0.748 | [image](cases/tight_margin/03_lapa_7050290683_0.png) |
| tight_margin | 4 | celebamask-hq_24992 | side_face;bangs;beard | 36.1% | 0.920 | 0.713 | 0.817 | 0.905 | 0.646 | 0.775 | [image](cases/tight_margin/04_celebamask-hq_24992.png) |
| tight_margin | 5 | celebamask-hq_11885 | side_face | 35.9% | 0.934 | 0.638 | 0.786 | 0.886 | 0.295 | 0.591 | [image](cases/tight_margin/05_celebamask-hq_11885.png) |
| complex_hair | 1 | celebamask-hq_26640 | bangs;beard | 26.9% | 0.877 | 0.626 | 0.751 | 0.884 | 0.677 | 0.780 | [image](cases/complex_hair/01_celebamask-hq_26640.png) |
| complex_hair | 2 | celebamask-hq_16465 | receding_bald | 30.5% | 0.924 | 0.674 | 0.799 | 0.922 | 0.720 | 0.821 | [image](cases/complex_hair/02_celebamask-hq_16465.png) |
| complex_hair | 3 | lapa_10674159603_0 | - | 0.0% | 0.717 | 0.665 | 0.691 | 0.546 | 0.577 | 0.561 | [image](cases/complex_hair/03_lapa_10674159603_0.png) |
| complex_hair | 4 | celebamask-hq_16464 | eyeglasses | 30.0% | 0.829 | 0.648 | 0.738 | 0.777 | 0.618 | 0.697 | [image](cases/complex_hair/04_celebamask-hq_16464.png) |
| complex_hair | 5 | celebamask-hq_18438 | - | 21.3% | 0.884 | 0.624 | 0.754 | 0.852 | 0.481 | 0.666 | [image](cases/complex_hair/05_celebamask-hq_18438.png) |

Boundary colors: cyan = ground truth, orange = DeepLabV3+, magenta = SAM3. Boundaries are drawn where the official F score counts them; gray regions are not scored.
