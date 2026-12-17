# Day 1 Scale-Up Results: DeepSeek-R1-Distill-Llama-8B

- **Total raw responses audited:** `9334` (`0` errors)
- **Frozen study layers:** `[23, 25, 27]`
- **Frozen dev alphas:** `{'oblique': 0.15, 'bawsc32': 0.25, 'bawsc256': 0.25, 'uncond': 0.8}`

## Held-Out MATH-500-strat150 + Copy-90 + WikiText-2 PPL

| Precision | Arm | N | Std Acc | Clean-EOS | Hit-Lim | Loop | Copy-90 | PPL | McNemar p (EOS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 | `baseline` | 300 | 46.00% | 46.00% | 36.0% | 2.7% | 30.0% | 13.695 | — |
| Q8_0 | `random_matched` | 300 | 49.00% | 48.67% | 36.0% | 2.7% | 27.8% | 13.697 | 0.2559 |
| Q8_0 | `uncond_a0.8` | 300 | 50.00% | 50.00% | 34.7% | 4.7% | 31.1% | 13.875 | 0.1038 |
| Q8_0 | `oblique_res` | 300 | 48.67% | 48.33% | 36.0% | 2.7% | 31.1% | 14.069 | 0.3713 |
| Q8_0 | `bawsc32_res` | 300 | 48.33% | 48.00% | 36.7% | 6.0% | 30.0% | 13.714 | 0.4709 |
| Q8_0 | `bawsc256_res` | 300 | 49.67% | 49.67% | 35.3% | 2.7% | 34.4% | 13.745 | 0.1524 |
| Q4_K_M | `baseline` | 150 | 46.00% | 46.00% | 40.0% | 6.0% | 24.4% | 14.153 | — |
| Q4_K_M | `uncond_a0.8` | 150 | 46.00% | 46.00% | 38.0% | 3.3% | 25.6% | 14.363 | 1.0000 |
| Q4_K_M | `oblique_res` | 150 | 49.33% | 49.33% | 38.7% | 4.7% | 27.8% | 14.523 | 0.4583 |
| Q4_K_M | `bawsc32_res` | 150 | 50.00% | 50.00% | 36.0% | 5.3% | 24.4% | 14.165 | 0.3075 |
| Q4_K_M | `bawsc256_res` | 150 | 50.67% | 50.00% | 36.0% | 3.3% | 25.6% | 14.201 | 0.3771 |
| Q4_K_M | `ba_wsc_noop_256` | 150 | 50.00% | 49.33% | 37.3% | 3.3% | 24.4% | 14.167 | 0.4244 |
| Q4_0 | `baseline` | 150 | 47.33% | 47.33% | 40.7% | 3.3% | 15.6% | 14.497 | — |
| Q4_0 | `uncond_a0.8` | 150 | 50.67% | 50.67% | 39.3% | 2.7% | 12.2% | 14.692 | 0.4731 |
| Q4_0 | `oblique_res` | 150 | 46.67% | 46.67% | 43.3% | 4.0% | 15.6% | 14.889 | 1.0000 |
| Q4_0 | `bawsc32_res` | 150 | 44.67% | 44.67% | 43.3% | 3.3% | 15.6% | 14.541 | 0.5413 |
| Q4_0 | `bawsc256_res` | 150 | 44.00% | 42.67% | 43.3% | 2.0% | 15.6% | 14.564 | 0.2649 |
| Q3_K_M | `baseline` | 150 | 42.67% | 42.00% | 43.3% | 3.3% | 32.2% | 15.167 | — |
| Q3_K_M | `uncond_a0.8` | 150 | 44.00% | 44.00% | 39.3% | 3.3% | 34.4% | 15.367 | 0.7011 |
| Q3_K_M | `oblique_res` | 150 | 46.67% | 46.00% | 40.7% | 5.3% | 32.2% | 15.539 | 0.3449 |
| Q3_K_M | `bawsc32_res` | 150 | 40.67% | 40.67% | 44.7% | 5.3% | 35.6% | 15.181 | 0.8388 |
| Q3_K_M | `bawsc256_res` | 150 | 48.67% | 48.67% | 36.0% | 4.0% | 38.9% | 15.253 | 0.0639 |
| Q3_K_M | `ba_wsc_noop_256` | 150 | 37.33% | 37.33% | 44.7% | 2.7% | 35.6% | 15.190 | 0.2962 |

## Precision x Method Double-Crossover Interaction Tests (100k permutations)

| Contrast | Oblique Drop | BA-WSC Drop | Interaction Delta | p (two-sided) |
|---|---:|---:|---:|---:|
| `bawsc32_res_vs_oblique_Q8_to_Q4_K_M_std` | -2.67 pp | +2.67 pp | +5.33 pp | 0.2308 |
| `bawsc32_res_vs_oblique_Q8_to_Q4_K_M_eos` | -2.00 pp | +3.33 pp | +5.33 pp | 0.2308 |
| `bawsc256_res_vs_oblique_Q8_to_Q4_K_M_std` | -2.67 pp | -1.33 pp | +1.33 pp | 0.8783 |
| `bawsc256_res_vs_oblique_Q8_to_Q4_K_M_eos` | -2.00 pp | -2.00 pp | +0.00 pp | 1.0000 |
| `bawsc32_res_vs_oblique_Q8_to_Q4_0_std` | -5.33 pp | -2.67 pp | +2.67 pp | 0.6203 |
| `bawsc32_res_vs_oblique_Q8_to_Q4_0_eos` | -4.67 pp | -2.00 pp | +2.67 pp | 0.6203 |
| `bawsc256_res_vs_oblique_Q8_to_Q4_0_std` | -5.33 pp | -8.00 pp | -2.67 pp | 0.6549 |
| `bawsc256_res_vs_oblique_Q8_to_Q4_0_eos` | -4.67 pp | -9.33 pp | -4.67 pp | 0.3618 |
| `bawsc32_res_vs_oblique_Q8_to_Q3_K_M_std` | -5.33 pp | -6.67 pp | -1.33 pp | 0.8880 |
| `bawsc32_res_vs_oblique_Q8_to_Q3_K_M_eos` | -5.33 pp | -6.00 pp | -0.67 pp | 1.0000 |
| `bawsc256_res_vs_oblique_Q8_to_Q3_K_M_std` | -5.33 pp | -3.33 pp | +2.00 pp | 0.7683 |
| `bawsc256_res_vs_oblique_Q8_to_Q3_K_M_eos` | -5.33 pp | -3.33 pp | +2.00 pp | 0.7638 |

## Greedy-Perturbation Illusion Test at 8B (Q8_0, temp=0.0)

```json
{
  "baseline": {
    "std_acc": 0.42,
    "clean_eos_acc": 0.42
  },
  "random_matched": {
    "std_acc": 0.4666666666666667,
    "clean_eos_acc": 0.4666666666666667,
    "flip_rate_vs_baseline": 0.14,
    "mcnemar_std": {
      "n": 150,
      "a_acc": 0.42,
      "b_acc": 0.4666666666666667,
      "delta": 0.04666666666666667,
      "rescued_by_b": 14,
      "broken_by_b": 7,
      "both_correct": 56,
      "both_wrong": 73,
      "mcnemar_p_two_sided": 0.18924713134765625
    },
    "mcnemar_eos": {
      "n": 150,
      "a_acc": 0.42,
      "b_acc": 0.4666666666666667,
      "delta": 0.04666666666666667,
      "rescued_by_b": 14,
      "broken_by_b": 7,
      "both_correct": 56,
      "both_wrong": 73,
      "mcnemar_p_two_sided": 0.18924713134765625
    }
  },
  "bawsc256_res": {
    "std_acc": 0.52,
    "clean_eos_acc": 0.5133333333333333,
    "flip_rate_vs_baseline": 0.16666666666666666,
    "mcnemar_std": {
      "n": 150,
      "a_acc": 0.42,
      "b_acc": 0.52,
      "delta": 0.1,
      "rescued_by_b": 20,
      "broken_by_b": 5,
      "both_correct": 58,
      "both_wrong": 67,
      "mcnemar_p_two_sided": 0.004077315330505371
    },
    "mcnemar_eos": {
      "n": 150,
      "a_acc": 0.42,
      "b_acc": 0.5133333333333333,
      "delta": 0.09333333333333334,
      "rescued_by_b": 19,
      "broken_by_b": 5,
      "both_correct": 58,
      "both_wrong": 68,
      "mcnemar_p_two_sided": 0.006610751152038574
    }
  }
}
```

## Theorem 1 (k=32) & Corollary 1 (k=256) Tensor Audit (`blk.25.ffn_down.weight`)

| Method | Q4_0 Cos | Q4_0 Collat | Q4_K_M Cos | Q4_K_M Collat | Q3_K_M Cos | Q3_K_M Collat | Mix-32 | Mix-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `uncond_a0.6` | 0.2668 | 0.9288 | 0.1917 | 2.4135 | 0.1917 | 2.4135 | 1795030 | 228899 |

## Held-Out OOD Generalization (GSM8K-100 & ARC-Challenge-100)

| Precision | Arm | GSM8K-100 Acc | GSM8K Hit-Lim | ARC-100 Acc | ARC Hit-Lim |
|---|---|---:|---:|---:|---:|
| Q8_0 | `baseline` | 69.0% | 0.0% | 88.0% | 7.0% |
| Q8_0 | `random_matched` | 73.0% | 1.0% | 90.0% | 6.0% |
| Q8_0 | `oblique_res` | 76.0% | 1.0% | 86.0% | 10.0% |
| Q8_0 | `bawsc32_res` | 72.0% | 1.0% | 89.0% | 7.0% |
| Q8_0 | `bawsc256_res` | 76.0% | 0.0% | 88.0% | 6.0% |
| Q3_K_M | `baseline` | 72.0% | 0.0% | 84.0% | 8.0% |
| Q3_K_M | `oblique_res` | 64.0% | 1.0% | 86.0% | 8.0% |
| Q3_K_M | `bawsc32_res` | 64.0% | 1.0% | 87.0% | 5.0% |
| Q3_K_M | `bawsc256_res` | 72.0% | 1.0% | 89.0% | 8.0% |

## 8B Quantization Cliff Baseline (cal_math_50 + WikiText-2 PPL)

| Precision | WikiText-2 PPL | cal_math_50 Acc | Hit-Limit | Loop Rate |
|---|---:|---:|---:|---:|
| FP | 13.6805 | — | — | — |
| Q8_0 | 13.6948 | 68.0% | 28.0% | 0.0% |
| Q4_K_M | 14.1531 | 58.0% | 28.0% | 0.0% |
| Q4_0 | 14.4966 | 56.0% | 32.0% | 2.0% |
| Q3_K_M | 15.1674 | 52.0% | 42.0% | 4.0% |
