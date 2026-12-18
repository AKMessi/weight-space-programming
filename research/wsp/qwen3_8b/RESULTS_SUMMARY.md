# Scale-Up Results: qwen3_8b

- **Total raw responses audited:** `5894` (`0` errors)
- **Frozen study layers:** `[26, 28, 30]`
- **Frozen dev alphas:** `{'oblique': 0.45, 'bawsc32': 0.5, 'bawsc256': 0.5, 'uncond': 0.8}`

## Held-Out MATH-500-strat150 + Copy-90 + WikiText-2 PPL

| Precision | Arm | N | Std Acc | Clean-EOS | Hit-Lim | Loop | Copy-90 | PPL | McNemar p (EOS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 | `baseline` | 300 | 22.67% | 21.67% | 78.7% | 4.0% | 71.1% | 9.131 | — |
| Q8_0 | `random_matched` | 300 | 22.33% | 20.67% | 81.3% | 4.7% | 71.1% | 9.139 | 0.6900 |
| Q8_0 | `oblique_res` | 300 | 31.00% | 29.33% | 72.0% | 6.7% | 71.1% | 9.273 | 0.0008 |
| Q8_0 | `bawsc32_res` | 300 | 27.67% | 26.33% | 72.7% | 8.0% | 71.1% | 9.129 | 0.0336 |
| Q8_0 | `bawsc256_res` | 300 | 29.00% | 28.00% | 71.3% | 6.0% | 71.1% | 9.100 | 0.0043 |
| Q4_0 | `baseline` | 150 | 25.33% | 24.00% | 76.0% | 5.3% | 75.6% | 9.578 | — |
| Q4_0 | `oblique_res` | 150 | 35.33% | 33.33% | 66.7% | 4.7% | 75.6% | 9.772 | 0.0026 |
| Q4_0 | `bawsc32_res` | 150 | 29.33% | 28.00% | 72.0% | 8.7% | 75.6% | 9.566 | 0.2379 |
| Q4_0 | `bawsc256_res` | 150 | 32.00% | 31.33% | 68.7% | 4.7% | 75.6% | 9.554 | 0.0127 |
| Q3_K_M | `baseline` | 150 | 22.67% | 17.33% | 82.7% | 10.7% | 75.6% | 9.845 | — |
| Q3_K_M | `oblique_res` | 150 | 28.00% | 27.33% | 72.7% | 12.0% | 75.6% | 10.009 | 0.0003 |
| Q3_K_M | `bawsc32_res` | 150 | 24.67% | 22.67% | 77.3% | 12.7% | 75.6% | 9.847 | 0.0768 |
| Q3_K_M | `bawsc256_res` | 150 | 23.33% | 21.33% | 78.7% | 11.3% | 75.6% | 9.838 | 0.1796 |

## Precision x Method Double-Crossover Interaction Tests (100k permutations)

| Contrast | Oblique Drop | BA-WSC Drop | Interaction Delta | p (two-sided) |
|---|---:|---:|---:|---:|
| `bawsc32_res_vs_oblique_Q8_to_Q4_0_std` | +5.33 pp | +2.67 pp | -2.67 pp | 0.6608 |
| `bawsc32_res_vs_oblique_Q8_to_Q4_0_eos` | +5.33 pp | +1.33 pp | -4.00 pp | 0.4342 |
| `bawsc256_res_vs_oblique_Q8_to_Q4_0_std` | +5.33 pp | +2.67 pp | -2.67 pp | 0.6479 |
| `bawsc256_res_vs_oblique_Q8_to_Q4_0_eos` | +5.33 pp | +3.33 pp | -2.00 pp | 0.7473 |
| `bawsc32_res_vs_oblique_Q8_to_Q3_K_M_std` | -2.00 pp | -2.00 pp | +0.00 pp | 1.0000 |
| `bawsc32_res_vs_oblique_Q8_to_Q3_K_M_eos` | -0.67 pp | -4.00 pp | -3.33 pp | 0.4882 |
| `bawsc256_res_vs_oblique_Q8_to_Q3_K_M_std` | -2.00 pp | -6.00 pp | -4.00 pp | 0.4177 |
| `bawsc256_res_vs_oblique_Q8_to_Q3_K_M_eos` | -0.67 pp | -6.67 pp | -6.00 pp | 0.1629 |

## Corollary 1 Direct Pairwise Tests at 3-Bit Q3_K_M (MATH-150)

| Contrast | Std Delta | Std p | Clean-EOS Delta | Clean-EOS p |
|---|---:|---:|---:|---:|
| `bawsc256_res_vs_baseline_Q3_K_M_math150` | +0.67 pp | 1.0000 | +4.00 pp | 0.1796 |
| `bawsc256_res_vs_bawsc32_res_Q3_K_M_math150` | -1.33 pp | 0.7905 | -1.33 pp | 0.7539 |
| `bawsc256_res_vs_oblique_res_Q3_K_M_math150` | -4.67 pp | 0.1435 | -6.00 pp | 0.0352 |

## Greedy-Perturbation Illusion Test at 8B (Q8_0, temp=0.0)

```json
{
  "baseline": {
    "std_acc": 0.24,
    "clean_eos_acc": 0.19333333333333333
  },
  "random_matched": {
    "std_acc": 0.18,
    "clean_eos_acc": 0.16,
    "flip_rate_vs_baseline": 0.11333333333333333,
    "mcnemar_std": {
      "n": 150,
      "a_acc": 0.24,
      "b_acc": 0.18,
      "delta": -0.06,
      "rescued_by_b": 4,
      "broken_by_b": 13,
      "both_correct": 23,
      "both_wrong": 110,
      "mcnemar_p_two_sided": 0.049041748046875
    },
    "mcnemar_eos": {
      "n": 150,
      "a_acc": 0.19333333333333333,
      "b_acc": 0.16,
      "delta": -0.03333333333333333,
      "rescued_by_b": 3,
      "broken_by_b": 8,
      "both_correct": 21,
      "both_wrong": 118,
      "mcnemar_p_two_sided": 0.2265625
    }
  },
  "bawsc256_res": {
    "std_acc": 0.28,
    "clean_eos_acc": 0.26666666666666666,
    "flip_rate_vs_baseline": 0.16,
    "mcnemar_std": {
      "n": 150,
      "a_acc": 0.24,
      "b_acc": 0.28,
      "delta": 0.04,
      "rescued_by_b": 15,
      "broken_by_b": 9,
      "both_correct": 27,
      "both_wrong": 99,
      "mcnemar_p_two_sided": 0.30745625495910645
    },
    "mcnemar_eos": {
      "n": 150,
      "a_acc": 0.19333333333333333,
      "b_acc": 0.26666666666666666,
      "delta": 0.07333333333333333,
      "rescued_by_b": 13,
      "broken_by_b": 2,
      "both_correct": 27,
      "both_wrong": 108,
      "mcnemar_p_two_sided": 0.00738525390625
    }
  }
}
```

## 8B Quantization Cliff Baseline (cal_math_50 + WikiText-2 PPL)

| Precision | WikiText-2 PPL | cal_math_50 Acc | Hit-Limit | Loop Rate |
|---|---:|---:|---:|---:|
| FP | 9.1142 | — | — | — |
| Q8_0 | 9.1306 | 22.0% | 80.0% | 2.0% |
| Q4_K_M | 9.2570 | 34.0% | 70.0% | 6.0% |
| Q4_0 | 9.5781 | 32.0% | 70.0% | 10.0% |
| Q3_K_M | 9.8453 | 20.0% | 84.0% | 6.0% |
