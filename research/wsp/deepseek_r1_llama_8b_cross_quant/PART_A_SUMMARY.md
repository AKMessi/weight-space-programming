# Part A: Cross-Quantizer Proof on DeepSeek-R1-Distill-Llama-8B

## Tensor-Level Theorem 1 Across Production Quantizers (`blk.25.ffn_down.weight`)

| Quantizer | Method | Cosine | Collat/Signal | Mixed Blocks | Pure Edit Blocks |
|---|---|---:|---:|---:|---:|
| `bnb_nf4_g64` | `uncond_a0.6` | 0.26048 | 0.043883 | 127006 | 790498 |
| `bnb_nf4_g64` | `sparse64_a1.0` | 0.50725 | 1.014063 | 233467 | 0 |
| `bnb_nf4_g64` | `oblique_a0.35` | 0.55545 | 0.013255 | 43013 | 874476 |
| `bnb_nf4_g64` | `dormant64_scattered` | 0.98834 | 0.120790 | 208895 | 0 |
| `bnb_nf4_g64` | `ba_wsc_64_aligned` | 0.99318 | 0.069496 | 4 | 4092 |
| `bnb_nf4_g64` | `dormant128_scattered` | 0.98833 | 0.121746 | 409599 | 0 |
| `bnb_nf4_g64` | `ba_wsc_128_aligned` | 0.99441 | 0.048680 | 3 | 8189 |
| `bnb_nf4_g64` | `ba_wsc_256_aligned` | 0.99501 | 0.034131 | 7 | 16377 |
| `bnb_fp4_g64` | `uncond_a0.6` | 0.22586 | 0.053747 | 127006 | 790498 |
| `bnb_fp4_g64` | `sparse64_a1.0` | 0.43883 | 1.176179 | 233467 | 0 |
| `bnb_fp4_g64` | `oblique_a0.35` | 0.48909 | 0.012567 | 43013 | 874476 |
| `bnb_fp4_g64` | `dormant64_scattered` | 0.98199 | 0.144801 | 208895 | 0 |
| `bnb_fp4_g64` | `ba_wsc_64_aligned` | 0.98998 | 0.069036 | 4 | 4092 |
| `bnb_fp4_g64` | `dormant128_scattered` | 0.98188 | 0.146615 | 409599 | 0 |
| `bnb_fp4_g64` | `ba_wsc_128_aligned` | 0.99120 | 0.048281 | 3 | 8189 |
| `bnb_fp4_g64` | `ba_wsc_256_aligned` | 0.99182 | 0.033596 | 7 | 16377 |
| `awq_gptq_int4_asym_g128` | `uncond_a0.6` | 0.23781 | 0.093230 | 101569 | 357183 |
| `awq_gptq_int4_asym_g128` | `sparse64_a1.0` | 0.46532 | 1.093267 | 196603 | 0 |
| `awq_gptq_int4_asym_g128` | `oblique_a0.35` | 0.52576 | 0.013219 | 37685 | 421067 |
| `awq_gptq_int4_asym_g128` | `dormant64_scattered` | 0.98458 | 0.143041 | 188415 | 0 |
| `awq_gptq_int4_asym_g128` | `ba_wsc_64_aligned` | 0.98957 | 0.102352 | 4096 | 0 |
| `awq_gptq_int4_asym_g128` | `dormant128_scattered` | 0.98452 | 0.144919 | 323583 | 0 |
| `awq_gptq_int4_asym_g128` | `ba_wsc_128_aligned` | 0.99493 | 0.000018 | 3 | 4093 |
| `awq_gptq_int4_asym_g128` | `ba_wsc_256_aligned` | 0.99495 | 0.000018 | 7 | 8185 |
| `awq_gptq_int3_asym_g128` | `uncond_a0.6` | 0.16231 | 0.127388 | 101569 | 357183 |
| `awq_gptq_int3_asym_g128` | `sparse64_a1.0` | 0.31993 | 1.679157 | 196603 | 0 |
| `awq_gptq_int3_asym_g128` | `oblique_a0.35` | 0.36713 | 0.018247 | 37685 | 421067 |
| `awq_gptq_int3_asym_g128` | `dormant64_scattered` | 0.94914 | 0.245267 | 188415 | 0 |
| `awq_gptq_int3_asym_g128` | `ba_wsc_64_aligned` | 0.95999 | 0.191462 | 4096 | 0 |
| `awq_gptq_int3_asym_g128` | `dormant128_scattered` | 0.94905 | 0.248609 | 323583 | 0 |
| `awq_gptq_int3_asym_g128` | `ba_wsc_128_aligned` | 0.97722 | 0.000018 | 3 | 4093 |
| `awq_gptq_int3_asym_g128` | `ba_wsc_256_aligned` | 0.97736 | 0.000018 | 7 | 8185 |
| `sym_int4_g128` | `uncond_a0.6` | 0.21422 | 0.145173 | 101569 | 357183 |
| `sym_int4_g128` | `sparse64_a1.0` | 0.41973 | 1.299747 | 196603 | 0 |
| `sym_int4_g128` | `oblique_a0.35` | 0.48537 | 0.018183 | 37685 | 421067 |
| `sym_int4_g128` | `dormant64_scattered` | 0.98486 | 0.125740 | 188415 | 0 |
| `sym_int4_g128` | `ba_wsc_64_aligned` | 0.98824 | 0.097101 | 4096 | 0 |
| `sym_int4_g128` | `dormant128_scattered` | 0.98480 | 0.128547 | 323583 | 0 |
| `sym_int4_g128` | `ba_wsc_128_aligned` | 0.99307 | 0.000018 | 3 | 4093 |
| `sym_int4_g128` | `ba_wsc_256_aligned` | 0.99313 | 0.000018 | 7 | 8185 |

## Real PyTorch BitsAndBytes NF4 (`blocksize=64`) Behavioral Results

| Arm | WikiText-2 PPL | MATH-150 Std | MATH-150 Clean-EOS | Hit-Limit | ARC-100 Acc |
|---|---:|---:|---:|---:|---:|
| `baseline` | 19.3360 | 48.67% | 45.33% | 41.3% | 87.0% |
| `oblique_a0.25` | 20.2313 | 46.67% | 44.67% | 44.0% | 89.0% |
| `bawsc64_a0.25` | 19.3805 | 47.33% | 46.00% | 41.3% | 88.0% |
| `ba_wsc_noop_64` | 19.3585 | 46.00% | 43.33% | 43.3% | 92.0% |

## NF4 Paired McNemar Tests

| Comparison | Suite | Delta | Rescued/Broken | p (two-sided) |
|---|---|---:|---:|---:|
| `bawsc64_a0.25` vs `baseline` | MATH-150 EOS | +0.67 pp | 13/12 | 1.0000 |
| `bawsc64_a0.25` vs `baseline` | Pooled-250 Std | -0.40 pp | 21/22 | 1.0000 |
| `bawsc64_a0.25` vs `oblique_a0.25` | MATH-150 EOS | +1.33 pp | 13/11 | 0.8388 |
| `bawsc64_a0.25` vs `oblique_a0.25` | Pooled-250 Std | +0.00 pp | 19/19 | 1.0000 |
| `bawsc64_a0.25` vs `ba_wsc_noop_64` | MATH-150 EOS | +2.67 pp | 10/6 | 0.4545 |
| `bawsc64_a0.25` vs `ba_wsc_noop_64` | Pooled-250 Std | -0.80 pp | 14/16 | 0.8555 |
| `oblique_a0.25` vs `baseline` | MATH-150 EOS | -0.67 pp | 14/15 | 1.0000 |
| `oblique_a0.25` vs `baseline` | Pooled-250 Std | -0.40 pp | 22/23 | 1.0000 |
