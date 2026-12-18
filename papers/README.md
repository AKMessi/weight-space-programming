# Companion Research Papers (Aaryan Kakad, December 2026 — 5-Model, 8-Quantizer Edition)

Both papers are programmatically audited against immutable raw JSON logs in `../research/wsp/` (`python scripts/wsp_verify_papers.py` and `python scripts/wsp_build_pdfs.py`), spanning **5 reasoning models (`0.6B → 8.2B`, 4 architectural families)**, **8 production quantization formats**, **`351` verified WSP runs**, and **`33,741` raw inference responses (`0` errors)**.

## Camera-Ready PDFs
1. [**Paper 1 — The Greedy-Perturbation Illusion and Zero-Gradient Control-Flow Compilation in Weight Space (14 pages)**](Paper1_Greedy_Perturbation_Illusion_and_Zero_Gradient_WSP_Kakad2026.pdf)
   - Sources: [Markdown](paper1_conditional_wsp_and_greedy_illusion.md) · [Typst](typst/paper1_conditional_wsp_and_greedy_illusion.typ) · [arXiv LaTeX](latex/paper1_arxiv.tex)
   - Figures (300 DPI): [Fig 1](figures/p1_fig1_greedy_illusion_and_stochastic.png) · [Fig 2](figures/p1_fig2_universal_layer_anatomy.png) · [Fig 3](figures/p1_fig3_ood_and_cross_arch.png) · [Fig 4](figures/p1_fig4_pareto_ppl_vs_acc.png)

2. [**Paper 2 — The Quantization Cliff of Weight-Space Programming: Universal Hardware-Aligned Block Embedding and Post-Quantization Healing (11 pages)**](Paper2_Quantization_Cliff_and_BA_WSC_Kakad2026.pdf)
   - Sources: [Markdown](paper2_quantization_cliff_and_ba_wsc.md) · [Typst](typst/paper2_quantization_cliff_and_ba_wsc.typ) · [arXiv LaTeX](latex/paper2_arxiv.tex)
   - Figures (300 DPI): [Fig 1](figures/p2_fig1_quant_loop_cliff_3models.png) · [Fig 2](figures/p2_fig2_theorem1_corollary1_3models.png) · [Fig 3 (Cross-Quantizer & Live NF4)](figures/p2_fig5_universal_cross_quantizer_nf4_awq.png) · [Fig 4 (PQ-Healing)](figures/p2_fig3_pq_healing_matrix_qwen3.png) · [Fig 5 (Crossovers & 8B Cor. 1)](figures/p2_fig4_double_crossover_2models.png)

## Shared Assets & Build Commands
- Bibliography: [`references.bib`](references.bib)
- Typst Academic Preprint Template: [`typst/template.typ`](typst/template.typ)
- Recompute 5-model meta-analysis: `python scripts/wsp_meta_analysis.py`
- Rebuild all 9 figures: `python scripts/wsp_generate_all_paper_figures.py`
- Rebuild & verify both PDFs: `python scripts/wsp_build_pdfs.py`
- Audit all 72 claims, 8-quantizer ratios, figures & JSONLs: `python scripts/wsp_verify_papers.py`
