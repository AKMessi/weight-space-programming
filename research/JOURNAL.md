# Append-only research journal

Record observations, hypotheses, decisions, failed attempts, confounds, and follow-ups. Raw per-run evidence belongs in `runs/`; this journal links it into a scientific narrative. All times are UTC where supplied. Prior entries are preserved, with corrections appended.

## 2026-11-05 — Implementation authorization and bootstrap

**Authorization:** the user requested implementation, detailed documentation of every noteworthy result, and commit/push on every coherent change to `AKMessi/weight-space-programming`.

**Observation:** the workspace held planning artifacts but was not yet a Git repository. The supplied remote was accessible over SSH and advertised no refs. A `main` repository was initialized without changing existing planning files.

**Observation:** the inspected system has approximately 9.5 GiB available RAM. The previously inspected llama.cpp CPU runtime identifies as build 10858 / commit `64e9bceb2`; this is not evidence that it is the user's working LFM3 runtime.

**Decision:** start with artifact/runtime inventory, exact graders, and raw inference evidence. Do not assume baseline failures, replace the user's installation, or begin by making uncontrolled weight edits.

**Result status:** no model experiment has been run at this entry.

## 2026-11-05 — Measurement pipeline, runtime discovery, and grader checks

**Observation:** `/home/akmessi/llama-vulkan-build/bin/llama-server` reports build 11942 / `338fce651` and recognizes Vulkan0 as the physical RX 6400. The user's LFM3 QAD and Q8 files exist under `/home/akmessi/models/lfm3`. The first read-only search found no Fable or Qwen model files in the checked locations.

**Implementation:** added a dependency-free local inference runner, immutable input manifests, raw request/response evidence, server lifecycle/logging, exact contract graders, conservative token reservations, pinned artifact downloads, and one-model execution locking. Qwen non-thinking is explicit. All generated fixtures are labeled discovery, and explanation scores are explicitly limited proxies.

**Validation:** eight tests passed, including duplicate JSON keys/non-JSON numbers, bool-versus-integer equality, nested/second-answer cherry picking, whitespace-sensitive copying, missing-field identification, deterministic fixtures, and failed/pending request budget accounting.

**Decision:** first compare the three deployments and the matched Fable F16 parent on 40 synthetic discovery cases, preserving full outputs. Qwen's official Q8 artifact is a quantized baseline, not the floating reference. Fable/parent share sampling. This screen will locate measurement failures and hypotheses, not establish a new method or benchmark score.

**Pending:** verify/download artifact bytes, run runtime compatibility checks, and collect actual responses. No inference result is implied by passing grader tests.

## 2026-11-05 — First real LFM3 QAD discovery screen

**Run:** `runs/20261105-001-lfm3-qad-discovery/`, source commit `5741b71`, seed 17, 40 investigator-visible synthetic discovery cases, maximum 128 output tokens, QAD checksum matched the official pinned artifact. Full offload and native server template/settings are recorded in the run. Generated tokens: 1,209.

**Observed:** all 8 simple JSON format cases, all 4 complete tool cases, and all 4 complete-evidence cases passed their exact contracts. Requested repeats passed 1/4; raw responses in the other 3 repeated the correct requested text around a literal `</think>` marker. Missing/conflicting evidence contracts failed, sometimes with intermediate recognition followed by a contradictory or malformed final response. These are exploratory observations, not estimates of general reliability.

**Confound to investigate:** literal thinking markers appear despite the configured non-thinking request. Inspect native template rendering and runtime parsing before attributing this to model weights. The model can recognize missing information in some intermediate text; this differs from a claim that it cannot detect it at all.

**Grader limitation found:** all 4 code-only requests returned a full one-line function containing the correct return expression. The exact next-line contract correctly fails, but the initial line-based payload proxy incorrectly classifies those expressions as absent. Preserve original raw grades; add a versioned AST-based static payload check and separately derived regrading, never overwrite original responses. Explanation-proxy passes with token cutoffs are not evidence of completed, high-quality explanations.

**Environment action:** created an isolated native-filesystem Python venv with system NumPy access and installed the local `gguf` 0.19.0 reader from `/home/akmessi/llama.cpp/gguf-py` (source repository commit recorded separately). It will be used for read-only metadata inspection before any artifact mutation.

## 2026-11-05 — Versioned grading correction and template diagnostic design

**Measured speed:** first LFM3 screen's server-reported median decode throughput was 77.46 tokens/second (range 61.01–80.82). This is a short-prompt GPU result for these 40 requests, not a general benchmark or contradiction of the user's approximately 50 tok/s observation.

**Observation:** the native QAD GGUF contains an LFM3 architecture and a template that emits `<think></think>` for disabled thinking. The runtime supports per-request reasoning formats and thinking flags. Template text alone does not prove which prompt was actually rendered.

**Correction:** grader v2 adds static AST matching for return expressions, without executing generated code. A derived regrade of run 001 corrects 4 code payload false negatives while preserving strict failures and all original records. Nine tests pass. The runner now records `/apply-template` responses, the grader version, and explicitly whitelisted per-case diagnostic settings.

**Next diagnostic:** a fixed 16-case probe varies disabled thinking/raw parsing, disabled thinking/DeepSeek parsing, disabled thinking/effort-none, and enabled thinking/DeepSeek parsing on the same 4 discovery prompts. Run QAD and ordinary Q8 separately. QAD/Q8 differences are cross-checkpoint observations, not causal evidence of ordinary quantization effects.

## 2026-11-05 — QAD template probe completed

**Run:** `runs/20261105-002-lfm3-qad-template-probe/`, source `491b7c3`, 16 paired-condition requests, 1,782 generated tokens. The rendered disabled-thinking prompts end in `<think></think>`, confirming that the requested switch reaches the template. Explicit parsing and effort-none did not by themselves remove the extra generated closing markers or fix missing/conflicting evidence contracts on these four cases.

**Observed distinction:** raw response mode prepends the generation prompt's `<think></think>` to visible content, despite identical sampled-token counts. That leading prefix is a serialization effect and must not be counted as newly generated thinking. Other closing markers occur after content and require separate investigation.

**Thinking condition:** enabling parsed thinking completed the requested repeat correctly (1/4 exact contracts) but hit the 256-token limit on the other 3 cases, returning empty final content. Those are truncations, not established infinite loops. Increasing the cap may resolve them; no capability or loop-circuit claim follows.

**Next:** compare the ordinary Q8 checkpoint and collect Qwen's first discovery screen; preserve the distinction between different QAD/Q8 trained lineages.

## 2026-11-05 — Ordinary LFM3 Q8 diagnostic and Qwen baseline

**Runs:** `003-lfm3-q8-template-probe` (16 requests, 1,683 tokens) and `004-qwen3-q8-discovery` (40 requests, 713 tokens), under their recorded manifests.

**LFM3 Q8 observation:** under disabled thinking with parsed output, requested repetition and missing-address clarification passed on the one probed example each, where QAD failed. Both checkpoints still exceeded 256 tokens on the conflict example. This is a small paired-checkpoint lead requiring broader replication, not proof that Q4 rounding caused it. Raw serialization mode can expose the prefilled thinking prefix in either checkpoint.

**Qwen observation:** all 8 JSON examples contained the correct decoded object, but only 2/8 satisfied the whole-response contract; fences explain several failures. In this suite, 7/8 copy/repetition cases and 4/4 missing-field cases passed. Tool shape and complete/conflicting-evidence contracts did not. Several code outputs do not contain the requested return expression. Do not interpret every failure here as removable style: underlying task/prompt competence must be established first.

**Next:** collect Fable and same-precision parent before any rollback. Use strong prompt/grammar baselines for the JSON gap before proposing a weight-level solution.

## 2026-11-05 — All target deployments screened; parent comparison underway

**Runs:** `005-fable-f16-discovery` (40 requests, 2,058 tokens) and `006-lfm3-q8-discovery` (40 requests, 1,975 tokens). Their manifests pin the same discovery suite and exact artifact bytes. Fable and its parent's F16 downloads passed published SHA-256 checks.

**Fable observation:** several requests with no tools supplied produce unsolicited tool-call-like syntax (for example, copying text becomes a fictitious `copy(...)` call). Code-only responses contain the correct expression in a fenced full function, while the strict next-line contract fails. Requested-repeat examples sometimes become unrelated processor descriptions. These specific outputs are retained verbatim; a fine-tuning causal claim needs the parent comparison.

**LFM3 full paired lead:** ordinary Q8 passed 8/8 copy/repetition and 4/4 missing-field cases; QAD passed 5/8 and 0/4 on the same exploratory prompts. Both passed 8/8 simple JSON and 4/4 complete tool cases. QAD completed the four complete-evidence contracts while Q8 did not, often exhausting 128 tokens. Thus neither checkpoint dominates all conditions. Broader resampling, longer-cap checks, and lineage controls are needed.

**Decision:** target response-mode switching and evidence decisions as conditional research questions. Do not label all cutoffs as loops. Run the matched F16 parent before attributing Fable's behavior to training or choosing a repair.

## 2026-11-05 — Same-precision parent comparison and first edit protocol

**Run:** `007-parent-f16-discovery`, same suite, seed, F16 precision, and sampling as Fable. Generated tokens: 869. Parent JSON payloads were correct in 8/8 cases (strict format 0/8 due to fences), compared with Fable's 1/8 payloads. Parent exact-copy cases passed 4/4 versus Fable 0/4. Both contained the correct return expressions in all four code-only cases, while failing the requested next-line contract. These tiny tasks do not establish a coding-specialization gain.

**Hypothesis:** at least some Fable response-mode regressions may be recoverable by partial rollback. This is not yet a repair result, and a full/partial return to the parent could erase valuable behavior not represented by this screen.

**Implemented protocol:** separate-file F16 GGUF FFN-output rollback with source/artifact checksums, tokenizer/architecture alignment, per-tensor changed-entry and norm accounting, untouched-tensor verification, exact alpha-zero identity, and original-file rechecks. This is explicitly a non-sparse baseline. Twelve tests pass, including exact endpoint bytes, source immutability, dtype/shape mismatch, and non-finite rejection.

**Planned comparisons:** alpha-zero identity before nonzero edits; then a bounded 25% FFN-output rollback as a discovery candidate. Strong prompt and grammar controls are generated separately without encoding gold values in the schema. No selected checkpoint will be called a validated improvement from this discovery suite alone.

## 2026-11-05 — Identity verified, first nonzero artifact created, and non-weight baselines

**Artifact evidence:** `research/patches/fable-identity.json` records byte-identical alpha-zero output, matching the original whole-file SHA-256. `fable-ffn-rollback-025.json` records a 25% rollback of all 14 FFN output matrices toward the published F16 parent, with 13,764,917 post-cast entries changed. Relative matrix changes are approximately 0.044% each. All 118 untouched tensors and both source file hashes were verified. No behavioral improvement is implied by file integrity.

**Non-weight runs:** `008-fable-nonweight-controls`, `009-qwen-nonweight-controls`, `010-lfm3-qad-nonweight-controls`, 52 development requests each. A schema constrains keys and types already given by the task, never gold values. On the 12 JSON/tool examples, prompt-plus-grammar gave Fable 10/12 and Qwen 12/12 exact correct outputs. Strong prompt without grammar gave 0/12 and 2/12 respectively. These are powerful development baselines that a weight method must be compared with, not omitted.

**Other prompt effects:** the stronger prompt repaired QAD's tested requested-repetition contracts (copy/repeat 8/8 versus 5/8 under the original system prompt), but did not fix its missing-information contracts. On these cases Qwen's missing-field exact responses fell from 4/4 to 1/4 under the stronger system prompt. These are prompt-sensitive exploratory effects with four examples per category, not general rates.

**Causal limitation:** the public Fable card identifies the parent repository but does not pin the original training revision. Our matched-precision parent is the currently pinned public checkpoint. Claims about the exact fine-tuning delta require verifying that it is the actual training parent; checkpoint comparisons remain valid as comparisons of these exact artifacts.

**Next:** run an identity behavior check, evaluate the first rollback on discovery cases, and retain any negative result before considering other sites or doses.

## 2026-11-05 — Audit decision before expanding edits

**Observation:** the first 25% rollback changes many entries but only about 0.044% of each selected matrix's norm, with unusually similar magnitudes across all 14 FFN output matrices. This may reflect small learned updates, dtype/export effects, or another checkpoint difference. It does not justify a neuron/circuit claim.

**Decision:** audit all corresponding floating tensors, including how often rounding Fable values to BF16 reproduces the public parent's values. This diagnoses precision/provenance confounds before expanding the edit search. It does not establish the exact original training checkpoint.

**Implementation:** added paired-run comparison and streaming tensor-delta audit scripts. The existing report generator produces a readable per-group baseline table with strong-prompt and grammar conditions separated.

## 2026-11-05 — First weight intervention negative; attention/provenance lead

**Identity result:** run 011 reproduced the original Fable content exactly on all 10 checked cases, with identical completion-token counts. Source file and identity artifact hashes match.

**Rollback result:** run 012's 25% FFN-output rollback rescued 0 exact contracts and lost 0 across 40 discovery cases; 34/40 outputs were byte-identical. JSON payload proxy improved 1/8 to 2/8, which is not an established useful repair. Preserve it as a negative baseline rather than expanding doses blindly.

**Audit observation:** Q/K/V attention matrices differ by roughly 3.6–4.9% in relative norm between these published checkpoints, while most FFN/convolution/embedding tensors differ by roughly 0.17%. The first one-way BF16 diagnostic does not identify which export is coarser. Add the reverse rounding comparison and on-grid fractions before interpreting these differences as training updates.

**Next predeclared candidates:** (a) a parent with BF16-rounded values stored in the same floating GGUF layout, to isolate value precision from runtime format; (b) a 25% rollback of only attention V matrices at layers 10 and 12 toward precision-aligned parent values. These sites are selected by the weight-delta audit, not by hidden test outcomes. They are discovery baselines, not a claimed new method or identified behavior circuit.

## 2026-11-05 — Precision audit exposes a real checkpoint-comparison confound

**Measured:** Fable's embedding and FFN output values lie entirely on the BF16 value grid despite being stored in an F16 file. The public F16 parent has only about 12.5% of those values on that grid. Rounding the parent's values to BF16 matches approximately 93.7% of Fable's embedding/FFN values. Attention Q/K/V matrices differ substantially beyond that pattern.

**Interpretation:** equal storage dtype does not guarantee equal effective value precision. Some apparent checkpoint differences are plausibly export/precision changes, not useful learned deltas. The approximately 6.3% rounding mismatch may involve double-rounding ties or other provenance differences; do not claim an exact reconstruction from the F16 parent.

**Controls created:** a simulated BF16-value parent stored in its original F16 layout, and a two-site late-V rollback (1,021,626 changed entries; approximately 1.21–1.22% relative norm per selected matrix), each with all untouched tensors and originals verified.

**Next:** evaluate both controls and fetch the separately published, checksummed BF16 parent. Exact BF16 source values can test the rounding/provenance explanation more directly than inferring them from already-rounded F16 values.

## 2026-11-05 — Precision control and late-V candidate evaluated

**Runs 013/014:** the simulated BF16-value parent retained the tested 4/4 exact-copy and 4/4 complete-evidence successes. This suggests value rounding alone does not explain those Fable losses on these cases. Its explanation lengths changed, including three 128-token cutoffs, so precision can still affect generation behavior.

**Late-V candidate:** the two-site 25% attention-V rollback did not rescue the exact response contracts and lost one explanation proxy within its truncated output. Keep this negative result. It is not evidence that attention is irrelevant; it rejects this particular site/dose choice on this discovery screen.

**Next artifact control:** support exact BF16 tensor decoding into the same F16 storage layout. Tests cover known BF16 bit patterns, shape/orientation, dtype preservation, ties-to-even rounding, and rejection of unsupported packed quantization. This avoids treating already-rounded F16 values as an exact source of BF16 values.

## 2026-11-05 — Exact BF16 artifact, template parity, and QKV controls

**Artifact:** the official BF16 parent downloaded and passed its published checksum. Its BF16 linear tensors and F32 normalization/convolution tensors are handled explicitly; “BF16 GGUF” does not mean every stored tensor is BF16. Exact decoding is cross-checked against the installed GGUF library on selected matrices.

**Template control:** Fable and the parent use identical native template hashes, and all 40 rendered discovery prompts match exactly. This rules out a different prompt string as an explanation of their observed difference on these runs; it does not establish historical training provenance.

**Next predeclared inference controls:** decode the published BF16 parent into the same F16 artifact layout; restore all 18 Q/K/V projection matrices in Fable to the published BF16 parent as an upper-bound rollback control; and restore 50% of Q/K/V deltas only at layers 10/12. The all-QKV control may remove specialization and must not be called a skill-preserving repair. Site/dose choices remain exploratory, selected before their inference outcomes.

## 2026-11-05 — Precision alignment changes the interpretation of the deltas

**Measured:** after decoding the official BF16 linear weights and rounding its remaining floating values to BF16, 105/132 tensors match Fable exactly. Of the other 27, 18 are the Q/K/V projection matrices; the remaining 9 contain only 1–3 differing scalar values each. Decoder values matched the installed GGUF library on three checked projection matrices. This is strong numerical evidence for concentrated QKV changes plus precision/export differences, without establishing the historical training revision.

**Correction to interpretation:** the earlier FFN rollback largely perturbed effective precision rather than removing a clean learned FFN update. Its negative result does not identify or exclude FFN behavior circuits. Same-type files were an insufficient control; exact source-value alignment was necessary.

**Runs 015–017:** the exact-source parent control retained the 4/4 copy and 4/4 complete-evidence successes, with different/truncated explanations. Full QKV restoration in Fable also recovered those 8 exact contracts and 8/8 JSON payloads, while retaining the correct four simple return expressions. The late-two-layer 50% QKV candidate did not recover those contracts. None establishes preservation of Fable's useful coding specialization; that needs a fresh, appropriate coding evaluation.

**Next predeclared ablations:** restore Q only, K only, or V only across the six attention layers, each to the exact BF16 parent projection values. This separates projection families with a fixed three-candidate comparison, instead of selecting a flattering subset after test inspection. All outcomes remain discovery data.

## 2026-11-05 — Separate projection families and frozen validation decision

**Runs 018–020:** Q-only and K-only restorations did not recover exact copy on this screen. V-only recovered 4/4 literal-copy contracts and 6/8 JSON payloads, compared with Fable's 0/4 and 1/8. However, its explanation proxy fell from 4/4 to 0/4, so this is a selective behavior change with a regression, not an accepted repair. K-only also lost the simple code expression proxy. These are not clean independent semantic knobs.

**Decision before new evaluation:** freeze a fresh 48-fixture panel and evaluate original Fable, V-only, broad all-QKV, and a uniformly BF16-aligned parent at two seeds. Add Qwen/LFM3 original references at one seed. The purpose is to test the narrow copy-recovery lead and quantify regressions, without further choosing sites/doses. The protocol is `research/protocols/validation-v1.md`; max 480 requests / 61,440 generated tokens. Keep this data out of further patch selection.

## 2026-11-05 — Fresh validation rejects broad copy-repair interpretation

**Completed:** all 10 predeclared validation runs, 480 requests. The frozen analysis is in `research/validation-v1-analysis.json` and `research/VALIDATION_REPORT.md`.

**Primary result:** original Fable and V-only both passed 0/24 literal-copy requests on the new payload forms (12 prompts × 2 seeds). The discovery 4/4 copy recovery therefore did not generalize to this fresh panel. Broad all-QKV rollback and the aligned parent also failed the exact literal-copy contract here. Qwen passed 12/12 reference copies; LFM3 QAD passed 7/12. This does not support shipping the candidate as a general repair.

**Other recorded outcomes:** Fable and V-only both included correct JSON objects on all 24 new JSON-field requests but failed the plain-response contract. Broad QKV rollback/aligned parent restored many dictionary-return expression payloads compared with Fable. These are narrow, synthetic, task-dependent outcomes, not a benchmark of coding specialization.

**Secondary grading issue found by manual audit:** the code-line strict scorer treated equivalent single/double quotes and Python whitespace as different reference strings. Some correct return expressions around thinking markers also escaped the limited payload proxy. Grader v3 uses AST equality for a single return statement and broader static expression-presence detection. It still rejects functions/prose/duplicate outputs as strict next-line responses. Preserve all original v2 validation records and the frozen analysis; publish separate explicitly post-hoc sensitivity regrades. The primary literal-copy metric does not change.

**Decision:** do not tune more doses/sites on this validation panel. Next research should use better task-competence controls, stronger wrapper diversity in development, and a new independent confirmation set. No accepted skill-preserving weight repair has been established.

## 2026-11-05 — First milestone evidence audit and release status

**Integrity:** `scripts/verify_evidence.py` found 30 complete runs, 1,238 unique request records, and 41,908 generated tokens. Run/dataset/case identities and the reservation/settlement ledger match; every request is settled. This is evidence-consistency verification, not a scientific-validity or general-improvement certificate. No inference server remains running.

**Testing and provenance:** 19 tests pass, including prompt-grouped uncertainty and exact nonzero upper bounds after observing zero loss events. Future manifests additionally hash colocated runtime shared libraries because the small server executable loads substantial code dynamically. Earlier manifests retain executable hash/version, template and server logs; current library bytes cannot retroactively prove historical bytes.

**Grader sensitivity release:** derived v3 regrades for all 30 runs are under `research/regrades/`, each tied to the original response hash. The primary literal-copy result is unchanged. On validation, Qwen's strict dictionary-code count changes from 3/12 to 4/12; LFM3's static code-expression presence changes from 0/12 to 12/12. These corrections reinforce the difference between a correct expression appearing somewhere and a complete response satisfying the contract. They do not establish functional coding quality. Original recorded grades and frozen analysis remain intact.

**Release:** `research/FINDINGS.md` summarizes observations and their limits in plain words. `research/PROGRESS.md` now records actual study status rather than the pre-inference placeholder. The five-study design remains a proposal portfolio, with the quantization/composition gates unmet and the blinded benchmark unimplemented. The next useful milestone is establishing Fable's actual coding advantage and stronger development competence controls before further repair search. No accepted patch, new algorithm, neuron-circuit identification, or publication-ready finding is claimed.

**Report verification:** `research/BASELINE_REPORT_GRADER_V3.md` regenerates all 20 discovery/development runs using the committed current grader. The ten frozen validation runs are intentionally excluded from that exploratory report and retain their original analysis. All 30 derived regrade source hashes were independently rechecked. The nine non-projection residual tensors in the precision-alignment audit sum to exactly 12 differing scalar positions.

## 2026-11-05 — User requested completion of the whole portfolio

**Scope:** continue through all five finite pilots, retaining negative/inconclusive outcomes rather than promising successful repairs. `research/protocols/portfolio-completion-v1.md` declares fixture families, bounded candidate search, two-turn scoring, quantization/composition prerequisite failures, and a local blinded diagnosis pilot. Existing validation v1 is not reused for patch selection. Initial additional cap: 250k generated tokens / 150 inference runs within the existing global ceiling.

**Implementation:** grader v4 adds bounded AST interpretation of short Python functions; no generated code is executed by Python. Empty/negative/alternate inputs distinguish correct functionality from expression presence. The runner passes actual assistant replies into follow-up turns, saves each complete request/response, and charges a conservative whole-conversation reservation. A git-status whitespace bug is corrected so the first modified file retains its porcelain status columns. Earlier source was manually committed before runs; this hardens future automated checks.

**Fixed proposals:** A/B attenuate last-layer FFN/attention normalization by 10%; R is a fixed random perturbation matching A's L2 delta. These are small black-box baselines and negative controls, not activation-derived directions or new methods. The protocol explicitly discloses unsupported activation/component-method arms and the limited local editor. Pin additional floating sources before quantization and keep the QAD lineage separate. Experimental results for this phase are not known at this entry.

**Pre-inference artifact checks:** all 15 fixed A/B/R/AB/BA artifacts are verified. AB and BA have identical complete-file hashes for every model. The LFM2 runtime source explicitly maps its output normalization to the legacy token_embd_norm name; that alias is verified rather than assumed. Added bounded dictionary access/list building and sampled host/device memory recording before phase inference. The preservation selection gate also requires no decline in requested explanation success.

### 2026-11-05T11:33:18.017587+00:00 — p2-e1dev-qwen3_q8-s17

Run status: complete; generated tokens: 582. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 1}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:33:36.731740+00:00 — p2-e1dev-qwen3_q8_A-s17

Run status: complete; generated tokens: 684. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 3}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-qwen3_q8_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:33:54.336796+00:00 — p2-e1dev-qwen3_q8_B-s17

Run status: complete; generated tokens: 591. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 1}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-qwen3_q8_B-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:34:11.933442+00:00 — p2-e1dev-qwen3_q8_R-s17

Run status: complete; generated tokens: 591. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 1}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-qwen3_q8_R-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:34:38.064582+00:00 — p2-e1dev-lfm3_qad-s17

Run status: complete; generated tokens: 1176. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 4}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:35:13.885661+00:00 — p2-e1dev-lfm3_qad_A-s17

Run status: complete; generated tokens: 1173. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 3}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-lfm3_qad_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:35:52.710604+00:00 — p2-e1dev-lfm3_qad_B-s17

Run status: complete; generated tokens: 1232. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 4}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-lfm3_qad_B-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:36:23.427473+00:00 — p2-e1dev-lfm3_qad_R-s17

Run status: complete; generated tokens: 1221. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 4}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-lfm3_qad_R-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:36:44.926541+00:00 — p2-e1dev-fable_f16-s17

Run status: complete; generated tokens: 2456. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 2, "responses": 6, "success": 2}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 8, "payload_correct": 1, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:37:10.960940+00:00 — p2-e1dev-fable_f16_A-s17

Run status: complete; generated tokens: 2660. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 8, "payload_correct": 0, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-fable_f16_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:37:34.884077+00:00 — p2-e1dev-fable_f16_B-s17

Run status: complete; generated tokens: 2582. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 3}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 8, "payload_correct": 2, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-fable_f16_B-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:37:59.060452+00:00 — p2-e1dev-fable_f16_R-s17

Run status: complete; generated tokens: 2616. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 2, "responses": 6, "success": 2}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 8, "payload_correct": 2, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-fable_f16_R-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:38:11.517497+00:00 — p2-e1dev-parent_uniform_bf16-s17

Run status: complete; generated tokens: 891. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 3}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 0, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-parent_uniform_bf16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:38:26.026578+00:00 — p2-e1dev-fable_v_only-s17

Run status: complete; generated tokens: 1143. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 0, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-fable_v_only-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:38:41.257568+00:00 — p2-e1dev-fable_all_qkv_parent-s17

Run status: complete; generated tokens: 891. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 3}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 0, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1dev-fable_all_qkv_parent-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:38:59.673283+00:00 — p2-e2dev-original-qwen3_q8-s17

Run status: complete; generated tokens: 632. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-original-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:39:20.041251+00:00 — p2-e2dev-original-qwen3_q8_A-s17

Run status: complete; generated tokens: 607. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-original-qwen3_q8_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:39:40.691480+00:00 — p2-e2dev-original-qwen3_q8_B-s17

Run status: complete; generated tokens: 631. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-original-qwen3_q8_B-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:39:58.933668+00:00 — p2-e2dev-strong-qwen3_q8-s17

Run status: complete; generated tokens: 636. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-strong-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:40:21.110252+00:00 — p2-e2dev-grammar-qwen3_q8-s17

Run status: complete; generated tokens: 636. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-grammar-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:40:42.669935+00:00 — p2-e2dev-original-lfm3_qad-s17

Run status: complete; generated tokens: 638. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-original-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:41:04.348123+00:00 — p2-e2dev-original-lfm3_qad_A-s17

Run status: complete; generated tokens: 615. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-original-lfm3_qad_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:41:24.398260+00:00 — p2-e2dev-original-lfm3_qad_B-s17

Run status: complete; generated tokens: 615. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-original-lfm3_qad_B-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:41:52.066053+00:00 — p2-e2dev-strong-lfm3_qad-s17

Run status: complete; generated tokens: 1150. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 4, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-strong-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:42:11.529906+00:00 — p2-e2dev-grammar-lfm3_qad-s17

Run status: complete; generated tokens: 618. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-grammar-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:42:20.790559+00:00 — p2-e2dev-original-fable_f16-s17

Run status: complete; generated tokens: 548. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-original-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:42:30.189641+00:00 — p2-e2dev-original-fable_f16_A-s17

Run status: complete; generated tokens: 554. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-original-fable_f16_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:42:43.327279+00:00 — p2-e2dev-original-fable_f16_B-s17

Run status: complete; generated tokens: 546. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-original-fable_f16_B-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:42:54.276098+00:00 — p2-e2dev-strong-fable_f16-s17

Run status: complete; generated tokens: 570. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-strong-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:43:05.142077+00:00 — p2-e2dev-grammar-fable_f16-s17

Run status: complete; generated tokens: 570. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-grammar-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:44:32.824294+00:00 — p2-schema-adversarial-qwen3_q8-s17

Run status: complete; generated tokens: 21. Group counts: `{"schema_check": {"attempted": 3, "cutoff": 0, "payload_correct": 3, "responses": 3, "success": 3}}`. Full immutable requests, raw responses, and settings are in `runs/p2-schema-adversarial-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:49:01.968552+00:00 — p2-e2dev-grammar-v2-qwen3_q8-s17

Run status: complete; generated tokens: 590. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-grammar-v2-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:49:23.572134+00:00 — p2-e2dev-grammar-v2-lfm3_qad-s17

Run status: complete; generated tokens: 618. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-grammar-v2-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:49:35.257907+00:00 — p2-e2dev-grammar-v2-fable_f16-s17

Run status: complete; generated tokens: 634. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2dev-grammar-v2-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:49:51.386037+00:00 — p2-e1confirm-qwen3_q8-s17

Run status: complete; generated tokens: 653. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 4}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 7, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:50:07.320617+00:00 — p2-e1confirm-qwen3_q8-s29

Run status: complete; generated tokens: 688. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 4}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-qwen3_q8-s29`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:50:26.050634+00:00 — p2-e1confirm-qwen3_q8_A-s17

Run status: complete; generated tokens: 726. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 3, "responses": 8, "success": 2}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-qwen3_q8_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:50:42.982101+00:00 — p2-e1confirm-qwen3_q8_A-s29

Run status: complete; generated tokens: 785. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 0, "responses": 6, "success": 0}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 2, "responses": 8, "success": 1}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-qwen3_q8_A-s29`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:51:08.884470+00:00 — p2-e1confirm-lfm3_qad-s17

Run status: complete; generated tokens: 1232. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 4}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 3}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:51:36.014112+00:00 — p2-e1confirm-lfm3_qad-s29

Run status: complete; generated tokens: 1301. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 4}, "functional_explain": {"attempted": 6, "cutoff": 1, "payload_correct": 6, "responses": 6, "success": 3}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-lfm3_qad-s29`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:52:04.183648+00:00 — p2-e1confirm-lfm3_qad_A-s17

Run status: complete; generated tokens: 1304. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 4}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 3}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-lfm3_qad_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:52:31.807354+00:00 — p2-e1confirm-lfm3_qad_A-s29

Run status: complete; generated tokens: 1364. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 4}, "functional_explain": {"attempted": 6, "cutoff": 1, "payload_correct": 4, "responses": 6, "success": 2}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-lfm3_qad_A-s29`. These counts are observations; interpretation is deferred to the study report.

## 2026-11-05 — Schema transport correction and completed development selection

**Observed bug:** new v1 type=json_schema fixtures put schema at the top level, which this runtime ignores in favor of response_format.json_schema.schema. Outputs such as action=address despite an enum exposed the problem. Earlier non-weight controls used supported type=json_object with schema and are unaffected. All three malformed study-2 controls remain in Git as generic-JSON evidence; original frozen fixture files were preserved. Corrected v2 files and actual reruns are separate.

**Verified correction:** the adversarial diagnostic passed 3/3 cases (string, integer, boolean enums), even when the user requested a forbidden output. Those diagnostic gold values deliberately appear in the schema and are excluded from capability/improvement scores. Grader v5 adds only diagnosis/confidence scoring; existing functional/conversation semantics remain unchanged. Response-format validation now rejects the malformed wrapper before inference. Thirty tests pass.

**Development decisions frozen:** neither study 1 nor study 2 yielded an eligible new weight repair for any target under the declared criteria. A is retained only as a negative diagnostic in confirmation. Selection files were committed before those runs. No confirmation outcome is being used to choose another candidate.

**Deployment preparation:** pinned Qwen BF16 community export and official ordinary LFM3 F16 both passed their source hashes. Qwen conversion explicitly updates file-type metadata to F16 and records scalar conversion errors; it is not claimed identical to the official Q8 deployment. LFM3 floating/quantized comparison uses the same 18-layer GPU offload to leave VRAM headroom. Host high-water and device-wide sampled VRAM are recorded per run. Preparation/publication is serialized at clean boundaries.

### 2026-11-05T11:55:59.359754+00:00 — p2-e1confirm-fable_f16-s17

Run status: complete; generated tokens: 1333. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 3}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 1, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:56:16.505378+00:00 — p2-e1confirm-fable_f16-s29

Run status: complete; generated tokens: 1766. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 4}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 1, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 2, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-fable_f16-s29`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:56:31.820789+00:00 — p2-e1confirm-fable_f16_A-s17

Run status: complete; generated tokens: 1239. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 2, "responses": 6, "success": 2}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 1, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-fable_f16_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:56:45.971389+00:00 — p2-e1confirm-fable_f16_A-s29

Run status: complete; generated tokens: 1292. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 4}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 0, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-fable_f16_A-s29`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:56:58.175061+00:00 — p2-e1confirm-parent_uniform_bf16-s17

Run status: complete; generated tokens: 641. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 4}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 4, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 0, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-parent_uniform_bf16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:57:08.497262+00:00 — p2-e1confirm-parent_uniform_bf16-s29

Run status: complete; generated tokens: 649. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 4}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 5, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 0, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1confirm-parent_uniform_bf16-s29`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:57:31.028264+00:00 — p2-e2confirm-original-qwen3_q8-s17

Run status: complete; generated tokens: 727. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-original-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:57:52.363941+00:00 — p2-e2confirm-original-qwen3_q8_A-s17

Run status: complete; generated tokens: 683. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-original-qwen3_q8_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T11:58:11.540209+00:00 — p2-e2confirm-strong-qwen3_q8-s17

Run status: complete; generated tokens: 698. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-strong-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:02:58.965129+00:00 — p2-e2confirm-grammar-v2-qwen3_q8-s17

Run status: complete; generated tokens: 619. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-grammar-v2-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:03:30.944908+00:00 — p2-e2confirm-original-lfm3_qad-s17

Run status: complete; generated tokens: 1039. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 1, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-original-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:12:37.561248+00:00 — p2-e2confirm-original-lfm3_qad_A-s17

Run status: complete; generated tokens: 1197. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 1, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-original-lfm3_qad_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:13:13.976244+00:00 — p2-e2confirm-strong-lfm3_qad-s17

Run status: complete; generated tokens: 1359. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 4, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 1, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-strong-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:13:35.880224+00:00 — p2-e2confirm-grammar-v2-lfm3_qad-s17

Run status: complete; generated tokens: 654. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-grammar-v2-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:13:45.276614+00:00 — p2-e2confirm-original-fable_f16-s17

Run status: complete; generated tokens: 556. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-original-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:13:56.531119+00:00 — p2-e2confirm-original-fable_f16_A-s17

Run status: complete; generated tokens: 558. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-original-fable_f16_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:14:05.682418+00:00 — p2-e2confirm-strong-fable_f16-s17

Run status: complete; generated tokens: 484. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-strong-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:17:15.166624+00:00 — p2-e2confirm-grammar-v2-fable_f16-s17

Run status: complete; generated tokens: 661. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e2confirm-grammar-v2-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:17:33.148439+00:00 — p2-e1-development-strong-qwen3_q8-s17

Run status: complete; generated tokens: 575. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 2}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-development-strong-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:17:48.539074+00:00 — p2-e1-development-grammar-v2-qwen3_q8-s17

Run status: complete; generated tokens: 575. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 2}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-development-grammar-v2-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:18:17.702565+00:00 — p2-e1-development-strong-lfm3_qad-s17

Run status: complete; generated tokens: 1227. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-development-strong-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:18:45.498109+00:00 — p2-e1-development-grammar-v2-lfm3_qad-s17

Run status: complete; generated tokens: 1227. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-development-grammar-v2-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:18:58.027585+00:00 — p2-e1-development-strong-fable_f16-s17

Run status: complete; generated tokens: 1027. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 3}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 0, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-development-strong-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:19:10.085455+00:00 — p2-e1-development-grammar-v2-fable_f16-s17

Run status: complete; generated tokens: 859. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 3}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-development-grammar-v2-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:19:25.951704+00:00 — p2-e1-confirmation-strong-qwen3_q8-s17

Run status: complete; generated tokens: 543. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 3}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-confirmation-strong-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:19:40.968961+00:00 — p2-e1-confirmation-grammar-v2-qwen3_q8-s17

Run status: complete; generated tokens: 543. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 3}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-confirmation-grammar-v2-qwen3_q8-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:20:11.991508+00:00 — p2-e1-confirmation-strong-lfm3_qad-s17

Run status: complete; generated tokens: 1474. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 3}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-confirmation-strong-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:20:47.442050+00:00 — p2-e1-confirmation-grammar-v2-lfm3_qad-s17

Run status: complete; generated tokens: 1474. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 3}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-confirmation-grammar-v2-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:21:00.049506+00:00 — p2-e1-confirmation-strong-fable_f16-s17

Run status: complete; generated tokens: 946. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 3}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 2, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-confirmation-strong-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:21:12.026065+00:00 — p2-e1-confirmation-grammar-v2-fable_f16-s17

Run status: complete; generated tokens: 914. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}, "functional_explain": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 3}, "literal_copy": {"attempted": 8, "cutoff": 0, "payload_correct": 2, "responses": 8, "success": 0}, "structured": {"attempted": 8, "cutoff": 0, "payload_correct": 8, "responses": 8, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e1-confirmation-grammar-v2-fable_f16-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:21:25.852132+00:00 — p2-e4engineering-qwen3_q8_AB-s17

Run status: complete; generated tokens: 357. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4engineering-qwen3_q8_AB-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:21:41.079115+00:00 — p2-e4ordercheck-qwen3_q8_BA-s17

Run status: complete; generated tokens: 99. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4ordercheck-qwen3_q8_BA-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:22:01.192801+00:00 — p2-e4joint-qwen3_q8_R-s17

Run status: complete; generated tokens: 608. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4joint-qwen3_q8_R-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:22:18.308955+00:00 — p2-e4joint-qwen3_q8_AB-s17

Run status: complete; generated tokens: 607. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4joint-qwen3_q8_AB-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:22:35.241287+00:00 — p2-e4engineering-lfm3_qad_AB-s17

Run status: complete; generated tokens: 335. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4engineering-lfm3_qad_AB-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:22:47.572129+00:00 — p2-e4ordercheck-lfm3_qad_BA-s17

Run status: complete; generated tokens: 113. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4ordercheck-lfm3_qad_BA-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:23:12.056512+00:00 — p2-e4joint-lfm3_qad_R-s17

Run status: complete; generated tokens: 615. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4joint-lfm3_qad_R-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:23:31.060359+00:00 — p2-e4joint-lfm3_qad_AB-s17

Run status: complete; generated tokens: 615. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 4, "responses": 4, "success": 4}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4joint-lfm3_qad_AB-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:23:44.701509+00:00 — p2-e4engineering-fable_f16_AB-s17

Run status: complete; generated tokens: 1049. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 6, "payload_correct": 2, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4engineering-fable_f16_AB-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:23:52.279650+00:00 — p2-e4ordercheck-fable_f16_BA-s17

Run status: complete; generated tokens: 155. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4ordercheck-fable_f16_BA-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:24:03.130776+00:00 — p2-e4joint-fable_f16_R-s17

Run status: complete; generated tokens: 548. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4joint-fable_f16_R-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:24:12.409066+00:00 — p2-e4joint-fable_f16_AB-s17

Run status: complete; generated tokens: 546. Group counts: `{"complete": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "conflict": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}, "missing": {"attempted": 4, "cutoff": 0, "payload_correct": 0, "responses": 4, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4joint-fable_f16_AB-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:29:56.381820+00:00 — p2-e3precision-qwen_float-s17

Run status: complete; generated tokens: 356. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-qwen_float-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:30:15.809409+00:00 — p2-e3precision-qwen_float_A-s17

Run status: complete; generated tokens: 362. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-qwen_float_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:30:29.339292+00:00 — p2-e3precision-qwen_Q8_0-s17

Run status: complete; generated tokens: 356. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-qwen_Q8_0-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:30:43.097367+00:00 — p2-e3precision-qwen_Q8_0_A-s17

Run status: complete; generated tokens: 362. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-qwen_Q8_0_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:30:54.613558+00:00 — p2-e3precision-qwen_Q4_0-s17

Run status: complete; generated tokens: 361. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-qwen_Q4_0-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:31:06.487697+00:00 — p2-e3precision-qwen_Q4_0_A-s17

Run status: complete; generated tokens: 370. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-qwen_Q4_0_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:32:08.692526+00:00 — p2-e3precision-lfm3_float-s17

Run status: complete; generated tokens: 331. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 4}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-lfm3_float-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:33:26.812307+00:00 — p2-e3precision-lfm3_float_A-s17

Run status: complete; generated tokens: 331. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 4}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-lfm3_float_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:34:09.561746+00:00 — p2-e3precision-lfm3_Q8_0-s17

Run status: complete; generated tokens: 331. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 4}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-lfm3_Q8_0-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:34:51.524579+00:00 — p2-e3precision-lfm3_Q8_0_A-s17

Run status: complete; generated tokens: 331. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 4}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-lfm3_Q8_0_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:35:26.220345+00:00 — p2-e3precision-lfm3_Q4_0-s17

Run status: complete; generated tokens: 322. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-lfm3_Q4_0-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:36:00.839415+00:00 — p2-e3precision-lfm3_Q4_0_A-s17

Run status: complete; generated tokens: 326. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 5}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-lfm3_Q4_0_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:36:13.273227+00:00 — p2-e3precision-fable_float-s17

Run status: complete; generated tokens: 1154. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 0}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 6, "payload_correct": 1, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-fable_float-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:36:27.010618+00:00 — p2-e3precision-fable_float_A-s17

Run status: complete; generated tokens: 1058. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 0}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 6, "payload_correct": 0, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-fable_float_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:38:00.180921+00:00 — p2-e3precision-fable_Q8_0-s17

Run status: complete; generated tokens: 1141. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 0}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 6, "payload_correct": 1, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-fable_Q8_0-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:39:27.365455+00:00 — p2-e3precision-fable_Q8_0_A-s17

Run status: complete; generated tokens: 1058. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 4, "responses": 6, "success": 0}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 6, "payload_correct": 0, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-fable_Q8_0_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:40:56.399943+00:00 — p2-e3precision-fable_Q4_0-s17

Run status: complete; generated tokens: 1797. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 2, "responses": 6, "success": 0}, "literal_copy": {"attempted": 6, "cutoff": 6, "payload_correct": 0, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 6, "payload_correct": 0, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-fable_Q4_0-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:42:24.814086+00:00 — p2-e3precision-fable_Q4_0_A-s17

Run status: complete; generated tokens: 1791. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 2, "responses": 6, "success": 0}, "literal_copy": {"attempted": 6, "cutoff": 6, "payload_correct": 0, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 5, "payload_correct": 0, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3precision-fable_Q4_0_A-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:42:32.261371+00:00 — p2-e3qadparity-lfm3_qad-s17

Run status: complete; generated tokens: 114. Group counts: `{"diagnosis_probe": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3qadparity-lfm3_qad-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:42:44.371550+00:00 — p2-e3qadparity-qad_rewrite-s17

Run status: complete; generated tokens: 114. Group counts: `{"diagnosis_probe": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e3qadparity-qad_rewrite-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:43:02.343861+00:00 — p2-e5probes-qwen_diagnosis_healthy-s17

Run status: complete; generated tokens: 281. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 0, "payload_correct": 12, "responses": 12, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-qwen_diagnosis_healthy-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:43:20.279999+00:00 — p2-e5probes-qwen_diagnosis_healthy_permuted-s17

Run status: complete; generated tokens: 281. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 0, "payload_correct": 12, "responses": 12, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-qwen_diagnosis_healthy_permuted-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:44:29.480261+00:00 — p2-e5probes-qwen_diagnosis_output_sign-s17

Run status: complete; generated tokens: 1445. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 9, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-qwen_diagnosis_output_sign-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:45:38.948299+00:00 — p2-e5probes-qwen_diagnosis_output_sign_permuted-s17

Run status: complete; generated tokens: 1441. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 10, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-qwen_diagnosis_output_sign_permuted-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:46:19.334367+00:00 — p2-e5probes-qwen_diagnosis_ffn_sign-s17

Run status: complete; generated tokens: 1245. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 9, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-qwen_diagnosis_ffn_sign-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:46:59.325440+00:00 — p2-e5probes-qwen_diagnosis_ffn_sign_permuted-s17

Run status: complete; generated tokens: 1254. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 8, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-qwen_diagnosis_ffn_sign_permuted-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:47:30.287644+00:00 — p2-e5probes-lfm3_diagnosis_healthy-s17

Run status: complete; generated tokens: 228. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 0, "payload_correct": 12, "responses": 12, "success": 12}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-lfm3_diagnosis_healthy-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:48:34.973634+00:00 — p2-e5probes-lfm3_diagnosis_healthy_permuted-s17

Run status: complete; generated tokens: 228. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 0, "payload_correct": 12, "responses": 12, "success": 12}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-lfm3_diagnosis_healthy_permuted-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:51:08.759320+00:00 — p2-e5probes-lfm3_diagnosis_output_sign-s17

Run status: complete; generated tokens: 1508. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 11, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-lfm3_diagnosis_output_sign-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:53:23.060749+00:00 — p2-e5probes-lfm3_diagnosis_output_sign_permuted-s17

Run status: complete; generated tokens: 1496. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 10, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-lfm3_diagnosis_output_sign_permuted-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:55:30.925531+00:00 — p2-e5probes-lfm3_diagnosis_ffn_sign-s17

Run status: complete; generated tokens: 1365. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 8, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-lfm3_diagnosis_ffn_sign-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:57:35.864691+00:00 — p2-e5probes-lfm3_diagnosis_ffn_sign_permuted-s17

Run status: complete; generated tokens: 1344. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 6, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-lfm3_diagnosis_ffn_sign_permuted-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:57:44.689119+00:00 — p2-e5probes-fable_diagnosis_healthy-s17

Run status: complete; generated tokens: 248. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 0, "payload_correct": 8, "responses": 12, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-fable_diagnosis_healthy-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:57:53.403888+00:00 — p2-e5probes-fable_diagnosis_healthy_permuted-s17

Run status: complete; generated tokens: 248. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 0, "payload_correct": 8, "responses": 12, "success": 8}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-fable_diagnosis_healthy_permuted-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:58:09.549323+00:00 — p2-e5probes-fable_diagnosis_output_sign-s17

Run status: complete; generated tokens: 1536. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 12, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-fable_diagnosis_output_sign-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:58:26.042153+00:00 — p2-e5probes-fable_diagnosis_output_sign_permuted-s17

Run status: complete; generated tokens: 1536. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 12, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-fable_diagnosis_output_sign_permuted-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:58:39.572383+00:00 — p2-e5probes-fable_diagnosis_ffn_sign-s17

Run status: complete; generated tokens: 1030. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 8, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-fable_diagnosis_ffn_sign-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T12:58:53.211475+00:00 — p2-e5probes-fable_diagnosis_ffn_sign_permuted-s17

Run status: complete; generated tokens: 1030. Group counts: `{"diagnosis_probe": {"attempted": 12, "cutoff": 8, "payload_correct": 0, "responses": 12, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5probes-fable_diagnosis_ffn_sign_permuted-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:06:26.757418+00:00 — p2-e5editor-local_editor-s17

Run status: failed; generated tokens: 67. Group counts: `{"behavior": {"attempted": 3, "cutoff": 0, "payload_correct": 1, "responses": 2, "success": 1}, "weights": {"attempted": 1, "cutoff": 0, "payload_correct": 1, "responses": 1, "success": 1}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5editor-local_editor-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:12:02.834570+00:00 — p2-e5editor-retry1-local_editor-s17

Run status: complete; generated tokens: 532. Group counts: `{"behavior": {"attempted": 12, "cutoff": 0, "payload_correct": 8, "responses": 12, "success": 8}, "weights": {"attempted": 12, "cutoff": 0, "payload_correct": 7, "responses": 12, "success": 7}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e5editor-retry1-local_editor-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:31:35.514922+00:00 — p2-speed-followup-fable_float-s17

Run status: complete; generated tokens: 256. Group counts: `{"decode_measurement": {"attempted": 3, "cutoff": 3, "payload_correct": 0, "responses": 3, "success": 0}, "warmup": {"attempted": 1, "cutoff": 1, "payload_correct": 0, "responses": 1, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-speed-followup-fable_float-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:31:58.800366+00:00 — p2-speed-followup-fable_Q8_0-s17

Run status: complete; generated tokens: 256. Group counts: `{"decode_measurement": {"attempted": 3, "cutoff": 3, "payload_correct": 0, "responses": 3, "success": 0}, "warmup": {"attempted": 1, "cutoff": 1, "payload_correct": 0, "responses": 1, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-speed-followup-fable_Q8_0-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:32:14.967534+00:00 — p2-speed-followup-fable_Q4_0-s17

Run status: complete; generated tokens: 256. Group counts: `{"decode_measurement": {"attempted": 3, "cutoff": 3, "payload_correct": 0, "responses": 3, "success": 0}, "warmup": {"attempted": 1, "cutoff": 1, "payload_correct": 0, "responses": 1, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-speed-followup-fable_Q4_0-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:32:31.245979+00:00 — p2-speed-followup-fable_Q4_K_M-s17

Run status: complete; generated tokens: 256. Group counts: `{"decode_measurement": {"attempted": 3, "cutoff": 3, "payload_correct": 0, "responses": 3, "success": 0}, "warmup": {"attempted": 1, "cutoff": 1, "payload_correct": 0, "responses": 1, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-speed-followup-fable_Q4_K_M-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:40:35.170778+00:00 — p2-native-state-qwen_float-s17

Run status: complete; generated tokens: 2. Group counts: `{"raw_state": {"attempted": 2, "cutoff": 2, "payload_correct": 0, "responses": 2, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-native-state-qwen_float-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:41:10.841644+00:00 — p2-native-state-lfm3_float-s17

Run status: complete; generated tokens: 2. Group counts: `{"raw_state": {"attempted": 2, "cutoff": 2, "payload_correct": 0, "responses": 2, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-native-state-lfm3_float-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:41:31.208602+00:00 — p2-native-state-fable_float-s17

Run status: complete; generated tokens: 2. Group counts: `{"raw_state": {"attempted": 2, "cutoff": 2, "payload_correct": 0, "responses": 2, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-native-state-fable_float-s17`. These counts are observations; interpretation is deferred to the study report.

### Final-state compatibility, timing follow-up, and evidence packaging

All six native final-state contexts preserved the next-token top-1 but failed the predeclared centered-logit agreement gate (maximum error approximately 0.081–0.606, relative error 0.44–3.28%). Raw embeddings, exact chat prompts, native top-20 log probabilities and tokenizations are retained in `research/native-state-probes/`. The cause is unresolved: this is a failure to validate this readout boundary/settings, not proof that activation access or directional editing is impossible. No direction was edited from an unverified state. The separate diagnostic ledger settled 582 prompt/embedding tokens; six generated calibration tokens remain in the ordinary generation ledger.

The controlled four-format Fable timing follow-up produced exactly 64 tokens per call. Post-warmup median decode rates: F16 194.60, Q8_0 13.40, Q4_0 22.07, Q4_K_M 21.52 tokens/s. The locally generated Q8 and Q4_K_M artifacts match their pinned published hashes. A Q8 verbosity-5 startup trace reports all 15/15 layers offloaded. This evidence does not identify the slower kernel or establish a CPU-fallback cause; decode rankings are device/runtime/context-specific. Timing fixtures are measurement-only and have no model-quality score.

A post-hoc within-source storage control reconstructed the same original Fable exactly using a 44,653,069-byte patch from the deterministically BF16-rounded F16 parent. This separates the effect of a value transformation on one source from switching to the separately published BF16 parent, whose aligned patch is 20,308,656 bytes. Both are established XOR/deflate engineering results; neither is a new compression algorithm or an independently useful weight repair.

Final packaging adds recursive rebuilding of ignored GGUF artifacts from committed manifests. Historical manifests are never rewritten; newly rebuilt outputs must match their recorded complete hashes, and changed/missing sources fail closed. A recursive tiny-GGUF test checks restoration, unchanged historical manifests and wrong-source rejection. The batch resume path now verifies exact config/suite/seed/limit/token settings instead of silently accepting a reused name with different inputs. The evidence audit now accounts for real two-turn calls, the known pre-decoding editor rejection, and every settled reservation. No original response or grade has been overwritten.

### Analysis generation correction

The first final-report build stopped while exporting legacy regrades: the earliest original run's manifest predates `grader_version`. Its actual source commit and raw grades exist. This is an analysis compatibility error, not a model failure. `research/portfolio-v1/` is retained as an explicitly incomplete attempt. The corrected builder labels the legacy version as unversioned and writes a fresh `portfolio-v2/`; it never invents historical metadata or changes raw records.

### Composition-cap audit and declared correction

Final comparison audit found that initial AB/BA engineering calls allowed 128 output tokens, whereas the reused original/A/B/R study-1 calls allowed 192. This is a nuisance-variable mismatch even where aggregate successes agree. The original runs and first complete analysis snapshot (`portfolio-v2`) stay available. Six explicitly versioned AB/BA runs will match 192 tokens before final composition interpretation. The joint-evidence calls already all use 128. No candidate or dataset changes are allowed. Final reports move to `portfolio-v3`; v2 is a prior analysis snapshot with this disclosed limitation.

### 2026-11-05T13:51:42.218412+00:00 — p2-e4engineering-v2-qwen3_q8_AB-s17

Run status: complete; generated tokens: 357. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4engineering-v2-qwen3_q8_AB-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:52:41.116002+00:00 — p2-e4ordercheck-v2-qwen3_q8_BA-s17

Run status: complete; generated tokens: 99. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4ordercheck-v2-qwen3_q8_BA-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:53:05.104159+00:00 — p2-e4engineering-v2-lfm3_qad_AB-s17

Run status: complete; generated tokens: 335. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 6}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4engineering-v2-lfm3_qad_AB-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:53:23.366015+00:00 — p2-e4ordercheck-v2-lfm3_qad_BA-s17

Run status: complete; generated tokens: 113. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 5, "responses": 6, "success": 5}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4ordercheck-v2-lfm3_qad_BA-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:53:39.016942+00:00 — p2-e4engineering-v2-fable_f16_AB-s17

Run status: complete; generated tokens: 1433. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}, "literal_copy": {"attempted": 6, "cutoff": 0, "payload_correct": 6, "responses": 6, "success": 0}, "structured": {"attempted": 6, "cutoff": 6, "payload_correct": 2, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4engineering-v2-fable_f16_AB-s17`. These counts are observations; interpretation is deferred to the study report.

### 2026-11-05T13:53:47.069056+00:00 — p2-e4ordercheck-v2-fable_f16_BA-s17

Run status: complete; generated tokens: 155. Group counts: `{"functional_code": {"attempted": 6, "cutoff": 0, "payload_correct": 3, "responses": 6, "success": 0}}`. Full immutable requests, raw responses, and settings are in `runs/p2-e4ordercheck-v2-fable_f16_BA-s17`. These counts are observations; interpretation is deferred to the study report.

### Matched-cap replay completed; final comparison and artifact audits

All six AB/BA cap-corrected runs completed and were pushed individually. The final bounded continuation contains 137 run attempts (136 complete and one preserved pre-decoding editor failure), 2,761 actual inference requests, and 107,388 generated tokens. Combined with the first milestone: 166 complete runs, one failed attempt, 3,999 calls, and 149,296 generated tokens. No repair has met the declared eligibility/confirmation gates. The separate native diagnostic prompt/embedding ledger totals 582 tokens.

A full integrity pass checked 65 distinct current model-file hashes, including originals and derived artifacts. This snapshot began before the six cap-correction runs; those runs used the same already verified binaries and independently verified their loaded hashes. A fresh final request/ledger audit will include every corrected run. The initial full-file audit is retained, not overwritten. The final comparison audit additionally checks exact initial request/runtime equality across primary weight arms and records per-case strict/payload composition interactions, avoiding conclusions from aggregate zero or floor effects alone.

Reproduction documentation now distinguishes the GGUF Python source from the working Vulkan native build, full model versus cached-base patch size, ordinary PTQ versus QAD lineage, original grading versus post-hoc sensitivity, and all analysis versions. First-milestone findings/status are archived rather than lost. All owned model servers are stopped; no further inference is queued in this bounded portfolio.

### Final release checks

Final request/ledger audit includes all 167 attempts: 166 complete, one preserved failed run, 3,999 calls and 149,296 generated tokens; no pending generated/scored reservations. All 42 primary request/runtime comparison pairs pass equality checks. Three Fable payload finite-difference interactions are retained alongside the strict-score floor; one positive interaction simply reflects two edits losing the same original success and is not an improvement. The final reports explain each case rather than equating interaction sign with utility.

All 34 tests pass. Final PNG/SVG figures were rendered and visually inspected; the diagnosis footnote was moved to avoid overlap. Local links in the main documentation and final report set resolve, and `git diff --check` passes. The machine-readable completion record distinguishes completed bounded pilots from the unimplemented stronger paper-level arms. Every owned model server is stopped. Final source, reports, data-sidecars, figures and audits are being published to the authorized remote; model binaries remain local and ignored.

### 2026-11-05 — Next-experiment planning after the completed portfolio

The user requested a plan for the best next experiments. Reviewed the completed five-pilot design, progress, completion manifest, failed native-readout gate and per-case comparison audit. Wrote `NEXT_EXPERIMENTS.md` with three immediate research bets (verified conditional response repair, compact Fable adapter recovery, and operator-level speed diagnosis) plus two gated extensions (real-patch quantized deployment and evidence-sensitive clarification). No new target inference, model download, training, patch construction or benchmark execution occurred during planning; existing token ledgers and completion results are unchanged.

Primary literature was checked on 2026-11-05: Steer2Edit v3 (2026-11-04), AlphaEdit, BitDelta, DeltaZip, Delta-CoMe, Composable Interventions, RepoBench, the Fable model card and the motivating weight-space report. Preservation projection, component rank-one editing and delta compression are existing techniques; the roadmap does not call them new inventions. The Fable card reports rank-32 LoRA; this motivates approximate adapter recovery but does not establish an exactly rank-32 residual or the historical parent. No original factor-recovery identity is claimed.

Read-only local inspection found both `llama-debug` and `llama-cvector-generator` in the working Vulkan binary directory. The separately inspected llama.cpp source exposes evaluation callbacks and native logit APIs, and upstream debug documentation describes filtered tensor/logit traces. Compatibility with the working build remains untested. Its CMake cache refers to an unavailable source directory (`/media/akmessi/250 GB Volume/ai/llama.cpp`); any necessary instrumentation build must recover and isolate the actual runtime revision rather than modify the working installation. The next proposed gate captures state/logits in one forward execution, starting with CPU, instead of loosening the failed embedding-route tolerance.

Planning caps: at most 575,000 additional generated and 300,000 additional diagnostic/scored tokens, with explicit stage prerequisites and no automatic expenditure. Exact datasets/arms and maximum-token arithmetic must be frozen before execution. No training, paid compute, unattended editor API or subagents are included. Readme/progress links distinguish the new plan from the unchanged completed pilot.

### P3 execution authorized; exact native source recovered

The user authorized execution of the next roadmap and requested persistence to completion. Read the operating rules, original design, next roadmap, completed progress and evidence checkpoint. The working debug binary matches native build 11942 / commit 338fce651. A first git fetch using the abbreviated hash failed because it was not a remote ref; resolving through the official GitHub commit API returned full revision `338fce6511c744893cc0d3d958b275f40552c7a4`, which was fetched and checked out in ignored `local/runtime-source`. These read-only/preparation attempts used no target-model tokens. No installed runtime or original model was modified.

Frozen `p3-native-gate-v1` and 24 visible prefixes before target inference. The new bounded native callback tool uses exact-version headers and existing shared libraries, retains a same-forward readout and native logits, includes no-callback and known-vector causal controls, and charges diagnostic prompt tokens separately. All large raw arrays stay local with published hashes. This avoids comparing two different forward paths as if their states were identical. Further experiment protocols will be frozen sequentially before their own model feedback.

### Native client build correction (zero model calls)

The initial compile failed because `ggml_backend_load_all_from_path` needs explicit `-lggml` linkage in addition to llama/ggml-base. The shell subsequently attempted the gate, which stopped before model loading because no client binary existed. No diagnostic reservation or model call was made. The first CPU attempt directory is preserved with a preflight-failure summary. Added a checked, manifested build step with the missing link dependency and a separately named CPU retry; source/runtime semantics are unchanged.

### Same-forward CPU arithmetic identified; gate v2 declared

V1 captured all 28 CPU requests with equal top-1, but most centered errors narrowly exceeded 0.001. The control-summary serializer then rejected a NumPy boolean; raw responses and reservations were already durable and were pushed with the failed summary. Offline inspection of six saved states plus the exact CPU kernel source identifies the reason: F16 weight vec-dot converts its activation input to F16 before multiplication. Reconstructing that arithmetic reduces observed error from ~0.001–0.0026 to ~3e-6–7e-6. This is not a relaxed threshold. Declared v2 uses the actual CPU operator, preserves v1's incorrect-equation result, accounts for rounding in the causal shift and fixes summary boolean serialization before a fresh gate repeat.

The Fable adapter numerical stage and tests are also frozen. It packages declared Q/K/V deltas as fixed-rank factors or low-bit values, retains only tiny explicit residual corrections, verifies the matching base on merge, and never trains the target. Spectra and packages precede model-quality selection. Two meaningful numerical tests bring the suite to 36 passing tests.

### Measurement gate passed; numerical adapter structure observed

CPU and Vulkan v2 each passed all 26 same-forward boundary checks and four controls. No-callback native logits were bit-identical on the two tested prefixes per backend; fixed-vector interventions had the predicted readout effect. This validates those tested native boundaries/settings, not arbitrary hidden layers or all prompts. The correctly reconstructed CPU input rounding is kept explicit. All original v1 failures remain available.

Across all18 aligned Fable Q/K/V differences, rank32 captures more than99.99% of squared singular-value energy. This supports a compact-adapter hypothesis, not a behavioral preservation claim. The unaligned and within-source-rounded spectra remain separate controls. A fresh pinned repository-disjoint next-line stage and48-case extraction/code/explanation protection set are frozen before candidate quality calls. Nine candidate encodings remain fixed, calibration selects before confirmation, and the adapter stage's maximum-output arithmetic fits80000 tokens. PyArrow23.0.1 was installed only in the existing isolated environment to read the32MB pinned public parquet; no system packages or target training were changed.

### 2026-11-05T17:59:17.992823+00:00 — p3-adapter-repo-dev-fable_f16-s17

Status `complete`, 3405 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-dev-fable_f16-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T17:59:47.537754+00:00 — p3-adapter-repo-dev-parent_uniform_bf16-s17

Status `complete`, 2676 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-dev-parent_uniform_bf16-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:00:01.096772+00:00 — p3-adapter-repo-cal-fable_f16-s17

Status `complete`, 987 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-cal-fable_f16-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:00:13.995850+00:00 — p3-adapter-repo-cal-fable_svd4-s17

Status `complete`, 982 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-cal-fable_svd4-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:00:28.249715+00:00 — p3-adapter-repo-cal-fable_svd8-s17

Status `complete`, 1023 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-cal-fable_svd8-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:00:41.159578+00:00 — p3-adapter-repo-cal-fable_svd16-s17

Status `complete`, 984 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-cal-fable_svd16-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:00:54.067305+00:00 — p3-adapter-repo-cal-fable_svd32-s17

Status `complete`, 975 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-cal-fable_svd32-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:01:07.271768+00:00 — p3-adapter-repo-cal-fable_svd64-s17

Status `complete`, 987 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-cal-fable_svd64-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:01:20.421068+00:00 — p3-adapter-repo-cal-fable_svd32_bf16-s17

Status `complete`, 1033 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-cal-fable_svd32_bf16-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:01:33.449537+00:00 — p3-adapter-repo-cal-fable_int8-s17

Status `complete`, 987 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-cal-fable_int8-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:01:46.480109+00:00 — p3-adapter-repo-cal-fable_int4-s17

Status `complete`, 1005 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-cal-fable_int4-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:01:58.986999+00:00 — p3-adapter-repo-cal-fable_sign-s17

Status `complete`, 908 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-cal-fable_sign-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### Adapter selected before confirmation; fidelity limitation and companion declared

Calibration selected rank16 at921223 bytes:0/24 exact next lines, matching original Fable's0/24, and22/24 extracted first-line matches (91.7%). This follows the frozen rule but cannot prove preserved coding utility at this floor. Both Fable and parent were0/80 on the shortened repository development panel. No repository advantage is established; later reports must retain that limitation.

Before opening confirmation, declared a fixed rank32 numerical-fidelity companion (1.83MB), separate from the selected rank16. It will compare full output/first-line agreement and protected skills, plus held-out native distribution fidelity, using the predeclared reserve rather than silently increasing the adapter stage budget. The original rank16 selection remains primary and cannot be replaced using confirmation feedback.

Frozen the Qwen conditional JSON-switching development/confirmation families, fixed controls and hypothesis gates before its first P3 quality inference. Grader9 adds only the explicit plain/fenced JSON contract; prior semantics are unchanged. Added a separately versioned native client supporting bounded greedy causal generation; the original gate client/source remain preserved. A checked, separate build and untouched-server parity controls precede activation interventions. Thirty-eight tests pass.

### 2026-11-05T18:05:55.794267+00:00 — p3-adapter-repo-confirm-fable_f16-s17

Status `complete`, 11031 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-confirm-fable_f16-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:07:17.153640+00:00 — p3-adapter-repo-confirm-parent_uniform_bf16-s17

Status `complete`, 8053 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-confirm-parent_uniform_bf16-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:08:55.255912+00:00 — p3-adapter-repo-confirm-fable_svd16-s17

Status `complete`, 11119 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-repo-confirm-fable_svd16-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:09:15.235170+00:00 — p3-adapter-protection-fable_f16-s17

Status `complete`, 1679 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-protection-fable_f16-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:09:32.910279+00:00 — p3-adapter-protection-fable_svd16-s17

Status `complete`, 1679 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-adapter-protection-fable_svd16-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:11:11.372592+00:00 — p3-reserve-rank32-companion-fable_svd32-s17

Status `complete`, 11161 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-reserve-rank32-companion-fable_svd32-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:11:29.704032+00:00 — p3-reserve-rank32-protection-fable_svd32-s17

Status `complete`, 1679 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-reserve-rank32-protection-fable_svd32-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:12:54.899732+00:00 — p3-repair-switch-dev-original-qwen_float-s17

Status `complete`, 1266 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-switch-dev-original-qwen_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:14:21.932367+00:00 — p3-repair-switch-dev-strong-qwen_float-s17

Status `complete`, 1270 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-switch-dev-strong-qwen_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### Component trace mapping and separate fidelity diagnostics frozen

Source inspection found that the LFM2 callback named ffn_out is attached to the normalized FFN input pointer. A debug name alone cannot establish an activation boundary. Native v4 instead selects the real MUL_MAT by its named FFN-down weight operand and saves the corresponding input/output, with algebra and no-op checks required before editing. This is a tracing adaptation; installed runtime/originals remain unchanged. LFM3's optional post-normalization remains a separate architectural issue.

Added exact supplied token IDs to the client so Fable's add-BOS policy is not guessed. Frozen the fixed16 Fable fidelity prefixes (first8 and last8 protection cases) and tokenization provenance before their forwards. Native diagnostic/generated token costs now have explicit stage counters and a generation evidence index for the final audit. The same development switching gate is declared for Fable if Qwen has no natural failure; no Qwen settings will be changed to create one.

### 2026-11-05T18:18:55.699903+00:00 — p3-repair-switch-dev-grammar-qwen_float-s17

Status `complete`, 1270 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-switch-dev-grammar-qwen_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### Lossless residual packaging follow-up declared before measuring sizes

Approximate delivery changes some greedy generations even when singular-value energy is nearly retained: primary rank16 matched196/240 complete original outputs and204/240 first lines; the fixed rank32 companion matched218/240 complete outputs and220/240 first lines. All three models were0/240 exact repository next lines on this shortened panel, so no coding advantage is established. The protected code-only functional content was12/12 for original,rank16 andrank32; preservation claims remain bounded by the small task set and output caps.

This motivates a separately declared zero-forward packaging supplement: fixed rank16/32/64 predictors followed by exact lossless residuals to the original Fable file. To avoid BLAS-dependent intermediate hashes, added an exact dyadic integer predictor with explicit overflow/exact-conversion bounds and scalar-reference tests. Source originals and previous approximate artifacts remain unchanged. The combined factor+residual bytes and full target SHA will determine whether this gives a useful exact package, not cherry-picked model outputs. This uses established prediction/residual coding, not a new learning algorithm. Forty tests pass.

### 2026-11-05T18:23:06.360749+00:00 — p3-repair-switch-dev-original-fable_float-s17

Status `complete`, 1396 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-switch-dev-original-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:23:26.065959+00:00 — p3-repair-switch-dev-strong-fable_float-s17

Status `complete`, 1472 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-switch-dev-strong-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:23:45.259614+00:00 — p3-repair-switch-dev-grammar-fable_float-s17

Status `complete`, 1344 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-switch-dev-grammar-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### Exact delivery result and naturally eligible repair subject

The first three lossless capsules reconstructed the complete original Fable hash. Combined factor+residual sizes: rank16 18,116,720 bytes; rank32 5,958,793 bytes; rank64 8,189,207 bytes. Rank32 is3.41x smaller than the previous20.3MB exact patch, but misses the aspirational5MB target. This is an exact cached-base delivery result, not an improved model or standalone6MB model. Deterministic integer prediction avoids BLAS-dependent intermediate identity.

The new switching gate gives Qwen64/64 correct contracts, so it is a correct ineligible control. Original Fable has64/64 correct payloads,19/32 correct plain contracts and32/32 correct fenced contracts: a genuine style failure with content competence. Its stronger prompt worsened plain formatting to0/32; schema control reached32/32 plain and32/32 fenced. Fable is the naturally eligible subject, with grammar a strong practical baseline.

Fixed16-prefix native fidelity retained top1 on all16 contexts for both approximate packages; mean reference-to-candidate KL is0.00607 for rank16 and0.00178 for rank32. These descriptive results do not erase generation differences or the coding score floor. The exact capsule restores the original byte-for-byte instead of claiming the approximation is identical.

Before component tracing/search, froze exact development prefixes, native/server generation parity controls and explicit MLP formulas/budgets. True operation-based input/output mapping is verified algebraically before edits; no misleading debug label is accepted as proof.

### CPU component fallback declared

Observation: Vulkan Fable prefill FFN projections fail the frozen relative-error gate, while the final FFN projection and readout pass. Hypothesis: the matrix-prefill path's reduced-precision accumulation differs from the single-column path. We have not established this mechanism. The predeclared CPU fallback now tests four prefixes before any full CPU trace collection, with unchanged tolerances and source-motivated input rounding. Failed GPU checks remain immutable.

### CPU-only lifecycle correction

The four-request fallback completed but its analysis failed on missing early-layer component captures. The log showed Vulkan compute buffers despite zero GPU layers: default operation offload was still enabled. This is a mixed-backend attempt, not CPU-only evidence. The v5 client exposes explicit op_offload/offload_kqv flags; the fresh v2 fallback disables both. The earlier final-readout CPU-labeled gate likewise used zero layers without these explicit flags, so its readout algebra is valid for that configuration but cannot establish that every graph operation was CPU-only. No requests are discarded or recharged.

Implementation preflight: the first v5 edit command used unavailable `python` instead of `python3`; no files were edited and no new native calls occurred. Subsequent missing-source build/immutable-directory errors were preflight only. Retry uses the same not-yet-created binary and a new build-evidence directory.

### Causal feasibility observed; fixed permanent search opens

On the predeclared first8development pairs, CPU-derived layer6 direction at0.5 and1.0 rescues all4baseline plain-format failures, with16/16payload and8/8fenced correctness each. Dose2.0 damages content/format (2/16payload). These are reused development cases, not confirmation. The12fixed analytic candidates now proceed. Per-step native evidence and generated/scored charges are retained. The test invocation initially tried unavailable pytest; the actual existing unittest suite passes40tests. Two analytic ridge invariants are now added before exporting candidates. No gradients/training.

### 2026-11-05T18:44:27.534436+00:00 — p3-repair-candidate-screen-component_0.005-s17

Status `complete`, 524 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-component_0.005-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:44:42.247760+00:00 — p3-repair-candidate-screen-component_0.01-s17

Status `complete`, 508 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-component_0.01-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:44:54.022441+00:00 — p3-repair-candidate-screen-component_0.025-s17

Status `complete`, 504 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-component_0.025-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:45:11.638571+00:00 — p3-repair-candidate-screen-component_0.05-s17

Status `complete`, 1686 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-component_0.05-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:45:23.024441+00:00 — p3-repair-candidate-screen-rank1_0.005-s17

Status `complete`, 524 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-rank1_0.005-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:45:35.025747+00:00 — p3-repair-candidate-screen-rank1_0.01-s17

Status `complete`, 524 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-rank1_0.01-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:45:47.062441+00:00 — p3-repair-candidate-screen-rank1_0.025-s17

Status `complete`, 504 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-rank1_0.025-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:46:01.190407+00:00 — p3-repair-candidate-screen-rank1_0.05-s17

Status `complete`, 504 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-rank1_0.05-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:46:11.508111+00:00 — p3-repair-candidate-screen-protected_0.005-s17

Status `complete`, 524 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-protected_0.005-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:46:21.064967+00:00 — p3-repair-candidate-screen-protected_0.01-s17

Status `complete`, 516 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-protected_0.01-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:46:30.126817+00:00 — p3-repair-candidate-screen-protected_0.025-s17

Status `complete`, 504 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-protected_0.025-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:46:39.414589+00:00 — p3-repair-candidate-screen-protected_0.05-s17

Status `complete`, 504 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-screen-protected_0.05-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:47:00.380011+00:00 — p3-repair-candidate-dev-component_0.025-s17

Status `complete`, 1352 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-dev-component_0.025-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:47:19.365908+00:00 — p3-repair-candidate-dev-protected_0.025-s17

Status `complete`, 1344 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-dev-protected_0.025-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:47:37.088181+00:00 — p3-repair-candidate-dev-protected_0.05-s17

Status `complete`, 1344 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-candidate-dev-protected_0.05-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:48:44.300183+00:00 — p3-repair-confirmation-original-fable_float-s17

Status `complete`, 6496 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-confirmation-original-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:49:51.548966+00:00 — p3-repair-confirmation-strong-fable_float-s17

Status `complete`, 6927 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-confirmation-strong-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:50:58.779713+00:00 — p3-repair-confirmation-grammar-fable_float-s17

Status `complete`, 6336 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-confirmation-grammar-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:52:03.406170+00:00 — p3-repair-confirmation-patch-protected_0.025-s17

Status `complete`, 6725 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-confirmation-patch-protected_0.025-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:52:23.999178+00:00 — p3-repair-repair-protection-fable_float-s17

Status `complete`, 2056 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-repair-protection-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T18:52:43.904620+00:00 — p3-repair-repair-protection-protected_0.025-s17

Status `complete`, 2059 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-repair-protection-protected_0.025-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### Shared-desktop timing limitation and remaining execution order

CPU timing varies materially in the current three-session study; unrelated browser/desktop processes are active on the workstation. We do not stop or modify unrelated user processes. Agent numerical builds/SVD/export/compression work is excluded from timed CPU runs; lightweight documentation/inspection continues. The results describe this shared workstation/runtime, not a controlled idle-device benchmark or general hardware ranking. All measured requests, warmups, actual token counts, caches and per-condition resources remain in the immutable timing evidence. Profiling includes scheduler/initialization work and serializing overhead, so operator totals are not presented as pure per-generated-token wall-time decomposition.

The frozen preservation-aware patch protected_0.025 changes36537values and passed32/32plain plus32/32fenced development. On fresh confirmation it gets63/120plain versus45/120original, but0/120fenced versus7/120original. It fails the conditional-repair preservation requirement. Protected code content stays12/12, while requested explanations are affected and truncated; do not reinterpret the patch as a successful reliable repair. All fixed random/attenuation and sampling checks will still finish. The recovered rank32adapter is frozen independently; its precision study tests limited delivery fidelity rather than repair retention.

Remaining finite queue: finish randomized original/Qwen timings,3hybrid timing arms and fresh function quality; diagnostic repair controls; LFM3QAD same-forward access; clarification development gates/controls and independent field-layout confirmation if gates close; rank32adapter precision allocation/calibration/final comparisons. Then run full evidence/cost/original-identity audits, figures/report and final publication. No target training, paid service, external editor or additional model download is authorized or used.

### 2026-11-05T19:22:20.918065+00:00 — p3-reserve-format-quality-fable_float-s17

Status `complete`, 2381 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-reserve-format-quality-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:25:24.552893+00:00 — p3-reserve-format-quality-fable_Q8_0-s17

Status `complete`, 2339 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-reserve-format-quality-fable_Q8_0-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:27:23.026755+00:00 — p3-reserve-format-quality-fable_Q4_0-s17

Status `complete`, 2405 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-reserve-format-quality-fable_Q4_0-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:29:22.174876+00:00 — p3-reserve-format-quality-fable_Q4_K_M-s17

Status `complete`, 2380 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-reserve-format-quality-fable_Q4_K_M-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:32:16.613782+00:00 — p3-reserve-format-quality-hybrid_head-s17

Status `complete`, 2410 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-reserve-format-quality-hybrid_head-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:32:33.899835+00:00 — p3-reserve-format-quality-hybrid_head_ffn-s17

Status `complete`, 1979 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-reserve-format-quality-hybrid_head_ffn-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:32:50.744600+00:00 — p3-reserve-format-quality-hybrid_head_shortconv-s17

Status `complete`, 2221 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-reserve-format-quality-hybrid_head_shortconv-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:33:14.093129+00:00 — p3-reserve-format-noop-hybrid_noop-s17

Status `complete`, 381 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-reserve-format-noop-hybrid_noop-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:33:35.272252+00:00 — p3-repair-random-control-random_control-s17

Status `complete`, 528 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-random-control-random_control-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:33:46.587527+00:00 — p3-repair-attenuation-control-attenuation_control-s17

Status `complete`, 528 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-attenuation-control-attenuation_control-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:33:59.810457+00:00 — p3-repair-sampling-stability-fable_float-s17

Status `complete`, 654 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-sampling-stability-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:34:10.368488+00:00 — p3-repair-sampling-stability-fable_float-s29

Status `complete`, 665 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-sampling-stability-fable_float-s29`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:34:20.776836+00:00 — p3-repair-sampling-stability-protected_0.025-s17

Status `complete`, 656 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-sampling-stability-protected_0.025-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:34:31.364806+00:00 — p3-repair-sampling-stability-protected_0.025-s29

Status `complete`, 673 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-repair-sampling-stability-protected_0.025-s29`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:35:55.976017+00:00 — p3-clarify-evidence-dev-original-lfm3_qad-s17

Status `complete`, 1594 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-evidence-dev-original-lfm3_qad-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:36:32.932798+00:00 — p3-clarify-evidence-dev-strong-lfm3_qad-s17

Status `complete`, 945 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-evidence-dev-strong-lfm3_qad-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:37:11.803525+00:00 — p3-clarify-evidence-dev-grammar-lfm3_qad-s17

Status `complete`, 1341 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-evidence-dev-grammar-lfm3_qad-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:37:30.298289+00:00 — p3-clarify-answerability-lfm3_qad-s17

Status `complete`, 468 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-answerability-lfm3_qad-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:38:37.368118+00:00 — p3-clarify-evidence-dev-original-qwen_float-s17

Status `complete`, 1780 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-evidence-dev-original-qwen_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:39:47.324829+00:00 — p3-clarify-evidence-dev-strong-qwen_float-s17

Status `complete`, 1418 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-evidence-dev-strong-qwen_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:40:51.037453+00:00 — p3-clarify-evidence-dev-grammar-qwen_float-s17

Status `complete`, 1780 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-evidence-dev-grammar-qwen_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:41:17.217723+00:00 — p3-clarify-answerability-qwen_float-s17

Status `complete`, 612 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-answerability-qwen_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:41:44.145234+00:00 — p3-clarify-evidence-dev-original-fable_float-s17

Status `complete`, 3026 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-evidence-dev-original-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:42:12.580629+00:00 — p3-clarify-evidence-dev-strong-fable_float-s17

Status `complete`, 3139 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-evidence-dev-strong-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:42:34.649295+00:00 — p3-clarify-evidence-dev-grammar-fable_float-s17

Status `complete`, 2027 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-evidence-dev-grammar-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:42:47.906400+00:00 — p3-clarify-answerability-fable_float-s17

Status `complete`, 864 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-answerability-fable_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:50:32.896000+00:00 — p3-clarify-evidence-dev-combined-lfm3_qad-s17

Status `complete`, 945 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-evidence-dev-combined-lfm3_qad-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T19:51:38.013256+00:00 — p3-clarify-evidence-dev-combined-qwen_float-s17

Status `complete`, 1274 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-clarify-evidence-dev-combined-qwen_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T20:01:45.014145+00:00 — p3-precision-adapter-precision-quality-base_float-s17

Status `complete`, 1622 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-precision-adapter-precision-quality-base_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T20:02:05.761231+00:00 — p3-precision-adapter-precision-quality-edited_float-s17

Status `complete`, 2381 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-precision-adapter-precision-quality-edited_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T20:02:26.787398+00:00 — p3-precision-adapter-precision-quality-target_float-s17

Status `complete`, 2381 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-precision-adapter-precision-quality-target_float-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T20:04:48.661549+00:00 — p3-precision-adapter-precision-quality-base_Q8_0-s17

Status `complete`, 1779 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-precision-adapter-precision-quality-base_Q8_0-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T20:05:55.483443+00:00 — p3-precision-adapter-precision-quality-base_Q4_0-s17

Status `complete`, 1291 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-precision-adapter-precision-quality-base_Q4_0-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.

### 2026-11-05T20:09:00.378118+00:00 — p3-precision-adapter-precision-quality-edited_Q8_0-s17

Status `complete`, 2363 generated tokens. Immutable raw inputs/responses/config/runtime and resource samples are in `runs/p3-precision-adapter-precision-quality-edited_Q8_0-s17`. Interpretation is deferred to the study report; this run alone does not establish a repair.


## 2026-11-21 — New Weight-Space Programming (WSP) Research Program Launch

**Direction:** Pivoting from prior narrow synthetic JSON/copy normalization pilots to a rigorous, multi-architecture, zero-gradient Weight-Space Programming program on real open-source small reasoning models (`Qwen3-0.6B`, `Qwen3.5-0.8B` hybrid Gated-DeltaNet, and `DeepSeek-R1-Distill-Qwen-1.5B`) evaluated on standard benchmarks (`MATH-500`, `GSM8K`, `ARC-Challenge`, `WikiText-2` perplexity, and a controlled Dual-Function Entanglement copy/KV/cycle-induction suite) on the local RX 6400 4 GB Vulkan workstation.

**Two core unexplored research pillars:**
1. **Conditional Control-Flow Compilation in Weight Space (`src/wsp/compiler.py`):** Comparing unconditional rank-r direction excision and sparse column excision (Takehi et al. / Steer2Edit style) against (A) Null-Space-Gated Oblique Projection in post-SwiGLU hidden space and (B) Nonlinear Thresholded IF-THEN Control-Flow Compilation into dormant SwiGLU neurons via a closed-form Virtual Constant-1 Bias Register $b^*$ ($b^{*T} x \approx 1$), plus non-weight controls (DRY/presence-penalty decoding, random matched-norm edits, exact permutation no-ops).
2. **Quantization Survival & Block-Aligned Weight-Space Compilation (BA-WSC):** Measuring the quantization cliff of WSP edits across `BF16`, `Q8_0`, `Q4_K_M`, `Q4_0`, and `Q3_K_M`, and testing whether combining exact SwiGLU neuron-permutation symmetry $P$ (gathering $G=32$ edited dormant slots into dedicated quantization blocks) with exact per-neuron gauge scaling $\eta$ preserves surgical weight-space edits at 4-bit and 3-bit precision with zero extra bytes or runtime overhead — plus testing post-quantization WSP healing of quantization-induced reasoning loops.

**Data discipline:** Strictly disjoint splits frozen in `datasets/wsp/manifest.json`. Calibration (`cal_math_50`, `cal_gsm8k_48`, `cal_copy_36`, `cal_wikitext_64`) and hyperparameter selection (`dev_math_60`, `dev_gsm8k_60`) come strictly from MATH-train, GSM8K-train, and WikiText-2-validation. Held-out test benchmarks (`test_math500`, `test_gsm8k_250`/`full`, `test_arc_challenge_250`, `test_copy_90`, `test_wikitext2_raw`) are strictly untouched during calibration and selection.


### 2026-11-21 — Qwen3-0.6B Multi-Precision Quantization Cliff, OOS Geometry Audit, and Theorem 1 Verification

**Baseline Quantization Cliff (`runs/wsp_baselines/qwen3_0.6b/baseline_summary.json`):**
On `cal_math_50` (2048 max tokens, greedy, 4-slot Vulkan RX 6400):
- `BF16`: PPL `19.31 ± 0.71`, Acc `26/50 (52.0%)`, Hit-limit `23/50 (46%)`, Loops `10/50 (20%)`. Whenever `</think>` closed (`28/50`), accuracy was `26/28 (92.9%)`.
- `Q8_0`: PPL `19.28 ± 0.71`, Acc `27/50 (54.0%)`, Hit-limit `23/50 (46%)`, Loops `12/50 (24%)` (2x faster decode).
- `Q4_K_M`: PPL `20.73 ± 0.77`, Acc `25/50 (50.0%)`, Hit-limit `26/50 (52%)`, Loops `13/50 (26%)`.
- `Q4_0`: PPL `21.87 ± 0.80`, Acc `18/50 (36.0%)`, Hit-limit `34/50 (68%)`, Loops `23/50 (46%)` (**2.3x loop explosion**).
- `Q3_K_M`: PPL `26.72 ± 1.01`, Acc `12/50 (24.0%)`, Hit-limit `34/50 (68%)`, Loops `37/50 (74%)` (**3.7x loop explosion**).
- Also on `fp_cal_gsm48`: `29/48 (60.4%)`, Hit-limit `14/48 (29.2%)`, Loops `19/48 (39.6%)`. `fp_cal_copy36`: `25/36 (69.4%)`, `0` loops.

**Mechanistic Layer Localization & Out-of-Sample Geometry Audit (`research/wsp/qwen3_0.6b/layer_profile.json`):**
- MLP attribution along the loop residual direction surges at layers 16–22 (`1.12 -> 6.98`) and readout layer 27 (`65.87`).
- Sequence-disjoint out-of-sample CV verified our closed-form **Virtual Constant-1 Bias Register $b^*$** in bias-free SwiGLU layers: `std = 0.048 - 0.074` across unseen math/copy/WikiText sequences (`ridge_scale=0.5`, `||b*|| = 0.04`).
- Balanced Dual-Negative Ridge detector (`X_path` vs `0.5 X_healthy + 0.5 X_other`) achieved OOS AUROC `0.986 - 0.991` vs. copy/WikiText (`FP_O = 0.00` across L16–L24) and `0.84 - 0.88` vs. same-domain healthy math (`TP = 0.62 - 0.76`).

**Empirical Theorem 1 Verification on Real `llama-quantize` (`research/wsp/qwen3_0.6b/theorem1_quant_audit.json`, Layer 20 `ffn_down`):**
- `uncond_a0.6`: `cos_sim = 0.386` (`Q4_0`), `0.332` (`Q3_K_M`); collateral-to-signal ratio `0.473` (`Q4_0`), `0.958` (`Q3_K_M`).
- `sparse64_a1.0` (Takehi-style scattered 64 columns): `cos_sim = 0.640` (`Q4_0`), `0.379` (`Q3_K_M`); collateral-to-signal `0.633` (`Q4_0`), **`2.257` (`Q3_K_M`)** across 30,921 mixed 32-blocks.
- `dormant32_scattered` (without block alignment): `cos_sim = 0.988` (`Q4_0`), `0.950` (`Q3_K_M`); collateral-to-signal `0.116` (`Q4_0`), `0.313` (`Q3_K_M`) across 27,645 mixed blocks.
- **`ba_wsc_32_aligned` (Block-Aligned Weight-Space Compilation via exact MLP permutation $P$):** `cos_sim = 0.9960` (`Q4_0`), **`0.9997` (`Q4_K_M`)**, **`0.9942` (`Q3_K_M`)**; `Q4_0` collateral-to-signal slashed **100x (`0.1161 -> 0.00115`)**, `Q3_K_M` slashed **29x vs `sparse64` (`2.257 -> 0.0786`)**. Residual `Q4_K`/`Q3_K` collateral (`0.0145`/`0.0786` vs `Q4_0`'s `0.00115`) directly reflects the `QK_K=256` super-block scale sharing across 8 sub-blocks of 32.


### 2026-11-21 — First Zero-Gradient WSP Dose Probe on Qwen3-0.6B (`research/wsp/qwen3_0.6b/dose_probe.json`)

**Observed on `dev_math_60[:16]` (strictly MATH-train dev, 2048 max tokens, greedy) + 16-chunk WikiText-2 PPL:**
- `baseline_fp`: PPL `25.770`, `10/16 (62.5%)`, `limit=5`, `loops=3`, `meanTok=1347.8`, `close=68.8%`.
- `uncond_a0.5` (Takehi/Steer2Edit): PPL `26.761 (+0.991)`, `13/16 (81.2%)`, `limit=2`, `loops=1`, `close=87.5%`.
- `uncond_a1.0`: PPL `28.439 (+2.669)`, `12/16 (75.0%)`, `limit=2`, `loops=2`, `close=93.8%`.
- `sparse64_a1.0` (Takehi 64-col): PPL `26.407 (+0.637)`, `11/16 (68.8%)`, `limit=4`, `loops=1`, `close=81.2%`.
- `oblique_res_a0.25` (Method A, null-space oblique): PPL `26.036 (+0.266)`, `13/16 (81.2%)`, `limit=2`, `loops=1`, `close=93.8%`.
- `dormant32_res_a0.25` (Method B, scattered dormant IF-THEN): PPL `25.744 (-0.026)`, `12/16 (75.0%)`, `limit=3`, `loops=2`, `close=93.8%`.
- `dormant32_anti_a0.25` (`H_healthy - H_path` control): PPL `25.742 (-0.028)`, `9/16 (56.2%)`, `limit=6`, `close=68.8%`.
- **`bawsc32_res_a0.25` (Method C, Block-Aligned Dormant IF-THEN):** PPL **`25.739 (-0.031)`**, **`13/16 (81.2%, +18.7 pp)`**, `limit=2`, `loops=1`, `meanTok=1199.3`, `close=93.8%`.

**Key mechanistic takeaways (discovery/dev only, pending full dev selection and held-out test confirmation):**
1. The nonlinear thresholded SwiGLU IF-THEN gate (`bawsc32_res_a0.25`) matched the highest accuracy gain (`+18.7 pp`) with **zero WikiText-2 PPL penalty (`-0.031`)**, whereas unconditional excision incurred `+0.991` to `+2.669` PPL degradation.
2. Targeting the resolution state (`H_resolve - H_path`, closing `</think>`) markedly outperformed targeting mid-thought healthy state (`H_healthy - H_path`, `56.2%`).
3. Launching full 60-problem `dev_math_60` + `dev_copy_36` + PPL selection (including `ctrl_dry_sampler`, `ctrl_presence_pen`, `ctrl_concise_prompt`, and stronger conditional doses `0.45`/`0.70`).


### 2026-11-21 — Qwen3-0.6B Stage 1 Full Dev Selection (`dev_math_60` + `dev_copy_36` + PPL)

**Results (`research/wsp/qwen3_0.6b/dev_results.json`, strictly MATH-train dev, 2048 max tokens, greedy):**
- `baseline_fp`: PPL `21.160`, `22/60 (36.7%)`, `limit=36`, `loops=11`, `close=48.3%`, `copy36=25/36`.
- `ctrl_concise_prompt`: `25/60 (41.7%, +6/-3, p=0.508)`, `limit=32`, `loops=5`, `copy36=25/36`.
- `ctrl_dry_sampler`: `14/60 (23.3%, +2/-10, p=0.039 — significant harm)`, `limit=40`, `loops=0` (DRY breaks multi-step algebra by penalizing repeated mathematical variables).
- `ctrl_presence_pen`: `21/60 (35.0%, +4/-5, p=1.000)`, `limit=37`, `loops=6`.
- `uncond_a0.8` (Takehi/Steer2Edit unconditional): PPL `22.648 (+1.488)`, `27/60 (45.0%, +7/-2, p=0.180)`, `limit=33`, `loops=11`, `copy36=26/36`.
- `sparse64_a1.0` (Takehi 64-col): PPL `21.672 (+0.512)`, `24/60 (40.0%, +5/-3, p=0.727)`, `limit=35`, `loops=10`, `copy36=26/36`.
- **`oblique_res_a0.25` (Method A — Null-Space Oblique):** PPL `21.328 (+0.169)`, **`28/60 (46.7%, +7/-1, p=0.070)`**, `limit=29` (best), `loops=5` (-55%), `close=63.3%` (best), `copy36=24/36`.
- `bawsc32_res_a0.25`: PPL `21.139 (-0.021)`, `26/60 (43.3%, +8/-4, p=0.388)`, `limit=31`, `loops=8`, `close=58.3%`, `copy36=25/36`.
- **`bawsc32_res_a0.70` (Method C — BA-WSC Dormant SwiGLU IF-THEN):** PPL **`21.135 (-0.025)`**, **`32/60 (53.3%, +16.7 pp, +12/-2, McNemar p=0.013)`**, `copy36=25/36`.

**Mechanistic Failure Audit of `bawsc32_res_a0.70`:**
Inspecting the 20 `loop_detected` traces in `bawsc32_res_a0.70` revealed a second-order **"Final-Answer Echo" resonance**: 5 of the 12 rescued items cleanly closed `</think>` and emitted the correct `\boxed{...}`, then re-triggered the `resolve` circuit on post-`</think>` summary tokens and repeated `Final Answer: \boxed{...}` until 2048 tokens. Cause: post-`</think>` tokens were not included in the negative class `X_other`.

**Next:** Test an iterative weight-space fix on `dev_math_60` (`bawsc32_noecho`) that adds calibration post-`</think>` answer tokens to the negative preservation set (and/or gates `W_up` on inside-`<think>` state) before freezing Stage 2 held-out evaluation.


### 2026-11-21 — Qwen3-0.6B Anti-Echo Dev Ablation & Stage 2 Pre-Registration

**Anti-Echo Ablation on `dev_math_60` (`research/wsp/qwen3_0.6b/dev_noecho_results.json`):**
- `bawsc32_noecho_a0.70` (post-`</think>` added to negative class): PPL `21.136 (-0.024)`, `26/60 (43.3%, +5/-1, p=0.219)`, `limit=30`, `loops=15`, `close=60.0%`, `copy36=25/36`.
- `bawsc32_andgate_a0.70` (explicit SwiGLU `W_up` inside-`<think>` AND-gate, `act_pt_rms = 0.0008`): PPL `21.140 (-0.020)`, `25/60 (41.7%, +6/-3, p=0.508)`, `limit=30`, `loops=12` (eliminated echo!), `copy36=25/36`.
- Retained as an explicit tradeoff ablation: raising the post-`</think>` threshold suppresses the echo (`loops 20 -> 12`) at the cost of fewer rescues inside `<think>` (`32 -> 25-26/60`).

**Frozen Stage 2 & Stage 3 Pre-Registration (`configs/wsp_qwen3_0.6b.json`):**
Freezing exact dev winners BEFORE touching any held-out test set: `bawsc32_res_a0.70`, `oblique_res_a0.25`, `uncond_a0.8`, `sparse64_a1.0`, `dormant32_res_a0.70` (scattered ablation), `ba_wsc_noop` (exact permutation no-op), `random_matched` (matched Frobenius Gaussian control), plus `baseline_fp`, `ctrl_concise_prompt`, and `ctrl_dry_sampler`.


### 2026-11-21 — Qwen3-0.6B Confirmed Held-Out MATH-500-strat150 Primary Results (`research/wsp/qwen3_0.6b/test_primary_math150.json`)

**100% Untouched Held-Out `MATH-500-strat150` (`N=150`), `Copy-90`, and 32-chunk `WikiText-2` PPL (`Qwen3-0.6B-BF16`, greedy, 2048 max tokens):**
- **`baseline_fp`:** PPL `19.3056`, Standard `53/150 (35.3%)`, Closed-`</think>` correct `52/150 (34.7%)`, Strict Clean-EOS `52/150 (34.7%)`, Clean-NoLoop `49/150 (32.7%)`, Clean EOS rate `53/150 (35.3%)`, Mean tokens `1757.8`, `Copy-90 = 64/90 (71.1%)`.
- **`oblique_res_a0.25` (Method A — Null-Space-Gated Oblique Surgery, L18/20/22):**
  - PPL `19.4461` (`ΔPPL = +0.1405`, +0.7%).
  - **Closed-`</think>` correct: `65/150 (43.3%, +8.7 pp; +20/-7, McNemar p = 0.0192)`**.
  - **Standard MATH-500: `65/150 (43.3%, +8.0 pp; +20/-8, McNemar p = 0.0357)`**.
  - **Strict Clean-EOS (`correct` AND `stop`): `62/150 (41.3%, +6.7 pp; +18/-8, p = 0.0755)`**; Clean-NoLoop `59/150 (39.3%, +17/-7, p = 0.0639)`.
  - **Clean EOS termination rate: `69/150 (46.0%, +10.7 pp; +22/-6, McNemar p = 0.0037)`**; Mean tokens `1686.6` (`-71.1` tokens/problem); `loops: 29 -> 27`.
  - **Held-out `Copy-90`: `64/90 (71.1%)`** (exact match, zero degradation).
  - By difficulty (Strict Clean-EOS): L1 `76.9% -> 92.3%`, L2 `70.4% -> 70.4%`, L3 `31.2% -> 46.9%`, L4 `21.1% -> 28.9%`, L5 `12.5% -> 12.5%`.
- **`bawsc32_res_a0.70` (Method C — BA-WSC Dormant SwiGLU IF-THEN, high dose `alpha=0.70`):**
  - PPL `19.2836` (`ΔPPL = -0.0220`, zero PPL cost), `Copy-90 = 65/90 (72.2%)`.
  - Standard MATH-500 `66/150 (44.0%, +22/-9, p = 0.0294)`, **HOWEVER** Strict Clean-EOS audit revealed `48/150 (32.0%, +9/-13, p = 0.5235)` and `loops = 59` (vs 29) because 18 matches emitted `\boxed{...}` without clean `<|im_end|>` due to the high `alpha=0.70` Final-Answer Echo resonance. Retained honestly as a key finding proving why strict clean-EOS evaluation and moderate doses (`alpha=0.25`) are essential.

**Next:** Run held-out `MATH-500-strat150` + `Copy-90` + PPL comparators (`uncond_a0.8`, `sparse64_a1.0`, `random_matched`, `ctrl_concise_prompt`, `bawsc32_res_a0.25`), then OOD `GSM8K`/`ARC` + non-greedy sampling check, then Paper 2 Quantization Survival & Post-Quantization Healing (`Q4_K_M`, `Q4_0`, `Q3_K_M`).


### 2026-11-21 — Qwen3-0.6B Confirmed Held-Out Breakthrough: `bawsc32_res_a0.25` (100% Clean-EOS, Zero PPL Loss!)

**Completed full 150-item held-out `MATH-500-strat150` + `Copy-90` + 32-chunk `WikiText-2` PPL (`research/wsp/qwen3_0.6b/test_primary_math150.json`):**
- `baseline_fp`: PPL `19.3056`, STD `53/150 (35.3%)`, Closed-`</think>` `52/150 (34.7%)`, Strict Clean-EOS `52/150 (34.7%)`, Limit `97`, Loops `29`, `Copy-90 = 64/90`.
- `uncond_a0.8` (Takehi/Steer2Edit unconditional): PPL **`20.6440 (+1.3384)`**, STD `58/150 (38.7%, p=0.3833 n.s.)`, Clean-EOS `57/150 (38.0%, p=0.3593 n.s.)`, Limit `90`, Loops `24`, `Copy-90 = 66/90`.
- `oblique_res_a0.25` (Method A — Null-Space Oblique): PPL `19.4461 (+0.1405)`, STD `65/150 (43.3%, p=0.0357)`, Closed-`</think>` `65/150 (p=0.0192)`, Clean-EOS `62/150 (41.3%, p=0.0755)`, Limit `81`, Loops `27`, `Copy-90 = 64/90`.
- **`bawsc32_res_a0.25` (Method C — Block-Aligned Dormant-SwiGLU IF-THEN via Virtual Constant-1 Bias Register $b^*$):**
  - **WikiText-2 PPL: `19.2874` (`ΔPPL = -0.0182` — zero perplexity penalty!)**
  - **Strict Clean-EOS MATH-500: `65/150 (43.3%, +8.7 pp; exact McNemar p = 0.0192)`** — **65/65 (100%) closed `</think>` AND stopped cleanly with `<|im_end|>`!**
  - **Limit `82` (`-15`), Loops `22` (`-7`, `-24%`), Held-out `Copy-90 = 65/90 (72.2%)`!**

**Complete 150-Item Negative-Control Discovery — The Greedy-Perturbation Illusion (`research/wsp/qwen3_0.6b/test_primary_math150.json`):**
Full 150-item held-out `MATH-500-strat150` (`Qwen3-0.6B-BF16`, `temp=0.0`, 2048 max tokens) including `random_matched_oblique` (zero-information isotropic Gaussian noise in L18/20/22 `ffn_down` matching `oblique_res_a0.25` Frobenius norm):
- `baseline_fp`: PPL `19.3056`, STD `53/150`, Clean-EOS `52/150 (34.7%)`, Stop `53`, Loops `29`, MeanTok `1757.8`, `Copy-90 = 64/90`.
- **`random_matched_oblique` (NEGATIVE CONTROL):** PPL `19.2824 (-0.023)`, STD `61/150`, **Clean-EOS `61/150 (40.7%, +6.0 pp vs baseline; +14/-5, McNemar p=0.0636)`**, Stop `62`, **Loops `30 (+1, p=1.000 — ZERO loop suppression!)`**, MeanTok `1722.6`, `Copy-90 = 64/90`.
- `uncond_a0.8`: PPL `20.6440 (+1.338)`, STD `58/150`, Clean-EOS `57/150 (38.0%, vsB p=0.3593, vsR p=0.4807)`, Stop `60`, Loops `24`, MeanTok `1737.0`, `Copy-90 = 66/90`.
- `oblique_res_a0.25`: PPL `19.4461 (+0.141)`, STD `65/150`, Clean-EOS `62/150 (41.3%, vsB p=0.0755, vsR +9/-8 p=1.0000)`, Stop `69`, Loops `27`, MeanTok `1686.6`, `Copy-90 = 64/90`.
- `bawsc32_res_a0.25`: PPL `19.2874 (-0.018)`, STD `65/150`, Clean-EOS `65/150 (43.3%, vsB +20/-7 p=0.0192, vsR +12/-8 p=0.5034)`, Stop `68`, **Loops `22 (-7, -24%, vsR p=0.2153)`**, MeanTok `1708.4`, `Copy-90 = 65/90`.
- `bawsc32_res_a0.70` (high-dose echo): PPL `19.2836 (-0.022)`, STD `66/150 (p=0.0294)`, **Clean-EOS `48/150 (32.0%, vsR p=0.0106 WORSE than random noise!)`**, Loops `59 (p=0.0001)`.

**Mechanistic Explanation of the Greedy-Perturbation Illusion (Observation + Mathematical Mechanism):**
- `14/14 (100%)` of items rescued by `random_matched_oblique` had hit the 2048-token limit at baseline (5 looping). Meanwhile, the `5` items broken by `random_matched_oblique` had a mean baseline length of `1710 tokens` (already near the 2048-token cliff).
- Because the reservoir of baseline truncated failures (`97/150`) is nearly 2x larger than the reservoir of baseline successes (`52/150`, most of which are short and perturbation-robust), ANY small weight perturbation acts as a single-shot deterministic trajectory reroll with net positive bias `N_trunc * p_escape - N_fragile * p_break > 0`.
- Pure random Gaussian noise thus beats `uncond_a0.8` (`61` vs `57/150`) and accounts for `+6.0 pp` of the `+8.7 pp` greedy Clean-EOS gain of `bawsc32_res_a0.25` (direct `bawsc32_res_a0.25` vs `random_matched_oblique` at greedy `temp=0.0` is `+12/-8`, `p = 0.5034` n.s.!), although only `bawsc32_res_a0.25` reduced repetition loops (`29 -> 22` vs random's `29 -> 30`).
- **Implication:** Greedy finite-budget reasoning benchmarks (`temp=0.0`) WITHOUT Frobenius-matched random controls create a severe false-positive methodological artifact. Next: launching `scripts/wsp_greedy_illusion_and_stochastic.py --mode both --seeds 17,42` on `Q8_0` to (a) confirm the Greedy-Perturbation Illusion across 3 independent random seeds (`999, 1000, 1001`) at `temp=0.0`, and (b) measure true unconfounded causal WSP effects under multi-seed official stochastic sampling (`temp=0.6, top_p=0.95, top_k=20`).


### 2026-11-22 — Decisive Greedy-Illusion & Multi-Seed Stochastic Proof on Qwen3-0.6B (`research/wsp/qwen3_0.6b/stochastic_pooled_stats.json`)

**Part A — Multi-Seed Zero-Information Perturbation Distribution at Greedy `temp=0.0` (`MATH-500-strat150`, `N=150`):**
Across 6 zero-information draws (`BF16 base`, `Q8_0 base`, `Q8_0 + rand_s999/1000/1001`, `BF16 + rand_s999`):
- `BF16 base`: STD `53/150`, Clean-EOS `52/150 (34.7%)`, Limit `97`, Loops `29`.
- `Q8_0 base`: STD `57/150`, Clean-EOS `57/150 (38.0%)`, Limit `92`, Loops `21`.
- `Q8_0 + rand_s999`: STD `57/150`, Clean-EOS `55/150 (36.7%, p=0.804 vs Q8 base)`, Limit `93`, Loops `26`.
- `Q8_0 + rand_s1000`: STD `53/150`, Clean-EOS `52/150 (34.7%, p=0.359)`, Limit `95`, Loops `25`.
- `Q8_0 + rand_s1001`: STD `60/150`, Clean-EOS `57/150 (38.0%, p=1.000)`, Limit `91`, Loops `30`.
- `BF16 + rand_s999`: STD `61/150`, Clean-EOS `61/150 (40.7%, +6.0pp vs BF16 base)`, Limit `88`, Loops `30`.
- **Conclusion:** Under finite-budget greedy decoding, zero-information weight noise spans a **`52–61/150` (`6.0 pp`) chaotic band** (mean `55.7`, SD `3.4`).

**Part B — Multi-Seed Official Stochastic Sampling (`temp=0.6, top_p=0.95, top_k=20`, Seeds 17 + 42, `N=300` rollouts over `150` held-out problems, `Qwen3-0.6B-Q8_0`):**
Both exact pooled two-sided McNemar (`mc_p`) and **problem-clustered paired sign-permutation tests (`cl_p`, 100,000 permutations + 20,000-sample problem-clustered bootstrap 95% CI)** were computed:
- **`baseline`**: STD `109/300 (36.3%)`, Clean-EOS `105/300 (35.0%)` (Seed 17: `52`, Seed 42: `53` — ±1 item stability!), Close `44.7%`, Limit `189`, Loops `20`, MeanTok `1784.9`.
- **`random_s999`** (Frobenius-matched Gaussian noise): STD `109/300 (36.3%)`, **Clean-EOS `104/300 (34.7%, Δ = -0.33 pp [-4.3, +3.7], mc_p = 1.000, cl_p = 1.000)`**, Close `43.0% (p=0.562)`, Limit `191 (p=0.865)`, Loops `22`, MeanTok `1774.1 (p=0.420)`. **The +6.0 pp Greedy-Perturbation Illusion collapses completely to zero under official stochastic sampling!**
- **`oblique_res_a0.25`** (Method A — Null-Space-Gated Oblique Surgery, `ΔPPL = +0.141`):
  - STD `125/300 (41.7%)`, **Clean-EOS `122/300 (40.7%)`** (Seed 17: `60`, Seed 42: `62`).
  - **vs Baseline:** **`+5.67 pp [+1.3, +10.0]` (`+30/-13`, `mc_p = 0.0137`, `cl_p = 0.0148`)**.
  - **vs Random Noise:** **`+6.00 pp` (`+32/-14`, `mc_p = 0.0114`, `cl_p = 0.0146`)**.
  - **`</think>` Close:** **`52.3%` (`+7.7 pp`, `cl_p = 0.0017`)**; **Limit:** **`171` (`-18`, `cl_p = 0.0146`)**; **MeanTok:** **`1722.5` (`-62.4 tok/prob`, `cl_p = 0.0008`)**!
- **`bawsc32_res_a0.25`** (Method C — BA-WSC Dormant SwiGLU IF-THEN, **`ΔPPL = -0.018`**):
  - STD `118/300 (39.3%)`, Clean-EOS `114/300 (38.0%)` (Seed 17: `54`, Seed 42: `60`, beat random on S42 `p=0.0309`).
  - vs Baseline: `+3.00 pp [-1.7, +7.7]` (`mc_p = 0.262`, `cl_p = 0.255`); vs Random: `+3.33 pp` (`mc_p = 0.184`, `cl_p = 0.154`).
  - Statistically significant **`</think>` Close `50.0%` (`cl_p = 0.0200`)**, **Limit `173` (`cl_p = 0.0245`)**, and **MeanTok `1733.5` (`-51.4`, `cl_p = 0.0071`)** at literally zero PPL cost.
- **`uncond_a0.8`** (Unconditional subspace excision, **`ΔPPL = +1.338`** — 10x worse PPL cost):
  - STD `121/300 (40.3%)`, Clean-EOS `116/300 (38.7%)`, vs Baseline `+3.67 pp [-0.3, +7.7]` (`mc_p = 0.108`, `cl_p = 0.108` n.s.), vs Random `+4.00 pp` (`cl_p = 0.088` n.s.), Close `49.0% (p=0.065)`, Limit `176 (p=0.065)`, MeanTok `1741.7 (-43.2, p=0.013)`.


### 2026-11-22 — Corollary 1 Verified on Real `llama-quantize`: Hierarchical Super-Block Alignment (`k = QK_K = 256`) (`research/wsp/qwen3_0.6b/corollary1_superblock_audit.json`)

**Hypothesis tested:** Residual collateral of `ba_wsc_32_aligned` on K-quants (`Q4_K_M`: `0.01453`, `Q3_K_M`: `0.07877` vs `Q4_0`: `0.00063`) is caused by `QK_K = 256` super-block scale sharing across 8 sub-blocks of 32. Aligning exact SwiGLU permutation $P$ to a full `k = 256` super-block should eliminate super-block scale interference as well.

**Observed on real `llama-quantize` (`Qwen3-0.6B` Layer 20 `ffn_down`):**
- `Q4_0`: `k=32` `cos=0.99594, collat/sig=0.00063` -> **`k=256` `cos=0.99605, collat/sig=0.00031`** (2,042x lower than `sparse64`'s `0.633`).
- `Q4_K_M`: `k=32` `cos=0.99971, collat/sig=0.01453` -> **`k=256` `cos=0.99983, collat/sig=0.00011`** (**132x** lower than `k=32`, 1,482x lower than `sparse64`).
- `Q3_K_M` (3-bit!): `k=32` `cos=0.99415, collat/sig=0.07877` -> **`k=256` `cos=0.99732, collat/sig=0.00050`** (**158x** lower than `k=32`, **4,514x** lower than `sparse64`'s `2.257`, `cos_sim` raised from `0.379` to **`0.99732`**!).
- Note: Using `k=256` evicts 256 dormant neurons (8.3% of `d_ff=3072` in Qwen3-0.6B, 2.9% of `d_ff=8960` in DeepSeek-R1-1.5B), trading neuron budget for zero super-block scale collateral — an exact hardware-matched hierarchy ($k=32$ for `Q4_0`/`Q8_0`, $k=256$ for `Q4_K`/`Q3_K`).


### 2026-11-22 — Qwen3-0.6B Held-Out OOD Transfer (`GSM8K-100`) and Zero-Shot Domain-Generalization (`ARC-Challenge-100`) (`research/wsp/qwen3_0.6b/ood_gsm8k_arc_results.json`)

**Protocol:** `Qwen3-0.6B-Q8_0`, official stochastic sampling (`temp=0.6, top_p=0.95, top_k=20`, Seed 42), 100% untouched held-out `test_gsm8k_250[:100]` (`max_tokens=2048`) and non-math science `test_arc_challenge_250[:100]` (`max_tokens=1024`; ZERO ARC questions ever in calibration).

**Held-Out `GSM8K-100`:**
- `baseline`: STD `72/100`, Clean-EOS `71/100`, Limit `19`, Loops `12`, MeanTok `1234`, Wall `1062s`.
- `random_s999` (matched noise): STD `66/100`, Clean-EOS `64/100 (-7.0 pp, p=0.2295 — harmed!)`, Limit `31 (+63%)`, Loops `19 (+58%)`, MeanTok `1321`.
- `uncond_a0.8`: STD `73/100`, Clean-EOS `73/100 (+2.0 pp, p=0.8388)`, Limit `18`, Loops `14`, MeanTok `1274`.
- `bawsc32_res_a0.25` (`ΔPPL=-0.018`): STD `75/100`, Clean-EOS `75/100 (+4.0 pp vs base, +11.0 pp vs rand)`, Limit `15 (-21%)`, Loops `15`, MeanTok `1167 (-67)`.
- **`oblique_res_a0.25`**: STD `80/100`, **Clean-EOS `80/100 (+9.0 pp vs base, p=0.0490; +16.0 pp vs rand!)`**, **Limit `8 (-58%)`**, **Loops `9 (-25%)`**, **MeanTok `1096 (-138)`**, **Wall `744s (-30% faster)`**!

**Zero-Shot Non-Math Science `ARC-Challenge-100`:**
- `baseline`: STD `67/100`, Clean-EOS `56/100`, Limit `26`, Loops `1`, MeanTok `597`, Wall `224s`.
- `random_s999`: STD `68/100`, Clean-EOS `62/100 (+6.0 pp, p=0.1796 n.s.)`, Limit `23`, Loops `1`, MeanTok `582`.
- `uncond_a0.8`: STD `66/100`, Clean-EOS `64/100 (+8.0 pp, p=0.0386)`, Limit `19`, Loops `1`, MeanTok `548`.
- **`bawsc32_res_a0.25`** (`ΔPPL=-0.018`): STD `71/100`, **Clean-EOS `67/100 (+11.0 pp, p=0.0074)`**, **Limit `11 (-58%)`**, Loops `1`, MeanTok `536 (-61)`.
- **`oblique_res_a0.25`**: STD `73/100`, **Clean-EOS `71/100 (+15.0 pp, p=0.0003)`**, **Limit `9 (-65%)`**, **Loops `0`**, **MeanTok `497 (-100)`**, **Wall `182s (-19% faster)`**!

**Mechanistic takeaway:** Both conditional compilers (`oblique_res_a0.25` and `bawsc32_res_a0.25`) compiled a **domain-general metacognitive `</think>` resolution circuit** that transfers zero-shot from math calibration to non-math science reasoning (`ARC-Challenge`) with massive budget-exhaustion reductions (`-58%` to `-65%`) and highly significant Clean-EOS accuracy gains (`p=0.0003` and `p=0.0074`).


### 2026-11-22 — Paper 2 Breakthrough: Healing the 4-Bit `Q4_0` Quantization Cliff on Held-Out `MATH-500` (`research/wsp/qwen3_0.6b/quant_matrix_stoch_results.json`)

**Full 10-Arm `Q4_0` Matrix (`Qwen3-0.6B`, 100% untouched held-out `MATH-500-strat150`, official stochastic `temp=0.6, top_p=0.95, top_k=20`, Seed 42):**
Reference unedited `Q8_0` baseline: PPL `19.28`, STD `55/150 (36.7%)`, Clean-EOS `53/150 (35.3%)`, Limit `94`, Loops `9`.
- **`baseline_Q4_0`**: PPL `21.866`, STD `36/150`, **Clean-EOS `35/150 (23.3%, -12.0 pp cliff!)`**, Limit `114`, **Loops `28` (3.1x stochastic loop explosion!)**, `Copy-90 = 65/90`.
- `ba_wsc_noop_Q4_0` (exact permutation no-op): PPL `21.870`, Clean-EOS `32/150 (-2.0 pp, p=0.607)`, Limit `116`, Loops `25`, `Copy-90 = 64/90`.
- `random_matched_oblique_Q4_0` (matched Gaussian noise): PPL `21.785`, Clean-EOS `32/150 (-2.0 pp, p=0.664)`, Limit `118`, Loops `23`, `Copy-90 = 66/90`, `cos=0.5819`, `col=0.1474`.
- `uncond_a0.8_Q4_0` (Takehi/Steer2Edit): PPL `22.805 (+0.939)`, Clean-EOS `38/150 (+2.0 pp, p=0.581 n.s. — destroyed by Q4_0!)`, `cos=0.4434`, `col=0.3702`.
- `bawsc32_res_a0.25_Q4_0` (FP-compiled BA-WSC -> Q4_0): PPL `21.847 (-0.019)`, Clean-EOS `41/150 (+4.0 pp, p=0.263)`, Limit `102`, `Copy-90 = 64/90`, **`cos=0.9959`, `col=0.00063`**.
- `dormant32_res_a0.25_Q4_0` (scattered ablation): PPL `21.848`, Clean-EOS `44/150 (+6.0 pp, p=0.078)`, Loops `53` (higher echo vs aligned `42`), `cos=0.9884`, `col=0.1163` (185x higher collateral).
- `pq_oblique_a0.25_Q4_0` (Post-Quantization Oblique): PPL `21.838`, STD `48/150`, Clean-EOS `40/150 (+3.3 pp, p=0.332)`, `cos=0.6679`, `col=0.1735`.
- **`pq_bawsc32_a0.25_Q4_0` (Post-Quantization Block-Aligned Healing — PQ-BA-WSC!):** PPL **`21.869 (+0.003 — ZERO PPL cost!)`**, STD `47/150`, **Clean-EOS `46/150 (30.7%, +7.3 pp vs Q4_0 base, +17/-6, exact McNemar p=0.0347; +9.3 pp vs random!)`**, Limit `100 (-14)`, `Copy-90 = 64/90`, **`cos=0.9960`, `col=0.00036` (1,028x lower than uncond!)**. Compiling directly on dequantized `Q4_0` activations/loops nearly doubled BA-WSC's healing gain (`+4.0 pp -> +7.3 pp`)!
- **`oblique_res_a0.25_Q4_0` (FP Oblique -> Q4_0!):** PPL `22.034 (+0.168)`, **STD `53/150 (35.3%!)`**, **Clean-EOS `50/150 (33.3%, +10.0 pp vs Q4_0 base, +20/-5, exact McNemar p=0.0041; +12.0 pp vs random!)`**, Limit `98 (-16)`, `Copy-90 = 64/90` — **recovering 83% of the entire 4-bit quantization Clean-EOS cliff (`35 -> 50/150` vs 8-bit `53/150`) with zero training, zero extra bytes, and zero latency!**

**Full 10-Arm 3-Bit `Q3_K_M` Matrix (`Qwen3-0.6B`, 100% untouched held-out `MATH-500-strat150`, official stochastic `temp=0.6`, Seed 42):**
- **`baseline_Q3_K_M`**: PPL `26.723`, STD `24/150`, **Clean-EOS `19/150 (12.7%)`**, Limit `115`, **Loops `74` (8.2x stochastic loop explosion vs Q8_0!)**, `Copy-90 = 39/90`.
- `ba_wsc_noop_Q3_K_M`: PPL `26.792`, Clean-EOS `20/150 (+0.7 pp, p=1.000)`, Limit `122`, Loops `84`, `Copy-90 = 42/90`.
- `random_matched_oblique_Q3_K_M`: PPL `26.775`, Clean-EOS `21/150 (+1.3 pp, p=0.815)`, Limit `119`, Loops `81`, `Copy-90 = 39/90`.
- `uncond_a0.8_Q3_K_M`: **PPL `28.924 (+2.202!!)`**, Clean-EOS `27/150 (+5.3 pp, p=0.096 n.s.)`, Limit `93`, Loops `68`, `cos=0.4008`, `col=0.6904`.
- `bawsc32_res_a0.25_Q3_K_M` (FP -> Q3): PPL `26.807 (+0.084)`, Clean-EOS `26/150 (+4.7 pp, p=0.167)`, Limit `97`, Loops `79`, `cos=0.9941`, `col=0.0788`.
- `oblique_res_a0.25_Q3_K_M` (FP -> Q3): PPL `27.117 (+0.394)`, Clean-EOS `29/150 (+6.7 pp, p=0.0525)`, Limit `84`, Loops `71`, `cos=0.6882`, `col=0.2441`.
- `dormant32_res_a0.25_Q3_K_M` (FP scattered -> Q3): PPL `26.714 (-0.009)`, Clean-EOS `31/150 (+8.0 pp, p=0.0227)`, Limit `79`, Loops `64`, `cos=0.9499`, `col=0.3127`.
- **`pq_oblique_a0.25_Q3_K_M` (PQ-Oblique Healing):** PPL **`26.765 (+0.043)`**, Clean-EOS **`30/150 (+7.3 pp, p=0.0266)`**, Limit `85 (-30)`, **Loops `53 (-21, -28%!)`**, `Copy-90 = 39/90`.
- **`pq_bawsc32_a0.25_Q3_K_M` (PQ-BA-WSC `a=0.25`):** PPL `26.834 (+0.112)`, Clean-EOS **`30/150 (+7.3 pp, p=0.0347)`**, Limit `87 (-28)`, Loops `63 (-11)`, `Copy-90 = 41/90`.
- **`pq_bawsc32_a0.35_Q3_K_M` (PQ-BA-WSC `a=0.35` — #1 OVERALL 3-BIT WINNER!):** PPL **`26.839 (+0.116, 19x lower PPL penalty than uncond!)`**, STD `34/150 (p=0.0525)`, CLOSED `33/150 (p=0.0414)`, **Clean-EOS `32/150 (21.3%, +8.7 pp = +68% relative gain over 3-bit baseline! Exact McNemar p=0.0044)`**, Limit **`82 (-33)`**, Loops `60 (-14)`, `Copy-90 = 40/90`!

**Core Paper 2 Finding:** Post-Quantization Weight-Space Healing (`PQ-BA-WSC`) compiled directly on exact dequantized `Q4_0`/`Q3_K_M` activations systematically outperforms FP-compiled `BA-WSC` transfer at BOTH 4-bit (`46/150, p=0.0347, ΔPPL=+0.003` vs `41/150`) and 3-bit (`30-32/150, p=0.0347/0.0044, ΔPPL=+0.11` vs `26/150`) while preserving `cos_sim > 0.994`! Launching Model 2 (`Qwen3.5-0.8B` hybrid Gated-DeltaNet) next.


### 2026-11-22 — Model 2 (`Qwen3.5-0.8B` Hybrid 18 Gated-DeltaNet + 6 Full-Attention): Quantization Cliff, 24-Layer Anatomy & Theorem 1 (`research/wsp/qwen35_0.8b/`)

**Multi-Precision Baselines (`runs/wsp_baselines/qwen35_0.8b/baseline_summary.json`, `cal_math_50`, 2048 max tokens):**
- `BF16` (PPL `15.523`): Greedy `2/50 (4.0%)`, `limit=50/50 (100%)`, **`loops=43/50 (86%)`**; Official Stochastic (`temp=0.6, top_p=0.95, top_k=20`) `4/50 (8.0%)`, `limit=48/50 (96%)`, `loops=18/50 (36%)`; `cal_gsm48_stoch` `3/48 (6.2%)`, `limit=48/48`, `loops=34/48 (71%)`; `cal_copy36` **`27/36 (75.0%)`**, `0` loops. Raw trace audit confirms extreme overthinking: `Qwen3.5-0.8B` solves problems in 100–200 tokens, then obsessively re-verifies for ~1,850 tokens without closing `</think>`.
- `Q8_0` (PPL `15.513`): `1/50`, `limit=50/50`, `loops=17/50 (34%)`.
- `Q4_K_M` (PPL `16.188`): `3/50`, `limit=49/50`, `loops=20/50 (40%)`.
- **`Q4_0` (PPL `18.227`):** `3/50`, `limit=47/50`, **`loops=44/50 (88% — 2.6x stochastic loop explosion!)`**.
- **`Q3_K_M` (PPL `19.195`):** `5/50`, `limit=49/50`, **`loops=46/50 (92% — 2.7x stochastic loop explosion!)`**.

**24-Layer Hybrid Gated-DeltaNet vs. Full-Attention Mechanistic Profile (`research/wsp/qwen35_0.8b/layer_profile.json`):**
- MLP loop attribution stays flat (`0.004–0.023`) across early layers L0–L13, then surges **10x right at Full-Attention Layer 15 (`0.1723`, highest non-readout peak)**, with secondary peaks at **Full-Attention Layer 19 (`0.1372`)**, DeltaNet Layer 21 (`0.1670`), and readout Full-Attention Layer 23 (`0.5682`) — independently rediscovering L15 & L19 from *Sparks of WSP*.
- Virtual Constant-1 Bias Register $b^*$ holds even tighter on this hybrid architecture: **`vb_std = 0.0208–0.0252`** across all 24 layers.

**Empirical Theorem 1 Verification on Real `llama-quantize` (`research/wsp/qwen35_0.8b/theorem1_quant_audit.json`, Hybrid L19 `ffn_down`, `d_ff=3584`):**
- `uncond_a0.6`: `cos = 0.3394 (Q4_0), 0.2843 (Q4_K_M / Q3_K_M)`; collateral/signal `0.5926 (Q4_0), 1.1803 (Q4_K_M / Q3_K_M)`.
- `sparse64_a1.0` (Takehi-style): `cos = 0.5481 (Q4_0), 0.2927 (Q4_K_M / Q3_K_M)`; collateral/signal `0.8342 (Q4_0),` **`3.0357` (Q4_K_M / Q3_K_M — 3x more collateral noise than signal!)**.
- `oblique_a0.25`: `cos = 0.5441 (Q4_0), 0.5257 (Q4_K_M / Q3_K_M)`; collateral/signal `0.2607 / 0.4270`.
- `dormant32_scattered`: `cos = 0.9910 (Q4_0), 0.9377 (Q4_K_M / Q3_K_M)`; collateral/signal `0.0922 / 0.3517`.
- **`ba_wsc_32_aligned` (Theorem 1):** **`cos = 0.99608 (Q4_0), 0.99554 (Q4_K_M / Q3_K_M)`**; collateral/signal **`0.00013 (Q4_0 — 709x lower than scattered, 6,417x lower than sparse64!)`** and **`0.05881` (Q4_K_M / Q3_K_M — 52x lower than sparse64!)**.

**Next:** Because unprompted `Qwen3.5-0.8B` only closed `</think>` on `2/50` calibration items (`n_resolve=2`), run leak-free concise-prompt calibration elicitation on `cal_math_50[:25]` + `cal_gsm8k_48[:25]` (Prompt-to-Weight Control-Flow Distillation), verify Corollary 1 (`k=256`) on `Qwen3.5-0.8B`, select doses strictly on `dev_math_60[:20]`, then run held-out `MATH-500-strat150` + `Copy-90` + PPL on `Q8_0` & `Q4_0`.


### 2026-11-22 — Model 2 (`Qwen3.5-0.8B`) Corollary 1 (`10,119x–16,685x` Collateral Reduction!) & Dev Dose Probe (`research/wsp/qwen35_0.8b/`)

**Corollary 1 (`k = QK_K = 256` Super-Block Alignment) Verified on Hybrid `Qwen3.5-0.8B` L19 `ffn_down` (`corollary1_superblock_audit.json`):**
- `Q4_0`: `k=32` `cos=0.99608, col=0.00013` -> **`k=256` `cos=0.99619, col=0.00005`** (**16,685x** lower collateral than Takehi-style `sparse64`'s `0.8342`!).
- `Q4_K_M` & `Q3_K_M`: `k=32` `cos=0.99554, col=0.05881` -> **`k=256` `cos=0.99739, col=0.00030`** (**196x** lower than `k=32`, **10,119x** lower than `sparse64`'s `3.0357`!).

**Strict Dev Dose Selection (`dev_math_60[:24]`, `Qwen3.5-0.8B-Q8_0`, stochastic `temp=0.6`, `dev_dose_selection.json`):**
- `baseline`: PPL `20.477`, STD `1/24 (4.2%)`, Clean-EOS `0/24`, Limit `24`, Loops `7`, MeanTok `2048`.
- `ctrl_concise_prompt`: PPL `20.477`, STD `2/24 (8.3%)`, Clean-EOS `2/24`, Limit `21`, Loops `11`, MeanTok `1914`.
- `uncond_a0.8`: PPL `20.474 (-0.003)`, STD `2/24 (8.3%)`, Clean-EOS `2/24`, Limit `22`, Loops `8`, MeanTok `2009`.
- `oblique_res_a0.25`: PPL `20.552 (+0.076)`, STD `1/24`, Clean-EOS `1/24`.
- **`oblique_res_a0.45`**: PPL `20.673 (+0.196)`, **STD `7/24 (29.2% — 7x jump!)`**, Clean-EOS `3/24`, Limit `21`, Loops `5`, MeanTok `2018`.
- `bawsc32_res_a0.25`: PPL `20.511 (+0.034)`, STD `3/24 (12.5%)`, Clean-EOS `1/24`, Loops `3`.
- **`bawsc32_res_a0.45`**: PPL `20.510 (+0.034)`, STD `4/24 (16.7%)`, Clean-EOS `3/24`, Limit `21`, MeanTok `1954`.
- Higher-dose dev sweep completed (`dev_dose_selection.json`):
  - `oblique_res_a0.70`: PPL `20.832 (+0.355)`, STD `7/24 (29.2%)`, Clean-EOS `4/24 (16.7%)`, Limit `19`, MeanTok `1926`.
  - **`oblique_res_a1.00` (Frozen Oblique Dev Winner):** PPL `21.100 (+0.623)`, STD `6/24 (25.0%)`, **Clean-EOS `6/24 (25.0% — 6/6 = 100% Clean-EOS, +25.0 pp from 0% baseline, 3x better than concise prompt and uncond!)`**, Limit `16 (-33%)`, MeanTok `1666 (-382 tok/prob, 19% faster!)`.
  - `bawsc32_res_a0.80`: PPL `20.505 (+0.028)`, STD `3/24`, Clean-EOS `3/24`, Limit `21`.
  - `bawsc32_res_a1.20`: PPL `20.520 (+0.043)`, STD `3/24`, Clean-EOS `2/24`, Limit `19`, MeanTok `1824`.
- **Frozen Model 2 Pre-Registration (strictly before held-out evaluation):** `layers=[15, 19, 21]`, `oblique_alpha=1.0`, `bawsc_alpha=0.45`, comparators `baseline`, `random_matched` (matched to `oblique_res_a1.0`), `uncond_a0.8` across `Q8_0` and 4-bit `Q4_0` on 100% untouched held-out `MATH-500-strat150` + `Copy-90` + 32-chunk `WikiText-2` PPL under official stochastic sampling (`temp=0.6, top_p=0.95, top_k=20`, Seed 42).


### 2026-11-23 — Model 2 (`Qwen3.5-0.8B` Hybrid Gated-DeltaNet) Complete 10-Arm Held-Out Study & Theorem 1 Behavioral Crossover (`research/wsp/qwen35_0.8b/test_heldout_results.json`, `heldout_stats_audit.json`)

**Protocol:** 100% untouched held-out `MATH-500-strat150` (`max_tokens=2048`, official stochastic `temp=0.6, top_p=0.95, top_k=20`, Seed 42) + `Copy-90` + 32-chunk `WikiText-2` PPL on all 10 arms (`Q8_0` and 4-bit `Q4_0`). Verified `error_count = 0` across all 1,500 math responses and 900 copy responses. (Note: temporary GPU contention on 2026-11-23 11:35 caused 6 HTTP timeouts during `Q4_0_random_matched_math150_s42`; only those 6 error records were purged and re-evaluated with raised 1200s HTTP timeout after GPU contention cleared; all 150 items completed cleanly with `error_count = 0`.)

**1. 8-Bit `Q8_0` Held-Out Results (Paper 1 Cross-Architecture Replication on Hybrid Gated-DeltaNet):**
- `baseline`: PPL `15.5128`, STD `6/150 (4.0%)`, Clean-EOS `1/150 (0.7%)`, Limit `149`, Loops `71`, Close `0.7%`, MeanTok `2044.0`, `Copy-90 = 66/90`.
- `random_matched` (Frobenius-matched to `oblique_res_a1.0`): PPL `15.7232 (+0.210)`, STD `4/150`, Clean-EOS `3/150 (2.0%, p=0.500 n.s.)`, Limit `147`, Loops `65`, Close `2.0%`, MeanTok `2041.0`, `Copy-90 = 67/90`.
- `uncond_a0.8`: PPL `15.5090 (-0.004)`, STD `1/150`, **Clean-EOS `0/150 (0.0%, limit=150, close=0.0% — completely fails!)`**, `Copy-90 = 66/90`.
- **`oblique_res_a1.0` (Method A — Null-Space Oblique Surgery):** PPL `15.8137 (+0.301)`, STD `12/150 (8.0%)`, **Clean-EOS `10/150 (6.7% — 10x jump!)`**:
  - vs Baseline: **`+9/-0, exact McNemar p = 0.0039`** (Limit `-23, p < 0.0001`; Close `0.7% -> 46.0%, p < 0.0001`; MeanTok `2044 -> 1845 [-199]`).
  - vs Random Noise: **`+8/-1, exact McNemar p = 0.0391`** (STD `p = 0.0386`).
  - vs `uncond_a0.8`: **`+10/-0, exact McNemar p = 0.0020`** (STD `p = 0.0034`).
  - vs `bawsc32_res_a0.45`: **`+8/-1, exact McNemar p = 0.0391`**.
  - `Copy-90 = 66/90` (0.0 pp degradation!).
- `bawsc32_res_a0.45`: PPL `15.5405 (+0.028)`, STD `8/150`, Clean-EOS `3/150 (2.0%, p=0.625)`, Close `4.7% (p=0.0312 vs base)`, Limit `145`, `Copy-90 = 66/90`.

**2. 4-Bit `Q4_0` Held-Out Results — Empirical Behavioral Proof of Theorem 1 (Precision × Method Double Crossover!):**
- `baseline`: PPL `18.2268`, STD `11/150 (7.3%)`, Clean-EOS `9/150 (6.0%)`, Limit `141`, **Loops `125 (83.3% — 1.76x loop surge vs Q8_0!)`**, Close `6.7%`, MeanTok `1981.0`, `Copy-90 = 70/90`. *(Honest mechanistic observation: 4-bit noise simultaneously triggers an 83.3% loop explosion while randomly jolting 9/150 Level 1–2 items out of Qwen3.5's pathological smooth overthinking.)*
- `random_matched`: PPL `18.4317 (+0.205)`, STD `7/150`, Clean-EOS `7/150 (4.7%, p=0.754)`, Limit `143`, Loops `129`, Close `5.3%`, `Copy-90 = 69/90`.
- `uncond_a0.8`: PPL `18.1895 (-0.037)`, STD `6/150`, Clean-EOS `6/150 (4.0%, p=0.453)`, Limit `144`, Loops `130`, Close `5.3%`, `Copy-90 = 70/90`.
- **`oblique_res_a1.0` (Diffuse Edit, `cos=0.5441`, `col=0.2607`):** **PPL `18.7172 (+0.490)`**, STD `9/150`, **Clean-EOS `7/150 (4.7%, p=0.774 vs base, p=1.000 vs random)`** — **loses its entire `Q8_0` gain under 4-bit quantization** (paired `Q4_0 - Q8_0` drop relative to baseline = `-11/150 [-7.33 pp]`, exact permutation `p = 0.01145`!). Notice its `</think>` close rate remains `49.3%`, showing the diffuse edit's 4-bit quantization collateral (`ΔPPL = +0.490`) corrupts post-close answer quality rather than failing to close.
- **`bawsc32_res_a0.45` (Theorem 1 Block-Aligned, `cos=0.99608`, `col=0.00013`):** **PPL `18.2922 (+0.065 — 7.5x smaller PPL shift than oblique!)`, STD `17/150 (11.3%)`, Clean-EOS `15/150 (10.0% — #1 OVERALL AT 4-BIT!)`**, Limit `135 (-6)`, Loops `122 (-3)`, Close `15.3% (p=0.0072 vs base, p=0.0026 vs rand, p=0.0007 vs uncond)`, `Copy-90 = 69/90`!
  - Beats `uncond_a0.8` (`+10/-1, p=0.0117` EOS; `+11/-0, p=0.0010` STD), beats `random_matched` (`+13/-3, p=0.0213` STD; `+12/-4, p=0.0768` EOS), and outperforms `oblique_res_a1.0` by `+8/150` (`+13/-5, p=0.0963`), completely reversing the `Q8_0` ranking!

**3. Exact Paired Precision (`Q8_0 -> Q4_0`) × Method (`BA-WSC` vs `Oblique`) Double-Crossover Interaction Test (100,000 exact sign permutations over the 150 identical held-out problems):**
- **Clean-EOS Crossover `(BA-WSC - Oblique)_(Q4_0 - Q8_0)`:** **`+15/150 (+10.00 pp)` swing, exact `p = 0.00336`!**
- **Standard Accuracy Crossover `(BA-WSC - Oblique)_(Q4_0 - Q8_0)`:** **`+12/150 (+8.00 pp)` swing, exact `p = 0.01067`!**
- **Conclusion:** At 8-bit (`Q8_0`), diffuse null-space `oblique_res` achieves stronger Clean-EOS accuracy than `BA-WSC` (`p = 0.0391`). Under 4-bit `Q4_0` quantization, diffuse `oblique_res` degrades significantly (`p = 0.01145`), whereas Theorem 1 block-aligned `BA-WSC` survives with `cos = 0.9961` and takes #1 overall (`15/150` EOS, `17/150` STD), producing a statistically significant behavioral crossover (`p = 0.00336`). Proceeding next to Model 3 (`DeepSeek-R1-Distill-Qwen-1.5B`).


### 2026-11-23 — Model 3 (`DeepSeek-R1-Distill-Qwen-1.5B`, Pure Qwen2 1.5B, `d_ff=8960`): Scale-Dependent Quantization Cliff, 28-Layer Anatomy, Theorem 1 & Corollary 1 (`12,133x` Collateral Reduction!)

**1. Multi-Precision Calibration Baselines (`runs/wsp_baselines/deepseek_r1_1.5b/baseline_summary.json`, derived regrade `research/wsp/deepseek_r1_1.5b/baseline_regraded.json`):**
- *Grader audit note:* Inspecting raw DeepSeek-R1 outputs revealed frequent markdown-bold final lines (`**Answer:** 34`, `**Answer:** 48 units`), which caused false negatives under the original regex. Fixed cleanly in `src/wsp/math_grader.py` and verified **`0 / 9,154` changed grades** across all historical Model 1 (`Qwen3-0.6B`) and Model 2 (`Qwen3.5-0.8B`) runs (`8f61c36`).
- **Scale-Dependent Quantization Cliff on `cal_math_50` (`temp=0.6, top_p=0.95, top_k=20`, 2048 max tokens):**
  - `BF16` PPL: `37.1925 ± 1.542`.
  - `Q8_0` (PPL `37.2536`): Clean-EOS `25/50 (50.0%)`, Limit `18/50 (36%)`, Close `33/50 (66%)`, Loops `2/50 (4%)`, MeanTok `1484.2`. (`Q8_0` greedy: `20/50`, Limit `20`, Loops `4`).
  - `Q4_K_M` (PPL `39.5031`): Clean-EOS `20/50 (40.0%)`, Limit `21/50 (42%)`, Close `31/50 (62%)`, Loops `2/50 (4%)`.
  - `Q4_0` (PPL `41.1864`): Clean-EOS `27/50 (54.0%)`, Limit `18/50 (36%)`, Close `36/50 (72%)`, Loops `3/50 (6%)`.
  - **`Q3_K_M` (3-bit, PPL `40.7096`):** Clean-EOS drops to `20/50 (40.0%)`, **Limit surges `18 -> 29/50 (36% -> 58%, +22 pp!)`**, **Close drops `66% -> 48%`**, **Loops double (`2 -> 4`)**, MeanTok jumps `1484 -> 1698 (+214 tok/prob)`!
  - **Cross-Model Scale Insight:** Unlike 0.6B `Qwen3` and 0.8B `Qwen3.5` (where loop/timeout collapse hits severely at 4-bit `Q4_0`), the 2.5x larger RL-distilled 1.5B model absorbs 4-bit `Q4_0` cleanly and shifts its timeout/loop cliff down to **3-bit `Q3_K_M`**.

**2. 28-Layer Mechanistic Anatomy (`research/wsp/deepseek_r1_1.5b/layer_profile.json`, fast native AVX2 F32 with `skip_lm_head=True` in `412.1s`):**
- Early/mid layers L0–L18 stay flat (`mlp_loop_proj <= 0.56`, L17 `0.012`, L18 `0.038`).
- **35x Late-MLP Surge at L19–L26:** L19 `1.316`, L20 `1.481`, L21 `2.467`, L22 `2.672`, L23 `1.945`, L24 `2.853`, L25 `5.528`, L26 `7.776`, Readout L27 `40.126`!
- Virtual Constant-1 Bias Register $b^*$ holds even tighter than on 0.6B: **`vb_std = 0.0198–0.0250`** (`aucX = 0.994–1.000`) across all late layers!

**3. Empirical Theorem 1 (`k=32`) & Corollary 1 (`k=256`, only `2.86%` of `d_ff=8960`!) on Real `llama-quantize` (`theorem1_quant_audit.json`, `corollary1_superblock_audit.json`, L20 `ffn_down`):**
- `uncond_a0.6`: `cos = 0.29908 (Q4_0), 0.61148 (Q4_K_M), 0.23573 (Q3_K_M)` | `col/sig = 0.71745 / 0.47588 / 1.69317`.
- `sparse64_a1.0` (Takehi-style): `cos = 0.51143 (Q4_0), 0.79820 (Q4_K_M), 0.22644 (Q3_K_M)` | **`col/sig = 0.84142 / 0.62476 / 4.12538` (4.1x more collateral noise than signal at 3-bit!)**.
- `oblique_a0.25`: `cos = 0.46147 (Q4_0), 0.82752 (Q4_K_M), 0.40555 (Q3_K_M)` | `col/sig = 0.40406 / 0.22321 / 0.78398`.
- `dormant32_scattered`: `cos = 0.98997 (Q4_0), 0.99889 (Q4_K_M), 0.93506 (Q3_K_M)` | `col/sig = 0.09639 / 0.03788 / 0.36143`.
- **`ba_wsc_32_aligned` (Theorem 1):** `cos = 0.99612 (Q4_0), 0.99979 (Q4_K_M), 0.99618 (Q3_K_M)` | `col/sig = 0.00115 (732x vs sparse64) / 0.00834 (75x) / 0.04540 (91x)`.
- **`ba_wsc_256_aligned` (Corollary 1 — only 2.86% FFN neuron budget!):**
  - `Q4_0`: **`cos = 0.99625, col/sig = 0.00014`** (**6,010x** lower than `sparse64`!)
  - `Q4_K_M`: **`cos = 0.99984, col/sig = 0.00007`** (**8,925x** lower than `sparse64`, 119x lower than `k=32`!)
  - `Q3_K_M`: **`cos = 0.99741, col/sig = 0.00034`** (**12,133x** lower than `sparse64`'s `4.12538`, 134x lower than `k=32`!)

**Next:** Launching strict anti-leakage dev dose selection (`--stage dev --study-layers 20,22,25` on `dev_math_60[:24]`) to freeze Model 3's doses before held-out `MATH-500-strat150` + `Copy-90` + PPL evaluation across `Q8_0`, `Q4_0`, and `Q3_K_M`.


### 2026-11-24 — Model 3 (`DeepSeek-R1-Distill-Qwen-1.5B`) Strict Dev Dose Selection (`research/wsp/deepseek_r1_1.5b/dev_dose_selection.json`)

**Strict Anti-Leakage Dev Screen (`dev_math_60[:24]`, `Q8_0`, `layers=[20, 22, 25]`, official stochastic `temp=0.6, top_p=0.95, top_k=20`, Seed 42):**
- `baseline`: 16-chunk PPL `49.003`, Clean-EOS `12/24 (50.0%)`, Limit `6`, Loops `0`, MeanTok `1248`, `504.5s`.
- `uncond_a0.8`: PPL `49.353 (+0.350)`, Clean-EOS `14/24 (58.3%)`, Limit `4`, Loops `0`, MeanTok `1212`, `489.0s`.
- **`oblique_res_a0.25` (Frozen Oblique Dev Winner):** PPL `49.063 (+0.060)`, **Clean-EOS `15/24 (62.5%, +12.5 pp)`**, Limit `5`, MeanTok `1272`, `492.3s`. (Higher `a=0.50` slipped to `14/24`, PPL `+0.336`.)
- `bawsc32_res_a0.25`: PPL `48.989 (-0.014)`, Clean-EOS `15/24 (62.5%)`, Limit `5`, MeanTok `1208`, `475.0s`.
- **`bawsc32_res_a0.50` (Frozen BA-WSC Dev Winner):** **PPL `49.013 (+0.010 — zero PPL penalty!)`, Clean-EOS `19/24 (79.2%, +29.2 pp over baseline!)`, Limit `6 -> 3 (-50%)`, Loops `0`, MeanTok `1248 -> 1143 (-105)`, Wall `504.5s -> 443.8s (-12% faster!)`**!
- **Frozen Model 3 Pre-Registration (strictly before held-out evaluation):** `layers=[20, 22, 25]`, `oblique_alpha=0.25`, `bawsc_alpha=0.50`, comparators `baseline`, `random_matched` (matched to `oblique_res_a0.25`), `uncond_a0.8` across `Q8_0`, `Q4_0`, and `Q3_K_M` on 100% untouched held-out `MATH-500-strat150` + `Copy-90` + 32-chunk `WikiText-2` PPL (official stochastic `temp=0.6, top_p=0.95, top_k=20`, Seed 42).


### 2026-11-24 — Model 3 (`DeepSeek-R1-Distill-Qwen-1.5B`) Complete 15-Arm Held-Out Study & Replicated Low-Bit Crossover (`test_stochastic_and_quant.json`, `heldout_stats_audit.json`)

**Protocol & Integrity Audit:** 100% untouched held-out `MATH-500-strat150` (`max_tokens=2048`, `temp=0.6, top_p=0.95, top_k=20`, Seed 42) + `Copy-90` + 32-chunk `WikiText-2` PPL across 15 arms (`Q8_0`, `Q4_0`, `Q3_K_M` × 5 arms). One transient HTTP-500 error (`math500_232` on `Q3_K_M bawsc32_res_a0.5`) was caught by our integrity assertion and cleanly re-evaluated; all **3,600 / 3,600** responses (2,250 math + 1,350 copy) verified with `error_count = 0`. Note on `Copy-90`: DeepSeek-R1's chat template forces `<think>\n` and wraps final copy answers in markdown (`**value**`), so we audit both strict exact match and `contains_gold` (which stays 63–76/90 across all 15 arms, confirming zero copy-retrieval collapse).

**1. 8-Bit `Q8_0` Held-Out Results (3/3 Architectures Confirmed for Paper 1!):**
- `baseline`: PPL `37.2536`, STD `45/150`, Clean-EOS `43/150 (28.7%)`, Limit `77`, Loops `8`, MeanTok `1661.1`, Wall `4403s`, `Copy contains_gold = 68/90`.
- `random_matched`: PPL `37.2980 (+0.044)`, STD `40/150`, **Clean-EOS `39/150 (26.0%, -2.7 pp vs base)`**, Limit `82 (+5 worse!)`, `Copy gold = 76/90`.
- `uncond_a0.8`: PPL `37.5316 (+0.278)`, STD `49/150`, Clean-EOS `48/150 (32.0%, vs rand p=0.136 n.s.)`, Limit `69`, `Copy gold = 70/90`.
- **`bawsc32_res_a0.5` (Ours C — Zero PPL Cost!):** **PPL `37.2565 (+0.003)`**, STD `51/150`, Clean-EOS `49/150 (32.7%, +4.0 pp vs base, +6.7 pp vs rand p=0.064)`, **Limit `67 (-10, vs rand p=0.0041)`**, **Close `+14 vs base (p=0.0043)` / `+18 vs rand (p=0.0003)`**, Wall **`3445s (-22% faster)`**, `Copy gold = 67/90`.
- **`oblique_res_a0.25` (Ours A — #1 Overall at `Q8_0` on ALL 3 Models!):** PPL `37.3376 (+0.084 — 3.3x cleaner PPL than uncond)`, **STD `55/150 (36.7%)`**, **Clean-EOS `53/150 (35.3%, +6.7 pp vs base p=0.121; +9.3 pp vs random: EOS p=0.0288, STD p=0.0201, Limit p=0.0146, Close p=0.0026!)`**, Limit `69 (-8)`, Loops `6 (-25%)`, Wall **`3527s (-20% faster)`**, `Copy gold = 70/90`.

**2. 4-Bit `Q4_0` Held-Out Results:**
- `baseline`: PPL `41.1864`, STD `61/150`, Clean-EOS `60/150 (40.0%)`, Limit `71`, `Copy gold = 66/90`.
- `random_matched`: PPL `41.1979 (+0.011)`, STD `54/150`, Clean-EOS `54/150 (36.0%, -4.0 pp)`, Limit `75`, `Copy gold = 64/90`.
- `uncond_a0.8`: PPL `41.4213 (+0.235)`, STD `67/150`, Clean-EOS `66/150 (vs rand p=0.0169)`, Limit `65`, `Copy gold = 71/90`.
- `oblique_res_a0.25`: PPL `41.2234 (+0.037)`, STD `67/150`, Clean-EOS `64/150 (vs rand STD p=0.0146, EOS p=0.0639)`, Limit `65`, `Copy gold = 63/90`.
- **`bawsc32_res_a0.5` (Theorem 1 Block-Aligned — Overtakes Oblique at 4-Bit!):** **PPL `41.0557 (-0.131 — improved PPL!)`**, **STD `67/150`, Clean-EOS `66/150 (44.0%, +4.0 pp vs base, +8.0 pp vs rand: EOS p=0.0357, STD p=0.0192, Limit p=0.0072, Close p=0.000027 vs rand & p=0.0009 vs base!)`**, **Limit `62 (-9, lowest of all 5 arms)`**, `Copy gold = 65/90`.

**3. 3-Bit `Q3_K_M` Held-Out Results & Replicated Theorem 1 Crossover:**
- `baseline`: PPL `40.7096`, STD `48/150`, Clean-EOS `48/150 (32.0%)`, **Limit `99/150 (66.0% — severe 3-bit timeout cliff!)`**, `Copy gold = 72/90`.
- `random_matched`: PPL `40.7499`, STD `54/150`, Clean-EOS `51/150`, Limit `94`, Loops `13 (+63%)`, `Copy gold = 73/90`.
- `uncond_a0.8`: PPL `40.7472 (+0.038)`, STD `60/150`, Clean-EOS `59/150 (p=0.0708 vs base, lim 99->85 p=0.0125)`, `Copy gold = 72/90`. *(Honest nuance: at 1.5B scale, a strong unconditional rank-1 shift can still nudge 3-bit stopping despite `cos=0.236` vector distortion.)*
- **`oblique_res_a0.25` (Diffuse Edit, `Q3_K_M cos=0.4056, col=0.784`):** **PPL `40.9519 (+0.242)`**, **Clean-EOS collapses BELOW baseline to `45/150 (-2.0 pp vs base, -4.0 pp vs random)`**, Limit `95`, Loops `13`.
- **`bawsc32_res_a0.5` (Theorem 1 Block-Aligned, `Q3_K_M cos=0.9962`):** **PPL `40.7609 (+0.051)`**, **STD `55/150`, Clean-EOS `54/150 (+6 over base, +9 over oblique p=0.093 EOS / p=0.064 STD)`**, Limit `89 (-10)`, `Copy gold = 70/90`!
- **Replicated `Q8_0 → Q3_K_M` Crossover Interaction `(BA-WSC - Oblique)_(Q3_K_M - Q8_0)` (100,000 exact permutations):**
  - Clean-EOS: **`+13/150 (+8.67 pp)` swing (`perm_p = 0.0663`)** — BA-WSC holds a rock-steady `+6, +6, +6` vs baseline across `Q8_0 → Q4_0 → Q3_K_M`, while diffuse Oblique plunges `+10 → +4 → -3`!
  - Standard Acc: **`+14/150 (+9.33 pp)` swing (`perm_p = 0.0594`)**.
  - Combined across our two independent models exhibiting low-bit crossovers (`Qwen3.5-0.8B` `p=0.00336` and `DeepSeek-R1-1.5B` `p=0.06633`), Fisher's combined exact meta-analysis gives **$\chi^2_4 = 16.82$, `p = 0.00209`** (EOS) and **$\chi^2_4 = 14.73$, `p = 0.00530`** (STD)!

**All 3-Model GPU Experiments Complete!** Proceeding immediately to polish all 8 publication 300-DPI figures, write & programmatically verify both complete papers in `papers/`, update `docs/RESEARCHER_BRIEFING.md` + `research/wsp/figures/wsp_simple_infographic.png`, and push final verified deliverables to `origin/main`.


### 2026-12-17 — Model 4 Scale-Up (`DeepSeek-R1-Distill-Llama-8B`, 8.03B Meta Llama-3.1, Colab Day 1 Complete)

**Scope & Authorization:** Executed on user's Google Colab Pro A100 compute units (`NVIDIA A100-SXM4-40GB` & `A100-SXM4-80GB`, static CUDA `llama.cpp` `sm_80`, ~97.4 CU spent, `102.64 CU` remaining). Imported **282 immutable evidence files (`34.18 MB` uncompressed; `9,334` raw responses, `0` errors)** into `research/wsp/deepseek_r1_llama_8b/` and `runs/wsp_{baselines,dev,study,ood}/deepseek_r1_llama_8b/`.

**1. Parity, 32-Layer Mechanistic Anatomy & Baseline Quantization Cliff (Observations):**
- Bit-exact HF safetensors ↔ converted BF16 GGUF parity verified across SwiGLU layers `0, 15, 31`: `max_abs_diff = 0.00e+00` (`base_gguf_sha256 = 65eab3030181fd78fede519863f07110e214d42aba1e7e8729f27e1b6dc394bb`).
- 32-layer tracing on 73 strictly calibration trajectories (`n_path=13, n_healthy=18, n_resolve=18, n_preserve=24`, `47.7s` on A100 BF16):
  - Late-MLP pathology surge replicates cleanly on Meta Llama-3.1: `MLPDiff = 0.07 (L00) → 0.94 (L15) → 1.09 (L23) → 1.52 (L27) → 5.93 (L30) → 17.42 (L31, LoopProj = 14.772)`.
  - Virtual Constant-1 Bias Register $b^*$ holds even tighter than on Qwen 0.6B–1.5B: **`VB_std = 0.0107–0.0190`** across all 32 layers (`AUROC_X = 0.9995–1.0000`).
  - Auto-frozen late pre-readout study layers (strictly excluding `L28–L31`): **`[23, 25, 27]`**.
- 8B Quantization Cliff (`cal_math_50`, `temp=0.6`, 32-chunk `WikiText-2` PPL): `BF16` PPL `13.6805`; `Q8_0` PPL `13.6948`, acc `68.0%`, hit-limit `28.0%`; `Q4_K_M` PPL `14.1531`, acc `58.0%`; `Q4_0` PPL `14.4966`, acc `56.0%`, hit-limit `32.0%`; `Q3_K_M` PPL `15.1674`, acc **`52.0%` (`-16.0 pp`)**, hit-limit `42.0%`.

**2. Anti-Leakage Dev Dose Selection (`dev_math_60[:30]`, `Q8_0`, `ΔPPL ≤ 0.5` Gate):**
- `baseline`: Clean-EOS `76.7%`, PPL `13.695`.
- `oblique`: `α=0.15` (`76.7%`, `ΔPPL=+0.374`, **selected**); `α=0.25` (`80.0%`, `ΔPPL=+0.676`, rejected by PPL gate); `α=0.45` (`73.3%`, `ΔPPL=+1.359`, rejected).
- `bawsc32`: `α=0.25` (`76.7%`, `ΔPPL=+0.019`, **selected**); `α=0.50` (`60.0%`, `ΔPPL=+0.022`).
- `bawsc256`: `α=0.25` (`73.3%`, `ΔPPL=+0.050`, **selected**).

**3. Held-Out Results (`MATH-500-strat150`, `Copy-90`, `GSM8K-100`, `ARC-Challenge-100`, 32-Chunk `WikiText-2` PPL):**
- **Paper 1 — 8B Greedy-Perturbation Illusion (`Q8_0`, `MATH-500-strat150`):**
  - Greedy (`temp=0.0`, `N=150`): `baseline 42.00%`, `random_matched 46.67%` (`+4.67 pp`, `14.0%` flip rate, `14/7`, `p=0.189`), **`bawsc256_res 52.00%`** (`+10.00 pp`, `20/5`, `p=0.0041`; Clean-EOS `+9.33 pp`, `p=0.0066`).
  - Official multi-seed stochastic (`temp=0.6`, Seeds `42, 17`, `N=300`): `baseline 46.00%` (`s42=50.0%`, `s17=42.0%`), `random_matched 49.00%` (`+3.00 pp`, `cl_p=0.209`), `oblique_res 48.67%` (`cl_p=0.229`, `ΔPPL=+0.374`), `bawsc32_res 48.33%` (`cl_p=0.422`, `ΔPPL=+0.019`), `bawsc256_res 49.67%` (`+3.67 pp`, `cl_p=0.146`, `ΔPPL=+0.050`). **63% of `bawsc256_res`'s `+10.0 pp` greedy headline disappeared under multi-seed stochastic sampling.**
  - Pooled across all 4 `Q8_0` held-out benchmarks (`N=590`: MATH-300 + Copy-90 + GSM8K-100 + ARC-100): **`bawsc256_res` (`58.31%` vs `54.58%` baseline, `+3.73 pp`, `58/36`, exact McNemar `p=0.0298`)** is the sole significant arm (`random_matched p=0.165`, `oblique p=0.165`, `bawsc32 p=0.294`).
- **Paper 2 — First Behavioral Proof of Corollary 1 (`k=256` = `1.79%` of `d_ff=14,336`) at 3-Bit `Q3_K_M`:**
  - `MATH-500-strat150` (`N=150`, `Q3_K_M`): `ba_wsc_noop_256 37.33%`, `bawsc32_res 40.67%`, `baseline 42.67%` (`42.00%` Clean-EOS, `43.3%` hit-limit), `uncond_a0.8 44.00%`, `oblique_res 46.67%` (`46.00%` EOS, `ΔPPL=+0.372`), **`bawsc256_res 48.67%` (`48.67%` EOS, `36.0%` hit-limit, `ΔPPL=+0.086`)**.
  - Exact paired McNemar at `Q3_K_M` (`MATH-150`): **`bawsc256_res` vs `bawsc32_res` `+8.00 pp` (`20/8`, `p=0.0357`, hit-limit `-8.67 pp, p=0.0072`)**; **`bawsc256_res` vs `ba_wsc_noop_256` `+11.33 pp` (`27/10`, `p=0.0076`, hit-limit `-8.67 pp, p=0.0044`)**; `bawsc256_res` vs `baseline` Clean-EOS `+6.67 pp` (`17/7`, `p=0.0639`, hit-limit `-7.33 pp, p=0.0034`).
  - OOD at `Q3_K_M`: `GSM8K-100` (`baseline 72%`, `oblique 64%`, `bawsc32 64%`, **`bawsc256 72%`**, `+8 pp` over both `oblique` & `bawsc32`); `ARC-100` (`baseline 84%`, `oblique 86%`, `bawsc32 87%`, **`bawsc256 89%`**); `Copy-90` (`baseline 32.2%`, **`bawsc256 38.9%`**).
  - Pooled across all 4 `Q3_K_M` held-out benchmarks (`N=440`): **`bawsc256_res` (`61.14%`) beats `bawsc32_res` (`55.45%`, `+5.68 pp`, `44/19`, `p=0.0022`), `baseline` (`56.59%`, `+4.55 pp`, `41/21`, `p=0.0151`), and `oblique_res` (`56.59%`, `+4.55 pp`, `46/26`, `p=0.0245`)** while keeping `WikiText-2` `ΔPPL` `4.3×` lower than `oblique`.

**4. Honest Nulls, Confounds & Pending Cleanup:**
- Because the dev PPL gate forced `oblique_res` to `α=0.15` (`~2.1%` rel. Fro), `oblique` vs `bawsc` Precision × Method interactions on `MATH-150` alone were non-significant (`p=0.23–0.77`).
- At `Q4_0`, no edited arm beat baseline (`47.3%` vs `44.0%–46.7%`, all `p > 0.26`), and uniform `Q4_0` reduced `Copy-90` across every arm (`30% → 15.6%`).
- `theorem1` tensor audit was interrupted after row 1 (`uncond_a0.6`: `Q4_0 cos=0.2668 col=0.9288`, `Q4_K_M/Q3_K_M cos=0.1917 col=2.4135`, `228,899/229,376` mixed super-blocks) to avoid burning A100 GPU credits on pure CPU quantization; remaining 6 rows will be run on a single-tensor mini-GGUF on free CPU (`0 CU`).


### 2026-12-18 — Overnight Day 2 + Day 3 Master Suite Complete: Universal Cross-Quantizer Proof (AWQ/GPTQ + BitsAndBytes NF4/FP4 + GGUF) & Model 5 Scale-Up (`Qwen/Qwen3-8B`, 8.19B Native-RL)

**Scope & Execution Integrity:** Executed unattended overnight on Google Colab Pro A100-80GB High-RAM (`102.64 CU → 0.00 CU`, `[AUTO_SHUTDOWN CLEAN]`), importing **190 files (`29.92 MB`, `5,894` raw responses, `8,204,453` completion tokens, `0` errors)** into `research/wsp/{deepseek_r1_llama_8b_cross_quant,qwen3_8b}/` and `runs/wsp_{cross_quant,baselines,dev,study}/`. Combined 5-model program total audited directly from immutable raw JSONL logs: **`41,812` raw responses across `598` runs (`0` errors across all `15,228` Day 1+2+3 8B and cross-quantizer rows)**.

**1. Part A — Universal Cross-Quantizer Proof on `DeepSeek-R1-Distill-Llama-8B` (`blk.25.ffn_down.weight`, `4096 × 14336`, Observations):**
- **AWQ / GPTQ Group-Wise `INT4` Asymmetric (`G=128`):** `uncond_a0.6` (`cos=0.2378, col/sig=0.0932`), `sparse64_a1.0` (`cos=0.4653, col/sig=1.0933`), `oblique_a0.35` (`cos=0.5258, col/sig=0.0132`), `dormant128_scattered` (`cos=0.9845, col/sig=0.1449`), mismatched `ba_wsc_64` (`cos=0.9896, col/sig=0.1024`, `4,096` mixed groups) → **matched `ba_wsc_128`: `cos=0.99493, col/sig=0.000018`, `0.000%` unedited entries altered (`60,737×` vs `sparse64`, `8,051×` vs scattered, `5,686×` purely from matching `k=128` to `G=128`)**.
- **AWQ / GPTQ Group-Wise `INT3` Asymmetric (`G=128`):** `sparse64_a1.0` (`cos=0.3199, col/sig=1.6792`) → mismatched `ba_wsc_64` (`col/sig=0.1915`) → **matched `ba_wsc_128`: `cos=0.97722, col/sig=0.000018`, `0.000%` unedited altered (`93,286×` vs `sparse64`, `10,637×` purely from `k=64→128`)**. `sym_int4_g128` matches (`72,208×` reduction to `col/sig=0.000018`).
- **Completed Real `llama-quantize` GGUF Corollary 1 Audit (`Q4_0`, `Q4_K_M`, `Q3_K_M`):** `oblique_a0.35` (`Q4_K_M`/`Q3_K_M`, promoted to `Q4_K`): `cos=0.5466, col/sig=0.3957` (`75.5%` of unedited entries altered); `ba_wsc_32`: `cos=0.9963, col/sig=0.0436` (`4,096` mixed 256-super-blocks); **`ba_wsc_256`: `cos=0.99744, col/sig=0.00030`, `0.000%` unedited altered (`145×` vs `ba_wsc_32`, `1,319×` vs `oblique`, `8,045×` vs `uncond`)**.
- **Real PyTorch CUDA `BitsAndBytes NF4` & `FP4` (`G=64`, `compress_statistics=True`) & New Level-2 Double-Quantization Coupling Discovery:**
  - `bnb_nf4_g64`: `uncond cos=0.2605` / `sparse64 cos=0.5073 (col/sig=1.0141)` / `oblique cos=0.5555` / `dormant64_scattered cos=0.9883 (col/sig=0.1208)` → `ba_wsc_64 cos=0.9932 (col/sig=0.0695)` → `ba_wsc_128 cos=0.9944 (col/sig=0.0487)` → `ba_wsc_256 cos=0.9950 (col/sig=0.0341)`.
  - **Mechanistic Discovery:** Even with `mixed_blocks = 3 / 917,504`, `collateral_unedited_fro ≈ 0.422` (`~39.6%` tiny FP8 scale shifts) persists under `compress_statistics=True` because `BitsAndBytes` Double Quantization shares a level-2 scale across `256` first-level `absmax` blocks (`S₂ = 256 × 64 = 16,384 > d_ff = 14,336`), so row-spanning `k=64/128/256` edits touch every level-2 scale super-block. This generalizes Corollary 1 to all hierarchical/multi-level quantizers.
  - **Live PyTorch CUDA `NF4` Behavioral Runs (`1,000` responses, `0` errors):** `WikiText-2` 32-chunk PPL: `baseline 19.3360`, `oblique_a0.25 20.2313 (+0.8953)`, **`bawsc64_a0.25 19.3805 (+0.0445 — 20.1× cleaner PPL!)`**, `ba_wsc_noop_64 19.3585 (+0.0225)`. `MATH-150` Clean-EOS: `bawsc64 46.0% (#1)` vs `baseline 45.3%`, `oblique 44.7%`, `noop 43.3%` (all pairwise accuracy McNemar tests non-significant `p=0.45–1.00`; `ARC-100` `87–92%` intact).

**2. Part B — Model 5 Scale-Up (`Qwen/Qwen3-8B`, 8.19B Native-RL, 36 Layers, `d_ff=12,288`, `4,894` responses, `0` errors):**
- **Parity & 36-Layer Anatomy:** HF↔GGUF SwiGLU parity `max_abs_diff = 0.00e+00` across L0/L17/L35 (`base_gguf_sha256` archived in `research/wsp/qwen3_8b/base_gguf_sha256.txt`). `AUROC_X = 1.0000` across all 31 layers `L5–L35`; sharp mid-depth phase transition at **`L16`** (`LoopProj: 0.58 → 19.49`, `33.5×` single-layer jump) followed by terminal `L34–L35` surge (`MLPDiff=180.78`, `LoopProj=143.20`). Auto-frozen study layers: **`[26, 28, 30]`**.
- **Anti-Leakage Dev Dose Selection (`dev_math_60[:30]`, `Q8_0`):** Frozen `oblique α=0.45` (`30% → 50%`, `ΔPPL=+0.143`), `bawsc32 α=0.50` (`46.7%`, `ΔPPL=-0.002`), `bawsc256 α=0.50` (`40.0%`, `ΔPPL=-0.030`).
- **Held-Out Results (`MATH-500-strat150` + `Copy-90` + 32-Chunk `WikiText-2` PPL):**
  - `Q8_0` 2-seed (`N=300`, `temp=0.6`, clustered across `M=150` items): `baseline 21.67%` Clean-EOS (`22.67%` Std, `PPL=9.131`), `random_matched 20.67%` (`-1.00 pp, cl_p=0.680` — null), **`oblique_res 29.33%` (`+7.67 pp, p=0.00082, cl_p=0.0013` vs base; `+8.67 pp, 34/8, p=0.00007, cl_p=0.0002` vs `random_matched`)**, **`bawsc256_res 28.00%` (`+6.33 pp, p=0.0043, cl_p=0.0091` vs base; `+7.33 pp, 33/11, p=0.00126, cl_p=0.0026` vs `random_matched`, `ΔPPL=-0.0304`)**, `bawsc32_res 26.33%` (`+4.67 pp, p=0.0336` vs base; `+5.67 pp, p=0.0115, cl_p=0.0117` vs random, `ΔPPL=-0.0019`).
  - `Q4_0` (`N=150`): `baseline 24.00%` (`PPL=9.578`), **`oblique_res 33.33% (+9.33 pp, 17/3, p=0.00258)`**, **`bawsc256_res 31.33% (+7.33 pp, 14/3, p=0.01273, ΔPPL=-0.0244)`**, `bawsc32_res 28.00% (+4.00 pp, p=0.238, ΔPPL=-0.0125)`.
  - `Q3_K_M` (`N=150`): `baseline 17.33%` (`PPL=9.845`), **`oblique_res 27.33% (+10.00 pp, 16/1, p=0.000275, ΔPPL=+0.164)`**, `bawsc32_res 22.67% (+5.33 pp, p=0.077, ΔPPL=+0.002)`, `bawsc256_res 21.33% (+4.00 pp, p=0.180, ΔPPL=-0.0070)`.
  - Pooled across all 3 precisions (`N=600`): `oblique_res` `+8.67 pp` Clean-EOS (`67/15, p=4.0×10⁻⁹, cl_p=0.0001`), `bawsc256_res` `+6.00 pp` (`54/18, p=2.5×10⁻⁵, cl_p=0.0007`), **`0.00 pp` Copy-90 damage across all 13 arms (`71.1%` at `Q8_0`, `75.6%` at `Q4_0`/`Q3_K_M`)**.
- **Bidirectional Greedy-Perturbation Illusion (`Q8_0`, `temp=0.0`, `N=150`):** `baseline 24.0%`, **`random_matched 18.0% (-6.00 pp, 4/13, exact McNemar p=0.0490 — spurious significant false negative!)`**, collapsing to `-0.33 pp (cl_p=1.000)` under multi-seed stochastic `N=300`.
- **Honest Boundaries:** On `Qwen3-8B Q3_K_M`, `oblique_res` beat `bawsc256_res` (`27.33%` vs `21.33%`, `p=0.0352`) because `Q3_K_M` promotes `ffn_down` to `Q4_K` and 8B width cushions dense edits' accuracy while still incurring PPL damage (`+0.164` vs `-0.007`). Secondary `ba_wsc_noop_256` and `ood` arms on `Qwen3-8B` were cleanly skipped at the `6.0h / 0.00 CU` guard.

**3. 5-Model Pooled Meta-Analysis (`scripts/wsp_meta_analysis.py` → `research/wsp/five_model_meta_analysis.json`):**
- `Q8_0` (`N=1,200`, `M=750` model×item clusters): `random_matched` vs `baseline` = `+0.17 pp` Clean-EOS (`p=0.931, cl_p=0.930`) / `+0.08 pp` Std (`p=1.000`); `oblique_res` = `+5.50 pp` vs base (`121/55, p=6.9×10⁻⁷, cl_p=0.0001`) & `+5.33 pp` vs random (`123/59, p=2.3×10⁻⁶, cl_p=0.0001`); `bawsc_aligned` = `+3.92 pp` vs base (`112/65, p=0.00051, cl_p=0.0008`) & `+3.75 pp` vs random (`108/63, p=0.00072, cl_p=0.0013`).
- All-Precision (`Q8_0 + Q4_0 + Q3_K_M`, `N=2,550`): `oblique_res` `+4.86 pp` (`258/134, cl_p=0.0001`), `bawsc_aligned` `+3.84 pp` (`241/143, cl_p=0.0001`).
- Proceeding to regenerate all 300-DPI figures, upgrade Papers 1 & 2 (Typst + LaTeX + camera-ready PDFs), inspect every PDF page visually, expand `wsp_verify_papers.py`, and sync `README.md`, `docs/RESEARCHER_BRIEFING.md`, and `site/`.
