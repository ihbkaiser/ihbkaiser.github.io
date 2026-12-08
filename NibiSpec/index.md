---
layout: project
short_title: NibiSpec
title: "NibiSpec: When Should We Trust Early Predictions in Looped Language Models?"
description: "An accurate early prediction is not necessarily a useful scheduling decision. NibiSpec learns when to wait, trust, or hedge using measured execution time rather than token agreement alone."
pill: "Preprint · December 2026"
author: "Duy Tung Doan"
updated: "December 8, 2026"
subtitle: >-
  An accurate early prediction is not necessarily a useful scheduling decision.
  NibiSpec learns when to **wait, trust, or hedge** using **measured execution time**
  rather than token agreement alone, and leaves every token commitment to full-depth verification.
buttons:
  - { label: "Read the write-up", href: "#motivation", primary: true }
  - { label: "Method", href: "#method" }
  - { label: "Quick Results", href: "#results" }
chips:
  - Looped language models
  - Speculative decoding
  - Depth speculation
  - Latency-aware scheduling
  - LLM inference
nav:
  - { label: "Motivation", href: "#motivation" }
  - { label: "Diagnosis", href: "#diagnosis" }
  - { label: "Method", href: "#method" }
  - { label: "Correctness", href: "#correctness" }
  - { label: "Results", href: "#results" }
  - { label: "Limits", href: "#limitations" }
  - { label: "BibTeX", href: "#bibtex" }
summary_title: "TL;DR"
summary: |
  Looped language models make it possible to start drafting the next block of tokens before the current one has been fully verified. But not every early prediction is worth acting on.

  NibiSpec learns when to **Wait, Trust, Hedge, or Hedge+** from measured execution time, while leaving token commitment to full-depth verification. Across eight model configurations, it achieves a geometric-mean speedup of **4.68× over autoregressive decoding**, or **4.0% over the faster of DFlash and 2DSD in each configuration**. On the two fixed-depth targets, it matches DFlash only by falling back to it.
highlights_title: "Highlights"
highlights:
  - "**Proposals, not commitments:** an early prediction may launch work, but only full-depth verification commits tokens."
  - "**Scheduling, not confidence:** an admission gate is trained on measured time per committed token, not on whether the early token is right."
  - "**Hedging pays most:** keeping competing anchors accounts for the largest share of the gain over 2DSD."
  - "**A third anchor:** a reconsideration head covers the case where the draft and the early readout are both wrong."
  - "**The option to do nothing:** a calibration-time fallback returns to plain DFlash when depth speculation does not repay its cost."
---

## 1. Can we decode before the model finishes thinking? {#motivation}

One way to increase the computation available to a language model without a corresponding increase in parameter count is to reuse the same Transformer block over several recurrent passes. A looped language model repeatedly refines its hidden state before producing the final token prediction.

This raises an interesting question: if the model already has a prediction after the first pass, why wait until all the remaining passes finish before preparing the next token?

Conventional speculative decoding exploits parallelism along the **token dimension**: a drafter proposes several candidate tokens, and the target model verifies them together. DFlash uses a block-diffusion drafter to generate these proposals. Looped models offer another opportunity along the **recurrent-depth dimension**: an intermediate prediction can be used to start the next draft block while the target is still verifying the current one.

LoopSpec and 2DSD exploit this opportunity. But more parallelism does not automatically translate into higher throughput.

![Relative throughput of 2DSD and DFlash across four target models](material/motivation.png)

*Figure 1. Throughput of 2DSD relative to DFlash, as published by the 2DSD authors on an H100 NVL at batch size 1. Values above 1 favor 2DSD. Parentheses show speedups over autoregressive decoding. The Ouro and Dory results exclude highly repetitive responses; the Nanbeige result comes from the unfiltered appendix table. These are not NibiSpec measurements.*

Depth speculation helps on Ouro and Dory, but on Nanbeige4.2-3B, 2DSD reaches only about 0.75× the throughput of DFlash. Starting work from a premature prediction can create branches that are later discarded, consuming computation, KV-cache resources, and scheduling capacity along the way.

The important question, then, is not simply **whether the model can predict early**, but **when the decoder should act on that prediction**.

## 2. Early predictions are not equally reliable {#diagnosis}

Consider a token prefix `p`. Let `R` be the total number of recurrent passes, `n_r(p)` the target's greedy prediction at an intermediate pass `r < R`, `f(p)` its final greedy prediction, and `d(p)` the token proposed by the drafter.

When `n_r(p)` frequently agrees with `f(p)`, the decoder has an opportunity to start useful work ahead of time. But that agreement depends on how the target was trained.

In the NibiSpec preprint, we study seven checkpoints across eight inference configurations and measure top-1 agreement between the first-pass native readout and the final greedy prediction.

| Target model | Training regime | Passes | First-pass agreement |
|:--|:--|--:|--:|
| Nanbeige4.2-3B | Fixed-depth | 2 | 41.3% |
| Inkling-2-Mini | Fixed-depth | 3 | 67.4% |
| TML-d24-varloop | Variable-depth | 3 | 90.1% |
| Dory1.0-4B | Variable-depth | 2 | 94.8% |
| Dory1.0-4B | Variable-depth | 4 | 94.0% |
| Ouro-1.4B-Thinking | Exit-trained | 4 | 78.7% |
| Ouro-2.6B-Thinking | Exit-trained | 4 | 85.7% |
| Recurrent-Llama-3.2 | Sampled-depth | 32 | 86.1% |

*Agreement means matching the target's own final greedy prediction, not accuracy against ground-truth answers. The study uses 660 held-out prompts per model; reported bootstrap 95% confidence-interval half-widths are below 1.1 percentage points.*

The most revealing comparison is between **Inkling-2-Mini and TML-d24-varloop**. They share an architecture and pretraining, and both run for three passes, but differ in their training regime. Their first-pass agreement is 67.4% and 90.1%, respectively — a gap of 22.7 percentage points.

Replacing the native readout with the best state-only probe narrows the gap, but does not eliminate it: 73.3% versus 90.0%, a difference of 16.7 points. Meanwhile, a context-only control that sees completed context and the current token embedding obtains similar results on the two models (54.5% and 52.8%).

This suggests that the difference is not merely a poor choice of native coda. It does not establish that fixed-depth hidden states entirely lack the relevant information; stronger learned probes may still improve the results.

### When early review overrides an already-correct draft

![Agreement across recurrent depth and outcomes of early review](material/diagnosis.png)

*Figure 2. Left: native agreement across recurrent passes. Right: the fraction of correct first-slot drafts that early review overrides and the fraction of incorrect drafts that it repairs, measured separately for each group. This is an audit on reference prefixes, not a wall-clock benchmark.*

Auditing first-slot proposals from the 2DSD drafters reveals a concrete failure mode on Nanbeige:

- **46.0%** of already-correct drafts are overridden as the anchor for the next block.
- Only **24.9%** of incorrect drafts are repaired by the native early prediction.
- In the remaining **75.1%** of incorrect-draft cases, the native prediction is also wrong.

On Ouro and Dory, early review overrides only 1.4–2.3% of correct drafts and repairs 68.8–83.0% of incorrect ones.

An overridden draft in 2DSD is not necessarily lost: its suffix can remain as a frozen branch that full-depth verification may still accept. The problem is that the decoder has already begun drafting the next block from a different anchor. When the original draft was correct, that newly launched work is wasted.

Two design principles follow. First, do not automatically replace a correct draft with a new native prediction. Second, do not assume that one of the two available candidates must be correct.

## 3. NibiSpec: early predictions are proposals, not commitments {#method}

NibiSpec treats the decision to launch a successor block as a **resource-constrained scheduling problem**, rather than a decision based only on token confidence.

The target model and its depth-conditioned DFlash drafter remain frozen. At an eligible review position, the decoder has two candidates: the draft token `d` and the native intermediate prediction `n`. An admission gate selects one of four actions.

![NibiSpec architecture with admission gate, Wait, Trust, Hedge, and reconsideration head](material/method.png)

*Figure 3. NibiSpec decides whether to launch a successor block before the current block has completed verification. A reconsideration head supplies an additional anchor when requested. Only full-depth verification commits tokens.*

| Action | What the decoder does |
|:--|:--|
| **Wait (W)** | Finish verifying the current block before starting a successor. |
| **Trust (T)** | Start a successor from the native prediction; an incompatible speculative suffix may be dropped. |
| **Hedge (H2)** | Retain the draft continuation and start another from the native prediction if the two candidates differ. |
| **Hedge+ (H3)** | Retain both candidates and ask a reconsideration head for another one. Duplicate anchors are merged. |

Suppose the drafter predicts token `A` and the intermediate readout predicts `B`. If the final target prediction is `A`, Trust may waste work on `B`. If it is `B`, Wait may miss an opportunity to overlap useful work. Hedge preserves both possibilities, at an additional execution cost. If the target ultimately predicts `C`, neither original candidate is sufficient; Hedge+ can propose a third candidate.

This is an illustrative example, not a measured execution trace.

To prevent branch explosion, the executor expands only the earliest unhandled review position in each block and permits at most three live continuations per request, including the original draft path. Every action must fit the remaining row and cache budgets. Branches share immutable cache pages for the committed prefix and use copy-on-write pages after they diverge. Each speculative path must maintain its own causal state for the appropriate prefix and recurrent pass.

### 3.1. Learn from latency, not just token accuracy

Even a highly reliable prediction can be a poor speculative decision if launching its branch delays other useful work.

Instead of training the gate to predict `n == f`, NibiSpec trains it to estimate the **difference in elapsed time per committed token between taking an action and waiting**:

```text
Delta_a(s) = L_a(s) - L_W(s)
```

Here, `L_a(s)` is the time per committed token when action `a` is taken from executor state `s`, and `L_W(s)` is the corresponding cost of Wait. A negative difference means that the action saves time.

To obtain training labels, we execute each admissible action from the same executor snapshot and then follow a fixed continuation policy for up to 64 committed tokens or until EOS. The timing is the median of three interleaved repetitions. It includes branch creation, cancellation, and head evaluation, but excludes snapshot restoration. All compared executions must produce the same token sequence.

The gate is an MLP with two hidden layers of 64 units each. It observes features available at inference time: review depth, draft and native logit margins, agreement between the candidates, position within the block, recent accepted lengths, context length, and resource budgets. It never observes the future final token. The gate is trained with a Huber loss on the measured time differences.

At inference time, a non-waiting action is admitted only when its predicted saving exceeds a calibration margin derived from residuals on held-out states:

```text
Admit action a if:
    predicted_delta(a) + calibration_margin(a) < 0
    and a fits the remaining resource budget.
```

Among admitted actions, the decoder selects the one with the lowest predicted time difference. If none is admitted, it waits. Actions with insufficient calibration data are excluded. The margin reduces sensitivity to prediction error, but does not guarantee that every admitted action reduces latency.

### 3.2. Reconsideration: what if both candidates are wrong?

Hedging can help only if one of the retained candidates matches the final prediction. To address cases where both miss, NibiSpec trains a reconsideration head specifically on joint failures:

```text
J = {(p, r) : d(p) != f(p) and n_r(p) != f(p)}
```

The head combines the drafter representation, the intermediate target state, the most recent completed target context feature, and normalized recurrent depth. The three representations are projected to dimension 256, combined with the depth feature, and processed by a gated residual MLP. The output is mapped to logits using the target's frozen vocabulary projection.

During both training and inference, the logits corresponding to the two existing candidates are masked. This encourages the head to propose a genuinely different token rather than repeat a choice the decoder already has. The head is trained before timing labels for Hedge+ are collected and remains frozen during gate training and calibration.

### 3.3. The option to do nothing

Sometimes the cost of computing an intermediate readout and running the gate already exceeds the potential benefit of depth speculation. NibiSpec therefore includes a calibration-time fallback.

Before serving a model and workload, we compare the latency of the complete NibiSpec policy with ordinary DFlash on calibration prompts. If the comparison does not support a latency reduction, the decoder uses the ordinary DFlash path, skipping the intermediate coda, gate, and reconsideration head altogether.

This choice is made once per model and workload before testing. It is not a post-hoc selection of whichever baseline happened to win on the test set. The actual fallback chooses only between NibiSpec and DFlash, never 2DSD.

## 4. Why the greedy output stays unchanged {#correctness}

NibiSpec changes the execution schedule, not the target's rule for deciding the next output token.

At full depth `R`, the decoder traverses candidates in token order. A candidate can be committed only if its token matches the target's greedy prediction on the verified prefix. If no candidate matches, the decoder emits the target's prediction directly and discards incompatible paths.

Both NibiSpec and autoregressive decoding start from the same prompt. If their committed prefixes agree, their next full-depth greedy prediction also agrees, provided the causal states, full-depth computation, and tie-breaking are identical and the target correction is always allowed. Repeating this argument until the common stopping condition establishes greedy sequence preservation.

This is a property of the scheduling rule under those conditions, not a claim that every implementation has been verified bit for bit. Floating-point differences between batched kernels may change predictions near ties. The timed runs use FP32, but token-level agreement with autoregressive decoding was not recorded. Sampling is outside the scope of this study.

## 5. What does the speedup actually look like? {#results}

The benchmarks use a single NVIDIA B200, batch size 1, FP32, and a draft block length of 16, across GSM8K, MATH-500, HumanEval+, and MBPP+. Decode time is measured after prefill and includes drafting, target passes, intermediate readouts, gate and head evaluation, and branch management. Within each configuration, the methods share the target weights, frozen drafter, prompts, per-loop KV-cache convention, and stopping rules.

Each value below is the geometric mean of speedups over autoregressive decoding (AR) across the four tasks.

| Target model | R | DFlash | 2DSD | NibiSpec | vs. better baseline |
|:--|--:|--:|--:|--:|--:|
| Nanbeige4.2-3B | 2 | 3.10× | 2.41× | **3.10×** | 0.0% |
| Inkling-2-Mini | 3 | 3.38× | 3.02× | **3.38×** | 0.0% |
| TML-d24-varloop | 3 | 3.51× | 4.31× | **4.59×** | +6.5% |
| Dory1.0-4B | 2 | 2.93× | **3.48×** | 3.46× | −0.6% |
| Dory1.0-4B | 4 | 3.05× | 4.37× | **4.55×** | +4.1% |
| Ouro-1.4B-Thinking | 4 | 4.65× | 5.48× | **6.02×** | +9.9% |
| Ouro-2.6B-Thinking | 4 | 4.57× | 7.25× | **7.86×** | +8.4% |
| Recurrent-Llama-3.2 | 32 | 4.38× | 6.15× | **6.42×** | +4.4% |
| **Geometric mean** | | **3.64×** | **4.30×** | **4.68×** | **+4.0%** |

*The better baseline is the faster of DFlash and 2DSD in each row, yielding a geometric mean of 4.50×. It is a post-hoc comparison reference, not an independently deployed decoder.*

The headline number of 4.68× is relative to AR, **not** a 4.68× improvement over 2DSD. Relative to 2DSD alone, the geometric-mean improvement is 8.9%. Relative to the better baseline in each configuration, it is 4.0%. The latter comparison gives a fairer picture of NibiSpec's incremental benefit.

Two controlled comparisons help explain why depth speculation is not universally useful:

- **Training regime:** Inkling and TML share an architecture and run at the same three-pass depth. Yet 2DSD is 10.7% slower than DFlash on Inkling and 22.8% faster on TML.
- **Available depth:** Dory at two and four passes has nearly identical first-pass agreement (94.8% and 94.0%), but the advantage of 2DSD over DFlash grows from 18.8% to 43.3% when more depth is available for overlap.

In other words, both early-prediction reliability and the amount of computation that can be overlapped matter. First-pass agreement alone cannot predict throughput.

### Where does the gain come from?

On the six configurations with intermediate-depth supervision, where the fallback is not taken, cumulative ablation gives the following results:

| Cumulative component | Geometric-mean gain over the preceding variant |
|:--|--:|
| Gate (Wait/Trust), relative to 2DSD | +0.9% |
| Add Hedge (H2) | +3.1% |
| Add reconsideration head (H3) | +1.4% |

Most of the improvement comes from hedging — keeping competing anchors — rather than simply learning when to trust an early prediction. Across these six configurations, the full NibiSpec policy is 5.4% faster than 2DSD in geometric mean.

The two fixed-depth targets tell a different story. Even the gate-only variant is slower than DFlash, and adding hedging and the reconsideration head increases the regression to 5.5% on Nanbeige and 5.3% on Inkling. NibiSpec ultimately matches DFlash on both configurations **only because of the fallback**. On Dory at two passes, NibiSpec reaches 3.46× versus 3.48× for 2DSD; without latency confidence intervals, this small difference should not be interpreted as a reliable ranking.

This is an important limitation. Although the gate is trained on measured latency, its calibration is not yet reliable enough to avoid every unprofitable branch. The study does not contain action logs or separate component timings that would establish the exact cause of these regressions.

## 6. What remains open? {#limitations}

NibiSpec is a preprint, and its findings should be interpreted within the scope of the reported experiments:

- The benchmarks use a single B200, batch size 1, and FP32. The balance of costs may change under BF16 or larger serving batches.
- Per-prompt latency measurements, peak memory, and token-level agreement with AR were not retained for the timed runs. This limits the interpretation of small speedup differences.
- For a controlled comparison, the 2DSD baseline uses the original target weights and per-loop KV caches, without the last-loop KV sharing or model adaptation of its published configuration. Same-hardware comparisons with LoopSpec and LoopSkim remain open.
- Timing labels depend on hardware, workloads, the executor, and the fixed continuation policy. The experiments also do not isolate the benefit of joint-error training from alternative designs for the additional prediction head.
- The correctness argument concerns greedy decoding under identical full-depth causal states and tie-breaking. Sampling was not evaluated.

## 7. Takeaway {#takeaway}

Looped language models open up speculative decoding along both the token and recurrent-depth dimensions. But an intermediate prediction is not a commitment to the final token, and prediction accuracy is not throughput.

NibiSpec replaces the question **“Is this token correct?”** with a more useful scheduling question: **“Will acting on this prediction now reduce the total decoding time?”**

Wait when speculation is not worthwhile. Trust when an early prediction is worth acting on. Hedge when competing continuations are worth retaining. And if depth speculation as a whole does not repay its cost, fall back to DFlash.

The central idea is simple: **speculate only when the work is worth doing, and commit only after full-depth verification.**

## Further reading {#references}

- Duy Tung Doan, *NibiSpec: Learning When to Act on Early Predictions in Looped Language Models*, preprint, December 2026. (This write-up is based on the preprint; a public paper URL is not available yet.)
- [DFlash: Block Diffusion for Flash Speculative Decoding](https://proceedings.mlr.press/v306/chen26bv.html).
- [2DSD: Implementation and model registry](https://github.com/SqueezeAILab/2DSD).
- [LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2609.17184).
- [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112).
- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318).

## BibTeX {#bibtex}

```bibtex
@misc{doan2026nibispec,
  title  = {NibiSpec: Learning When to Act on Early Predictions in Looped Language Models},
  author = {Doan, Duy Tung},
  year   = {2026},
  month  = dec,
  note   = {Preprint}
}
```
