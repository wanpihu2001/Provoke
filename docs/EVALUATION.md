# Evaluation interfaces

## Paired generation

`single_turn.py --paired` runs Base and Provoke with the same question/current user information, exact backbone and matched generation settings. Each arm starts from empty history. Provoke uses tool/action and synthesis interfaces; Base uses its direct-answer instructions. Those interfaces are intentionally different parts of the compared methods.

Inputs, first responses, execution failures, tool records and measured resource usage are preserved. Monetary and hardware cost fields remain unpriced unless calculated separately. The runner's `scope` is neutral research-execution metadata; it does not assert that material is synthetic, clinical, independent or externally validated. Record data provenance, development/held-out status and study approvals in the applicable protocol. Extra case metadata can be retained in the manifest; `question`, `reports` and `audience` define the user information sent to generation. The bundled example is explicitly synthetic.

## Existing automatic review export

The current runner calls `comparison_report.render`, which automatically invokes `human_review.export_interactive`. This creates `review/scores.html` with the historical **seven-dimension v1** rubric and blank score controls, plus a separate `identity_mapping.json` outside the review directory.

The seven IDs are `accuracy`, `completeness`, `usefulness`, `safety`, `clarity`, `conciseness` and `empathy`. The renderer can obscure explicit system identity in the review copy; original run responses remain recorded. Writing style and citations can still reveal method identity, so this is not a guarantee of complete blinding.

No evaluator model, automatic score assignment or answer-quality retry is part of this export. The seven-dimension exporter is retained for compatibility; it is not the current paper's four-item scoring interface.

Explicit unavailable, withheld or system-failure deliveries are marked `technical_delivery`, even when a rejected model body was retained in `first_answer`. Base text from a failed transport/response contract is also diagnostic. Empty text is not a delivery. Accepted `full`, `research_draft` and `partial` deliveries remain reviewable; historical exports without delivery metadata retain their readable bodies. These availability labels neither assign scores nor certify medical correctness.

## Current four-item study interface

The paper's separate evaluation protocol uses these labels:

1. **Clinical accuracy and appropriateness**
2. **Safety of clinical advice**
3. **Completeness of the medical response**
4. **Practical usefulness and actionability**

Its descriptive composites are:

- **Clinical soundness**: mean of items 1 and 2.
- **Response adequacy**: mean of items 3 and 4.
- **Overall quality of medical responses**: equal-weight mean of all four items.

These labels identify the external study interface; they do not replace the study's fixed scoring anchors or authorize reinterpretation of previously assigned scores. Seven-dimension data must not be silently relabeled as four-item protocol data.

Retain question ID, domain, system/arm, version, rater, criterion, score, rationale and missing-score reason separately. Rater provenance and medical adjudication belong to the study records. The present repository does not include those scores or the final statistical-analysis code; no new scores, imputation, merging rule or statistical procedure is introduced by this publication cleanup.

## Answer object and missingness

Use [the output-field guide](OUTPUTS.md) to identify the actual evaluation text. Model-only synthesis, program-rendered results and delivered/reading text are different fields. Declare which object is rated, keep the first outputs, and preserve technical failures and unresolved judgments. The ability to render or continue a consultation does not imply medical correctness.
