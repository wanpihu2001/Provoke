# Provoke

**A PROblem-oriented, Tool-Augmented Agent for Verifiable Orchestration of Knowledge and Evidence in HCM Consultation**

Provoke is a single-turn research agent for adult hypertrophic cardiomyopathy (HCM) consultation. It accepts one question and the information available with that question, retrieves and reads medical sources, grounds clinical data, uses registered risk calculators or reported-variant interpretation when needed, and produces one answer. It supports paired comparison with the same underlying language model.

This release fixes the implementation, not the correctness of every answer. It is research software, not a clinically validated deployment.

## Frozen version

- Release tag: `provoke-research-20261104`.
- Exported from implementation commit `30cfcd21215f209500a682c547aa15e54e5789c9`.
- Retains the adopted F evidence-reading implementation, NYHA/age/measurement binding fixes and the subsequent natural-language genetic classification admission fix.
- Top-level Python modules, tool contracts, original calculator files, review assets and existing test fixtures are byte-identical to that source commit. Packaging changes are documentation, dependency declarations, examples and release-integrity tooling.
- Model: `qwen3.7-flash-2026-07-15`; `enable_thinking=false`; temperature `0.2`; top-p `0.95`.
- Every question starts with empty consultation history. Base receives the same user information and matched model/sampling settings, with its own direct-answer instructions.

`RELEASE.json` records provenance, method settings and published-file hashes. `runtime/dependencies.json` records exact external resource fingerprints from the reference deployment. Those resources are not bundled.

## Setup and offline checks

Reference platform: Linux, Python 3.12.14 and CPU PyTorch. Recorded runtime versions are in `requirements.txt`. Node.js is needed only for the review-interface test.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -B tools/check_release.py
python -B tests/run_offline.py
node tests/test_review_ui.cjs
```

Versions were read from the working deployment; a fresh package-index installation was not performed during export. The offline suite blocks model/counting/network access and exercises actual entry, graph, delivery, SQLite reread, isolation and budget paths with simulated services. Simulations are engineering checks, not new clinical answers.

## Export verification (2026-11-04)

The exported package passed 70 Python offline tests on the reference Linux runtime, including single-turn paired scheduling, accepted delivery/SQLite reread and isolated consultations. The review-interface test passed on Windows with Node.js 24.22.1; Node was not available in the server shell PATH. The 50 external dependency files (30 assets, 3 index files, 10 encoder files and 7 reranker files) matched their frozen hashes, and the recorded Python package versions matched the actual deployment. All 48 protected existing source/interface/review/test files matched the source commit byte-for-byte. The release hash checker and Python/JSON syntax and private-file checks passed.

No model-generation, tokenizer or retrieval-service requests were sent. No new medical answer-quality evaluation or fresh dependency installation was performed. Verification logs remain with the private release work record rather than being mixed into the public source tree.

## External resources and private configuration

Full consultations require a licensed, version-matched source registry/extracted corpus and retrieval index; local encoder/reranker files; the fixed model endpoint; and a compatible `/tokenize` and `/apply-template` service. See `resources/README.md` for formats and identity checks. `resources/source_catalog.json` contains citation metadata only. No full-text resources, weights, index or counting-server deployment are bundled or automatically downloaded.

Copy `config.example.json` to a private directory outside this repository. Set `assets_dir`, `index_dir`, `encoder_path`, `reranker_path`, `tokenizer_url`, model `url` and external `output_dir`. Point `dependency_manifest` to this repository's `runtime/dependencies.json` by absolute path if needed. Preserve the frozen clinical method/recovery settings for reference-method runs.

Provide the model credential through the `DASHSCOPE_API_KEY` process environment. Do not commit a live credential or private configuration.

## Independent question and paired batch

```sh
python -B single_turn.py --name study_001 --config /absolute/private/config.local.json --question-file /absolute/private/question.txt
python -B single_turn.py --name paired_001 --config /absolute/private/config.local.json --cases examples/single_turn_cases.json --paired
```

The example is synthetic and demonstrates input format only. Studies use their separately frozen question files. Case/consultation IDs must be unique; prior history and seeded previous-turn state are rejected by the single-turn entry. Each run needs a new name. The example configuration is for a small run; larger study budgets must be specified before execution.

External outputs preserve input/configuration snapshots, first requests/responses, tools, evidence, calculations, SQLite state, resource ledger, deliveries and failures. Unknown usage/cancellation and unsafe save/execution states retain their original stop policy. This export adds no quality retry or parameter repair.

## Actual workflow and code

1. **Task understanding:** the model submits current focus, required work and evidence questions; the program validates, saves and reads back the submission.
2. **Action selection:** the model proposes an exposed native tool/control action and parameters. Local contracts and object/source restrictions apply.
3. **Preparation and tools:** the registered executor grounds necessary inputs, retrieves/reads sources or executes work. Missing, conflicting and inapplicable inputs remain explicit.
4. **State update:** accepted facts, evidence, results, validity, errors and consumption are recorded. The graph selects another action, prepares an answer or stops.
5. **Synthesis and delivery:** question, current records, selected originals, valid results and remaining limitations are assembled within full-request capacity. The model generates `ClinicalText` text/support; program checks and persistence follow.

Literal model text, program-rendered result sections and citation presentation remain distinct. Tool success, legal structure and valid reference IDs do not certify medical correctness. Evidence coverage and faithful use must be evaluated separately.

Actual prompts/interfaces are retained in source and `contracts.json`: `workflow.py` (graph), `task_planning.py` (task/work), `model_adapter.py` (wire interfaces), `clinical_state.py`/`tool_inputs.py` (grounding), `clinical_tools.py`/`clinical_scores.py` (tools), `corpus.py`/`retrieval.py` (retrieval/read), `evidence_plan.py`/`evidence_loading.py`/`context_pack.py` (evidence/assembly), `verification.py` (response checks), and `compare.py`/`evaluation_isolation.py`/`comparison_budget.py` (comparison, isolation, accounting).

## Scope and evaluation

The study scope is adult HCM. The selectable-tool list excludes the legacy pediatric risk tool. Pediatric arithmetic/regression code is retained as frozen legacy code, not an evaluated pediatric consultation capability. The adult calculator's published model age boundary is separate from the study population rule.

Legacy multiturn/compatibility functions remain where reused; `single_turn.py` is the study entry. Report interpretation preserves supplied genetic classification; it is not independent variant classification. Automated medical-review models are disabled.

The optional bundled review exporter retains the earlier **seven-dimension v1** blank template. It is not the later four-item paper scoring protocol. Current study questions, expert scores and statistics are separate assets and not included here. No scores are prefilled.

## Publication and licensing

Upload this repository, not its parent. Exclude private configuration, credentials, medical-source full text, weights, indices, consultation records, answers and scores. See `PUBLICATION.md`.

No project-wide license or redistribution rights for frozen calculator code were confirmed in the supplied metadata. No MIT/Apache license or author identity has been invented. Resolve those rights before describing a public distribution as licensed open source. No GitHub repository was created or pushed by this export.
