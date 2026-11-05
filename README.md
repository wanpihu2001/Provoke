# Provoke

**A PROblem-oriented, Tool-Augmented Agent for Verifiable Orchestration of Knowledge and Evidence in HCM Consultation**

Provoke is a single-turn research agent for adult hypertrophic cardiomyopathy (HCM) consultation. It combines source retrieval and reading, clinical-data grounding, registered risk calculation and reported-genetic-result interpretation. Each question starts from an independent state and produces one answer. A paired runner compares Provoke with the same language-model backbone.

## Research configuration

- Installation release: `provoke-publication-20261105-resources`. The clinical implementation remains frozen at `provoke-publication-20261105`; all earlier tags are retained.
- Clinical base: adopted F evidence-reading implementation, including NYHA, age, measurement-method and natural genetic-classification binding fixes.
- Model: `qwen3.7-flash-2026-07-15`, `enable_thinking=false`, temperature `0.2`, top-p `0.95`.
- Agent actions use native function interfaces. Task understanding and formal synthesis use the existing JSON Schema stages.
- The research entry is `single_turn.py`. Cross-turn memory and clinical deployment are outside this release's study scope.

Version provenance and file hashes are in `RELEASE.json`. The clinical freeze includes the adult competitive-sports grounding and CLI exit-status corrections. This installation revision adds public resource metadata, verified local preparation and counting-service deployment. Clinical prompts, tool contracts, formulas, clinical admission definitions and recovery opportunities are unchanged.

## Install and check

The reference environment is Linux with Python 3.12.14 and CPU PyTorch. Use the recorded versions in `requirements.txt`. Node.js is needed only for the review-interface test.

For native Windows/PowerShell, follow [First consultation on Windows](docs/WINDOWS.md), including the validated Python 3.12 package lock and fixed upstream CPU counter. The Linux commands below remain available for that platform.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-setup.txt
python -B tools/check_release.py
python -B tests/run_offline.py
node tests/test_review_ui.cjs
```

Offline tests block model/counting/network access. They cover graph entry, binding, registered calculations, delivery, SQLite reread, isolation and budget behavior with simulated services. A passing test suite is an engineering result, not a clinical validation result. The reference-runtime checks do not replace testing a fresh installation on another platform.

Local Windows installation checks used CPython 3.12.15 and the recorded 76-package lock: both clean environments passed 102 offline tests. All 27 registered PDFs/714 extracted pages and 16 retrieval-model functional files were verified, and the full local index was rebuilt. The native counter and an explicitly simulated-provider run also exercised real local retrieval/counting, the registered entry, delivery and database reread. These installation checks do not establish medical answer quality; the original clinical limitations below remain.

## Prepare resources and configuration

Follow [First consultation](docs/GETTING_STARTED.md) from installation to the first saved answer. It includes fixed public model downloads, the [27-source acquisition list](resources/SOURCES.md), local PDF extraction/index/configuration preparation, and [CPU counting-service deployment](docs/COUNTING_SERVICE.md).

The repository includes the project-authored calculators, curated source metadata and access/correction policies, page-text fingerprints, model configuration overlays and pinned model download identities. Medical full text and its text-containing index are not distributed because redistribution rights are unconfirmed. Obtain the registered PDFs lawfully, then use `tools/build_resources.py` to build them locally; missing or changed page text stops the build. Model weights and the native counter are acquired from their recorded upstream versions. See [resources and release contents](resources/README.md) and [third-party terms](resources/THIRD_PARTY.md).

An API key alone is insufficient. The local builder emits a private configuration and an explicit `dependencies.local.json` manifest; it does not modify or impersonate the original study fingerprints in `runtime/dependencies.json`. If you already have a lawfully usable original frozen snapshot, its original manifest remains supported. In both cases, keep credentials, private configuration, resources and outputs outside Git.

After preparing resources and providing `DASHSCOPE_API_KEY` in the environment, check the actual counter and local environment:

```sh
python -B tools/check_counting_service.py --url http://127.0.0.1:8091
python -B tools/check_environment.py --config /absolute/private/config.local.json
```

The counter check contacts only the counting service, without generating an answer. The environment check makes no service requests; it checks configuration, dependency versions, resource hashes and the external output location. Provider authentication is exercised only by an actual consultation. Do not edit hashes to bypass identity checks or silently substitute another source edition.

## Run

```sh
python -B single_turn.py --name study_001 --config /absolute/private/config.local.json --question-file /absolute/private/question.txt
python -B single_turn.py --name paired_001 --config /absolute/private/config.local.json --cases examples/single_turn_cases.json --paired
```

The example is synthetic and illustrates the input format. Study batches use separately frozen question files and budgets. Each question has a unique consultation ID, no previous history, and the same original information in both paired arms. Each batch needs a new name. The template budget is for a small run; set larger study limits before execution.

Run artifacts are stored outside the source tree. First responses, tool outcomes, unavailable work, failures and usage remain in the records. The runner does not replace unsuccessful answers with selected retries.

Both `single_turn.py` and `compare.py` exit with code `0` only when the saved batch status is `complete`. Technical stops, isolated consultation failures and dependency skips return `1`; an unreadable or missing final record also cannot report success. Argument-parser usage errors retain code `2`. A completed limited/research-draft answer can still exit `0`: process success describes technical execution, not medical correctness. The Python `compare.execute()` API continues to return the output directory for callers to inspect.

## Workflow and artifacts

The execution loop is task understanding, action selection, checked preparation/tool execution and state update, followed by answer preparation, formal synthesis, program checks and persistence. Original questions, evidence, valid results and unresolved limitations enter the final request subject to full-request capacity.

- [Architecture and tools](docs/ARCHITECTURE.md)
- [Answer fields and saved outputs](docs/OUTPUTS.md)
- [Evaluation interfaces and study boundaries](docs/EVALUATION.md)
- [Publication and maintenance](PUBLICATION.md)

Formal model text, program-rendered result sections and the reading presentation are different layers. In particular, `first_answer` can contain program-rendered results; it is not a reliable model-only text field. Consult the output guide before exporting answers or scoring materials.

The runner automatically produces the existing seven-dimension v1 blank review page. The current four-item paper evaluation is a separate study protocol; its definitions and composite labels are documented in the evaluation guide. This repository contains neither expert scores nor the paper's statistical analysis pipeline.

## Scope and limitations

The study concerns adult HCM. The selectable-tool list excludes the legacy pediatric risk tool; frozen pediatric arithmetic and regression functions remain as internal historical code. The adult model's published age boundary and the study population rule have different purposes.

Reported-variant interpretation does not independently reclassify a variant. Program checks establish structural/reference or record consistency within their implemented scope; they do not certify medical correctness or complete evidence coverage. This software is intended for offline research, not clinical deployment.

Integration testing has observed important interpretation errors, including inappropriate extension of family screening conclusions from pathogenic/likely pathogenic variants to a VUS, and unsupported conversion of missing patient information into negative findings. These remain known limitations; the adult grounding and command-line fixes do not resolve them. A valid calculation, successful tool call or legal reference identifier does not certify the discussion that follows.

Local setup validation also retained overly categorical ICD conclusions based on a low model estimate and additional conditions in AF anticoagulation discussion. These are answer-interpretation limitations, not repaired by the installation revision. Technical completion and faithful use of a calculated number must be assessed separately from the treatment discussion.

## License

Original Provoke code, including the project-authored frozen calculator implementation, is licensed under [Apache License 2.0](LICENSE). Copyright and attribution information is in [NOTICE](NOTICE). External medical sources, model weights and separately installed dependencies retain their respective terms.
