# Provoke

**A PROblem-oriented, Tool-Augmented Agent for Verifiable Orchestration of Knowledge and Evidence in HCM Consultation**

Provoke is a single-turn research agent for adult hypertrophic cardiomyopathy (HCM) consultation. It combines source retrieval and reading, clinical-data grounding, registered risk calculation and reported-genetic-result interpretation. Each question starts from an independent state and produces one answer. A paired runner compares Provoke with the same language-model backbone.

## Research configuration

- Publication release: `provoke-publication-20261105`; previous publication tags `provoke-publication-20261104-r1` and `provoke-publication-20261104`, and original source snapshot `provoke-research-20261104`, are retained.
- Clinical base: adopted F evidence-reading implementation, including NYHA, age, measurement-method and natural genetic-classification binding fixes.
- Model: `qwen3.7-flash-2026-07-15`, `enable_thinking=false`, temperature `0.2`, top-p `0.95`.
- Agent actions use native function interfaces. Task understanding and formal synthesis use the existing JSON Schema stages.
- The research entry is `single_turn.py`. Cross-turn memory and clinical deployment are outside this release's study scope.

Version provenance and file hashes are in `RELEASE.json`. This revision aligns the existing competitive-athlete field with the explicit phrase “竞技体育” and its existing negative forms, corrects command-line technical exit status, and expands resource setup instructions. Clinical prompts, tool contracts, formulas, clinical admission definitions and recovery opportunities are unchanged.

## Install and check

The reference environment is Linux with Python 3.12.14 and CPU PyTorch. Use the recorded versions in `requirements.txt`. Node.js is needed only for the review-interface test.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -B tools/check_release.py
python -B tests/run_offline.py
node tests/test_review_ui.cjs
```

Offline tests block model/counting/network access. They cover graph entry, binding, registered calculations, delivery, SQLite reread, isolation and budget behavior with simulated services. A passing test suite is an engineering result, not a clinical validation result. The reference-runtime checks do not replace testing a fresh installation on another platform.

## Prepare resources and configuration

Full consultations require the authorized source registry and extracted texts, retrieval index, local encoder/reranker files, a compatible counting service and access to the fixed language-model endpoint. See [resource preparation](resources/README.md). The source catalog contains bibliographic metadata; full texts, index, weights and counting-server deployment are separate resources.

An API key alone cannot run the full system. Obtain the lawfully accessible frozen resource snapshot and deploy a compatible counter separately. The public repository does not bundle those resources or a complete PDF extraction/counting-server installation pipeline. A newly curated corpus is a new resource version, not an exact reproduction of the frozen study.

1. Copy `config.example.json` to a private directory outside the repository.
2. Set the model endpoint, `tokenizer_url`, `assets_dir`, `index_dir`, `encoder_path`, `reranker_path`, external `output_dir`, and the absolute path of `runtime/dependencies.json`.
3. Provide `DASHSCOPE_API_KEY` in the process environment. Keep credentials and private configuration outside version control.
4. Run the offline environment check:

```sh
python -B tools/check_environment.py --config /absolute/private/config.local.json
```

This command checks configuration, dependency versions, frozen resource hashes and the external output location without creating a consultation or contacting model/counting services. Service reachability and provider authentication are exercised only by an authorized actual run. A different corpus or rebuilt index requires an explicit new resource snapshot; do not edit hashes just to bypass identity checks.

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

## License

Original Provoke code, including the project-authored frozen calculator implementation, is licensed under [Apache License 2.0](LICENSE). Copyright and attribution information is in [NOTICE](NOTICE). External medical sources, model weights and separately installed dependencies retain their respective terms.
