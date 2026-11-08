# Provoke

**A PROblem-oriented, Tool-Augmented Agent for Verifiable Orchestration of Knowledge and Evidence in HCM Consultation**

Provoke is a single-turn research agent for adult hypertrophic cardiomyopathy (HCM) consultation. It combines source retrieval and reading, clinical-data grounding, registered risk calculation and reported-genetic-result interpretation. Each question starts from an independent state and produces one answer.

This repository contains the consultation system, resource preparation, offline tests and an optional same-backbone Base comparison command. It does not contain a scoring application, expert ratings, study question banks or statistical analysis pipeline.

## Release and scope

- Release: `provoke-publication-20261108`. Previous tags remain available.
- Clinical implementation: evidence retrieval and reading with existing NYHA, age, measurement-method, genetic-classification and adult competitive-sports grounding rules.
- Model: `qwen3.7-flash-2026-07-15`, `enable_thinking=false`, temperature `0.2`, top-p `0.95`.
- Actions: native functions. Task understanding and formal synthesis retain their JSON Schema stages.
- One question and its current information per consultation. Cross-turn dialogue and clinical deployment are outside this research scope.

This revision fixes checkpoint paths with reserved URI characters, preserves distinct literal observations and records initialization failures as stopped batches. It removes the disabled model answer checker and uncalled legacy paths, and aligns setup defaults and contract documentation. Active clinical prompts, schemas, formulas, admission definitions, recovery opportunities and stopping protections remain unchanged. Provenance and file hashes are in [RELEASE.json](RELEASE.json).

## Repository layout

```text
src/provoke/
  cli.py                 Single-turn command
  workflow.py            Checked Agent execution loop
  task_planning.py       Task and required-work contracts
  verification.py        Response and reference checks
  presentation.py        Product identity and readable citations
  clinical/              Facts, grounding, tools and calculators
  evidence/              Retrieval, source reading and context assembly
  llm/                   Provider adapter, transport and tool context
  runtime/               Configuration, scheduling, budgets and save checks
  baseline.py            Optional direct-model comparison implementation
configs/                 Public templates and pinned requirements
resources/               Source/model metadata, fingerprints and licenses
scripts/                 Resource preparation, checks and paired reproduction
tests/                   Offline regressions and synthetic fixtures
examples/                Synthetic input format
docs/                    Setup, architecture, outputs and publication
```

Every tracked file in this release is intended for public distribution. Private configuration, credentials, medical full text, model weights, indices and run outputs belong outside the checkout. Project-authored calculators are production code under `src/provoke/clinical/calculator/`.

## Install

Use Python 3.12 and a virtual environment outside the checkout. The original Linux environment used 3.12.14; Windows setup was also checked with 3.12.15. For PowerShell, follow [Windows setup](docs/WINDOWS.md).

```sh
python3.12 -m venv /external/provoke-local/venv
. /external/provoke-local/venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r configs/requirements-setup.txt
python -m pip install --no-deps -e .
python -B scripts/check_release.py
python -B tests/run_offline.py
```

Offline tests block model, counting and network access. They cover actual entry, graph execution, grounding, registered calculations, answer delivery, SQLite reread, isolation and resource stops using explicitly simulated external services. Their success does not certify medical answers.

## Prepare resources

Follow [First consultation](docs/GETTING_STARTED.md), the [27-source acquisition list](resources/SOURCES.md), and [counting-service deployment](docs/COUNTING_SERVICE.md).

An API key alone is insufficient. Prepare lawfully obtained registered PDFs and the local index; the pinned E5 encoder and BGE reranker; a separate compatible counting service and tokenizer model; access to the exact cloud answer model; and an external private configuration/output directory.

Redistribution rights for the medical full text and text-containing index are unconfirmed; they are not included. Public metadata, page-text fingerprints, model configuration overlays and acquisition/build scripts are included. The builder validates identities before emitting a usable private configuration. See [resources](resources/README.md) and [third-party terms](resources/THIRD_PARTY.md).

After preparing resources and supplying `DASHSCOPE_API_KEY` through the process environment:

```sh
python -B scripts/check_counting_service.py --url http://127.0.0.1:8091
python -B scripts/check_environment.py --config /external/private/config.local.json
```

The first command contacts only the counter. The environment check makes no service requests. Neither generates an answer or validates its medical quality.

## Run a consultation

Save the question and available information in an external UTF-8 file:

```sh
provoke --name first_consultation --config /external/private/config.local.json --question-file /external/private/question.txt
```

`python -B -m provoke` accepts the same arguments. Use `--cases examples/single_turn_cases.json` instead of `--question-file` for an explicit batch of independent questions. Each run requires a new name and empty consultation states.

The external run directory contains `answers.html`, `manifest.json`, `results.json`, `trace.jsonl`, `summary.json` and the state database. The cumulative budget database is also external. The answer page shows identified deliveries and technical status; it has no scoring controls and does not rewrite saved answers.

Exit `0` means the saved batch is technically complete. Isolated consultation failures, technical stops or dependency skips return `1`; argument errors return `2`. Limited/research-draft answers can be technically complete. Legal references and successful calculations do not establish medical correctness. First failures and all usage remain recorded; unknown execution, usage or cancellation follows the existing stop policy.

## Optional Base comparison

This entry is separate from normal consultation and does not run automatically:

```sh
python -B scripts/compare.py --name paired_001 --config /external/private/config.local.json --cases examples/single_turn_cases.json
```

Both arms receive the same question and information, use the same backbone and sampling, and maintain independent actual histories. Fix materials and limits before execution. See [reproduction boundaries](docs/REPRODUCIBILITY.md). This command generates answers and records, not scores or statistical conclusions.

## Implementation and limitations

- [Architecture and tools](docs/ARCHITECTURE.md)
- [Answer fields and saved outputs](docs/OUTPUTS.md)
- [Publication and maintenance](docs/PUBLICATION.md)

The Agent submits task understanding, selects actions, prepares and executes checked tools, updates state, then prepares and generates a formal answer. Original questions, acquired evidence, valid results and unresolved limitations enter the final request within full-request capacity. The program checks implemented structural, grounding and persistence constraints; it does not certify clinical reasoning or complete evidence coverage.

The study concerns adult HCM. Legacy pediatric arithmetic remains in the byte-preserved calculator source but is excluded from selectable Agent tools. Reported-variant interpretation does not independently reclassify variants.

Recorded limitations include extending P/LP family-screening conclusions incorrectly to VUS findings, converting missing information into negative findings, overly categorical ICD conclusions based on a low model estimate, and inappropriate additional conditions in AF anticoagulation discussion. These remain answer-quality limitations. Original failures are preserved; packaging does not resolve them. Program-added result sections cannot substitute for correct use in the model body.

This software is for offline research, not clinical deployment.

## License

Original Provoke code, including team-authored frozen calculators, is licensed under [Apache-2.0](LICENSE). Attribution is in [NOTICE](NOTICE). External sources, model weights and dependencies retain their own terms.
