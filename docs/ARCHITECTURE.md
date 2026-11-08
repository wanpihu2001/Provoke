# Architecture

## Execution path

`provoke.cli` validates independent inputs and invokes the shared `provoke.runtime.runner`. The runtime snapshots code/configuration/resources, creates external ledger/state databases and enters `ProvokeGraph`. It has no dependency on the optional baseline. `scripts/compare.py` explicitly supplies the direct-model baseline for paired reproduction.

```mermaid
flowchart TD
    I[Question and current information] --> U[Independent task understanding]
    U --> C[Validate, save and read back]
    C --> A[Action selection]
    A --> X[Contract checks and registered preparation]
    X --> T[Tool execution]
    T --> S[State update]
    S --> A
    A --> R[Answer or clarification preparation]
    R -->|Required preparation remains| X
    R --> G[Formal synthesis]
    G --> V[Program checks and persistence]
    X -->|Hard failure| F[Recorded technical failure]
    U -->|Invalid submission| F
```

The diagram summarizes the main paths. Existing urgent routing, bounded protocol resubmission and eligible zero-call text handoff remain controlled by `src/provoke/workflow.py` and `src/provoke/llm/adapter.py`. A handoff text is diagnostic, not a final answer. Recovery is not a medical-quality retry, and completed tools are not replayed to repair answer quality.

## Tools

| Tool | Implementation | Purpose |
| --- | --- | --- |
| `search_evidence` | Local encoder, lexical fusion and reranking | Locate relevant registered originals. |
| `read_source` | Source loading | Read source pages/windows with provenance and omissions. |
| `extract_report` | Fixed LLM plus grounding checks | Propose structured supplied facts; check original text, objects, units and conditions. |
| `calculate_adult` | Registered deterministic calculator | Adult five-year HCM sudden-death risk, only with accepted applicable inputs. |
| `calculate_hcm_af` | Deterministic calculator | HCM incident-AF prediction with its own inputs and time horizon. |
| `interpret_genetic_result` | Fixed LLM plus report/source constraints | Explain reported findings for the index subject and family context, without independent variant reclassification. |
| `match_source_conditions` | Fixed LLM plus quoted-condition checks | Extract applicability/exception statements and compare supported scalars. |
| `compare_observations` | Programmatic comparison | Compare dated values with object, unit and measurement-condition protection. |

`answer` and `clarify` are control actions, not clinical tools. Availability depends on current state. The internal legacy pediatric calculator is excluded by `selectable_tools`. The static `src/provoke/clinical/contracts.json` contains the base catalog; runtime interfaces are extended in `src/provoke/clinical/tools.py`, restricted in `src/provoke/workflow.py` and converted in `src/provoke/llm/adapter.py`.

## Responsibilities and state

The fixed LLM interprets the task, proposes actions/parameters, performs model-assisted extraction/interpretation and generates formal text. The program controls schemas, registered execution, grounding, source permissions, deterministic calculations, result dependencies, resource limits, persistence and failure classification.

State contains accepted task information, supplied sources, facts/observations, evidence, calculations/analyses, pending work, errors and consumption. Validity and object/dependency checks determine reuse. The single-turn entry rejects seeded prior history and reuse of a saved consultation ID.

Program checks validate records, bindings and delivery consistency; they do not call an answer-review model or certify clinical correctness.

Clinical preparation uses the existing executor. Selecting a calculator does not authorize guessed inputs; missing and conflicting inputs remain explicit. Final evidence assembly preserves original text/provenance, valid tool results and unresolved limitations within request capacity. Coverage of a source and correctness of a clinical inference are evaluated separately.

## Code map

- Entry: `src/provoke/cli.py`, `src/provoke/__main__.py`.
- State graph/contracts: `workflow.py`, `task_planning.py`, `verification.py` within the package.
- Clinical facts, grounding, tool inputs and production calculators: `src/provoke/clinical/`.
- Retrieval, source reading, conditions and context assembly: `src/provoke/evidence/`.
- Model adapter/transport and the retained tool-context helper: `src/provoke/llm/`.
- Shared execution, configuration, resource snapshots, budgets, isolation and answer-only reports: `src/provoke/runtime/`.
- Product identity/readable citations: `src/provoke/presentation.py`.
- Optional comparison: `scripts/compare.py` and `src/provoke/baseline.py`.
- Preparation/checks: `scripts/`. Public templates/requirements: `configs/`.
- Offline verification: `tests/`; synthetic fixtures are separate from production calculators.

Normal consultation has no dependency on a scoring rubric, review UI or comparison command. The obsolete standalone agent loop is absent; the registered graph retains its reused tool-context helper. Old source layouts remain available through prior Git tags.
