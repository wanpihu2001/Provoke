# Architecture

## Execution path

`single_turn.py` validates independent inputs and invokes `compare.execute`. The runner snapshots code/configuration/resources, creates an external ledger and state database, and runs the selected arms. Base makes a direct response request with the same backbone and sampling settings; Provoke enters `ProvokeGraph`.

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

The diagram summarizes the main paths. Existing urgent routing, bounded protocol resubmission and eligible zero-call text handoff remain controlled by `workflow.py` and `model_adapter.py`. A handoff text is diagnostic, not a final answer. Recovery is not a medical-quality retry, and completed tools are not replayed to repair answer quality.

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

`answer` and `clarify` are control actions, not clinical tools. Availability depends on current state. The internal legacy pediatric calculator is excluded by `selectable_tools`. The static `contracts.json` contains the base catalog; runtime interfaces are extended in `clinical_tools.py`, restricted in `workflow.py` and converted in `model_adapter.py`.

## Responsibilities and state

The fixed LLM interprets the task, proposes actions/parameters, performs model-assisted extraction/interpretation and generates formal text. The program controls schemas, registered execution, grounding, source permissions, deterministic calculations, result dependencies, resource limits, persistence and failure classification.

State contains accepted task information, supplied sources, facts/observations, evidence, calculations/analyses, pending work, errors and consumption. Validity and object/dependency checks determine reuse. The single-turn entry rejects seeded prior history and reuse of a saved consultation ID.

Clinical preparation uses the existing executor. Selecting a calculator does not authorize guessed inputs; missing and conflicting inputs remain explicit. Final evidence assembly preserves original text/provenance, valid tool results and unresolved limitations within request capacity. Coverage of a source and correctness of a clinical inference are evaluated separately.

## Code map

- Entry and paired scheduling: `single_turn.py`, `run.py`, `compare.py`.
- State graph and interfaces: `workflow.py`, `task_planning.py`, `model_adapter.py`, `backend.py`.
- Clinical data/tools: `clinical_state.py`, `clinical_context.py`, `tool_inputs.py`, `clinical_tools.py`, `clinical_scores.py`, `toolbox.py`, `contracts.json`.
- Retrieval/evidence/context: `corpus.py`, `retrieval.py`, `evidence_plan.py`, `evidence_loading.py`, `evidence_conditions.py`, `context_pack.py`.
- Response contracts/presentation: `verification.py`, `comparison_report.py`.
- Evaluation support: `evaluation_isolation.py`, `comparison_budget.py`, `human_review.py`, `review_export.py`, `review_ui.js`, `rubric_v1.json`.
- Verification: `tools/check_release.py`, `tools/check_environment.py`, `tests/`.

`agent.py` contains reused legacy helpers; it is not the recommended research entry. Legacy paths are retained where the frozen implementation or regressions still reference them.
