# Paired research reproduction

Normal consultation uses `provoke` or `python -m provoke`. It does not import the direct-model baseline or execute the comparison script. The shared runtime handles scheduling, budgets, saved-state checks and failure isolation for either entry.

`scripts/compare.py` explicitly enables Base/Provoke arms and supplies the separate `provoke.baseline` implementation. Both receive the same original question/reports/audience and shared expression requirements, using the same model/sampling. Provoke additionally follows the registered task/tool/evidence workflow. Neither receives a reference answer. Each question starts independently.

Fix materials, model/settings, versions, resource identities, order and budget before execution. Use new run and consultation IDs. First responses, rejected returns, tool outcomes, limitations, actual histories and usage remain external. A failed question is not replaced with a selected retry. Safe isolation requires proven state, persistence, usage and no pending execution; unknown execution/usage/cancellation remains a batch stop.

See [OUTPUTS.md](OUTPUTS.md) for model-only synthesis, program-rendered results, actual delivery and reading presentation. Define the evaluation object before exporting. `answers.html` identifies systems and is not an anonymous assessment interface.

Rubrics, expert assignment, anonymization, scoring and statistics belong to separate study procedures. This release contains no scoring UI, expert ratings, research question banks or statistical pipeline. Engineering completion is not medical validation.
