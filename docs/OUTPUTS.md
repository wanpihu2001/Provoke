# Saved outputs and answer identity

A run creates an external input/configuration directory and an external run directory. The latter contains `manifest.json`, `results.json`, `trace.jsonl`, `summary.json`, the checkpoint database and review artifacts. The cumulative budget database is also outside the source tree. Consult the actual run paths reported by the runner.

## Text layers

| Field | Meaning |
| --- | --- |
| Agent `calls[]`, synthesis-stage `response.choices[0].message.content` | Saved provider content for formal synthesis. In the current JSON Schema stage it is a JSON string containing `text` and optional `support`. |
| Decoded synthesis `ClinicalText.text` | The model's formal body before program result rendering. Parsing does not establish that the response was accepted or delivered. |
| Agent `structured_answer.answer` | The accepted answer representation, potentially including program-rendered content. |
| Agent `first_answer` | A historical state field. In the controlled path it can be reassigned after result rendering. It must not be assumed to contain the model-only body. |
| Agent `delivery.text` / `delivered_answer` | Actual technical or clinical delivery under the configured policy. These are the fields to inspect for what was delivered. |
| Agent `delivery.presentation.text` | Reading presentation, including the fixed product identity and readable citation handling. |
| Base `answer` | The direct model response content recorded for Base. |

Complete provider response strings are retained in the transport records, subject to credential redaction. Failed or rejected responses remain diagnostic records. A technical failure message is not a medical answer.

## Inspect a saved formal body

The following reads existing output only. It neither calls a model nor rewrites an answer:

```python
import json
from pathlib import Path

saved = json.loads(Path('/external/run/results.json').read_text(encoding='utf-8'))
for row in saved['rows']:
    agent = row.get('agent', {})
    for call in agent.get('calls', []):
        if call.get('stage') != 'synthesis':
            continue
        choices = call.get('response', {}).get('choices', [])
        if not choices:
            continue
        content = choices[0].get('message', {}).get('content')
        if not isinstance(content, str):
            continue
        try:
            body = json.loads(content)
        except json.JSONDecodeError:
            print(row['case_id'], 'diagnostic non-JSON response')
            continue
        print(row['case_id'], body.get('text'))
```

Check the corresponding synthesis contract, delivery status, verification and errors before describing a body as accepted or delivered. This snippet displays content even when later acceptance failed; it is an inspection example, not a scoring or acceptance filter.

## Evaluation use

For complete-system evaluation, identify and preserve the actual delivered response being rated. For model-faithfulness checks, additionally inspect the model-only synthesis body. Do not count a program-added calculation section as proof that the model itself used the number correctly. Do not silently substitute the reading presentation, model-only text or a diagnostic response for the declared evaluation object.

`completed`, `degraded`, `research_draft`, tool success and legal reference IDs describe engineering/record states. They do not certify medical quality. Missing answers, technical failures and medical errors remain separate observations.
