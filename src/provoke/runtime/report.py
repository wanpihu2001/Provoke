"""Saved answer reader and technical batch summary; no scoring interface."""
import html
import json
from collections import Counter
from pathlib import Path
from provoke.presentation import text_html, product_presentation

def answer_record(record, arm):
    """Use actual saved delivery; rejected model text remains in diagnostic records."""
    raw = (record.get('answer') if arm == 'base' else record.get('delivered_answer')) if isinstance(record, dict) else None
    availability = 'not_started' if record is None else 'not_delivered' if not isinstance(raw, str) or not raw.strip() else 'delivered'
    if availability == 'delivered':
        delivery = (record.get('delivery') or {}).get('status')
        if arm == 'base':
            technical = record.get('status') not in (None, 'completed')
        elif delivery is not None:
            technical = delivery not in ('full', 'research_draft', 'partial')
        else:
            technical = record.get('status') in ('failed', 'runner_error')
        if technical:
            availability = 'technical_delivery'
    return dict(text=raw if isinstance(raw, str) else '', availability=availability)


def write_answers(cases, data, target, arms, sources=None):
    """Export an identified, read-only answer page, without modifying saved answers."""
    rows = {row['case_id']: row for row in data.get('rows', [])}
    sections = []
    for case in cases:
        parts = ['<section><h2>'+html.escape(case['id'])+'</h2><p>'+html.escape(case['question'])+'</p>']
        if case.get('reports'):
            parts.append('<details><summary>当次资料</summary><pre>'+html.escape(json.dumps(case['reports'], ensure_ascii=False, indent=2))+'</pre></details>')
        for arm in arms:
            record = rows.get(case['id'], {}).get(arm)
            answer = answer_record(record, arm)
            parts.append('<article data-availability="'+answer['availability']+'"><h3>'+('Base' if arm == 'base' else 'Provoke')+'</h3>')
            status = record.get('status', 'unknown') if isinstance(record, dict) else 'not_started'
            parts.append('<p>执行状态：'+html.escape(status)+'</p>')
            if answer['availability'] in ('not_started', 'not_delivered'):
                parts.append('<p>未取得实际医学回答；执行与技术状态留在运行原件中。</p>')
            else:
                if answer['availability'] == 'technical_delivery':
                    parts.append('<p><strong>以下为技术交付，未形成医学回答。</strong></p>')
                context = record.get('synthesis_context') or {}
                catalog = (record.get('delivery', {}).get('presentation', {}).get('reference_sources') or context.get('source_metadata') or sources)
                if arm == 'agent' and answer['availability'] == 'delivered':
                    identity = product_presentation(answer['text'])
                    if not identity['identity_prefix_removed']:
                        parts.append('<p>'+html.escape(identity['opening'])+'</p>')
                parts.append(text_html(answer['text'], sources=catalog, originals=context.get('source_originals', [])))
            parts.append('</article>')
        parts.append('</section>')
        sections.append(''.join(parts))
    document = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Provoke answers</title><style>body{max-width:1000px;margin:24px auto;padding:0 20px;font-family:system-ui,sans-serif;line-height:1.7}section{border-top:1px solid #ccc;padding:16px 0}article{padding:12px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}.table-mobile{display:none}@media(max-width:780px){.table-grid{display:none}.table-mobile{display:block}}</style></head><body>
<h1>实际回答与执行状态</h1><p>按系统标明实际交付。技术完成、计算成功和来源定位不代表医学正确；原始请求与响应保留在运行记录中。</p>'''+''.join(sections)+'</body></html>'
    with (Path(target)/'answers.html').open('x', encoding='utf-8') as stream:
        stream.write(document)


def first_choice(event: dict) -> dict:
    response = event.get('response')
    choices = response.get('choices') if isinstance(response, dict) else None
    return choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}





def cost(events: list[dict]) -> dict:
    finished = [e for e in events if e['event'] == 'request_finished' and e.get('model_attempt')]
    finished_ids = {(e.get('case_id'), e.get('arm'), e['call_id']) for e in events if e['event'] == 'request_finished'}
    pending = [e for e in events if e['event'] == 'request_started' and
               (e.get('case_id'), e.get('arm'), e['call_id']) not in finished_ids]
    usage = lambda e: (e.get('usage') or {}).get('total_tokens')
    return dict(model_attempts=len(finished), pending_unconfirmed_requests=len(pending),
                known_tokens=sum(usage(e) for e in finished if type(usage(e)) is int),
                unknown_usage_calls=sum(type(usage(e)) is not int for e in finished),
                tool_attempts=sum(bool(e.get('tool_attempt')) for e in events if e['event'] == 'tool_execution'),
                request_seconds=sum(e['elapsed_seconds'] for e in finished if type(e.get('elapsed_seconds')) in (int, float)),
                unknown_request_time_calls=sum(type(e.get('elapsed_seconds')) not in (int, float) for e in finished),
                stages=dict(Counter(e['stage'] for e in finished)),
                finish_reasons=dict(Counter(first_choice(e).get('finish_reason') for e in finished)),
                model_http_status=dict(Counter(str(e.get('http_status')) for e in finished)),
                monetary_cost=None)


def render(target):
    from provoke.runtime.isolation import execution_counts
    target = Path(target)
    manifest = json.loads((target/'manifest.json').read_text(encoding='utf-8'))
    data = json.loads((target/'results.json').read_text(encoding='utf-8'))
    events = [json.loads(line) for line in (target/'trace.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    arms = manifest.get('comparison_arms', ['agent'])
    write_answers(manifest['cases'], data, target, arms, manifest.get('source_catalog'))
    return dict(status=data['status'], stop_reason=data.get('stop_reason'),
        execution_counts=execution_counts(manifest['cases'], data, arms),
        batch_wall_seconds=sum(data['wall_segments_seconds']),
        costs={arm: cost([event for event in events if event.get('arm') == arm]) for arm in arms},
        failure_classifications=data.get('failure_classifications', {}),
        answers='answers.html', medical_correctness='not_assessed',
        limitations='Single-turn research execution and descriptive costs; successful delivery does not establish medical correctness.')
