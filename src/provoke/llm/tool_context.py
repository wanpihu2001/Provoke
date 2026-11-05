"""Model-visible tool data shared by the registered workflow."""
import copy
import json


def model_result(event, corpus, backend, config):
    result = event['raw_result']
    common = {'tool_name': event['tool_name'], 'status': event['status']}
    if event['tool_name'] == 'calculate_adult' or 'evidence' not in result:
        return dict(common, result=result, effective_arguments=event.get('effective_arguments'),
                    provenance_rejections=event.get('provenance_rejections', []))
    budget = config['search_context_tokens' if event['tool_name'] == 'search_evidence' else 'read_context_tokens']
    selected, omitted = [], copy.deepcopy(result.get('omitted', []))
    for evidence, block in zip(result['evidence'], corpus.render_blocks(result)):
        item = {k: evidence[k] for k in ('evidence_id', 'source_id', 'pdf_pages', 'source_sha256')}
        item['text'] = block
        if backend.count_text(json.dumps(selected + [item], ensure_ascii=False)) <= budget:
            selected.append(item)
        else:
            omitted.append({'reference': evidence['evidence_id'], 'reason': 'Whole text omitted from model context budget'})
    return dict(common, evidence=selected, omitted=omitted, coverage=result['coverage'], error=result.get('error'))
