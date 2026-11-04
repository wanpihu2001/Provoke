"""Current-turn evidence obligations derived from accepted understanding and real records.

Acquisition and delivery are program facts. Relevance and sufficiency remain clinical judgments.
"""
import copy


def initialize(state):
    state['evidence_flow'] = dict(needs=[dict(id=f'e{i+1}', **q) for i,q in
        enumerate(state.get('task', {}).get('evidence_questions') or [])], assessments=[])


def validate_links(state, ids):
    allowed = {n['id'] for n in state.get('evidence_flow', {}).get('needs', [])}
    if not isinstance(ids, list) or len(ids)!=len(set(ids)) or any(i not in allowed for i in ids):
        raise ValueError('Evidence need IDs must refer to the current accepted understanding')


def coverage(state):
    rows=[]
    for need in state.get('evidence_flow', {}).get('needs', []):
        events=[t for t in state.get('tools', []) if need['id'] in t.get('arguments', {}).get('need_ids', [])]
        linked=list(events)
        reused={ref for t in events if t.get('raw_result',{}).get('reason')=='duplicate_operation' for ref in t['raw_result'].get('existing_call_ids',[])}
        linked += [t for t in state.get('tools',[]) if t['call_id'] in reused and t not in linked]
        acquired=list(dict.fromkeys(e['evidence_id'] for t in linked
            if t['status'] in ('ok','partial') for e in t.get('raw_result', {}).get('evidence', [])))
        acquired=list(dict.fromkeys(acquired+state['evidence_flow'].get('reused',{}).get(need['id'],[])))
        hits=list(dict.fromkeys(e['evidence_id'] for t in linked for e in t.get('raw_result', {}).get('seed_hits', [])))
        limits=[]
        for t in linked:
            raw=t.get('raw_result', {})
            for w in raw.get('coverage', {}).get('page_windows', []):
                # A later complete page may resolve an earlier failed read; keep the audit separately.
                got={p for event in state.get('tools', []) if event['status'] in ('ok','partial')
                    for e in event.get('raw_result', {}).get('evidence', [])
                    if e.get('source_id')==w.get('source_id') and e.get('source_sha256')==w.get('source_sha256')
                    and e.get('evidence_id')==f"{e.get('source_id')}:pdf_page:{e.get('pdf_pages',[None])[0]}"
                    for p in e.get('pdf_pages', [])}
                missing=[p for p in w.get('missing_pages', []) if p not in got]
                if missing or w.get('unit_limit'):
                    item=dict(source_id=w.get('source_id'),missing_pages=missing,layout_limit=w.get('unit_limit'))
                    if item not in limits:limits.append(item)
            for limit in raw.get('coverage', {}).get('limitations', []):
                if limit not in limits:limits.append(limit)
        assessments=[a for a in state.get('evidence_flow', {}).get('assessments', []) if a['need_id']==need['id']]
        rows.append(dict(**need, attempts=[dict(call_id=t['call_id'],status=t['status']) for t in events],
            candidate_ids=hits, acquired_ids=acquired, acquisition='acquired_not_medically_certified' if acquired else
                'located_not_acquired' if hits else 'searched_no_original' if events else 'not_attempted',
            coverage_limits=limits,
            unassigned_acquired_ids=list(dict.fromkeys(e['evidence_id'] for t in state.get('tools',[]) if not t.get('arguments',{}).get('need_ids')
                and t['status'] in ('ok','partial') for e in t.get('raw_result',{}).get('evidence',[]))),
            unassigned_notice='Other acquired originals are shown separately; no semantic link to this need is certified.',
            model_assessment=copy.deepcopy(assessments[-1]) if assessments else None))
    return rows


def next_search(state):
    # Do not turn failed acquisition into endless retries; each declared need gets one foundation search.
    for need in sorted(coverage(state),key=lambda n:n['priority']!='primary'):
        if not need['attempts'] and not need['acquired_ids']:
            return dict(query=need['question'],need_ids=[need['id']])
    return None


def associate(state, name, args):
    if name not in ('search_evidence','read_source'):return args
    args=copy.deepcopy(args)
    if 'need_ids' not in args:
        matches=[n['id'] for n in state.get('evidence_flow', {}).get('needs', []) if n['question']==args.get('query')]
        args['need_ids']=matches
    validate_links(state,args['need_ids'])
    return args


def accept_assessments(state, assessments):
    seen=set();visible=set(state.get('context_evidence_ids', []))
    for a in assessments:
        validate_links(state,[a['need_id']])
        if a['need_id'] in seen:raise ValueError('Duplicate evidence assessment')
        seen.add(a['need_id'])
        if any(e not in visible for e in a['evidence_ids']):raise ValueError('Assessment cites an original not sent in this action context')
        if not a['evidence_ids'] and not a['remaining_gap'].strip():raise ValueError('No original requires an explicit remaining gap')
    state['evidence_flow']['assessments']=copy.deepcopy(assessments)


def final_coverage(needs, ids):
    sent=set(ids);rows=copy.deepcopy(needs)
    for n in rows:
        n['sent_ids']=[e for e in n['acquired_ids'] if e in sent]
        assessed=(n.get('model_assessment') or {}).get('evidence_ids', [])
        n['assessment_refs_not_sent']=[e for e in assessed if e not in sent]
        n['delivery']=('partial_sent' if set(n['acquired_ids'])-sent else 'sent_not_medically_certified') if n['sent_ids'] else 'not_sent'
    return rows


def budget_order(rows, needs=()):
    # Preserve high-ranked acquired hits from each actual query before expanding a query.
    queries=list(dict.fromkeys(q for r in rows for q in list(r.get('acquisition_ranks',{}))+r.get('acquisition_queries',[])))
    if queries:
        def rank(row,query):
            if query in row.get('acquisition_ranks',{}):return row['acquisition_ranks'][query]
            hits=row.get('seed_hits',[])
            return next((i for i,h in enumerate(hits) if h.get('source_id')==row.get('source_id')
                and h.get('source_sha256')==row.get('source_sha256')
                and set(h.get('pdf_pages',[]))<=set(row.get('pdf_pages',[]))
                and ('start' not in row or row['start']<=h.get('start',-1)<h.get('end',-1)<=row['end'])
                and h.get('pdf_pages')),len(hits)+10000)
        queues=[sorted([r for r in rows if q in r.get('acquisition_ranks',{}) or q in r.get('acquisition_queries',[])],
            key=lambda row:rank(row,q)) for q in queries]
        selected=set();ordered=[]
        while any(queues):
            for queue in queues:
                while queue and queue[0]['evidence_id'] in selected:queue.pop(0)
                if queue:
                    row=queue.pop(0);ordered.append(row);selected.add(row['evidence_id'])
        return ordered+[r for r in rows if r['evidence_id'] not in selected]
    # Legacy records without query provenance still use their accepted need links.
    primary={n['id'] for n in needs if n.get('priority','primary')=='primary'}
    pending=sorted(rows,key=lambda r: not bool(set(r.get('need_ids',[])) & primary));seen=set();ordered=[]
    while pending:
        chosen=next((r for r in pending if set(r.get('need_ids', []))-seen),pending[0])
        ordered.append(chosen);pending.remove(chosen);seen.update(chosen.get('need_ids', []))
    return ordered


def configure_tools(tools):
    for name in ('search_evidence','read_source'):
        props=tools.schemas[name]['function']['parameters']['properties']
        props['need_ids']=dict(type='array',maxItems=6,uniqueItems=True,items=dict(type='string',pattern='^e[1-6]$'),
            description='本轮证据问题编号，可关联多个；只是取证用途，不证明原文足以支持结论。')
        tools.contracts[name]['input_schema']=tools.schemas[name]['function']['parameters']
    tools.corpus.evidence_flow=True


def action_tools(schemas):
    """Need links are acquisition provenance, not model-supplied clinical parameters."""
    result=copy.deepcopy(schemas)
    for tool in result:
        f=tool['function']
        if f['name'] in ('search_evidence','read_source'):
            p=f['parameters'];p['properties'].pop('need_ids',None)
            p['required']=[k for k in p.get('required',[]) if k!='need_ids']
    return result


def controls(legacy):
    # Acquisition/delivery/gaps already come from saved program records.
    return copy.deepcopy(legacy)


def reuse_current(state, tools):
    reused={}
    for n in state['evidence_flow']['needs']:
        rows=[e for e in state.get('evidence',[]) if n['question'] in e.get('acquisition_queries',[]) and e.get('original_text')
            and e['source_id'] in tools.corpus.sources and tools.source_allowed(e['source_id'],state)
            and e['source_sha256']==tools.corpus.sources[e['source_id']].get('sha256')]
        from evidence_loading import incomplete_ids
        bad=incomplete_ids(rows)
        reused[n['id']]=[e['evidence_id'] for e in rows if e['evidence_id'] not in bad]
    state['evidence_flow']['reused']=reused


def bind_assessment_schema(tools, evidence_ids, need_ids):
    """Bind evidence links to the counted view; also supports archived request replay."""
    tools=copy.deepcopy(tools)
    for tool in tools:
        f=tool.get('function',{})
        properties=f.get('parameters',{}).get('properties',{})
        if f.get('name') in ('search_evidence','read_source') and 'need_ids' in properties:
            links=properties['need_ids'];links['items'].pop('enum',None)
            links['maxItems']=len(need_ids)
            if need_ids:links['items']['enum']=list(need_ids)
        assessment=properties.get('evidence_assessments')
        if f.get('name')!='answer' or assessment is None:continue
        props=assessment['items']['properties'];refs=props['evidence_ids']
        refs['items'].pop('enum',None);props['need_id'].pop('enum',None)
        refs['maxItems']=12 if evidence_ids else 0
        assessment['maxItems']=6 if need_ids else 0
        if evidence_ids:refs['items']['enum']=sorted(set(evidence_ids))
        if need_ids:props['need_id']['enum']=list(need_ids)
    return tools
