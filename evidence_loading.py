"""Exact source spans and bounded sending views; layout is never medically certified."""
import copy
import re


def visible_result(raw):
    """Keep diagnostics in the saved tool result, not in every model-facing copy."""
    coverage = raw.get('coverage') or {}
    windows = []
    for w in coverage.get('page_windows', []):
        row = {k: copy.deepcopy(w[k]) for k in ('source_id', 'source_sha256', 'requested_pages',
            'acquired_pages', 'semantic_complete', 'fragment_pages', 'missing_pages', 'omitted_reason', 'unit_limit') if k in w}
        if row not in windows:
            windows.append(row)
    view = {k: copy.deepcopy(raw[k]) for k in ('status', 'evidence', 'error', 'loading_contract', 'candidate_locations', 'need_ids') if k in raw}
    view['coverage'] = {k: copy.deepcopy(coverage[k]) for k in ('limitations', 'historical_notice', 'requested_windows', 'retrieval_failures') if coverage.get(k)}
    if windows:
        view['coverage']['page_windows'] = windows
    if coverage.get('requested', {}).get('pdf_pages'):
        view['coverage']['requested'] = copy.deepcopy(coverage['requested'])
    # Page-window gaps already retain locations. Non-window errors/corrections remain explicit.
    view['omitted'] = [copy.deepcopy(o) for o in raw.get('omitted', [])
        if not (isinstance(o.get('reference'), dict) and 'pdf_pages' in o['reference'] and windows)]
    failed = {k:v for k,v in coverage.get('components', {}).items() if v.startswith('failed')}
    if failed:
        view['coverage']['retrieval_failures'] = failed
    return view


def atomic_sets(rows):
    """Connected original IDs; aliases may satisfy a member without duplicating text."""
    owners = {eid:r['evidence_id'] for r in rows for eid in [r['evidence_id']]+r.get('alias_evidence_ids', [])}
    groups = [{r['evidence_id']} for r in rows]
    for r in rows:
        for record in [r]+r.get('alias_ranges', []):
            ids = {owners.get(eid, eid) for eid in record.get('unit_members', [])}
            if not ids:
                continue
            ids.add(r['evidence_id'])
            overlap = [g for g in groups if g & ids]
            for g in overlap:
                ids |= g
                groups.remove(g)
            groups.append(ids)
    return [sorted(g) for g in groups]


def incomplete_ids(rows):
    present = {r['evidence_id'] for r in rows}
    return set().union(*(set(g) for g in atomic_sets(rows) if not set(g) <= present)) if rows else set()


def text_unit(corpus, seed):
    """Only explicit paragraph boundaries in linear text; otherwise use page fallback.

    shortcut: no layout parser; ambiguous tables, figures, headers and unclosed
    window boundaries fall back to pages and an explicit limitation.
    """
    sid, p = seed['source_id'], seed['pdf_pages'][0]
    source = corpus.sources[sid]
    if seed['source_sha256'] != source['sha256']:
        return [], 'source_version_mismatch'
    wanted = range(max(1, p-1), min(source['pdf_pages'], p+1)+1)
    from corpus import _unavailable, _corrections
    blocks = []; pages = {}
    for page in wanted:
        row = corpus.pages.get((sid, page))
        if _unavailable(source, page, row):
            continue
        text = row['text']; pages[page] = text
        # Such extraction is not a reliable linear paragraph stream.
        if re.search(r'(?im)^\s*(?:图\s*\d|表\s*\d|续表|figure\s*\d|table\s*\d)|\t|\|', text):
            return [], 'layout_ambiguous_page_fallback'
        separators=list(re.finditer(r'\n[ \t]*\n',text))
        if not separators:
            return [], 'paragraph_boundaries_unavailable'
        if re.fullmatch(r'\d+', text.splitlines()[0].strip()):
            return [], 'running_header_boundary_unverified'
        for a,z in zip([0]+[m.end() for m in separators],[m.start() for m in separators]+[len(text)]):
            segment=text[a:z]
            if not segment.strip():continue
            a+=len(segment)-len(segment.lstrip());z-=len(segment)-len(segment.rstrip())
            blocks.append((page,a,z,text[a:z]))
    hits = [i for i,b in enumerate(blocks) if b[0] == p and b[1] < seed['end'] and b[2] > seed['start']]
    if not hits:
        return [], 'seed_boundary_unavailable'
    first, last = min(hits), max(hits)
    def closed(b):
        return bool(re.search(r'[。.!?！？][\s”’\")\]）]*(?:\[\d+(?:[–,\-]\d+)*\])?$', b[3]))
    def level(b):
        match=re.match(r'^(\d+(?:\.\d+)*)(?:[.、])?\s+\S',b[3])
        return len(match[1].split('.')) if match and '\n' not in b[3] and not closed(b) else None
    headings=[i for i in range(first+1) if level(blocks[i]) is not None]
    if not headings:
        return [], 'section_boundary_unavailable'
    left=headings[-1]
    number=re.match(r'^(\d+(?:\.\d+)*)',blocks[left][3])[1].split('.')
    # The nearest shallower heading must be the actual numbered parent.
    for depth in range(len(number)-1,0,-1):
        parent=next((i for i in reversed(headings) if i<left and level(blocks[i])<level(blocks[left])),None)
        if parent is None or re.match(r'^(\d+(?:\.\d+)*)',blocks[parent][3])[1]!='.'.join(number[:depth]):
            return [], 'parent_scope_unverified'
        left=parent
    stop=next((i for i in range(last+1,len(blocks)) if level(blocks[i]) is not None and level(blocks[i])<=level(blocks[left])),len(blocks))
    right=stop-1
    if stop==len(blocks) and blocks[right][0] != source['pdf_pages']:
        return [], 'following_section_boundary_outside_window'
    if not closed(blocks[right]):
        return [], 'following_boundary_unverified'
    if any(page not in pages for page in range(blocks[left][0],blocks[right][0]+1)):
        return [], 'continuation_page_unavailable'
    ranges = {}
    for page,a,z,_ in blocks[left:right+1]:
        if page not in ranges:ranges[page] = [a,z]
        else:ranges[page][1] = z
    rows = []
    for page,(a,z) in ranges.items():
        eid = f'{sid}:p{page}:c{a}-{z}'
        rows.append(dict(source_id=sid, source_sha256=source['sha256'], evidence_id=eid,
            pdf_pages=[page], start=a, end=z, original_text=pages[page][a:z],
            raw_evidence_id=f'{sid}:pdf_page:{page}',
            correction_refs=list(dict.fromkeys(n['doi'] for n,_ in _corrections(source,page) if n.get('doi')))))
    members = [r['evidence_id'] for r in rows]
    for r in rows:
        r.update(unit_members=members, unit_boundary='explicit_section_and_paragraphs; medical/layout completeness not certified')
    for r in rows:
        if r['pdf_pages']==seed['pdf_pages'] and r['start']<=seed['start']<seed['end']<=r['end'] and r['evidence_id']!=seed['evidence_id']:
            r['alias_evidence_ids']=[seed['evidence_id']]
            r['alias_ranges']=[dict(evidence_id=seed['evidence_id'],start=seed['start'],end=seed['end'],
                raw_evidence_id=r['raw_evidence_id'],offset_start=seed['start']-r['start'],offset_end=seed['end']-r['start'])]
    return rows, None