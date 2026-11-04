"""Exact product identity, safe reading and one blank seven-dimension review export."""
import html,json,re
from collections import Counter
from pathlib import Path

def reading_citations(text: str, sources=None, originals=()) -> str:
    """Replace internal locators only in the reading copy, using saved provenance."""
    sources=sources or {};known={}
    for row in originals:
        for ref in [row['evidence_id']]+row.get('alias_evidence_ids',[]):
            known[ref]=row
        known.setdefault(row['source_id'],dict(row,pdf_pages=[]))
        for page in row['pdf_pages']:
            if row['evidence_id']==f"{row['source_id']}:pdf_page:{page}":known[f"{row['source_id']}:p{page}"]=row
    references=[]
    def replace(match):
        ref=match.group(0).strip('[]');row=known.get(ref)
        source=sources.get(row['source_id'],{}) if row else {}
        source=source.get('metadata',source)
        title=source.get('formal_title') or source.get('title')
        if not row or not title:return '〔来源待核实〕'
        pages='、'.join(str(p) for p in row['pdf_pages'])
        entry=title+('（PDF第'+pages+'页）' if pages else '（正文未指定页码）')
        url=source.get('canonical_url') or source.get('url')
        if isinstance(url,str) and re.match(r'^https?://[^\s<>]+$',url):
            entry='['+entry.replace('[','\\[').replace(']','\\]')+']('+url.replace('(','%28').replace(')','%29')+')'
        if entry not in references:references.append(entry)
        return '〔来源'+str(references.index(entry)+1)+'〕'
    locator=r'PV26-S\d{3}:(?:pdf_page:\d+|p\d+(?::c\d+-\d+)?)'
    shown=re.sub(r'\[(?:'+locator+r'|PV26-S\d{3})\]|(?<![A-Za-z0-9_-])(?:'+locator+r'|PV26-S\d{3})(?![A-Za-z0-9_:])',replace,text)
    if references:shown+='\n\n参考依据（来源定位不代表结论已核实）：\n'+''.join('\n- 来源'+str(i+1)+'：'+entry for i,entry in enumerate(references))
    return shown


def product_presentation(text: str, *, sources=None, originals=()) -> dict:
    """Fixed product copy is separate from the preserved generated body."""
    from task_planning import PROVOKE_OPENING
    raw=text;body=text
    prefix=re.match(r'^\s*(?:\*\*)?'+re.escape(PROVOKE_OPENING)+r'(?:\*\*)?\s*',body)
    if prefix:body=body[prefix.end():]
    body=reading_citations(body,sources,originals)
    references={sid:{k:v for k,v in source.get('metadata',source).items() if k in ('formal_title','title','canonical_url','url')}
                for sid,source in (sources or {}).items()}
    return dict(opening=PROVOKE_OPENING,body=body,raw_body=raw,reference_sources=references,
                text=PROVOKE_OPENING+'\n\n'+body,identity_prefix_removed=raw[:prefix.end()] if prefix else '')


def markdown_reading_text(text: str) -> str:
    """Malformed table rows become literal lists; the raw view remains untouched."""
    from markdown_it.rules_block.table import escapedSplit
    lines=text.splitlines();parts=[];i=0
    def cells(line):return escapedSplit(line.strip().removeprefix('|').removesuffix('|'))
    while i<len(lines):
        if not lines[i].strip().startswith('|'):
            parts.append(lines[i]);i+=1;continue
        end=i
        while end<len(lines) and lines[end].strip().startswith('|'):end+=1
        rows=[cells(line) for line in lines[i:end]]
        divider=any(all(re.fullmatch(r':?-{3,}:?',cell.strip()) for cell in row) for row in rows)
        if end-i>=3 and divider and any(len(row)!=len(rows[0]) for row in rows):
            for row in rows:
                kept=[cell.strip() for cell in row if not re.fullmatch(r':?-{3,}:?',cell.strip())]
                if kept:parts.append('- '+' / '.join(kept))
        else:parts.extend(lines[i:end])
        i=end
    return '\n'.join(parts)


def text_html(value: str | None, *, sources=None, originals=()) -> str:
    """Render Markdown for reading; the exact text stays available in a raw view."""
    from markdown_it import MarkdownIt
    text = value if value is not None else '本次未取得回答正文。'
    md = MarkdownIt('commonmark', {'html': False, 'linkify': False}).enable('table')
    render_text=markdown_reading_text(reading_citations(text,sources,originals))
    tokens = md.parse(render_text); parts = []; index = 0
    while index < len(tokens):
        if tokens[index].type != 'table_open':
            end = next((i for i in range(index+1,len(tokens)) if tokens[i].type=='table_open'),len(tokens))
            parts.append(md.renderer.render(tokens[index:end],md.options,{}));index=end
            continue
        end = next(i for i in range(index+1,len(tokens)) if tokens[i].type=='table_close')
        table = tokens[index:end+1]; rows = []; row = None
        from markdown_it.rules_block.table import escapedSplit
        raw_lines=render_text.splitlines()[tokens[index].map[0]:tokens[index].map[1]]
        def cells(line):
            line=line.strip().removeprefix('|').removesuffix('|')
            return escapedSplit(line)
        if any(len(cells(line))!=len(cells(raw_lines[0])) for line in raw_lines[2:]):
            # Keep overflow cells: the standard table parser omits them from its tokens.
            parts.append('<div class="table-list"><p>'+md.renderInline(raw_lines[0])+'</p><ul>'+''.join('<li>'+md.renderInline(line)+'</li>' for line in raw_lines[2:])+'</ul></div>')
            index=end+1
            continue
        for token in table:
            if token.type=='tr_open':row=[]
            elif token.type=='inline' and row is not None:row.append(md.renderer.renderInline(token.children or [],md.options,{}))
            elif token.type=='tr_close':rows.append(row);row=None
        if len(rows)>1:
            headers=rows[0]
            listing='<ol>'+''.join('<li><dl>'+''.join('<dt>'+headers[n]+'</dt><dd>'+cell+'</dd>' for n,cell in enumerate(cells))+'</dl></li>' for cells in rows[1:])+'</ol>'
            wide=len(headers)>4 or any(len(re.sub('<[^>]+>','',cell))>100 for cells in rows for cell in cells)
            if wide:parts.append('<div class="table-list"><p class="muted">表格内容按列表显示</p>'+listing+'</div>')
            else:parts.append('<div class="table-grid">'+md.renderer.render(table,md.options,{})+'</div><div class="table-list table-mobile">'+listing+'</div>')
        else:parts.append(md.renderer.render(table,md.options,{}))
        index=end+1
    return '<div class="markdown">'+''.join(parts)+'</div><details class="raw-answer"><summary>查看原文</summary><pre>'+html.escape(text)+'</pre></details>'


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


def render(target: Path, history_path=None, *, output_target=None, source_catalog=None) -> dict:
    from evaluation_isolation import execution_counts
    from human_review import export_interactive
    target=Path(target);manifest=json.loads((target/'manifest.json').read_text(encoding='utf-8'))
    data=json.loads((target/'results.json').read_text(encoding='utf-8'))
    events=[json.loads(line) for line in (target/'trace.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    arms=manifest.get('comparison_arms',['base','agent'])
    summary=dict(status=data['status'],stop_reason=data.get('stop_reason'),
        execution_counts=execution_counts(manifest['cases'],data,arms),
        batch_wall_seconds=sum(data['wall_segments_seconds']),
        costs={arm:cost([e for e in events if e.get('arm')==arm]) for arm in arms},
        failure_classifications=data.get('failure_classifications',{}),
        medical_review='pending_physician_review',independent_clinical_evaluation='not_done',
        limitations='Single-turn research execution and descriptive costs; successful delivery does not establish medical correctness.')
    presentation=dict(data,comparison_arms=arms,candidate=manifest['config'].get('candidate','fixed-release'))
    export_interactive(manifest['cases'],presentation,output_target or target)
    summary['answers_and_blank_physician_scores']='review/scores.html'
    return summary
