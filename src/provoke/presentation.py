"""Product identity, provenance-aware citations and safe answer reading."""
import html
import re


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
    from provoke.task_planning import PROVOKE_OPENING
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
