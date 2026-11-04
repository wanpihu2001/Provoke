"""Standard LangChain tools around frozen retrieval/calculation and report extraction."""
import copy
import json
import math
import re
from typing import Callable
from pydantic import BaseModel,ConfigDict,Field

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import StructuredTool
from clinical_state import Extraction, validate_fact, normalize_fact, locate_fact, ground_fact, source_spans, raw_observations, REQUIRED, UNITS, unit_pattern, is_correction, literal_candidates, merge_facts, bind_replacements, observation_subject
from tool_inputs import calculator_inputs, invalidate_calculations,score_inputs,SCORE_TOOLS
from clinical_scores import METHOD_SPECS,FIELD_LABELS as SCORE_FIELDS,UNITS as SCORE_UNITS,calculate
from toolbox import Toolbox, _CATALOG, _check_arguments, _json_value, _UNKNOWN
from clinical_context import compare_observations, clinical_view
from task_planning import recoverable_sources
from evidence_conditions import ConditionExtraction, match_conditions, source_metadata, evidence_scope

SCORE_FIELDS=dict(SCORE_FIELDS,age_at_presentation_years='首次出现HCM表现或起病的年龄，须原文明确，不能用确诊年龄代替')

STATUSES = {'ok', 'partial', 'empty', 'failed', 'invalid_input', 'insufficient_data',
            'not_applicable', 'engineering_stop', 'invalid_action', 'timeout', 'skipped'}


GENETIC_MAPPING_GAPS = {
    'classification_not_provided':'原文明确未提供报告分级；可解释核对步骤，不能替报告指定分类。',
    'report_statement_unrecognized':'程序尚未识别到可定位的报告分类陈述；不等于用户没有提供，也不等于已核验位点。',
    'conflicting_classifications':'原文存在不同分类，尚未确定所选报告及其关系；可说明冲突，不能擅自择一。',
    'multiple_report_entries':'原文有多个报告条目，尚未唯一选定或配对；缺口仅限制对应条目的结论。',
    'withdrawn_classification':'原报告分类已被明确撤回或更正为未决；不能重新使用旧分类。',
    'unresolved_classification':'已定位报告条目，但其完整分类仍未明确；不以其他条目补填。',
}


class ToolInputError(ValueError):
    """Expected argument rejection at the tool boundary, not an execution defect."""


class ReportedVariant(BaseModel):
    model_config=ConfigDict(extra='forbid')
    source_id:str
    gene:str|None
    variant:str|None
    zygosity:str|None
    report_classification:str|None=None
    transcript:str|None


class GeneticMeaning(BaseModel):
    model_config=ConfigDict(extra='forbid')
    text:str
    evidence_ids:list[str]
    fact_refs:list[str]=Field(default_factory=list, description="Optional current supplied clinical fact IDs; family statements need not be pre-extracted.")


class GeneticInterpretation(BaseModel):
    model_config=ConfigDict(extra='forbid')
    reported_findings:list[ReportedVariant]
    personal_meaning:list[GeneticMeaning]
    family_meaning:list[GeneticMeaning]
    limitations:list[str]
    unresolved:list[str]


def genetic_identity_conflict(old, new):
    return any(old.get(key) and new.get(key) and old[key]!=new[key] for key in ('gene','transcript'))


def _classification_asserted(text, start, end):
    """Keep the complete affirmative value, never a category inside a qualification."""
    left = max(text.rfind(c, 0, start) for c in '，,；;。\n') + 1
    right = re.search(r'[，,；;。\n]', text[end:])
    before = text[left:start]
    after = text[end:end + right.start()] if right else text[end:]
    # Explicitly absent identity metadata does not negate a supplied classification.
    before = re.sub(r'(?:未|没有|无)(?:提供|注明|给出)\s*(?:HGVS|位点|转录本)', '', before, flags=re.I)
    if re.search(r'如果|假如|假设|假定|若|是否|会不会|可能(?:为|是)|疑似|倾向|不确定|不清楚|'
            r'未|没有|没看到|并非|不是|不属于|非[“"「\s]*$|(?<![A-Za-z])(?:not|no|without)(?![A-Za-z])', before, re.I):
        return False
    # A classification can be followed by its noun or an explicit confirmation predicate.
    # Unknown tails remain unresolved rather than being trimmed off a positive substring.
    tail = re.sub(r'^[”"」\s]*', '', after)
    tail = re.sub(r'^(?:的)?(?:变异|variant|mutation)\s*', '', tail, flags=re.I)
    tail = re.sub(r'^(?:也|已经|已)?(?:查清|确认|明确)(?:了)?\s*', '', tail)
    return not tail.strip('”"」 \t')


def _natural_classification_spans(source, label):
    """Bind an attribute value inside a reported statement, retaining its full context."""
    text = source['text']
    pattern = re.compile(r'(?P<plain>'+label+r'(?:[”\"」\s]*(?:和|或|及|与|/|、)[“\"「\s]*'+label+r')*)', re.I)
    matches = []
    for match in pattern.finditer(text):
        value = match['plain']
        if re.fullmatch(r'[A-Za-z ]+', value) and (
                match.start() and text[match.start()-1].isascii() and text[match.start()-1].isalnum()
                or match.end()<len(text) and text[match.end()].isascii() and text[match.end()].isalnum()):
            continue
        if not _classification_asserted(text, match.start(), match.end()):
            continue
        left = max(text.rfind(c, 0, match.start()) for c in '，,；;。\n') + 1
        end = re.search(r'[，,；;。\n]', text[match.end():])
        right = match.end()+end.start() if end else len(text)
        clause = text[left:right]
        if not (re.search(r'报告|检出|查出|检测|实验室|分类|分级', clause)
                or re.search(r'变异.{0,8}(?:查清|确认|明确)', clause)):
            continue
        matches.append(match)
    # A local, explicit old-result -> new-result statement concerns the same reported entry.
    # Do not apply this to another person, another entry, or another named gene.
    targets = [m for m in matches if re.search(r'(?:下调|上调|调整|重分类|更正|纠正|改)为[“"「\s]*$', text[:m.start()])]
    historical = set()
    for current in targets:
        for old in matches:
            between = text[old.end():current.start()]
            if old.start()>=current.start() or re.search(r'[；;。\n]|另|其他|第[二三四五六七八九2-9]|[A-Z][A-Z0-9]{1,15}', between):
                continue
            if not re.search(r'原(?:来)?[“"「\s]*$', text[:old.start()]):
                continue
            if not re.fullmatch(r'[”"」\s]*变异[^；;。\n]{0,60}(?:下调|上调|调整|重分类|更正|纠正|改)为[“"「\s]*', between):
                continue
            if observation_subject(source,old.start(),source.get('patient_id',source['subject_id'])) == observation_subject(source,current.start(),source.get('patient_id',source['subject_id'])):
                historical.add(old.start())
    return [m for m in matches if m.start() not in historical]


def _mark_report_withdrawals(entries, sources):
    """An explicit same-report withdrawal blocks fresh reuse without inventing a new grade."""
    positions = {s['id']: i for i,s in enumerate(sources)}
    for entry in entries:
        for source in sources:
            if positions[source['id']] < positions[entry['source_id']]:
                continue
            text = source['text']
            if not is_correction(text) and not re.search(r'撤回|作废', text):
                continue
            for clause in re.finditer(r'[^；;。\n]+', text):
                if source['id']==entry['source_id'] and clause.end()<=entry['end']:
                    continue
                value = clause.group()
                negative = re.search(r'(?:没有|未)(?:检出|发现|确认|注明)\s*(?!其他|其它|另外)|撤回|作废|不再有效|(?:分类|分级).{0,8}(?:更正|纠正|改)为(?:未知|待定|不明)', value)
                if not negative or re.match(r'\s*(?:其他|其它|另外|HGVS|(?:参考)?转录本|位点|基因|变异(?:写法|描述|标识))',value[negative.end():],re.I):
                    continue
                if observation_subject(source,clause.start()+negative.start(),source.get('patient_id',source['subject_id']))!=entry['subject_id']:
                    continue
                keys=set(re.findall(r'(?<![A-Za-z0-9])([A-Z]+-\d+)(?![A-Za-z0-9])',value))
                if entry['report_key']:
                    if entry['report_key'] not in keys:continue
                elif keys or not re.search(r'同一(?:个|条)?变异|原报告|前述报告',value) or sum(e['subject_id']==entry['subject_id'] for e in entries)!=1:
                    continue
                genes=set(re.findall(r'(?<![A-Za-z0-9_])([A-Z][A-Z0-9]{1,15})(?=\s*(?:[cgmnrp]\.|致病|可能致病|VUS|变异))',value))
                if entry['reported_fields']['gene'] and genes and entry['reported_fields']['gene'] not in genes:continue
                variants=set(re.findall(r'(?<![A-Za-z0-9_])[cgmnrp]\.[A-Za-z0-9_>*=+?\-]+',value))
                if variants and entry['reported_variant_aliases'] and not variants.intersection(entry['reported_variant_aliases']):continue
                entry.update(classification_withdrawn=True,withdrawn_by_source_id=source['id'],withdrawal_quote=value)
    return entries


def genetic_entries(sources: list[dict]) -> list[dict]:
    """Reported entry identity and classification only; never biological equivalence."""
    categories = {'致病': 'P', 'pathogenic': 'P', 'p': 'P',
        '可能致病': 'LP', 'likely pathogenic': 'LP', 'lp': 'LP',
        'vus': 'VUS', '意义未明': 'VUS', '意义不明': 'VUS', '意义未明变异': 'VUS', '意义不明变异': 'VUS', 'variant of uncertain significance': 'VUS',
        '良性': 'B', 'benign': 'B', '可能良性': 'LB', 'likely benign': 'LB'}
    def category(value):
        parts = [p.strip().lower() for p in re.split(r'[()（），,、/]+', value) if p.strip()]
        values = {categories.get(p) for p in parts}
        return next(iter(values)) if parts and None not in values and len(values)==1 else None
    label = '(?:'+'|'.join(re.escape(k) for k in sorted(categories, key=len, reverse=True))+')'
    identity = r'(?:具体)?(?:位点|变异(?:写法|描述|标识)|HGVS|(?:参考)?转录本)'
    metadata = re.compile(r'(?:(?:(?:本次|此次|这次)?(?:未|没(?:有)?)(?:提供|注明|给出|报告|带(?:来)?|携带|附(?:上)?)|缺少|缺乏)\s*'+identity+
        r'(?:(?:和|及|与|、|/)\s*'+identity+r')*|(?:无|没有|未发现|未检出)\s*其他\s*'+label+
        r'(?:\s*(?:或|和|及|/|、)\s*'+label+r')*\s*变异)', re.I)
    pattern = re.compile(r'(?:(?:报告)?(?:分类|分级|classification)\s*(?:为|是|[:：])?|结论\s*(?:写|为|是|[:：])?|(?:改|更正|纠正)为)\s*'
        r'(?:[“"「](?P<quoted>[^”"」\n]+)[”"」]|(?P<plain>[^\n；;。]+))', re.I)
    entries = []
    for source in sources:
        spans = list(pattern.finditer(source['text']))
        generic = not spans
        natural = _natural_classification_spans(source, label)
        if not spans:
            spans = list(re.finditer(r'(?:有|发现)(?:一(?:个|条))\s*(?P<plain>可能致病|致病|VUS)\s*变异', source['text'], re.I))
        resolved = []
        covered = set()
        for match in spans:
            group = 'quoted' if match.groupdict().get('quoted') is not None else 'plain'
            contained = [m for m in natural if match.start(group)<=m.start() and m.end()<=match.end(group)]
            covered.update(m.start() for m in contained)
            # Keep ambiguous complete fields; only a single affirmed source-bound value may repair narration.
            resolved.append(contained[0] if len(contained)==1 and category(match[group].strip()) is None else match)
        spans = sorted(resolved+[m for m in natural if m.start() not in covered], key=lambda m:m.start())
        for index, match in enumerate(spans):
            group = 'quoted' if 'quoted' in match.re.groupindex and match.groupdict().get('quoted') is not None else 'plain'
            raw = match[group]
            if group == 'plain':
                # Only complete independent report-metadata clauses can end a classification field.
                depth, boundaries = 0, []
                for offset, char in enumerate(raw):
                    if char in '(（':depth += 1
                    elif char in ')）':depth = max(0, depth-1)
                    elif char in '，,' and depth == 0:boundaries.append(offset)
                edges = [-1]+boundaries+[len(raw)]
                clauses = [raw[a+1:b].strip() for a,b in zip(edges,edges[1:])]
                prefix = 0
                while prefix<len(clauses) and category(clauses[prefix]) is not None:prefix += 1
                if 0<prefix<len(clauses) and all(metadata.fullmatch(c) for c in clauses[prefix:]):
                    raw = raw[:boundaries[prefix-1]]
            literal = raw.strip()
            normalized = category(literal)
            start = match.start(group)+len(raw)-len(raw.lstrip())
            if normalized is not None and not _classification_asserted(source['text'], start, start+len(literal)):
                continue
            parents = [s for s in source_spans([source]) if ':part' not in s['id'] and s['start'] <= start < s['end']]
            if len(parents) != 1:
                continue
            parent = parents[0]
            ordinals = re.findall(r'第([1-9一二三四五六七八九])(?:条|项)', source['text'][spans[index-1].end() if index else 0:start])
            ordinal = int(ordinals[-1]) if ordinals and ordinals[-1].isdigit() else '一二三四五六七八九'.index(ordinals[-1])+1 if ordinals else index+1
            left, right = spans[index-1].end() if index else 0, parent['end']
            next_report = re.search(r'(?<![A-Za-z0-9])[A-Z]+-\d+(?![A-Za-z0-9])',source['text'][start+len(literal):right])
            if next_report:right=start+len(literal)+next_report.start()
            boundaries = list(re.finditer(r'第[一二三四五六七八九十\d]+(?:条|项)|(?<![A-Za-z0-9_])[A-Z][A-Z0-9]{1,15}\s+[cgmnrp]\.', source['text'][left:start]))
            if boundaries:
                left += boundaries[-1].start()
            text = source['text'][left:right]
            variants = list(dict.fromkeys(re.findall(r'(?<![A-Za-z0-9_])[cgmnrp]\.[A-Za-z0-9_>*=+?\-]+', text)))
            if any(sum(v.startswith(prefix+'.') for v in variants) > 1 for prefix in 'cgmnrp'):
                continue
            report_ids = list(dict.fromkeys(re.findall(r'(?<![A-Za-z0-9])([A-Z]+-\d+)(?![A-Za-z0-9])', source['text'][:start])))
            genes = list(dict.fromkeys(re.findall(r'(?:基因\s*|(?:只有|仅有)一(?:条|个)|(?:^|[\s：:]))([A-Z][A-Z0-9]{1,15})(?=\s*(?:杂合|纯合|变异|[cgmnrp]\.|N[MR]_\d))', text)
                +re.findall(r'基因\s*[:：]?\s*([A-Z][A-Z0-9]{1,15})',text)
                +re.findall(r'(?<![A-Za-z0-9_])([A-Z][A-Z0-9]{1,15})(?=\s*'+label+r')',text)))
            fields = dict(gene=genes[0] if len(genes) == 1 else None, variant=variants[0] if variants else None,
                          zygosity=next(iter(re.findall(r'杂合|纯合|半合子', text)), None),
                          transcript=next(iter(re.findall(r'N[MR]_\d+(?:\.\d+)?', text)), None))
            if normalized is None and match not in natural and not ordinals and not variants and not any(fields.values()):
                continue  # A reference to a previous conclusion does not create another report entry.
            entry = dict(source_id=source['id'], subject_id=observation_subject(source, start, source.get('patient_id',source['subject_id'])), report_classification=literal,
                start=start, end=start+len(literal), entry_start=left, entry_end=right, entry_span_id=parent['id'],
                entry_id=f"{source['id']}:{left}:{right}", report_key=report_ids[-1] if report_ids else None,
                normalized_classification=normalized, entry_ordinal=ordinal, reported_fields=fields,
                reported_variant_aliases=variants, related_source_ids=[source['id']], supersedes_entry_ids=[], generic_claim=generic and match not in natural,
                classification_alternatives=sorted({category(m.group()) for m in re.finditer(label,literal,re.I) if category(m.group())}) if normalized is None and match in natural else [])
            if is_correction(source['text']):
                prior = [e for e in entries if e['subject_id'] == entry['subject_id'] and e['report_key'] is not None and e['report_key'] == entry['report_key']]
                if prior and variants:
                    prior = [e for e in prior if set(e['reported_variant_aliases']).intersection(variants)]
                if not prior and variants and entry['report_key'] is None:
                    prior = [e for e in entries if e['subject_id']==entry['subject_id'] and
                             set(e['reported_variant_aliases']).intersection(variants)]
                if not prior and entry['report_key'] is None and re.search(r'原报告|同一(?:个|条)?变异|前述报告', source['text']):
                    prior = [e for e in entries if e['subject_id'] == entry['subject_id']]
                prior = [e for e in prior if not genetic_identity_conflict(e['reported_fields'],fields)]
                if len(prior) == 1:
                    old = prior[0]
                    if not ordinals:
                        entry['entry_ordinal'] = old['entry_ordinal']
                    entry['supersedes_entry_ids'] = old['supersedes_entry_ids']+[old['entry_id']]
                    entry['related_source_ids'] = list(dict.fromkeys(old['related_source_ids']+entry['related_source_ids']))
                    entry['reported_fields'] = {k:v if v is not None else old['reported_fields'][k] for k,v in fields.items()}
                    entry['reported_variant_aliases'] = variants or old['reported_variant_aliases']
                    entries.remove(old)
            entries.append(entry)
    return _mark_report_withdrawals(entries, sources)


def literal_genetic_classification(sources: list[dict], entry_span_id=None, question=None) -> dict | None:
    entries = [e for e in genetic_entries(sources) if not e.get('classification_withdrawn')]
    if any(not e['generic_claim'] for e in entries):
        entries = [e for e in entries if not e['generic_claim']]
    if question:
        selection = question
        if any(s['text'] == question and s['id'] in {e['source_id'] for e in entries} for s in sources):
            intent = list(re.finditer(r'解释|讨论|分析|针对|想问|问的是|关心', question))
            selection = question[intent[-1].end():] if intent else ''
        ordinal = re.search(r'(?:解释|讨论|分析|问|针对)\s*第([1-9一二三四五六七八九])(?:条|项)', question)
        if ordinal:
            number = int(ordinal[1]) if ordinal[1].isdigit() else '一二三四五六七八九'.index(ordinal[1])+1
            entries = [e for e in entries if e['entry_ordinal']==number]
        wanted=set(re.findall(r'(?<![A-Za-z0-9])([A-Z]+-\d+)(?![A-Za-z0-9])',selection))
        if wanted:entries=[e for e in entries if e['report_key'] in wanted]
        pointed = [e for e in entries if e['report_key'] and e['report_key'] in selection]
        if len(pointed) == 1:
            entries = pointed
        if len(entries) > 1:
            pointed = [e for e in entries if any(v and v in selection for v in
                       [e['reported_fields']['gene']]+e['reported_variant_aliases'])]
            if len(pointed) == 1:
                entries = pointed
    if entry_span_id:
        entries = [e for e in entries if e['entry_span_id'] == entry_span_id]
    return entries[0] if len(entries)==1 and entries[0]['normalized_classification'] is not None else None


def _bound_genetic_classification(sources, source_ids, entry_span_id=None, question=None):
    """A narrowed tool argument cannot hide a withdrawal in the authoritative sources."""
    selected = literal_genetic_classification(sources, entry_span_id, question)
    if selected is None or selected['source_id'] not in source_ids:
        selected = literal_genetic_classification([s for s in sources if s['id'] in source_ids], entry_span_id, question)
    registry=genetic_entries(sources)
    if selected and any(e['entry_id']==selected['entry_id'] and e.get('classification_withdrawn') for e in registry):
        return None
    if selected:
        for other in registry:
            if other['entry_id']==selected['entry_id'] or other['subject_id']!=selected['subject_id'] or other.get('classification_withdrawn'):
                continue
            same_report=selected['report_key'] is not None and selected['report_key']==other['report_key']
            same_unnamed_variant=selected['report_key'] is None and other['report_key'] is None and bool(set(selected['reported_variant_aliases']).intersection(other['reported_variant_aliases']))
            if not (same_report or same_unnamed_variant) or genetic_identity_conflict(selected['reported_fields'],other['reported_fields']):continue
            if selected['reported_variant_aliases'] and other['reported_variant_aliases'] and not set(selected['reported_variant_aliases']).intersection(other['reported_variant_aliases']):continue
            if other['normalized_classification'] is None or other['normalized_classification']!=selected['normalized_classification']:
                return None
    return selected


def unrelated_report_correction(analysis, source, sources):
    """Explicitly different report or variant identities do not replace an old analysis."""
    if not is_correction(source['text']) or not re.search(r'分类|分级|classifi|改为|结论', source['text'], re.I):
        return False
    reported = [f.get('classification_span',{}) for f in analysis.get('result',{}).get('reported_findings',[])]
    if not reported:
        reported = genetic_entries([s for s in sources if s['id'] in analysis.get('result',{}).get('source_ids',[])])
    changed = genetic_entries([source])
    if reported and changed and all(genetic_identity_conflict(old.get('reported_fields',{}),new['reported_fields']) for old in reported for new in changed):
        return True
    keys = {f.get('classification_span', {}).get('report_key') for f in analysis.get('result', {}).get('reported_findings', [])}
    if not keys or keys == {None}:
        originals = [s for s in sources if s['id'] in analysis.get('result', {}).get('source_ids', [])]
        keys = {e['report_key'] for e in genetic_entries(originals)}
    keys.discard(None)
    new_keys = set(re.findall(r'(?<![A-Za-z0-9])([A-Z]+-\d+)(?![A-Za-z0-9])', source['text']))
    return bool(keys and new_keys and keys.isdisjoint(new_keys))


def genetic_analysis_current(analysis, state):
    result = analysis.get('result', {})
    if 'question_subject_id' in result and result['question_subject_id'] != state.get('task', {}).get('subject_id'):
        return False
    selected = next((t.get('arguments', {}).get('entry_span_id') for t in reversed(state.get('tools', []))
                     if t['tool_name']=='interpret_genetic_result'), None)
    sources = [s for s in state['sources'] if s['subject_id']==state['patient_id']]
    target = literal_genetic_classification(sources, selected, state.get('question'))
    if target is None:
        return False
    entry_ids = {f.get('classification_span', {}).get('entry_id') for f in result.get('reported_findings', [])}
    entry_ids.discard(None)
    return target['entry_id'] in entry_ids if entry_ids else target['source_id'] in result.get('source_ids', [])


def diagnostic_json(value):
    """Retain malformed returns without emitting NaN or executable object data."""
    if isinstance(value, dict):
        return {str(k): diagnostic_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [diagnostic_json(v) for v in value]
    if type(value) is float and not math.isfinite(value):
        return {'nonfinite_float': str(value)}
    return value if type(value) in (str, int, float, bool, type(None)) else {'unsupported_type': type(value).__name__, 'repr': repr(value)}


def validate_result(name: str, result: dict) -> None:
    _json_value(result)
    if type(result) is not dict or result.get('status') not in STATUSES:
        raise ValueError('Malformed tool result or unknown status')
    if name in ('search_evidence', 'read_source') and result['status'] in ('ok', 'partial'):
        if type(result.get('evidence')) is not list or not result['evidence']:
            raise ValueError('Successful evidence tool requires evidence')
        for evidence in result['evidence']:
            if not {'source_id', 'evidence_id', 'original_text', 'pdf_pages', 'source_sha256'} <= evidence.keys():
                raise ValueError('Evidence provenance missing')
            if not evidence['original_text'] or not evidence['pdf_pages'] or any(type(p) is not int or p < 1 for p in evidence['pdf_pages']):
                raise ValueError('Invalid evidence text/pages')
    if name == 'calculate_adult' and result['status'] == 'ok':
        if type(result.get('risk_5yr_percent')) not in (float, int) or not 0 <= result['risk_5yr_percent'] <= 100:
            raise ValueError('Invalid calculated risk')
    if name in SCORE_TOOLS and result['status']=='ok':
        if result.get('method')!=SCORE_TOOLS[name] or type(result.get('result_value')) not in (float,int) or not math.isfinite(result['result_value']) or not 0<=result['result_value']<=100 or result.get('result_unit')!='%' or result.get('time_horizon_years')!=5:
            raise ValueError('Invalid model-specific result')
    if name=='interpret_genetic_result' and result['status'] in ('ok','partial'):
        if result.get('variant_reclassification') is not False or not result.get('evidence_ids') or not result.get('reported_findings'):
            raise ValueError('Genetic result provenance missing')
    if name == 'match_source_conditions' and result['status'] in ('ok', 'partial'):
        if type(result.get('conditions')) is not list or result.get('automatic_treatment_eligibility') is not False:
            raise ValueError('Condition analysis contract missing')
    if name == 'compare_observations' and result['status'] == 'ok':
        if not result.get('observations') or type(result.get('comparisons')) is not list:
            raise ValueError('Longitudinal observation contract missing')


def terminal_tool_result(event: dict, records: list[dict]) -> bool:
    """Completed business outcomes are not successful analyses or unresolved execution."""
    raw = event.get('raw_result')
    if (event.get('cancellation_unconfirmed') or event.get('model_attempt_unknown') or
            not isinstance(raw, dict) or raw.get('status') != event.get('status')):
        return False
    if event['status'] in ('ok', 'partial', 'empty', 'insufficient_data', 'not_applicable', 'invalid_input', 'failed'):
        return True
    if event['status'] != 'skipped' or event.get('tool_attempt') is not False or raw.get('reason') != 'duplicate_operation':
        return False
    # References must resolve backward, so duplicates cannot conceal missing or unfinished work.
    position = next((i for i, row in enumerate(records) if row.get('call_id') == event.get('call_id')), -1)
    prior = records[:position] if position >= 0 else []
    ids = raw.get('existing_call_ids')
    return bool(ids) and all(any(row.get('call_id') == cid and terminal_tool_result(row, prior)
                                for row in prior) for cid in ids)


class ClinicalTools:
    def __init__(self, corpus, assets_dir: str):
        self.corpus = corpus
        self.frozen = Toolbox(corpus, assets_dir)
        self.schemas = {t['function_schema']['function']['name']: copy.deepcopy(t['function_schema']) for t in _CATALOG['tools']}
        self.schemas['calculate_adult']['function']['parameters'] = {
            'type': 'object', 'properties': {'subject_id': {'type': 'string', 'minLength': 1, 'maxLength': 80}},
            'required': ['subject_id'], 'additionalProperties': False}
        self.schemas['calculate_adult']['function']['description'] += (
            ' 选择成人HCM的5年猝死风险计算工作；执行入口按需用现有资料核实准备必要输入，已有有效资料直接复用。'
            '只传索引患者subject_id，不手填临床数值；真实缺口、冲突或不适用会如实返回，不补造事实。')
        for name,method in SCORE_TOOLS.items():
            purpose={'hcm_af':'预测HCM患者新发房颤，非卒中或猝死；既往房颤不适用。',
                'hcm_risk_kids':'预测符合原模型条件的1–16岁儿童5年猝死或等效事件风险；需要原定义Z分数、既往史与测量条件。'}[method]
            self.schemas[name]={'type':'function','function':dict(name=name,description=purpose+
                '选择计算后，执行入口按需核实已提供原文中的必要输入，复用有效资料，不要求主Agent先安排完整提取；不得补造阴性或用成人公式替代。',
                parameters=copy.deepcopy(self.schemas['calculate_adult']['function']['parameters']))}
        self.schemas['interpret_genetic_result']={'type':'function','function':dict(name='interpret_genetic_result',
            description='结合当前问题、有效临床资料及有关家属原话，一次解释具体遗传结果对本人HCM及家属评估的意义。source_ids选能唯一对应变异及完整分类的原报告；执行入口复用或准备共用原文，不要求调用方先取证。临床资料、后轮补充和历史由现有记录供给。不重定级、不替代个人风险计算；缺口只限制相关判断。',
            parameters=dict(type='object',properties=dict(subject_id=dict(type='string',minLength=1,
                description='所选基因原报告归属的索引患者，须与source_ids一致；不是本轮讨论筛查的家属，可与consultation.subject_id不同。'),
                source_ids=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,items=dict(type='string',pattern='^input_[0-9]+$')),
                evidence_ids=dict(type='array',maxItems=6,uniqueItems=True,items=dict(type='string',pattern='^.+$'))),
                required=['subject_id','source_ids'],additionalProperties=False))}
        self.schemas['interpret_genetic_result']['function']['parameters']['properties']['entry_span_id'] = dict(type='string',
            pattern=r'^input_[0-9]+:span[0-9]+$', description='多条时可明确选择原文中的一条；仅定位目标，不宣称分类或位点已核实。')
        self.schemas['extract_report'] = {'type': 'function', 'function': {
            'name': 'extract_report', 'description': '从已提供的自述或报告原文核实当前工具需要的数据及补充/更新。'
            '一般报告解释可直接使用原文，不以全面提取为前置。fields按当前计算或比较所需列出；只能用列出的input编号。',
            'parameters': {'type': 'object', 'properties': {'source_ids': {'type': 'array', 'minItems': 1,
                'maxItems': 8, 'uniqueItems': True, 'items': {'type': 'string', 'pattern': '^input_[0-9]+$'}},
                'fields': {'type':'array','maxItems':40,'uniqueItems':True,'items':{'type':'string','minLength':1}}},
                'required': ['source_ids'], 'additionalProperties': False}}}
        for name, description, properties in [
            ('compare_observations', '按对象、日期、模态、单位和测量条件比较已提取的纵向观察。返回差值及不可比原因，不自动判定进展。',
                {'subject_id': {'type': 'string', 'minLength': 1}, 'fields': {'type': 'array', 'maxItems': 12,
                    'items': {'type': 'string', 'pattern': '^[a-z][a-z0-9_]*$'}}}),
            ('match_source_conditions', '对已展开且实际可见的原文提取适用条件/例外/限制，与已核验事实对照。可用于不同医学任务，不作自动治疗决定。',
                {'subject_id': {'type': 'string', 'minLength': 1}, 'question': {'type': 'string', 'minLength': 1, 'maxLength': 600},
                 'evidence_ids': {'type': 'array', 'minItems': 1, 'maxItems': 6, 'uniqueItems': True,
                    'items': {'type': 'string', 'pattern': '^.+$'}}})]:
            self.schemas[name] = {'type': 'function', 'function': {'name': name, 'description': description,
                'parameters': {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}}}
        source_types = sorted({s['source_type'] for s in corpus.sources.values()})
        self.schemas['search_evidence']['function']['parameters']['properties']['source_types'] = {
            'type': 'array', 'maxItems': len(source_types), 'uniqueItems': True, 'items': {'type': 'string', 'pattern': '^[a-z_]+$',
                'enum': source_types}}
        common = {'output_schema': {'type': 'object', 'required': ['status'], 'properties': {'status': {'enum': sorted(STATUSES)}}},
                  'failure_policy': 'Return explicit status; no implicit retry; timeouts do not prove cancellation.',
                  'validation_status': 'engineering_checks_only', 'known_limitations': 'Independent clinical evaluation pending.'}
        self.contracts = {name: dict(common, tool_name=name, clinical_purpose=spec['function']['description'],
                                    input_schema=spec['function']['parameters'], required_parameters=spec['function']['parameters']['required'],
                                    units={}, eligibility='Task dependent', source_references=[]) for name, spec in self.schemas.items()}
        self.contracts['calculate_adult'].update(units=UNITS, required_clinical_fields=REQUIRED,
            eligibility={'age_min': self.frozen.adult._RANGES['age_years'][0],
                         'engineering_input_ranges': self.frozen.adult._RANGES,
                         'scope_exclusions': list(self.frozen.adult._EXCLUSIONS),
                         'post_septal_reduction': 'conservative_engineering_stop'},
            validation_status='frozen_program_numeric_acceptance_only_not_clinically_validated',
            source_references=[self.frozen.adult.AHA_REFERENCE, self.frozen.adult._original.ADULT_REFERENCE])
        self.contracts['extract_report'].update(eligibility='Plain text only; no image or waveform diagnosis',
            known_limitations='Literal grounding is checked; clinical labels and interpretation still require review.')
        for name,method in SCORE_TOOLS.items():
            self.contracts[name].update(capability='calculation',uses_model=False,
                required_clinical_fields=METHOD_SPECS[method]['required_fields'],units=SCORE_UNITS,
                field_definitions=SCORE_FIELDS,eligibility=METHOD_SPECS[method],
                source_references=METHOD_SPECS[method]['source_references'])
        self.contracts['calculate_hcm_af']['known_limitations'] = (
            'HCM-AF has published development/validation and subsequent external validation (see source_references). '
            'validation_status describes only Provoke implementation checks; its independent clinical evaluation is pending. '
            'Published method validation does not establish universal applicability or an anticoagulation indication.')
        self.contracts['interpret_genetic_result'].update(capability='genetic_result',uses_model=True,
            known_limitations='Report classification is preserved, not independently reclassified. Literal values/references are checked; genetic medical interpretation requires clinical review.')
        for name, capability in {'extract_report': 'patient_data', 'search_evidence': 'evidence',
            'read_source': 'original_source', 'calculate_adult': 'calculation',
            'match_source_conditions': 'source_conditions', 'compare_observations': 'longitudinal'}.items():
            self.contracts[name].update(capability=capability, uses_model=name in ('extract_report', 'match_source_conditions'))
        self.contracts['match_source_conditions']['known_limitations'] = 'Condition semantics/completeness are model-extracted; exact quotes/scalar matches do not certify guideline support or treatment eligibility.'
        self.contracts['compare_observations']['known_limitations'] = 'Numerical comparability only; no inferred disease progression or cross-modality equivalence.'
        evidence_schema = {'type': 'array', 'items': {'type': 'object',
            'required': ['evidence_id', 'source_id', 'original_text', 'pdf_pages', 'source_sha256'],
            'properties': {'evidence_id': {'type': 'string'}, 'source_id': {'type': 'string'}, 'original_text': {'type': 'string'},
                'pdf_pages': {'type': 'array', 'items': {'type': 'integer', 'minimum': 1}}, 'source_sha256': {'type': 'string'}}}}
        fields = {'search_evidence': {'evidence': evidence_schema, 'coverage': {'type': 'object'}},
                  'read_source': {'evidence': evidence_schema, 'coverage': {'type': 'object'}},
                  'calculate_adult': {'risk_5yr_percent': {'type': 'number', 'minimum': 0, 'maximum': 100},
                      'effective_arguments': {'type': 'object'}, 'dependencies': {'type': 'object'}, 'formula_executed': {'type': 'boolean'}},
                  'match_source_conditions': {'conditions': {'type': 'array'}, 'rejected': {'type': 'array'},
                    'unresolved': {'type': 'array'}, 'automatic_treatment_eligibility': {'const': False}, 'source_metadata': {'type': 'object'}},
                  'compare_observations': {'observations': {'type': 'array'}, 'comparisons': {'type': 'array'},
                    'dependencies': {'type': 'object'}, 'interpretation_limit': {'type': 'string'}},
                  'extract_report': {'facts': {'type': 'array', 'items': Extraction.model_json_schema()['properties']['facts']['items']},
                      'source_ids': {'type': 'array', 'items': {'type': 'string'}}, 'raw_observations': {'type': 'array'}, 'rejected': {'type': 'array'}}}
        for name, properties in fields.items():
            schema = copy.deepcopy(common['output_schema'])
            schema['properties'].update(properties)
            if name == 'extract_report':
                schema['$defs'] = Extraction.model_json_schema()['$defs']
            self.contracts[name]['output_schema'] = schema

    def validate_arguments(self, name: str, arguments: dict, state: dict) -> dict | None:
        if name not in self.schemas:
            raise ToolInputError('Unregistered tool')
        schema = self.schemas[name]['function']['parameters']
        try:
            _json_value(arguments)
            _check_arguments(arguments, schema)
        except ValueError as exc:
            raise ToolInputError(str(exc)) from exc

        if getattr(self.corpus,'evidence_flow',False) and name in ('search_evidence','read_source'):
            from evidence_plan import validate_links
            try:validate_links(state,arguments.get('need_ids',[]))
            except ValueError as exc:raise ToolInputError(str(exc)) from exc
        if name in SCORE_TOOLS and arguments['subject_id'] != state['patient_id']:
            return dict(status='invalid_input', error='Only the index patient can be scored.')
        if name == 'calculate_adult' and arguments['subject_id'] != state['patient_id']:
            return dict(status='invalid_input', error='Only the index patient can be scored in this workflow.')
        if name in ('compare_observations', 'match_source_conditions') and arguments['subject_id'] not in (
                {state['patient_id']} | {f['subject_id'] for f in state['facts']}):
            return dict(status='invalid_input', error='Unknown subject ID')
        if name == 'interpret_genetic_result' and arguments['subject_id'] != state['patient_id']:
            return dict(status='invalid_input', error_code='source_object_mismatch', error='Only the registered index patient can be analyzed.')
        return None

    def invoke(self, name: str, arguments: dict, state: dict, request: Callable) -> dict:
        invalid = self.validate_arguments(name, arguments, state)
        if invalid:
            return invalid

        def execute(**kwargs):
            if name == 'calculate_adult' or name in SCORE_TOOLS:
                inputs = self.input_status(name,state)
                if inputs.get('unprocessed_observations'):
                    return dict(status='insufficient_data',missing_inputs=sorted({f['field'] for f in inputs['unprocessed_observations']}),
                        effective_arguments=inputs['values'],dependencies=inputs['dependencies'],formula_executed=False,
                        reason='Provided observations remain unprocessed; this is not missing user data.')
            if name in SCORE_TOOLS:
                values, dependencies = inputs['values'], inputs['dependencies']
                result=calculate(SCORE_TOOLS[name],values)
                result.update(effective_arguments=values,dependencies=dependencies,formula_executed=result['status']=='ok')
                return result
            if name=='interpret_genetic_result':return self.genetics(kwargs,state,request)
            if name in ('compare_observations', 'match_source_conditions'):
                if name == 'compare_observations':
                    return compare_observations(state['facts'], kwargs['subject_id'], kwargs['fields'])
                return self.match(kwargs, state, request)
            if name == 'extract_report':
                return self.extract(kwargs['source_ids'], state, request,kwargs.get('fields'))
            if name == 'calculate_adult':
                payload, dependencies, gaps = calculator_inputs(state['facts'], state['patient_id'], state['sources'])
                if gaps and payload.get('prior_cardiac_arrest_or_sustained_vt_vf') is not True and not (payload.get('age_years') is not None and payload['age_years'] < self.frozen.adult._RANGES['age_years'][0]):
                    return {'status': 'insufficient_data', 'missing_inputs': gaps,
                            'effective_arguments': payload, 'dependencies': dependencies, 'formula_executed': False}
                result = self.frozen.adult.calculate_adult(payload)
                result.update(effective_arguments=payload, dependencies=dependencies, formula_executed=result['status'] == 'ok')
                return result
            if name == 'search_evidence':
                types = kwargs.pop('source_types', [])
                explicit=kwargs.get('source_ids')
                ids=[sid for sid in (self.corpus.sources if explicit is None else explicit)
                    if sid not in self.corpus.sources or (explicit is not None or self.corpus.sources[sid].get('retrieval_policy',{}).get('mode')!='historical_only')
                    and self.source_allowed(sid,state,explicit is not None or 'original_clinical_research' in types)]
                if explicit and not ids:return dict(status='not_applicable',reason='Requested sources are outside the current audience scope',requested_source_ids=explicit)
                return self.corpus.search(kwargs['query'],ids,types) if types else self.corpus.search(kwargs['query'],ids)
            if name=='read_source' and not self.source_allowed(kwargs['source_id'],state,True):
                return dict(status='not_applicable',reason='Original clinical research is available only for an identified doctor with a specific source need.')
            if name=='read_source':
                digest=self.corpus.sources.get(kwargs['source_id'],{}).get('sha256')
                cached=[e for e in state.get('evidence',[]) if e.get('acquisition_queries') and e['source_id']==kwargs['source_id']
                    and (digest is None or e['source_sha256']==digest) and len(e['pdf_pages'])==1
                    and e['evidence_id']==f"{e['source_id']}:pdf_page:{e['pdf_pages'][0]}" and e['pdf_pages'][0] in kwargs['pdf_pages']]
                if {e['pdf_pages'][0] for e in cached}==set(kwargs['pdf_pages']):
                    return dict(status='ok',evidence=[{k:e[k] for k in ('evidence_id','source_id','source_sha256','pdf_pages','original_text')} for e in cached],
                        coverage=dict(read=[e['evidence_id'] for e in cached],reused_saved_pages=True),omitted=[],reused=True,original_pages_acquired=0)
            # Argument validation already ran; execution faults must reach the workflow stop boundary.
            return self.corpus.read_source(kwargs['source_id'], kwargs['pdf_pages'])

        tool = StructuredTool.from_function(execute, name=name, description=self.schemas[name]['function']['description'],
                                            args_schema=self.schemas[name]['function']['parameters'], infer_schema=False, metadata=self.contracts[name])
        return tool.invoke(arguments)

    def input_status(self, name: str, state: dict) -> dict:
        if name in SCORE_TOOLS:
            values,dependencies,gaps=score_inputs(state['facts'],state['patient_id'],SCORE_TOOLS[name])
            if name == 'calculate_hcm_af' and values.get('la_diameter_method') not in (None, 'echo_parasternal_long_axis'):
                method = values['la_diameter_method']
                if re.fullmatch(r'超声(?:心动图)?|echocardiography|echo', str(method), re.I):
                    values['la_diameter_method'] = None
                    gaps = list(dict.fromkeys(gaps+['la_diameter_method']))
            rejected=[r['fact'] for t in state.get('tools',[]) if t['tool_name']=='extract_report' for r in t.get('raw_result',{}).get('rejected',[])]
            reasons={field:'provided_but_unaccepted' if any(f['field']==field and f['subject_id']==state['patient_id'] for f in rejected) else 'unknown_conflicting_or_ineligible' if any(f['field']==field and f['subject_id']==state['patient_id'] and f['active'] for f in state['facts']) else 'not_reliably_recorded' for field in gaps}
            if name == 'calculate_hcm_af' and 'la_diameter_method' in gaps and any(
                    r['reason']=='measurement_condition_unconfirmed' for t in state.get('tools', []) if t['tool_name']=='extract_report'
                    for r in t.get('raw_result', {}).get('rejected', [])):
                reasons['la_diameter_method']='condition_unconfirmed'
            return dict(values=values,dependencies=dependencies,missing_fields=gaps,unprocessed_observations=self.unprocessed_observations(state,METHOD_SPECS[SCORE_TOOLS[name]]['required_fields']),
                gap_reasons=reasons,
                required_fields=METHOD_SPECS[SCORE_TOOLS[name]]['required_fields'],method=SCORE_TOOLS[name])
        if name != 'calculate_adult':
            return {}
        values, dependencies, gaps = calculator_inputs(state['facts'], state['patient_id'], state['sources'])
        selected = [f for f in state['facts'] if f['active'] and f['subject_id'] == state['patient_id']]
        rejected = [r['fact'] for t in state.get('tools', []) if t['tool_name']=='extract_report'
            for r in t.get('raw_result', {}).get('rejected', [])]
        gap_reasons = {}
        for field in gaps:
            records = [f for f in selected if f['field']==field]
            gap_reasons[field] = ('unknown_or_conflicting' if any(f['status'] in ('unknown','conflicting') for f in records)
                else 'provided_but_ineligible_context' if records
                else 'provided_but_unaccepted' if any(f['field']==field and f['subject_id']==state['patient_id'] for f in rejected)
                else 'not_reliably_recorded')
        from tool_inputs import secondary_history
        history = secondary_history(state['facts'],state['patient_id'],state['sources'])
        return {'values': values, 'dependencies': dependencies, 'missing_fields': gaps, 'gap_reasons': gap_reasons,
            'secondary_prevention_history':history,
            'unprocessed_observations':self.unprocessed_observations(state,REQUIRED),
            'formula_fields': REQUIRED[:7], 'eligibility_fields': REQUIRED[7:],
            'required_fields': REQUIRED, 'optional_modifiers': [k for k in values if k not in REQUIRED]}

    def unprocessed_observations(self, state, fields):
        def key(f):
            value=f['value']
            if f['field'] in UNITS and type(value) in (int,float):
                value = float(value) * UNITS[f['field']].get((f.get('unit') or '').lower(),1)
            return (f.get('source_id'),f['subject_id'],f['field'],f.get('date'),f.get('condition'),type(value).__name__,value)
        processed={key(f) for f in state['facts'] if f['status'] in ('known','negated')}
        from tool_inputs import secondary_history
        history=secondary_history([f for f in state['facts'] if f.get('id')],state['patient_id'],state['sources'])
        replaced={ref for f in state['facts'] for ref in (f.get('binding') or {}).get('replaces_occurrence_ids', [])}
        pending=[];order={s['id']:i for i,s in enumerate(state['sources'])}
        for f in literal_candidates(state['sources'],state['patient_id'],fields):
            if (f.get('binding') or {}).get('occurrence_id') in replaced:continue
            if f['subject_id']!=state['patient_id'] or key(f) in processed:continue
            event=history['events'].get(f['field'])
            if event and event['value'] is not None and event['value']==f['value'] and any(
                e['source_id']==f['source_id'] and e['quote']==f['quote'] for e in event['evidence']):continue
            if f['field']=='lvot_gradient_mmhg' and f.get('condition') not in ('rest','Valsalva'):continue
            if f['field']=='age_years' and any(old['field']=='age_years' and old['subject_id']==f['subject_id']
                and old.get('active',True) and old['status']=='known' and old['value']==f['value'] for old in state['facts']):continue
            corrections=[old for old in state['facts'] if old.get('active',True) and old.get('update')=='correction'
                and order.get(old['source_id'],-1)>order[f['source_id']]]
            if corrections and not merge_facts([dict(f,id='pending_literal',active=True)],corrections,1)[0]['active']:continue
            pending.append(f)
        return pending

    def calculation_preparation(self, name: str, state: dict) -> dict | None:
        """Use the registered extractor and its existing per-source allowance."""
        if name not in ('calculate_adult','calculate_hcm_af'):
            return None
        inputs=self.input_status(name,state)
        sources=[sid for sid in recoverable_sources(state) if any(s['id']==sid and s['subject_id']==state['patient_id'] for s in state['sources'])]
        attempted={sid for t in state.get('tools',[]) if t['tool_name']=='extract_report'
            for sid in t.get('raw_result',{}).get('source_ids',t.get('arguments',{}).get('source_ids',[]))}
        new=[sid for sid in sources if sid not in attempted and not any(f.get('active') and f['source_id']==sid and f['status'] in ('known','negated') for f in state['facts'])]
        fields=[f for f in inputs['missing_fields'] if new or inputs['gap_reasons'][f] not in ('unknown_or_conflicting','unknown_conflicting_or_ineligible','condition_unconfirmed')]
        fields=list(dict.fromkeys(fields+[f['field'] for f in inputs['unprocessed_observations']]))
        if not fields and not new:
            return None
        if not fields:
            sources=new
            fields=inputs['required_fields']
        return dict(source_ids=sources,fields=fields) if sources else None

    def genetic_source_ids(self,state):
        sources=[s for s in state['sources'] if s['subject_id']==state['patient_id']]
        selected = literal_genetic_classification(sources, question=state.get('question'))
        if selected:
            return [selected['source_id']]
        return list(dict.fromkeys(e['source_id'] for e in genetic_entries(sources) if not e.get('classification_withdrawn'))) or [sources[-1]['id']]

    def genetic_preparation(self,arguments,state,query):
        sources=[s for s in state['sources'] if s['id'] in arguments['source_ids']]
        all_sources=[s for s in state['sources'] if s['subject_id']==arguments['subject_id']]
        if not _bound_genetic_classification(all_sources,arguments['source_ids'],arguments.get('entry_span_id'),state.get('question')):return None
        from context_pack import evidence_view
        evidence=[e for e in state['evidence'] if e.get('original_text') and self.source_allowed(e['source_id'],state)
            and e['source_id'] in self.corpus.sources and self.corpus.sources[e['source_id']].get('sha256',e['source_sha256'])==e['source_sha256']]
        if evidence_view('read_source',dict(status='ok',evidence=evidence,reused=True),self.corpus,state.get('evidence_capacity',3000) if state.get('evidence_flow') else 3000,
            self.corpus.token_count,query=query,require_match=True)['evidence']:return None
        if any(t['tool_name']=='search_evidence' and t['arguments'].get('query')==query for t in state['tools']):return None
        return dict(query=query)

    def clinical_gap(self,name,state):
        if name=='interpret_genetic_result':
            latest=next((t for t in reversed(state['tools']) if t['tool_name']==name),None)
            if latest and latest['status']=='skipped':return '本轮准备资源或重复操作限制使该项未完成；可说明原报告事实，不能声称评估完成。'
            code=(latest.get('raw_result',{}) if latest else {}).get('error_code')
            if code=='unresolved_report_mapping' and latest.get('raw_result',{}).get('mapping_reason') in GENETIC_MAPPING_GAPS:
                return GENETIC_MAPPING_GAPS[latest['raw_result']['mapping_reason']]
            return {'evidence_unavailable':'尚未取得支持本次遗传解释的原文依据。',
                'superseded_report':'所选报告已被后续分类更正替代，需使用当前报告。',
                'unresolved_report_mapping':'报告变异与完整分类尚不能唯一对应。'}.get(code,'本次遗传解释未形成可接纳的结果。')
        inputs=self.input_status(name,state)
        labels={'age_years':'评估年龄','age_at_diagnosis_years':'首诊年龄','max_wall_thickness_mm':'最大室壁厚','la_diameter_mm':'左房前后径',
            'lvot_gradient_mmhg':'静息或Valsalva流出道压差','family_history_scd':'家族猝死病史','nsvt':'非持续性室速记录','unexplained_syncope':'不明原因晕厥病史',
            'prior_cardiac_arrest_or_sustained_vt_vf':'骤停或持续性室性心律失常病史','syndromic_or_metabolic_hcm':'病因适用性',
            'competitive_athlete':'竞技活动情况','prior_septal_reduction':'既往室间隔减容','nyha_class':'当前心功能分级','prior_af':'既往房颤病史',
            'hcm_diagnosis':'HCM诊断','la_diameter_method':'左房径测量方法'}
        fields=list(dict.fromkeys(inputs.get('missing_fields',[])+[f['field'] for f in inputs.get('unprocessed_observations',[])]))
        if not fields:return '本项工作未形成当前有效结果，保留适用性或执行限制。'
        gaps=[]
        for field in fields:
            if field == 'prior_cardiac_arrest_or_sustained_vt_vf':
                events=inputs['secondary_prevention_history']['events']
                names={'prior_cardiac_arrest':'既往心脏骤停','prior_sustained_vt':'既往持续性室速','prior_vf':'既往室颤（VF）'}
                denied=[names[k] for k,e in events.items() if e['status']=='negated']
                confirmed=[names[k] for k,e in events.items() if e['status']=='known']
                missing=[names[k]+('：记录冲突' if e['status']=='conflicting' else '：历史覆盖范围待确认' if e['reason']=='history_range_unconfirmed' else '：尚未独立确认') for k,e in events.items() if e['value'] is None]
                gaps.append('；'.join(([('已否认'+ '、'.join(denied))] if denied else [])+
                    ([('已确认'+ '、'.join(confirmed))] if confirmed else [])+missing))
                continue
            reason=inputs.get('gap_reasons',{}).get(field,'provided_but_unprocessed')
            kind='已提供但尚未完成核实整理' if reason.startswith('provided') else '未知、冲突或条件未确认' if reason.startswith('unknown') else '尚无可核实记录'
            gaps.append(labels.get(field,'该项资料')+'：'+('已给左房径，但胸骨旁长轴测量条件尚未确认' if field=='la_diameter_method' and name=='calculate_hcm_af' and inputs.get('values',{}).get('la_diameter_mm') is not None else kind))
        return '；'.join(gaps)+'。'

    def refresh_dependencies(self, state: dict) -> None:
        state['calculations'] = invalidate_calculations(state['calculations'], state['facts'], state['patient_id'], state['sources'])

    def source_allowed(self, source_id, state, explicit=True):
        source=self.corpus.sources.get(source_id,{})
        return source.get('source_type')!='original_clinical_research' or state.get('audience')=='doctor' and explicit

    def genetics(self,arguments,state,request):
        if arguments['subject_id']!=state['patient_id']:return dict(status='invalid_input',error_code='source_object_mismatch',error='Only the registered index patient can be analyzed.')
        sources=[s for s in state['sources'] if s['id'] in arguments['source_ids']]
        if len(sources)!=len(arguments['source_ids']) or any(s['subject_id']!=arguments['subject_id'] for s in sources):
            return dict(status='invalid_input',error_code='source_object_mismatch',error='Unknown source or mismatched patient object')
        ids=set(arguments.get('evidence_ids') or [])
        evidence=list({e['evidence_id']:e for e in state['evidence'] if (not ids or e['evidence_id'] in ids) and self.source_allowed(e['source_id'],state)
            and e['source_id'] in self.corpus.sources and self.corpus.sources[e['source_id']].get('sha256',e['source_sha256'])==e['source_sha256']}.values())
        if ids and len(evidence)!=len(ids):
            return dict(status='invalid_input',error_code='evidence_unavailable',error='Only actually submitted, audience-appropriate originals are allowed.')
        if not evidence:return dict(status='insufficient_data',error_code='evidence_unavailable',missing_fields=['evidence'],reason='Required medical originals were not acquired; dependent interpretation remains unfinished.')
        from context_pack import evidence_view
        query=('\n'.join(state.get('task',{}).get('goals') or [])+'\n'+state.get('question','')).strip()[:600]
        evidence=evidence_view('read_source',dict(status='ok',evidence=evidence,reused=True),self.corpus,state.get('evidence_capacity',3000) if state.get('evidence_flow') else 3000,self.corpus.token_count,
            query=query,require_match=not ids)['evidence']
        if not evidence:return dict(status='insufficient_data',error_code='evidence_unavailable',missing_fields=['evidence'],reason='No complete relevant original fits the existing view budget.')
        ids={e['evidence_id'] for e in evidence}
        for e in evidence:
            if not any(old['evidence_id']==e['evidence_id'] for old in state['evidence']):state['evidence'].append(copy.deepcopy(e))
        all_sources = [s for s in state['sources'] if s['subject_id']==arguments['subject_id']]
        classification = _bound_genetic_classification(all_sources, arguments['source_ids'], arguments.get('entry_span_id'), state.get('question'))
        if classification is None:
            entries=genetic_entries(all_sources)
            text='\n'.join(s['text'] for s in sources)
            classes={v for e in entries for v in ([e['normalized_classification']] if e['normalized_classification'] is not None else e.get('classification_alternatives',[]))}
            missing=bool(re.search(r'(?:没有|未|没)(?:看到|注明|标注|写明|说明).{0,40}(?:分类|分级)|(?:分类|分级).{0,8}(?:未注明|未知|不明)',text))
            mapping_reason=('withdrawn_classification' if any(e.get('classification_withdrawn') for e in entries) else
                'conflicting_classifications' if len(classes)>1 else
                'multiple_report_entries' if len(entries)>1 else
                'classification_not_provided' if missing else
                'unresolved_classification' if entries else 'report_statement_unrecognized')
            return dict(status='insufficient_data',error_code='unresolved_report_mapping',mapping_reason=mapping_reason,
                missing_fields=['selected_report_entry'],reason=GENETIC_MAPPING_GAPS[mapping_reason])
        if classification['subject_id'] != arguments['subject_id']:
            return dict(status='invalid_input',error_code='source_object_mismatch',error='Selected report entry belongs to another person.')
        if any(classification['entry_id'] in e['supersedes_entry_ids'] for e in genetic_entries(
                [s for s in state['sources'] if s['subject_id']==arguments['subject_id']])):
            return dict(status='insufficient_data',error_code='superseded_report',missing_fields=['current_report_classification'],
                        reason='Selected entry has an explicit newer classification; other entries are retained.')
        clinical_facts = [f for subject in {state['patient_id']} | {f['subject_id'] for f in state['facts']}
            for f in clinical_view(state['facts'], subject)]
        fact_ids = {i for f in clinical_facts for i in f.get('contributing_fact_ids', [f['id']])}
        context_sources = [s for s in state['sources'] if s['id'] not in arguments['source_ids']]
        messages=[SystemMessage(content='依据当前问题，一次完成相关的遗传报告临床解释，只返回GeneticInterpretation；不机械展开未涉及的家属或生育问题。'
            'reports与context_sources按提供顺序保留用户原始资料及历史版本，以当前问题和明确更正处理有关更新；current_clinical_facts/other_subject_facts是现有当前记录，history中的助手文字只是既往回答，不补作患者事实；medical_originals是实际取得的医学依据。'
            '完整原分类由程序携带并附回，不返回report_classification；其余字段只属于report_classifications中的所选条目，不能借用同报告其他条目。'
            '先按report_classifications保留本次所问的原报告分类，再结合家属同位点检测与表型，依据medical_originals解释当前用途及改变建议的条件。'
            '没有HGVS限制位点身份和独立致病性核验，不自动否定已提供分类的家庭用途；不在本任务内重分类。未知仍填null，用户转述注明来源。'
            '结合报告分类、基因与疾病关系、本人表型和实际依据解释病因支持程度；缺少基因层面依据就限定这一判断，原分类本身不证明所有临床结论。'
            '先分别解释问题中每项检测的目的：先证者病因检测是在寻找能解释疾病的遗传原因，家属靶向检测是检查是否携带所选家族变异，家系研究是为变异分类补证据；临床筛查评估是否出现疾病表型。再说明本次结果对所问对象的实际作用和限制。'
            'personal_meaning保留已确诊本人的管理背景；family_meaning保留相应亲属的表型和家族检测条件。亲属的迟发疾病筛查间隔不代替已确诊本人的随访。'
            'P/LP与VUS的用途分别按医学原文判断；保留可能致病原名不意味着将其家庭用途降为VUS。区分传递变异与发生疾病、当前心脏检查正常与排除遗传风险、针对家族变异的阴性与未发现明确致病变异。'
            '每项重要personal_meaning/family_meaning的text应就近表达相关对象、用途、成立条件及不确定性，不能把决定性前提仅放在远处limitations。引用实际支持该用途的evidence_ids，事实编号fact_refs选填且只用本次供给的当前编号。'
            '保留原文的人群、目的、条件、例外、推荐/证据等级及版本；用途不确定不改写为无获益或禁止，引用存在不代表结论受支持。'
            '未知不写阴性，不增添亲属病史，不从助手前答补事实。局部缺口只限制依赖它的结论，说明重要未知及有目的的下一步；无需等待所有家属资料才能解释本人报告。'
            '不能据基因预测个人猝死概率，不伪造数据库查询或专业会诊。'),
            HumanMessage(content=json.dumps(dict(subject_id=arguments['subject_id'],question=state.get('question',''),
                history=[dict(role=h['role'],content=h.get('delivered_answer',h['content'])) for h in state.get('history',[])[-16:]],
                reports=sorted(sources,key=lambda s:s['id']!=classification['source_id']),report_classifications=[classification],
                current_clinical_facts=[f for f in clinical_facts if f['subject_id']==state['patient_id']],
                other_subject_facts=[f for f in clinical_facts if f['subject_id']!=state['patient_id']],
                context_sources=context_sources,medical_originals=evidence),ensure_ascii=False))]
        from langchain_core.utils.function_calling import convert_to_openai_tool
        schema=convert_to_openai_tool(GeneticInterpretation)
        finding_schema=schema['function']['parameters']['properties']['reported_findings']['items']
        finding_schema['properties']['source_id']['enum']=[classification['source_id']]
        finding_schema['properties'].pop('report_classification')
        finding_schema['required']=[k for k in finding_schema['required'] if k!='report_classification']
        reply=request(state,'genetics',messages,[schema])
        if reply is None:return dict(status='failed',error_code='request_unavailable',reason='Genetic interpretation model request not completed')
        ids &= set(reply.response_metadata.get('submitted_evidence_ids', ids))
        if len(reply.tool_calls)!=1 or reply.tool_calls[0]['name']!='GeneticInterpretation':return dict(status='invalid_input',error_code='invalid_response',error='Exactly one GeneticInterpretation required')
        try:data=GeneticInterpretation.model_validate(reply.tool_calls[0]['args']).model_dump()
        except ValueError as exc:return dict(status='invalid_input',error_code='structure_validation_failed',error=str(exc),rejected=copy.deepcopy(reply.tool_calls[0]['args']))
        if len(data['reported_findings'])!=1:
            return dict(status='invalid_input',error_code='unresolved_report_mapping',error='Exactly one finding must bind the unique original classification',rejected=copy.deepcopy(reply.tool_calls[0]['args']))
        for finding in data['reported_findings']:
            source=next((s for s in sources if s['id']==finding['source_id']),None)
            text = source['text'][classification['entry_start']:classification['entry_end']] if source else ''
            if source is None or source['id'] != classification['source_id'] or any(value is not None and
                    (not value.strip() or value not in text and value != classification['reported_fields'].get(key))
                    for key,value in finding.items() if key not in ('source_id','report_classification')):
                return dict(status='invalid_input',error_code='literal_field_mismatch',error='Reported variant field is not literal source content',rejected=copy.deepcopy(reply.tool_calls[0]['args']))
            if finding['report_classification'] is not None and finding['report_classification']!=classification['report_classification']:
                return dict(status='invalid_input',error_code='classification_mismatch',error='Report classification must preserve its complete literal field span, not a substring',rejected=copy.deepcopy(reply.tool_calls[0]['args']))
            for key,value in classification['reported_fields'].items():
                if finding[key] is None:
                    finding[key] = value
            finding.update(report_classification=classification['report_classification'],classification_origin='program_source_literal',
                classification_span={k:v for k,v in classification.items() if k!='report_classification'})
            finding.update(reported_variant_aliases=classification['reported_variant_aliases'], variant_identity_verified=False)
            finding['report_date']=source.get('date')
        if not data['reported_findings'] or any(not set(p['evidence_ids'])<=ids or not p['evidence_ids'] for p in data['personal_meaning']+data['family_meaning']):
            return dict(status='invalid_input',error_code='invalid_medical_reference',error='Missing findings or invalid medical reference',rejected=copy.deepcopy(reply.tool_calls[0]['args']))
        if any(not set(p['fact_refs']) <= fact_ids for p in data['personal_meaning']+data['family_meaning']):
            return dict(status='invalid_input',error_code='invalid_clinical_reference',error='Clinical fact reference is not current supplied data',
                rejected=copy.deepcopy(reply.tool_calls[0]['args']))
        facts=[f for f in state['facts'] if f['id'] in fact_ids and f['status'] in ('known','negated')]
        return dict(data,status='partial' if data['unresolved'] or any(f[k] is None for f in data['reported_findings'] for k in ('gene','variant','zygosity','report_classification')) else 'ok',
            subject_id=state['patient_id'],source_ids=arguments['source_ids'],evidence_ids=sorted(ids),
            dependencies={f['id']:f['id'] for f in facts},variant_reclassification=False,interpretation_contract='clinical_context_v2',
            context_source_ids=[s['id'] for s in state['sources']],context_fact_ids=sorted(fact_ids),
            question_subject_id=state.get('task',{}).get('subject_id'),
            interpretation_scope='reported_classification' if any(f['variant'] is None for f in data['reported_findings']) else 'reported_variant',
            interpretation_limit='Reported classification and bounded interpretation, not independent pathogenicity reassessment, clinical certification or personal SCD prediction.')

    def match(self, arguments: dict, state: dict, request: Callable) -> dict:
        ids = set(arguments['evidence_ids'])
        evidence = list({e['evidence_id']: e for e in state['evidence'] if e['evidence_id'] in ids}.values())
        if len(evidence) != len(ids) or not ids <= set(state.get('context_evidence_ids', [])):
            return {'status': 'invalid_input', 'error': 'Only actually submitted evidence IDs are allowed'}
        messages = [SystemMessage(content='从提供的原文提取与当前咨询相关的条件。只返回ConditionExtraction。'
            '每条quote、predicate.quote、exceptions和limitations必须逐字来自原文。保留推荐的条件、限制、例外和不确定性。'
            '不能根据患者资料反向编写指南条件；不能把OR改成AND；复杂逻辑、未编码的要求、例外及其关联均记入limitations或unresolved。'
            'predicates仅用可直接核对的原文标量条件，对应患者事实中相同含义的field、单位、测量条件及治疗时态；没有可靠对应则留空。'
            '医学主张的正确性仍待临床复核；不得自动推荐或处方。'), HumanMessage(content=json.dumps({
                'task_question': arguments['question'], 'subject_id': arguments['subject_id'],
                'patient_facts': [f for f in state['facts'] if f['subject_id'] == arguments['subject_id'] and f['active']],
                'submitted_source_views': evidence}, ensure_ascii=False))]
        reply = request(state, 'conditions', messages, [ConditionExtraction])
        if reply is None:
            return {'status': 'failed', 'error': 'Source condition extraction unavailable'}
        if len(reply.tool_calls) != 1 or reply.tool_calls[0]['name'] != 'ConditionExtraction':
            return {'status': 'invalid_input', 'error': 'Exactly one ConditionExtraction required'}
        extraction = ConditionExtraction.model_validate(reply.tool_calls[0]['args']).model_dump()
        result = match_conditions(extraction['conditions'], evidence, state['facts'], arguments['subject_id'])
        result.update(unresolved=extraction['unresolved'], evidence_ids=list(ids), subject_id=arguments['subject_id'],
            source_metadata={e['source_id']: source_metadata(self.corpus.sources[e['source_id']]) for e in evidence})
        return result

    def extract(self, source_ids: list[str], state: dict, request: Callable, fields=None) -> dict:
        sources = [s for s in state['sources'] if s['id'] in source_ids]
        if len(sources) != len(source_ids) or not set(source_ids) <= set(recoverable_sources(state)):
            return {'status': 'invalid_input', 'error': 'Only pending source IDs are allowed; attempted is not completed.'}
        # Patient-data extraction must not omit pending self-report while reading reports.
        sources += [s for s in state['sources'] if s['id'] not in source_ids
                    and s['id'] in recoverable_sources(state) and s.get('kind') == 'user']
        source_ids = [s['id'] for s in sources]
        requested_fields = copy.deepcopy(fields)
        calculation_fields_added = False
        if state.get('calculation_preparation_enabled') and state.get('task',{}).get('subject_id')==state['patient_id']:
            for name in state['task'].get('required_work') or []:
                preparation = self.calculation_preparation(name,state)
                if preparation and set(preparation['source_ids']) & set(source_ids):
                    fields = list(dict.fromkeys((fields or [])+preparation['fields']))
                    calculation_fields_added = True
        instruction = ('提取已明确陈述的临床事实，不能推断未述事实。选择给定原文短段编号，记录字段、原始数值与单位和状态。'
            '来源身份、对象、日期、模态和逐字引文由程序按短段绑定，不自行填写；不同对象分别选原文，不混合本人和家属。'
            '字符串value逐字取自原文，不翻译、不改写；user来源只表示用户自述，报告来源只表示报告记载。'
            'known为确定事实，否定布尔值用negated/false，未知与冲突为null；原文明确撤回或核对修正原记录时才用correction，不能自行取舍矛盾。'
            '同日期同条件相互矛盾不能自行取舍，不同日期分别保留。静息/乏氏/运动LVOT条件分别用rest/Valsalva/exercise。'
            '所需观察保留模态与条件，不能把不同检查混为同一测量。'
            '药物/手术记录须分current/planned/prior；计划不等于已接受治疗。'
            '计算字段及定义见元数据，其他报告观察可用清晰snake_case字段。仅记录文本已经明确确认的计算条件，'
            'NSVT、家族猝死等未确认定义不得擅判。优先选择给定且足以支持该项的最短span_id，quote可省略，程序取回该段原文；不要手工拼接日期或加入省略号。'
            '同一短段有多个指标时仍分别记录，保留否定和限定词。恢复请求只处理尚未接纳的必要项目，已接纳资料不必重提。')
        instruction='只核实当前操作所需的项目及本轮补充或更新，不追求提取整份报告。'+instruction
        field_metadata = dict(_CATALOG['tools'][2]['function_schema']['function']['parameters']['properties'],age_at_presentation_years=dict(description=SCORE_FIELDS['age_at_presentation_years'],canonical_unit='years'),
            **{field:dict(description=SCORE_FIELDS.get(field,field),canonical_unit=SCORE_UNITS.get(field)) for spec in METHOD_SPECS.values() for field in spec['required_fields']})
        from toolbox import HISTORY_LABELS, SECONDARY_HISTORY
        if fields and SECONDARY_HISTORY in fields:
            fields=list(dict.fromkeys(list(fields)+list(HISTORY_LABELS)))
        if calculation_fields_added and len(fields)>40:
            return dict(status='invalid_input',error='Effective extraction fields exceed the existing 40-field limit',
                        source_ids=source_ids,extraction_passes=0,requested_fields=fields)
        field_metadata.update({k:dict(description=v) for k,v in {
            'prior_cardiac_arrest':'既往心脏骤停；只记录原文实际否认或确认的事件，保留历史范围。',
            'prior_sustained_vt':'既往持续性室速；不由骤停阴性推断，不把非持续性室速混入。',
            'prior_vf':'既往室颤；未提及不等于阴性。完整医师病史中的无持续性室性心律失常可按已审定关系覆盖，原文不得改写。'
        }.items()})
        messages = [SystemMessage(content=instruction), HumanMessage(content=json.dumps({
            'requested_fields':fields or [],
            'patient_id': state['patient_id'],
            'sources': [{k:v for k,v in s.items() if k!='text'} for s in sources],
            'literal_spans': source_spans(sources),
            'accepted_facts': [f for f in state.get('facts', []) if f['active'] and f['source_id'] in source_ids],
            'recovery_targets': [r for t in state.get('tools', []) if t['tool_name']=='extract_report' for r in t.get('raw_result', {}).get('rejected', []) if r['fact']['source_id'] in source_ids],
            'calculator_fields': {k:field_metadata.get(k,dict(description=k)) for k in fields} if fields else field_metadata}, ensure_ascii=False))]
        from langchain_core.utils.function_calling import convert_to_openai_tool
        schema=convert_to_openai_tool(Extraction)
        fact_schema=schema['function']['parameters']['properties']['facts']['items']
        for key in ('source_id','subject_id','date','modality','quote','binding'):
            fact_schema['properties'].pop(key,None)
        fact_schema['required']=[k for k in fact_schema['required'] if k in fact_schema['properties']]
        fact_schema['required'].append('span_id')
        fact_schema['properties']['span_id']=dict(type='string',enum=[s['id'] for s in source_spans(sources)])
        if fields:fact_schema['properties']['field']=dict(type='string',enum=fields)
        def parse(reply):
            data=copy.deepcopy(reply.tool_calls[0]['args'])
            if not isinstance(data.get('facts'),list) or any(not isinstance(p,dict) for p in data['facts']):
                raise ValueError('facts must be a list of fact objects')
            if any('binding' in p for p in data['facts']):
                raise ValueError('Source binding is program-owned')
            data['facts']=[ground_fact(p,sources,state['patient_id']) if 'source_id' not in p else p for p in data['facts']]
            if fields and any(p['field'] not in fields for p in data['facts']):
                raise ValueError('Extraction contains fields outside the requested operation')
            return Extraction.model_validate(data).model_dump()['facts']
        remaining_passes=min(2-sum(t.get('raw_result',{}).get('extraction_passes',1) for t in state.get('tools',[]) if t['tool_name']=='extract_report' and sid in t.get('raw_result',{}).get('source_ids',t.get('arguments',{}).get('source_ids',[]))) for sid in source_ids)
        passes=1
        def failure(status,error):return dict(status=status,error=error,source_ids=source_ids,extraction_passes=passes)
        reply = request(state, 'extraction', messages, [schema])
        if reply is None:
            return failure('failed','Extraction model request failed or budget exhausted')
        if len(reply.tool_calls) != 1 or reply.tool_calls[0]['name'] != 'Extraction':
            return failure('invalid_input','Exactly one Extraction result required')
        try:
            proposals = parse(reply)
        except (ValueError,KeyError,TypeError) as exc:
            if passes>=remaining_passes:return failure('invalid_input',str(exc))
            messages.append(HumanMessage(content='结构校验失败（数据，不是医学事实）：' + str(exc) +
                '。保留原文事实，仅按给定Schema重新提交Extraction。此为唯一一次有记录的结构修正。'))
            passes+=1
            reply = request(state, 'extraction_schema_correction', messages, [schema])
            if reply is None or len(reply.tool_calls) != 1 or reply.tool_calls[0]['name'] != 'Extraction':
                return failure('invalid_input','Structured extraction correction failed')
            try:proposals=parse(reply)
            except (ValueError,KeyError,TypeError) as exc:return failure('invalid_input',str(exc))
        accepted, rejected = [], []
        for proposal in proposals:
            proposal = locate_fact(proposal, sources, state['patient_id'])
            reason = validate_fact(proposal, sources, state['patient_id'])
            if not reason and proposal['field'] == 'la_diameter_method' and type(proposal['value']) is str and re.fullmatch(
                    r'(?:超声(?:心动图)?|echocardiography|echo)(?:左房(?:前后)?径)?', proposal['value'], re.I):
                rejected.append(dict(fact=proposal, reason='measurement_condition_unconfirmed'))
                accepted.append(dict(proposal, value=None, status='unknown'))
                continue
            (rejected if reason else accepted).append({'fact': proposal, 'reason': reason} if reason else proposal)
            if reason in ('uncertain_source', 'unconfirmed_correction', 'numeric_value_not_in_quote',
                          'unsupported_unit_for_field', 'value_not_bound_to_field_or_correction'):
                unknown = dict(proposal, value=None, status='unknown')
                if reason == 'unconfirmed_correction':
                    unknown['update'] = 'new'
                if validate_fact(unknown, sources, state['patient_id']) is None:
                    accepted.append(unknown)
        program_candidates = literal_candidates(sources, state['patient_id'], fields) if fields else []
        for candidate in program_candidates:
            if candidate['field']=='age_years' and any(f['field']=='age_years' and f['subject_id']==candidate['subject_id']
                    and f['value']==candidate['value'] and f['status']=='known' for f in accepted+state.get('facts', [])):
                continue
            if not any(all(candidate.get(k) == f.get(k) for k in ('source_id','subject_id','field','value','unit','condition','date'))
                       and f['status'] in ('known','negated') for f in accepted+state.get('facts', [])):
                accepted.append(candidate)
        inventory = self.unprocessed_observations(dict(state,sources=[s for s in state['sources'] if s['id'] in source_ids],
            facts=state.get('facts',[])+accepted),fields) if fields else []
        grounded_etiology = literal_candidates(sources,state['patient_id'],['hcm_etiology']) if not fields or 'syndromic_or_metabolic_hcm' in fields or 'hcm_etiology' in fields else []
        accepted += [f for f in grounded_etiology if f not in accepted]
        positions={s['id']:s for s in source_spans(sources)}
        def recovery_identity(fact):
            span=positions.get(fact.get('span_id'))
            if fact.get('span_id'):
                if span is None or span['source_id']!=fact['source_id']:return None
                bounds=(span['start'],span['end'])
            else:
                source=next((s for s in sources if s['id']==fact['source_id']),None)
                quote=fact.get('quote','')
                if not source or not quote or source['text'].count(quote)!=1:return None
                start=source['text'].index(quote);bounds=(start,start+len(quote))
            if fact['field'] in UNITS:
                text=span['text'] if span else quote
                matches=list(re.finditer(r'-?\d+(?:\.\d+)?\s*(?:'+unit_pattern(UNITS[fact['field']])+r')',text,re.I))
                # One literal occurrence identifies a repair across nested spans, regardless of the old wrong value.
                if len(matches)!=1:return None
                bounds=(bounds[0]+matches[0].start(),bounds[0]+matches[0].end())
            return (fact['source_id'],fact['subject_id'],fact['field'],*bounds)
        grounded = {recovery_identity(f) for f in accepted if f['status'] in ('known','negated')}
        grounded.discard(None)
        accepted = [f for f in accepted if f['status'] != 'unknown' or recovery_identity(f) not in grounded]
        targets = [r for r in rejected if r['reason'] != 'measurement_condition_unconfirmed']
        known = {recovery_identity(f) for f in accepted+state.get('facts',[]) if f['status'] in ('known','negated')}
        for candidate in inventory:
            key = recovery_identity(candidate)
            if key is not None and key not in known and not any(recovery_identity(r['fact'])==key for r in targets):
                targets.append(dict(fact=candidate,reason='unprocessed_literal_observation'))
        recovery_status='not_needed'
        if targets and passes<remaining_passes:
            messages.append(HumanMessage(content=json.dumps(dict(recovery_targets=targets,
                instruction='仅恢复这些尚未接纳的项目。选能支持完整含义的真实短段；歧义、未知或冲突保持未确认，不猜测、不重提已接纳项目。'),ensure_ascii=False)))
            retry=request(state,'extraction_recovery',messages,[schema]);passes+=1
            recovery_status='unable_to_recover'
            if retry and len(retry.tool_calls)==1 and retry.tool_calls[0]['name']=='Extraction':
                try:
                    recovered=parse(retry)
                    recovery_status='completed_limited_grounding'
                    valid=[]
                    for proposal in recovered:
                        proposal=locate_fact(proposal,sources,state['patient_id'])
                        if validate_fact(proposal,sources,state['patient_id']) is None:valid.append(proposal)
                    # A repair may change its value/condition; one original occurrence must identify both sides.
                    for proposal in valid:
                        key=recovery_identity(proposal)
                        if key is None:continue
                        matching=[r for r in targets if recovery_identity(r['fact'])==key]
                        if len(matching)==1 and sum(recovery_identity(f)==key for f in valid)==1:
                            accepted=[f for f in accepted if recovery_identity(f)!=key]
                            accepted.append(proposal)
                            targets.remove(matching[0])
                            if matching[0] in rejected:rejected.remove(matching[0])
                        elif len(matching)>1 or sum(recovery_identity(f)==key for f in valid)>1:
                            recovery_status='ambiguous_recovery_target'
                except (ValueError,KeyError,TypeError) as exc:
                    recovery_status='invalid_recovery: '+str(exc)
        unprocessed=[r for r in targets if r['reason']=='unprocessed_literal_observation']
        accepted = [bind_replacements(f, state.get('facts', []), state['sources'], state['patient_id']) for f in accepted]
        replaced = {ref for f in state.get('facts', [])+accepted for ref in (f.get('binding') or {}).get('replaces_occurrence_ids', [])}
        accepted = [f for f in accepted if (f.get('binding') or {}).get('occurrence_id') not in replaced]
        return {'status': 'partial' if rejected or unprocessed else 'ok', 'facts': accepted, 'rejected': rejected, 'unprocessed_observations':unprocessed,
                'program_grounded_fields':sorted({f['field'] for f in program_candidates+grounded_etiology}), 'extraction_passes':passes,'recovery_status':recovery_status,
                'raw_observations': raw_observations(sources),
                'source_ids': source_ids,
                'action_requested_fields': requested_fields,
                'requested_fields':fields or [],
                'completed_source_ids': [] if fields else [sid for sid in source_ids if not any(r['fact']['source_id']==sid for r in rejected+unprocessed)],
                'validation': 'literal_grounding_only_clinical_review_pending'}
