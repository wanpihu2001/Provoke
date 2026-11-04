"""Adult calculator input adapter; the general observation store keeps all contexts."""
import copy
import re
import hashlib
import json
import unicodedata
from clinical_state import UNITS, REQUIRED
from toolbox import _PARAMETERS
from toolbox import SECONDARY_HISTORY, HISTORY_LABELS

SCORE_TOOLS={'calculate_hcm_af':'hcm_af','calculate_risk_kids':'hcm_risk_kids'}


def method_value(field,value,literal_span=False):
    """Normalize only source-grounded, method-defined measurement/reference names."""
    if not isinstance(value,str):return value
    if field == 'hcm_etiology':
        pattern = r'(?:已|明确)?确诊(?:为)?(?:肌节相关|肌节性)(?:HCM|肥厚型心肌病)'
        return 'sarcomeric' if (re.search(pattern,value,re.I) if literal_span else re.fullmatch(pattern,value.strip(),re.I)) else value
    if field=='nyha_class':
        text=unicodedata.normalize('NFKC',value).strip()
        grade=r'(IV|III|II|I|[1-4])(?![A-Za-z0-9.])\s*(?:级|class)?'
        label=r'(?:NYHA|心功能分级)\s*(?:为|是|:|=)?\s*'
        if literal_span:
            matches=list(re.finditer(label+grade,text,re.I))
            ordinal=matches[0] if len(matches)==1 else None
            if ordinal and (re.search(r'(?:至少|至多|不低于|不高于)\s*$',text[:ordinal.start()]) or
                    re.match(r'\s*(?:以上|以下|及以上|及以下)',text[ordinal.end():])):ordinal=None
            # A range or alternative is not a single class, even when its first endpoint matches.
            if ordinal and re.match(r'\s*[-–—~/至到或及和与、,，]\s*(?:NYHA\s*)?'+grade,text[ordinal.end():],re.I):ordinal=None
        else:
            ordinal=re.fullmatch(r'(?:'+label+r')?'+grade,text,re.I)
        return {'I':1,'II':2,'III':3,'IV':4,'1':1,'2':2,'3':3,'4':4}[ordinal[1].upper()] if ordinal else value
    patterns={
        'la_diameter_method':(r'(?:超声(?:心动图)?(?:的|从|在|于)?)?胸骨旁长轴(?:切面)?(?:左房(?:前后)?径)?(?:测量)?','echo_parasternal_long_axis'),
        'lvot_gradient_method':(r'(?:最大)?(?:静息(?:和|或|/))?(?:Valsalva|瓦氏动作|乏氏(?:动作)?)(?:连续波)?(?:多普勒)?(?:测量|压差)?|静息(?:连续波)?(?:多普勒)?(?:测量|压差)?','rest_or_valsalva'),
        'max_wall_thickness_z_reference':(r'Lopez(?:等)?\s*2017(?:年)?(?:\s*Pediatric Heart Network)?(?:参考)?','lopez_2017'),
        'la_diameter_z_reference':(r'Neilan(?:等)?\s*2009(?:年)?(?:参考)?','neilan_2009')}
    if field in patterns:
        pattern,canonical=patterns[field]
        match=re.search(pattern,value,re.I) if literal_span else re.fullmatch(pattern,value.strip(),re.I)
        if match:return canonical
    return value


def score_inputs(facts: list[dict], subject_id: str, method: str) -> tuple:
    """Same grounded records; each method keeps its own fields, units and contexts."""
    from clinical_scores import METHOD_SPECS,UNITS as SCORE_UNITS
    from clinical_context import clinical_view,normalized_value
    rows=clinical_view(facts,subject_id);values={};dependencies={}
    for field in METHOD_SPECS[method]['required_fields']:
        candidates=[f for f in rows if f['field']==field]
        if field=='lvot_gradient_mmhg':candidates=[f for f in candidates if f.get('condition') in ('rest','Valsalva')]
        dates={f.get('date') for f in candidates}
        if candidates and not (None in dates and len(dates)>1):
            latest=max(f.get('date') or '' for f in candidates)
            candidates=[f for f in candidates if (f.get('date') or '')==latest]
            if any(f['status'] not in ('known','negated') for f in candidates):candidates=[]
        elif candidates:candidates=[]
        if field=='lvot_gradient_mmhg' and candidates:
            candidates=[max(candidates,key=lambda f:f['value'])]
        resolved=[]
        for f in candidates:
            value,unit=normalized_value(f)
            value=method_value(field,value)
            expected=SCORE_UNITS.get(field)
            if expected=='z_score' and (f.get('unit') or '').lower() in ('z','z_score','sd','标准差'):unit='z_score'
            if expected=='class' and ((f.get('unit') or '').lower() in ('class','级') or
                    type(f['value']) is str and type(value) is int and
                    method_value(field,f.get('quote',''),literal_span=True)==value):unit='class'
            if expected and unit!=expected:continue
            resolved.append((value,f))
        values[field]=None
        if resolved and len({str(v) for v,f in resolved})==1:
            value,f=resolved[-1];values[field]=value;dependencies[field]=f['id']
            if field=='nyha_class' and type(value) in (int,float) and float(value).is_integer():values[field]=int(value)
    if method=='hcm_risk_kids' and values.get('hcm_presentation_before_one_year') is None:
        presented=[f for f in rows if f['field']=='age_at_presentation_years' and f['status']=='known']
        if presented and len({str(normalized_value(f)) for f in presented})==1:
            value,unit=normalized_value(presented[-1])
            if type(value) in (float,int) and unit=='years' and value>=0:
                values['hcm_presentation_before_one_year']=value<1
                dependencies['hcm_presentation_before_one_year']=presented[-1]['id']
    return values,dependencies,[f for f in METHOD_SPECS[method]['required_fields'] if values.get(f) is None]


def current_facts(facts: list[dict], subject_id: str) -> dict[str, dict]:
    groups, selected = {}, {}
    for item in facts:
        if not item['active'] or item['subject_id'] != subject_id:
            continue
        if item['field'] == 'prior_septal_reduction' and item.get('treatment_phase') == 'planned':
            continue
        if item['field'] == 'lvot_gradient_mmhg' and item.get('condition') not in ('rest', 'Valsalva'):
            continue
        groups.setdefault(item['field'], []).append(item)
    for field, items in groups.items():
        dates = {i.get('date') for i in items}
        if None in dates and len(dates) > 1:
            selected[field] = dict(items[-1], status='conflicting', value=None)
            continue
        latest = max(i.get('date') or '' for i in items)
        candidates = [i for i in items if (i.get('date') or '') == latest]
        if any(i['status'] in ('unknown', 'conflicting') for i in candidates):
            selected[field] = dict(candidates[-1], status='conflicting', value=None)
        elif field == 'lvot_gradient_mmhg':
            selected[field] = max(candidates, key=lambda i: i['value'])
        elif len({(str(i['value']), i.get('unit')) for i in candidates}) > 1:
            selected[field] = dict(candidates[-1], status='conflicting', value=None)
        else:
            selected[field] = candidates[-1]
    return selected


def secondary_history(facts, subject_id, sources=None):
    """Three-event history view; elapsed turns alone never expire a verified history."""
    from clinical_state import literal_candidates
    sources = sources or []
    epochs = {}; epoch = None
    for source in sources:
        if source.get('subject_id') != subject_id:
            continue
        new_assessment = any(re.search(r'重新评估|再次评估|新一次评估|复诊|随访时|[一二三四五六七八九十\d]+(?:个)?(?:月|年|周|天)后', clause)
            and not re.search(r'下次|未来|计划|是否|需要|准备|考虑|建议|拟|将|吗|[？?]',clause)
            for clause in re.split(r'[。；;\n]',source['text']))
        if epoch is None or new_assessment:
            epoch = source['id']
        epochs[source['id']] = epoch
    epoch_order = {s['id']: i for i,s in enumerate(sources) if s['id'] in epochs.values()}
    rows = [f for f in facts if f.get('active',True) and f['subject_id']==subject_id and f['field'] in HISTORY_LABELS]
    # Old aggregate records remain unchanged; any new decision rechecks their original wording.
    for old in facts:
        if not old.get('active',True) or old['subject_id']!=subject_id or old['field']!=SECONDARY_HISTORY:
            continue
        source = next((s for s in sources if s['id']==old['source_id']),
                      dict(id=old['source_id'],text=old.get('quote',''),subject_id=subject_id,kind='user',date=old.get('date')))
        for item in literal_candidates([source],subject_id,list(HISTORY_LABELS)):
            if any(f['source_id']==old['source_id'] and f['subject_id']==subject_id and f['field']==item['field'] for f in facts):continue
            if item['quote'] not in old.get('quote','') and old.get('quote','') not in item['quote']:continue
            rows.append(dict(item,id=old['id']+':'+item['field'],active=True))
    events = {}
    for field in HISTORY_LABELS:
        items = [f for f in rows if f['field']==field]
        positives = [f for f in items if f['status']=='known' and f['value'] is True]
        negatives = [f for f in items if f['status']=='negated' and f['value'] is False
            and (f.get('binding') or {}).get('history',{}).get('scope')=='prior_to_assessment']
        current = [f for f in negatives if epoch is None or epochs.get(f['source_id'])==epoch]
        # New clinical events extend history; a recent negative never deletes a prior event.
        conflict = any(not re.search(r'新发生|首次发生', positive['quote']) and not (
            epochs.get(positive['source_id']) in epoch_order and epochs.get(negative['source_id']) in epoch_order
            and epoch_order[epochs[positive['source_id']]] > epoch_order[epochs[negative['source_id']]]
            and re.search(r'(?:发生|记录证实)[^，,；;。\n]*'+HISTORY_LABELS[field], positive['quote'], re.I)
            and not re.search(r'(?:既往|曾|此前|以前)[^，,；;。\n]*'+HISTORY_LABELS[field], positive['quote'], re.I))
            for positive in positives for negative in negatives)
        conflict |= any(f['status']=='conflicting' for f in items)
        unresolved = [f for f in items if f['status']=='unknown' and (epoch is None or epochs.get(f['source_id'])==epoch)]
        status = 'conflicting' if conflict else 'known' if positives else 'unknown' if unresolved else 'negated' if current else 'unknown'
        reason = ('conflicting_records' if conflict else 'explicit_positive' if positives else
                  'explicit_unknown' if unresolved else 'confirmed_absence' if current else
                  'history_range_unconfirmed' if items else 'not_independently_confirmed')
        events[field] = dict(status=status,value=True if status=='known' else False if status=='negated' else None,
            reason=reason, fact_refs=[f['id'] for f in items],
            evidence=[dict(fact_ref=f['id'],source_id=f['source_id'],quote=f['quote'],history=(f.get('binding') or {}).get('history',{})) for f in items])
    value = True if any(e['value'] is True for e in events.values()) else False if all(e['value'] is False for e in events.values()) else None
    unresolved = [k for k,e in events.items() if e['value'] is None]
    view = dict(value=value,events=events,unresolved=unresolved,assessment_source_id=epoch)
    view['dependency'] = hashlib.sha256(json.dumps(dict(value=value,events=events),ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    return view


def calculator_inputs(facts: list[dict], subject_id: str, sources=None) -> tuple[dict, dict, list[str]]:
    selected, values, dependencies = current_facts(facts, subject_id), {}, {}
    for field in _PARAMETERS['calculate_adult']['properties']:
        item = selected.get(field)
        value = None
        if item and item['status'] in ('known', 'negated'):
            value = item['value']
            if field in UNITS:
                factor = UNITS[field].get((item['unit'] or '').lower().replace(' ', ''))
                value = value * factor if factor and type(value) in (int, float) else None
            if value is not None:
                dependencies[field] = item['id']
        values[field] = value
    etiology = selected.get('hcm_etiology')
    exclusion = selected.get('syndromic_or_metabolic_hcm')
    exclusions = [f for f in facts if f['active'] and f['subject_id'] == subject_id
                  and f['field'] == 'syndromic_or_metabolic_hcm']
    # An empty extraction of the same statement must not veto its verified etiology.
    same_statement_unknown = etiology and exclusions and all(f['status'] == 'unknown' and f['value'] is None
        and all(f.get(k) == etiology.get(k) for k in ('source_id','quote','date','condition','modality','treatment_phase'))
        for f in exclusions)
    if (values.get('syndromic_or_metabolic_hcm') is None and (exclusion is None or same_statement_unknown) and etiology
            and etiology['status'] == 'known' and etiology['value'] == 'sarcomeric'):
        values['syndromic_or_metabolic_hcm'] = False
        dependencies['syndromic_or_metabolic_hcm'] = etiology['id']
    history = secondary_history(facts,subject_id,sources)
    values[SECONDARY_HISTORY] = history['value']
    if any(e['fact_refs'] for e in history['events'].values()):
        dependencies[SECONDARY_HISTORY] = history['dependency']
    else:
        dependencies.pop(SECONDARY_HISTORY,None)
    return values, dependencies, [f for f in REQUIRED if values.get(f) is None]


def invalidate_calculations(calculations: list[dict], facts: list[dict], subject_id: str, sources=None) -> list[dict]:
    results = copy.deepcopy(calculations)
    for result in results:
        method=SCORE_TOOLS.get(result.get('tool_name'))
        _,dependencies,_=score_inputs(facts,subject_id,method) if method else calculator_inputs(facts,subject_id,sources)
        if result['subject_id'] == subject_id and any(dependencies.get(f) != v for f, v in result['dependencies'].items()):
            result['validity'] = 'stale'
    return results


