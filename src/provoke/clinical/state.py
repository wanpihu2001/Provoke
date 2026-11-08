"""Quote-checked observations, subject isolation and versioned calculation inputs."""
import copy
import math
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt
from provoke.clinical.toolbox import _LABELS, _UNKNOWN, _NEGATIVE, _observations, _PARAMETERS, clinical_literal
from provoke.clinical.toolbox import SECONDARY_HISTORY, HISTORY_LABELS, HISTORY_UMBRELLA
from provoke.clinical.scores import METHOD_SPECS, BOOLEAN_FIELDS as SCORE_BOOLEAN_FIELDS

RELATIVES = {'father': r'父亲|爸爸|father', 'mother': r'母亲|妈妈|mother',
             'child': r'孩子|儿子|女儿|child|son|daughter', 'sibling': r'兄|弟|姐|妹|sibling',
             'grandparent': r'祖父|祖母|爷爷|奶奶|外公|外婆|grandparent', 'spouse': r'丈夫|妻子|配偶|spouse'}
UNITS = {'age_years': {'years': 1, 'year': 1, '岁': 1},
         'max_wall_thickness_mm': {'mm': 1, '毫米': 1, 'cm': 10, '厘米': 10},
         'la_diameter_mm': {'mm': 1, '毫米': 1, 'cm': 10, '厘米': 10},
         'lvot_gradient_mmhg': {'mmhg': 1, '毫米汞柱': 1},
         'lvef_percent': {'%': 1, '％': 1, 'percent': 1},
         'resting_heart_rate': {'bpm': 1, '次/分': 1, '次/分钟': 1, 'beats/min': 1}}
REQUIRED = list(_PARAMETERS['calculate_adult']['properties'])[:11]
UNITS.update({'age_at_diagnosis_years':UNITS['age_years'],'age_at_presentation_years':UNITS['age_years'],
    'nyha_class':{'级':1,'class':1},
    'max_wall_thickness_z':{'z':1,'z_score':1,'sd':1,'标准差':1},
    'la_diameter_z':{'z':1,'z_score':1,'sd':1,'标准差':1}})
BOOLEAN_FIELDS = SCORE_BOOLEAN_FIELDS | {field for field, rule in _PARAMETERS['calculate_adult']['properties'].items()
    if 'boolean' in rule['type']}
BOOLEAN_FIELDS.update(HISTORY_LABELS)
TEXT_FIELDS = {field for spec in METHOD_SPECS.values() for field in spec['required_fields']} - set(UNITS) - BOOLEAN_FIELDS
TEXT_FIELDS.add('hcm_etiology')


def unit_pattern(units) -> str:
    # Latin units need a word boundary; Chinese units may directly precede Latin text.
    return '|'.join(re.escape(unit) + (r'(?![A-Za-z])' if re.search(r'[A-Za-z]$', unit) else '') for unit in units)


FACT_LABELS=dict(_LABELS,age_at_diagnosis_years=r'确诊(?:时)?年龄|诊断(?:时)?年龄|age.at.diagnosis|(?:确诊|诊断)[^\d，,；;。\n]{0,12}时|(?=\d+(?:\.\d+)?\s*岁(?:时)?(?:首次|初次)?(?:确诊|诊断))',
    age_at_presentation_years=r'首次表现年龄|起病年龄|age.at.presentation|(?=\d+(?:\.\d+)?\s*岁(?:时)?(?:首次(?:表现|出现[^\d，,；;。\n]{0,12}(?:表现|症状))|起病))',
    nyha_class=r'NYHA|心功能分级',max_wall_thickness_z=r'最大(?:左室)?(?:室)?壁厚.{0,6}Z(?:分数|值)?|wall.thickness.Z',
    la_diameter_z=r'左房(?:直径|径)?.{0,6}Z(?:分数|值)?|LA.diameter.Z',
    hcm_diagnosis=r'确诊.{0,12}(?:HCM|肥厚型心肌病)|(?:HCM|肥厚型心肌病)患者(?:[，,]\s*(?:现年|今年|目前)?\d+(?:\.\d+)?\s*岁)?[，,]\s*\d+(?:\.\d+)?\s*岁(?:时)?(?:确诊|诊断)(?=[，,。；;\n]|$)|HCM.diagnosis',
    prior_af=r'房颤|atrial.fibrillation|prior.AF',
    la_diameter_method=r'左房(?:前后)?径|胸骨旁长轴|LA\s*(?:AP\s*)?diameter',
    prior_sustained_vt_vf=r'(?<!非)持续性室速|室颤|sustained.VT|ventricular.fibrillation',
    hcm_presentation_before_one_year=r'1岁前|一岁前|before.{0,5}one.year',
    hcm_etiology=r'确诊(?:为)?(?:肌节相关|肌节性)(?:HCM|肥厚型心肌病)')
MEASUREMENT_CONDITIONS = {'lvot_gradient_mmhg':
    {'rest': r'静息|rest', 'Valsalva': r'Valsalva|乏氏', 'exercise': r'运动|exercise'}}
MEASUREMENT_OTHER_FIELDS = {'lvot_gradient_mmhg': r'血压|收缩压|舒张压|动脉压|blood\s+pressure'}

AGE_FIELDS = ('age_years','age_at_diagnosis_years','age_at_presentation_years')


def age_observations(text: str) -> list[dict]:
    """Assign an age occurrence to its explicit local role, never to two fields."""
    labels = {
        'age_at_diagnosis_years': r'(?:首次|初次)?(?:确诊|诊断)(?:时(?:的)?)?(?:年龄)?|age.at.diagnosis',
        'age_at_presentation_years': r'(?:首次(?:表现|出现[^\d，,；;。\n]{0,12}(?:表现|症状))|起病|发病)(?:时(?:的)?)?(?:年龄)?|age.at.presentation',
        'age_years': r'现年|今年|目前(?:年龄)?|现在|当前(?:年龄)?|年龄|\bage\b'}
    ages=list(re.finditer(r'(-?\d+(?:\.\d+)?)\s*('+unit_pattern(UNITS['age_years'])+')',text,re.I))
    rows=[]
    for i,m in enumerate(ages):
        left=max(text.rfind(d,0,m.start()) for d in '，,；;。\n')+1
        right=re.search(r'[，,；;。\n]',text[m.end():]);end=m.end()+right.start() if right else len(text)
        previous=max(left,ages[i-1].end() if i else left)
        prefix=text[previous:m.start()];suffix=text[m.end():end]
        anchors=[(previous+a.end(),-previous-a.start(),field,previous+a.start(),previous+a.end())
                 for field,pattern in labels.items() for a in re.finditer(pattern,prefix,re.I)]
        anchor=max(anchors,default=None)
        if anchor and anchor[2]=='age_years' and text[anchor[3]:anchor[4]].lower() in ('年龄','age'):
            specific=max((a for a in anchors if a[2]!='age_years' and a[4]<=anchor[3]),default=None)
            if specific and re.fullmatch(r'[^\d，,；;。\n]{0,24}时(?:的)?\s*',text[specific[4]:anchor[3]]):anchor=specific
        field=anchor[2] if anchor else 'age_years'
        start,stop=(anchor[3],anchor[4]) if anchor else (m.start(),m.start())
        if anchor and field!='age_years':
            gap=text[stop:m.start()]
            if gap.strip() and not re.search(r'(?:时|[是在于为:：])\s*$',gap):field=None
        after=re.match(r'\s*(?:时)?(?:被|才)?(?P<label>(?:首次|初次)?(?:确诊|诊断|起病|发病)|首次(?:表现|出现[^\d，,；;。\n]{0,12}(?:表现|症状)))',suffix,re.I)
        if after:
            tail=suffix[after.end():]
            points_to_next=(after['label'].endswith(('确诊','诊断')) and i+1<len(ages) and ages[i+1].start()<end
                and re.match(r'(?:年龄|[^\d，,；;。\n]{0,12}[是在于为:：])',tail))
            if not points_to_next:
                field='age_at_diagnosis_years' if after['label'].endswith(('确诊','诊断')) else 'age_at_presentation_years'
                start,stop=m.end()+after.start('label'),m.end()+after.end('label')
        # Alternatives and ranges do not establish one age, regardless of the proposed endpoint.
        if re.match(r'\s*(?:或|至|到|[-–—~/])\s*\d',suffix) or re.search(r'\d\s*(?:岁|years?)?\s*(?:或|至|到|[-–—~/])\s*$',prefix,re.I):field=None
        adjacent=[(ages[i-1].end(),m.start())] if i else []
        if i+1<len(ages):adjacent.append((m.end(),ages[i+1].start()))
        if any(re.fullmatch(r'\s*[，,、]?\s*(?:或|至|到|[-–—~/])\s*',text[a:b])for a,b in adjacent):field=None
        rows.append(dict(field=field,value=float(m[1]),unit=m[2],start=m.start(),end=m.end(),field_start=start,field_end=stop))
    return rows


def continuation_has_label(item: dict, source: dict, patient_id: str) -> bool:
    """A condition/value-only fragment may refer to its immediately preceding measurement."""
    patterns = MEASUREMENT_CONDITIONS.get(item['field'], {})
    condition = patterns.get(item.get('condition'))
    if not condition or type(item['value']) not in (int, float):
        return False
    spans = source_spans([source])
    selected = next((s for s in spans if s['id'] == item.get('span_id') and s['text'] == item['quote']), None)
    if not selected or ':part' not in selected['id']:
        return False
    parent, part = selected['id'].rsplit(':part', 1)
    previous = next((s for s in spans if s['id'] == parent + ':part' + str(int(part) - 1)), None)
    if not previous or re.search(_UNKNOWN + '|' + _NEGATIVE, previous['text'], re.I):
        return False
    label = re.search(FACT_LABELS[item['field']], previous['text'], re.I)
    measurement = r'\s*(-?\d+(?:\.\d+)?)\s*(' + unit_pattern(UNITS[item['field']]) + r')\s*'
    return bool(label and re.fullmatch(measurement, previous['text'][label.end():], re.I)
        and observation_subject(source, previous['start'] + label.start(), patient_id) == item['subject_id']
        and re.fullmatch(r'(?:' + condition + r')\s*(?:激发|后|时|下)?\s*[:：]?' + measurement, item['quote'], re.I))


def source_subject(text: str, patient_id: str, default: str | None = None) -> str:
    """Explicit ownership carries across sentences; mixed reports use local prefixes."""
    anchors = [(m.start(), who) for who, pattern in RELATIVES.items() for m in re.finditer(pattern, text, re.I)]
    anchors += [(m.start(), patient_id) for m in re.finditer(r'患者本人|我本人|我自己|先证者|index patient', text, re.I)]
    return max(anchors)[1] if anchors else (default or patient_id)


def observation_subject(source: dict, position: int, patient_id: str) -> str:
    """Local ownership precedes the observation; only a report header carries farther."""
    prefix = source['text'][:position]
    header = re.split(r'[；;。\n]', source['text'], maxsplit=1)[0]
    default = source.get('subject_id') or patient_id
    report = re.search(r'报告|report', header, re.I)
    if report:
        default = source_subject(header[:report.end()], patient_id, default)
    return source_subject(re.split(r'[；;。\n]', prefix)[-1], patient_id, default)


class Fact(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    subject_id: str
    field: str
    value: StrictBool | StrictInt | StrictFloat | str | None
    unit: str | None
    date: str | None
    condition: str | None = None
    status: Literal['known', 'unknown', 'negated', 'conflicting'] = Field(description='Epistemic status only. A correction belongs in update, never here.')
    source_id: str
    quote: str = Field(default='', max_length=1200, description='Exact source text; preferably omit and select span_id instead.')
    span_id: str | None = Field(default=None, description='ID of the supplied literal span; program retrieves the original quote.')
    update: Literal['new', 'correction', 'historical'] = Field(description='Temporal update operation, separate from known/negated/unknown/conflicting status.')
    treatment_phase: Literal['current', 'planned', 'prior'] | None
    modality: str | None = None
    binding: dict | None = None


class Extraction(BaseModel):
    model_config = ConfigDict(extra='forbid')
    facts: list[Fact] = Field(max_length=60)


def normalize_fact(item: dict) -> dict:
    """Canonicalize representations only; validate the original quote afterward."""
    item = copy.deepcopy(item)
    item.setdefault('quote', '')
    value = item.get('value')
    if type(value) is str:
        if item.get('field') == 'hcm_etiology':
            from provoke.clinical.inputs import method_value
            item['value'] = method_value('hcm_etiology', value, literal_span=True)
        elif item.get('field') == 'la_diameter_method':
            from provoke.clinical.inputs import method_value
            item['value'] = method_value('la_diameter_method', value)
        if item.get('field') in BOOLEAN_FIELDS and value in ('true', 'false'):
            item['value'] = value == 'true'
        elif item.get('field') in UNITS and re.fullmatch(r'-?\d+(?:\.\d+)?', value):
            number = float(value)
            if math.isfinite(number):
                item['value'] = number
    if not item.get('unit') and type(item.get('value')) in (int,float):
        if item.get('field') in ('max_wall_thickness_z','la_diameter_z'):item['unit']='z_score'
        elif item.get('field')=='nyha_class':item['unit']='class'
    if item.get('value') is False and item.get('status') == 'known':
        item['status'] = 'negated'
    if not item.get('unit') and item.get('field') in UNITS and type(item.get('value')) in (int, float):
        candidates = [unit for unit in UNITS[item['field']] if re.search(unit_pattern([unit]), item['quote'], re.I)]
        if len(candidates) == 1:
            item['unit'] = candidates[0]
    if item.get('field') in UNITS and type(item.get('value')) in (int, float):
        matches = re.findall(r'(-?\d+(?:\.\d+)?)\s*(' + unit_pattern(UNITS[item['field']]) + r')', item['quote'], re.I)
        if len(matches) == 1:
            raw_value, raw_unit = matches[0]
            factors = UNITS[item['field']]
            proposed_factor = factors.get((item.get('unit') or '').lower())
            if proposed_factor and math.isclose(item['value'] * proposed_factor, float(raw_value) * factors[raw_unit.lower()], abs_tol=1e-9):
                item.update(value=float(raw_value), unit=raw_unit)
    return item


def source_spans(sources: list[dict]) -> list[dict]:
    """Literal clauses and offsets only; no inferred clinical fields or sections."""
    spans = []
    for source in sources:
        for index, match in enumerate(re.finditer(r'[^；;。\n]+', source['text'])):
            start, end = match.start(), match.end()
            text = match.group().strip()
            if not text or len(text) > 1200:
                continue
            start += len(match.group()) - len(match.group().lstrip())
            end = start + len(text)
            spans.append(dict(id=f"{source['id']}:span{index + 1}", source_id=source['id'],
                start=start, end=end, text=text))
            if re.search(r'[，,、]', text):
                for part, fragment in enumerate(re.finditer(r'[^，,、]+', text)):
                    value = fragment.group().strip()
                    left = start + fragment.start() + len(fragment.group()) - len(fragment.group().lstrip())
                    if value:
                        spans.append(dict(id=f"{source['id']}:span{index + 1}:part{part + 1}",
                            source_id=source['id'], start=left, end=left + len(value), text=value))
    return spans


def shared_measurement_unit(field, span, source, patient_id):
    """Two adjacent, same-owner measurement conditions may share a final unit."""
    if field not in MEASUREMENT_CONDITIONS or ':part' not in span.get('id',''):
        return None
    first = re.fullmatch(r'\s*(?P<label>'+FACT_LABELS[field]+r')\s*(?P<value>-?\d+(?:\.\d+)?)\s*', span['text'], re.I)
    conditions = [k for k,p in MEASUREMENT_CONDITIONS[field].items() if re.search(p,span['text'],re.I)]
    if not first or len(conditions)!=1:
        return None
    parent = next((p for p in source_spans([source]) if p['id']==span['id'].rsplit(':part',1)[0]),span)
    if re.search(r'(?:以上|上述|这些|所有|全部|均).{0,12}(?:尚未确认|未确认|不是.{0,5}实测|非.{0,5}实测)',parent['text']):
        return None
    following = re.match(r'\s*[、，,]\s*(?P<condition>'+ '|'.join(MEASUREMENT_CONDITIONS[field].values()) +
        r')\s*(?:激发|后|时|下)?\s*(?:压差|压力阶差|梯度)?\s*-?\d+(?:\.\d+)?\s*(?P<unit>'+unit_pattern(UNITS[field])+r')(?=[，,、。；;\n]|$)',source['text'][span['end']:],re.I)
    if not following:
        return None
    absolute=span['start']+first.start('value');unit_start=span['end']+following.start('unit');unit_end=span['end']+following.end('unit')
    owner=observation_subject(source,absolute,patient_id)
    if observation_subject(source,unit_start,patient_id)!=owner:
        return None
    return dict(value=float(first['value']),unit=following['unit'],condition=conditions[0],binding=dict(
        source_id=source['id'],start=absolute,end=span['start']+first.end('value'),
        occurrence_id=f"{source['id']}:{absolute}:{span['start']+first.end('value')}",
        field_source_id=source['id'],field_start=span['start']+first.start('label'),field_end=span['start']+first.end('label'),
        context_start=span['start'],context_end=unit_end,condition=conditions[0],replaces_occurrence_ids=[],invalid_reason=None,
        shared_unit_span=dict(start=unit_start,end=unit_end,text=following['unit'])))


def numeric_binding(item: dict, sources: list[dict], patient_id: str) -> dict | None:
    """Bind one literal value to its local field/condition, including explicit corrections."""
    field, value = item.get('field'), item.get('value')
    if field not in UNITS or field == 'nyha_class' or type(value) not in (int, float):
        return None
    source = next((s for s in sources if s['id'] == item.get('source_id')), None)
    if source is None:
        return None
    spans = source_spans([source])
    selected = next((s for s in spans if s['id'] == item.get('span_id')), None)
    quote = item.get('quote', '')
    if selected and quote != selected['text']:
        return None
    if selected is None:
        if not quote or source['text'].count(quote) != 1:
            return None
        start = source['text'].index(quote)
        selected = dict(start=start, end=start+len(quote), text=quote, id='')
    parent = next((s for s in spans if s['id'] == selected['id'].rsplit(':part', 1)[0]), selected)
    shared = shared_measurement_unit(field, selected, source, patient_id)
    if shared and shared['value']==value and item.get('condition') in (None,shared['condition']) and \
            (item.get('unit') or '').lower() in UNITS[field] and \
            UNITS[field][item['unit'].lower()]==UNITS[field][shared['unit'].lower()] and \
            observation_subject(source,shared['binding']['start'],patient_id)==item.get('subject_id'):
        return shared['binding']
    matches = []
    for match in re.finditer(r'(-?\d+(?:\.\d+)?)\s*(' + unit_pattern(UNITS[field]) + ')', selected['text'], re.I):
        if float(match[1]) != value or match[2].lower() != (item.get('unit') or '').lower():
            continue
        absolute = selected['start'] + match.start()
        position = absolute - parent['start']
        left = max(parent['text'].rfind(d, 0, position) for d in '，,、') + 1
        right = re.search(r'[，,、]', parent['text'][position:])
        end = position+right.start() if right else len(parent['text'])
        clause = parent['text'][left:end]
        anchors = [(m.start(), m.end(), name) for name in UNITS if name in FACT_LABELS
                   for m in re.finditer(FACT_LABELS[name], parent['text'][:position+1], re.I)]
        anchor = max(anchors, default=None)
        if field in AGE_FIELDS:
            age=next((a for a in age_observations(parent['text']) if a['start']==position),None)
            if not age or age['field']!=field:continue
            anchor=(age['field_start'],age['field_end'],field)
        if field in UNITS and anchor and anchor[2] == field and anchor[0] < left:
            continuation = re.fullmatch(r'\s*(?:(?:'+ '|'.join(MEASUREMENT_CONDITIONS.get(field, {}).values()) +
                r')\s*(?:激发|后|时|下)?\s*)?(?:压差|压力阶差|梯度)?\s*(?:实际(?:是|为)?|仍(?:是|为)?|应为|应是|更正为|改为|正确(?:值)?(?:应为|为|是)|[:：])?\s*'
                r'-?\d+(?:\.\d+)?\s*(?:'+unit_pattern(UNITS[field])+r')\s*', clause, re.I)
            if not continuation:
                continue
        inherited = None
        if not anchor and field in MEASUREMENT_CONDITIONS and is_correction(source['text']):
            before = sources[:sources.index(source)]
            prior = literal_candidates(before, patient_id, [field])
            references = re.findall(r'(-?\d+(?:\.\d+)?)\s*(' + unit_pattern(UNITS[field]) + ')', parent['text'], re.I)
            if references:
                pointed = [f for f in prior if f['value'] == float(references[0][0]) and
                           f['subject_id'] == item.get('subject_id')]
                contexts = {(f.get('date'), f.get('modality'), f['binding']['field_source_id'],
                             f['binding']['field_start']) for f in pointed if f.get('binding')}
                if len(contexts) == 1:
                    inherited = pointed[-1]['binding']
        if anchor and anchor[2] != field or not anchor and not inherited:
            continue
        anchor_left = max(parent['text'].rfind(d,0,anchor[0]) for d in '，,、')+1 if anchor else 0
        scope = parent['text'][anchor_left:end] if anchor and anchor[0] < left else clause
        prefix = source['text'][parent['start']+left:absolute]
        corrected = re.search(r'(?:应为|应是|更正为|改为|实际(?:是|为)|正确(?:值)?(?:应为|为|是)|而是)\s*$', prefix)
        focus = clause[corrected.start():] if corrected else clause
        if re.search(r'(?:抄错|写错|更正|纠正)[:：]\s*$', prefix):
            focus = clause[position-left:]
        invalid = ('different_measurement_field' if re.search(MEASUREMENT_OTHER_FIELDS.get(field, r'(?!)'), clause, re.I) else
                   'uncertain_source' if re.search(_UNKNOWN, clinical_literal(field, scope), re.I) or
                       anchor and re.search(_UNKNOWN, parent['text'][anchor_left:anchor[1]], re.I) or
                       re.search(r'(?:以上|上述|这些|所有|全部|均).{0,12}(?:尚未确认|未确认|不是.{0,5}实测|非.{0,5}实测)', parent['text']) else
                   'negated_numeric_observation' if re.search(_NEGATIVE, focus, re.I) else
                   'withdrawn_numeric_observation' if is_correction(source['text']) and re.search(r'录入错误|错误(?:值|录入)?|有误|作废|无效|更正前|旧值|写错|抄错', focus) else None)
        owner = observation_subject(source, absolute, patient_id)
        if owner != item.get('subject_id'):
            continue
        conditions = [name for name, pattern in MEASUREMENT_CONDITIONS.get(field, {}).items()
                      if re.search(pattern, clause, re.I)]
        if not conditions and selected['id']==parent['id'] and re.fullmatch(r'\s*-?\d+(?:\.\d+)?\s*(?:'+unit_pattern(UNITS[field])+r')\s*',clause,re.I):
            conditions = [name for name,pattern in MEASUREMENT_CONDITIONS.get(field,{}).items() if re.search(pattern,scope,re.I)]
        condition = conditions[0] if len(conditions) == 1 else None
        if field in MEASUREMENT_CONDITIONS and (condition is None or item.get('condition') not in (None, condition)):
            continue
        matches.append(dict(source_id=source['id'], start=absolute, end=selected['start']+match.end(),
                            occurrence_id=f"{source['id']}:{absolute}:{selected['start']+match.end()}",
                            field_source_id=inherited['field_source_id'] if inherited else source['id'],
                            field_start=inherited['field_start'] if inherited else parent['start']+anchor[0],
                            field_end=inherited['field_end'] if inherited else parent['start']+anchor[1],
                            context_start=parent['start']+left, context_end=parent['start']+end,
                            condition=condition, replaces_occurrence_ids=[], invalid_reason=invalid))
    return matches[0] if len(matches) == 1 else None


def bind_replacements(item: dict, existing: list[dict], sources: list[dict], patient_id: str) -> dict:
    """Explicit corrections replace source occurrences, not every value in a sentence."""
    item = copy.deepcopy(item)
    binding = item.get('binding')
    if not binding or item.get('update') != 'correction':
        return item
    source = next(s for s in sources if s['id'] == item['source_id'])
    previous = sources[:sources.index(source)]
    candidates = [f for f in literal_candidates(previous, patient_id, [item['field']])
                  if f['subject_id'] == item['subject_id'] and f.get('binding')]
    removed = {ref for f in existing for ref in (f.get('binding') or {}).get('replaces_occurrence_ids', [])}
    candidates = [f for f in candidates if f['binding']['occurrence_id'] not in removed]
    if item.get('date'):
        candidates = [f for f in candidates if f.get('date') == item['date']]
    same = [f for f in candidates if f.get('condition') == item.get('condition')]
    targets = same
    condition = MEASUREMENT_CONDITIONS.get(item['field'], {}).get(item.get('condition'))
    reassignment = condition and binding['field_source_id'] != item['source_id'] and re.match(
        r'\s*(?:是|属于|实际(?:是|为))\s*(?:'+condition+r')', source['text'][binding['end']:binding['context_end']], re.I)
    if not targets and reassignment:
        pointed = [f for f in candidates if f['value']==item['value'] and
                   all(f['binding'][key]==binding[key] for key in ('field_source_id','field_start'))]
        if len({f['binding']['occurrence_id'] for f in pointed})==1:
            targets = pointed
    contexts = {(f.get('date'), f.get('condition'), f.get('modality'), f['binding']['field_source_id'], f['binding']['field_start']) for f in targets}
    if len(contexts) == 1:
        binding['replaces_occurrence_ids'] = list(dict.fromkeys(f['binding']['occurrence_id'] for f in targets))
    return item


def locate_fact(item: dict, sources: list[dict], patient_id: str) -> dict:
    """Use explicit spans or uniquely validated literal candidates; never repair rewritten quotes."""
    proposal = copy.deepcopy(item)
    proposal.pop('binding', None)
    spans = [s for s in source_spans(sources) if s['source_id'] == item['source_id']]
    if item.get('span_id'):
        selected = next((s for s in spans if s['id'] == item['span_id']), None)
        proposal['quote'] = selected['text'] if selected else ''
        proposal = normalize_fact(proposal)
        binding = numeric_binding(proposal, sources, patient_id)
        if binding:
            proposal['binding'] = binding
        if (selected and ':part' not in selected['id'] and item['field'] in MEASUREMENT_CONDITIONS
                and type(proposal['value']) in (int, float)
                and not re.search(_UNKNOWN + '|' + _NEGATIVE, selected['text'], re.I)
                and validate_fact(proposal, sources, patient_id) in ('value_not_bound_to_field_or_correction', 'unverified_measurement_condition')):
            # Resolve one literal condition/value without dropping the selected parent's uncertainty or negation.
            candidates = [normalize_fact(dict(proposal, quote=s['text'], span_id=s['id'])) for s in spans
                          if s['id'].startswith(selected['id'] + ':part')]
            candidates = [c for c in candidates if validate_fact(c, sources, patient_id) is None]
            if len(candidates) == 1:
                return candidates[0]
        if selected and ':part' in selected['id'] and validate_fact(proposal, sources, patient_id) is not None:
            if type(proposal.get('value')) in (int, float) and item['field'] in UNITS and not any(
                    float(m[1]) == proposal['value'] and m[2].lower() == (proposal.get('unit') or '').lower()
                    for m in re.finditer(r'(-?\d+(?:\.\d+)?)\s*('+unit_pattern(UNITS[item['field']])+')', selected['text'], re.I)):
                return proposal  # Parent context may supply a field, never a different value occurrence.
            parent = next(s for s in spans if s['id'] == selected['id'].rsplit(':part', 1)[0])
            candidate = normalize_fact(dict(proposal, quote=parent['text'], span_id=parent['id']))
            if validate_fact(candidate, sources, patient_id) is None:
                return candidate
        # A misplaced boolean label may have one literal candidate; never relocate a value/condition mismatch.
        if not (selected and type(proposal.get('value')) is bool and
                validate_fact(proposal, sources, patient_id) == 'field_label_not_in_quote'):
            return proposal
    source = next((s for s in sources if s['id'] == item['source_id']), None)
    if not item.get('span_id') and source and item.get('quote') and item['quote'] in source['text']:
        return normalize_fact(proposal)
    candidates = []
    for span in spans:
        candidate = normalize_fact(dict(proposal, quote=span['text'], span_id=span['id']))
        if validate_fact(candidate, sources, patient_id) is None:
            candidates.append(candidate)
    positions = {s['id']: s for s in spans}
    if candidates and type(candidates[0].get('value')) is bool:
        covering = [c for c in candidates if all(
            positions[c['span_id']]['start'] <= positions[o['span_id']]['start'] and
            positions[c['span_id']]['end'] >= positions[o['span_id']]['end'] for o in candidates)]
        if len(covering) == 1:
            return covering[0]  # The existing boolean validator checked every clause and exclusion.
    # Nested spans describe the same occurrence; two distinct occurrences remain ambiguous.
    candidates = [c for c in candidates if not any(c is not other and
        positions[c['span_id']]['start'] <= positions[other['span_id']]['start'] and
        positions[c['span_id']]['end'] >= positions[other['span_id']]['end'] and
        len(c['quote']) > len(other['quote']) for other in candidates)]
    return candidates[0] if len(candidates) == 1 else normalize_fact(proposal)


def ground_fact(item: dict, sources: list[dict], patient_id: str) -> dict:
    """Bind program-known metadata to an exact supplied span, without inferring values."""
    span = next((s for s in source_spans(sources) if s['id']==item.get('span_id')), None)
    if span is None:
        return dict(item, source_id='', subject_id='', date=None, modality=None, quote='')
    source = next(s for s in sources if s['id']==span['source_id'])
    prefix = source['text'][:span['end']]
    label = re.search(FACT_LABELS.get(item['field'], r'(?!)'), span['text'], re.I)
    position = span['start'] + (label.start() if label else len(span['text']))
    if item['field'] in AGE_FIELDS:
        value=normalize_fact(item).get('value')
        matches=[a for a in age_observations(span['text']) if a['field']==item['field'] and a['value']==value]
        if len(matches)==1:position=span['start']+matches[0]['start']
    dates = re.findall(r'\d{4}-\d{2}-\d{2}', prefix)
    bound = dict(item, source_id=source['id'], quote=span['text'],
        subject_id=patient_id if item['field']=='family_history_scd' else observation_subject(source,position,patient_id),
        date=dates[-1] if dates else source.get('date'),
        modality=source.get('kind') if source.get('kind')!='user' else None)
    bound = normalize_fact(bound)
    binding = numeric_binding(bound, sources, patient_id)
    if binding:
        bound['binding'] = binding
    return bound


def literal_candidates(sources: list[dict], patient_id: str, fields=None) -> list[dict]:
    """Enumerate only source occurrences verified under the shared field definitions."""
    spans = source_spans(sources)
    candidates = []
    fields = list(fields) if fields else list(FACT_LABELS)
    if SECONDARY_HISTORY in fields:
        fields = list(dict.fromkeys(fields + list(HISTORY_LABELS)))
    for span in spans:
        for field in fields or FACT_LABELS:
            if field in HISTORY_LABELS:
                if ':part' in span['id']:
                    continue
            elif any(s['id'].startswith(span['id'] + ':part') for s in spans):
                if field not in BOOLEAN_FIELDS and not is_correction(span['text']):
                    continue
                if field in BOOLEAN_FIELDS:
                    source = next(s for s in sources if s['id'] == span['source_id'])
                    parts = [s for s in spans if s['id'].startswith(span['id'] + ':part')]
                    if {observation_subject(source, s['end'], patient_id) for s in parts} != {patient_id}:
                        continue  # The new shared-list fallback is limited to the index patient.
            if field not in FACT_LABELS:
                continue
            label = re.search(FACT_LABELS[field], span['text'], re.I)
            if field in HISTORY_LABELS and field != 'prior_cardiac_arrest' and not label:
                label = re.search(HISTORY_UMBRELLA, span['text'])
            condition = None
            if field in MEASUREMENT_CONDITIONS:
                conditions = [name for name,pattern in MEASUREMENT_CONDITIONS[field].items() if re.search(pattern,span['text'],re.I)]
                condition = conditions[0] if len(conditions)==1 else None
            age_rows=[a for a in age_observations(span['text']) if a['field']==field] if field in AGE_FIELDS else []
            if not label and not age_rows and not (field in MEASUREMENT_CONDITIONS and condition):
                continue
            values = []
            if field in AGE_FIELDS:
                values=[(a['value'],a['unit']) for a in age_rows]
            elif field in UNITS:
                values = [(float(m[1]),m[2]) for m in re.finditer(r'(-?\d+(?:\.\d+)?)\s*(' + unit_pattern(UNITS[field]) + ')',span['text'],re.I)]
                if not values:
                    source = next(s for s in sources if s['id']==span['source_id'])
                    shared = shared_measurement_unit(field,span,source,patient_id)
                    if shared:values=[(shared['value'],shared['unit'])]
            elif field in BOOLEAN_FIELDS and field in _LABELS:
                mentions = _observations(field,span['text'])
                if mentions and all(type(v) is bool and v == mentions[0] for v in mentions):
                    values = [(mentions[0],None)]
                elif mentions and field in HISTORY_LABELS:
                    values = [(None,None)]
            elif field == 'prior_af' and label and re.search(_NEGATIVE, span['text'], re.I):
                values = [(False, None)]
            elif field == 'hcm_diagnosis' and label:
                values = [(True, None)]
            elif field == 'la_diameter_method':
                from provoke.clinical.inputs import method_value
                method = method_value(field, span['text'], literal_span=True)
                if method == 'echo_parasternal_long_axis':
                    values = [(method, None)]
            elif field == 'hcm_etiology':
                values = [('sarcomeric',None)]
            for value,unit in values:
                item = ground_fact(dict(field=field,value=value,unit=unit,condition=condition,span_id=span['id'],
                    status='unknown' if value is None else 'negated' if value is False else 'known',update='correction' if is_correction(span['text']) else 'new',
                    treatment_phase='prior' if field=='prior_septal_reduction' and value is True else None),sources,patient_id)
                if field in HISTORY_LABELS:
                    source = next(s for s in sources if s['id']==span['source_id'])
                    item['binding'] = {'history': history_binding(item, source)}
                if validate_fact(item,sources,patient_id) is None and item not in candidates:
                    candidates.append(item)
    atomic = {(c['source_id'], c['subject_id'], c['field'], c['span_id'].rsplit(':part', 1)[0])
              for c in candidates if ':part' in c['span_id']}
    return [c for c in candidates if not (c['field'] in BOOLEAN_FIELDS and c['field'] not in HISTORY_LABELS
            and (c['source_id'], c['subject_id'], c['field'], c['span_id']) in atomic)]


def history_binding(item, source):
    """Only the physician-approved VT/VF umbrella; source text remains verbatim."""
    quote = item['quote']; field = item['field']
    spans = source_spans([source])
    selected = next((s for s in spans if s['id']==item.get('span_id') and s['text']==quote),None)
    unique = selected is not None or source['text'].count(quote)==1
    start = selected['start'] if selected else source['text'].find(quote)
    parent = next((s for s in spans if ':part' not in s['id'] and s['start']<=start and s['end']>=start+len(quote)),None)
    context = parent['text'] if parent else quote
    event_pattern = '|'.join(HISTORY_LABELS.values())+'|'+HISTORY_UMBRELLA
    limited_pattern = r'近期|最近|目前|现无|本次|此次|住院期间|动态|Holter|监测|近\s*[一二三四五六七八九十\d]+\s*(?:天|周|月|年)|过去.{0,8}(?:天|周|月|年)'
    time_heading = r'\s*(?:近期|目前|本次|此次|住院期间|(?:最近|近|过去)\s*[一二三四五六七八九十\d]+\s*(?:小时|天|周|月|年))(?:内|期间)?[：:\s]*'
    prefix = source['text'][:parent['start'] if parent else start].rstrip('；;。\n ')
    heading = re.split(r'[；;。\n]',prefix)[-1]
    if re.fullmatch(time_heading,heading,re.I):
        context = heading+'。'+context
    clauses = re.split(r'[，,；;。\n]|但是|但|然而',context)
    relevant = []
    for index,clause in enumerate(clauses):
        if not re.search(HISTORY_LABELS[field]+('|'+HISTORY_UMBRELLA if field!='prior_cardiac_arrest' else ''),clause,re.I):continue
        relevant.append(clause)
        if re.search(limited_pattern,clause,re.I) or re.search(r'既往|完整病史',clause):continue
        for previous in reversed(clauses[:index]):
            if re.search(event_pattern,previous,re.I):
                if re.search(limited_pattern,previous,re.I):
                    relevant.append(previous)
                    break
                if re.search(r'既往|完整病史',previous):break
                continue
            if re.fullmatch(time_heading,previous,re.I):relevant.append(previous)
            break
    limited = any(re.search(limited_pattern,c,re.I) for c in relevant)
    umbrella = not re.search(HISTORY_LABELS[field], quote, re.I) and bool(re.search(HISTORY_UMBRELLA, quote))
    physician = bool(re.search(r'(?:我是|作为)[^。；;\n，,]{0,24}(?:医生|医师)', source['text']))
    approved = unique and (not umbrella or (item['value'] is False and not limited and physician
        and bool(re.search(r'既往|病史|没有|否认|无', quote))))
    return dict(scope='limited' if limited else 'prior_to_assessment',
                coverage='physician_ventricular_arrhythmia_negative_20261019' if umbrella and approved else
                         'unapproved_umbrella' if umbrella else 'explicit_event', approved=approved,context_quote=context)


def validate_fact(item: dict, sources: list[dict], patient_id: str) -> str | None:
    """Literal checks do not certify clinical interpretation of a report."""
    try:
        Fact.model_validate(item)
    except Exception as exc:
        return 'invalid_fact_schema: ' + str(exc)
    source = next((s for s in sources if s['id'] == item['source_id']), None)
    quote, field, value = item['quote'], item['field'], item['value']
    if not source or not quote or quote not in source['text']:
        return 'quote_not_in_source'
    if item.get('modality') and item['modality'].lower() not in (str(source.get('kind', '')).lower(), 'unknown'):
        if not re.search(re.escape(item['modality']), source['text'], re.I):
            return 'modality_not_in_source'
    start = source['text'].find(quote)
    selected = next((s for s in source_spans([source]) if s['id'] == item.get('span_id') and s['text'] == quote), None)
    if selected:
        start = selected['start']
    binding = numeric_binding(item, sources, patient_id)
    if binding and binding.get('invalid_reason'):
        return binding['invalid_reason']
    if field in ('lvot_gradient_mmhg','max_wall_thickness_mm','la_diameter_mm')+AGE_FIELDS and type(value) in (int, float) and not binding:
        if field in MEASUREMENT_CONDITIONS and numeric_binding(dict(item, condition=None), sources, patient_id):
            return 'unverified_measurement_condition'
        return 'value_not_bound_to_field_or_correction'
    preceding = re.split(r'[；;。\n，,]', source['text'][:start])[-1]
    suffix = re.split(r'[；;。\n，,]', source['text'][start + len(quote):])[0]
    surrounding = preceding + quote + suffix
    label = re.search(FACT_LABELS.get(field, r'(?!)'), quote, re.I)
    continuation = not label and continuation_has_label(item, source, patient_id)
    measurement_context = surrounding
    if binding:
        measurement_context = source['text'][binding['context_start']:binding['context_end']]
    owner = observation_subject(source, binding['start'] if binding and field in AGE_FIELDS else start + (label.start() if label else len(quote)), patient_id)
    if field != 'family_history_scd':
        if item['subject_id'] != owner:
            return 'wrong_subject'
    elif item['subject_id'] != patient_id:
        return 'family_history_belongs_to_index_patient'
    if field in HISTORY_LABELS:
        if not re.search(HISTORY_LABELS[field] + ('|' + HISTORY_UMBRELLA if field != 'prior_cardiac_arrest' else ''), quote, re.I):
            return 'field_label_not_in_quote'
        history = history_binding(item, source)
        if not history['approved']:
            return 'unapproved_history_coverage'
        observations = _observations(field, history['context_quote'])
        if item['status'] not in ('unknown', 'conflicting') and (not observations or any(v is None or v != value for v in observations)):
            return 'boolean_definition_or_polarity_unverified'
        item['binding'] = dict(item.get('binding') or {}, history=history)
    if field == SECONDARY_HISTORY and value is False:
        for event in HISTORY_LABELS:
            coverage = history_binding(dict(item,field=event),source)
            observed = _observations(event,coverage['context_quote'])
            if not coverage['approved'] or coverage['scope']!='prior_to_assessment' or not observed or any(v is not False for v in observed):
                return 'boolean_definition_or_polarity_unverified'
    if item['date']:
        try:
            date.fromisoformat(item['date'])
        except ValueError:
            return 'invalid_calendar_date'
        dates = re.findall(r'\d{4}-\d{2}-\d{2}', source['text'][:start + len(quote)])
        bound_date = dates[-1] if dates else source.get('date')
        if item['date'] != bound_date:
            return 'date_not_bound_to_observation'
    if item['update'] == 'correction' and not is_correction(source['text']):
        return 'unconfirmed_correction'
    if item['update'] == 'correction' and re.search(r'(?:不是|并非|未|不).{0,5}(?:确认|更正|纠正)|not.{0,12}correct', source['text'], re.I):
        return 'unconfirmed_correction'
    if item['status'] in ('unknown', 'conflicting'):
        return None if value is None else 'unresolved_value_must_be_null'
    if field in BOOLEAN_FIELDS and type(value) is not bool or field in TEXT_FIELDS and type(value) is not str:
        return 'invalid_type_for_field'
    if field in UNITS and type(value) not in (int, float):
        from provoke.clinical.inputs import method_value
        if not (field == 'nyha_class' and type(value) is str and type(method_value(field, value)) is int):
            return 'invalid_type_for_field'
    uncertainty_text = '' if field in HISTORY_LABELS else clinical_literal(field, surrounding)
    if re.search(_UNKNOWN, uncertainty_text, re.I):
        return 'uncertain_source'
    if field in FACT_LABELS and field not in HISTORY_LABELS and not label and not continuation and not binding:
        return 'field_label_not_in_quote'
    if type(value) in (int, float):
        if not math.isfinite(value):
            return 'nonfinite_value'
        from provoke.clinical.inputs import method_value
        ordinal_value=method_value(field,quote,literal_span=True) if field=='nyha_class' else None
        if ordinal_value!=value and not any(float(n) == value for n in re.findall(r'(?<![\d.])-?\d+(?:\.\d+)?', quote)):
            return 'numeric_value_not_in_quote'
        unit = (item['unit'] or '').lower().replace(' ', '')
        dimensionless=field in ('max_wall_thickness_z','la_diameter_z') and unit in UNITS[field]
        ordinal_unit=field=='nyha_class' and unit in UNITS[field]
        shared_unit = (binding or {}).get('shared_unit_span')
        if not unit or not (dimensionless or ordinal_unit or shared_unit) and not re.search(re.escape(unit), quote.replace(' ', '').lower()):
            return 'unit_not_in_quote'
        if field in UNITS and unit not in UNITS[field]:
            return 'unsupported_unit_for_field'
        if field in FACT_LABELS and not binding:
            label = re.search(FACT_LABELS[field], quote, re.I)
            tail = quote[label.end():] if label else quote
            correction = re.search(r'应为|更正为|改为|正确(?:值)?(?:为|是)|corrected\s+to', tail, re.I) if item['update'] == 'correction' else None
            if correction:
                if any(other != field and re.search(FACT_LABELS[other], tail[:correction.start()], re.I)
                       for other in UNITS if other in FACT_LABELS):
                    return 'ambiguous_correction_field'
                if observation_subject(source, start + label.end() + correction.end(), patient_id) != item['subject_id']:
                    return 'wrong_subject'
                tail = tail[correction.end():]
            elif re.search(r'录入错误|作废|(?:原|旧)(?:值|记录).{0,12}(?:错|误|无效)',quote):
                return 'withdrawn_numeric_observation'
            pattern=r'(-?\d+(?:\.\d+)?)' if dimensionless else r'(-?\d+(?:\.\d+)?)\s*(' + unit_pattern(UNITS[field]) + r')'
            match=re.search(pattern,tail,re.I)
            if ordinal_unit:
                if ordinal_value!=value:return 'value_not_bound_to_field_or_correction'
            elif not match or float(match[1])!=value or not dimensionless and match[2].lower()!=unit:
                return 'value_not_bound_to_field_or_correction'
            if match and field in MEASUREMENT_CONDITIONS:
                # A parent sentence must not lend another measurement's condition to this value.
                position = len(quote) - len(tail) + match.start()
                left = max(quote.rfind(delimiter, 0, position) for delimiter in '，,、') + 1
                right = re.search(r'[，,、]', quote[position:])
                clause = quote[left:position + right.start()] if right else quote[left:]
                mentioned = [p for p in MEASUREMENT_CONDITIONS[field].values() if re.search(p, surrounding, re.I)]
                if continuation or len(mentioned) > 1:
                    measurement_context = clause
        if not binding and re.search(_NEGATIVE, quote, re.I):
            return 'negated_numeric_observation'
    elif type(value) is bool:
        if field in HISTORY_LABELS:
            pass  # Event-local polarity was checked above; another event may remain unknown.
        elif field in _LABELS:
            selected=next((s for s in source_spans([source]) if s['id']==item.get('span_id')
                or not item.get('span_id') and s['text']==quote),None)
            if selected and ':part' in selected['id']:
                parent=next(s for s in source_spans([source]) if s['id']==selected['id'].rsplit(':part',1)[0])
                parent_values=_observations(field,parent['text'])
                if parent_values and all(v is False for v in parent_values) and value is True:
                    return 'boolean_definition_or_polarity_unverified'
            observations = _observations(field, surrounding)
            if not observations or any(v is None or v != value for v in observations):
                return 'boolean_definition_or_polarity_unverified'
        else:
            occurrences = list(re.finditer(FACT_LABELS[field], quote, re.I)) if label else [None]
            for occurrence in occurrences:
                prefix = re.split(r'[；;。\n，,]', quote[:occurrence.start()])[-1] if occurrence else ''
                clause = prefix + re.split(r'[；;。\n，,]', quote[occurrence.start():], maxsplit=1)[0] if occurrence else quote
                if re.search(r'(?:不能|无法|难以)\s*$', prefix):
                    return 'uncertain_source'
                negated = bool(re.search(_NEGATIVE, clause, re.I) or re.search(r'(?:未|不)\s*$', prefix))
                if (not negated) != value:
                    return 'boolean_polarity_unverified'
        if (item['status'] == 'negated') != (value is False):
            return 'status_polarity_mismatch'
    elif type(value) is str:
        from provoke.clinical.inputs import method_value
        if field=='nyha_class' and method_value(field,value) != method_value(field,quote,literal_span=True):
            return 'value_not_bound_to_field_or_correction'
        if value not in quote and method_value(field, quote, literal_span=True) != (method_value(field,value) if field=='nyha_class' else value):
            return 'text_value_not_in_quote'
        if method_value(field, quote, literal_span=True) != quote and re.search(_NEGATIVE, surrounding, re.I):
            return 'negated_method_observation'
    elif value is None:
        return 'known_value_cannot_be_null'
    if field in MEASUREMENT_CONDITIONS:
        condition = item.get('condition') or ''
        patterns = MEASUREMENT_CONDITIONS[field]
        if condition not in patterns or (binding.get('condition') != condition if binding else not re.search(patterns[condition], measurement_context, re.I)):
            return 'unverified_measurement_condition'
    phase = item.get('treatment_phase')
    planned = bool(re.search(r'计划|拟|将|考虑|planned|plan|consider', quote, re.I))
    if (phase == 'planned') != planned and (phase is not None or planned):
        return 'unverified_treatment_phase'
    if field == 'prior_septal_reduction' and value is True and phase not in ('planned', 'prior'):
        return 'unverified_treatment_phase'
    return None


def raw_observations(sources: list[dict]) -> list[dict]:
    """Preserve every scalar/unit span even when clinical field assignment fails."""
    observations = []
    for source in sources:
        offset = 0
        for clause in re.split(r'[；;。\n]', source['text']):
            owner = observation_subject(source, offset, source.get('patient_id', 'patient'))
            if re.search(_UNKNOWN, clause, re.I):
                owner = observation_subject(source, offset + re.search(_UNKNOWN, clause, re.I).start(), source.get('patient_id', 'patient'))
                observations.append({'source_id': source['id'], 'subject_id': owner, 'date': source.get('date'),
                    'value': None, 'unit': None, 'quote': clause.strip(), 'label_text': clause.strip(), 'status': 'unknown',
                    'validation': 'literal_uncertainty_only_no_clinical_field_assignment'})
            for match in re.finditer(r'(-?\d+(?:\.\d+)?)\s*(mm\s*Hg(?![A-Za-z])|' + unit_pattern(['mm','cm','%','％','bpm','次/分钟','次/分','岁','year','years']) + r')', clause, re.I):
                owner = observation_subject(source, offset + match.start(), source.get('patient_id', 'patient'))
                observations.append({'source_id': source['id'], 'subject_id': owner,
                    'date': source.get('date'), 'value': float(match[1]), 'unit': match[2], 'quote': clause.strip(),
                    'start': offset+match.start(), 'end': offset+match.end(),
                    'occurrence_id': f"{source['id']}:{offset+match.start()}:{offset+match.end()}",
                    'label_text': clause[:match.start()].strip(), 'status': 'unknown' if re.search(_UNKNOWN, clause, re.I) else 'known',
                    'validation': 'literal_span_only_no_clinical_field_assignment'})
            offset += len(clause) + 1
    return observations


def merge_observations(existing: list[dict], proposals: list[dict], turn: int) -> list[dict]:
    observations = copy.deepcopy(existing)
    identity = ('source_id', 'subject_id', 'date', 'start', 'end', 'occurrence_id', 'quote', 'value', 'unit', 'status')
    for proposal in proposals:
        if not any(all(old.get(k) == proposal.get(k) for k in identity) for old in observations):
            observations.append(dict(copy.deepcopy(proposal), id=f'o{turn}_{len(observations) + 1}'))
    return observations


def observation_covered(observation: dict, fact: dict) -> bool:
    """Only omit a literal span when a current fact binds that same occurrence."""
    binding = fact.get('binding') or {}
    start, end = observation.get('start'), observation.get('end')
    return bool(fact.get('active') and fact.get('status') in ('known', 'negated')
        and observation.get('status') == 'known'
        and all(fact.get(k) == observation.get(k) for k in ('source_id', 'subject_id', 'value', 'unit'))
        and (not fact.get('date') or not observation.get('date') or fact['date'] == observation['date'])
        and binding.get('source_id', fact.get('source_id')) == observation.get('source_id')
        and type(start) is int and type(end) is int and type(binding.get('end')) is int
        and binding.get('start') == start and start < binding['end'] <= end)


def merge_facts(existing: list[dict], proposals: list[dict], turn: int) -> list[dict]:
    from provoke.clinical.context import equivalent
    facts = copy.deepcopy(existing)
    for proposal in proposals:
        new = copy.deepcopy(proposal)
        if new['field'] in HISTORY_LABELS:
            matches = [f for f in facts if f['active'] and f['subject_id']==new['subject_id'] and f['field']==new['field']]
            if any(all(f.get(k)==new.get(k) for k in ('source_id','quote','value','status')) for f in matches):
                continue
            if new['update']=='correction':
                targets = [f for f in matches if (not new.get('date') or f.get('date')==new['date'])
                    and (f.get('binding') or {}).get('history',{}).get('scope') == (new.get('binding') or {}).get('history',{}).get('scope')]
                if len(targets)==1:
                    for old in targets:old.update(active=False,superseded_at_turn=turn)
            elif new['status'] in ('known','negated'):
                for old in matches:
                    if (old['status']=='unknown' and old.get('turn',turn)<turn and old.get('date')==new.get('date')
                            and (new.get('binding') or {}).get('history',{}).get('scope')=='prior_to_assessment'):
                        old.update(active=False,superseded_at_turn=turn)
            new.update(id=f'f{turn}_{len(facts)+1}',version=len(facts)+1,turn=turn,active=True)
            facts.append(new)
            continue
        replaced = set((new.get('binding') or {}).get('replaces_occurrence_ids', []))
        for old in facts:
            if (old.get('binding') or {}).get('occurrence_id') in replaced:
                old.update(active=False, superseded_at_turn=turn)
        if new['update']=='correction' and not new.get('modality'):
            targets=[f for f in facts if f['active'] and all(f.get(k)==new.get(k)
                for k in ('subject_id','field','condition','treatment_phase')) and
                (not new.get('date') or f.get('date')==new['date'])]
            contexts={(f.get('date'),f.get('modality')) for f in targets}
            if len(contexts)==1:
                # A correction updates one known measurement; its user-source remains distinct.
                prior_date,new['modality']=next(iter(contexts))
                new['date']=new.get('date') or prior_date
        if new['update'] == 'correction' and not new.get('date'):
            candidates = [f for f in facts if f['active'] and all(f.get(k) == new.get(k)
                          for k in ('subject_id', 'field', 'condition', 'treatment_phase', 'modality'))]
            dates = {f.get('date') for f in candidates}
            if len(dates) == 1:
                new['date'] = next(iter(dates))
        matches = [f for f in facts if f['active'] and
                   all(f.get(k) == new.get(k) for k in ('subject_id', 'field', 'date', 'condition', 'treatment_phase', 'modality'))]
        if any(equivalent(f, new) and f['status'] == new['status'] and f['source_id'] == new['source_id'] for f in matches):
            continue
        if new['update'] == 'new' and new['status'] in ('known', 'negated') and matches and all(
                f['status'] == 'unknown' and f.get('turn', turn) < turn for f in matches):
            for old in matches:
                old['active'] = False
                old['superseded_at_turn'] = turn
            matches = []
        if new['update'] == 'correction':
            for old in matches:
                old['active'] = False
                old['superseded_at_turn'] = turn
        elif matches and any(not equivalent(f, new) or f['status'] != new['status'] for f in matches):
            for old in matches:
                old['status'] = 'conflicting'
            new['status'], new['value'] = 'conflicting', None
        new.update(id=f'f{turn}_{len(facts) + 1}', version=len(facts) + 1, turn=turn, active=True)
        facts.append(new)
    return facts


def current_facts(facts: list[dict], subject_id: str) -> dict:
    """Historical adult-tool view; general consumers use clinical_context.clinical_view."""
    from provoke.clinical.inputs import current_facts as select
    return select(facts, subject_id)


def calculator_inputs(facts: list[dict], subject_id: str) -> tuple:
    from provoke.clinical.inputs import calculator_inputs as select
    return select(facts, subject_id)


def invalidate_calculations(calculations: list[dict], facts: list[dict], subject_id: str) -> list:
    from provoke.clinical.inputs import invalidate_calculations as invalidate
    return invalidate(calculations, facts, subject_id)


def is_correction(text: str) -> bool:
    return bool(re.search(r'更正|纠正|改为|写错|correction|correct|amend|(?:原|之前|先前).{0,12}(?:有误|错误)|(?:核对|复核).{0,30}(?:应为|应是)',text,re.I))


def register_withdrawals(facts: list[dict], sources: list[dict], patient_id: str, turn: int) -> list[dict]:
    """An explicit withdrawal cannot stay current while extraction is unavailable."""
    pending = []
    for source in sources:
        for field in {f['field'] for f in facts if f['active'] and f['subject_id']==patient_id}:
            label = re.search(FACT_LABELS.get(field, re.escape(field)), source['text'], re.I)
            if not label:
                continue
            prefix = source['text'][:label.start()]
            dates = re.findall(r'\d{4}-\d{2}-\d{2}', prefix)
            quote = re.split(r'[；;。\n]', source['text'][label.start():])[0][:1200]
            correction = is_correction(source['text'])
            if not correction:
                quote = re.split(r'[，,]', quote, maxsplit=1)[0]
            if not correction and not re.search(_UNKNOWN, quote, re.I):
                continue
            target_date = dates[-1] if dates else source.get('date')
            conditions = [name for name, pattern in MEASUREMENT_CONDITIONS.get(field, {}).items() if re.search(pattern, quote, re.I)]
            targets = [f for f in facts if f['active'] and f['subject_id']==patient_id and f['field']==field
                       and (not target_date or f.get('date')==target_date)
                       and (not conditions or f.get('condition') in conditions)]
            contexts = {(f.get('date'),f.get('condition'),f.get('modality'),f.get('treatment_phase')) for f in targets}
            if len(contexts)!=1:
                continue
            old = targets[-1]
            proposal = {k: old.get(k) for k in Fact.model_fields}
            proposal.update(value=None, status='unknown', date=dates[-1] if dates else source.get('date'),
                            source_id=source['id'], quote=quote, update='correction' if correction else 'new',
                            modality=source.get('kind') if source.get('kind') != 'user' else None)
            proposal['binding'] = dict(replaces_occurrence_ids=[f['binding']['occurrence_id'] for f in targets
                if (f.get('binding') or {}).get('occurrence_id')])
            if validate_fact(proposal, [source], patient_id) is None:
                pending.append(proposal)
    return merge_facts(facts, pending, turn)


def invalidate_observations(observations: list[dict], facts: list[dict]) -> list[dict]:
    rows = copy.deepcopy(observations)
    replaced = {ref for f in facts for ref in (f.get('binding') or {}).get('replaces_occurrence_ids', [])}
    for row in rows:
        if row.get('occurrence_id'):
            if row['occurrence_id'] in replaced or any(not f['active'] and
                    (f.get('binding') or {}).get('occurrence_id') == row['occurrence_id'] for f in facts) or any(
                    f['status'] in ('unknown','conflicting') and f['source_id']==row['source_id'] and f['subject_id']==row['subject_id']
                    and re.search(FACT_LABELS.get(f['field'], r'(?!)'), row['quote'], re.I) for f in facts):
                row['validity'] = 'stale'
            continue
        if any((not f['active'] or f['status'] in ('unknown', 'conflicting')) and f['source_id'] == row['source_id'] and f['subject_id'] == row['subject_id'] and
               re.search(_LABELS.get(f['field'], r'(?!)'), row['quote'], re.I) for f in facts):
            row['validity'] = 'stale'
    return rows
