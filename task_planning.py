"""Goal-based clinical task contracts; capability names do not encode diseases."""
from typing import Literal
import copy
from pydantic import BaseModel, ConfigDict, Field


COMMUNICATION = ('围绕用户本轮想理解、解读、比较、核对、准备就诊或讨论决策的诉求回答。'
    '按明确身份、提问方式和请求深度选择表达，不凭术语认定医生；身份不明时清楚中性，不为开场额外追问。'
    '直接承接本轮问题；后轮自然承接，不重复前答。'
    '后轮优先解释新资料改变什么、哪些判断保持不变以及对当前问题的影响，仅重述理解这些变化必需的前情，不照搬整篇前答。'
    '回应明确的担忧、困惑和偏好，不臆测情绪或套安慰；尊重选择，说明判断范围与有用下一步。'
    '患者端解释关键术语与实际意义；医生端按问题深度保留可辨认的指南来源和版本。'
    '风险按当前相关性说明，不保证低风险；已提供但未接纳不说成患者未提供，也不据此要求重复检查。'
    '未完成工作如实用自然语言解释，不归咎患者，不在临床正文展示状态码、JSON字段或工具失败术语。')



PROVOKE_OPENING = '我是Provoke，您的肥厚型心肌病智能助手。'
ANSWER_STYLE = ('在任何标题之前，正文第一段先用一句简短自然的话回应本次实际诉求，随后再进入标题和回答；不复述病史、不预写医学结论，也不重复产品固定身份句。'
    '围绕用户实际子问题作答，每个问题先直接回答，再给必要理由和就近的适用条件；标题随问题变化，避免疾病知识目录式综述。'
    '下一步说明先核对什么、依据结果再考虑什么、哪些变化需提前或急诊就医；利用已提供的资料，不把缺少个体评估变成通用数字处方或净获益保证。'
    '计算结果连起采用资料、结局、时间窗、真实数值、组别和用途；比较检测先讲各自目的。未问到且不改变当前处理的机制、人群患病率和治疗支线可以省略。'
    '使用短段落、必要的小标题、加粗、编号和列表，不使用表格；保留关键数值、适用条件和实际子问题，不因取消表格删减内容。')



def user_requested_end(question: str) -> bool:
    import re
    # shortcut: standalone closing phrases only; unrecognized wording keeps preparation, revisit if an explicit entry intent is added.
    return bool(re.fullmatch(r'\s*(?:(?:谢谢|好的)[，,。！!\s]*)?请?(?:结束(?:本次|这次)?(?:咨询|对话)|先到这里|先这样|再见|bye|stop)[，,。！!\s]*(?:谢谢[。！!\s]*)?', question, re.I))


class EvidenceQuestion(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    question: str = Field(min_length=1, max_length=600, description='围绕一项本轮诉求、包含必要人群及适用条件的完整取证问题；不是答案或指定来源。')
    priority: Literal['primary','secondary']


class Consultation(BaseModel):
    """Brief current-turn understanding; never an executable clinical plan."""
    model_config = ConfigDict(extra='forbid', strict=True)
    evidence_questions: list[EvidenceQuestion] | None = Field(default=None,max_length=6)
    goals: list[str] | None = Field(default=None, min_length=1, max_length=6, description="仅复述用户待解决的问题；不写医学答案、预期结论或操作清单")
    audience: Literal['doctor', 'patient', 'family', 'unknown'] | None = None
    subject_id: str | None = Field(description='本轮问题焦点：已登记或原文明确提及的既有对象标识；一般知识或对象未明可为null，不等于工具使用的对象或基因报告归属', min_length=1)
    urgency: Literal['routine', 'prompt', 'emergency']
    evidence_required: bool | None = None
    required_work: list[Literal['calculate_adult','calculate_hcm_af','interpret_genetic_result']] | None = Field(default=None,max_length=3,
        description='本轮实际需要执行的专门工作；无此类工作显式给空列表，未知不是空列表。产生或核验新的个人风险估计才声明calculate_adult或calculate_hcm_af；解释用户已提供的报告风险值、风险因素意义或有无模型不等于重新计算。具体遗传报告分类对本人或家属的意义可声明interpret_genetic_result；缺位点不阻断分类层解释，实际身份/范围和缺口仍由原入口核实。一般遗传原理不要求专门报告工具。声明不表示完成，不授权补造输入。')

    @classmethod
    def submission_schema(cls, audience: str, evidence_flow=False) -> dict:
        schema = cls.model_json_schema()
        if evidence_flow:
            schema['required'].append('evidence_questions')
            schema['properties']['evidence_questions'] = dict(type='array',maxItems=6,items={'$ref':'#/$defs/EvidenceQuestion'})
        else:
            schema['properties'].pop('evidence_questions',None)
            schema.get('$defs',{}).pop('EvidenceQuestion',None)
            if not schema.get('$defs'):schema.pop('$defs',None)
        schema['required'].append('required_work')
        schema['properties']['required_work'] = dict(type='array', maxItems=3,
            items=dict(type='string', enum=['calculate_adult','calculate_hcm_af','interpret_genetic_result']),
            description=schema['properties']['required_work']['description'])
        if audience != 'auto':schema['properties'].pop('audience')
        return schema

    @classmethod
    def accept(cls, data: dict, audience: str) -> tuple[dict, dict]:
        if not isinstance(data, dict):
            raise ValueError('Consultation must be an object')
        core = dict(data)
        core.pop('work_reason', None)
        names = ('goals', 'evidence_required', 'audience','required_work','evidence_questions')
        auxiliary = {k: core.pop(k) for k in names if k in core}
        accepted = cls.model_validate(core).model_dump(exclude_unset=True)
        records = {}
        for name in names:
            value = auxiliary.get(name)
            records[name] = dict(status='missing')
            if value is not None:
                try:
                    value = cls.model_validate(dict(core, **{name: value})).model_dump()[name]
                    if name == 'goals' and any(not g.strip() for g in value):
                        raise ValueError('Meaningful goals required')
                    if name == 'required_work' and len(value)!=len(set(value)):
                        raise ValueError('Unique current work required')
                    accepted[name] = value
                    records[name] = dict(status='accepted')
                except ValueError:
                    records[name] = dict(status='invalid', reason='invalid_type_or_value')
        if audience != 'auto':
            accepted['audience'] = audience
            records['audience']['used'] = 'entry'
        else:
            accepted.setdefault('audience', 'unknown')
            records['audience']['used'] = 'model' if records['audience']['status']=='accepted' else 'unknown'
        return accepted, records


class Goal(BaseModel):
    model_config = ConfigDict(extra='ignore')
    id: str
    objective: str
    priority: Literal['primary', 'secondary']
    task_type: str
    success_criteria: list[str]


class InformationNeed(BaseModel):
    model_config = ConfigDict(extra='ignore')
    id: str
    goal_ids: list[str]
    kind: Literal['patient_data', 'evidence', 'original_source', 'source_conditions', 'longitudinal', 'calculation']
    description: str
    fields: list[str] = Field(default_factory=list, description='Optional attention topics only; empty or omitted does not supply patient facts or satisfy tool inputs.')
    blocks: list[str] = Field(default_factory=list, description='Only dependent conclusions/actions, never a global refusal flag.')
    source_types: list[str] = Field(default_factory=list)
    time_sensitive: bool = False
    as_of: str | None = None
    region: str | None = None


class TaskPlan(BaseModel):
    model_config = ConfigDict(extra='forbid')
    goals: list[Goal] = Field(min_length=1, max_length=6)
    audience: Literal['doctor', 'patient', 'family', 'unknown']
    subject_id: str
    urgency: Literal['routine', 'prompt', 'emergency'] = 'routine'
    needs: list[InformationNeed] = Field(max_length=12)
    answerable_now: list[str]
    unresolved: list[str]
    end_consultation: bool


def reconcile_plan(plan: dict, state: dict) -> dict:
    plan = TaskPlan.model_validate(plan).model_dump()
    goal_ids = {g['id'] for g in plan['goals']}
    if len(goal_ids) != len(plan['goals']) or any(set(n['goal_ids']) - goal_ids for n in plan['needs']):
        raise ValueError('Unique goals and valid goal bindings required')
    if state.get('reports') and any(n['kind'] in ('longitudinal','calculation','source_conditions') for n in plan['needs']) and not any(n['kind']=='patient_data' for n in plan['needs']):
        plan['needs'].insert(0, dict(id='report_data', goal_ids=list(goal_ids), kind='patient_data',
            description='Ground the supplied reports', fields=[], blocks=['report_interpretation']))
    # An explicit end can suppress work, but only when supported by the actual message.
    plan['end_consultation'] = bool(plan['end_consultation'] and user_requested_end(state['question']))
    if plan['end_consultation'] or plan['urgency'] == 'emergency':
        plan['needs'] = []
    return plan


def task_progress(plan: dict, tools: list[dict], outcomes: list[dict]) -> dict:
    """Execution is evidence of work, never a certificate of goal fulfillment."""
    reported = {o['goal_id']: o for o in outcomes}
    goals = [dict(g, outcome=reported.get(g['id'], {'status': 'unassessed'})) for g in plan.get('goals', [])]
    status = ('unassessed' if not outcomes else 'model_reported_complete' if all(
        g['outcome']['status'] == 'addressed' for g in goals) else 'partial_or_unresolved')
    return {'completion_status': status, 'goals': goals,
        'executed_capabilities': sorted({t['metadata'].get('capability', t['tool_name']) for t in tools
            if t.get('status') in ('ok', 'partial') and t.get('metadata')}),
        'medical_task_completion': 'pending_developer_and_independent_review'}


def needed_capabilities(state: dict) -> set[str]:
    return {n['kind'] for n in state['task'].get('needs', [])}


def remaining_tools(state: dict, tools) -> list[str]:
    capabilities = needed_capabilities(state)
    if 'evidence' in capabilities:
        capabilities.add('original_source')
    completed = {t['tool_name'] for t in state['tools'] if t['status'] in ('ok', 'partial')}
    names = [name for name, contract in tools.contracts.items() if contract.get('capability') in capabilities and name not in completed]
    if 'source_conditions' in capabilities:
        names += [n for n in ('search_evidence', 'read_source') if n not in completed and n not in names]
        if 'extract_report' in tools.contracts and 'extract_report' not in completed and state.get('pending_source_ids'):
            names.append('extract_report')
    return names


def recoverable_sources(state: dict) -> list[str]:
    attempts = [t for t in state.get('tools', []) if t['tool_name']=='extract_report']
    return [sid for sid in state.get('pending_source_ids', []) if sum(
        t.get('raw_result', {}).get('extraction_passes', 1)
        for t in attempts if sid in t.get('raw_result', {}).get('source_ids', []) or sid in t.get('arguments', {}).get('source_ids', [])) < 2]


def reusable_calculations(state: dict, tools, name: str, arguments: dict) -> list[dict]:
    if (tools.contracts[name].get('capability') != 'calculation'
            or arguments != {'subject_id': state.get('patient_id')}
            or not hasattr(tools, 'input_status')):
        return []
    inputs = tools.input_status(name, state)
    if state.get('calculation_preparation_enabled') and hasattr(tools,'calculation_preparation') and tools.calculation_preparation(name,state):
        return []
    current = {c['id'] for c in state.get('calculations', []) if c.get('validity') == 'current'
               and c.get('subject_id') == state['patient_id']}
    # Exclude only when no existing preparation/recovery can change this result.
    return [t for t in state.get('tools', []) if t['tool_name'] == name and t.get('arguments') == arguments
            and t['call_id'] in current and t['status'] in ('ok', 'insufficient_data', 'not_applicable', 'engineering_stop')
            and t['raw_result'].get('effective_arguments') == inputs['values']
            and t['raw_result'].get('dependencies') == inputs['dependencies']]


def selectable_tools(state: dict, tools) -> list[str]:
    names = [name for name in tools.contracts if name != 'calculate_risk_kids']
    names = [name for name in names if not reusable_calculations(state, tools, name, {'subject_id': state.get('patient_id')})]
    recoverable = recoverable_sources(state)
    if not recoverable:
        names = [n for n in names if n != 'extract_report']
    if not any(f.get('active') for f in state.get('facts', [])):
        names = [n for n in names if n != 'compare_observations']
    has_hits = state.get('evidence') or any(t['tool_name'] == 'search_evidence' and t['status'] in ('ok', 'partial') for t in state['tools'])
    if not has_hits and 'search_evidence' in names:
        corpus=getattr(tools,'corpus',None)
        located=hasattr(corpus,'read_candidates') and any(t['tool_name']=='search_evidence' and t['status']=='insufficient_data' and
            any(c in t.get('model_result',{}).get('read_candidates',[]) for c in corpus.read_candidates(t.get('raw_result')))
            for t in state['tools'])
        names = [n for n in names if n != 'match_source_conditions' and (n != 'read_source' or located)]
    if 'match_source_conditions' in names and not state.get('evidence'):
        names.remove('match_source_conditions')
    return names


def reconcile_task(plan: dict, state: dict) -> dict:
    """Historical Phase 2B compatibility only; explicit user directives and patient updates outrank a fallible model plan."""
    import re
    from toolbox import _LABELS, _UNKNOWN
    plan = dict(plan)
    question = state['question']
    mentions = sum(bool(re.search(pattern, question, re.I)) for pattern in _LABELS.values())
    scalar = bool(re.search(r'\d+(?:\.\d+)?\s*(?:mm|cm|岁|%|years?)', question, re.I))
    update = mentions and (scalar or re.search(_UNKNOWN + r'|不知道|更正|纠正', question, re.I))
    plan['extract_needed'] = bool(plan.get('extract_needed') or state.get('reports') or
                                 (update and (state.get('facts') or mentions >= 2)))
    plan['evidence_needed'] = bool(plan.get('evidence_needed') or re.search(r'请.{0,8}(?:检索|查.{0,3}指南|查阅.{0,4}指南)|检索(?:指南|证据|并)|循证', question))
    plan['original_needed'] = bool(plan.get('original_needed') or re.search(r'展开.{0,8}(?:原文|指南)|调用\s*read_source|只读取', question))
    if re.search(r'暂不|不要|不需要', question) and re.search(r'(?:暂不|不要|不需要).{0,6}计算', question):
        plan['adult_risk_requested'] = False
    plan['end_consultation'] = bool(plan.get('end_consultation') and user_requested_end(question))
    if plan['end_consultation']:
        plan.update(extract_needed=False, evidence_needed=False, original_needed=False, adult_risk_requested=False)
    return plan





def work_results(state: dict, tools) -> dict:
    """Derived execution view, not a second plan or a certificate of clinical completion."""
    contracts = {n:c for n,c in getattr(tools, 'contracts', {}).items() if n != 'calculate_risk_kids'}
    attempts = [dict(tool_call_id=t['call_id'], tool_name=t['tool_name'],
        capability=t.get('metadata', {}).get('capability', contracts.get(t['tool_name'], {}).get('capability')),
        status=t['status'], reason=(t.get('model_result', {}).get('result', t.get('model_result', {}))
            if t['tool_name']=='interpret_genetic_result' else t.get('raw_result', {})).get('error') or
            (t.get('model_result', {}) if t['tool_name']=='interpret_genetic_result' else t.get('raw_result', {})).get('reason'))
        for t in state.get('tools', [])]
    needs = []
    for need in state.get('task', {}).get('needs', []):
        rows = [t for t in attempts if t['capability'] == need['kind'] or
            need['kind']=='evidence' and t['tool_name']=='read_source' and t['status'] in ('ok','partial')]
        inputs = [tools.input_status(name, state) for name,c in contracts.items()
            if c.get('capability') == need['kind'] == 'calculation' and hasattr(tools, 'input_status')]
        missing = sorted({f for v in inputs for f in v.get('missing_fields', [])})
        status = rows[-1]['status'] if rows else 'insufficient_data' if missing else 'not_executed'
        needs.append(dict(id=need['id'], goal_ids=need['goal_ids'], kind=need['kind'],
            status=status, attempts=rows, missing_fields=missing,
            gap_reasons={f:r for v in inputs for f,r in v.get('gap_reasons', {}).items()}))
    tool_status = {}
    for name in dict.fromkeys(list(contracts)+[t['tool_name'] for t in attempts]):
        contract=contracts.get(name,{})
        rows = [t for t in attempts if t['tool_name']==name]
        inputs = tools.input_status(name,state) if contract.get('capability')=='calculation' and hasattr(tools,'input_status') else {}
        business = [r for r in rows if r['status'] != 'skipped']
        tool_status[name] = dict(status=business[-1]['status'] if business else 'not_executed',
            latest_operation_status=rows[-1]['status'] if rows else 'not_executed',
            attempts=rows, input_status=inputs)
    required=[]
    for name in state.get('task',{}).get('required_work') or []:
        from clinical_tools import genetic_analysis_current
        records=state.get('analyses',[]) if name=='interpret_genetic_result' else state.get('calculations',[])
        found=next((r for r in reversed(records) if r.get('tool_name')==name and r['validity']=='current' and r['result'].get('status') in ('ok','partial')
                    and (name!='interpret_genetic_result' or genetic_analysis_current(r,state))),None)
        partial = found and found['result'].get('status') == 'partial'
        required.append(dict(tool_name=name,status='partial' if partial else 'completed' if found else 'unresolved',result_ref=found['id'] if found else None,
            reason='仅完成有界解释，仍有未完成事项。' if partial else None if found else tools.clinical_gap(name,state) if hasattr(tools,'clinical_gap') else '本项工作尚未完成。',
            scope=found['result'].get('interpretation_scope') if found else None,
            remaining=found['result'].get('unresolved', []) if partial else []))
    return dict(needs=needs, required_work=required,tool_status=tool_status, attempts=attempts, stop_reason=state.get('stop_reason'),
        extraction_unaccepted=[dict(source_id=r['fact']['source_id'],field=r['fact']['field'],reason=r['reason']) for t in state.get('tools', []) if t['tool_name']=='extract_report' for r in t.get('raw_result', {}).get('rejected', []) if not any(f.get('active') and all(f.get(k)==r['fact'].get(k) for k in ('source_id','field','date','condition','modality')) for f in state.get('facts', []))],
        recoverable_source_ids=recoverable_sources(state),
        pending_source_ids=state.get('pending_source_ids', []),
        calculation_results=[dict(calculation_ref=c['id'], result=c['result'], dependencies=c.get('dependencies', {}))
            for c in state.get('calculations', []) if c['validity']=='current' and c['result'].get('status')=='ok' and c.get('subject_id')==state.get('patient_id',c.get('subject_id'))],
        analysis_refs=[a['id'] for a in state.get('analyses', []) if a['validity']=='current'
            and a.get('result', {}).get('status') in ('ok','partial')],
        scope='Operation status only. Partial acquisition is not complete coverage; no applicable successful result means no individualized computed value. Planned work and model-reported completion are not results.')


def question_subject_ids(state: dict) -> set[str]:
    """Mentioned family roles authorize discussion focus, never transfer clinical data."""
    from clinical_state import source_spans, source_subject
    sources=state.get('sources',[])
    owners={s['id']:s['subject_id'] for s in sources}
    return ({state['patient_id']} | set(owners.values()) | {f['subject_id'] for f in state.get('facts',[])}
        | {source_subject(span['text'],state['patient_id'],owners[span['source_id']]) for span in source_spans([s for s in sources if s.get('text')])})


def previous_unfinished_work(state: dict) -> dict:
    """Snapshot declared unfinished work, never current inputs or an execution queue."""
    items = []
    for name in state.get('task', {}).get('required_work') or []:
        records = state.get('analyses', []) if name == 'interpret_genetic_result' else state.get('calculations', [])
        record = next((r for r in reversed(records) if r.get('tool_name') == name and r.get('validity') == 'current'), None)
        attempt = next((t for t in reversed(state.get('tools', [])) if t.get('tool_name') == name), None)
        if attempt and attempt.get('status') not in ('ok', 'partial', 'not_applicable') and (
                not record or record['id'] != attempt['call_id']):
            record = dict(id=attempt['call_id'], subject_id=attempt.get('arguments', {}).get('subject_id'),
                result=attempt.get('raw_result', {}))
        result = record.get('result', {}) if record else {}
        if result.get('status') in ('ok', 'not_applicable') or (result.get('status') == 'partial'
                and result.get('interpretation_scope') == 'reported_classification' and not result.get('unresolved')):
            continue
        inputs = result.get('input_status', {})
        items.append(dict(tool_name=name, record_ref=record.get('id') if record else None,
            subject_id=record.get('subject_id') if record else state['task'].get('subject_id'),
            status_at_previous_turn=result.get('status', 'not_executed'),
            missing_fields=inputs.get('missing_fields', result.get('missing_fields', result.get('missing_inputs', []))),
            error_code=result.get('error_code'), reason=result.get('reason', result.get('error')),
            gap_reasons=inputs.get('gap_reasons', {}), unresolved=result.get('unresolved', []),
            secondary_prevention_history=copy.deepcopy(inputs.get('secondary_prevention_history')),
            inputs_at_previous_turn=result.get('effective_arguments', inputs.get('values', {})),
            input_fact_refs=record.get('dependencies', {}) if record else {},
            source_ids=result.get('source_ids', attempt.get('arguments', {}).get('source_ids', []) if attempt else [])))
    return copy.deepcopy(dict(turn=state.get('turn'), goals=state['task'].get('goals', []),
        focus_subject_id=state['task'].get('subject_id'), items=items, new_source_ids=[],
        meaning='Historical unfinished status only; not current input verification, execution authorization or clinical certification.')) if items else {}


def current_work(state: dict, tools) -> dict:
    """One derived view; originals and full traces remain in the clinical records."""
    from clinical_context import clinical_view
    result = work_results(state, tools)
    result['tool_status']={name:value for name,value in result['tool_status'].items() if value['latest_operation_status']!='not_executed'}
    for value in result['tool_status'].values():
        value.pop('attempts', None)
    result.pop('needs', None)
    result.pop('attempts', None)
    result['understanding'] = state.get('task', {})
    if state.get('evidence_flow') is not None:
        from evidence_plan import coverage
        result['evidence_needs'] = coverage(state)
    if state.get('previous_work'):
        result['previous_work'] = copy.deepcopy(state['previous_work'])
    result['audience'] = state.get('audience', 'unknown')
    result['index_patient_id'] = state['patient_id']
    result['registered_subject_ids'] = sorted(question_subject_ids(state))
    result['understanding_auxiliary'] = state.get('understanding_auxiliary', {})
    result['turn'] = state.get('turn', 1)
    result['facts'] = [{k:v for k,v in f.items() if k not in ('quote','span_id')}
        for subject in {state['patient_id']} | {f['subject_id'] for f in state.get('facts', [])}
        for f in clinical_view(state.get('facts', []), subject)]
    genetic_sources = {sid for t in state.get('tools', []) if t['tool_name']=='interpret_genetic_result'
                       for sid in t.get('arguments', {}).get('source_ids', [])} | {
                       sid for a in state.get('analyses', []) if a.get('tool_name')=='interpret_genetic_result'
                       for sid in a.get('result', {}).get('source_ids', [])}
    result['sources'] = [s for s in state.get('sources', []) if s['id'] in result['recoverable_source_ids'] or
                        s['id'] in genetic_sources and s['subject_id']==state['patient_id']]
    result['results'] = [dict(call_id=t['call_id'], tool_name=t['tool_name'], result=t.get('model_result',{}))
        for t in state.get('tools', []) if t['status'] in ('ok','partial','empty','insufficient_data','not_applicable','failed','invalid_input','skipped')]
    current_ids = {e['evidence_id'] for t in state.get('tools', [])
        if t['status'] in ('ok','partial') and isinstance(t.get('raw_result'), dict)
        for e in t['raw_result'].get('evidence', []) if isinstance(e, dict) and e.get('evidence_id')}
    result['previously_read_evidence'] = [e for e in state.get('evidence', [])
        if e['evidence_id'] not in current_ids and e.get('original_text') and
        (not hasattr(tools, 'source_allowed') or tools.source_allowed(e['source_id'], state))]
    return result


def requires_evidence(state: dict) -> bool:
    """Same requirement as the historical evidence needs, now in brief understanding."""
    task=state.get('task',{})
    return bool(task.get('evidence_required') or any(n['kind'] in ('evidence','original_source','source_conditions') for n in task.get('needs',[])))
