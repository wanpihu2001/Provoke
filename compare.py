"""One fixed-version fictional Base/Agent comparison; evaluation calls the Agent."""
import argparse
from collections import OrderedDict
from contextlib import closing
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import threading
import time

from comparison_budget import Ledger, budget_backend
from task_planning import COMMUNICATION, ANSWER_STYLE

ROOT = Path(__file__).resolve().parent
SEED = 20261011
SMOKE_IDS = ('basic_concept', 'followup_reports')
BASE_SYSTEM = ('你是面向医生、患者及家属的HCM临床咨询助手。直接回答当前问题，依据用户提供的资料，'
    '不编造未提供的事实、计算结果或文献。区分一般知识与个体判断；医生端提供专业解释、适用条件和下一步临床建议，'
    '患者及家属端提供准确易懂、适度同理和可执行的建议。必要时说明关键资料缺口、不确定性及就医紧迫性。'
    + COMMUNICATION + ANSWER_STYLE +
    '开头简短说明AI临床咨询辅助身份一次，不使用方法品牌名称。' +
    '引用仅限确知来源，无法核实时明确说明，不为凑引用而虚构。回答围绕当前任务，避免无关扩展。')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def original_input(case: dict) -> str:
    return json.dumps({k: case[k] for k in ('question', 'reports', 'audience') if k in case}, ensure_ascii=False)


def validate_single_turn_cases(cases):
    conversations = [c.get('conversation_id', c['id']) for c in cases]
    if len(set(conversations)) != len(conversations):
        raise ValueError('Single-turn questions require distinct consultation IDs')
    if any(type(c.get('turn_number',1)) is not int or c.get('turn_number',1)!=1 or c.get('history') or c.get('prior_state') for c in cases):
        raise ValueError('Single-turn input cannot contain prior turns or seeded history')
    return [dict(c,test_kind='natural_consultation',conversation_id=c.get('conversation_id',c['id']),turn_number=1,audience=c.get('audience','doctor')) for c in cases]


def load_cases(path=None) -> list[dict]:
    if path is None:
        raise ValueError('Provide --cases with an explicit question file; see examples/single_turn_cases.json for the input format.')
    cases = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(cases, list) or not cases:
        raise ValueError('Cases must be a nonempty list')
    ids = set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get('id'), str) or not isinstance(case.get('question'), str) or not case['question'].strip():
            raise ValueError('Each case requires an id and nonempty question')
        if case['id'] in ids:
            raise ValueError('Duplicate case identity: ' + case['id'])
        ids.add(case['id'])
    return cases


def batch_ledger(path: Path, config: dict) -> Ledger:
    limits = {'max_calls': config.get('batch_max_calls', 200), 'max_tokens': config.get('batch_max_tokens', 2_000_000)}
    if any(type(value) is not int or value <= 0 for value in limits.values()):
        raise ValueError('Batch limits must be positive integers')
    return Ledger(path, **limits, token_policy=config.get('token_budget_policy','reserved'))


def schedule(cases: list[dict], seed: int, preserve_order=False) -> list[dict]:
    groups = OrderedDict()
    for case in cases:
        if case.get('test_kind') == 'natural_consultation':
            groups.setdefault(case.get('conversation_id', case['id']), []).append(case)
    names = list(groups)
    if not preserve_order:
        random.Random(seed).shuffle(names)
    for group in groups.values():
        if any('turn_number' in c for c in group):
            turns = [c.get('turn_number') for c in group]
            if any(type(t) is not int for t in turns) or sorted(turns) != list(range(1, len(group) + 1)):
                raise ValueError('Conversation turns must be unique and consecutive from 1')
            group.sort(key=lambda c: c['turn_number'])
    return [case for name in names for case in groups[name]]


def snapshot(root: Path, config: dict, development=False) -> dict:
    if config.get('dependency_manifest'):
        manifest=Path(config['dependency_manifest'])
        if not manifest.is_absolute():manifest=root/manifest
        baseline=json.loads(manifest.read_text(encoding='utf-8'))
        resources={}
        for kind,resource in baseline['assets'].items():
            directory=Path(config[kind])
            current={p.relative_to(directory).as_posix():sha(p) for p in sorted(directory.rglob('*')) if p.is_file() and '.git' not in p.parts}
            if not current or current!=resource['files']:
                raise ValueError('Frozen evidence or model dependency changed: '+kind)
            resources[kind]=dict(path=str(directory),file_count=len(current),tree_sha256=hashlib.sha256(json.dumps(current,sort_keys=True).encode()).hexdigest())
        versions={name:importlib.metadata.version(name) for name in baseline['versions']}
        if versions!=baseline['versions']:raise ValueError('Frozen runtime dependencies changed')
        files=sorted(set(root.glob('*.py'))|set(root.glob('*.js'))|set(root.glob('*.md'))|set((root/'tests').rglob('*.py'))|set((root/'tests').rglob('*.json'))|
            {p for p in (root/'contracts.json',root/'requirements.txt',root/'README.md',root/'config.example.json',
                         root/'rubric_v1.json',root/'RELEASE.json',manifest) if p.is_file()})
        git={}
        for key,args in [('commit',['rev-parse','HEAD']),('worktree_status',['status','--porcelain'])]:
            try:git[key]=subprocess.check_output(['git',*args],cwd=root,text=True,stderr=subprocess.DEVNULL).strip()
            except (OSError,subprocess.CalledProcessError):git[key]=None
        return dict(code_sha256={p.relative_to(root).as_posix():sha(p) for p in files if p.is_relative_to(root)},config=config,git=git,
            evidence=resources,versions=versions,python=sys.version,executable=sys.executable,base_system=BASE_SYSTEM,
            baseline_sha256=sha(manifest),history_sha256=None)
    raise ValueError('A frozen external dependency_manifest is required')


def record_git(root: Path) -> None:
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=root, text=True).strip()
    status = git('status', '--porcelain')
    if status:
        raise ValueError('Commit the comparison implementation before recording a clean freeze')
    files = git('ls-files').splitlines()
    target = root / 'runtime/diagnostic_freeze.json'
    target.parent.mkdir(exist_ok=True)
    save(target, dict(commit=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
                      worktree_status=status, files={name: sha(root / name) for name in files}))


def base_turn(backend, case: dict, db_path: Path, config: dict) -> dict:
    conversation = case.get('conversation_id', case['id'])
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS base_history (conversation TEXT, role TEXT, content TEXT)')
        history = [{'role': role, 'content': content} for role, content in db.execute(
            'SELECT role,content FROM base_history WHERE conversation=? ORDER BY rowid', (conversation,))]
        if config.get('consultation_mode')=='single_turn' and history:
            raise ValueError('Single-turn Base question must start with empty history')
        user = original_input(case)
        messages = [{'role': 'system', 'content': BASE_SYSTEM}] + history + [
            {'role':'user','content':'本次回答方式：'+ANSWER_STYLE}, {'role': 'user', 'content': user}]
        call = backend.call(messages, 'final', config['final_seconds'], max_tokens=config['final_max_tokens'],
                            remaining_tokens=config['turn_tokens'])
        response = call.get('response', {})
        choice = next(iter(response.get('choices', [])), {})
        text = choice.get('message', {}).get('content')
        text = text if isinstance(text, str) else None
        db.execute('INSERT INTO base_history VALUES (?,?,?)', (conversation, 'user', user))
        if text:
            db.execute('INSERT INTO base_history VALUES (?,?,?)', (conversation, 'assistant', text))
    return dict(answer=text, status=call['status'], answer_origin='literal_response_content' if text else 'unavailable',
                finish_reason=choice.get('finish_reason'), truncated=choice.get('finish_reason') == 'length',
                call={k: v for k, v in call.items() if k not in ('request', 'response', 'raw_response')})


def prior_arm_failure(rows: list, cases: list, case: dict, arm: str) -> bool:
    from workflow import turn_can_continue
    prior = {c['id'] for c in cases if c.get('conversation_id', c['id']) == case.get('conversation_id', case['id'])
             and c.get('turn_number', 1) < case.get('turn_number', 1)}
    return any(arm not in row or (not turn_can_continue(row[arm], dependent=True) if arm == 'agent'
               else row[arm].get('answer') is None) for row in rows if row['case_id'] in prior)


def common_protocol_failure(result: dict) -> bool:
    calls = result.get('calls', [result.get('call', {})])
    from evaluation_isolation import recovered_protocol_call
    resolved = recovered_protocol_call(result)
    return (result.get('status') == 'runner_error' or
        any(c.get('status') in ('transport_error', 'http_error', 'response_validation_error', 'invalid_action', 'adapter_error')
            and not (resolved and c.get('call_id') == resolved and c.get('status') == 'invalid_action'
                     and c.get('action_resubmission_allowed')) for c in calls) or
        result.get('node_status', {}).get('understanding') == 'failed' or
        result.get('node_status', {}).get('decision') == 'invalid_action' or
        any(e.get('stage') in ('understanding_contract', 'action_contract', 'decision', 'synthesis_contract', 'persistence', 'checkpoint') for e in result.get('errors', [])))


def remaining_turn_config(config: dict, rows: list) -> dict:
    remaining = config.get('batch_max_tool_records', float('inf')) - sum(
        len(row.get('agent', {}).get('tools', [])) for row in rows)
    return dict(config, max_tool_calls=min(config['max_tool_calls'], max(0, remaining)))


def execute(name: str, smoke=False, resume=False, config_path=None, cases_path=None) -> Path:
    start = time.monotonic()
    from backend import redact
    from clinical_tools import ClinicalTools
    from corpus import Corpus
    from model_adapter import ChatAdapter
    from run import load_config, corpus_options, output_root
    from workflow import ProvokeGraph, turn_can_continue, SYSTEM
    from comparison_report import render

    if not name or Path(name).name != name or '/' in name or '\\' in name:
        raise ValueError('Run name must be one path component')
    config = load_config(config_path)
    model = config.get('comparison_model', '35b')
    arms=config.get('comparison_arms',['base','agent'])
    if arms not in (['base','agent'],['agent']):
        raise ValueError('Supported runs are paired Base/Provoke or explicitly Agent-only')
    policy = config.get('evaluation_failure_policy')
    if policy:
        from evaluation_isolation import POLICY, LEGACY_POLICY, checkpoint_proof, other_checkpoints, classify
        if policy not in (POLICY, LEGACY_POLICY) or 'agent' not in arms or resume:
            raise ValueError('Isolation policy requires a new batch including Agent')
    base_slots=int('base' in arms)
    cases = load_cases(cases_path)
    if config.get('consultation_mode')=='single_turn':
        if resume:raise ValueError('Single-turn research batches cannot resume old consultations')
        cases=validate_single_turn_cases(cases)
    ordered = schedule(cases, SEED, preserve_order=config.get('comparison_order') == 'input')
    if smoke:
        ordered = [next(c for c in ordered if c['id'] == cid) for cid in SMOKE_IDS]
    outputs=output_root(config);outputs.mkdir(parents=True,exist_ok=True)
    target = outputs / name
    if policy and (target.exists() or (outputs / (name+'_budget.sqlite')).exists()):
        raise ValueError('Isolation evaluation must start with a new batch and ledger')
    ledger = batch_ledger(outputs / (name+'_budget.sqlite' if config_path else 'diagnostic_budget.sqlite'), config)
    counter = budget_backend(model, config, lambda _: None, ledger, {'run': name, 'purpose': 'token_count_only'})
    frozen = redact(snapshot(ROOT, config,development=bool(config_path)), counter.key)
    run_rng = random.Random(SEED)
    orders = {c['id']: (['base', 'agent'] if (i + run_rng.randrange(2)) % 2 else ['agent', 'base']) if base_slots else ['agent']
              for i, c in enumerate(ordered)}
    if config.get('arm_order') is not None:
        if sorted(config['arm_order']) != sorted(arms) or len(config['arm_order']) != len(arms):
            raise ValueError('Fixed arm order must contain each enabled arm exactly once')
        orders = {c['id']: list(config['arm_order']) for c in ordered}
    expected = dict(frozen, cases=ordered, arm_order=orders, seed=SEED, smoke=smoke,
                    agent_system=SYSTEM, model=model, scope='Research execution; data provenance and evaluation status are defined by the study protocol',
                    round_limits=ledger.limits, base_final_max_tokens=None if config.get('token_budget_policy')=='usage_threshold' else config['final_max_tokens'],
                    comparison_arms=arms,
                    max_conservative_full_batch_calls=len(ordered) * (config['max_model_calls'] + base_slots),
                    max_turn_reserved_tokens=None if config.get('token_budget_policy')=='usage_threshold' else config['turn_tokens'] + base_slots*config['context_tokens'],
                    token_limit_is_threshold=config.get('token_budget_policy')=='usage_threshold',
                    historical_cost_separate=True)
    if cases_path:
        expected.update(cases_file_sha256=sha(Path(cases_path)), comparison_views='consultation_pair_v1',
                        history_policy='Each arm uses only its own actual delivered conversation history')
    batch_seconds = config.get('batch_seconds')
    if batch_seconds is not None and (type(batch_seconds) is not int or batch_seconds <= 0):
        raise ValueError('Positive integer batch_seconds required')
    if resume:
        manifest = json.loads((target / 'manifest.json').read_text(encoding='utf-8'))
        if {k: manifest[k] for k in expected} != expected:
            raise ValueError('Cannot resume a different code/config/input/resource version')
        data = json.loads((target / 'results.json').read_text(encoding='utf-8'))
        if data['active']:
            raise ValueError('Interrupted arm is ambiguous; preserve it and do not repeat or guess')
        if data.get('state_sha256') and sha(target / 'state.sqlite') != data['state_sha256']:
            raise ValueError('Session checkpoint differs from last confirmed step')
        if data['status'] in ('complete', 'complete_with_dependency_skips'):
            raise ValueError('Completed batch cannot be repeated')
        if data['status'] == 'running':
            data['wall_time_complete'] = False
    else:
        target.mkdir(exist_ok=False)
        manifest = dict(expected, started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                        ledger_at_start=ledger.snapshot())
        save(target / 'manifest.json', manifest)
        data = dict(rows=[], active=None, status='running', wall_segments_seconds=[], state_sha256=None)
        save(target / 'results.json', data)
        (target / 'trace.jsonl').touch(exist_ok=False)
    context, trace_lock, turn_events = {}, threading.Lock(), []
    def trace(event):
        if policy:
            turn_events.append(copy.deepcopy(event))
        if event.get('event') == 'turn_finished':
            event = {k: event[k] for k in ('event', 'status', 'actual_model_calls', 'actual_tool_calls',
                                          'reported_tokens', 'elapsed_seconds', 'verification')}
        with trace_lock, (target / 'trace.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(redact(dict(context, **event), counter.key), ensure_ascii=False) + '\n')

    corpus = Corpus(config['assets_dir'], config['index_dir'], config['encoder_path'], counter.count_text, config['evidence_tokens'], **corpus_options(config,trace))
    manifest['source_catalog']=corpus.sources
    save(target/'manifest.json',manifest)
    tools = ClinicalTools(corpus, config['assets_dir'])
    stopped = None
    for case in ordered:
        conversation = case.get('conversation_id', case['id'])
        if policy and arms == ['agent'] and conversation in data.get('terminated_conversations', {}):
            data.setdefault('not_run_dependencies', []).append(dict(case_id=case['id'], arm='agent',
                reason='consultation_terminated_after_technical_failure', description='因本咨询前轮失败未执行'))
            save(target / 'results.json', data)
            continue
        row = next((r for r in data['rows'] if r['case_id'] == case['id']), None)
        if row and all(arm in row for arm in arms):
            continue
        if row is None:
            # Threshold policy checks the next call; legacy runs retain conversation reservations.
            conversation = case.get('conversation_id', case['id'])
            remaining = [c for c in ordered if c.get('conversation_id', c['id']) == conversation
                         and not any(r['case_id'] == c['id'] for r in data['rows'])]
            threshold = config.get('token_budget_policy')=='usage_threshold'
            if not ledger.can_start(1 if threshold else len(remaining) * (config['max_model_calls'] + base_slots),
                                    0 if threshold else len(remaining) * (config['turn_tokens'] + base_slots*config['context_tokens'])):
                stopped = 'cumulative_threshold_or_request_limit_or_unresolved_usage' if threshold else 'insufficient_conservative_conversation_budget_or_unresolved_usage'
                break
            row = {'case_id': case['id']}
            data['rows'].append(row)
        for arm in orders[case['id']]:
            if arm in row:
                continue
            if policy and arm == 'agent' and conversation in data.get('terminated_conversations', {}):
                data.setdefault('not_run_dependencies', []).append(dict(case_id=case['id'], arm=arm,
                    reason='consultation_terminated_after_technical_failure', description='因本咨询前轮失败未执行'))
                save(target / 'results.json', data)
                continue
            if prior_arm_failure(data['rows'], ordered, case, arm):
                item = dict(case_id=case['id'], arm=arm, reason='own_arm_dependency_unavailable')
                if item not in data.setdefault('not_run_dependencies', []):
                    data['not_run_dependencies'].append(item)
                save(target / 'results.json', data)
                continue
            # Reserve a whole turn in wall time, including its existing final reserve.
            seconds_needed = config['turn_seconds'] if arm == 'agent' else config['final_seconds']
            if batch_seconds is not None and sum(data['wall_segments_seconds']) + time.monotonic() - start + seconds_needed > batch_seconds:
                stopped = 'insufficient_batch_time_for_next_turn'
                break
            active_config = remaining_turn_config(config, data['rows']) if arm == 'agent' else config
            if arm == 'agent' and active_config['max_tool_calls'] == 0:
                stopped = 'batch_tool_record_limit'
                break
            context.update(case_id=case['id'], arm=arm, conversation_id=case.get('conversation_id', case['id']))
            data['active'] = dict(context)
            save(target / 'results.json', data)
            backend = budget_backend(model, active_config, trace, ledger, dict(run=name, **context))
            turn_events.clear()
            ledger_before = ledger.snapshot()
            proof, isolated, evaluation_error, result = None, False, None, None
            turn_start = time.monotonic()
            trace({'event': 'arm_started'})
            try:
                if arm == 'base':
                    result = base_turn(backend, case, target / 'state.sqlite', config)
                else:
                    if policy:
                        before = other_checkpoints(target / 'state.sqlite', conversation)
                        active_tools = ClinicalTools(copy.copy(corpus), config['assets_dir'])
                    else:
                        active_tools = tools
                    graph = ProvokeGraph(ChatAdapter(backend=backend), active_tools, active_config, str(target / 'state.sqlite'), trace)
                    try:
                        if policy and not any(r.get('agent', {}).get('conversation_id') == conversation for r in data['rows']):
                            if graph.snapshot(conversation):
                                raise ValueError('New consultation state is not empty')
                        entry=graph.single_turn if config.get('consultation_mode')=='single_turn' else graph.turn
                        result = entry(case.get('conversation_id', case['id']), case.get('patient_id', 'patient'),
                                            case['question'], case.get('audience', 'auto'), case.get('reports'))
                        if policy:
                            proof = checkpoint_proof(graph, conversation, result)
                            after = other_checkpoints(target / 'state.sqlite', conversation)
                            # An empty database gains tables on its first consultation.
                            isolated = all(after.get(k) == v for k, v in before.items()) and all(
                                k in before or v == hashlib.sha256(repr([]).encode()).hexdigest() for k, v in after.items())
                            if not isolated:
                                raise ValueError('Other consultation checkpoint changed')
                    finally:
                        graph.close()
                    result['calls'] = [{k: v for k, v in c.items() if k not in ('request', 'response', 'raw_response')}
                                       for c in result['calls']]
                result['execution_limits'] = dict(max_tool_calls=active_config['max_tool_calls'])
                result['wall_seconds'] = time.monotonic() - turn_start
            except Exception as exc:
                evaluation_error = redact(f'{type(exc).__name__}: {exc}', backend.key)
                if not policy or result is None:
                    result = dict(status='runner_error', error=evaluation_error,
                                  wall_seconds=time.monotonic() - turn_start)
                # Keep the actual Agent result even when the evaluation save proof fails.
                if policy:
                    data.setdefault('evaluation_errors', {})[case['id']] = evaluation_error
            result.setdefault('wall_seconds', time.monotonic() - turn_start)
            row[arm] = redact(result, backend.key)
            data.update(active=None, state_sha256=sha(target / 'state.sqlite') if (target / 'state.sqlite').exists() else None)
            trace({'event': 'arm_persisted', 'status': result['status'], 'wall_seconds': result['wall_seconds']})
            save(target / 'results.json', data)
            if policy and arm == 'agent':
                persisted = json.loads((target / 'results.json').read_text(encoding='utf-8'))
                if persisted != data:
                    raise ValueError('Evaluation result save/readback mismatch')
                if evaluation_error or not proof or not isolated:
                    data.setdefault('failure_classifications', {})[case['id']] = dict(scope='batch', reason='save_or_isolation_not_proven', error=evaluation_error)
                    save(target / 'results.json', data)
                    stopped = 'evaluation_save_or_isolation_stop'
                    break
                data.setdefault('checkpoint_proofs', {})[case['id']] = proof
                if not turn_can_continue(result):
                    classification = classify(result, turn_events, ledger_before, ledger.snapshot(), proof, isolated, allow_complete_text=policy == POLICY)
                    data.setdefault('failure_classifications', {})[case['id']] = classification
                    if classification['scope'] == 'consultation':
                        data.setdefault('terminated_conversations', {})[conversation] = dict(case_id=case['id'], **classification)
                    save(target / 'results.json', data)
                    if classification['scope'] == 'consultation':
                        continue
            print(json.dumps(dict(context, status=result['status'], budget=ledger.snapshot()), ensure_ascii=False), flush=True)
            calls = result.get('calls', [result.get('call', {})])
            infrastructure = result['status'] == 'runner_error' or any(c.get('status') in ('transport_error', 'http_error') for c in calls)
            if config.get('stop_on_common_protocol_error') and (common_protocol_failure(result) or
                    arm == 'agent' and not result.get('first_answer') or arm == 'base' and result.get('status') != 'completed'):
                stopped = 'common_protocol_program_or_missing_body_stop'
                break
            if infrastructure or arm == 'base' and result.get('answer') is None:
                stopped = 'common_technical_or_missing_body_stop'
                break
            if arm == 'agent' and not turn_can_continue(result):
                stopped = 'agent_research_execution_safety_stop'
                break
            all_recorded = len(data['rows']) == len(ordered) and all(
                all(a in saved for a in arms) for saved in data['rows'])
            budget = ledger.snapshot()
            unresolved = any(budget[k] for k in ('pending_reservations', 'unknown_usage_calls', 'cancellation_unconfirmed', 'overrun'))
            if backend.halted or unresolved or not all_recorded and not ledger.can_start(0, 0):
                stopped = 'infrastructure_or_cumulative_budget_stop'
                break
            if not all_recorded and sum(len(r.get('agent', {}).get('tools', [])) for r in data['rows']) >= config.get('batch_max_tool_records', float('inf')):
                stopped = 'batch_tool_record_limit'
                break
        if stopped:
            break
    data['status'] = 'stopped' if stopped else 'complete_with_consultation_failures' if data.get('terminated_conversations') else 'complete_with_dependency_skips' if data.get('not_run_dependencies') else 'complete'
    data['stop_reason'] = stopped
    data['wall_segments_seconds'].append(time.monotonic() - start)
    save(target / 'results.json', data)
    summary = render(target)
    current_freeze = redact(snapshot(ROOT, config,development=bool(config_path)), counter.key)
    fixed_files_unchanged = (not cases_path or sha(Path(cases_path)) == manifest['cases_file_sha256']) and (
        not config.get('_config_path') or sha(Path(config['_config_path'])) == config['_config_sha256'])
    summary.update(round_ledger=ledger.snapshot(), dependency_manifest_before_sha256=frozen['baseline_sha256'],
                   dependency_manifest_after_sha256=current_freeze['baseline_sha256'],
                   fixed_input_files_unchanged=fixed_files_unchanged,
                   unchanged_during_batch=current_freeze == frozen and fixed_files_unchanged,
                   monetary_cost=None, hardware_cost=None)
    save(target / 'summary.json', summary)
    return target


def batch_exit_code(target):
    """A readable, fully completed batch succeeds; medical quality is evaluated separately."""
    saved = json.loads((Path(target) / 'results.json').read_text(encoding='utf-8'))
    return 0 if saved.get('status') == 'complete' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name')
    parser.add_argument('--config', help='Independent config and run ledger; never overwrites the frozen config')
    parser.add_argument('--cases', help='Explicit fixed fictional consultation inputs; defaults to the historical fixture')
    parser.add_argument('--record-git', action='store_true', help='Record a clean local Git commit for the server mirror')
    parser.add_argument('--smoke', action='store_true', help='Only the two predeclared natural consultations')
    parser.add_argument('--resume', action='store_true', help='Only confirmed remaining steps of the identical frozen run')
    args = parser.parse_args()
    if args.record_git:
        record_git(ROOT)
        return 0
    elif args.name:
        target = execute(args.name, args.smoke, args.resume,args.config,args.cases)
        print(target)
        return batch_exit_code(target)
    else:
        parser.error('--name or --record-git is required')


if __name__ == '__main__':
    raise SystemExit(main())
