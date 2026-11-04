"""Evaluation scheduling proof only; never changes Agent state or recovery."""
import hashlib
import json
import sqlite3
from contextlib import closing

LEGACY_POLICY = "saved_action_parameter_failure_v1"
POLICY = "saved_completed_action_failure_v2"


def other_checkpoints(path, conversation):
    if not path.exists():
        return {}
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("checkpoint database integrity failure")
        result = {}
        for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            quoted = '"' + table.replace('"', '""') + '"'
            columns = [r[1] for r in db.execute(f"PRAGMA table_info({quoted})")]
            if "thread_id" in columns:
                rows = db.execute(f"SELECT * FROM {quoted} WHERE thread_id != ?", (conversation,)).fetchall()
                result[table] = hashlib.sha256(repr(sorted(rows, key=repr)).encode()).hexdigest()
        return result


def checkpoint_proof(graph, conversation, result):
    state = graph.graph.get_state({"configurable": {"thread_id": conversation}})
    saved = dict(state.values)
    if saved.get("conversation_id") != conversation:
        raise ValueError("checkpoint conversation mismatch")
    if not saved or any(result.get(k) != v for k, v in saved.items()):
        raise ValueError("checkpoint/result mismatch")
    if state.next or state.tasks or saved.get("pending") or saved.get("retry_decision"):
        raise ValueError("pending checkpoint execution")
    if saved.get("node_status", {}).get("persistence") != "completed":
        raise ValueError("persistence not completed")
    return {"saved_state_matches": True, "no_pending_execution": True,
            "conversation_id": conversation, "saved_turn": saved.get("turn")}



def recovered_protocol_call(result):
    """Only the one recorded, adjacent successful resubmission resolves its first call."""
    recovery = result.get('action_resubmission') or {}
    calls = [c for c in result.get('calls', []) if c.get('model_attempt')]
    first = [i for i,c in enumerate(calls) if c.get('call_id') == recovery.get('first_call_id')]
    response = [i for i,c in enumerate(calls) if c.get('call_id') == recovery.get('response_call_id')]
    if len(first) != 1 or len(response) != 1 or response[0] != first[0]+1 or recovery.get('extra_model_requests') != 1:
        return None
    before, after = calls[first[0]], calls[response[0]]
    if (before.get('status') != 'invalid_action' or not before.get('action_resubmission_allowed')
            or not before.get('action_protocol_error') or after.get('status') != 'completed'
            or before.get('stage') not in ('understanding','decision') or after.get('stage') != before['stage']
            or recovery.get('submission_stage') != before['stage']
            or any(c.get('http_status') != 200 or c.get('cancellation_unconfirmed') or c.get('model_attempt_unknown')
                   or type((c.get('usage') or {}).get('total_tokens')) is not int for c in (before,after))):
        return None
    if recovery.get('status') == 'response_parsed' or recovery.get('status') == 'text_handoff' and after.get('action_text_handoff') is True:
        return before['call_id']
    return None


def classify(result, events, ledger_before, ledger_after, proof, other_unchanged, *, allow_complete_text=False):
    """Only a replay-proven schema or current-original reference rejection is local."""
    def stop(reason):
        return dict(scope="batch", reason=reason)
    if not proof or proof.get("saved_state_matches") is not True or proof.get("no_pending_execution") is not True or not other_unchanged:
        return stop("save_or_isolation_not_proven")
    if any(ledger_after.get(k) for k in ("pending_reservations", "unknown_usage_calls", "cancellation_unconfirmed", "overrun")):
        return stop("unresolved_resource_or_request_state")
    calls = [c for c in result.get("calls", []) if c.get("model_attempt")]
    text_rejection = allow_complete_text and bool(calls) and calls[-1].get("action_protocol_error") is True
    structured_rejection = allow_complete_text and bool(calls) and calls[-1].get("stage") in ("understanding", "synthesis")
    recovered = recovered_protocol_call(result) if allow_complete_text else None
    if not calls or any((c.get("status") != "completed" and not (recovered and c.get("call_id") == recovered and c.get("status") == "invalid_action") and not ((text_rejection or structured_rejection) and i == len(calls)-1 and c.get("status") == "invalid_action")) or c.get("cancellation_unconfirmed") or
                        type((c.get("usage") or {}).get("total_tokens")) is not int for i, c in enumerate(calls)):
        return stop("unresolved_or_unclassified_call")
    if ledger_after["model_attempts"] - ledger_before["model_attempts"] != len(calls) or ledger_after["known_tokens"] - ledger_before["known_tokens"] != sum(c["usage"]["total_tokens"] for c in calls):
        return stop("ledger_result_mismatch")
    if structured_rejection:
        return completed_schema_failure(result, events, calls, proof)
    if text_rejection:
        return completed_text_failure(result, events, calls, proof)
    errors = result.get("errors", [])
    if (result.get("status") != "failed" or not result.get("execution_halted") or
        result.get("node_status", {}).get("decision") != "invalid_action" or
        not any(e.get("stage") == "action_contract" for e in errors) or
        any(e.get("stage") != "action_contract" and not (e.get("stage") == "synthesis" and e.get("error") == "execution_halted") for e in errors)):
        return stop("not_isolatable_action_parameter_failure")
    finished = [(i, e) for i, e in enumerate(events) if e.get("event") == "request_finished"]
    if not finished:
        return stop("missing_original_response")
    index, last = finished[-1]
    if last.get("call_id") != calls[-1].get("call_id"):
        return stop("trace_result_call_mismatch")
    try:
        raw = json.loads(last["raw_response"])
        choice, = raw["choices"]
        native, = choice["message"]["tool_calls"]
        if choice["finish_reason"] not in ("stop", "tool_calls") or last.get("stage") != "decision":
            return stop("not_complete_action_response")
        if raw["usage"]["total_tokens"] != calls[-1]["usage"]["total_tokens"]:
            return stop("original_usage_mismatch")
        function = native["function"]
        schema, = [t["function"]["parameters"] for t in last["request"]["tools"] if t["function"]["name"] == function["name"]]
        arguments = json.loads(function["arguments"])
        if not isinstance(arguments, dict):
            return stop("not_parsed_business_arguments")
        from toolbox import _check_arguments
        try:
            _check_arguments(arguments, schema)
        except ValueError as exc:
            rejection = str(exc)
        else:
            # Replay the shared reference validator on the actual wire view; never broaden to arbitrary business errors.
            if function['name'] != 'answer' or not any(e.get('error') == 'Assessment cites an original not sent in this action context' for e in errors):
                return stop("schema_rejection_not_proven")
            from context_pack import MARKER
            from evidence_plan import accept_assessments
            import copy
            wire_views = [json.loads(m['content'][len(MARKER):]) for m in last['request']['messages']
                          if isinstance(m.get('content'), str) and m['content'].startswith(MARKER)]
            if len(wire_views) != 1:
                return stop('current_action_view_not_proven')
            view = wire_views[0]
            if view.get('understanding') != result.get('task') or 'source_originals' not in view:
                return stop('current_action_view_not_proven')
            replay = copy.deepcopy(result)
            replay['context_evidence_ids'] = [eid for row in view['source_originals']
                for eid in [row['evidence_id']] + row.get('alias_evidence_ids', [])]
            try:
                accept_assessments(replay, arguments.get('evidence_assessments', []))
            except ValueError as exc:
                rejection = str(exc)
            else:
                return stop('reference_rejection_not_proven')
        records = [e['rejection'] for e in errors if e.get('stage') == 'action_contract' and e.get('rejection')]
        if records:
            digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
            expected = dict(call_id=last['call_id'], function=function['name'],
                arguments_sha256=digest(arguments), schema_sha256=digest(schema), kind='schema', execution_started=False)
            if records != [expected]:
                return stop('rejection_contract_identity_mismatch')
        elif not any(e.get("stage") == "action_contract" and e.get("error") == rejection for e in errors):
            # Historical records lack a typed boundary; keep their narrower proof path.
            return stop("rejection_reason_mismatch")
        if any(e.get("event", "").startswith("tool_") for e in events[index + 1:]):
            return stop("execution_after_rejected_action")
        if result.get("pending"):
            return stop("pending_action")
        return dict(scope="consultation", reason="saved_action_parameter_rejection", response_id=raw.get("id"),
                    rejected_function=function["name"], rejection=rejection, proof=proof,
                    other_consultations_unchanged=True, usage_known=True, rejected_action_not_executed=True)
    except (KeyError, ValueError, TypeError):
        return stop("response_cannot_be_reliably_classified")



def completed_schema_failure(result, events, calls, proof):
    """Replay a completed model shape rejection; never resume or accept its answer."""
    def stop(reason):
        return dict(scope="batch", reason=reason)
    stage = calls[-1]['stage']
    if result.get('status') != 'failed' or result.get('structured_answer') is not None or result.get('pending'):
        return stop('not_saved_structured_rejection')
    tools = result.get('tools', [])
    from clinical_tools import terminal_tool_result
    if any(not terminal_tool_result(t, tools) for t in tools):
        return stop('unresolved_tool_execution')
    by_id = {t['call_id']: t for t in tools}
    errors = result.get('errors', [])
    if not any(e.get('stage') in (stage, stage+'_contract') for e in errors) or any(
            e.get('stage') not in (stage, stage+'_contract') and not (e.get('stage') == 'tool'
            and e.get('tool_id') in by_id and e.get('status') == by_id[e['tool_id']]['status']) for e in errors):
        return stop('unclassified_structured_failure')
    finished = [(i,e) for i,e in enumerate(events) if e.get('event') == 'request_finished' and e.get('model_attempt')]
    try:
        if [e['call_id'] for _,e in finished] != [c['call_id'] for c in calls] or any(c.get('http_status') != 200 for c in calls):
            return stop('trace_result_call_mismatch')
        for (_,event), call in zip(finished, calls):
            if json.loads(event['raw_response'])['usage']['total_tokens'] != call['usage']['total_tokens']:
                return stop('original_usage_mismatch')
        index, last = finished[-1]
        raw = json.loads(last['raw_response']); choice, = raw['choices']; message = choice['message']
        if (last.get('stage') != stage or choice['finish_reason'] != 'stop' or message.get('tool_calls')
                or raw.get('model') != last['request']['model'] or not isinstance(message.get('content'), str)
                or not message['content'].strip()):
            return stop('not_complete_structured_response')
        actual = [e for e in events if e.get('event') == 'tool_execution']
        keys = ('call_id','tool_name','arguments','raw_result','status')
        if len(actual) != len(tools) or any(any(a.get(k) != t.get(k) for k in keys) for a,t in zip(actual,tools)):
            return stop('tool_execution_save_mismatch')
        if any(e.get('event','').startswith('tool_') for e in events[index+1:]):
            return stop('execution_after_rejected_response')
        schema = last['request']['response_format']['json_schema']['schema']
        from toolbox import _check_arguments
        from model_adapter import unique_json_object
        try:
            arguments = json.loads(message['content'], object_pairs_hook=unique_json_object)
            _check_arguments(arguments, schema)
        except (ValueError, TypeError) as exc:
            rejection = str(exc)
        else:
            rejection = 'Completed requested interpretation requires its current analysis reference'
            contract_errors = [e for e in errors if e.get('stage') != 'tool']
            if (stage != 'synthesis' or last['request']['response_format']['json_schema']['name'] != 'ClinicalText'
                    or contract_errors != [dict(stage='synthesis_contract', error=rejection)]
                    or 'interpret_genetic_result' not in (result.get('task',{}).get('required_work') or [])):
                return stop('schema_rejection_not_proven')
            from clinical_tools import genetic_analysis_current
            from verification import ClinicalText
            body = ClinicalText.model_validate(arguments)
            current = next((a for a in reversed(result.get('analyses',[])) if a.get('tool_name') == 'interpret_genetic_result'
                and a.get('validity') == 'current' and a.get('result',{}).get('status') in ('ok','partial')
                and genetic_analysis_current(a,result)), None)
            if current is None or body.support and current['id'] in body.support.analysis_refs:
                return stop('analysis_reference_rejection_not_proven')
        return dict(scope='consultation', reason='saved_structured_response_rejection', stage=stage,
            response_id=raw.get('id'), rejection=rejection, proof=proof, other_consultations_unchanged=True,
            usage_known=True, rejected_response_not_accepted=True, agent_stop_preserved=True)
    except (KeyError, ValueError, TypeError):
        return stop('response_cannot_be_reliably_classified')


def completed_text_failure(result, events, calls, proof):
    """A saved refusal remains a failed consultation; this never resumes the Agent."""
    def stop(reason):
        return dict(scope="batch", reason=reason)
    if (result.get("status") != "failed" or not result.get("execution_halted") or result.get("pending") or
        result.get("node_status", {}).get("decision") != "invalid_action" or
        any(c.get("http_status") != 200 for c in calls)):
        return stop("not_saved_complete_text_failure")
    finished = [(i,e) for i,e in enumerate(events) if e.get("event") == "request_finished" and e.get("model_attempt")]
    try:
        if [e["call_id"] for _,e in finished] != [c["call_id"] for c in calls]:
            return stop("trace_result_call_mismatch")
        for (_,event),call in zip(finished,calls):
            raw=json.loads(event["raw_response"])
            if raw["usage"]["total_tokens"] != call["usage"]["total_tokens"]:
                return stop("original_usage_mismatch")
        index,last=finished[-1]
        choice,=raw["choices"]
        message=choice["message"]
        if (last.get("stage") != "decision" or not last["request"].get("tools") or
            choice["finish_reason"] != "stop" or message.get("tool_calls") or
            not isinstance(message.get("content"),str) or not message["content"].strip()):
            return stop("not_complete_zero_call_text")
        if any(e.get("event", "").startswith("tool_") for e in events[index+1:]):
            return stop("execution_after_rejected_action")
        tools=result.get("tools",[])
        actual=[e for e in events if e.get("event")=="tool_execution"]
        # Compare stable saved outputs, not later context-use annotations.
        keys=("call_id","tool_name","arguments","raw_result","status")
        if len(actual)!=len(tools) or any(any(a.get(k)!=t.get(k) for k in keys) for a,t in zip(actual,tools)):
            return stop("tool_execution_save_mismatch")
        from clinical_tools import terminal_tool_result
        if any(not terminal_tool_result(t, tools) for t in tools):
            return stop("unresolved_tool_execution")
        by_id={t["call_id"]:t for t in tools}
        decision_errors=[]
        for error in result.get("errors",[]):
            if error.get("stage")=="tool":
                if error.get("tool_id") not in by_id or error.get("status")!=by_id[error["tool_id"]]["status"]:
                    return stop("unclassified_tool_failure")
            elif error.get("stage")=="decision" and error.get("status")=="invalid_action":
                decision_errors.append(error)
            elif not (error.get("stage")=="synthesis" and error.get("error")=="execution_halted"):
                return stop("unclassified_failure")
        if len(decision_errors)!=1:
            return stop("unclassified_decision_failure")
        return dict(scope="consultation",reason="saved_complete_action_text_rejection",response_id=raw.get("id"),
            proof=proof,other_consultations_unchanged=True,usage_known=True,rejected_action_not_executed=True,
            agent_stop_preserved=True)
    except (KeyError,ValueError,TypeError):
        return stop("response_cannot_be_reliably_classified")


def execution_counts(cases, data, arms):
    rows = {r["case_id"]: r for r in data["rows"]}
    groups = {}
    for case in cases:
        groups.setdefault(case.get("conversation_id", case["id"]), []).append(case)
    counts = {}
    for arm in arms:
        def status(case):
            value = rows.get(case["id"], {}).get(arm)
            if arm == "agent" and case["id"] in data.get("evaluation_errors", {}):
                return "failed"
            if value is None:
                return "not_started"
            # Research delivery is execution completion, never medical approval.
            return "completed" if value.get("status") == "completed" or value.get("research_can_continue") is True else "failed"
        values = [status(c) for c in cases]
        turns = dict(planned=len(cases), started=sum(v != "not_started" for v in values), completed=values.count("completed"), failed=values.count("failed"), not_started=values.count("not_started"))
        kinds = []
        for group in groups.values():
            states = [status(c) for c in group]
            kinds.append("failed" if "failed" in states else "completed" if all(s == "completed" for s in states) else "not_started" if all(s == "not_started" for s in states) else "incomplete")
        consultations = dict(planned=len(groups), started=sum(k != "not_started" for k in kinds), completed=kinds.count("completed"), failed=kinds.count("failed"), not_started=kinds.count("not_started"), incomplete=kinds.count("incomplete"), completion_rate_all_planned=kinds.count("completed") / len(groups) if groups else None)
        counts[arm] = dict(turns=turns, consultations=consultations)
    return counts
