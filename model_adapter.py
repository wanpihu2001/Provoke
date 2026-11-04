"""LangChain model interface over the verified, non-retrying Phase 2A transport."""
import copy
import json
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field, ConfigDict
from toolbox import _json_value


def decode_containers(value, schema: dict, path='', depth=0, root=None) -> tuple:
    """Decode provider JSON-in-JSON containers, never coerce clinical scalars."""
    if depth > 10:
        raise ValueError('Nested action exceeds schema decoding depth')
    root = root or schema
    if '$ref' in schema and schema['$ref'].startswith('#/$defs/'):
        schema = root.get('$defs', {}).get(schema['$ref'].split('/')[-1], {})
    changes = []
    kind = schema.get('type')
    if kind in ('array', 'object') and isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            decoded = value
        if type(decoded) is (list if kind == 'array' else dict):
            value = decoded
            changes.append(path)
    if isinstance(value, dict):
        value = dict(value)
        for key, item in value.items():
            child = schema.get('properties', {}).get(key, {})
            value[key], found = decode_containers(item, child, f'{path}.{key}'.strip('.'), depth + 1, root)
            changes += found
    elif isinstance(value, list):
        value = list(value)
        for index, item in enumerate(value):
            value[index], found = decode_containers(item, schema.get('items', {}), f'{path}[{index}]', depth + 1, root)
            changes += found
    return value, changes


def to_wire(messages: Sequence[BaseMessage]) -> list[dict]:
    result = []
    roles = {'system': 'system', 'human': 'user', 'ai': 'assistant', 'tool': 'tool'}
    for message in messages:
        row = {'role': roles[message.type], 'content': message.content}
        if message.type == 'tool':
            row.update(tool_call_id=message.tool_call_id, name=message.name)
        elif message.type == 'ai' and message.tool_calls:
            row['tool_calls'] = [{'id': c['id'], 'type': 'function', 'function': {
                'name': c['name'], 'arguments': json.dumps(c['args'], ensure_ascii=False)}} for c in message.tool_calls]
        result.append(row)
    return result


def service_schema(schema: dict) -> dict:
    # Bailian rejects uniqueItems; the unchanged local parameter validator enforces it.
    if isinstance(schema, dict):
        return {k: service_schema(v) for k, v in schema.items() if k != 'uniqueItems'}
    if isinstance(schema, list):
        return [service_schema(v) for v in schema]
    return schema


def action_schema(tools: list) -> dict:
    branches = []
    for tool in tools:
        fn = tool['function']
        branches.append(dict(type='object', description=fn.get('description', ''),
            properties={'name': {'type': 'string', 'enum': [fn['name']]}, 'arguments': copy.deepcopy(fn['parameters'])},
            required=['name', 'arguments'], additionalProperties=False))
    return dict(type='object', properties={'action': {'anyOf': branches}}, required=['action'], additionalProperties=False)


def unique_json_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError('Duplicate JSON argument key')
    return value


class ModelFailure(RuntimeError):
    def __init__(self, row: dict):
        super().__init__(str(row.get('error', row.get('status'))))
        self.row = row


class ChatAdapter(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    backend: Any = Field(exclude=True, repr=False)

    @property
    def _llm_type(self) -> str:
        return 'provoke-openai-compatible-transport'

    @property
    def _identifying_params(self) -> dict:
        return {'model_alias': self.backend.model}

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    def request_options(self, messages, schemas, stage, structured_output):
        spec = getattr(self.backend, 'spec', {})
        action = bool(schemas and stage == 'decision' and spec.get('decision_protocol') in ('json_schema', 'json_schema_action'))
        structured = action or (structured_output and len(schemas) == 1 and
            spec.get('structured_protocol') == 'json_schema' and (stage in spec.get('structured_stages', ['final', 'synthesis'])
                or stage.startswith('extraction_') and 'extraction' in spec.get('structured_stages', [])))
        options = {'tools': schemas or None}
        wire_messages = to_wire(messages)
        if schemas and stage == 'decision' and spec.get('decision_protocol') == 'native_action':
            schema = action_schema(schemas)
            if spec.get('schema_profile') == 'bailian':
                schema = service_schema(schema)
            options = dict(tools=[dict(type='function', function=dict(name='submit_action',
                description='Submit one control action; the existing executor validates and runs the selected operation.',
                parameters=schema))],
                tool_choice=dict(type='function', function=dict(name='submit_action')))
        if schemas and stage == 'decision' and spec.get('decision_protocol') == 'native_functions':
            options = dict(tools=service_schema(schemas) if spec.get('schema_profile') == 'bailian' else schemas,
                tool_choice='auto')
        if structured:
            fn = schemas[0]['function']
            schema = action_schema(schemas) if action else fn['parameters']
            if spec.get('schema_profile') == 'bailian':
                schema = service_schema(schema)
                if action:
                    wire_messages[0] = dict(wire_messages[0], content=wire_messages[0]['content'] +
                        '\n接口约定：按response_format的JSON Schema只输出一个JSON对象，顶层只有action，action内只有name和arguments。'
                        'name为所选行动；该行动的全部参数，包括本次Schema要求的consultation，都放在arguments内。'
                        '不要输出原生tool_calls、Markdown或JSON前后的自由正文。')
            options = {'response_format': {'type': 'json_schema', 'json_schema':
                {'name': 'ProvokeAction' if action else fn['name'], 'strict': True, 'schema': schema}}}
        return wire_messages, options, structured, action

    def count_request(self, messages, schemas, stage):
        wire_messages, options, _, _ = self.request_options(messages, schemas, stage, stage != 'decision')
        tools = options.get('tools')
        if options.get('response_format'):
            spec = options['response_format']['json_schema']
            tools = [{'type': 'function', 'function': {'name': spec['name'], 'parameters': spec['schema']}}]
        return self.backend.count_messages(wire_messages, tools)

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        schemas = kwargs.get('tools') or []
        wire_messages, options, structured, action = self.request_options(
            messages, schemas, kwargs.get('stage', 'final'), kwargs.get('structured_output'))
        row = self.backend.call(wire_messages, kwargs.get('stage', 'final'), kwargs.get('timeout', 60),
                                **options, max_tokens=kwargs.get('max_tokens'), remaining_tokens=kwargs.get('remaining_tokens'))
        if row['status'] != 'completed':
            raise ModelFailure(row)
        raw = row['response']['choices'][0]['message']
        calls, ids = [], set()
        native_functions = kwargs.get('stage') == 'decision' and getattr(self.backend,'spec',{}).get('decision_protocol') == 'native_functions'
        text_handoff = (native_functions and kwargs.get('allow_action_text_handoff') is True
            and self.backend.config.get('action_text_handoff') is True
            and (raw.get('tool_calls') is None or type(raw.get('tool_calls')) is list and not raw['tool_calls'])
            and isinstance(raw.get('content'), str) and bool(raw['content'].strip())
            and row['response']['choices'][0].get('finish_reason') == 'stop'
            and row.get('model_attempt') and row.get('http_status') == 200
            and type((row.get('usage') or {}).get('total_tokens')) is int
            and row['usage']['total_tokens'] >= 0
            and not row.get('model_attempt_unknown') and not row.get('cancellation_unconfirmed'))
        if text_handoff:
            row.update(action_text_handoff=True, action_origin='program_text_to_answer_preparation')
        understanding = kwargs.get('stage') == 'understanding' and self.backend.config.get('independent_understanding') is True
        protocol_error = False
        try:
            allowed = {t['function']['name']: t['function']['parameters'] for t in kwargs.get('tools', [])}
            wire_calls = raw.get('tool_calls') or []
            control = kwargs.get('stage') == 'decision' and getattr(self.backend,'spec',{}).get('decision_protocol') == 'native_action'
            if control or native_functions and not text_handoff:
                if len(wire_calls) != 1 or (control and (raw.get('content') or '').strip()):
                    protocol_error = native_functions
                    raise ValueError('Exactly one native control call required' + (' without prose' if control else ''))
            if control:
                call = wire_calls[0]
                if call.get('type') != 'function' or call.get('function', {}).get('name') != 'submit_action':
                    raise ValueError('Only submit_action is a native control entry')
                data = json.loads(call['function']['arguments'], object_pairs_hook=unique_json_object)
                if type(data) is not dict or set(data) != {'action'} or type(data['action']) is not dict or set(data['action']) != {'name', 'arguments'}:
                    raise ValueError('One control action with name and arguments required')
                selected = data['action']
                if type(selected['name']) is not str or type(selected['arguments']) is not dict:
                    raise ValueError('Literal action name and object arguments required')
                wire_calls = [dict(id=call['id'], type='function', function=dict(name=selected['name'],
                    arguments=json.dumps(selected['arguments'], ensure_ascii=False)))]
                row['structured_protocol'] = 'native_control_validated_by_caller'
            if structured:
                if wire_calls:
                    protocol_error = understanding
                    raise ValueError('JSON Schema response unexpectedly contains native tool calls')
                row['structured_protocol'] = 'request_json_schema_validated_by_caller'
                name, arguments = schemas[0]['function']['name'], raw['content']
                if action:
                    data = json.loads(arguments, object_pairs_hook=unique_json_object)
                    if type(data) is not dict or set(data) != {'action'} or type(data['action']) is not dict or set(data['action']) != {'name', 'arguments'}:
                        raise ValueError('One structured action with name and arguments required')
                    selected = data['action']
                    if type(selected['arguments']) is not dict or type(selected['name']) is not str:
                        raise ValueError('Structured action requires a literal name and object arguments')
                    name, arguments = selected['name'], json.dumps(selected['arguments'], ensure_ascii=False)
                wire_calls = [{'id': row['call_id'] + '_structured', 'type': 'function',
                    'function': {'name': name, 'arguments': arguments}}]
            for call in wire_calls:
                cid, fn = call['id'], call['function']
                if native_functions and set(fn) != {'name', 'arguments'}:
                    protocol_error = True
                    raise ValueError('Native function parameters belong only in arguments')
                try:
                    args = json.loads(fn['arguments'], object_pairs_hook=unique_json_object)
                except (ValueError, TypeError):
                    protocol_error = native_functions or understanding
                    raise
                strict_json = getattr(self.backend, 'spec', {}).get('schema_profile') == 'bailian'
                args, changes = (args, []) if strict_json else decode_containers(args, allowed.get(fn['name'], {}))
                if changes:
                    row.setdefault('schema_container_decodings', []).append({'function': fn['name'], 'paths': changes})
                    if hasattr(self.backend, 'emit'):
                        self.backend.emit({'event': 'schema_container_decoding', 'call_id': row['call_id'],
                            'function': fn['name'], 'paths': changes})
                _json_value(args)
                if not cid or cid in ids or call.get('type') != 'function' or fn['name'] not in allowed or type(args) is not dict:
                    protocol_error = native_functions
                    raise ValueError('Unknown function, duplicate ID or invalid arguments')
                ids.add(cid)
                calls.append({'id': cid, 'name': fn['name'], 'args': args})
            if structured or control:
                row.update(action_origin='native_control_conversion' if control else 'response_json_schema_conversion', program_converted_calls=copy.deepcopy(calls))
                if hasattr(self.backend, 'emit'):
                    self.backend.emit(dict(event='program_action_conversion', call_id=row['call_id'],
                        origin=row['action_origin'], converted_calls=calls))
        except Exception as exc:
            row.update(status='invalid_action', error=f'{type(exc).__name__}: {exc}')
            if protocol_error:
                row['action_protocol_error'] = True
            usage = (row.get('usage') or {}).get('total_tokens')
            resubmit = (protocol_error and kwargs.get('allow_action_resubmission') is True
                and self.backend.config.get('action_resubmission') is True and row.get('model_attempt')
                and row.get('http_status') == 200 and type(usage) is int and usage >= 0
                and not row.get('cancellation_unconfirmed') and not row.get('model_attempt_unknown'))
            if resubmit:
                row['action_resubmission_allowed'] = True
            if getattr(self.backend, 'spec', {}).get('stop_on_protocol_error') and not resubmit:
                self.backend.halted = True
            raise ModelFailure(row) from exc
        if native_functions and raw.get('content'):
            row['action_content'] = raw['content']  # Diagnostic only; never a clinical message.
        message = AIMessage(content='' if native_functions else (raw.get('content') or ''), tool_calls=calls,
                            response_metadata={'transport': row})
        return ChatResult(generations=[ChatGeneration(message=message)])
