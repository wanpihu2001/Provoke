"""Provider adapters, bounded HTTP and credential-safe request traces."""
import copy
from contextlib import contextmanager
import functools
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
import urllib.error
import urllib.request

from toolbox import _CATALOG, validate_action


def redact(value, key):
    if isinstance(value, str):
        return value.replace(key, '[REDACTED_CREDENTIAL]') if key else value
    if isinstance(value, list):
        return [redact(v, key) for v in value]
    if isinstance(value, dict):
        return {redact(k, key): redact(v, key) for k, v in value.items()}
    return value


def load_key(config):
    env_name = config.get('api_key_env', 'XFYUN_API_KEY')
    if os.environ.get(env_name):
        return os.environ[env_name]
    if not config.get('credential_file'):
        raise ValueError(f'Missing model API credential; set the {env_name} environment variable.')
    source = Path(config['credential_file']).read_text()
    match = re.search(r'Bearer\s+([^\s"\x27$\\]+)', source, re.I)
    if not match:
        raise ValueError('No literal credential found; credential script is never executed')
    return match.group(1)


def native_tools():
    tools = [copy.deepcopy(row['function_schema']) for row in _CATALOG['tools']]
    # Control decisions share the wire protocol; they never enter clinical dispatch.
    for name, description, properties, required in [
        ('answer', '结束控制阶段，下一阶段会生成答案。只提交ready=true，禁止添加answer字段或回答正文。',
         {'ready': {'type': 'boolean', 'enum': [True]}}, ['ready']),
        ('clarify', '缺失关键患者事实，进入澄清回答阶段。',
         {'information_gap': {'type': 'string', 'maxLength': 500}}, ['information_gap'])]:
        tools.append({'type': 'function', 'function': {'name': name, 'description': description,
            'parameters': {'type': 'object', 'properties': properties, 'required': required,
                           'additionalProperties': False}}})
    return tools


def normalize_response(response, protocol):
    choices = response.get('choices', [])
    if len(choices) != 1:
        raise ValueError('Exactly one response choice required')
    message = choices[0]['message']
    if protocol == 'native':
        calls = message.get('tool_calls')
        if not isinstance(calls, list) or not calls:
            raise ValueError('Native control response requires function calls')
        actions, ids = [], set()
        for call in calls:
            cid = call.get('id')
            if not isinstance(cid, str) or not cid or cid in ids or call.get('type') != 'function':
                raise ValueError('Invalid or duplicate function call ID')
            ids.add(cid)
            function = call['function']
            arguments = json.loads(function['arguments'])
            if function['name'] == 'answer':
                if not isinstance(arguments, dict) or set(arguments) != {'ready'} or arguments['ready'] is not True:
                    raise ValueError('answer requires only ready=true')
                action = {'action': 'answer'}
            elif function['name'] == 'clarify':
                if not isinstance(arguments, dict) or set(arguments) != {'information_gap'}:
                    raise ValueError('clarify requires only information_gap')
                action = {'action': 'clarify', **arguments}
            else:
                action = {'action': 'tool', 'tool_name': function['name'], 'arguments': arguments}
            validate_action(action)
            actions.append(action)
        if len(actions) > 1 and any(a['action'] != 'tool' for a in actions):
            raise ValueError('Control and clinical actions cannot be mixed')
        return actions
    if protocol == 'json_schema':
        content = re.sub(r'<think>\s*</think>', '', message.get('content', '')).strip()
        action = json.loads(content)
        validate_action(action)
        return [action]
    raise ValueError('Unverified protocol')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('Redirect refused: credentials must not be forwarded')


class CountingDeadline(TimeoutError):
    """No count request started: insufficient time for its full timeout."""


@contextmanager
def counting_budget(backend, seconds):
    previous = getattr(backend, 'count_deadline', None)
    if backend is not None:
        backend.count_deadline = min(previous or float('inf'), time.monotonic() + max(0, seconds))
    try:
        yield
    finally:
        if backend is not None:
            backend.count_deadline = previous


def bounded(function, seconds):
    """A client deadline cannot prove cancellation of remote inference or a worker."""
    output = queue.Queue(maxsize=1)
    def worker():
        try:
            output.put((True, function()))
        except Exception as exc:
            output.put((False, exc))
    threading.Thread(target=worker, daemon=True).start()
    try:
        ok, value = output.get(timeout=max(0.001, seconds))
    except queue.Empty:
        raise TimeoutError('Client deadline exceeded; cancellation unconfirmed') from None
    if not ok:
        raise value
    return value


def wire(url, body, headers, seconds):
    def send():
        request = urllib.request.Request(url, data=None if body is None else json.dumps(body, ensure_ascii=False).encode(), headers=headers)
        try:
            reply = urllib.request.build_opener(NoRedirect).open(request, timeout=seconds)
        except urllib.error.HTTPError as exc:
            reply = exc
        with reply:
            return reply.code, reply.read().decode('utf-8', errors='replace')
    return bounded(send, seconds)


class Backend:
    def __init__(self, model, config, trace=None):
        if config.get('capacity_activation') == 'unverified':
            raise ValueError('32K concrete endpoint capacity unverified; development config is not activated')
        self.model, self.config, self.spec = model, config, config['models'][model]
        self.key = load_key(dict(config, **self.spec)) if self.spec.get('auth_required') else ''
        self.trace = trace or (lambda row: None)
        self.local_url = self.spec.get('tokenizer_url', config.get('tokenizer_url', ''))
        self.count_mode = self.spec.get('tokenizer_mode', config.get('tokenizer_mode', 'remote_template'))
        if self.count_mode not in ('remote_template', 'utf8_bound'):
            raise ValueError('Unknown tokenizer_mode')
        self.halted, self.number, self.count_deadline = False, 0, None

    def emit(self, row):
        self.trace(redact(row, self.key))

    def local_json(self, path, body=None):
        seconds = 10
        if self.count_deadline is not None and self.count_deadline - time.monotonic() < seconds:
            raise CountingDeadline('Insufficient time to start and settle a count request')
        status, raw = wire(self.local_url + path, body, {'Content-Type': 'application/json'}, seconds)
        if status != 200:
            raise ValueError('Local tokenizer/slot HTTP ' + str(status))
        return json.loads(raw)

    @functools.lru_cache(maxsize=128)
    def count_text(self, text):
        if self.count_mode == 'utf8_bound':
            # shortcut: conservative serialized-byte estimate, replace with provider counting when available.
            return len(text.encode('utf-8')) + self.spec.get('token_overhead', 256)
        if not self.local_url:
            raise ValueError('remote_template counting requires an explicit tokenizer_url')
        count = len(self.local_json('/tokenize', {'content': text, 'add_special': False})['tokens'])
        # shortcut: cloud tokenizer unavailable; local Qwen count plus margin, revisit if provider exposes counting.
        return int(count * self.spec.get('token_margin', 1.15)) + self.spec.get('token_overhead', 256)

    def count_messages(self, messages, tools=None):
        if self.count_mode == 'utf8_bound':
            return self.count_text(json.dumps({'messages': messages, 'tools': tools}, ensure_ascii=False))
        body = {'messages': messages, 'chat_template_kwargs': {'enable_thinking': False}}
        if tools:
            body['tools'] = tools
        rendered = self.local_json('/apply-template', body)['prompt']
        return self.count_text(rendered)

    def slot_state(self):
        return [{'id': s['id'], 'is_processing': s['is_processing']} for s in self.local_json('/slots')]

    def call(self, messages, stage, timeout, tools=None, response_format=None, max_tokens=None, remaining_tokens=None, tool_choice=None):
        start = time.monotonic()
        self.number += 1
        threshold = self.config.get('token_budget_policy') == 'usage_threshold'
        cap = 0 if threshold else max_tokens or self.config['controller_max_tokens' if stage == 'control' else 'final_max_tokens']
        request = dict(model=self.spec['model'], messages=messages,
                       temperature=self.config['temperature'], top_p=self.config['top_p'], stream=False)
        if not threshold:
            request[self.spec.get('output_limit_parameter', 'max_tokens')] = cap
        request.update(copy.deepcopy(self.spec.get('extra_body', {})))
        if threshold:
            request.pop('max_tokens', None)
            request.pop('max_completion_tokens', None)
        if tools:
            request.update(tools=tools, tool_choice=tool_choice if tool_choice is not None else self.spec.get('tool_choice', 'required') if stage=='decision' else 'required', parallel_tool_calls=False)
        if response_format:
            request['response_format'] = response_format
        row = dict(call_id=f'{self.model}_model_{self.number}', stage=stage, request=request,
                   model_attempt=False, status='preflight_failed', usage=None,
                   count_method=self.count_mode, token_margin=self.spec.get('token_margin', 1.15),
                   tokenizer_url=self.local_url if self.count_mode == 'remote_template' else None)
        self.emit({'event': 'request_started', **row})
        self.count_deadline = start + timeout
        try:
            if self.halted:
                raise ValueError('Backend halted after uncertain transport failure')
            if self.spec.get('check_shared_slot', self.model == '9b') and any(s['is_processing'] for s in self.slot_state()):
                raise ValueError('Shared model slot busy: generation not sent')
            counting_tools = tools
            if response_format and response_format.get('type') == 'json_schema':
                spec = response_format['json_schema']
                counting_tools = [{'type': 'function', 'function': {'name': spec['name'], 'parameters': spec['schema']}}]
            row['input_tokens_estimated'] = self.count_messages(messages, counting_tools)
            row['reserved_tokens'] = 0 if threshold else row['input_tokens_estimated'] + cap
            if row['input_tokens_estimated'] + cap > self.config['context_tokens']:
                raise ValueError('Context budget exceeded before generation')
            if remaining_tokens is not None and (remaining_tokens <= 0 if threshold else row['reserved_tokens'] > remaining_tokens):
                raise ValueError('Turn token budget exceeded before generation')
            left = start + timeout - time.monotonic()
            if left <= 0:
                raise TimeoutError('Preflight consumed request deadline')
            row['model_attempt'] = True
            headers = {'Content-Type': 'application/json'}
            if self.key:
                headers['Authorization'] = 'Bearer ' + self.key
            row['http_status'], row['raw_response'] = wire(self.spec['url'], request, headers, left)
            response = json.loads(row['raw_response'])
            row['response'], row['usage'] = response, response.get('usage')
            row['returned_model'] = response.get('model')
            if row['http_status'] != 200:
                row['status'], row['error'] = 'http_error', response.get('error', response)
                self.halted = row['http_status'] in (401, 403)
            else:
                if threshold and (type((row['usage'] or {}).get('total_tokens')) is not int or row['usage']['total_tokens'] < 0):
                    raise ValueError('Known model usage required for usage-threshold accounting')
                if self.spec.get('schema_profile') == 'bailian' and row['returned_model'] != self.spec['model']:
                    raise ValueError('Fixed model response ID mismatch')
                choice = response['choices'][0]
                message = choice['message']
                content = message.get('content') or ''
                think = re.search(r'<think>(.*?)</think>', content, re.S)
                if message.get('reasoning_content') or message.get('reasoning') or (think and think.group(1).strip()):
                    raise ValueError('Thinking-disabled contract violated')
                if choice.get('finish_reason') not in ('stop', 'tool_calls'):
                    raise ValueError('Incomplete model response: ' + str(choice.get('finish_reason')))
                if stage == 'final' and (choice.get('finish_reason') != 'stop' or message.get('tool_calls')):
                    raise ValueError('Final answer contains unexecuted function calls')
                if stage == 'control':
                    try:
                        row['actions'] = normalize_response(response, self.spec['protocol'])
                    except (ValueError, KeyError, TypeError) as exc:
                        row['status'] = 'invalid_action'
                        row['error'] = str(exc)
                elif tools:
                    if not message.get('tool_calls') and not (stage=='decision' and request['tool_choice']=='auto' and choice.get('finish_reason')=='stop' and content.strip()):
                        raise ValueError('Structured stage requires function calls')
                    row['native_calls'] = message.get('tool_calls', [])
                elif not content.strip():
                    raise ValueError('Empty final answer')
                else:
                    row['answer'] = content
                if row['status'] != 'invalid_action':
                    row['status'] = 'completed'
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
            row['status'] = ('response_validation_error' if 'http_status' in row else 'transport_error') if row['model_attempt'] else 'preflight_failed'
            if row['model_attempt'] and isinstance(exc, (TimeoutError, OSError)):
                row.update(cancellation_unconfirmed=True, cancellation_confirmed=False)
                self.halted = True
        finally:
            self.count_deadline = None
            row['elapsed_seconds'] = time.monotonic() - start
            if self.spec.get('stop_on_protocol_error') and row['model_attempt'] and row['status'] != 'completed':
                self.halted = True
            self.emit({'event': 'request_finished', **row})
        return redact(row, self.key)
