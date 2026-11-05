"""Optional direct same-backbone baseline for paired research reproduction."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from provoke.task_planning import COMMUNICATION, ANSWER_STYLE
from provoke.runtime.runner import original_input

BASE_SYSTEM = ('你是面向医生、患者及家属的HCM临床咨询助手。直接回答当前问题，依据用户提供的资料，'
    '不编造未提供的事实、计算结果或文献。区分一般知识与个体判断；医生端提供专业解释、适用条件和下一步临床建议，'
    '患者及家属端提供准确易懂、适度同理和可执行的建议。必要时说明关键资料缺口、不确定性及就医紧迫性。'
    + COMMUNICATION + ANSWER_STYLE +
    '开头简短说明AI临床咨询辅助身份一次，不使用方法品牌名称。' +
    '引用仅限确知来源，无法核实时明确说明，不为凑引用而虚构。回答围绕当前任务，避免无关扩展。')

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
