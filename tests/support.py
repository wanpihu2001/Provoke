from langchain_core.messages import AIMessage
def ai(name,args):
    return AIMessage(content='',tool_calls=[dict(id='offline_'+name,name=name,args=args)])

import copy
import json

def simulated_wire(calls):
    def wire(url,body,headers,seconds):
        calls.append(copy.deepcopy(body))
        schema=body.get('response_format',{}).get('json_schema',{}).get('name')
        if schema=='Consultation':
            content=json.dumps(dict(subject_id='p',urgency='routine',goals=['说明当前问题'],required_work=[],evidence_questions=[]),ensure_ascii=False)
            message=dict(role='assistant',content=content);finish='stop'
        elif 'tools' in body:
            message=dict(role='assistant',content='',tool_calls=[dict(id='offline_answer_'+str(len(calls)),type='function',function=dict(name='answer',arguments=json.dumps(dict(ready=True,stop_reason='ready_to_answer'))))]);finish='tool_calls'
        elif schema:
            message=dict(role='assistant',content=json.dumps(dict(text='OFFLINE_SIMULATED_FORMAL：这是模拟的正式正文，不是医学能力证据。'),ensure_ascii=False));finish='stop'
        else:
            message=dict(role='assistant',content='OFFLINE_SIMULATED_BASE：仅作程序验证。');finish='stop'
        return 200,json.dumps(dict(id='OFFLINE_SIMULATED_'+str(len(calls)),model='qwen3.7-flash-2026-07-15',choices=[dict(index=0,message=message,finish_reason=finish)],usage=dict(prompt_tokens=10,completion_tokens=10,total_tokens=20)))
    return wire
