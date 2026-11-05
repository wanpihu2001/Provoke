"""Check template/token counting only; never request clinical text generation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT))
from scripts.build_resources import checked_url


def http_json(url,body=None):
    data=None if body is None else json.dumps(body,ensure_ascii=False).encode()
    request=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=10)as response:return json.load(response)


def probe(url,request=None):
    url=checked_url(url);request=request or http_json
    health=request(url+'/health')
    if health.get('status')!='ok':raise ValueError('Counting service is not ready.')
    identity=request(url+'/props')
    if identity.get('model_alias')!='qwen3.5-9b':raise ValueError('Unexpected counting-model alias; use the recorded GGUF and startup command.')
    messages=[dict(role='system',content='PROVOKE_COUNT_SYSTEM'),dict(role='user',content='PROVOKE_COUNT_USER 中文')]
    tools=[dict(type='function',function=dict(name='provoke_count_tool',description='PROVOKE_COUNT_TOOL_ONLY',
        parameters=dict(type='object',properties=dict(value=dict(type='string')),required=['value'],additionalProperties=False)))]
    counts=[]
    for included in (None,tools):
        body=dict(messages=messages,chat_template_kwargs=dict(enable_thinking=False))
        if included:body['tools']=included
        rendered=request(url+'/apply-template',body).get('prompt')
        if not isinstance(rendered,str) or not all(marker in rendered for marker in ('PROVOKE_COUNT_SYSTEM','PROVOKE_COUNT_USER')):
            raise ValueError('Template failed to preserve the supplied messages.')
        if included and 'provoke_count_tool'not in rendered:raise ValueError('Template failed to preserve native tool definitions.')
        tokens=request(url+'/tokenize',dict(content=rendered,add_special=False)).get('tokens')
        repeated=request(url+'/tokenize',dict(content=rendered,add_special=False)).get('tokens')
        if not isinstance(tokens,list) or not tokens or any(type(t)is not int for t in tokens) or tokens!=repeated:
            raise ValueError('Token list must contain deterministic integer IDs.')
        counts.append(len(tokens))
    return dict(status='passed',generation_requests=0,counting_requests=8,token_counts=counts,
        model_alias=identity.get('model_alias'),build_info=identity.get('build_info'),
        identity_sha256=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(),
        cloud_tokenizer_equivalence_certified=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8091')
    args=parser.parse_args()
    try:print(json.dumps(probe(args.url),indent=2));return 0
    except (ValueError,OSError)as exc:print('Counting check failed: '+str(exc),file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
