"""Simulated services; real submission, graph, checking and SQLite reread."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from backend import Backend
from model_adapter import ChatAdapter
from clinical_tools import ClinicalTools
from workflow import ProvokeGraph

ROOT=Path(__file__).resolve().parents[1]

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

class SingleEntry(unittest.TestCase):
    def test_paired_facade_and_scheduler_write_only_external_outputs(self):
        import hashlib,compare,single_turn
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);cfg=json.loads((ROOT/'config.example.json').read_text(encoding='utf-8'))
            cfg['models']['qwen37'].update(auth_required=False,check_shared_slot=False)
            cfg.pop('integrity_dir',None)
            assets=ROOT/'tests/fixtures/assets'
            manifest=t/'dependencies.json';manifest.write_text(json.dumps(dict(assets={'assets_dir':dict(files={p.relative_to(assets).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in assets.rglob('*') if p.is_file()})},versions={})))
            cfg.update(output_dir=str(t/'outputs'),assets_dir=str(assets),dependency_manifest=str(manifest))
            config=t/'config.json';config.write_text(json.dumps(cfg));calls=[]
            cases=[dict(id=x,question='OFFLINE_INPUT_'+x,patient_id='p',audience='doctor') for x in ('a','b')]
            cp,qp=single_turn.prepare('paired_offline',config,cases,paired=True)
            corpus=SimpleNamespace(sources={},chunks=[],token_count=lambda text:100)
            corpus.search=lambda *args,**kw:dict(status='empty',evidence=[],seed_hits=[],coverage=dict(requested='OFFLINE',read=[],limitations=['OFFLINE_NO_EVIDENCE']),omitted=[],error=None)
            with patch('corpus.Corpus',return_value=corpus),patch('backend.wire',side_effect=simulated_wire(calls)),patch.object(Backend,'count_messages',return_value=100),patch.object(Backend,'count_text',return_value=100),patch('socket.create_connection',side_effect=AssertionError('Offline only')):
                result=compare.execute('paired_offline',config_path=cp,cases_path=qp)
            self.assertTrue(result.is_relative_to(t/'outputs'))
            data=json.loads((result/'results.json').read_text())
            self.assertEqual(data['status'],'complete')
            self.assertEqual(len(data['rows']),2)
            for row in data['rows']:
                self.assertIn('OFFLINE_SIMULATED_BASE',row['base']['answer'])
                self.assertIn('OFFLINE_SIMULATED_FORMAL',row['agent']['delivered_answer'])
                self.assertEqual(len(row['agent']['history']),2)
            summary=json.loads((result/'summary.json').read_text())
            self.assertEqual({k for k in summary if k.endswith('_cost')}, {'monetary_cost', 'hardware_cost'})
            manifest=json.loads((result/'manifest.json').read_text())
            self.assertNotIn('Fictional development', manifest['scope'])
            self.assertTrue(summary['unchanged_during_batch'])
            self.assertEqual(summary['round_ledger']['pending_reservations'],0)
            self.assertTrue((result/'review/scores.html').exists())
            self.assertEqual(len(list(result.rglob('*.html'))),1)

    def test_two_empty_consultations_submit_generate_and_reread_same_delivery(self):
        cfg=json.loads((ROOT/'config.example.json').read_text(encoding='utf-8'))
        cfg=copy.deepcopy(cfg);cfg['models']['qwen37'].update(auth_required=False,check_shared_slot=False)
        calls=[]
        corpus=SimpleNamespace(sources={},chunks=[],token_count=lambda text:100)
        corpus.search=lambda *args,**kw:dict(status='empty',evidence=[],seed_hits=[],coverage=dict(requested='OFFLINE',read=[],limitations=['OFFLINE_NO_EVIDENCE']),omitted=[],error=None)
        tools=ClinicalTools(corpus,str(ROOT/'tests/fixtures/assets'))
        with tempfile.TemporaryDirectory() as t,patch('backend.wire',side_effect=simulated_wire(calls)),patch('socket.create_connection',side_effect=AssertionError('Offline only')):
            backend=Backend('qwen37',cfg);backend.count_messages=lambda *a:100;backend.count_text=lambda *a:100
            graph=ProvokeGraph(ChatAdapter(backend=backend),tools,cfg,str(Path(t)/'state.sqlite'))
            outputs=[]
            for cid in ('OFFLINE_A','OFFLINE_B'):
                self.assertFalse(graph.snapshot(cid))
                outputs.append(graph.single_turn(cid,'p',cid,audience='doctor'))
            with self.assertRaises(ValueError):graph.single_turn('OFFLINE_A','p','DO_NOT_REUSE',audience='doctor')
            graph.close()
            reread=ProvokeGraph(None,None,cfg,str(Path(t)/'state.sqlite'))
            for cid,result in zip(('OFFLINE_A','OFFLINE_B'),outputs):
                saved=reread.snapshot(cid)
                self.assertIn('OFFLINE_SIMULATED_FORMAL',result['delivered_answer'] or '',
                    json.dumps(dict(errors=result['errors'],calls=result['calls'],requests=calls),ensure_ascii=False))
                self.assertEqual(result['delivered_answer'],saved['history'][-1]['delivered_answer'])
                self.assertEqual(saved['history'][0]['content'],cid)
                self.assertFalse(saved['pending']);self.assertFalse(saved['calculations'])
            reread.close()
        self.assertTrue(calls)
        self.assertTrue(all(b['model']=='qwen3.7-flash-2026-07-15' and b.get('enable_thinking') is False for b in calls))

if __name__=='__main__':unittest.main()
