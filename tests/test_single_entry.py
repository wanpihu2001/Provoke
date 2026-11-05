from provoke.baseline import base_turn, BASE_SYSTEM
"""Simulated services; real submission, graph, checking and SQLite reread."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from provoke.llm.backend import Backend
from provoke.llm.adapter import ChatAdapter
from provoke.clinical.tools import ClinicalTools
from provoke.workflow import ProvokeGraph

ROOT=Path(__file__).resolve().parents[1]

from tests.support import simulated_wire

class SingleEntry(unittest.TestCase):
    def test_paired_facade_and_scheduler_write_only_external_outputs(self):
        import hashlib
        from provoke.runtime import runner as compare
        from provoke import cli as single_turn
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);cfg=json.loads((ROOT/'configs/config.example.json').read_text(encoding='utf-8'))
            cfg['models']['qwen37'].update(auth_required=False,check_shared_slot=False)
            cfg.pop('integrity_dir',None)
            assets=ROOT/'src/provoke/clinical'
            manifest=t/'dependencies.json';manifest.write_text(json.dumps(dict(assets={'assets_dir':dict(files={p.relative_to(assets).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in assets.rglob('*') if p.is_file()})},versions={})))
            cfg.update(output_dir=str(t/'outputs'),assets_dir=str(assets),dependency_manifest=str(manifest))
            config=t/'config.json';config.write_text(json.dumps(cfg));calls=[]
            cases=[dict(id=x,question='OFFLINE_INPUT_'+x,patient_id='p',audience='doctor') for x in ('a','b')]
            cp,qp=single_turn.prepare('paired_offline',config,cases,paired=True)
            corpus=SimpleNamespace(sources={},chunks=[],token_count=lambda text:100)
            corpus.search=lambda *args,**kw:dict(status='empty',evidence=[],seed_hits=[],coverage=dict(requested='OFFLINE',read=[],limitations=['OFFLINE_NO_EVIDENCE']),omitted=[],error=None)
            with patch('provoke.evidence.corpus.Corpus',return_value=corpus),patch('provoke.llm.backend.wire',side_effect=simulated_wire(calls)),patch.object(Backend,'count_messages',return_value=100),patch.object(Backend,'count_text',return_value=100),patch('socket.create_connection',side_effect=AssertionError('Offline only')):
                result=compare.execute('paired_offline',config_path=cp,cases_path=qp,base_handler=base_turn,base_system=BASE_SYSTEM)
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
            self.assertTrue((result/'answers.html').exists())
            self.assertEqual(len(list(result.rglob('*.html'))),1)

    def test_two_empty_consultations_submit_generate_and_reread_same_delivery(self):
        cfg=json.loads((ROOT/'configs/config.example.json').read_text(encoding='utf-8'))
        cfg=copy.deepcopy(cfg);cfg['models']['qwen37'].update(auth_required=False,check_shared_slot=False)
        calls=[]
        corpus=SimpleNamespace(sources={},chunks=[],token_count=lambda text:100)
        corpus.search=lambda *args,**kw:dict(status='empty',evidence=[],seed_hits=[],coverage=dict(requested='OFFLINE',read=[],limitations=['OFFLINE_NO_EVIDENCE']),omitted=[],error=None)
        tools=ClinicalTools(corpus,str(ROOT/'src/provoke/clinical'))
        with tempfile.TemporaryDirectory() as t,patch('provoke.llm.backend.wire',side_effect=simulated_wire(calls)),patch('socket.create_connection',side_effect=AssertionError('Offline only')):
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
