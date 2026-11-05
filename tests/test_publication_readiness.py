"""Saved synthetic proposals and simulated services; no live calls or medical certification."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from provoke.clinical.state import ground_fact, literal_candidates, merge_facts, source_spans, validate_fact
from provoke.clinical.tools import ClinicalTools
from tests.support import ai

ROOT = Path(__file__).resolve().parents[1]


class AdultGrounding(unittest.TestCase):
    def test_saved_proposals_reach_registered_formula_without_rewriting(self):
        fixture = json.loads((ROOT/'tests/fixtures/adult_athlete_admission.json').read_text(encoding='utf-8'))
        original = copy.deepcopy(fixture)
        case = fixture['case']; pid = case['patient_id']
        source = dict(id='input_1', subject_id=pid, kind='user', date=None, text=case['question'])
        for proposal in fixture['extractions']:
            with self.subTest(stage=proposal['stage']):
                state = dict(patient_id=pid, question=source['text'], audience='doctor', sources=[source],
                    pending_source_ids=['input_1'], facts=[], tools=[], evidence=[], calculations=[], analyses=[], context_evidence_ids=[])
                tools = ClinicalTools(SimpleNamespace(sources={}, token_count=lambda text:1), str(ROOT/'src/provoke/clinical'))
                preparation = tools.calculation_preparation('calculate_adult', state)
                calls=[]
                def reply(state, stage, *args):
                    calls.append(stage)
                    return ai('Extraction', copy.deepcopy(proposal['payload']))
                extracted = tools.invoke('extract_report', preparation, state, reply)
                state['facts'] = merge_facts([], extracted['facts'], 1)
                accepted = [f for f in state['facts'] if f['field']=='competitive_athlete' and f['status']=='negated']
                self.assertTrue(accepted, json.dumps(extracted, ensure_ascii=False))
                self.assertTrue(all(f['value'] is False and f['quote']=='不参加竞技体育' and f['source_id']=='input_1' for f in accepted))
                result = tools.invoke('calculate_adult', dict(subject_id=pid), state, None)
                self.assertTrue(result['formula_executed'], json.dumps(result, ensure_ascii=False))
                self.assertFalse(result['effective_arguments']['competitive_athlete'])
                self.assertEqual(result['effective_arguments']['lvot_gradient_mmhg'], 36)
                self.assertEqual(calls[0], 'extraction')
                self.assertLessEqual(len(calls), 2)  # Preserve the existing internal extraction allowance.
        self.assertEqual(fixture, original)

    def test_shared_scanner_and_proposal_binding_keep_polarity(self):
        for text, value in [('不参加竞技体育',False),('未参加竞技体育',False),('参加竞技体育',True),
                ('不参加竞技运动',False),('不是竞技运动员',False)]:
            with self.subTest(text=text):
                source = dict(id='s', subject_id='p', kind='user', date='2026-11-05', text=text)
                item = ground_fact(dict(field='competitive_athlete',value=value,unit=None,
                    status='negated' if value is False else 'known',span_id=source_spans([source])[0]['id'],update='new',treatment_phase=None),[source],'p')
                self.assertIsNone(validate_fact(item,[source],'p'))
                candidates = literal_candidates([source],'p',['competitive_athlete'])
                self.assertTrue(candidates)
                self.assertTrue(all(c['value'] is value and c['quote']==text for c in candidates))
                self.assertEqual(item['date'], '2026-11-05')

    def test_unknown_general_exercise_and_other_owner_do_not_supply_negative(self):
        for text in ('是否参加竞技体育尚不清楚','不参加体育锻炼','姐姐不参加竞技体育'):
            with self.subTest(text=text):
                source = dict(id='s',subject_id='p',kind='user',date=None,text=text)
                item = ground_fact(dict(field='competitive_athlete',value=False,unit=None,status='negated',
                    span_id=source_spans([source])[0]['id'],update='new',treatment_phase=None),[source],'p')
                self.assertIsNotNone(validate_fact(dict(item,subject_id='p'),[source],'p'))
                self.assertFalse(any(c['subject_id']=='p' and c['value'] is False for c in literal_candidates([source],'p',['competitive_athlete'])))


class CommandExit(unittest.TestCase):
    def config(self, directory):
        cfg=json.loads((ROOT/'configs/config.example.json').read_text(encoding='utf-8'))
        cfg['models']['qwen37'].update(auth_required=False,check_shared_slot=False)
        assets=ROOT/'src/provoke/clinical'
        manifest=directory/'dependencies.json'
        manifest.write_text(json.dumps(dict(assets=dict(assets_dir=dict(files={p.relative_to(assets).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in assets.rglob('*') if p.is_file()})),versions={})))
        cfg.update(output_dir=str(directory/'outputs'),assets_dir=str(assets),dependency_manifest=str(manifest))
        path=directory/'config.json'; path.write_text(json.dumps(cfg))
        cases=directory/'cases.json';cases.write_text(json.dumps([dict(id=x,patient_id='p',question='OFFLINE_INPUT_'+x) for x in ('a','b')]))
        return path,cases

    def test_real_cli_entries_report_saved_technical_status(self):
        script = '''import json,runpy,sys
from types import SimpleNamespace
from unittest.mock import patch
from provoke.llm.backend import Backend
from tests.support import simulated_wire
module,mode,config,cases=sys.argv[1:]
c=SimpleNamespace(sources={},chunks=[],token_count=lambda t:100)
c.search=lambda *a,**kw:dict(status='empty',evidence=[],seed_hits=[],coverage={},omitted=[],error=None)
fake=simulated_wire([]);count=0
def wire(*args):
 global count
 status,raw=fake(*args);r=json.loads(raw)
 if mode=='unknown':r['usage']={}
 if mode=='business' and 'tools' in args[1] and count==0:
  r['choices'][0]['message']['tool_calls'][0]['function']['arguments']=json.dumps(dict(ready='invalid',stop_reason='ready_to_answer'))
  count+=1
 return status,json.dumps(r)
sys.argv=[module+'.py','--name','cli','--config',config,'--cases',cases]
with patch('provoke.evidence.corpus.Corpus',return_value=c),patch('provoke.llm.backend.wire',side_effect=wire),patch.object(Backend,'count_messages',return_value=100),patch.object(Backend,'count_text',return_value=100),patch('socket.create_connection',side_effect=AssertionError('Offline only')):
 runpy.run_module(module,run_name='__main__')
'''
        for module in ('provoke','scripts.compare'):
            for mode,status,code in [('complete','complete',0),('unknown','stopped',1),('business','complete_with_consultation_failures',1)]:
                with self.subTest(module=module,mode=mode),tempfile.TemporaryDirectory() as t:
                    directory=Path(t);config,cases=self.config(directory)
                    result=subprocess.run([sys.executable,'-B','-c',script,module,mode,str(config),str(cases)],cwd=ROOT,capture_output=True,timeout=55)
                    saved=json.loads((directory/'outputs/cli/results.json').read_text(encoding='utf-8'))
                    self.assertEqual(saved['status'],status, json.dumps(dict(stop_reason=saved.get('stop_reason'),stderr=result.stderr.decode(errors='replace')),ensure_ascii=False))
                    self.assertEqual(result.returncode,code)
                    if mode=='business':
                        self.assertEqual(len(saved['rows']),2)
                        self.assertIn('OFFLINE_SIMULATED_FORMAL',saved['rows'][1]['agent']['delivered_answer'])

    def test_summary_statuses_fail_closed_without_changing_library_return(self):
        from provoke.runtime import runner as compare
        with tempfile.TemporaryDirectory() as t:
            target=Path(t)
            for status in ('complete','stopped','complete_with_consultation_failures','complete_with_dependency_skips','unknown'):
                (target/'results.json').write_text(json.dumps(dict(status=status)))
                self.assertEqual(compare.batch_exit_code(target),0 if status=='complete' else 1)
            (target/'results.json').write_text('{}')
            self.assertEqual(compare.batch_exit_code(target),1)
            (target/'results.json').write_text('invalid')
            with self.assertRaises(ValueError): compare.batch_exit_code(target)
            (target/'results.json').unlink()
            with self.assertRaises(OSError): compare.batch_exit_code(target)

