import copy
import json
import unittest
from pathlib import Path
from provoke.clinical.state import normalize_fact,validate_fact,merge_facts,source_spans,ground_fact
from provoke.clinical.inputs import method_value,score_inputs

class NyhaBinding(unittest.TestCase):
 def fact(self,text,value='III',**changes):
  source=dict(id='input_1',subject_id='p',kind='user',date=None,text=text)
  f=dict(subject_id='p',field='nyha_class',value=value,unit='class',date=None,condition=None,status='known',source_id='input_1',quote=text,update='new',treatment_phase=None)
  f.update(changes)
  return source,normalize_fact(f)
 def test_saved_original_failure(self):
  record=json.loads((Path(__file__).parent/'fixtures/nyha_failure.json').read_text(encoding='utf-8'))
  f=record['original_extraction_fact'];source=dict(id='input_1',text=record['question'],subject_id=f['subject_id'],kind='user',date=None)
  self.assertIsNone(validate_fact(f,[source],f['subject_id']))
  self.assertEqual(f['quote'],'窦律时NYHA为III级')
 def test_equivalent_explicit_values(self):
  for text in ('NYHA III级','NYHA为III级','NYHA Ⅲ级','NYHA为Ⅲ级','NYHA：III级','NYHA 3级','心功能分级为III级'):
   for value in ('III','Ⅲ',3):
    with self.subTest(text=text,value=value):
     s,f=self.fact(text,value);before=copy.deepcopy((s,f))
     self.assertIsNone(validate_fact(f,[s],'p'))
     self.assertEqual(method_value('nyha_class',text,True),3)
     self.assertEqual((s,f),before)
 def test_unsafe_mentions_still_rejected(self):
  for text in ('不是NYHA为III级','否认NYHA III级','NYHA不为III级','NYHA未明确分级','NYHA可能为III级','NYHA II-III级','NYHA II至III级','NYHA II/III级','NYHA II级，NYHA III级','NYHA IIIa','NYHA III-IV级','NYHA III级以上','至少NYHA III级'):
   for value in ('III',3):
    with self.subTest(text=text,value=value):
     s,f=self.fact(text,value);self.assertIsNotNone(validate_fact(f,[s],'p'))
 def test_source_owner_and_dates_still_checked(self):
  s,f=self.fact('姐姐NYHA为III级');self.assertEqual(validate_fact(f,[s],'p'),'wrong_subject')
  s,f=self.fact('2025-01-01 NYHA为II级；2026-10-23 NYHA为III级',quote='NYHA为II级',value='II',date='2026-10-23')
  self.assertEqual(validate_fact(f,[s],'p'),'date_not_bound_to_observation')
  f['date']='2025-01-01';self.assertIsNone(validate_fact(f,[s],'p'))
  f['quote']='NYHA为IV级';self.assertEqual(validate_fact(f,[s],'p'),'quote_not_in_source')
 def test_current_and_historical_and_other_owner(self):
  sources=[dict(id='old',subject_id='p',kind='user',date='2025-01-01',text='NYHA为II级'),dict(id='now',subject_id='p',kind='user',date='2026-10-23',text='NYHA为III级'),dict(id='family',subject_id='sibling',kind='user',date='2026-10-23',text='NYHA IV级')]
  fs=[]
  for s,v in zip(sources,['II','III','IV']):
   _,f=self.fact(s['text'],v,source_id=s['id'],date=s['date'],subject_id=s['subject_id'],update='historical' if s['id']=='old' else 'new')
   self.assertIsNone(validate_fact(f,sources,'p'));fs.append(f)
  records=merge_facts([],fs,1)
  values,_,missing=score_inputs(records,'p','hcm_af');self.assertEqual(values['nyha_class'],3);self.assertNotIn('nyha_class',missing)
  _,conflict=self.fact('NYHA IV级','IV',date='2026-10-23')
  values,_,missing=score_inputs(merge_facts(records,[conflict],1),'p','hcm_af');self.assertIn('nyha_class',missing)
 def test_existing_non_nyha_adapter_unchanged(self):
  self.assertEqual(method_value('la_diameter_method','超声胸骨旁长轴'),'echo_parasternal_long_axis')
  for v in (1,2,3,4):self.assertEqual(method_value('nyha_class',v),v)
