import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from provoke.clinical.state import ground_fact,validate_fact,literal_candidates,merge_facts,source_spans
from provoke.clinical.inputs import score_inputs,method_value
from provoke.clinical.tools import ClinicalTools
from provoke.clinical.scores import METHOD_SPECS
from tests.support import ai

P=Path(__file__).resolve().parent/'fixtures'
ASSETS=str(P.parents[1]/'src/provoke/clinical')
class AFBindingClosure(unittest.TestCase):
 def tools(self):return ClinicalTools(SimpleNamespace(sources={},token_count=lambda text:1),ASSETS)
 def source(self,text,**kw):return dict(dict(id='input_1',subject_id='p',kind='user',date=None,text=text),**kw)
 def extract(self,s,field,value):
  state=dict(patient_id='p',question=s['text'],audience='doctor',sources=[s],pending_source_ids=[s['id']],facts=[],tools=[],evidence=[],calculations=[],analyses=[],context_evidence_ids=[])
  spans=source_spans([s]);sp=next(x for x in spans if ':part'not in x['id'])
  reply=lambda *args:ai('Extraction',dict(facts=[dict(field=field,value=value,unit='岁'if field.startswith('age_')else None,status='known',span_id=sp['id'],update='new',treatment_phase=None)]))
  result=self.tools().invoke('extract_report',dict(source_ids=[s['id']],fields=[field]),state,reply)
  state['facts']=merge_facts([],result['facts'],1);return result,state
 def test_context_precedes_generic_age_at_actual_extractor(self):
  for text,field in [('确诊HCM时年龄为41岁','age_at_diagnosis_years'),('发病时年龄为41岁','age_at_presentation_years')]:
   result,state=self.extract(self.source(text),field,41)
   self.assertTrue(any(f['field']==field and f['value']==41 and f['status']=='known'for f in state['facts']))
   self.assertFalse(any(f['field']=='age_years'and f['value']==41 for f in literal_candidates(state['sources'],'p')))
  _,state=self.extract(self.source('已确诊HCM，目前年龄为63岁'),'age_years',63)
  self.assertTrue(any(f['field']=='age_years'and f['value']==63 and f['status']=='known'for f in state['facts']))
 def test_no_range_endpoint_survives_actual_extraction_or_scan(self):
  for text in ('年龄40岁至45岁','年龄40岁或45岁','年龄40岁到45岁或50岁','年龄40至45岁'):
   for value in (40,45):
    with self.subTest(text=text,value=value):
     result,state=self.extract(self.source(text),'age_years',value)
     self.assertFalse(any(f['status']=='known'and f['field']=='age_years'for f in state['facts']))
     self.assertFalse(any(f['field']=='age_years'for f in literal_candidates(state['sources'],'p')))
 def test_saved_real_proposals_reach_preparation_and_registered_formula(self):
  outputs=[]
  for fixture in json.loads((P/'af_inputs.json').read_text())[:2]:
   c=fixture['case'];pid=c['patient_id'];s=self.source(c['question'],subject_id=pid)
   state=dict(patient_id=pid,question=c['question'],audience='doctor',sources=[s],pending_source_ids=[s['id']],facts=[],tools=[],evidence=[],calculations=[],analyses=[],context_evidence_ids=[])
   tools=self.tools();prep=tools.calculation_preparation('calculate_hcm_af',state);self.assertIsNotNone(prep)
   stages=[]
   def reply(state,stage,*args):
    stages.append(stage);return ai('Extraction',copy.deepcopy(fixture['extraction']))
   raw=tools.invoke('extract_report',prep,state,reply)
   state['facts']=merge_facts([],raw['facts'],1)
   result=tools.invoke('calculate_hcm_af',dict(subject_id=pid),state,None)
   self.assertTrue(result['formula_executed']);self.assertEqual(result['effective_arguments']['la_diameter_method'],'echo_parasternal_long_axis')
   self.assertEqual(result['effective_arguments']['age_years'],63);self.assertEqual(result['effective_arguments']['age_at_diagnosis_years'],41)
   self.assertEqual(stages,['extraction']);self.assertFalse(result['input_status']['unprocessed_observations']) if 'input_status'in result else None
   outputs.append(result)
  self.assertEqual(outputs[0]['effective_arguments'],outputs[1]['effective_arguments']);self.assertEqual(outputs[0]['result_value'],outputs[1]['result_value'])
 def test_equal_method_legacy_records_do_not_conflict(self):
  s=self.source('超声从胸骨旁长轴切面测量')
  f=ground_fact(dict(field='la_diameter_method',value=s['text'],unit=None,status='known',span_id='input_1:span1',update='new',treatment_phase=None),[s],'p')
  self.assertIsNone(validate_fact(f,[s],'p'))
  legacy=dict(f,value=s['text']);rows=merge_facts([], [legacy],1)
  rows=merge_facts(rows,literal_candidates([s],'p',['la_diameter_method']),1)
  values,_,missing=score_inputs(rows,'p','hcm_af')
  self.assertNotIn('la_diameter_method',missing);self.assertEqual(values['la_diameter_method'],'echo_parasternal_long_axis')
  self.assertEqual(legacy['quote'],s['text'])
 def test_method_negation_unknown_other_plane_and_owner_protected(self):
  for text in ('并非胸骨旁长轴切面测量','未确认是否胸骨旁长轴切面测量','心尖四腔切面测量'):
   for value in (text,'echo_parasternal_long_axis'):
    result,state=self.extract(self.source(text),'la_diameter_method',value)
    v,_,_=score_inputs(state['facts'],'p','hcm_af')
    self.assertNotEqual(v['la_diameter_method'],'echo_parasternal_long_axis')
  result,state=self.extract(self.source('姐姐超声从胸骨旁长轴切面测量'),'la_diameter_method','echo_parasternal_long_axis')
  self.assertIsNone(score_inputs(state['facts'],'p','hcm_af')[0]['la_diameter_method'])
  s=self.source('胸骨旁长轴切面测量。心尖四腔切面测量')
  facts=[]
  for span,value in [('input_1:span1','echo_parasternal_long_axis'),('input_1:span2','心尖四腔切面测量')]:
   facts.append(ground_fact(dict(field='la_diameter_method',value=value,unit=None,status='known',span_id=span,update='new',treatment_phase=None),[s],'p'))
  rows=merge_facts([],facts,1);self.assertIsNone(score_inputs(rows,'p','hcm_af')[0]['la_diameter_method'])
