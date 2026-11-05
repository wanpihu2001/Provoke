import unittest
import copy
from provoke.clinical.state import normalize_fact,validate_fact,literal_candidates,merge_facts,ground_fact,source_spans
from provoke.clinical.inputs import score_inputs

class AgeBinding(unittest.TestCase):
 def source(self,text,**kw):return dict(dict(id='input_1',subject_id='p',kind='user',date=None,text=text),**kw)
 def fact(self,s,field,value,**kw):
  return normalize_fact(dict(dict(subject_id='p',field=field,value=value,unit='岁',source_id=s['id'],quote=s['text'],date=s['date'],condition=None,status='known',update='new',treatment_phase=None),**kw))
 def rows(self,s):return literal_candidates([s],'p',['age_years','age_at_diagnosis_years','age_at_presentation_years'])
 def test_original_failure_and_order_variants(self):
  for text in ('目前63岁，首次确诊HCM是在41岁','目前63岁，41岁时首次确诊HCM','41岁确诊HCM，目前63岁','现年63岁，首次确诊HCM时41岁','目前63岁首次确诊年龄41岁','确诊年龄41岁目前63岁','目前63岁首次确诊HCM是在41岁','41岁首次确诊HCM现年63岁','目前63岁，41岁时被首次确诊HCM'):
   with self.subTest(text=text):
    s=self.source(text);before=copy.deepcopy(s)
    for field,value in [('age_years',63),('age_at_diagnosis_years',41)]:self.assertIsNone(validate_fact(self.fact(s,field,value),[s],'p'))
    pairs={(r['field'],r['value'])for r in self.rows(s)}
    self.assertEqual(pairs,{('age_years',63),('age_at_diagnosis_years',41)})
    self.assertIsNotNone(validate_fact(self.fact(s,'age_years',41),[s],'p'))
    self.assertIsNotNone(validate_fact(self.fact(s,'age_at_diagnosis_years',63),[s],'p'))
    self.assertEqual(s,before)
 def test_scanning_and_grounding_share_ownership(self):
  s=self.source('患者本人目前63岁，姐姐41岁时确诊HCM。')
  rows=self.rows(s)
  self.assertEqual({(r['subject_id'],r['field'],r['value'])for r in rows},{('p','age_years',63),('sibling','age_at_diagnosis_years',41)})
  sibling=next(r for r in rows if r['subject_id']=='sibling')
  self.assertIsNotNone(validate_fact(dict(sibling,subject_id='p'),[s],'p'))
  values,_,missing=score_inputs(merge_facts([],rows,1),'p','hcm_af')
  self.assertEqual(values['age_years'],63);self.assertIn('age_at_diagnosis_years',missing)
 def test_onset_not_diagnosis_or_current(self):
  for text in ('目前63岁，41岁首次出现HCM症状','目前63岁，发病年龄41岁','目前63岁，41岁起病','目前63岁，41岁首次发病'):
   with self.subTest(text=text):
    s=self.source(text);pairs={(r['field'],r['value'])for r in self.rows(s)}
    self.assertIn(('age_years',63),pairs);self.assertNotIn(('age_years',41),pairs);self.assertNotIn(('age_at_diagnosis_years',41),pairs)
    self.assertIsNotNone(validate_fact(self.fact(s,'age_at_diagnosis_years',41),[s],'p'))
 def test_negation_uncertainty_and_unsupported_quote(self):
  for text in ('首次确诊HCM不是在41岁','首次确诊HCM可能是在41岁','首次确诊HCM是在41岁或42岁'):
   s=self.source(text);self.assertIsNotNone(validate_fact(self.fact(s,'age_at_diagnosis_years',41),[s],'p'))
  s=self.source('目前63岁，首次确诊年龄不详')
  self.assertFalse(any(r['field']=='age_at_diagnosis_years'for r in self.rows(s)))
  f=self.fact(s,'age_at_diagnosis_years',41,quote='41岁确诊HCM');self.assertEqual(validate_fact(f,[s],'p'),'quote_not_in_source')
 def test_dated_history_and_actual_current_conflict(self):
  s1=self.source('患者本人57岁',date='2020-01-01',id='old');s2=self.source('患者本人目前63岁',date='2026-01-01',id='now')
  rows=[]
  for s in (s1,s2):rows.extend(self.rows(s))
  values,_,_=score_inputs(merge_facts([],rows,1),'p','hcm_af');self.assertEqual(values['age_years'],63)
  s=self.source('目前63岁，当前年龄64岁');values,_,missing=score_inputs(merge_facts([],self.rows(s),1),'p','hcm_af')
  self.assertIn('age_years',missing);self.assertIsNone(values['age_years'])
  f=self.fact(s1,'age_years',57,date='2026-01-01');self.assertEqual(validate_fact(f,[s1],'p'),'date_not_bound_to_observation')
 def test_nyha_fraction_and_multiple_classes_never_truncate(self):
  for text in ('NYHA 2.5级','NYHA为2.5级','NYHA II级及III级','NYHA II级和III级','NYHA II级与III级'):
   for value in (2,2.5,3,'II','III'):
    with self.subTest(text=text,value=value):
     s=self.source(text);f=self.fact(s,'nyha_class',value,unit='class');self.assertIsNotNone(validate_fact(f,[s],'p'))
