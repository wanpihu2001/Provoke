"""Original synthetic consultations and negative controls; no live services."""
import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from provoke.clinical.tools import ClinicalTools,genetic_entries,literal_genetic_classification
from tests.support import ai

FIXTURES=Path(__file__).parent/'fixtures'
def source(text,**kw):return dict(dict(id='input_1',subject_id='p',patient_id='p',kind='user',date=None,text=text),**kw)
def selected(text):return literal_genetic_classification([source(text)],question=text)
class GeneticAdmission(unittest.TestCase):
 def tools(self):
  corpus=SimpleNamespace(sources={'PV26-S001':dict(sha256='frozen',source_type='guideline',formal_title='OFFLINE')},token_count=lambda text:1)
  return ClinicalTools(corpus,str(FIXTURES.parents[1]/'src/provoke/clinical'))
 def state(self,text):
  return dict(patient_id='p',question=text,task=dict(subject_id='p',goals=['解释已提供的报告'],required_work=['interpret_genetic_result']),
   audience='doctor',sources=[source(text)],facts=[],tools=[],evidence=[dict(evidence_id='PV26-S001:pdf_page:1',source_id='PV26-S001',source_sha256='frozen',pdf_pages=[1],original_text='OFFLINE_SIMULATED 原文：遗传报告分类与成年家属筛查。',acquisition_queries=['解释已提供的报告\n'+text])],
   context_evidence_ids=['PV26-S001:pdf_page:1'],calculations=[],analyses=[],pending_source_ids=['input_1'],history=[])
 def test_original_natural_classification_statements(self):
  for c in json.loads((FIXTURES/'genetic_report_admission.json').read_text()):
   with self.subTest(case=c['id']):
    e=selected(c['question']);self.assertIsNotNone(e)
    self.assertEqual(e['normalized_classification'],c['classification'])
    self.assertEqual(e['report_classification'],c['question'][e['start']:e['end']])
    self.assertEqual(e['subject_id'],'p')
    if c['id']=='PAT067':self.assertEqual(e['reported_fields']['gene'],'MYH7')
 def test_negation_unknown_hypothesis_and_named_options_do_not_create_classification(self):
  for text in ['基因报告没有注明致病性分类。','基因检测未检出致病变异。','报告未发现一个致病变异。',
   '报告可能为致病，但还不能确定。','如果报告检出致病变异，应怎样理解？','基因报告写着疑似致病变异。',
   '报告不是致病变异，也不是可能致病变异。',
   '基因报告写着MYBPC3杂合变异，没有看到“致病”或“意义未明”的分级。']:
   with self.subTest(text=text):self.assertIsNone(selected(text))
 def test_complete_lp_is_not_a_p_substring(self):
  for text in ['基因报告检出MYBPC3可能致病变异。','基因报告写着“可能致病”，本次未提供HGVS。']:
   e=selected(text);self.assertIsNotNone(e);self.assertEqual(e['normalized_classification'],'LP')
 def test_two_reports_or_unpaired_entries_are_not_forced_to_one(self):
  for text in ['同一变异两份实验室报告分别列为“可能致病”和“意义未明”。',
    '报告检测到两个不同基因的致病或可能致病变异。']:
   with self.subTest(text=text):self.assertIsNone(selected(text))
 def test_explicit_legacy_classification_without_variant_stays_supported(self):
  e=selected('报告分类为“意义未明”，本次未提供HGVS。')
  self.assertEqual(e['normalized_classification'],'VUS');self.assertIsNone(e['reported_fields']['variant'])
 def test_legacy_unknown_first_ordinal_cannot_shift_to_second(self):
  text='第一条 MYH7 c.1A>G 分类为“待定”；第二条 MYBPC3 c.2A>G 分类为“VUS”。解释第一条。'
  self.assertIsNone(selected(text))
 def test_same_variant_correction_retains_identity_but_different_gene_does_not_replace(self):
  old=source('MYH7 c.1A>G 分类为“可能致病”。')
  same=source('同一变异 MYH7 c.1A>G 分类更正为“VUS”。',id='input_2')
  changed=source('MYBPC3 c.1A>G 分类更正为“VUS”。',id='input_2')
  e=literal_genetic_classification([old,same]);self.assertEqual(e['normalized_classification'],'VUS');self.assertTrue(e['supersedes_entry_ids'])
  self.assertIsNone(literal_genetic_classification([old,changed]))
 def test_report_owner_is_preserved(self):
  s=source('基因报告写着“意义未明变异”。',subject_id='p_sibling')
  e=literal_genetic_classification([s]);self.assertIsNotNone(e);self.assertEqual(e['subject_id'],'p_sibling')
  st=self.state(s['text']);st['sources']=[s];calls=[]
  out=self.tools().invoke('interpret_genetic_result',dict(subject_id='p',source_ids=['input_1']),st,lambda *a:calls.append(a))
  self.assertEqual(out['status'],'invalid_input');self.assertFalse(calls)
 def test_natural_report_flows_through_original_tool_and_preserves_unknown_variant(self):
  text='基因报告检出MYH7致病变异。这个结果是什么意思？';st=self.state(text);calls=[]
  def request(state,stage,messages,schemas):
   calls.append(dict(stage=stage,messages=messages))
   return ai('GeneticInterpretation',dict(reported_findings=[dict(source_id='input_1',gene='MYH7',variant=None,zygosity=None,transcript=None)],
    personal_meaning=[dict(text='OFFLINE_SIMULATED：仅解释所述分类，不认证位点。',evidence_ids=['PV26-S001:pdf_page:1'])],
    family_meaning=[],limitations=['OFFLINE_SIMULATED：位点未知'],unresolved=['具体位点未核验']))
  result=self.tools().invoke('interpret_genetic_result',dict(subject_id='p',source_ids=['input_1']),st,request)
  self.assertEqual([r['stage'] for r in calls],['genetics']);self.assertEqual(result['status'],'partial')
  self.assertEqual(result['interpretation_scope'],'reported_classification')
  self.assertFalse(result['reported_findings'][0]['variant_identity_verified'])
  self.assertEqual(result['reported_findings'][0]['report_classification'],'致病')
  self.assertIsNone(result['reported_findings'][0]['variant'])
 def test_failure_feedback_distinguishes_missing_unrecognized_and_multiple(self):
  for text,reason in [('报告未注明致病性分类。','classification_not_provided'),
     ('基因报告文字需要解释，但未给出可识别条目。','report_statement_unrecognized'),
     ('同一变异两份实验室报告分别列为“可能致病”和“意义未明”。','conflicting_classifications')]:
   with self.subTest(text=text):
    st=self.state(text);calls=[];out=self.tools().invoke('interpret_genetic_result',dict(subject_id='p',source_ids=['input_1']),st,lambda *a:calls.append(a))
    self.assertFalse(calls);self.assertEqual(out['status'],'insufficient_data');self.assertEqual(out.get('mapping_reason'),reason)
    st['tools']=[dict(tool_name='interpret_genetic_result',status=out['status'],raw_result=out)]
    gap=self.tools().clinical_gap('interpret_genetic_result',st)
    self.assertNotEqual(gap,'报告变异与完整分类尚不能唯一对应。')
 def test_af_gap_does_not_claim_a_missing_diameter_was_supplied(self):
  tools=self.tools();inputs=dict(values={'la_diameter_mm':None},missing_fields=['la_diameter_method'],gap_reasons={'la_diameter_method':'not_reliably_recorded'})
  with patch.object(tools,'input_status',return_value=inputs):
   text=tools.clinical_gap('calculate_hcm_af',{})
  self.assertNotIn('已给左房径',text)
  inputs['values']['la_diameter_mm']=47
  with patch.object(tools,'input_status',return_value=inputs):
   text=tools.clinical_gap('calculate_hcm_af',{})
  self.assertIn('已给左房径',text)
 def test_full_entry_analysis_reaches_formal_request_and_saved_history(self):
  import tempfile
  from provoke.llm.backend import Backend
  from provoke.llm.adapter import ChatAdapter
  from provoke.workflow import ProvokeGraph
  from provoke.evidence.context_pack import MARKER
  text='基因报告写着“意义未明变异”。对成年家属筛查有什么意义？'
  tools=self.tools();e=dict(evidence_id='PV26-S001:pdf_page:1',source_id='PV26-S001',source_sha256='frozen',pdf_pages=[1],original_text='OFFLINE_SIMULATED 遗传报告分类及成年家属筛查的原文。')
  tools.corpus.chunks=[copy.deepcopy(e)];tools.corpus.lexical=SimpleNamespace(rank=lambda query,eligible:eligible)
  tools.corpus.search=lambda query,*a,**kw:dict(status='ok',evidence=[dict(e,acquisition_queries=[query])],seed_hits=[e],coverage={},omitted=[],error=None)
  tools.corpus.read_source=lambda *a,**kw:dict(status='ok',evidence=[e],coverage={},omitted=[],error=None)
  cfg=json.loads((FIXTURES.parents[1]/'configs/config.example.json').read_text());cfg=copy.deepcopy(cfg)
  cfg['models']['qwen37'].update(auth_required=False,check_shared_slot=False)
  requests=[]
  def wire(url,body,headers,seconds):
   requests.append(copy.deepcopy(body));name=body.get('response_format',{}).get('json_schema',{}).get('name')
   if name=='Consultation':
    content=dict(subject_id='p',urgency='routine',goals=['解释所述报告分类'],required_work=['interpret_genetic_result'],evidence_questions=[dict(question='遗传报告分类与成年家属筛查',priority='primary')])
   elif name=='GeneticInterpretation':
    content=dict(reported_findings=[dict(source_id='input_1',gene=None,variant=None,zygosity=None,transcript=None)],personal_meaning=[],family_meaning=[dict(text='OFFLINE_SIMULATED：这是模拟的有界报告解释。',evidence_ids=[e['evidence_id']])],limitations=['OFFLINE_SIMULATED：位点未核验'],unresolved=['位点未核验'])
   elif body.get('tools'):
    msg=dict(role='assistant',content='',tool_calls=[dict(id='offline_answer_'+str(len(requests)),type='function',function=dict(name='answer',arguments=json.dumps(dict(ready=True,stop_reason='ready_to_answer'))))])
    return 200,json.dumps(dict(id='OFFLINE_'+str(len(requests)),model=body['model'],choices=[dict(index=0,message=msg,finish_reason='tool_calls')],usage=dict(prompt_tokens=10,completion_tokens=10,total_tokens=20)))
   else:
    data=next(json.loads(m['content'][len(MARKER):]) for m in body['messages'] if isinstance(m.get('content'),str) and m['content'].startswith(MARKER))
    self.assertTrue(data['analyses']);ref=data['analyses'][0]['analysis_ref']
    self.assertEqual(data['analyses'][0]['result']['interpretation_scope'],'reported_classification')
    content=dict(text='OFFLINE_SIMULATED_FORMAL：针对本次报告问题，这是模拟正式正文。',support=dict(evidence_refs=[e['evidence_id']],fact_refs=[],calculation_ref=None,analysis_refs=[ref],basis='source_analysis'))
   msg=dict(role='assistant',content=json.dumps(content,ensure_ascii=False))
   return 200,json.dumps(dict(id='OFFLINE_'+str(len(requests)),model=body['model'],choices=[dict(index=0,message=msg,finish_reason='stop')],usage=dict(prompt_tokens=10,completion_tokens=10,total_tokens=20)))
  with tempfile.TemporaryDirectory() as folder,patch('provoke.llm.backend.wire',side_effect=wire),patch('socket.create_connection',side_effect=AssertionError('Offline only')):
   backend=Backend('qwen37',cfg);backend.count_messages=lambda *a:100;backend.count_text=lambda *a:100
   graph=ProvokeGraph(ChatAdapter(backend=backend),tools,cfg,str(Path(folder)/'state.sqlite'))
   result=graph.single_turn('OFFLINE_GENETIC_ADMISSION','p',text,audience='doctor');graph.close()
   self.assertIn('OFFLINE_SIMULATED_FORMAL',result.get('delivered_answer') or '',str(result.get('errors')))
   reread=ProvokeGraph(None,None,cfg,str(Path(folder)/'state.sqlite'));saved=reread.snapshot('OFFLINE_GENETIC_ADMISSION');reread.close()
   self.assertEqual(result['delivered_answer'],saved['history'][-1]['delivered_answer']);self.assertFalse(saved['pending'])
   self.assertEqual(len(saved['analyses']),1);self.assertFalse(saved['analyses'][0]['result']['variant_reclassification'])
   self.assertEqual(sum(t['tool_name']=='interpret_genetic_result' and t['status'] in ('ok','partial') for t in result['tools']),1)

 def test_qualified_or_negated_category_substrings_are_not_positive_results(self):
  for text in ['基因报告未提示致病变异。','基因报告写着致病性未明。','报告分类为致病可能性低。','报告分级为not pathogenic。','报告写着致病变异已排除。']:
   with self.subTest(text=text):self.assertIsNone(selected(text))
 def test_later_unclassified_report_cannot_borrow_earlier_report_classification(self):
  text='报告A-1分类为可能致病，报告B-2尚未确定分级。解释B-2。'
  self.assertIsNone(selected(text))
  a=literal_genetic_classification([source(text)],question='解释A-1。')
  self.assertEqual(a['report_key'],'A-1');self.assertEqual(a['normalized_classification'],'LP')
 def test_withdrawn_same_report_cannot_be_reused_but_other_report_and_other_person_survive(self):
  old=source('报告A-1检出MYH7致病变异。')
  correction=source('更正，原报告A-1没有检出致病变异。',id='input_2')
  self.assertIsNone(literal_genetic_classification([old,correction],question=correction['text']))
  self.assertIsNotNone(literal_genetic_classification([old,dict(correction,text='更正，原报告B-2没有检出致病变异。')]))
  self.assertIsNotNone(literal_genetic_classification([old,dict(correction,subject_id='p_sibling',text='姐姐的报告A-1更正，原报告没有检出致病变异。')]))
  self.assertIsNotNone(literal_genetic_classification([old,dict(correction,text='更正，原报告A-1没有检出其他致病变异。')]))

 def test_report_key_binding_uses_preceding_id_for_alternative_wording(self):
  for text in ['报告A-1分类为可能致病，报告编号B-2尚未确定分级。解释B-2。','报告A-1分类为可能致病，B-2报告尚未确定分级。解释B-2。']:
   with self.subTest(text=text):
    self.assertIsNone(selected(text));a=literal_genetic_classification([source(text)],question='解释A-1。');self.assertEqual(a['report_key'],'A-1')
 def test_missing_identity_metadata_does_not_withdraw_report_classification(self):
  old=source('报告A-1检出MYH7致病变异。')
  for text in ['更正，原报告A-1没有注明转录本。','更正，原报告A-1未确认HGVS。']:
   with self.subTest(text=text):self.assertIsNotNone(literal_genetic_classification([old,source(text,id='input_2')]))
 def test_tool_subset_cannot_omit_authoritative_report_withdrawal(self):
  text='更正，原报告A-1没有检出致病变异。';st=self.state(text)
  st['sources']=[source('报告A-1检出MYH7致病变异。'),source(text,id='input_2')]
  st['evidence'][0]['acquisition_queries']=['解释已提供的报告\n'+text];tools=self.tools();calls=[]
  self.assertIsNone(tools.genetic_preparation(dict(subject_id='p',source_ids=['input_1']),st,'query'))
  result=tools.invoke('interpret_genetic_result',dict(subject_id='p',source_ids=['input_1'],evidence_ids=['PV26-S001:pdf_page:1']),st,lambda *a:calls.append(a))
  self.assertFalse(calls);self.assertEqual(result['status'],'insufficient_data');self.assertEqual(result.get('mapping_reason'),'withdrawn_classification')

 def test_tool_subset_cannot_hide_same_report_conflict_but_other_reports_are_selectable(self):
  text='解释A-1。';st=self.state(text);st['sources']=[source('报告A-1检出MYH7可能致病变异。'),source('报告A-1检出MYH7意义未明变异。',id='input_2')]
  tools=self.tools();calls=[]
  self.assertIsNone(tools.genetic_preparation(dict(subject_id='p',source_ids=['input_1']),st,'query'))
  out=tools.invoke('interpret_genetic_result',dict(subject_id='p',source_ids=['input_1'],evidence_ids=['PV26-S001:pdf_page:1']),st,lambda *a:calls.append(a))
  self.assertEqual(out['status'],'insufficient_data');self.assertEqual(out.get('mapping_reason'),'conflicting_classifications');self.assertFalse(calls)
  from provoke.clinical.tools import _bound_genetic_classification
  st['sources'][1]['text']='报告B-2检出MYH7意义未明变异。'
  e=_bound_genetic_classification(st['sources'],['input_1'],question=text)
  self.assertEqual(e['report_key'],'A-1');self.assertEqual(e['normalized_classification'],'LP')

if __name__=='__main__':unittest.main()
