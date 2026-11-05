import unittest
class PresentationTests(unittest.TestCase):
 def test_markdown_is_rendered_with_verbatim_raw_view(self):
  from provoke.presentation import text_html
  text='# 结果\n\n**风险**为2.04%。\n\n- 五年\n- 低风险\n\n| 项目 | 数值 |\n|---|---|\n| 年龄 | 50岁 |'
  out=text_html(text)
  self.assertIn('<h1>结果</h1>',out);self.assertIn('<strong>风险</strong>',out)
  self.assertIn('<ul>',out);self.assertIn('<table>',out);self.assertIn('查看原文',out)
  self.assertIn(text,out)
 def test_markdown_escapes_html_and_dangerous_links(self):
  from provoke.presentation import text_html
  out=text_html('<script>alert(1)</script>\n\n[点击](javascript:alert(1))')
  self.assertNotIn('<script>',out);self.assertNotIn('href="javascript:',out)
 def test_wide_tables_offer_information_preserving_list(self):
  from provoke.presentation import text_html
  out=text_html('| A | B | C | D | E |\n|---|---|---|---|---|\n| 一 | 二 | 三 | 四 | 五 |')
  self.assertIn('table-list',out)
  for text in ['A','B','C','D','E','一','二','三','四','五']:self.assertIn(text,out)
 def test_opening_and_clinical_purposes_are_in_existing_synthesis(self):
  from pathlib import Path
  from provoke.task_planning import ANSWER_STYLE,PROVOKE_OPENING
  self.assertEqual(PROVOKE_OPENING,'我是Provoke，您的肥厚型心肌病智能助手。')
  self.assertIn('不使用表格',ANSWER_STYLE)
  from provoke.baseline import BASE_SYSTEM
  self.assertIn(ANSWER_STYLE,BASE_SYSTEM)
  from provoke.evidence import context_pack as context_pack
  source=Path(context_pack.__file__).read_text(encoding='utf-8')
  self.assertIn('临床表型诊断',source);self.assertIn('急诊',ANSWER_STYLE)
  self.assertIn('产品层会统一呈现Provoke身份',source)

class OverflowTableTests(unittest.TestCase):
 def test_overflow_condition_stays_in_primary_reading_view(self):
  from provoke.presentation import text_html
  text='| 项目 | 结论 |\n|---|---|\n| ICD | 暂不决定 | 必须先核对LGE |'
  main=text_html(text).split('<details')[0]
  self.assertIn('必须先核对LGE',main)

class MalformedTableTests(unittest.TestCase):
 def test_malformed_header_retains_all_cells_as_a_list(self):
  from provoke.presentation import text_html
  text='| 项目 | 结果 |\n|---|---| 对本人 |\n|---|---|\n| ICD | 暂不决定 | 必须先核对条件 |'
  out=text_html(text);main=out.split('<details')[0]
  self.assertIn('<ul>',main);self.assertIn('必须先核对条件',main);self.assertIn(text,out)
