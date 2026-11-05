import unittest

class CitationTests(unittest.TestCase):
    def test_reading_resolves_only_actual_original_with_preserved_raw_text(self):
        from provoke.presentation import text_html
        text='建议保留条件[PV26-S101:pdf_page:7]，另有[PV26-S101:pdf_page:8]。'
        sources={'PV26-S101':dict(formal_title='OFFLINE 指南',canonical_url='https://example.org/guide')}
        originals=[dict(evidence_id='PV26-S101:pdf_page:7',source_id='PV26-S101',pdf_pages=[7])]
        out=text_html(text,sources=sources,originals=originals)
        visible=out.split('<details class="raw-answer"')[0]
        self.assertNotIn('PV26-S101',visible)
        self.assertIn('OFFLINE 指南',visible);self.assertIn('PDF第7页',visible)
        self.assertIn('https://example.org/guide',visible);self.assertIn('来源待核实',visible)
        self.assertIn(text,out)

    def test_no_metadata_does_not_invent_a_source_or_leave_internal_ids(self):
        from provoke.presentation import text_html
        raw='条件[PV26-S101:p7:c10-30]。'
        out=text_html(raw);visible=out.split('<details class="raw-answer"')[0]
        self.assertNotIn('PV26-S101',visible);self.assertIn('来源待核实',visible)
        self.assertIn(raw,out)

    def test_existing_numeric_citations_and_user_text_are_untouched(self):
        from provoke.presentation import text_html
        raw='五年2.04%，NYHA II，资料见[1]。'
        self.assertIn(raw,text_html(raw))

    def test_page_alias_and_document_reference_resolve_without_inventing_page(self):
        from provoke.presentation import text_html
        raw='条件[PV26-S101:p7]；文献[PV26-S101]。'
        sources={'PV26-S101':dict(formal_title='OFFLINE 指南')}
        originals=[dict(evidence_id='PV26-S101:pdf_page:7',source_id='PV26-S101',pdf_pages=[7])]
        out=text_html(raw,sources=sources,originals=originals).split('<details class="raw-answer"')[0]
        self.assertNotIn('PV26-S101',out);self.assertNotIn('来源待核实',out)
        self.assertIn('PDF第7页',out);self.assertIn('未指定页码',out)

    def test_product_preserves_raw_and_exports_only_reading_source_fields(self):
        from provoke.presentation import product_presentation
        raw='条件[PV26-S101:pdf_page:7]。'
        sources={'PV26-S101':dict(formal_title='OFFLINE 指南',canonical_url='https://example.org/guide',internal='not copied')}
        originals=[dict(evidence_id='PV26-S101:pdf_page:7',source_id='PV26-S101',pdf_pages=[7])]
        out=product_presentation(raw,sources=sources,originals=originals)
        self.assertEqual(out['raw_body'],raw)
        self.assertEqual(out['reference_sources'],{'PV26-S101':dict(formal_title='OFFLINE 指南',canonical_url='https://example.org/guide')})

    def test_bare_source_and_locator_next_to_chinese_are_readable(self):
        from provoke.presentation import text_html
        raw='依据PV26-S101，见PV26-S101:pdf_page:7所列条件。'
        source={'PV26-S101':dict(formal_title='OFFLINE 指南')}
        originals=[dict(evidence_id='PV26-S101:pdf_page:7',source_id='PV26-S101',pdf_pages=[7])]
        visible=text_html(raw,sources=source,originals=originals).split('<details class="raw-answer"')[0]
        self.assertNotIn('PV26-S101',visible);self.assertIn('所列条件',visible)

