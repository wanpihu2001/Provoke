import copy
import unittest


class SelectionTests(unittest.TestCase):
    def test_actual_search_provenance_reaches_synthesis_before_compaction(self):
        from types import SimpleNamespace
        from provoke.evidence.context_pack import synthesis_evidence
        item=dict(evidence_id='SOURCE_A:7',source_id='SOURCE_A',source_sha256='frozen',pdf_pages=[7],original_text='OFFLINE complete text')
        raw=dict(status='ok',evidence=[item],seed_hits=[dict(item,start=0,end=21)])
        state=dict(evidence_flow={},evidence=[],tools=[dict(call_id='t1',tool_name='search_evidence',status='ok',
            arguments=dict(query='actual question A'),raw_result=raw,model_result=raw)])
        result=synthesis_evidence(state,SimpleNamespace(sources={'SOURCE_A':dict(sha256='frozen')}))
        self.assertEqual(result['source_originals'][0]['acquisition_ranks'],{'actual question A':0})

    def test_search_seed_order_is_not_overridden_by_later_need_labels(self):
        from provoke.evidence.plan import budget_order
        def row(sid, page, query, rank, needs):
            return dict(evidence_id=f'{sid}:{page}', source_id=sid, source_sha256='frozen',
                pdf_pages=[page], original_text='OFFLINE complete recommendation and conditions',
                acquisition_queries=[query], need_ids=needs,
                seed_hits=[dict(source_id='other', source_sha256='frozen', pdf_pages=[90])]*rank+
                    [dict(source_id=sid, source_sha256='frozen', pdf_pages=[page])])
        unlinked=row('SOURCE_A', 7, 'actual question A', 0, [])
        later=row('SOURCE_B', 8, 'actual question B', 1, ['e1'])
        best_later=row('SOURCE_C', 9, 'actual question B', 0, ['e1'])
        rows=[unlinked,later,best_later]; frozen=copy.deepcopy(rows)
        out=budget_order(rows,[dict(id='e1',priority='primary')])
        self.assertEqual([r['evidence_id'] for r in out],['SOURCE_A:7','SOURCE_C:9','SOURCE_B:8'])
        self.assertEqual(rows,frozen)

    def test_neighbor_cannot_inherit_another_pages_hit_rank(self):
        from provoke.evidence.plan import budget_order
        seed=dict(source_id='SOURCE_A',source_sha256='v1',pdf_pages=[5])
        def row(page,version='v1'):
            return dict(evidence_id=str(page)+version,source_id='SOURCE_A',source_sha256=version,
                pdf_pages=[page],acquisition_queries=['same query'],seed_hits=[seed])
        out=budget_order([row(4),row(5,'v2'),row(5)])
        self.assertEqual(out[0]['evidence_id'],'5v1')


