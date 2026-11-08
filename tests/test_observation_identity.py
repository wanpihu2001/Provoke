"""Keep distinct literal observations through extraction, context and SQLite save."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from provoke.clinical.state import raw_observations
from provoke.clinical.tools import ClinicalTools
from provoke.evidence.context_pack import MARKER, compose_context
from provoke.workflow import ProvokeGraph
from tests.support import ai

ROOT = Path(__file__).resolve().parents[1]


class ObservationIdentity(unittest.TestCase):
    def test_extraction_and_checkpoint_keep_equal_values_at_distinct_positions(self):
        for text in ('最大室壁厚20 mm，左房前后径20 mm。', '父亲年龄40岁，母亲年龄40岁。'):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as temporary:
                config = json.loads((ROOT / 'configs/config.example.json').read_text(encoding='utf-8'))
                tools = ClinicalTools(SimpleNamespace(sources={}, token_count=lambda text: 100), str(ROOT / 'src/provoke/clinical'))
                graph = ProvokeGraph(None, tools, config, str(Path(temporary) / 'state.sqlite'))
                try:
                    state = graph.intake(dict(conversation_id='literal', patient_id='p', question=text, audience='doctor', reports=[]))
                    # No clinical field is proposed; this exercises the real extraction and raw-span path.
                    def extract_request(state, stage, messages, schemas):
                        self.assertTrue(stage.startswith('extraction'))
                        return ai('Extraction', {'facts': []})
                    for index in range(2):
                        state['pending'] = [dict(id='extract_' + str(index), name='extract_report', args=dict(source_ids=['input_1'], fields=['lvef']))]
                        with patch.object(graph, 'request', side_effect=extract_request):
                            state = graph.execute(state)
                        self.assertEqual(len(state['observations']), 2, state['tools'])
                    expected = raw_observations(state['sources'])
                    self.assertEqual({o['occurrence_id'] for o in state['observations']}, {o['occurrence_id'] for o in expected})
                    self.assertEqual(len({o['id'] for o in state['observations']}), 2)
                    state = graph.persist(state)
                    graph.graph.update_state({'configurable': {'thread_id': 'literal'}}, state, as_node='persist')
                    self.assertEqual(graph.snapshot('literal')['observations'], state['observations'])
                finally:
                    graph.close()

    def test_context_hides_only_the_matching_grounded_occurrence(self):
        config = json.loads((ROOT / 'configs/config.example.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as temporary:
            graph = ProvokeGraph(None, None, config, str(Path(temporary) / 'state.sqlite'))
            try:
                state = graph.intake(dict(conversation_id='context', patient_id='p', question='LVEF60%，RVEF60%。', audience='doctor', reports=[]))
                state['evidence_flow'] = {'needs': []}
                state['observations'] = raw_observations(state['sources'])
                first, second = state['observations']
                fact = dict(id='f1', source_id='input_1', subject_id='p', field='lvef', value=60.0, unit='%',
                            status='known', active=True, date=None, modality=None, condition=None, treatment_phase=None,
                            binding=dict(start=first['start'], end=first['end'] - 1), turn=1, version=1)
                def visible(candidate):
                    state['facts'] = [candidate]
                    messages = compose_context(graph, state, 'synthesis', 'OFFLINE')
                    return next(json.loads(m.content[len(MARKER):]).get('literal_report_spans', []) for m in messages
                                if isinstance(m.content, str) and m.content.startswith(MARKER))
                self.assertEqual(visible(fact), [second])
                for changes in ({'subject_id': 'relative'}, {'source_id': 'other'}, {'active': False},
                                {'status': 'unknown'}, {'status': 'conflicting'}, {'binding': {}},
                                {'binding': dict(start=999, end=1000)}, {'date': '2025-01-01'}):
                    with self.subTest(changes=changes):
                        source = copy.deepcopy(state['observations'])
                        if 'date' in changes:
                            state['observations'] = [dict(o, date='2024-01-01') for o in source]
                        self.assertEqual(len(visible(dict(fact, **changes))), 2)
                        state['observations'] = source
            finally:
                graph.close()


if __name__ == '__main__':
    unittest.main()
