"""Program checks retain research delivery and do not authorize clinical release."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from provoke.verification import ClinicalText, prepare_delivery
from provoke.workflow import ProvokeGraph

ROOT = Path(__file__).resolve().parents[1]


class ProgramDelivery(unittest.TestCase):
    def test_verification_never_requests_a_second_model_check(self):
        config = json.loads((ROOT / 'configs/config.example.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as temporary:
            graph = ProvokeGraph(None, None, config, str(Path(temporary) / 'state.sqlite'))
            try:
                state = graph.intake(dict(conversation_id='delivery', patient_id='p', question='一般知识', audience='doctor', reports=[]))
                state['structured_answer'] = ClinicalText(text='OFFLINE_FORMAL_BODY').to_answer()
                state['first_answer'] = state['structured_answer']['answer']
                with patch.object(graph, 'request', side_effect=AssertionError('Program verification cannot generate')):
                    graph.verify(state)
                    graph.persist(state)
                self.assertEqual(state['delivery']['status'], 'research_draft')
                self.assertEqual(state['first_answer'], state['delivery']['text'])
                self.assertFalse(state['delivery']['patient_release_authorized'])
                self.assertFalse(state['delivery']['clinical_correctness_certified'])
                self.assertNotIn('answer_check', state)
                self.assertFalse(state['calls'])
            finally:
                graph.close()

    def test_failed_program_checks_and_nonresearch_delivery_stay_withheld(self):
        answer = ClinicalText(text='OFFLINE_FORMAL_BODY').to_answer()
        passed = dict(program_status='passed_limited_checks', violations=[])
        self.assertEqual(prepare_delivery(answer, passed, research_draft=False)['status'], 'withheld')
        failed = dict(program_status='failed', violations=[dict(code='program_result_record_mismatch')])
        result = prepare_delivery(answer, failed, research_draft=True)
        self.assertEqual(result['status'], 'withheld')
        self.assertEqual(result['reasons'], failed['violations'])

    def test_retired_audit_configuration_cannot_enable_generation(self):
        config = json.loads((ROOT / 'configs/config.example.json').read_text(encoding='utf-8'))
        config.update(answer_check_enabled=True, delivery_mode='strict')
        with tempfile.TemporaryDirectory() as temporary, self.assertRaisesRegex(ValueError, 'not supported'):
            graph = ProvokeGraph(None, None, config, str(Path(temporary) / 'state.sqlite'))
            graph.close()


if __name__ == '__main__':
    unittest.main()
