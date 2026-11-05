from provoke.baseline import base_turn, BASE_SYSTEM
"""Offline publication regressions through the registered entry and saved artifacts."""
from contextlib import redirect_stdout
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from provoke.llm.backend import Backend
from provoke.runtime import runner as compare
from provoke.runtime.report import answer_record, write_answers
from provoke import cli as single_turn
from tests.support import simulated_wire

ROOT = Path(__file__).resolve().parents[1]


class DeliveryStatus(unittest.TestCase):
    def export(self, record, arm='agent'):
        cases = [dict(id='offline', question='OFFLINE_QUESTION')]
        data = dict(comparison_arms=[arm], rows=[dict(case_id='offline', **{arm: record})])
        original = copy.deepcopy(data)
        with tempfile.TemporaryDirectory() as temporary:
            write_answers(cases, data, temporary, [arm])
            page = (Path(temporary)/'answers.html').read_text(encoding='utf-8')
        self.assertEqual(data, original)
        return answer_record(record, arm), page

    def test_rejected_delivery_keeps_diagnostic_text_and_technical_marker(self):
        for delivery in ('unavailable', 'system_failure', 'withheld'):
            with self.subTest(delivery=delivery):
                card, page = self.export(dict(status='failed', first_answer='OFFLINE_REJECTED_BODY',
                    delivered_answer='OFFLINE_TECHNICAL_NOTICE', delivery=dict(status=delivery)))
                self.assertEqual(card['availability'], 'technical_delivery')
                self.assertEqual(card['text'], 'OFFLINE_TECHNICAL_NOTICE')
                self.assertIn('以下为技术交付', page)

    def test_rejected_base_text_is_diagnostic(self):
        card, page = self.export(dict(status='response_validation_error', answer='OFFLINE_DIAGNOSTIC_BASE'), 'base')
        self.assertEqual(card['availability'], 'technical_delivery')
        self.assertIn('以下为技术交付', page)

    def test_accepted_and_legacy_deliveries_remain_reviewable(self):
        for delivery in ('full', 'research_draft', 'partial'):
            with self.subTest(delivery=delivery):
                card, _ = self.export(dict(status='degraded', first_answer='OFFLINE_BODY',
                    delivered_answer='OFFLINE_BODY', delivery=dict(status=delivery)))
                self.assertEqual(card['availability'], 'delivered')
        card, _ = self.export(dict(delivered_answer='OFFLINE_LEGACY_BODY'))
        self.assertEqual(card['availability'], 'delivered')
        card, _ = self.export(dict(status='completed', answer='OFFLINE_BASE'), 'base')
        self.assertEqual(card['availability'], 'delivered')

    def test_empty_answer_is_not_delivery(self):
        card, _ = self.export(dict(status='failed', delivered_answer=''))
        self.assertEqual(card['availability'], 'not_delivered')


class SavedBatch(unittest.TestCase):
    def run_batch(self, temporary, *, questions=1, limit=None, tool_limit=8, with_need=False, invalid=False, unknown=False):
        temporary = Path(temporary)
        config = json.loads((ROOT/'configs/config.example.json').read_text(encoding='utf-8'))
        config['models']['qwen37'].update(auth_required=False, check_shared_slot=False)
        assets = ROOT/'src/provoke/clinical'
        identity = {p.relative_to(assets).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in assets.rglob('*') if p.is_file()}
        manifest = temporary/'dependencies.json'
        manifest.write_text(json.dumps(dict(assets=dict(assets_dir=dict(files=identity)), versions={})))
        config.update(output_dir=str(temporary/'outputs'), assets_dir=str(assets), dependency_manifest=str(manifest),
                      batch_max_calls=40, batch_seconds=3600, batch_max_tool_records=tool_limit)
        if limit is not None:
            config['batch_max_tokens'] = limit
        path = temporary/'config.json'; path.write_text(json.dumps(config))
        cases = [dict(id=str(i), question='OFFLINE_QUESTION_'+str(i), patient_id='p', audience='doctor')
                 for i in range(questions)]
        cp, qp = single_turn.prepare('offline', path, cases, paired=True)
        corpus = SimpleNamespace(sources={}, chunks=[], token_count=lambda text:100)
        corpus.search = lambda *a, **kw: dict(status='empty', evidence=[], seed_hits=[],
            coverage=dict(read=[], limitations=['OFFLINE_NO_ORIGINAL']), omitted=[], error=None)
        requests = []; fake = simulated_wire(requests)
        def wire(url, body, headers, seconds):
            status, raw = fake(url, body, headers, seconds)
            response = json.loads(raw)
            schema = body.get('response_format', {}).get('json_schema', {}).get('name')
            if with_need and schema == 'Consultation':
                understood = json.loads(response['choices'][0]['message']['content'])
                understood['evidence_questions'] = [dict(question='OFFLINE_EVIDENCE_NEED', priority='primary')]
                response['choices'][0]['message']['content'] = json.dumps(understood)
            if with_need and 'tools' in body:
                fn = response['choices'][0]['message']['tool_calls'][0]['function']
                params = next(t['function']['parameters'] for t in body['tools'] if t['function']['name'] == fn['name'])
                args = json.loads(fn['arguments'])
                if 'evidence_assessments' in params.get('properties', {}):
                    args['evidence_assessments'] = []
                fn['arguments'] = json.dumps(args)
            if schema == 'ClinicalText':
                if invalid:
                    response['choices'][0]['message']['content'] = json.dumps(dict(text='OFFLINE_REJECTED_BODY', unexpected=True))
                if unknown:
                    response['usage'].pop('total_tokens')
            return status, json.dumps(response)
        with patch('provoke.evidence.corpus.Corpus', return_value=corpus), patch('provoke.llm.backend.wire', side_effect=wire), \
                patch.object(Backend, 'count_messages', return_value=100), patch.object(Backend, 'count_text', return_value=100), \
                patch('socket.create_connection', side_effect=AssertionError('Offline only')):
            target = compare.execute('offline', config_path=cp, cases_path=qp,base_handler=base_turn,base_system=BASE_SYSTEM)
        data = json.loads((target/'results.json').read_text(encoding='utf-8'))
        return target, data, json.loads((target/'summary.json').read_text(encoding='utf-8')), requests

    def test_exact_or_crossed_last_threshold_is_complete(self):
        for limit in (80, 79):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as temporary:
                _, data, summary, requests = self.run_batch(temporary, limit=limit)
                self.assertEqual(len(requests), 4)
                self.assertEqual(summary['round_ledger']['known_tokens'], 80)
                self.assertEqual(data['status'], 'complete')
                self.assertIsNone(data['stop_reason'])

    def test_threshold_still_stops_the_next_question(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, data, summary, requests = self.run_batch(temporary, questions=2, limit=80)
            self.assertEqual(data['status'], 'stopped')
            self.assertEqual(len(requests), 4)
            self.assertEqual(len(data['rows']), 1)
            self.assertEqual(summary['execution_counts']['agent']['turns']['not_started'], 1)

    def test_exact_last_tool_limit_is_complete_but_blocks_more_questions(self):
        for questions in (1, 2):
            with self.subTest(questions=questions), tempfile.TemporaryDirectory() as temporary:
                _, data, _, _ = self.run_batch(temporary, questions=questions, tool_limit=1, with_need=True)
                self.assertEqual(len(data['rows'][0]['agent']['tools']), 1)
                self.assertEqual(data['status'], 'complete' if questions == 1 else 'stopped')
                self.assertEqual(len(data['rows']), 1)

    def test_unknown_last_usage_still_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, data, summary, requests = self.run_batch(temporary, unknown=True)
            self.assertEqual(data['status'], 'stopped')
            self.assertEqual(summary['round_ledger']['unknown_usage_calls'], 1)
            self.assertEqual(len(requests), 4)

    def test_unsettled_ledger_still_stops_after_the_last_answer(self):
        from provoke.runtime.budget import Ledger
        original = Ledger.settle
        def leave_pending(ledger, number, row):
            original(ledger, number, row)
            if row.get('stage') == 'synthesis':
                ledger.reserve(dict(purpose='OFFLINE_UNSETTLED_RECORD'), 0)
        with tempfile.TemporaryDirectory() as temporary, patch.object(Ledger, 'settle', leave_pending):
            _, data, summary, requests = self.run_batch(temporary)
            self.assertEqual(data['status'], 'stopped')
            self.assertEqual(summary['round_ledger']['pending_reservations'], 1)
            self.assertEqual(len(requests), 4)

    def test_rejected_synthesis_export_uses_real_saved_delivery(self):
        with tempfile.TemporaryDirectory() as temporary:
            target, data, _, requests = self.run_batch(temporary, invalid=True)
            agent = data['rows'][0]['agent']
            self.assertEqual(agent['status'], 'failed')
            self.assertEqual(agent['first_answer'], 'OFFLINE_REJECTED_BODY')
            self.assertEqual(agent['delivery']['status'], 'unavailable')
            page = (target/'answers.html').read_text(encoding='utf-8')
            self.assertIn('data-availability="technical_delivery"', page)
            self.assertIn('以下为技术交付', page)
            self.assertEqual(len(requests), 4)

    def test_documented_model_body_example_reads_the_actual_trace(self):
        with tempfile.TemporaryDirectory() as temporary:
            target, data, _, _ = self.run_batch(temporary)
            self.assertTrue(all('response' not in c for c in data['rows'][0]['agent']['calls']))
            guide = (ROOT/'docs/OUTPUTS.md').read_text(encoding='utf-8')
            example = guide.split('```python\n', 1)[1].split('\n```', 1)[0]
            example = example.replace('/external/run/', target.as_posix()+'/')
            captured = io.StringIO()
            with redirect_stdout(captured):
                exec(compile(example, 'docs/OUTPUTS.md', 'exec'), {})
            self.assertIn('OFFLINE_SIMULATED_FORMAL', captured.getvalue())
