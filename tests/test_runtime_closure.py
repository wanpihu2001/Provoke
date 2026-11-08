"""Offline regressions for checkpoint isolation and failed batch initialization."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from provoke import cli
from provoke.llm.backend import Backend
from provoke.runtime import runner
from provoke.runtime.isolation import other_checkpoints
from provoke.workflow import ProvokeGraph
from tests.support import simulated_wire

ROOT = Path(__file__).resolve().parents[1]


class CheckpointPaths(unittest.TestCase):
    def test_missing_database_stays_missing(self):
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / 'missing#1 %23 病例' / 'state.sqlite'
            self.assertEqual(other_checkpoints(database, 'current'), {})
            self.assertFalse(database.parent.exists())

    def test_uri_characters_read_only_and_other_consultation_mutation(self):
        for name in ('run#1', 'run%23', 'run%25', 'run space 病例'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary) / name
                folder.mkdir()
                database = folder / 'state.sqlite'
                with closing(sqlite3.connect(database)) as db, db:
                    db.execute('CREATE TABLE checkpoints(thread_id TEXT, value TEXT)')
                    db.executemany('INSERT INTO checkpoints VALUES (?, ?)',
                                   [('current', 'original'), ('other', 'original')])
                original_connect = sqlite3.connect

                def read_only_connect(*args, **kwargs):
                    try:
                        db = original_connect(*args, **kwargs)
                    except sqlite3.OperationalError as exc:
                        self.fail('Exact checkpoint path could not be opened: ' + str(exc))
                    try:
                        try:
                            db.execute("UPDATE checkpoints SET value='must_not_write'")
                        except sqlite3.OperationalError as exc:
                            self.assertIn('readonly', str(exc))
                        else:
                            db.rollback()
                            self.fail('Checkpoint isolation connection allowed writes')
                    except BaseException:
                        db.close()
                        raise
                    return db

                original_bytes = database.read_bytes()
                with patch('provoke.runtime.isolation.sqlite3.connect', side_effect=read_only_connect):
                    before = other_checkpoints(database, 'current')
                self.assertEqual(database.read_bytes(), original_bytes)
                self.assertEqual(set(before), {'checkpoints'})
                with closing(sqlite3.connect(database)) as db, db:
                    db.execute("UPDATE checkpoints SET value='changed' WHERE thread_id='current'")
                self.assertEqual(other_checkpoints(database, 'current'), before)
                with closing(sqlite3.connect(database)) as db, db:
                    db.execute("UPDATE checkpoints SET value='changed' WHERE thread_id='other'")
                self.assertNotEqual(other_checkpoints(database, 'current'), before)
                self.assertEqual(set(Path(temporary).iterdir()), {folder})


class RuntimeClosure(unittest.TestCase):
    def prepare(self, temporary, name, *, questions=2, policy=True):
        temporary = Path(temporary)
        config = json.loads((ROOT / 'configs/config.example.json').read_text(encoding='utf-8'))
        config['models']['qwen37'].update(auth_required=False, check_shared_slot=False)
        assets = ROOT / 'src/provoke/clinical'
        identity = {p.relative_to(assets).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in assets.rglob('*') if p.is_file()}
        dependencies = temporary / 'dependencies.json'
        dependencies.write_text(json.dumps(dict(assets=dict(assets_dir=dict(files=identity)), versions={})), encoding='utf-8')
        config.update(output_dir=str(temporary / 'outputs'), assets_dir=str(assets),
                      dependency_manifest=str(dependencies), batch_max_calls=40, batch_seconds=3600)
        if not policy:
            config.pop('evaluation_failure_policy', None)
        path = temporary / 'config.json'
        path.write_text(json.dumps(config), encoding='utf-8')
        cases = [dict(id=str(i), question='OFFLINE_QUESTION_' + str(i), patient_id='p', audience='doctor')
                 for i in range(questions)]
        cp, qp = cli.prepare(name, path, cases)
        corpus = SimpleNamespace(sources={}, chunks=[], token_count=lambda text: 100)
        corpus.search = lambda *args, **kwargs: dict(status='empty', evidence=[], seed_hits=[],
            coverage=dict(read=[], limitations=['OFFLINE_NO_ORIGINAL']), omitted=[], error=None)
        return config, cp, qp, corpus

    def test_encoded_run_names_keep_real_graph_checkpoints_and_answers(self):
        for name in ('run#1', 'run%23 space 病例'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                _, cp, qp, corpus = self.prepare(temporary, name)
                requests = []
                with patch('provoke.evidence.corpus.Corpus', return_value=corpus), \
                        patch('provoke.llm.backend.wire', side_effect=simulated_wire(requests)), \
                        patch.object(Backend, 'count_messages', return_value=100), \
                        patch.object(Backend, 'count_text', return_value=100), \
                        patch('socket.create_connection', side_effect=AssertionError('Offline only')):
                    target = runner.execute(name, config_path=cp, cases_path=qp)
                data = json.loads((target / 'results.json').read_text(encoding='utf-8'))
                summary = json.loads((target / 'summary.json').read_text(encoding='utf-8'))
                self.assertEqual(data['status'], 'complete')
                self.assertEqual(runner.batch_exit_code(target), 0)
                self.assertEqual(len(requests), 6)
                self.assertEqual(set(data['checkpoint_proofs']), {'0', '1'})
                graph = ProvokeGraph(None, None, json.loads(cp.read_text(encoding='utf-8')), str(target / 'state.sqlite'))
                try:
                    for row in data['rows']:
                        saved = graph.snapshot(row['case_id'])
                        self.assertEqual(saved['delivered_answer'], row['agent']['delivered_answer'])
                        self.assertIn('OFFLINE_SIMULATED_FORMAL', saved['delivered_answer'])
                        self.assertFalse(saved['pending'])
                finally:
                    graph.close()
                self.assertEqual(summary['round_ledger']['known_tokens'], 120)
                self.assertEqual(summary['round_ledger']['pending_reservations'], 0)
                self.assertIn('OFFLINE_SIMULATED_FORMAL', (target / 'answers.html').read_text(encoding='utf-8'))
                self.assertEqual({p.name for p in target.parent.iterdir()},
                                 {name, name + '_inputs', name + '_budget.sqlite'})

    def test_other_consultation_mutation_stops_without_replacing_actual_answer(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, cp, qp, corpus = self.prepare(temporary, 'run#1', questions=3)
            requests = []
            original_turn = ProvokeGraph.single_turn

            def mutate_other(graph, conversation, *args, **kwargs):
                result = original_turn(graph, conversation, *args, **kwargs)
                if conversation == '1':
                    database = Path(temporary) / 'outputs/run#1/state.sqlite'
                    with closing(sqlite3.connect(database)) as db, db:
                        db.execute("DELETE FROM checkpoints WHERE thread_id='0'")
                return result

            with patch('provoke.evidence.corpus.Corpus', return_value=corpus), \
                    patch('provoke.llm.backend.wire', side_effect=simulated_wire(requests)), \
                    patch.object(Backend, 'count_messages', return_value=100), \
                    patch.object(Backend, 'count_text', return_value=100), \
                    patch.object(ProvokeGraph, 'single_turn', mutate_other), \
                    patch('socket.create_connection', side_effect=AssertionError('Offline only')):
                target = runner.execute('run#1', config_path=cp, cases_path=qp)
            data = json.loads((target / 'results.json').read_text(encoding='utf-8'))
            summary = json.loads((target / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(data['status'], 'stopped')
            self.assertEqual(data['stop_reason'], 'evaluation_save_or_isolation_stop')
            self.assertEqual(runner.batch_exit_code(target), 1)
            self.assertEqual(len(requests), 6)
            self.assertEqual(len(data['rows']), 2)
            self.assertIn('Other consultation checkpoint changed', data['evaluation_errors']['1'])
            self.assertIn('OFFLINE_SIMULATED_FORMAL', data['rows'][1]['agent']['delivered_answer'])
            self.assertEqual(summary['execution_counts']['agent']['turns']['not_started'], 1)
            self.assertEqual(summary['round_ledger']['known_tokens'], 120)

    def test_initialization_failure_is_saved_rendered_and_charged_no_new_calls(self):
        for component in ('Corpus', 'ClinicalTools'):
            for policy in (True, False):
                with self.subTest(component=component, policy=policy), tempfile.TemporaryDirectory() as temporary:
                    config, cp, qp, corpus = self.prepare(temporary, 'startup', policy=policy)
                    ledger_path = Path(temporary) / 'outputs/startup_budget.sqlite'
                    if not policy:
                        ledger = runner.batch_ledger(ledger_path, config)
                        number = ledger.reserve(dict(run='historical'), 0)
                        ledger.settle(number, dict(model_attempt=True, usage=dict(total_tokens=37), elapsed_seconds=0.25))
                    expected_error = 'MemoryError: OFFLINE_' + component + '_LOAD_FAILURE'
                    seam = 'provoke.evidence.corpus.Corpus' if component == 'Corpus' else 'provoke.clinical.tools.ClinicalTools'
                    # Replacing Corpus represents the external resource loader, never the graph or saves.
                    corpus_patch = patch('provoke.evidence.corpus.Corpus', return_value=corpus)
                    error = None
                    with corpus_patch, patch(seam, side_effect=MemoryError('OFFLINE_' + component + '_LOAD_FAILURE')), \
                            patch('provoke.llm.backend.wire', side_effect=AssertionError('No provider during failed initialization')) as wire, \
                            patch.object(Backend, 'count_messages', side_effect=AssertionError('No tokenizer')) as messages, \
                            patch.object(Backend, 'count_text', side_effect=AssertionError('No tokenizer')) as text, \
                            patch('socket.create_connection', side_effect=AssertionError('Offline only')):
                        try:
                            runner.execute('startup', config_path=cp, cases_path=qp)
                        except MemoryError as exc:
                            error = exc
                    target = Path(temporary) / 'outputs/startup'
                    data = json.loads((target / 'results.json').read_text(encoding='utf-8'))
                    self.assertEqual(data['status'], 'stopped')
                    self.assertEqual(data['initialization_error'], expected_error)
                    self.assertIsNone(data['active'])
                    self.assertEqual(data['rows'], [])
                    self.assertEqual(len(data['wall_segments_seconds']), 1)
                    self.assertGreater(data['wall_segments_seconds'][0], 0)
                    summary = json.loads((target / 'summary.json').read_text(encoding='utf-8'))
                    self.assertIn(expected_error, summary['stop_reason'])
                    self.assertEqual(summary['batch_wall_seconds'], data['wall_segments_seconds'][0])
                    self.assertEqual(summary['round_ledger'], runner.batch_ledger(ledger_path, config).snapshot())
                    self.assertEqual(summary['round_ledger']['known_tokens'], 0 if policy else 37)
                    self.assertEqual(summary['round_ledger']['model_attempts'], 0 if policy else 1)
                    self.assertEqual(summary['round_ledger']['pending_reservations'], 0)
                    self.assertEqual(summary['execution_counts']['agent']['turns']['not_started'], 2)
                    page = (target / 'answers.html').read_text(encoding='utf-8')
                    self.assertIn('data-availability="not_started"', page)
                    self.assertNotIn('OFFLINE_SIMULATED_FORMAL', page)
                    self.assertEqual(runner.batch_exit_code(target), 1)
                    self.assertIsNone(error)
                    wire.assert_not_called()
                    messages.assert_not_called()
                    text.assert_not_called()


if __name__ == '__main__':
    unittest.main()
