"""Offline external outputs, immutable inputs and dependency identity."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from provoke.runtime import runner as compare
from provoke.runtime import config as run
from provoke import cli as single_turn

class Release(unittest.TestCase):
    def test_output_is_external_and_inputs_are_independent(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'src';root.mkdir();outputs=Path(t)/'outputs'
            cfg=dict(output_dir=str(outputs),models={'qwen37':dict(model='qwen3.7-flash-2026-07-15',extra_body=dict(enable_thinking=False))},comparison_model='qwen37',context_tokens=32768,token_budget_policy='usage_threshold')
            config=Path(t)/'cfg.json';config.write_text(json.dumps(cfg))
            cases=[dict(id='a',question='OFFLINE_Q',audience='doctor')]
            with patch.object(run,'ROOT',root):
                with self.assertRaises(ValueError):run.output_root(dict(output_dir=str(root/'runs')))
                cp,qp=single_turn.prepare('offline_one',config,cases,paired=True)
                self.assertTrue(cp.is_relative_to(outputs));self.assertFalse(list(root.iterdir()))
                self.assertEqual(json.loads(cp.read_text())['comparison_arms'],['base','agent'])
                with self.assertRaises(FileExistsError):single_turn.prepare('offline_one',config,cases)
                cp2,_=single_turn.prepare('offline_two',config,cases)
                self.assertNotEqual(cp,cp2)
                for invalid in ([dict(cases[0],history=[dict(role='assistant',content='old')])],cases*2):
                    with self.assertRaises(ValueError):single_turn.prepare('bad',config,invalid)

    def test_dependency_snapshot_needs_no_historical_run_tree_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'src';root.mkdir();assets=Path(t)/'assets';assets.mkdir()
            (assets/'file').write_text('OFFLINE_FROZEN_ASSET')
            digest=hashlib.sha256((assets/'file').read_bytes()).hexdigest()
            manifest=root/'dependencies.json';manifest.write_text(json.dumps(dict(assets=dict(assets_dir=dict(files={'file':digest})),versions={})))
            cfg=dict(dependency_manifest='dependencies.json',assets_dir=str(assets))
            snap=compare.snapshot(root,cfg)
            self.assertIsNone(snap['history_sha256']);self.assertEqual(snap['evidence']['assets_dir']['file_count'],1)
            (assets/'file').write_text('CHANGED')
            with self.assertRaises(ValueError):compare.snapshot(root,cfg)


if __name__=='__main__':unittest.main()
