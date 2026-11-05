"""Publication entry points: clear configuration errors and offline preflight."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from provoke.llm import backend as backend
from provoke.runtime import runner as compare

ROOT = Path(__file__).resolve().parents[1]


class Publication(unittest.TestCase):
    def test_missing_credential_reports_environment_variable(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'DASHSCOPE_API_KEY'):
                backend.load_key({'api_key_env': 'DASHSCOPE_API_KEY'})

    def test_cases_require_an_explicit_file(self):
        with self.assertRaisesRegex(ValueError, '--cases'):
            compare.load_cases()
        cases = compare.load_cases(ROOT / 'examples/single_turn_cases.json')
        self.assertEqual(len(cases), 1)

    def test_preflight_reuses_resource_verifier_and_sends_no_requests(self):
        from scripts.check_environment import check
        config = json.loads((ROOT / 'configs/config.example.json').read_text(encoding='utf-8'))
        config['models']['qwen37'].update(url='https://offline.invalid/chat/completions', auth_required=False)
        with tempfile.TemporaryDirectory() as temporary:
            config['output_dir'] = str(Path(temporary) / 'outputs')
            path = Path(temporary) / 'config.local.json'
            path.write_text(json.dumps(config))
            snapshot = {'evidence': {'assets_dir': {'file_count': 2}}, 'versions': {'pydantic': 'test'}}
            with patch('scripts.check_environment.snapshot', return_value=snapshot) as verify_resources:
                with patch.object(backend.Backend, 'call', side_effect=AssertionError('No model calls')):
                    result = check(path)
            self.assertEqual(result['resource_files'], 2)
            self.assertEqual(result['model'], 'qwen3.7-flash-2026-07-15')
            verify_resources.assert_called_once()
            self.assertFalse((Path(temporary) / 'outputs').exists())

    def test_preflight_rejects_unset_endpoint_and_missing_credentials(self):
        from scripts.check_environment import check
        config = json.loads((ROOT / 'configs/config.example.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {}, clear=True):
            path = Path(temporary) / 'config.local.json'
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'endpoint'):
                check(path)
            fixed = copy.deepcopy(config)
            fixed['models']['qwen37']['url'] = 'https://offline.invalid/chat/completions'
            path.write_text(json.dumps(fixed))
            with self.assertRaisesRegex(ValueError, 'DASHSCOPE_API_KEY'):
                check(path)
