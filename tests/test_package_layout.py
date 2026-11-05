"""Public package and consultation boundaries; no external services."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PackageLayout(unittest.TestCase):
    def run_python(self, *args, cwd=None):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
        env['PYTHONPATH'] = str(ROOT/'src')
        return subprocess.run([sys.executable, '-B', *args], cwd=cwd or ROOT,
                              env=env, capture_output=True, text=True, timeout=40)

    def test_module_entry_is_available_outside_checkout_without_loading_baseline(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_python('-c',
                "import sys; from provoke.cli import main; "
                "assert not any(n in sys.modules for n in "
                "('compare','human_review','provoke.baseline')); "
                "sys.argv=['provoke','--help']; main()", cwd=temporary)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--question-file', result.stdout)
        self.assertNotIn('--paired', result.stdout)

    def test_comparison_is_an_optional_separate_entry(self):
        result = self.run_python(str(ROOT/'scripts/compare.py'), '--help')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--cases', result.stdout)

    def test_consultation_runtime_rejects_a_paired_run_without_explicit_baseline(self):
        from unittest.mock import patch
        from provoke.runtime.runner import execute
        config = {'comparison_arms': ['base', 'agent']}
        with patch('provoke.runtime.config.load_config', return_value=config), \
                patch('socket.create_connection', side_effect=AssertionError('Offline only')):
            with self.assertRaisesRegex(ValueError, 'separate baseline entry'):
                execute('offline')


if __name__ == '__main__':
    unittest.main()
