"""Reject changed or missing release files using temporary data only."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from tools.check_release import verify


class ReleaseIntegrity(unittest.TestCase):
    def test_changed_and_missing_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"models": {"fixed": {"model": "frozen", "extra_body": {"enable_thinking": False}}},
                      "comparison_model": "fixed", "temperature": 0.2, "top_p": 0.95,
                      "token_budget_policy": "usage_threshold", "consultation_mode": "single_turn"}
            (root / "config.example.json").write_text(json.dumps(config))
            target = root / "payload.py"
            target.write_text("original")
            release = {"files": {"payload.py": hashlib.sha256(target.read_bytes()).hexdigest()},
                       "model": "frozen", "temperature": 0.2, "top_p": 0.95}
            (root / "RELEASE.json").write_text(json.dumps(release))
            self.assertEqual(verify(root), [])
            target.write_text("changed")
            self.assertEqual(verify(root), ["Changed: payload.py"])
            target.unlink()
            self.assertEqual(verify(root), ["Missing: payload.py"])
