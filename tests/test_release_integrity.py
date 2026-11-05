"""Reject changed or missing release files using temporary data only."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from scripts.check_release import verify


class ReleaseIntegrity(unittest.TestCase):
    def test_changed_and_missing_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"models": {"fixed": {"model": "frozen", "extra_body": {"enable_thinking": False}}},
                      "comparison_model": "fixed", "temperature": 0.2, "top_p": 0.95,
                      "token_budget_policy": "usage_threshold", "consultation_mode": "single_turn"}
            (root / 'configs').mkdir()
            (root / "configs/config.example.json").write_text(json.dumps(config))
            target = root / "payload.py"
            target.write_text("original")
            release = {"files": {"payload.py": hashlib.sha256(target.read_bytes()).hexdigest(),
                       "configs/config.example.json": hashlib.sha256((root/'configs/config.example.json').read_bytes()).hexdigest()},
                       "model": "frozen", "temperature": 0.2, "top_p": 0.95}
            (root / "RELEASE.json").write_text(json.dumps(release))
            self.assertEqual(verify(root), [])
            target.write_text("changed")
            self.assertEqual(verify(root), ["Changed: payload.py"])
            target.unlink()
            self.assertEqual(verify(root), ["Missing: payload.py"])

    def test_unlisted_content_cannot_silently_enter_the_publication_tree(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'configs').mkdir()
            config = {"models": {"fixed": {"model": "frozen", "extra_body": {"enable_thinking": False}}},
                      "comparison_model": "fixed", "temperature": 0.2, "top_p": 0.95,
                      "token_budget_policy": "usage_threshold", "consultation_mode": "single_turn"}
            config_path = root/'configs/config.example.json'
            config_path.write_text(json.dumps(config))
            release = {"files": {"configs/config.example.json": hashlib.sha256(config_path.read_bytes()).hexdigest()},
                       "model": "frozen", "temperature": 0.2, "top_p": 0.95}
            (root/'RELEASE.json').write_text(json.dumps(release))
            (root/'src/provoke.egg-info').mkdir(parents=True)
            (root/'src/provoke.egg-info/PKG-INFO').write_text('GENERATED INSTALL METADATA')
            self.assertEqual(verify(root), [])
            (root/'accidental.local.json').write_text('{}')
            self.assertEqual(verify(root), ['Unlisted: accidental.local.json'])
