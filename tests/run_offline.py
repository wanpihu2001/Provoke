"""Run portable tests without contacting model, counting or network services."""
from pathlib import Path
import sys,unittest
from unittest.mock import patch
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
with patch('backend.wire',side_effect=AssertionError('Offline test forbids services')),patch('socket.create_connection',side_effect=AssertionError('Offline test forbids network')):
 suite=unittest.defaultTestLoader.discover(str(root/'tests'),pattern='test_*.py',top_level_dir=str(root))
 result=unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(not result.wasSuccessful())
