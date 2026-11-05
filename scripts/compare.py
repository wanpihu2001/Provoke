"""Optional same-backbone Base/Provoke paired execution; no scoring or statistics."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from provoke.baseline import BASE_SYSTEM, base_turn
from provoke.cli import prepare
from provoke.runtime.runner import batch_exit_code, execute, load_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--cases', required=True)
    args = parser.parse_args()
    config, questions = prepare(args.name, args.config, load_cases(args.cases), paired=True)
    target = execute(args.name, config_path=config, cases_path=questions,
                     base_handler=base_turn, base_system=BASE_SYSTEM)
    print(target)
    return batch_exit_code(target)


if __name__ == '__main__':
    raise SystemExit(main())
