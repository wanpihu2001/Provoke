"""Verify frozen files without importing the Agent or contacting services."""
from pathlib import Path
import hashlib
import json
import sys


def verify(root):
    root = Path(root).resolve()
    release = json.loads((root / "RELEASE.json").read_text(encoding="utf-8"))
    errors = []
    for name, expected in release["files"].items():
        path = root / name
        if not path.resolve().is_relative_to(root):
            errors.append("Invalid release path: " + name)
        elif not path.is_file():
            errors.append("Missing: " + name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append("Changed: " + name)
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if (not path.is_file() or relative.parts[0] in ('build', 'dist')
                or any(part in ('.git', '__pycache__') or part.endswith('.egg-info') for part in relative.parts)):
            continue
        name = relative.as_posix()
        if name != 'RELEASE.json' and name not in release['files']:
            errors.append('Unlisted: ' + name)
    config = json.loads((root / "configs/config.example.json").read_text(encoding="utf-8"))
    spec = config["models"][config["comparison_model"]]
    if (spec["model"] != release["model"] or spec.get("extra_body", {}).get("enable_thinking") is not False
            or config["temperature"] != release["temperature"] or config["top_p"] != release["top_p"]
            or config.get("token_budget_policy") != "usage_threshold"
            or config.get("consultation_mode") != "single_turn"):
        errors.append("Frozen model/method settings do not match")
    return errors


def main():
    root = Path(__file__).resolve().parents[1]
    errors = verify(root)
    if errors:
        print("Release verification failed:\n" + "\n".join(errors))
        return 1
    release = json.loads((root / "RELEASE.json").read_text(encoding="utf-8"))
    print("Release " + release["release"] + ": " + str(len(release["files"])) + " file hashes verified; no service calls.")
    print("External resources and medical answer quality are not checked by this command.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
