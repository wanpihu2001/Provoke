"""Validate frozen resources and record code/configuration identities without service calls."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from provoke.runtime.config import sha

def snapshot(root: Path, config: dict, development=False) -> dict:
    if config.get('dependency_manifest'):
        manifest=Path(config['dependency_manifest'])
        if not manifest.is_absolute():manifest=root/manifest
        baseline=json.loads(manifest.read_text(encoding='utf-8'))
        resources={}
        for kind,resource in baseline['assets'].items():
            directory=Path(config[kind])
            current={p.relative_to(directory).as_posix():sha(p) for p in sorted(directory.rglob('*')) if p.is_file() and '.git' not in p.parts}
            if not current or current!=resource['files']:
                raise ValueError('Frozen evidence or model dependency changed: '+kind)
            resources[kind]=dict(path=str(directory),file_count=len(current),tree_sha256=hashlib.sha256(json.dumps(current,sort_keys=True).encode()).hexdigest())
        versions={name:importlib.metadata.version(name) for name in baseline['versions']}
        if versions!=baseline['versions']:raise ValueError('Frozen runtime dependencies changed')
        files=sorted(p for p in root.rglob('*') if p.is_file() and '.git' not in p.parts
            and '__pycache__' not in p.parts and not any(part.endswith('.egg-info') for part in p.parts)
            and p.suffix in ('.py','.json','.toml','.md','.txt','.lock'))
        git={}
        for key,args in [('commit',['rev-parse','HEAD']),('worktree_status',['status','--porcelain'])]:
            try:git[key]=subprocess.check_output(['git',*args],cwd=root,text=True,stderr=subprocess.DEVNULL).strip()
            except (OSError,subprocess.CalledProcessError):git[key]=None
        return dict(code_sha256={p.relative_to(root).as_posix():sha(p) for p in files if p.is_relative_to(root)},config=config,git=git,
            evidence=resources,versions=versions,python=sys.version,executable=sys.executable,
            baseline_sha256=sha(manifest),history_sha256=None)
    raise ValueError('A frozen external dependency_manifest is required')
