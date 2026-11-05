"""External configuration, output locations and resource options."""
import hashlib
import json
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = PACKAGE_ROOT.parent.parent
ROOT = CHECKOUT if (CHECKOUT/'pyproject.toml').is_file() else PACKAGE_ROOT


def output_root(config):
    path = Path(config.get('output_dir', Path.home() / 'Provoke_Outputs')).expanduser()
    path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    if path.is_relative_to(ROOT):
        raise ValueError('Run output must be outside the source repository')
    return path

def load_config(path=None):
    path=Path(path) if path else ROOT/'config.json'
    config=json.loads(path.read_text(encoding='utf-8-sig'))
    if path.resolve() != (ROOT/'config.json').resolve():
        config['_config_path']=str(path.resolve())
        config['_config_sha256']=sha(path)
    if config.get('token_budget_policy')=='usage_threshold' and (type(config['context_tokens']) is not int or config['context_tokens']<=0):
        raise ValueError('Invalid input context budget')
    if config.get('token_budget_policy')!='usage_threshold' and config['context_tokens']<=config['final_max_tokens']:
        raise ValueError('No input context reserve')
    return config

def corpus_options(config, trace=None):
    return dict(retrieval_mode=config.get('retrieval_mode','vector_legacy'),
        reranker_path=config.get('reranker_path'),trace=trace)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



