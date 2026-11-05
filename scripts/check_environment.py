"""Check configuration and frozen resources without contacting external services."""
import argparse
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'));sys.path.insert(0, str(ROOT))

from provoke.runtime.snapshot import snapshot
from provoke.runtime.config import load_config, output_root


def check(config_path):
    config = load_config(config_path)
    spec = config['models'][config['comparison_model']]
    if (spec['model'] != 'qwen3.7-flash-2026-07-15'
            or spec.get('extra_body', {}).get('enable_thinking') is not False):
        raise ValueError('The research entry requires its fixed qwen3.7 nonthinking configuration.')
    endpoint = urlsplit(spec.get('url', ''))
    if endpoint.scheme != 'https' or not endpoint.hostname or endpoint.hostname.lower() == 'your_endpoint':
        raise ValueError('Set a real HTTPS model endpoint in the private configuration.')
    counter = urlsplit(spec.get('tokenizer_url', config.get('tokenizer_url', '')))
    if counter.scheme not in ('http', 'https') or not counter.hostname:
        raise ValueError('Set tokenizer_url for the configured counting service.')
    if spec.get('auth_required'):
        name = spec.get('api_key_env', config.get('api_key_env', 'DASHSCOPE_API_KEY'))
        credential_file = spec.get('credential_file', config.get('credential_file'))
        if not os.environ.get(name) and not (credential_file and Path(credential_file).is_file()):
            raise ValueError(f'Set the {name} environment variable before running a consultation.')
    output = output_root(config)
    frozen = snapshot(ROOT, config)
    return {'model': spec['model'], 'enable_thinking': False,
            'resource_files': sum(item['file_count'] for item in frozen['evidence'].values()),
            'package_versions': len(frozen['versions']), 'external_output_directory': str(output),
            'service_connections_tested': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    try:
        result = check(args.config)
    except (ValueError, KeyError, OSError, ImportError) as error:
        print('Environment check failed: ' + str(error))
        return 2
    print(json.dumps(result, indent=2))
    print('Configuration and resource checks passed. Model and counting services were not contacted.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
