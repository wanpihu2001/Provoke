"""Acquire pinned, publicly licensed model files outside Git; no clinical generation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT))
from scripts.build_resources import new_external_directory,verify_prepared_models


def verify_sha256(path,expected):
    path=Path(path)
    with path.open('rb')as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
    if actual!=expected:raise ValueError('SHA-256 mismatch: '+path.name)
    return path


def fetch_file(spec,name,cache):
    record=spec['files'][name];path=Path(cache)/spec['revision']/name
    path.parent.mkdir(parents=True,exist_ok=True)
    def verify(file):
        if file.stat().st_size!=record['bytes']:raise ValueError('Recorded file size mismatch: '+name)
        if 'sha256'in record:verify_sha256(file,record['sha256'])
        else:
            checksum=hashlib.sha1(b'blob '+str(file.stat().st_size).encode()+b'\0'+file.read_bytes()).hexdigest()
            if checksum!=record['git_blob_sha1']:raise ValueError('Pinned upstream Git-blob mismatch: '+name)
    if not path.is_file():
        print('Downloading '+spec['repo']+'/'+name,flush=True)
        try:
            from huggingface_hub import hf_hub_download
            downloaded=Path(hf_hub_download(repo_id=spec['repo'],filename=name,revision=spec['revision'],
                token=False,endpoint='https://huggingface.co',cache_dir=str(Path(cache)/'hub')))
            verify(downloaded)
            shutil.copy2(downloaded,path)
        except Exception as exc:
            raise ValueError('Download failed for '+spec['repo']+'/'+name+' ('+type(exc).__name__+'). No alternate revision was selected.')from None
    verify(path)
    return path


def prepare(output,*,counter_only=False,download_only=False,cache=None):
    if counter_only and download_only:raise ValueError('Choose either counter-only or download-only.')
    output=new_external_directory(output)
    cache=Path(cache).expanduser().resolve() if cache else output if download_only else output.parent/'provoke-download-cache'
    if cache.is_relative_to(ROOT):raise ValueError('Keep model download cache outside the checkout.')
    recipe=json.loads((ROOT/'resources/model_sources.json').read_text(encoding='utf-8'))
    if download_only:
        for key in ('encoder','reranker'):
            spec=recipe['models'][key]
            for name in spec['files']:fetch_file(spec,name,cache)
    elif counter_only:
        spec=recipe['models']['counter']
        for name in spec['files']:shutil.copy2(fetch_file(spec,name,cache),output/name)
    else:
        downloaded={}
        for key in ('encoder','reranker'):
            spec=recipe['models'][key];folder=cache/spec['revision'] if key=='encoder' else output/key
            folder.mkdir(parents=True,exist_ok=True)
            for name in spec['files']:
                downloaded_file=fetch_file(spec,name,cache)
                if key!='encoder':shutil.copy2(downloaded_file,folder/name)
            downloaded[key]=folder
        from transformers import AutoModel,AutoTokenizer
        model=AutoModel.from_pretrained(downloaded['encoder'],local_files_only=True,use_safetensors=True)
        encoder=output/'encoder'
        model.save_pretrained(encoder,safe_serialization=True)
        AutoTokenizer.from_pretrained(downloaded['encoder'],local_files_only=True).save_pretrained(encoder)
        # Keep the adopted transformer/pooling/normalization settings, not upstream defaults.
        for path in (ROOT/'resources/model_config/e5').rglob('*.json'):
            target=encoder/path.relative_to(ROOT/'resources/model_config/e5');target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        # The adopted fast-tokenizer snapshot has no legacy fallback vocabulary files.
        for name in ('special_tokens_map.json','sentencepiece.bpe.model','added_tokens.json','tokenizer.model'):
            generated=encoder/name
            if generated.is_file():generated.unlink()
        verify_sha256(encoder/'model.safetensors',recipe['models']['encoder']['exported_weight_sha256'])
        shutil.copy2(ROOT/'resources/model_config/bge/provoke_model.json',output/'reranker/provoke_model.json')
        for path in (encoder,output/'reranker'):
            (path/'README.md').write_text('Locally prepared for Provoke from the pinned upstream model.\nSee MODEL_SOURCES.json in the parent directory for the upstream revision and MIT license.\n',encoding='utf-8')
        verify_prepared_models(output)
    (output/'MODEL_SOURCES.json').write_text(json.dumps(recipe,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if (ROOT/'resources/licenses').exists():shutil.copytree(ROOT/'resources/licenses',output/'licenses')
    print('Prepared '+str(output)+'. Model files remain outside the source checkout.',flush=True)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New external directory')
    parser.add_argument('--cache',type=Path,help='External download cache')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--counter-only',action='store_true',help='Download only the pinned GGUF for the separate counting server')
    mode.add_argument('--download-only',action='store_true',help='Create a portable retrieval-model download cache without importing Transformers')
    args=parser.parse_args()
    try:prepare(args.output,counter_only=args.counter_only,download_only=args.download_only,cache=args.cache);return 0
    except (ValueError,OSError,ImportError)as exc:print('Model preparation failed: '+str(exc),file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
