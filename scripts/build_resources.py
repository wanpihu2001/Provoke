"""Build private resources from lawfully obtained, text-identical PDFs; no model API calls."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT))


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def new_external_directory(path):
    path=Path(path).expanduser().resolve()
    if path.is_relative_to(ROOT):raise ValueError('Keep generated resources outside the source checkout.')
    path.mkdir(parents=True,exist_ok=False)
    return path


def checked_url(value,*,https_only=False):
    parsed=urlsplit(value)
    if parsed.scheme not in (('https',) if https_only else ('http','https')) or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Use a plain service URL without credentials, query or fragment.')
    return value.rstrip('/')


def extract_sources(pdf_dir,assets_dir,template,fingerprints):
    import pypdf
    if pypdf.__version__!=fingerprints['pypdf_version']:
        raise ValueError('Install pypdf=='+fingerprints['pypdf_version']+' for the recorded extraction procedure.')
    pdf_dir=Path(pdf_dir);assets_dir=Path(assets_dir)
    if assets_dir.exists():raise FileExistsError('A new asset directory is required.')
    sources=copy.deepcopy(template['sources']);extracted={};differences=[]
    if {s['source_id']for s in sources}!=set(fingerprints['sources']):raise ValueError('Source inventory/fingerprint mismatch.')
    for source in sources:
        sid=source['source_id'];path=pdf_dir/(sid+'.pdf');expected=fingerprints['sources'][sid]
        if expected['pdf_pages']!=source['pdf_pages'] or len(expected['pages'])!=expected['pdf_pages']:
            raise ValueError(sid+': incomplete or inconsistent page fingerprint inventory.')
        if not path.is_file():raise ValueError(sid+': obtain the registered PDF lawfully and save it as '+sid+'.pdf')
        original_sha=source['sha256'];pdf_sha=digest(path)
        reader=pypdf.PdfReader(path)
        if len(reader.pages)!=expected['pdf_pages']:raise ValueError(sid+': PDF page count differs from the registered edition.')
        rows=[];different=[]
        for number,(page,check) in enumerate(zip(reader.pages,expected['pages']),1):
            if check['pdf_page']!=number:raise ValueError(sid+': unordered page fingerprint inventory.')
            try:text=page.extract_text() or ''
            except Exception as exc:raise ValueError(sid+': page '+str(number)+' extraction failed ('+type(exc).__name__+').') from None
            status='text_extracted' if text.strip() else 'no_text'
            if status!=check['status'] or hashlib.sha256(text.encode()).hexdigest()!=check['text_sha256']:different.append(number)
            rows.append(dict(pdf_page=number,text=text,status=status,characters=len(text),error=None))
        if different:raise ValueError(sid+': page text differs on pages '+','.join(map(str,different))+'. Obtain the registered edition; do not edit fingerprints or substitute another edition.')
        if pdf_sha!=original_sha:differences.append(sid)
        source.update(sha256=pdf_sha,source_pdf_sha256=pdf_sha,source_pdf_path=str(path.resolve()),
            bytes=path.stat().st_size,extraction_file='extracted/'+sid+'.json')
        extracted[sid]=dict(source=dict(source_id=sid,sha256=pdf_sha,pdf_pages=len(rows)),pages=rows)
    # Validate every source before creating a usable registry; never publish a partial library.
    assets_dir.mkdir(parents=True)
    (assets_dir/'extracted').mkdir()
    for sid,data in extracted.items():write_json(assets_dir/'extracted'/(sid+'.json'),data)
    registry=copy.deepcopy(template)
    registry.update(source_root=str(pdf_dir.resolve()),sources=sources,original_sources_unchanged=not differences,
        resource_profile='locally_rebuilt_page_text_verified')
    write_json(assets_dir/'registry.json',registry)
    return dict(page_text_identity_verified=True,pdf_byte_identity_differences=differences,
        sources=len(sources),pages=sum(len(d['pages'])for d in extracted.values()),pypdf_version=pypdf.__version__)


def local_config(base,model_url,counter_url,template):
    base=Path(base).resolve();config=copy.deepcopy(template)
    config['models']['qwen37']['url']=checked_url(model_url,https_only=True)
    config.update(assets_dir=str(base/'assets'),index_dir=str(base/'index'),
        encoder_path=str(base/'models/encoder'),reranker_path=str(base/'models/reranker'),
        output_dir=str(base/'consultations'),dependency_manifest=str(base/'dependencies.local.json'),
        tokenizer_url=checked_url(counter_url))
    return config


def verify_prepared_models(models_dir,reference=None):
    """Rebuilt corpus bytes may vary; the adopted model inputs may not."""
    reference=reference or json.loads((ROOT/'resources/dependencies.json').read_text(encoding='utf-8'))
    checked=0
    for name,key in (('encoder','encoder_path'),('reranker','reranker_path')):
        directory=Path(models_dir)/name
        expected={n:h for n,h in reference['assets'][key]['files'].items()if n!='README.md'}
        actual={p.relative_to(directory).as_posix():p for p in directory.rglob('*')if p.is_file()and '.git'not in p.parts}
        missing=set(expected)-set(actual)
        extra=set(actual)-set(expected)-{'README.md'}
        if missing or extra:raise ValueError(name+': incomplete or unexpected model input files: '+','.join(sorted(missing|extra)))
        for file,sha in expected.items():
            if digest(actual[file])!=sha:raise ValueError(name+': recorded model identity mismatch: '+file)
            checked+=1
    return dict(model_identities_verified=True,checked_functional_files=checked)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf-dir',type=Path,required=True,help='Authorized PDFs named PV26-S001.pdf through PV26-S027.pdf')
    parser.add_argument('--models-dir',type=Path,required=True,help='Output of prepare_models.py; contains encoder/ and reranker/')
    parser.add_argument('--output',type=Path,required=True,help='New external resource/configuration directory')
    parser.add_argument('--model-url',required=True)
    parser.add_argument('--tokenizer-url',default='http://127.0.0.1:8091')
    args=parser.parse_args()
    try:
        if args.pdf_dir.resolve().is_relative_to(ROOT):raise ValueError('Keep authorized PDFs outside the checkout.')
        base=args.output.expanduser().resolve()
        config=local_config(base,args.model_url,args.tokenizer_url,json.loads((ROOT/'configs/config.example.json').read_text(encoding='utf-8')))
        models=args.models_dir.expanduser().resolve()
        model_proof=verify_prepared_models(models)
        base=new_external_directory(base)
        proof=extract_sources(args.pdf_dir,base/'assets',json.loads((ROOT/'resources/registry.template.json').read_text(encoding='utf-8')),
            json.loads((ROOT/'resources/page_text_fingerprints.json').read_text(encoding='utf-8')))
        shutil.copytree(ROOT/'src/provoke/clinical/calculator',base/'assets/calculator')
        proof.update(model_proof)
        config.update(encoder_path=str(models/'encoder'),reranker_path=str(models/'reranker'))
        from provoke.evidence.corpus import build_index,Corpus
        build_index(base/'assets',base/'index',config['encoder_path'])
        def no_count_during_identity_check(text):
            raise RuntimeError('This stage checks resource identity only; real counting belongs to the configured service.')
        Corpus(str(base/'assets'),str(base/'index'),config['encoder_path'],no_count_during_identity_check,
            retrieval_mode=config['retrieval_mode'],reranker_path=config['reranker_path'])
        frozen=json.loads((ROOT/'resources/dependencies.json').read_text(encoding='utf-8'))
        assets={}
        for key in ('assets_dir','index_dir','encoder_path','reranker_path'):
            path=Path(config[key]);assets[key]=dict(path=str(path),files={p.relative_to(path).as_posix():digest(p)for p in sorted(path.rglob('*'))if p.is_file() and '.git'not in p.parts})
        manifest=dict(assets=assets,versions=frozen['versions'],resource_profile='locally_rebuilt_page_text_verified',
            original_dependency_manifest_sha256=digest(ROOT/'resources/dependencies.json'),build=proof)
        manifest['resource_snapshot_id']=hashlib.sha256(json.dumps({k:v['files']for k,v in assets.items()},sort_keys=True).encode()).hexdigest()
        write_json(base/'dependencies.local.json',manifest)
        from provoke.runtime.snapshot import snapshot
        snapshot(ROOT,config,development=True)
        write_json(base/'config.local.json',config)
        write_json(base/'resource-build.json',dict(proof,resource_snapshot_id=manifest['resource_snapshot_id'],
            no_model_api_calls=True,original_frozen_manifest_modified=False,
            parser_limitations='Text hashes verify extracted characters, not figures, tables, reading order or medical correctness.'))
        print(json.dumps(dict(status='resources_built',config=str(base/'config.local.json'),**proof),ensure_ascii=False,indent=2))
        print('No model API was called. Set DASHSCOPE_API_KEY, check the counter and environment, then start a consultation.')
        return 0
    except (ValueError,OSError,ImportError) as exc:
        print('Resource build failed: '+str(exc),file=sys.stderr)
        return 2


if __name__=='__main__':raise SystemExit(main())
