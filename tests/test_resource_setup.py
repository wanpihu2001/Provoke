"""Resource preparation contracts use generated PDFs and fake network responses only."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr

from scripts import build_resources, check_counting_service, prepare_models

ROOT=Path(__file__).resolve().parents[1]


class ResourceBuild(unittest.TestCase):
    def pdf(self,path,text='SYNTHETIC RESOURCE TEXT',producer='synthetic'):
        from pypdf import PdfWriter
        from pypdf.generic import DictionaryObject,NameObject,DecodedStreamObject
        writer=PdfWriter();page=writer.add_blank_page(300,200)
        font=DictionaryObject({NameObject('/Type'):NameObject('/Font'),NameObject('/Subtype'):NameObject('/Type1'),NameObject('/BaseFont'):NameObject('/Helvetica')})
        page[NameObject('/Resources')]=DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):writer._add_object(font)})})
        stream=DecodedStreamObject();stream.set_data(('BT /F1 12 Tf 20 100 Td ('+text+') Tj ET').encode())
        page[NameObject('/Contents')]=writer._add_object(stream)
        writer.add_metadata({'/Producer':producer})
        with path.open('wb') as out:writer.write(out)

    def recipe(self,text='SYNTHETIC RESOURCE TEXT'):
        registry=dict(sources=[dict(source_id='PV26-S001',formal_title='Synthetic resource',pdf_pages=1,sha256='0'*64,
            source_pdf_sha256='0'*64,retrieval_policy=dict(mode='historical_only',required_notice='SYNTHETIC_NOTICE'),
            published_corrections=[dict(doi='OFFLINE_DOI',locations=[dict(pdf_page=1,change='SYNTHETIC_CORRECTION')])])])
        pages=dict(pypdf_version='6.10.0',sources={'PV26-S001':dict(pdf_pages=1,pages=[dict(pdf_page=1,status='text_extracted',text_sha256=hashlib.sha256(text.encode()).hexdigest())])})
        return registry,pages

    def test_matching_text_with_different_pdf_metadata_is_explicit_local_version(self):
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);pdfs=t/'pdfs';pdfs.mkdir();self.pdf(pdfs/'PV26-S001.pdf')
            registry,pages=self.recipe();before=copy.deepcopy(registry)
            proof=build_resources.extract_sources(pdfs,t/'assets',registry,pages)
            saved=json.loads((t/'assets/registry.json').read_text())['sources'][0]
            text=json.loads((t/'assets/extracted/PV26-S001.json').read_text())['pages'][0]['text']
            self.assertEqual(text,'SYNTHETIC RESOURCE TEXT')
            self.assertEqual(registry,before)
            self.assertEqual(saved['retrieval_policy'],registry['sources'][0]['retrieval_policy'])
            self.assertEqual(saved['published_corrections'],registry['sources'][0]['published_corrections'])
            self.assertNotEqual(saved['sha256'],'0'*64)
            self.assertTrue(proof['page_text_identity_verified'])
            self.assertEqual(proof['pdf_byte_identity_differences'],['PV26-S001'])

    def test_text_mismatch_and_missing_pdf_do_not_create_an_accepted_resource(self):
        for missing in (False,True):
            with self.subTest(missing=missing),tempfile.TemporaryDirectory() as t:
                t=Path(t);pdfs=t/'pdfs';pdfs.mkdir()
                if not missing:self.pdf(pdfs/'PV26-S001.pdf',text='DIFFERENT TEXT')
                with self.assertRaisesRegex(ValueError,'PV26-S001'):
                    build_resources.extract_sources(pdfs,t/'assets',*self.recipe())
                self.assertFalse((t/'assets/registry.json').exists())

    def test_output_must_be_new_and_external(self):
        for path in (ROOT/'private_test_output',ROOT/'tools/../private_test_output'):
            with self.assertRaises(ValueError):build_resources.new_external_directory(path)
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(FileExistsError):build_resources.new_external_directory(Path(t))
            result=build_resources.new_external_directory(Path(t)/'fresh')
            self.assertTrue(result.is_dir())

    def test_incomplete_or_inconsistent_page_fingerprints_are_rejected(self):
        for change in ('missing','page_count','order'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as t:
                t=Path(t);pdfs=t/'pdfs';pdfs.mkdir();self.pdf(pdfs/'PV26-S001.pdf')
                registry,pages=self.recipe()
                if change=='missing':pages['sources']['PV26-S001']['pages']=[]
                elif change=='page_count':registry['sources'][0]['pdf_pages']=2
                else:pages['sources']['PV26-S001']['pages'][0]['pdf_page']=2
                with self.assertRaisesRegex(ValueError,'PV26-S001'):
                    build_resources.extract_sources(pdfs,t/'assets',registry,pages)
                self.assertFalse((t/'assets/registry.json').exists())

    def test_generated_config_preserves_clinical_settings_and_uses_no_literal_key(self):
        original=json.loads((ROOT/'configs/config.example.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as t:
            result=build_resources.local_config(Path(t),'https://model.invalid/v1/chat/completions','http://127.0.0.1:8091',original)
            self.assertNotIn('api_key',result)
            self.assertEqual(result['models']['qwen37']['api_key_env'],'DASHSCOPE_API_KEY')
            self.assertEqual(result['models']['qwen37']['model'],original['models']['qwen37']['model'])
            changed={'assets_dir','index_dir','encoder_path','reranker_path','output_dir','dependency_manifest','tokenizer_url','models'}
            self.assertEqual({k:v for k,v in result.items()if k not in changed},{k:v for k,v in original.items()if k not in changed})
            left=copy.deepcopy(result['models']);right=copy.deepcopy(original['models'])
            left['qwen37'].pop('url');right['qwen37'].pop('url');self.assertEqual(left,right)
            for url in ('https://key@model.invalid/x','https://model.invalid/x?api_key=secret','http://model.invalid/x'):
                with self.assertRaises(ValueError):build_resources.local_config(Path(t),url,'http://127.0.0.1:8091',original)

    def test_failed_final_validation_never_emits_a_usable_config(self):
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);pdfs=t/'pdfs';pdfs.mkdir();models=t/'models'
            for name in ('encoder','reranker'):
                (models/name).mkdir(parents=True);(models/name/'fixture').write_text('OFFLINE')
            def extract(pdf_dir,assets,template,fingerprints):
                assets.mkdir();(assets/'registry.json').write_text('{}')
                return dict(page_text_identity_verified=True)
            def index(assets,target,encoder):
                target.mkdir();(target/'fixture').write_text('OFFLINE_INDEX')
            def reject(*args,**kwargs):raise ValueError('OFFLINE_FINAL_IDENTITY_REJECTED')
            fake_corpus=SimpleNamespace(build_index=index,Corpus=lambda *a,**k:None)
            argv=['build_resources.py','--pdf-dir',str(pdfs),'--models-dir',str(models),'--output',str(t/'built'),'--model-url','https://model.invalid/v1/chat/completions']
            with patch('sys.argv',argv),patch.object(build_resources,'extract_sources',side_effect=extract),patch.object(build_resources,'verify_prepared_models',return_value={}),patch.dict('sys.modules',{'provoke.evidence.corpus':fake_corpus,'provoke.runtime.snapshot':SimpleNamespace(snapshot=reject)}),redirect_stderr(io.StringIO()):
                self.assertEqual(build_resources.main(),2)
            self.assertFalse((t/'built/config.local.json').exists())


class ModelPreparation(unittest.TestCase):
    def test_modified_pooling_missing_file_or_unknown_model_input_cannot_become_baseline(self):
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);encoder=t/'encoder';reranker=t/'reranker'
            (encoder/'1_Pooling').mkdir(parents=True);reranker.mkdir()
            pool=encoder/'1_Pooling/config.json';pool.write_text('{"pooling_mode":"mean"}')
            identity=reranker/'provoke_model.json';identity.write_text('{}')
            reference=dict(assets={'encoder_path':dict(files={'1_Pooling/config.json':hashlib.sha256(pool.read_bytes()).hexdigest()}),
                'reranker_path':dict(files={'provoke_model.json':hashlib.sha256(identity.read_bytes()).hexdigest()})})
            build_resources.verify_prepared_models(t,reference)
            (encoder/'README.md').write_text('Local provenance; not model input')
            build_resources.verify_prepared_models(t,reference)
            pool.write_text('{"pooling_mode":"cls"}')
            with self.assertRaisesRegex(ValueError,'encoder'):build_resources.verify_prepared_models(t,reference)
            pool.write_text('{"pooling_mode":"mean"}')
            adapter=encoder/'adapter_config.json';adapter.write_text('{}')
            with self.assertRaisesRegex(ValueError,'encoder'):build_resources.verify_prepared_models(t,reference)
            adapter.unlink();pool.unlink()
            with self.assertRaisesRegex(ValueError,'encoder'):build_resources.verify_prepared_models(t,reference)

    def test_download_identity_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'model.bin';path.write_bytes(b'OFFLINE_BAD_WEIGHT')
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                prepare_models.verify_sha256(path,'0'*64)
            self.assertEqual(prepare_models.verify_sha256(path,hashlib.sha256(path.read_bytes()).hexdigest()),path)

    def test_download_only_creates_pinned_cache_without_loading_transformers(self):
        with tempfile.TemporaryDirectory() as t:
            def fetch(spec,name,cache):
                path=Path(cache)/spec['revision']/name;path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(b'OFFLINE_PUBLIC_DOWNLOAD');return path
            with patch.object(prepare_models,'fetch_file',side_effect=fetch) as called,patch.dict('sys.modules',{'transformers':None}):
                result=prepare_models.prepare(Path(t)/'cache',download_only=True)
            self.assertTrue((result/'MODEL_SOURCES.json').exists())
            self.assertEqual(called.call_count,12)

    def test_hub_request_is_pinned_anonymous_and_verified_before_cache_copy(self):
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);download=t/'download';download.write_bytes(b'PUB')
            spec=dict(repo='example/public-model',revision='a'*40,files={'model.bin':dict(bytes=3,sha256=hashlib.sha256(b'PUB').hexdigest())})
            calls=[]
            def hub(**kwargs):calls.append(kwargs);return str(download)
            with patch.dict('sys.modules',{'huggingface_hub':SimpleNamespace(hf_hub_download=hub)}),patch('urllib.request.urlopen',side_effect=AssertionError('Use the public Hub downloader, not an unchecked direct transfer')):
                result=prepare_models.fetch_file(spec,'model.bin',t/'cache')
                self.assertEqual(result.read_bytes(),b'PUB')
                self.assertIs(calls[0]['token'],False)
                self.assertEqual(calls[0]['revision'],'a'*40)
                self.assertEqual(calls[0]['endpoint'],'https://huggingface.co')
                wrong=copy.deepcopy(spec);wrong['files']['bad.bin']=dict(bytes=3,sha256='0'*64)
                with self.assertRaises(ValueError):prepare_models.fetch_file(wrong,'bad.bin',t/'cache')
                self.assertFalse((t/'cache'/('a'*40)/'bad.bin').exists())


class CountingContract(unittest.TestCase):
    def wire(self,bad=None):
        def request(url,body=None):
            if url.endswith('/health'):return dict(status='ok')
            if url.endswith('/props'):return dict(model_alias='unrelated-model'if bad=='identity'else 'qwen3.5-9b',build_info='b1-d5f6649')
            if url.endswith('/apply-template'):
                if bad=='template':return dict(prompt='MISSING_USER_AND_TOOLS')
                return dict(prompt=json.dumps(body,ensure_ascii=False))
            if url.endswith('/tokenize'):return dict(tokens=[True] if bad=='tokens' else [1,2,3])
            raise AssertionError(url)
        return request

    def test_counting_probe_requires_user_and_tool_preservation_and_integer_tokens(self):
        result=check_counting_service.probe('http://127.0.0.1:8091',request=self.wire())
        self.assertEqual(result['status'],'passed')
        self.assertEqual(result['generation_requests'],0)
        for failure in ('template','tokens','identity'):
            with self.assertRaises(ValueError):check_counting_service.probe('http://127.0.0.1:8091',request=self.wire(failure))

    def test_counting_probe_rejects_credential_bearing_or_non_http_url(self):
        for url in ('file:///private','http://key@127.0.0.1:8091','http://127.0.0.1:8091?key=secret'):
            with self.assertRaises(ValueError):check_counting_service.probe(url,request=self.wire())
