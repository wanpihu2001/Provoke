"""Offline release paths, immutable inputs, dependency identity and blank review."""
import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import compare,run,single_turn,human_review,review_export

class Release(unittest.TestCase):
    def test_output_is_external_and_inputs_are_independent(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'src';root.mkdir();outputs=Path(t)/'outputs'
            cfg=dict(output_dir=str(outputs),models={'qwen37':dict(model='qwen3.7-flash-2026-07-15',extra_body=dict(enable_thinking=False))},comparison_model='qwen37',context_tokens=32768,token_budget_policy='usage_threshold')
            config=Path(t)/'cfg.json';config.write_text(json.dumps(cfg))
            cases=[dict(id='a',question='OFFLINE_Q',audience='doctor')]
            with patch.object(run,'ROOT',root):
                with self.assertRaises(ValueError):run.output_root(dict(output_dir=str(root/'runs')))
                cp,qp=single_turn.prepare('offline_one',config,cases,paired=True)
                self.assertTrue(cp.is_relative_to(outputs));self.assertFalse(list(root.iterdir()))
                self.assertEqual(json.loads(cp.read_text())['comparison_arms'],['base','agent'])
                with self.assertRaises(FileExistsError):single_turn.prepare('offline_one',config,cases)
                cp2,_=single_turn.prepare('offline_two',config,cases)
                self.assertNotEqual(cp,cp2)
                for invalid in ([dict(cases[0],history=[dict(role='assistant',content='old')])],cases*2):
                    with self.assertRaises(ValueError):single_turn.prepare('bad',config,invalid)

    def test_dependency_snapshot_needs_no_historical_run_tree_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'src';root.mkdir();assets=Path(t)/'assets';assets.mkdir()
            (assets/'file').write_text('OFFLINE_FROZEN_ASSET')
            digest=hashlib.sha256((assets/'file').read_bytes()).hexdigest()
            manifest=root/'dependencies.json';manifest.write_text(json.dumps(dict(assets=dict(assets_dir=dict(files={'file':digest})),versions={})))
            cfg=dict(dependency_manifest='dependencies.json',assets_dir=str(assets))
            snap=compare.snapshot(root,cfg)
            self.assertIsNone(snap['history_sha256']);self.assertEqual(snap['evidence']['assets_dir']['file_count'],1)
            (assets/'file').write_text('CHANGED')
            with self.assertRaises(ValueError):compare.snapshot(root,cfg)

    def test_three_arms_and_missing_answers_remain_blank(self):
        with tempfile.TemporaryDirectory() as t:
            cases=[dict(id='case',question='OFFLINE <question>',audience='doctor',reports=[dict(text='OFFLINE_REPORT_LA_48_MM')])]
            raw='OFFLINE正文；保留条件。'
            data=dict(comparison_arms=['base','starting','candidate'],versions={'base':'B','starting':'O','candidate':'N'},
                rows=[dict(case_id='case',base=dict(answer=raw),starting=dict(delivered_answer=raw))])
            frozen=copy.deepcopy(data);dataset,key=human_review.export_interactive(cases,data,t)
            self.assertEqual(data,frozen);self.assertEqual(len(dataset['cards']),3)
            self.assertEqual([m['label'] for m in dataset['metrics']],['准确性','完整性','实用性','安全性','清晰度','简洁性','同理心'])
            self.assertEqual({k['version'] for k in key.values()},{'B','O','N'})
            self.assertEqual(sum(c['availability']=='not_started' for c in dataset['cards']),1)
            page=(Path(t)/'review/scores.html').read_text()
            self.assertIn('OFFLINE_REPORT_LA_48_MM',page)
            self.assertTrue(all(c['reports']==cases[0]['reports']and c['audience']=='doctor'for c in dataset['cards']))
            self.assertNotIn('selected="',page)
            self.assertIn('未评分',page)
            self.assertEqual(len(list(Path(t).rglob('*.*'))),2)

    def test_independent_export_keeps_actual_arms_version_and_external_output(self):
        with tempfile.TemporaryDirectory()as t:
            t=Path(t);saved=t/'saved';saved.mkdir();out=t/'review'
            manifest=dict(cases=[dict(id='a',question='OFFLINE_Q')],comparison_arms=['agent'],config=dict(candidate='OFFLINE_FROZEN'))
            data=dict(rows=[dict(case_id='a',agent=dict(delivered_answer='OFFLINE_BODY'))])
            for name,value in [('manifest',manifest),('results',data)]:
                (saved/(name+'.json')).write_text(json.dumps(value))
            before={p.name:p.read_bytes()for p in saved.iterdir()}
            with patch('sys.argv',['review_export','--run',str(saved),'--output',str(out)]):review_export.main()
            identities=json.loads((out/'identity_mapping.json').read_text())
            self.assertEqual(len(identities),1)
            self.assertEqual({r['arm']for r in identities.values()},{'agent'})
            self.assertEqual({r['version']for r in identities.values()},{'OFFLINE_FROZEN'})
            self.assertEqual(before,{p.name:p.read_bytes()for p in saved.iterdir()})
            with self.assertRaises(ValueError):review_export.export_review(manifest['cases'],data,run.ROOT/'outputs')
            manifest['config'].pop('candidate');(saved/'manifest.json').write_text(json.dumps(manifest))
            fallback=t/'fallback'
            with patch('sys.argv',['review_export','--run',str(saved),'--output',str(fallback)]):review_export.main()
            self.assertEqual({r['version']for r in json.loads((fallback/'identity_mapping.json').read_text()).values()},{'fixed-release'})

if __name__=='__main__':unittest.main()
