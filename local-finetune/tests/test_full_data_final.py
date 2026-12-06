import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


class FinalEvaluationTests(unittest.TestCase):
    def api(self):
        try:
            import full_data_final
        except ImportError:
            self.fail('Locked full-data final evaluation is missing')
        return full_data_final

    def test_cache_contract_binds_mask_prompt_data_and_inference_sources(self):
        api=self.api()
        if not hasattr(api,'cache_source_hashes'):
            self.fail('Cache source closure must bind mask/prompt/data preprocessing')
        sources=api.cache_source_hashes()
        self.assertTrue({'full_data_evaluate.py','mps_ocr.py','model_probability_adapter.py',
                         'colors.py','tax_captcha.py','evaluation_data.py'}<=sources.keys())
        self.assertIn('full_data_evaluate.py',api.runtime_source_hashes())

    def fixture(self,root,api):
        scripts=root/'scripts';scripts.mkdir()
        for name in api.RUNTIME_SOURCES:(scripts/name).write_text('source fixture')
        data=root/'data';data.mkdir()
        (data/'one.png').write_bytes(b'image')
        (data/'frozen-manifest.json').write_text(json.dumps([dict(id='one',image='one.png',split='test')]))
        (data/'annotations-snapshot.jsonl').write_text('human history')
        policy=root/'policy.json';policy.write_text('{}')
        model=root/'model';model.mkdir()
        for name in ('config.json','preprocessor_config.json','model.safetensors'):(model/name).write_text('{}')
        checkpoint=root/'one.pt';checkpoint.write_bytes(b'checkpoint')
        Path(str(checkpoint)+'.sha256').write_text(hashlib.sha256(b'checkpoint').hexdigest()+'  one.pt\n')
        pipeline=root/'pipeline.json';pipeline.write_text('{}')
        cache=root/'cache.json';cache.write_text('{}')
        metrics=root/'metrics.json';metrics.write_text('{}')
        (root/'predictions.json').write_text('[]')
        return dict(data=str(data),selection_policy=str(policy),selected_variant='winner',
            variants=[dict(id='winner',model=str(model),checkpoint=str(checkpoint),
                pipeline_config=str(pipeline),validation_cache=str(cache),validation_metrics=str(metrics))])

    def test_all_runtime_resources_are_locked_and_mutations_fail(self):
        api=self.api()
        from experiment_lock import seal_lock,load_lock
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);payload=self.fixture(root,api);payload['purpose']=api.PURPOSE
            required=api.required_inputs(payload,source_root=root/'scripts')
            payload['input_files']=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(required)]
            api.validate_final_inputs(payload,source_root=root/'scripts')
            for missing in (root/'data/one.png',root/'scripts/model_probability_adapter.py',root/'pipeline.json',root/'model/model.safetensors'):
                changed={**payload,'input_files':[r for r in payload['input_files'] if Path(r['path']).resolve()!=missing.resolve()]}
                with self.subTest(missing=missing),self.assertRaisesRegex(ValueError,'unlocked'):
                    api.validate_final_inputs(changed,source_root=root/'scripts')
            lock=root/'lock.json';seal_lock(lock,payload);load_lock(lock)
            (root/'pipeline.json').write_text('changed')
            with self.assertRaisesRegex(ValueError,'input changed'):load_lock(lock)

    def test_final_metrics_include_every_test_and_report_exposure_separately(self):
        api=self.api()
        rows=[dict(id=i,text='A中',truth_answer='A',target_mode='red') for i in ('h','n1','n2')]
        predictions=[dict(id='h',full_text='A中',answer='A',status='suggested'),
                     dict(id='n1',full_text='A中',answer='A',status='suggested'),
                     dict(id='n2',full_text='',answer='',status='error')]
        policy=dict(historically_exposed_test_ids=['h'],newly_held_out_test_ids=['n1','n2'])
        result=api.final_metrics(rows,predictions,policy)
        self.assertEqual(result['all_test']['n'],3)
        self.assertEqual(result['all_test']['accepted_exact'],2)
        self.assertEqual(result['historically_exposed']['n'],1)
        self.assertEqual(result['newly_held_out']['n'],2)
        self.assertEqual(result['newly_held_out']['accepted_exact'],1)
        self.assertLess(result['all_test']['accepted_accuracy_wilson95'][0],2/3)
        for bad in (dict(policy,newly_held_out_test_ids=['n1']),
                    dict(policy,newly_held_out_test_ids=['h','n1','n2'])):
            with self.assertRaises(ValueError):api.final_metrics(rows,predictions,bad)

    def test_data_path_cannot_escape_frozen_export(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);payload=self.fixture(root,api)
            (root/'data/frozen-manifest.json').write_text(json.dumps([dict(image='../secret.png')]))
            with self.assertRaisesRegex(ValueError,'escapes'):api.required_inputs(payload,source_root=root/'scripts')

    def selection_fixture(self,root,api):
        from full_data_predict import characters_digest
        from full_data_eval_core import canonical_record,score_business
        from model_probability_adapter import PROBABILITY_POLICY
        payload=self.fixture(root,api);variant=payload['variants'][0];data=root/'data'
        records=[dict(id=s,image='one.png',split=s) for s in ('train','val','test')]
        labels=[dict(id=s,status='reviewed',text='A',colors=['black'],target_color='all',answer='A') for s in ('train','val','test')]
        (data/'frozen-manifest.json').write_text(json.dumps(records))
        (data/'annotations-snapshot.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in labels))
        chars=['blank','A'];(root/'model/preprocessor_config.json').write_text(json.dumps(dict(character_list=chars)))
        pipeline=dict(schema='full-data-pipeline-v1',characters_sha256=characters_digest(chars),
            decoder=dict(method='greedy',beam_width=8,top_k=16),
            color=dict(localization=dict(offset=0,radius=6,fraction=.3,saturation=150),
                thresholds={c:2 for c in ('black','red','blue','yellow')}))
        (root/'pipeline.json').write_text(json.dumps(pipeline))
        rows=[dict(r,**{k:v for k,v in l.items() if k!='id'}) for r,l in zip(records,labels) if r['split']!='test']
        cache=dict(schema='full-data-inference-cache-v1',records=[dict(row=r) for r in rows],
            checkpoint_sha256=hashlib.sha256((root/'one.pt').read_bytes()).hexdigest(),characters=chars,
            model=str(root/'model'),source_data=str(data),probability_policy=PROBABILITY_POLICY,
            preprocessing=dict(height=48,padded_width=320,channel_order='bgr'),
            annotations_sha256=hashlib.sha256((data/'annotations-snapshot.jsonl').read_bytes()).hexdigest(),
            frozen_manifest_sha256=hashlib.sha256((data/'frozen-manifest.json').read_bytes()).hexdigest())
        source_root=Path(api.__file__).resolve().parent
        cache['inference_sources_sha256']=api.cache_source_hashes()
        cache['model_files_sha256']={p.name:api.digest(p) for p in (root/'model').iterdir()}
        (root/'cache.json').write_text(json.dumps(cache))
        preds=[dict(id=r['id'],split=r['split'],full_text='A',answer='A',status='suggested') for r in rows]
        (root/'predictions.json').write_text(json.dumps(preds))
        metrics=dict(test_evaluated=False,all_rows_included=True,override_sha256=None,
            runtime_sources_sha256=api.runtime_source_hashes(),
            cache_manifest_sha256=hashlib.sha256((root/'cache.json').read_bytes()).hexdigest(),
            config=pipeline['color'],method='greedy',beam_width=8,top_k=16,
            **{s:score_business([canonical_record(r) for r in rows if r['split']==s],
                               [p for p in preds if p['split']==s]) for s in ('train','val')})
        (root/'metrics.json').write_text(json.dumps(metrics))
        return variant,data,cache,metrics

    def test_selection_requires_full_frozen_development_rows_and_current_runtime_contract(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);variant,data,cache,metrics=self.selection_fixture(root,api)
            api.validate_selection(variant,data)
            for patch in (dict(records=cache['records'][:1]),dict(probability_policy=None),
                          dict(preprocessing=dict(height=48,padded_width=320,channel_order='rgb')),
                          dict(annotations_sha256='stale'),dict(frozen_manifest_sha256='stale')):
                changed=dict(cache,**patch);(root/'cache.json').write_text(json.dumps(changed))
                # Even a report with a fresh checksum cannot bless incomplete/stale inputs.
                report=dict(metrics,cache_manifest_sha256=hashlib.sha256((root/'cache.json').read_bytes()).hexdigest())
                (root/'metrics.json').write_text(json.dumps(report))
                with self.subTest(patch=patch),self.assertRaises(ValueError):api.validate_selection(variant,data)
            (root/'cache.json').write_text(json.dumps(cache));(root/'metrics.json').write_text(json.dumps(metrics))
            predictions=json.loads((root/'predictions.json').read_text())
            (root/'predictions.json').write_text(json.dumps(predictions[:1]))
            with self.assertRaises(ValueError):api.validate_selection(variant,data)


if __name__=='__main__':unittest.main()
