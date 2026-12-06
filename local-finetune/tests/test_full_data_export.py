"""No Torch/model/GPU required: exercise the exported runtime's real CPU decoder."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
ROOT=Path(__file__).resolve().parents[1]
try:
    import full_data_export as export
except ImportError:
    export=None


class FullDataExportTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(export,'full-data independent exporter missing')
        return export

    def test_runtime_relocated_outside_checkout_executes_all_and_literal_black_without_torch(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); hashes=api.copy_runtime(ROOT/'scripts',root/'bundle/scripts')
            from full_data_final import RUNTIME_SOURCES
            self.assertEqual(set(hashes),set(RUNTIME_SOURCES))
            for name,value in hashes.items():
                self.assertEqual(value,api.digest(ROOT/'scripts'/name))
                self.assertEqual(value,api.digest(root/'bundle/scripts'/name))
            probe=root/'bundle/scripts/probe.py'
            probe.write_text('''import json,sys
import numpy as np
from full_data_predict import predict_from_probabilities,characters_digest
chars=['blank','A','中']
config=dict(schema='full-data-pipeline-v1',characters_sha256=characters_digest(chars),decoder=dict(method='greedy',beam_width=8,top_k=16),color=dict(localization=dict(offset=0,radius=6,fraction=.3,saturation=150),thresholds={c:2 for c in ['black','red','blue','yellow']}))
image=np.full((50,120,3),255,np.uint8)
image[10:35,16:24]=(0,0,255);image[10:35,76:84]=(0,0,0)
full=np.array([[.1,.9,0],[.9,.1,0],[.1,0,.9],[.9,0,.1]])
mask=np.array([[1,0,0],[1,0,0],[.1,0,.9],[.9,0,.1]])
a=predict_from_probabilities(image,full,None,chars,'all',config,resized_widths=[120],padded_width=120)
b=predict_from_probabilities(image,full,mask,chars,'black',config,resized_widths=[120,120],padded_width=120)
assert 'torch' not in sys.modules
print(json.dumps({'all':a['answer'],'black':b['answer'],'colors':a['full_colors']}))
''')
            outside=root/'independent-cwd';outside.mkdir();env=dict(os.environ);env.pop('PYTHONPATH',None)
            result=subprocess.run([sys.executable,str(probe)],cwd=outside,env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout),{'all':'A中','black':'中','colors':['red','black']})

    def test_missing_runtime_source_fails_before_destination_or_certification(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir();dest=root/'bundle/scripts'
            with self.assertRaisesRegex(ValueError,'Missing runtime'):
                api.copy_runtime(source,dest)
            self.assertFalse(dest.exists());self.assertFalse((root/'bundle/verification.json').exists())

    def test_existing_output_is_never_overwritten(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'bundle';api.reserve_output(out)
            sentinel=out/'sentinel';sentinel.write_bytes(b'keep')
            with self.assertRaises(FileExistsError):api.reserve_output(out)
            with self.assertRaises(FileExistsError):api.copy_runtime(ROOT/'scripts',out)
            self.assertEqual(sentinel.read_bytes(),b'keep')

    def test_lock_wrong_purpose_or_unselected_variant_rejected_by_existing_contract(self):
        api=self.api()
        from experiment_lock import seal_lock
        with tempfile.TemporaryDirectory() as tmp:
            for index,payload in enumerate([
                dict(purpose='development',variants=[dict(id='x')],selected_variant='x',input_files=[]),
                dict(purpose='full-data-final-test',variants=[dict(id='x'),dict(id='y')],selected_variant='x',input_files=[]),
            ]):
                path=Path(tmp)/f'fixture-{index}.json';seal_lock(path,payload)
                with self.assertRaises(ValueError):api.load_selected_lock(path)

    def test_verified_resource_copy_rejects_existing_destination(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source';source.write_bytes(b'pipeline-and-sidecar')
            dest=Path(tmp)/'copy';api.copy_resource(source,dest)
            self.assertEqual(source.read_bytes(),dest.read_bytes())
            with self.assertRaises(FileExistsError):api.copy_resource(source,dest)

    def test_certification_manifest_matches_final_verification_bytes(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'config.json').write_text('{}')
            api.certify_bundle(root,dict(verified=True,validation_images=111))
            records=json.loads((root/'manifest.json').read_text())
            self.assertIn('verification.json',[r['path'] for r in records])
            for row in records:self.assertEqual(row['sha256'],api.digest(root/row['path']))
            self.assertTrue(json.loads((root/'verification.json').read_text())['verified'])

    def test_prediction_evidence_requires_all_five_fields_and_exact_val_ids(self):
        api=self.api()
        row=dict(id='one',split='val',full_text='A',full_colors=['black'],answer='A',status='suggested',selected_view='original')
        expected=api.validation_predictions([row],['one'])
        self.assertEqual(expected['one']['answer'],'A')
        for field in ('full_text','full_colors','answer','status','selected_view'):
            broken=dict(row);del broken[field]
            with self.assertRaises(ValueError):api.validation_predictions([broken],['one'])
        with self.assertRaises(ValueError):api.validation_predictions([row,row],['one'])
        with self.assertRaises(ValueError):api.validation_predictions([row],['other'])

    def test_export_validation_boundary_uses_frozen_ids_for_old_and_expanded_sets(self):
        api=self.api()
        for count in (111,594):
            ids=[f'val-{i}' for i in range(count)]
            rows=[dict(id=i,split='val',text='A',colors=['black'],requested_modes=['all']) for i in ids]
            cache=dict(records=[{'row':r} for r in rows])
            actual=api.validation_cache_rows(cache,ids)
            self.assertEqual([r['id'] for r in actual],ids)
            self.assertTrue(all(r['truth_answer']=='A' for r in actual))
            changed=ids[:-1]+['same-count-wrong-image']
            with self.assertRaisesRegex(ValueError,'frozen VAL'):
                api.validation_cache_rows(cache,changed)
            with self.assertRaisesRegex(ValueError,'frozen VAL'):
                api.validation_cache_rows(cache,ids+ids[-1:])
            with self.assertRaisesRegex(ValueError,'frozen VAL'):
                api.validation_cache_rows(dict(records=cache['records']+[cache['records'][0]]),ids)
        with self.assertRaisesRegex(ValueError,'frozen VAL'):
            api.validation_cache_rows(dict(records=[]),[])


if __name__=='__main__':unittest.main()
