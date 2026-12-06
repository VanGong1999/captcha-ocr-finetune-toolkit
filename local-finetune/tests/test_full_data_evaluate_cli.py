import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))


class FullDataEvaluationCLITests(unittest.TestCase):
    def fixture(self, root):
        from ctc_compact_cache import pack_ctc
        data=root/'data';cache=root/'cache';data.mkdir();cache.mkdir()
        image=np.full((50,120,3),255,np.uint8)
        image[10:35,16:24]=(0,0,255);image[10:35,76:84]=(0,0,0)
        full=np.array([[.1,.9,0],[.9,.1,0],[.1,0,.9],[.9,0,.1]])
        masked=np.array([[.1,.9,0],[.9,.1,0],[1,0,0],[1,0,0]])
        records=[]
        for name,split,color,answer in [('a','train','red','A'),('b','val','black','中')]:
            image[0,0]=(255 if name=='a' else 254,255,255)
            path=data/(name+'.png');cv2.imwrite(str(path),image)
            np.savez_compressed(cache/(name+'-full.npz'),**pack_ctc(full,[range(3)],top_k=16))
            mask=None
            if name=='a':
                np.savez_compressed(cache/(name+'-mask.npz'),**pack_ctc(masked,[range(3)],top_k=16))
                mask=dict(path=name+'-mask.npz',resized_width=120,mask_present=True)
            records.append(dict(row=dict(id=name,image=name+'.png',split=split,text='A中',colors=['red','black'],
                target_color=color,answer=answer,requested_colors=[color]),image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                original_width=120,full=dict(path=name+'-full.npz',resized_width=120),masked=mask))
        manifest=dict(schema='full-data-inference-cache-v1',source_data=str(data),characters=['blank','A','中'],
                      tax_allowed_indices=[0,1,2],top_k=16,padded_width=120,records=records)
        (cache/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False))
        return cache,manifest

    def run_cli(self, cache, output, *extra):
        return subprocess.run([sys.executable,str(ROOT/'scripts/full_data_evaluate.py'),'decode',
            '--cache',str(cache),'--out',str(output),'--method','greedy',*extra],capture_output=True,text=True,timeout=20)

    def test_cpu_cache_decode_scores_canonical_all_and_preserves_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache,_=self.fixture(root);before=(cache/'manifest.json').read_bytes()
            result=self.run_cli(cache,root/'evaluation')
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            metrics=json.loads((root/'evaluation/metrics.json').read_text())
            self.assertEqual(metrics['val']['n'],1)
            self.assertEqual(metrics['val']['accepted_exact'],1)
            self.assertEqual(metrics['val']['business_exact'],1)
            self.assertEqual(metrics['val']['by_mode']['all']['n'],1)
            self.assertFalse(metrics['test_evaluated'])
            self.assertEqual((cache/'manifest.json').read_bytes(),before)

    def test_development_cli_refuses_test_rows_and_unapproved_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache,manifest=self.fixture(root)
            overrides=root/'unapproved.json';overrides.write_text(json.dumps(dict(human_confirmed=False,proposals=[])))
            result=self.run_cli(cache,root/'unapproved-output','--overrides',str(overrides))
            self.assertNotEqual(result.returncode,0)
            self.assertIn('human',result.stderr.lower())
            manifest['records'][1]['row']['split']='test'
            (cache/'manifest.json').write_text(json.dumps(manifest))
            result=self.run_cli(cache,root/'test-output')
            self.assertNotEqual(result.returncode,0)
            self.assertIn('train/val',result.stderr)
            self.assertFalse((root/'test-output').exists())

    def test_decode_refuses_a_filter_not_retained_by_the_cache(self):
        from ctc_compact_cache import pack_ctc
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache,_=self.fixture(root)
            p=np.array([[.1,.9,0],[.9,.1,0],[.1,0,.9],[.9,0,.1]])
            np.savez_compressed(cache/'a-full.npz',**pack_ctc(p,[[0]],top_k=16))
            result=self.run_cli(cache,root/'invalid-filter-output')
            self.assertNotEqual(result.returncode,0)
            self.assertIn('cache filter',result.stderr.lower())


if __name__=='__main__':
    unittest.main()
