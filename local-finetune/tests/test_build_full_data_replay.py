"""Replay fixtures exercise file identity, truth provenance and pixel protection."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from build_full_data_replay import build
except ImportError:
    build = None
from evaluation_data import read_records


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.real, self.synthetic, self.frozen = [self.root / name for name in ('real','synthetic','frozen')]
        for p in (self.real,self.synthetic,self.frozen):
            (p/'images').mkdir(parents=True)
        self.records = {self.real:[], self.synthetic:[], self.frozen:[]}
        self.out, self.report = self.root/'out', self.root/'report'
        self.counter = 0

    def add(self, source, split='train', text='AB', pixels=None, view='full'):
        self.counter += 1
        if pixels is None:
            pixels=np.full((4,4,3),255,np.uint8); pixels[0,0]=[self.counter,10,10]
        image=f'images/{self.counter}.png'; cv2.imwrite(str(source/image),pixels)
        sha=hashlib.sha256((source/image).read_bytes()).hexdigest()
        row=dict(id=sha if source!=self.synthetic else f'pixel-id-{self.counter}', image=image,
                 split=split,text=text,colors=['black']*len(text),answer=text,target_color='all',
                 status='synthesized' if source==self.synthetic else 'reviewed',
                 truth_status='synthesized' if source==self.synthetic else 'reviewed',
                 label_source='generator' if source==self.synthetic else 'reviewer',
                 view=view,parent_id=f'parent-{self.counter}',provenance={'unchanged':'evidence'})
        self.records[source].append(row)
        return row,pixels

    def run_build(self):
        self.assertTrue(callable(build),'replay builder missing')
        for source in (self.real,self.synthetic):
            (source/'manifest.json').write_text(json.dumps(self.records[source]))
        # Frozen contains image/split only, no id or truth permitted/required.
        (self.frozen/'frozen-manifest.json').write_text(json.dumps([
            {'image':r['image'],'split':r['split']} for r in self.records[self.frozen]]))
        (self.frozen/'annotations-snapshot.jsonl').write_text('NEVER READ TEST TRUTH')
        result=build(self.real,self.synthetic,self.frozen,self.out,self.report)
        return result,json.loads((self.out/'manifest.json').read_text())

    def test_mixed_truth_source_and_original_validation_are_preserved(self):
        real,_=self.add(self.real)
        val,_=self.add(self.real,'val'); val['answer']=''; val['target_color']='blue'
        syn,_=self.add(self.synthetic)
        excluded,_=self.add(self.synthetic,'val'); (self.synthetic/excluded['image']).unlink()
        result,rows=self.run_build()
        self.assertEqual(len(rows),3)
        train=read_records(self.out,'synthetic','train'); self.assertEqual(len(train),2)
        synthetic=next(r for r in train if r['source_origin']['kind']=='synthetic')
        self.assertEqual((synthetic['status'],synthetic['truth_status']),('synthesized','synthesized'))
        self.assertEqual(synthetic['source_origin']['source_id'],syn['id'])
        for r in rows:
            origin=r['source_origin']; src=Path(origin['dataset'])/origin['source_image']
            self.assertEqual((self.out/r['image']).read_bytes(),src.read_bytes())
            self.assertEqual(r['id'],hashlib.sha256(src.read_bytes()).hexdigest())
        actual=read_records(self.out,'synthetic','val')[0]
        for k,v in val.items():
            if k!='image': self.assertEqual(actual[k],v)
        self.assertEqual((self.out/'test.txt').read_text(),'')
        self.assertTrue(all(r['split']!='test' and r['included'] for r in rows))

    def test_protects_val_and_frozen_test_pixels_without_test_labels(self):
        self.add(self.real)
        _,pixels=self.add(self.real,'val')
        self.add(self.synthetic,pixels=pixels)
        _,test_pixels=self.add(self.frozen,'test')
        self.add(self.synthetic,pixels=test_pixels)
        result,rows=self.run_build()
        self.assertEqual(len(rows),2)
        self.assertEqual(sum(r['reason']=='cross_split_pixels' for r in result['exclusions']),2)
        for r in result['exclusions']: self.assertTrue((self.out/r['image']).is_file())

    def test_conflicting_masks_and_synthetic_excluded_original_full_retained(self):
        original,pixels=self.add(self.real)
        self.add(self.real,text='XY',pixels=pixels,view='black')
        self.add(self.synthetic,text='ZZ',pixels=pixels)
        result,rows=self.run_build()
        self.assertEqual(len(rows),1); self.assertEqual(rows[0]['id'],original['id'])
        self.assertEqual(sum(r['reason']=='conflicting_train_pixels' for r in result['exclusions']),2)

    def test_same_text_train_pixels_deduplicate_real_first(self):
        original,pixels=self.add(self.real)
        self.add(self.synthetic,pixels=pixels)
        result,rows=self.run_build()
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['source_origin']['kind'],'real')
        self.assertEqual(result['exclusions'][0]['reason'],'duplicate_train_pixels')

    def test_refuses_existing_output(self):
        self.add(self.real); self.add(self.synthetic)
        self.run_build()
        marker=self.out/'sentinel'; marker.write_text('keep')
        with self.assertRaises(FileExistsError):
            build(self.real,self.synthetic,self.frozen,self.out,self.report)
        self.assertEqual(marker.read_text(),'keep')


if __name__=='__main__':unittest.main()
