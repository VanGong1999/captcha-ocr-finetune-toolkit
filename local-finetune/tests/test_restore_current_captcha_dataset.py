import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from restore_current_captcha_dataset import restore_records


def sample(split='train', color='red'):
    stream=io.BytesIO();Image.new('RGB',(12,7),color).save(stream,format='PNG')
    raw=stream.getvalue();ident=hashlib.sha256(raw).hexdigest()
    return dict(id=ident,image_sha256=ident,image={'bytes':raw,'path':'../../untrusted.png'},
                split=split,text='AB',colors=['red','black'],answer='A',target_mode='red',
                requested_modes=['red'],status='reviewed',included=True,label_source='model_assisted_human')

class RestoreCurrentTests(unittest.TestCase):
    def test_preserves_frozen_roles_and_roundtrips_native_reader(self):
        from evaluation_data import read_records
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'data'; rows=[sample(),sample('val','blue'),sample('test','yellow')]
            result=restore_records(rows,out)
            self.assertEqual(result['counts'],{'train':1,'val':1,'test':1})
            for split in result['counts']:
                r=read_records(out,'reviewed',split)[0]
                self.assertEqual(r['requested_modes'],['red'])
                self.assertEqual(r['answer'],'A')
                self.assertEqual(hashlib.sha256((out/r['image']).read_bytes()).hexdigest(),r['id'])
            self.assertFalse((Path(temp)/'untrusted.png').exists())
            self.assertTrue((out/'test.txt').is_file())
            with self.assertRaises(FileExistsError):restore_records(rows,out)

    def test_rejects_corrupt_hash_conflict_or_truth_before_output(self):
        base=sample()
        mutations=[dict(base,image_sha256='0'*64),dict(base,answer='AB'),
                   dict(base,colors=['red']),dict(base,requested_modes=['all']),
                   dict(base,split='validation'),dict(base,status='suggested'),
                   dict(base,included=False),dict(base,source_prompt='请输入验证码图片中蓝色文字'),
                   dict(base,source_prompt='unrecognized question'),dict(base,image={'bytes':b'not png','path':'image.png'})]
        for row in mutations:
            with self.subTest(row_keys=list(row)),tempfile.TemporaryDirectory() as temp:
                out=Path(temp)/'data'
                with self.assertRaises(ValueError):restore_records([row],out)
                self.assertFalse(out.exists())
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'data'
            with self.assertRaises(ValueError):restore_records([base,dict(base,split='test')],out)
            self.assertFalse(out.exists())

if __name__=='__main__':unittest.main()
