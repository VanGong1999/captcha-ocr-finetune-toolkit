"""Behavior checks for public projections and immutable dataset packaging."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import stage_public_captcha_datasets as stage
except ImportError:
    stage = None

class Availability(unittest.TestCase):
    def test_public_dataset_stager_exists(self):
        self.assertIsNotNone(stage, 'public dataset staging implementation is missing')

@unittest.skipIf(stage is None, 'implementation not yet present')
class PublicDatasetBehavior(unittest.TestCase):
    def image(self, path, color):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (8, 4), color).save(path)

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False))

    def test_projection_drops_nested_provenance_and_queries_but_keeps_character_truth(self):
        # Copying arbitrary source dictionaries would leak both markers.
        row = {'id':'sample-1','image':'/private/source.png','text':'Ab中','colors':['black','red','blue'],
               'target_color':'all','answer':'Ab中','requested_modes':['all'],'split':'test','status':'reviewed',
               'source_prompt':'请输入验证码文字','label_source':'model_assisted_human','reviewed_at':'2026-12-06T01:02:03Z',
               'proposal_provenance':{'token':'DO_NOT_PUBLISH','path':'/path/to/user/model.pt'},
               'source_url':'https://inv-veri.chinatax.gov.cn/captcha?invoice=PRIVATE_VALUE'}
        out=stage.public_record(row, version='version-1', domain='real-captcha')
        self.assertEqual(out['text'], 'Ab中')
        self.assertEqual(out['colors'], ['black','red','blue'])
        self.assertEqual(out['requested_modes'], ['all'])
        self.assertEqual(out['source_domain'], 'real-captcha')
        self.assertEqual(out['label_source'], 'model_assisted_human')
        self.assertFalse(any(x in json.dumps(out) for x in ['DO_NOT_PUBLISH','PRIVATE_VALUE','/private/','/Users/','source_url','proposal_provenance']))

    def test_projection_never_turns_unknown_mode_into_black_or_claims_unreadable_truth(self):
        row={'id':'bad','text':'draft','colors':['',None],'answer':'draft','status':'unreadable','target_color':'unsupported'}
        out=stage.public_record(row, version='v1', domain='real-captcha')
        self.assertIsNone(out['text']); self.assertIsNone(out['answer'])
        self.assertEqual(out['colors'], [])
        self.assertEqual(out['target_mode'], 'unknown')

    def test_rejects_private_values_even_when_in_a_whitelisted_field(self):
        for key,value in [('text','/path/to/user/secret'),('text','/tmp/raw.json'),('id','../../escape'),('source_prompt','Bearer SECRET_VALUE'),('source_prompt','https://example.invalid/captcha?sid=PRIVATE_VALUE')]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                stage.public_record({'id':'ok','status':'reviewed',key:value},version='v1',domain='real-captcha')

    def test_image_reference_cannot_escape_source_root(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'source';root.mkdir()
            with self.assertRaises(ValueError):stage.image_source(root, '../private.png')
            with self.assertRaises(ValueError):stage.image_source(root, '/private/image.png')

    def test_archive_keeps_split_history_and_repeated_sampling_without_copying_private_sidecars(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);src=base/'source';out=base/'public'
            self.image(src/'images/a.png','red')
            rows=[{'id':'a','image':'images/a.png','text':'A','colors':['red'],'target_color':'red','answer':'A','split':'train','status':'reviewed'},
                  {'id':'a','image':'images/a.png','text':'A','colors':['red'],'target_color':'red','answer':'A','split':'train','status':'reviewed'}]
            self.write(src/'manifest.json',rows)
            (src/'annotations.jsonl').write_text('\n'.join(json.dumps(x) for x in [dict(rows[0],text='B',answer='B'), rows[0]])+'\n')
            self.write(src/'private-http.json',{'token':'PRIVATE_TOKEN'})
            store=stage.ImageStore(out)
            report=stage.stage_version({'id':'history-v1','source':str(src),'role':'derived-training-views-or-replay'},store)
            public_rows=stage.read_jsonl(out/'archive/versions/history-v1/metadata.jsonl')
            events=stage.read_jsonl(out/'archive/versions/history-v1/review-history.jsonl')
            self.assertEqual(len(public_rows),2)
            self.assertEqual([x['text'] for x in events],['B','A'])
            self.assertEqual(report['unique_image_blobs'],1)
            self.assertEqual(public_rows[0]['split'],'train')
            self.assertEqual(public_rows[0]['file_name'],public_rows[1]['file_name'])
            self.assertFalse(list(out.rglob('private-http.json')))
            self.assertEqual(len(list((out/'archive/images').rglob('*.png'))),1)

    def test_current_imagefolder_preserves_unreadables_and_original_split_without_cross_split_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);src=b/'reviewed';other=b/'original';out=b/'public'
            self.image(src/'images/a.png','red');self.image(src/'images/b.png','blue');self.image(other/'images/c.png','green')
            rows=[{'id':'a','image':'images/a.png','text':'A','colors':['red'],'target_color':'all','answer':'A','split':'train','status':'reviewed'},
                  {'id':'b','image':'images/b.png','text':'B','colors':['blue'],'target_color':'blue','answer':'B','split':'test','status':'reviewed'}]
            self.write(src/'manifest.json',rows)
            self.write(other/'manifest.json',[{'id':'c','image':'images/c.png','split':'test','status':'pending'}])
            (other/'annotations.jsonl').write_text(json.dumps({'id':'c','status':'unreadable','text':'draft','proposal_provenance':{'cookie':'PRIVATE'}})+'\n')
            store=stage.ImageStore(out)
            report=stage.stage_current(src,store,unreadable_sources=[(other,other)],expected_counts={'train':1,'test':1})
            self.assertEqual(report['reviewed'],2);self.assertEqual(report['unreadable'],1)
            train=stage.read_jsonl(out/'data/train/metadata.jsonl')
            unreadable=stage.read_jsonl(out/'unreadable/metadata.jsonl')
            self.assertEqual(train[0]['text'],'A')
            self.assertTrue((out/'data/train'/train[0]['file_name']).is_file())
            self.assertEqual(unreadable[0]['source_original_split'],'test')
            self.assertIsNone(unreadable[0]['text'])
            self.assertNotIn('PRIVATE',json.dumps(unreadable))
            result=stage.verify_package(out, expected_current={'train':1,'test':1},expected_unreadable=1)
            self.assertTrue(result['verified'])
            # Content tampering must be caught by the image hash validation.
            p=out/'data/train'/train[0]['file_name'];p.unlink();p.write_bytes(b'broken')
            with self.assertRaises(ValueError):stage.verify_package(out,expected_current={'train':1,'test':1},expected_unreadable=1)

    def test_current_rejects_identical_image_in_two_splits(self):
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);src=b/'source';self.image(src/'images/a.png','red')
            row={'id':'a','image':'images/a.png','text':'A','colors':['red'],'status':'reviewed','split':'train'}
            self.write(src/'manifest.json',[row,dict(row,id='b',split='test')])
            with self.assertRaises(ValueError):stage.stage_current(src,stage.ImageStore(b/'out'),expected_counts={'train':1,'test':1})

    def test_metadata_only_csv_keeps_labels_without_claiming_images_or_real_review(self):
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);src=b/'source';src.mkdir()
            (src/'labels.csv').write_text('filename,label\na.png,甲乙\nb.png,丙丁\n')
            result=stage.stage_version({'id':'remiai3-chinese-metadata-only-v1','source':str(src),'role':'metadata-only'},stage.ImageStore(b/'out'))
            rows=stage.read_jsonl(b/'out/archive/versions/remiai3-chinese-metadata-only-v1/metadata.jsonl')
            self.assertEqual([r['text'] for r in rows],['甲乙','丙丁'])
            self.assertTrue(all(r['file_name'] is None for r in rows))
            self.assertTrue(all(r['status']=='external_labels_without_images' for r in rows))
            self.assertEqual(result['unique_image_blobs'],0)

    def test_all_draft_stages_are_projected_and_retained(self):
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);src=b/'source';src.mkdir()
            for name,text in [('proposals.jsonl','A'),('activated-proposals.jsonl','B'),('previous-active-proposals.jsonl','C')]:
                (src/name).write_text(json.dumps({'id':'a','text':text,'colors':['red'],'secret':'PRIVATE_VALUE'})+'\n')
            stage.stage_version({'id':'draft-history','source':str(src)},stage.ImageStore(b/'out'))
            rows=[]
            for p in (b/'out/archive/versions/draft-history').glob('model-drafts*.jsonl'):rows.extend(stage.read_jsonl(p))
            self.assertEqual(sorted(r['text'] for r in rows),['A','B','C'])
            self.assertNotIn('PRIVATE_VALUE',json.dumps(rows))

    def test_legacy_numeric_labels_are_decoded_and_tables_are_kept_with_arrays(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);src=b/'legacy/datasets/test';src.mkdir(parents=True)
            (src.parent.parent/'string.txt').write_text('A中')
            (src.parent.parent/'color.txt').write_text('rybe')
            np.save(src/'inputs.npy',np.array([[[[-1.,-1.,-1.],[1.,1.,1.]]]]))
            np.save(src/'labels_str.npy',np.array([[0.,1.]]))
            np.save(src/'labels_color.npy',np.array([[3.,0.]]))
            result=stage.stage_legacy_arrays({'id':'legacy-fpyzm-test','source':str(src)},stage.ImageStore(b/'out'))
            rows=stage.read_jsonl(b/'out/archive/versions/legacy-fpyzm-test/metadata.jsonl')
            self.assertEqual(rows[0]['text'],'A中')
            self.assertEqual(rows[0]['colors'],['black','red'])
            image=Image.open(b/'out'/rows[0]['file_name'])
            self.assertEqual([image.getpixel((0,0)),image.getpixel((1,0))],[(0,0,0),(255,255,255)])
            self.assertTrue((b/'out/archive/legacy-tables/string.txt').is_file())
            self.assertEqual((b/'out/archive/legacy-tables/string.txt').read_text(),'A中')
            self.assertEqual(result['rows'],1)

    def test_incomplete_legacy_record_refuses_non_numeric_foreign_payload(self):
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);source=b/'partial.npy';source.write_bytes(b'PRIVATE_HTTP_RESPONSE')
            with self.assertRaises(ValueError):
                stage.stage_legacy_arrays({'id':'legacy-fpyzm-train-partial','source':str(source)},stage.ImageStore(b/'out'))

    def test_unindexed_generated_images_are_preserved_as_excluded_without_inventing_labels(self):
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);src=b/'source'
            self.image(src/'images/a.png','red');self.image(src/'images/unindexed.png','blue')
            self.write(src/'manifest.json',[{'id':'a','image':'images/a.png','text':'A','colors':['red'],'status':'reviewed','split':'train'}])
            result=stage.stage_version({'id':'masked-history','source':str(src)},stage.ImageStore(b/'out'))
            self.assertEqual(result.get('unindexed_image_files'),1)
            rows=stage.read_jsonl(b/'out/archive/versions/masked-history/unindexed-images.jsonl')
            self.assertEqual(rows[0]['status'],'unindexed_image_archive_only')
            self.assertFalse(rows[0]['included']);self.assertIsNone(rows[0]['text'])
            self.assertTrue((b/'out'/rows[0]['file_name']).is_file())

    def test_legacy_black_question_is_all_with_raw_history_retained(self):
        row={'id':'legacy','status':'reviewed','text':'A中B','colors':['red','black','blue'],'target_color':'black','requested_colors':['black'],'answer':'A中B'}
        out=stage.public_record(row,version='v',domain='real-captcha')
        self.assertEqual(out['target_mode'],'all');self.assertEqual(out['requested_modes'],['all'])
        self.assertEqual(out['answer'],'A中B')
        self.assertEqual(out['raw_target_color'],'black');self.assertEqual(out['raw_requested_colors'],['black'])
        self.assertEqual(out['raw_answer'],'A中B')
        row['requested_colors']=['black','all']
        out=stage.public_record(row,version='v',domain='real-captcha')
        self.assertEqual(out['requested_modes'],['all'])
        self.assertEqual(out['raw_requested_colors'],['black','all'])

    def test_explicit_black_is_literal_and_answer_is_derived_including_empty(self):
        row={'id':'literal','status':'reviewed','text':'ABC','colors':['red','black','blue'],'requested_modes':['black'],'requested_colors':['black'],'target_color':'black','answer':'ABC'}
        out=stage.public_record(row,version='v',domain='real-captcha')
        self.assertEqual(out['target_mode'],'black');self.assertEqual(out['answer'],'B')
        self.assertEqual(out['raw_answer'],'ABC')
        row.update(text='AC',colors=['red','blue'],answer='AC')
        out=stage.public_record(row,version='v',domain='real-captcha')
        self.assertEqual(out['answer'],'')

    def test_actual_prompt_wins_and_unknown_prompt_never_falls_back(self):
        row={'id':'prompt','status':'reviewed','text':'ABC','colors':['red','black','blue'],'requested_modes':['black'],'target_color':'black','answer':'B','source_prompt':'请输入红色文字'}
        out=stage.public_record(row,version='v',domain='real-captcha')
        self.assertEqual(out['target_mode'],'red');self.assertEqual(out['requested_modes'],['red']);self.assertEqual(out['answer'],'A')
        row['source_prompt']='未知的新题目'
        out=stage.public_record(row,version='v',domain='real-captcha')
        self.assertEqual(out['target_mode'],'unknown');self.assertIsNone(out['answer'])

    def test_red_legacy_and_history_context_keep_raw_values_separate(self):
        row={'id':'history','status':'reviewed','text':'ABC','colors':['red','black','blue'],'target_color':'black','answer':'B'}
        out=stage.public_record(row,version='v',domain='real-captcha',question_context={'requested_colors':['red']})
        self.assertEqual(out['target_mode'],'red');self.assertEqual(out['answer'],'A')
        self.assertEqual(out['raw_target_color'],'black');self.assertEqual(out['raw_requested_colors'],[]);self.assertEqual(out['raw_answer'],'B')
