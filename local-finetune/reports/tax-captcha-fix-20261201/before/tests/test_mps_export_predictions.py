"""CPU-only export identity tests; never load a model or allocate a GPU."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mps_export_predictions import validate_export_identity, check_training_prediction_cache
from mps_resume import actual_data_identity
from identity import dataset_identity

class ExportIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.data=Path(self.temp.name);(self.data/'images').mkdir()
        self.characters=['blank','A','B','中'];self.config={'data_kind':'reviewed','checkpoint_schema':2}
        def row(name,split,text,color):
            return dict(id=name,image='images/'+name+'.png',split=split,text=text,colors=[color],target_color=color,answer=text,status='reviewed')
        self.records={'train':[row('a','train','A','red'),row('b','train','中','black')],'val':[row('c','val','B','blue')]}
        for i,name in enumerate(['a','b','c']):
            image=np.full((12,30,3),245,np.uint8);image[2:8,3+i:9+i]=[0,0,30+i];cv2.imwrite(str(self.data/'images'/f'{name}.png'),image)
        self.dictionary=self.data/'dictionary.txt';self.dictionary.write_text('A\nB\n中\n')
        for split,rows in self.records.items():
            (self.data/f'{split}.txt').write_text(''.join(r['image']+'\t'+r['text']+'\n' for r in rows))
        self.state=dict(schema=2,dataset_identity=actual_data_identity(self.data,self.records,self.characters),
                        contract={'characters':self.characters,'training':{'data_kind':'reviewed'}},config={'data_kind':'reviewed'})

    def check(self,state=None,records=None,characters=None,config=None):
        return validate_export_identity(self.state if state is None else state,
                                        self.config if config is None else config,self.data,
                                        self.records if records is None else records,
                                        self.characters if characters is None else characters,self.dictionary)

    def test_v2_contract_characters_and_actual_record_identity_without_top_level_characters(self):
        result=self.check()
        self.assertEqual(result['checkpoint_schema'],2)
        self.assertEqual(result['dataset_identity'],self.state['dataset_identity'])
        self.assertIsNone(result['identity_limitation'])
        self.assertNotIn('characters',self.state)

    def test_changed_actual_labels_rejected_even_when_old_lists_are_identical(self):
        before=dataset_identity(self.data,self.dictionary)
        for field,value in [('text','B'),('colors',['blue']),('target_color','black'),('answer',''),('reviewed_at','changed')]:
            with self.subTest(field=field):
                rows=deepcopy(self.records);rows['train'][0][field]=value
                self.assertEqual(before,dataset_identity(self.data,self.dictionary))
                with self.assertRaisesRegex(ValueError,'Actual records/pixels/characters identity mismatch'):
                    self.check(records=rows)

    def test_record_order_and_pixels_and_vocabulary_changes_rejected(self):
        rows=deepcopy(self.records);rows['train'].reverse()
        with self.assertRaisesRegex(ValueError,'identity mismatch'):self.check(records=rows)
        with self.assertRaisesRegex(ValueError,'characters mismatch'):self.check(characters=['blank','B','A','中'])
        path=self.data/'images/a.png';image=cv2.imread(str(path));image[0,0]=[0,0,0];cv2.imwrite(str(path),image)
        with self.assertRaisesRegex(ValueError,'identity mismatch'):self.check()

    def test_synthetic_stages_and_generated_records_cannot_masquerade_as_reviewed(self):
        with self.assertRaisesRegex(ValueError,'Only reviewed real'):
            self.check(config={'data_kind':'synthetic','checkpoint_schema':2})
        for location in ['config','contract']:
            state=deepcopy(self.state)
            if location=='config':state['config']['data_kind']='synthetic'
            else:state['contract']['training']['data_kind']='synthetic'
            with self.assertRaisesRegex(ValueError,'synthetic'):self.check(state=state)
        for field,value in [('kind','synthetic'),('label_source','generator'),('status','synthesized')]:
            rows=deepcopy(self.records);rows['train'][0][field]=value
            with self.assertRaisesRegex(ValueError,'Only reviewed real'):self.check(records=rows)

    def test_split_leakage_and_test_rows_rejected(self):
        rows=deepcopy(self.records);rows['val'][0]['split']='test'
        with self.assertRaisesRegex(ValueError,'split mismatch'):self.check(records=rows)
        rows=deepcopy(self.records);rows['val'][0]['id']=rows['train'][0]['id']
        with self.assertRaisesRegex(ValueError,'split leakage'):self.check(records=rows)
        rows=deepcopy(self.records);rows['test']=[]
        with self.assertRaisesRegex(ValueError,'train and val records only'):self.check(records=rows)

    def test_legacy_contract_preserved_and_limitations_exposed(self):
        legacy=dict(characters=self.characters,dataset_identity=dataset_identity(self.data,self.dictionary))
        result=self.check(state=legacy,config={})
        self.assertEqual(result['checkpoint_schema'],1)
        self.assertIn('colors/answers/status/order are not bound',result['identity_limitation'])
        rows=deepcopy(self.records);rows['train'][0]['answer']=''
        changed=self.check(state=legacy,config={},records=rows)
        self.assertEqual(changed['dataset_identity'],result['dataset_identity'])
        self.assertNotEqual(changed['export_actual_records_identity'],result['export_actual_records_identity'])
        with self.assertRaisesRegex(ValueError,'Unsupported/inconsistent'):
            self.check(state=legacy,config=self.config)

    def test_epoch_zero_uses_baseline_paths_and_missing_target_cache_is_optional(self):
        full=[dict(id='c',split='val',text='B')]
        masked=[dict(id='c',split='val',text='')]
        (self.data/'baseline-validation.jsonl').write_text(json.dumps({'id':'c','prediction':'B'})+'\n')
        # A non-baseline filename is deliberately wrong and must not be used.
        (self.data/'epoch-000-validation.jsonl').write_text(json.dumps({'id':'c','prediction':'WRONG'})+'\n')
        result=check_training_prediction_cache(self.data,0,full,masked)
        self.assertTrue(result['full']['exact_text_match'])
        self.assertFalse(result['masked']['checked'])
        (self.data/'baseline-target-validation.jsonl').write_text(json.dumps({'id':'c','prediction':''})+'\n')
        self.assertTrue(check_training_prediction_cache(self.data,0,full,masked)['masked']['checked'])

    def test_retained_training_cache_mismatch_rejected_but_absence_is_not_a_model_error(self):
        full=[dict(id='c',split='val',text='B')]
        self.assertFalse(check_training_prediction_cache(self.data,3,full,full)['full']['checked'])
        (self.data/'epoch-003-validation.jsonl').write_text(json.dumps({'id':'c','prediction':'A'})+'\n')
        with self.assertRaisesRegex(ValueError,'validation text disagree'):
            check_training_prediction_cache(self.data,3,full,full)

if __name__=='__main__':unittest.main()
