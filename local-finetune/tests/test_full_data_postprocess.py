from copy import deepcopy
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


class BusinessPostprocessingTests(unittest.TestCase):
    def setUp(self):
        self.image=np.full((50,120,3),255,np.uint8)
        self.image[10:35,16:24]=(0,0,255);self.image[10:35,76:84]=(0,0,0)
        self.full=dict(text='A中',raw_text='A中',confidence=.95,status='ok',spans=[
            dict(text='A',center_x=20,confidence=.95),dict(text='中',center_x=80,confidence=.95)])
        self.mask=dict(text='5',raw_text='5',confidence=.99,status='ok',mask_present=True)
        self.config=dict(localization=dict(offset=0,radius=6,fraction=.3,saturation=150),
            thresholds={c:2 for c in ['black','red','blue','yellow']})

    def builder(self):
        try:
            from full_data_postprocess import build_business_result
        except ImportError:
            self.fail('Shared evaluated/runtime business postprocessor is missing')
        return build_business_result

    def test_all_ignores_mask_and_black_selects_literal_black(self):
        build=self.builder()
        result=build(self.image,self.full,self.mask,'all',self.config)
        self.assertEqual(result['answer'],'A中')
        self.assertEqual(result['full_colors'],['red','black'])
        self.assertEqual(result['selected_view'],'full')
        self.assertIsNone(result['evidence']['masked'])
        self.assertEqual(build(self.image,self.full,self.mask,'black',self.config)['answer'],'中')

    def test_gate_and_mask_presence_choose_real_branch_without_mutating_inputs(self):
        build=self.builder();before=deepcopy(self.full);image=self.image.copy()
        self.assertEqual(build(self.image,self.full,self.mask,'red',self.config)['answer'],'A')
        config=deepcopy(self.config);config['thresholds']['red']=-2
        result=build(self.image,self.full,self.mask,'red',config)
        self.assertEqual(result['answer'],'5');self.assertEqual(result['selected_view'],'masked')
        absent=dict(self.mask,mask_present=False)
        self.assertEqual(build(self.image,self.full,absent,'red',config)['answer'],'A')
        self.assertEqual(self.full,before);np.testing.assert_array_equal(self.image,image)

    def test_empty_answers_require_review_and_unknown_question_refuses(self):
        build=self.builder()
        result=build(self.image,self.full,self.mask,'blue',self.config)
        self.assertEqual(result['answer'],'');self.assertEqual(result['status'],'needs_review')
        empty=dict(text='',raw_text='',confidence=0.,status='no_valid_path',spans=[])
        self.assertEqual(build(self.image,empty,None,'all',self.config)['status'],'needs_review')
        with self.assertRaises(ValueError):build(self.image,self.full,self.mask,'green',self.config)

    def test_calibration_replays_runtime_mask_presence_and_path_validity(self):
        try:
            from full_data_postprocess import calibrate_business_train
        except ImportError:
            self.fail('Calibration must share runtime masked-view eligibility')
        full=dict(text='A',confidence=.9,spans=[dict(text='A',center_x=20,confidence=.9)])
        images=[]
        for value in (104,0):
            image=np.full((50,120,3),255,np.uint8);image[10:35,16:24]=value;images.append(image)
        for invalid in (dict(mask_present=False,status='ok'),dict(mask_present=True,status='no_valid_path')):
            masks=[dict(text='B',confidence=.99,**invalid),
                   dict(text='B',confidence=.95,mask_present=True,status='ok')]
            fit=calibrate_business_train(images,['black']*2,[full]*2,masks,['A','B'],
                splits=['train']*2,localization_grid=[self.config['localization']])
            answers=[self.builder()(im,full,mask,'black',fit['config'])['answer']
                     for im,mask in zip(images,masks)]
            self.assertEqual(answers,['A','B'])
            self.assertEqual(fit['masked_eligible_n'],1)
        with self.assertRaises(ValueError):
            calibrate_business_train(images,['black']*2,[full]*2,masks,['A','B'],splits=['train','val'])


if __name__=='__main__':unittest.main()
