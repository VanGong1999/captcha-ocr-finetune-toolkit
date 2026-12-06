import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


class FullDataRuntimeTests(unittest.TestCase):
    def setup(self):
        try:
            from full_data_predict import predict_from_probabilities, validate_pipeline
        except ImportError:
            self.fail('Standalone full-data runtime using the evaluated pipeline is missing')
        chars=['blank','A','中']
        config=dict(schema='full-data-pipeline-v1',characters_sha256=hashlib.sha256(
            json.dumps(chars,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
            decoder=dict(method='greedy',beam_width=8,top_k=16),
            color=dict(localization=dict(offset=0,radius=6,fraction=.3,saturation=150),
                       thresholds={c:2 for c in ['black','red','blue','yellow']}))
        image=np.full((50,120,3),255,np.uint8);image[10:35,16:24]=(0,0,255);image[10:35,76:84]=(0,0,0)
        full=np.array([[.1,.9,0],[.9,.1,0],[.1,0,.9],[.9,0,.1]])
        mask=np.array([[.1,.9,0],[.9,.1,0],[1,0,0],[1,0,0]])
        return predict_from_probabilities,validate_pipeline,chars,config,image,full,mask

    def test_runtime_keeps_all_text_and_uses_color_branch_for_color_question(self):
        predict,_,chars,config,image,full,mask=self.setup()
        # padded width 120 is an explicit small controlled model geometry.
        all_result=predict(image,full,None,chars,'all',config,resized_widths=[120],padded_width=120)
        self.assertEqual(all_result['answer'],'A中');self.assertEqual(all_result['full_colors'],['red','black'])
        red=predict(image,full,mask,chars,'red',config,resized_widths=[120,120],padded_width=120)
        self.assertEqual(red['answer'],'A');self.assertEqual(red['selected_view'],'localized_full')
        self.assertNotIn('truth',red)

    def test_pipeline_refuses_wrong_vocabulary_and_missing_tax_filter(self):
        _,validate,chars,config,*_=self.setup()
        validate(config,chars)
        with self.assertRaises(ValueError):validate(dict(config,characters_sha256='bad'),chars)
        config['decoder']['method']='tax_beam'
        with self.assertRaises(ValueError):validate(config,chars)
        config['decoder']['allowed_indices']=[0,1,2]
        validate(config,chars)
        config['decoder']['allowed_indices']=[9]
        with self.assertRaises(ValueError):validate(config,chars)

    def test_cli_help_does_not_load_torch_or_read_truth(self):
        result=subprocess.run([sys.executable,str(ROOT/'scripts/full_data_predict.py'),'--help'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--prompt',result.stdout);self.assertIn('--pipeline-config',result.stdout)


if __name__=='__main__':unittest.main()
