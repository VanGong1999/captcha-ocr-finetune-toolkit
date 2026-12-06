"""Pure CPU fixtures for production answer/output contracts, no model or GPU."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mps_predict import build_result, validate_color_config, make_parser, predict_image, checkpoint_digest
import tempfile
import hashlib
from unittest.mock import patch

class PredictFixtureTests(unittest.TestCase):
 def setUp(self):
  self.image=np.full((50,120,3),255,np.uint8);self.image[10:35,16:24]=(0,0,255);self.image[10:35,76:84]=(0,0,0)
  self.full=dict(text='A中',confidence=.95,spans=[dict(text='A',center_x=20,confidence=.95),dict(text='中',center_x=80,confidence=.95)])
  self.mask=dict(text='A',confidence=.9,mask_present=True)
  self.config=dict(localization=dict(offset=0,radius=6,fraction=.3,saturation=150),thresholds={c:2 for c in ['red','blue','black','yellow']})
 def test_color_substring_and_both_view_evidence(self):
  result=build_result(self.image,'red',self.full,self.mask,self.config,{'weights':'fixture'})
  self.assertEqual(result['answer'],'A');self.assertEqual(result['full_colors'],['red','black']);self.assertEqual(result['status'],'suggested')
  self.assertEqual(result['full_text'],'A中');self.assertEqual(result['evidence']['masked']['text'],'A');self.assertEqual(result['sources']['weights'],'fixture')
  self.assertIn('not calibrated',result['confidence_semantics'])
 def test_empty_output_requires_review_even_when_mask_empty(self):
  empty=dict(text='',confidence=0.,spans=[])
  result=build_result(self.image,'blue',empty,dict(text='',confidence=0.,mask_present=False),self.config,{})
  self.assertEqual(result['answer'],'');self.assertEqual(result['status'],'needs_review')
 def test_mask_absence_does_not_establish_valid_target_answer(self):
  config=deepcopy(self.config);config['thresholds']['red']=-2
  result=build_result(self.image,'red',self.full,dict(text='A',confidence=.99,mask_present=False),config,{})
  self.assertEqual(result['status'],'needs_review')
 def test_configuration_and_cli_contract(self):
  with self.assertRaises(ValueError):validate_color_config({})
  invalid=deepcopy(self.config);invalid['localization']['radius']=-1
  with self.assertRaises(ValueError):validate_color_config(invalid)
  invalid=deepcopy(self.config);del invalid['thresholds']['blue']
  with self.assertRaises(ValueError):validate_color_config(invalid)
  parser=make_parser();args=parser.parse_args(['--model','/m','--color-config','/c','--image','/i','--target-color','red','--device','cpu'])
  self.assertEqual(args.device,'cpu');self.assertIsNone(args.checkpoint)
  with self.assertRaises(SystemExit):parser.parse_args(['--model','/m','--image','/i','--target-color','red'])
 def test_reusable_predict_function_shares_cli_answer_contract(self):
  model=object();characters=['blank','A','中']
  with patch('mps_predict.infer_views',return_value=(self.full,self.mask)) as infer:
   result=predict_image(model,characters,self.image,'red',self.config,device='cpu',channel_order='bgr',sources={'kind':'fixture'})
   self.assertEqual(result['answer'],'A');self.assertEqual(result['sources']['kind'],'fixture')
   self.assertIs(infer.call_args.args[0],model)
   self.assertIs(infer.call_args.args[2],self.image)
 def test_checkpoint_requires_matching_sha_sidecar_before_loading(self):
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'model.pt';path.write_bytes(b'fixture-checkpoint')
   with self.assertRaises(ValueError):checkpoint_digest(path)
   sidecar=Path(str(path)+'.sha256');sidecar.write_text('bad  model.pt\n')
   with self.assertRaises(ValueError):checkpoint_digest(path)
   expected=hashlib.sha256(path.read_bytes()).hexdigest();sidecar.write_text(expected+'  model.pt\n')
   self.assertEqual(checkpoint_digest(path),expected)

if __name__=='__main__':unittest.main()
