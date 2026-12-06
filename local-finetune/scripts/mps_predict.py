"""Single-image OCR/color CLI. No truth or training dataset reads or writes.

Scores are uncalibrated model scores, not real-world correctness probabilities.
A calibrated color JSON must always be passed explicitly for this checkpoint.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from tax_captcha import MODES, parse_prompt

VERSION='1.1'
COLORS=('red','blue','yellow','black')


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()


def checkpoint_digest(path):
 """Training PT overrides require the retained SHA sidecar, before torch.load."""
 from mps_resume import verified_digest
 return verified_digest(path)


def validate_color_config(config):
 if not isinstance(config,dict) or not {'localization','thresholds'}<=config.keys():raise ValueError('Explicit trained localization and thresholds are required')
 loc=config['localization'];thresholds=config['thresholds']
 if not isinstance(loc,dict) or not {'offset','radius','fraction','saturation'}<=loc.keys():raise ValueError('Incomplete localization config')
 if set(loc)-{'offset','radius','fraction','saturation','minimum'}:raise ValueError('Unknown localization option')
 if any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in loc.values()):raise ValueError('Localization values must be finite numbers')
 if loc['radius']<=0 or not 0<=loc['fraction']<=1 or not 0<=loc['saturation']<=255 or loc.get('minimum',6)<0:raise ValueError('Invalid localization geometry or thresholds')
 if not isinstance(thresholds,dict) or not set(COLORS)<=thresholds.keys() or any(not isinstance(thresholds[c],(int,float)) or not math.isfinite(thresholds[c]) for c in COLORS):raise ValueError('Four finite color confidence gates are required')
 return dict(localization=dict(loc),thresholds=dict(thresholds))


def build_result(image,target_color,full_prediction,masked_prediction,color_config,sources):
 """Pure CPU answer assembly; no model imports or file access."""
 from color_experiments_generic import postprocess_answers
 config=validate_color_config(color_config)
 if target_color == 'all':
  from color_experiments_localize import colorize
  colors=colorize(image,full_prediction['spans'],**config['localization'])
  text=full_prediction['text']
  return dict(version=VERSION,full_text=text,full_colors=colors,
      full_characters=[dict(s,color=c) for s,c in zip(full_prediction['spans'],colors)],
      target_color='all',answer=text,selected_view='full',status='suggested' if text else 'needs_review',
      evidence=dict(full=full_prediction,masked=None,localized_answer=text,localized_confidence=full_prediction['confidence']),
      confidence_semantics='Model scores are not calibrated correctness probabilities.',sources=sources)
 result=postprocess_answers([image],[target_color],[full_prediction],[masked_prediction],**config)[0]
 absent_mask=result['view']=='baseline' and not masked_prediction.get('mask_present',True)
 status='needs_review' if not result['answer'] or absent_mask else 'suggested'
 return dict(version=VERSION,full_text=result['full_text'],full_colors=result['full_colors'],
             full_characters=[dict(s,color=c) for s,c in zip(full_prediction['spans'],result['full_colors'])],
             target_color=target_color,answer=result['answer'],selected_view=result['view'],status=status,
             evidence=dict(full=full_prediction,masked=masked_prediction,localized_answer=result['localized_answer'],
                           localized_confidence=result['localized_confidence']),
             confidence_semantics='Model scores are not calibrated correctness probabilities.',sources=sources)


def make_parser():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--model',type=Path,required=True,help='Local HF model/save_pretrained directory')
 parser.add_argument('--color-config',type=Path,required=True,help='Explicit checkpoint-specific train-calibrated config JSON')
 parser.add_argument('--image',type=Path,required=True)
 question=parser.add_mutually_exclusive_group(required=True)
 question.add_argument('--target-color',choices=MODES,help='all is full text; black means only black characters')
 question.add_argument('--prompt',help='Exact question text displayed next to the captcha')
 parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
 parser.add_argument('--checkpoint',type=Path,help='Optional strict .pt model override (v1/v2); not needed for final HF bundle')
 return parser


def infer_views(model,characters,image,target_color,device,channel_order='bgr'):
 import torch
 import numpy as np
 from mps_ocr import prepare_image,synchronize
 from colors import filter_color
 from ctc_tokens import decode_probabilities
 from proposals import ctc_spans
 masked,present=filter_color(image,target_color)
 views=[image] if target_color=='all' else [image,masked]
 prepared=[prepare_image(view,channel_order) for view in views]
 model.eval()
 with torch.inference_mode():
  probabilities=model(torch.from_numpy(np.stack([p[0] for p in prepared])).to(device)).last_hidden_state.float().cpu().numpy()
 synchronize(device)
 result=[]
 for array,(_,width),decoded,keep in zip(probabilities,prepared,decode_probabilities(probabilities,characters),[True,present]):
  spans=ctc_spans(array,characters,image.shape[1],width)
  if ''.join(s['text'] for s in spans)!=decoded['text']:raise ValueError('CTC span and decoder text disagree')
  result.append(dict(text=decoded['text'],raw_text=decoded['raw_text'],confidence=decoded['confidence'],spans=spans,mask_present=bool(keep)))
 return (result[0],result[0]) if target_color=='all' else result


def predict_image(model,characters,image,target_color,color_config,*,device='cpu',channel_order='bgr',sources=None):
 """Reuse a loaded model on one original uint8 BGR array, without file/label IO.

 channel_order specifies the trained model's normalization order; the input is
 always BGR. No calibration, truth access or model loading occurs here.
 """
 import numpy as np
 if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
  raise ValueError('Expected original uint8 HxWx3 BGR image')
 if target_color not in MODES or channel_order not in ['bgr','rgb']:
  raise ValueError('Unsupported target color or model channel order')
 validate_color_config(color_config)
 full,masked=infer_views(model,characters,image,target_color,device,channel_order)
 return build_result(image,target_color,full,masked,color_config,{} if sources is None else sources)


def main():
 args=make_parser().parse_args()
 args.target_color=parse_prompt(args.prompt) if args.prompt is not None else args.target_color
 config=validate_color_config(json.loads(args.color_config.read_text()))
 import cv2
 image=cv2.imread(str(args.image))
 if image is None:raise ValueError('Image missing or unreadable: '+str(args.image))
 from mps_ocr import load_model
 import torch
 model,characters=load_model(args.model,device='cpu')
 weight_files=sorted(set(args.model.glob('*.safetensors'))|set(args.model.glob('pytorch_model*.bin')))
 if not weight_files:raise ValueError('No local HF weight artifacts found')
 sources=dict(model_directory=str(args.model.resolve()),hf_weight_sha256={p.name:sha(p) for p in weight_files},
              hf_config_sha256={name:sha(args.model/name) for name in ['config.json','preprocessor_config.json'] if (args.model/name).is_file()},
              predictor_sha256=sha(Path(__file__)),image=dict(path=str(args.image.resolve()),sha256=sha(args.image)),
              color_config=str(args.color_config.resolve()),color_config_sha256=sha(args.color_config),
              checkpoint=None,channel_order='bgr',device=args.device,source_prompt=args.prompt,
              character_list_sha256=hashlib.sha256(json.dumps(characters,ensure_ascii=False).encode()).hexdigest(),
              runtime=dict(torch=torch.__version__,opencv=cv2.__version__,numpy=importlib.metadata.version('numpy'),transformers=importlib.metadata.version('transformers')))
 if args.checkpoint is not None:
  digest=checkpoint_digest(args.checkpoint)
  state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
  checkpoint_characters=state.get('contract',{}).get('characters') if state.get('schema')==2 else state.get('characters')
  if checkpoint_characters!=characters:raise ValueError('Checkpoint vocabulary does not match HF model')
  model.load_state_dict(state['model'],strict=True)
  sources['checkpoint']=dict(path=str(args.checkpoint.resolve()),sha256=digest,schema=state.get('schema',1))
  del state
 model=model.to(args.device)
 result=predict_image(model,characters,image,args.target_color,config,device=args.device,channel_order='bgr',sources=sources)
 print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
