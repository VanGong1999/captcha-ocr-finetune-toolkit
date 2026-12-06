"""Standalone inference through the SAME decoder/color assembly as evaluation.

No training, annotation, validation or test records are read by this runtime.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from ctc_compact_cache import pack_ctc
from full_data_eval_core import prediction_from_cache
from full_data_postprocess import build_business_result
from mps_predict import validate_color_config
from model_probability_adapter import normalize_model_probabilities,PROBABILITY_POLICY
from tax_captcha import MODES, parse_prompt

METHODS=('greedy','tax_greedy','beam','tax_beam','tax_beam_length')


def characters_digest(characters):
    return hashlib.sha256(json.dumps(characters,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def validate_pipeline(config,characters):
    if not isinstance(config,dict) or config.get('schema')!='full-data-pipeline-v1':
        raise ValueError('Explicit full-data pipeline schema required')
    if config.get('characters_sha256')!=characters_digest(characters):
        raise ValueError('Pipeline/model character vocabulary mismatch')
    decoder=config.get('decoder')
    if not isinstance(decoder,dict) or decoder.get('method') not in METHODS:
        raise ValueError('Unknown decoder method')
    for name in ('beam_width','top_k'):
        if isinstance(decoder.get(name),bool) or not isinstance(decoder.get(name),int) or decoder[name]<1:
            raise ValueError('Positive integer decoder options required')
    if decoder['method'].startswith('tax_'):
        allowed=decoder.get('allowed_indices')
        if not isinstance(allowed,list) or not allowed or any(isinstance(i,bool) or not isinstance(i,int) or i<0 or i>=len(characters) for i in allowed):
            raise ValueError('Explicit valid tax-vocabulary indices required')
    validate_color_config(config.get('color'))
    return deepcopy(config)


def predict_from_probabilities(image,full_probabilities,masked_probabilities,characters,target_mode,config,
                               *,resized_widths,padded_width=320,mask_present=True,sources=None):
    config=validate_pipeline(config,characters)
    if target_mode not in MODES:
        raise ValueError('Unsupported question mode')
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('Expected original uint8 HxWx3 BGR image')
    decoder=config['decoder'];allowed=decoder.get('allowed_indices') if decoder['method'].startswith('tax_') else None
    method='beam' if 'beam' in decoder['method'] else 'greedy'
    probabilities=[full_probabilities] if target_mode=='all' else [full_probabilities,masked_probabilities]
    if len(resized_widths)!=len(probabilities) or any(p is None for p in probabilities):
        raise ValueError('One prepared width/probability view per question view required')
    predictions=[]
    for i,(p,width) in enumerate(zip(probabilities,resized_widths)):
        p=normalize_model_probabilities(p)
        packed=pack_ctc(p,[range(len(characters))]+([] if allowed is None else [allowed]),top_k=decoder['top_k'])
        prediction=prediction_from_cache(packed,characters,method=method,allowed_indices=allowed,
            lengths=[4,6] if i==0 and decoder['method']=='tax_beam_length' else None,
            original_width=image.shape[1],resized_width=width,padded_width=padded_width,
            beam_width=decoder['beam_width'],top_k=decoder['top_k'])
        prediction['mask_present']=True if i==0 else bool(mask_present)
        predictions.append(prediction)
    result=build_business_result(image,predictions[0],None if target_mode=='all' else predictions[1],
                                 target_mode,config['color'],sources=sources)
    result['decoder']=dict(method=decoder['method'],beam_width=decoder['beam_width'],top_k=decoder['top_k'])
    result['probability_policy']=PROBABILITY_POLICY
    return result


def predict_image(model,characters,image,target_mode,config,*,device='cpu',sources=None):
    import torch
    from mps_ocr import prepare_image,synchronize
    from colors import filter_color
    validate_pipeline(config,characters)
    if target_mode not in MODES:
        raise ValueError('Unsupported question mode')
    views=[image];present=True
    if target_mode!='all':
        masked,present=filter_color(image,target_mode);views.append(masked)
    prepared=[prepare_image(view,'bgr') for view in views]
    model.eval()
    with torch.inference_mode():
        probabilities=model(torch.from_numpy(np.stack([p[0] for p in prepared])).to(device)).last_hidden_state.float().cpu().numpy()
    synchronize(device)
    return predict_from_probabilities(image,probabilities[0],None if target_mode=='all' else probabilities[1],
        characters,target_mode,config,resized_widths=[p[1] for p in prepared],mask_present=present,sources=sources)


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--pipeline-config',type=Path,required=True)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    question=parser.add_mutually_exclusive_group(required=True)
    question.add_argument('--prompt');question.add_argument('--target-color',choices=MODES)
    args=parser.parse_args()
    mode=parse_prompt(args.prompt) if args.prompt is not None else args.target_color
    import torch
    from mps_ocr import load_model
    from mps_resume import verified_digest
    torch.set_num_threads(2)
    image=cv2.imread(str(args.image))
    if image is None:raise ValueError('Input image missing or unreadable')
    model,characters=load_model(args.model,'cpu')
    config=validate_pipeline(json.loads(args.pipeline_config.read_text()),characters)
    checkpoint_sha=None
    if args.checkpoint:
        checkpoint_sha=verified_digest(args.checkpoint)
        state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        source_chars=state.get('contract',{}).get('characters') if state.get('schema')==2 else state.get('characters')
        if source_chars!=characters:raise ValueError('Checkpoint/model vocabulary mismatch')
        model.load_state_dict(state['model'],strict=True);del state
    model.to(args.device)
    sources=dict(image_sha256=digest(args.image),pipeline_sha256=digest(args.pipeline_config),
        checkpoint_sha256=checkpoint_sha,device=args.device,channel_order='bgr',source_prompt=args.prompt,
        model_weight_sha256={p.name:digest(p) for p in args.model.glob('*.safetensors')},
        characters_sha256=characters_digest(characters),runtime_script_sha256=digest(Path(__file__)))
    print(json.dumps(predict_image(model,characters,image,mode,config,device=args.device,sources=sources),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
