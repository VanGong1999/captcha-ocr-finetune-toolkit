"""Official HF OCR model with an explicit raw-logit CTC training path on MPS/CUDA."""
import json
import math
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from transformers import AutoModelForTextRecognition
from ctc_tokens import encode_texts,decode_probabilities
from real_metrics import summarize
from evaluation_data import read_records
from colors import filter_color


def load_model(directory,device='mps'):
    directory=Path(directory)
    config=json.loads((directory/'preprocessor_config.json').read_text())
    characters=config['character_list']
    model=AutoModelForTextRecognition.from_pretrained(str(directory),local_files_only=True)
    if model.config.head_out_channels!=len(characters):raise ValueError('head/vocabulary mismatch')
    return model.to(device),characters


def prepare_image(image,channel_order='bgr'):
    if channel_order=='rgb':image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    height,width=image.shape[:2];resized_width=min(320,int(math.ceil(48*width/height)))
    resized=cv2.resize(image,(resized_width,48)).astype('float32').transpose(2,0,1)/127.5-1.
    output=np.zeros((3,48,320),dtype='float32');output[:,:,:resized_width]=resized
    return output,resized_width


def freeze_bn(model):
    for module in model.modules():
        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()


def synchronize(device):
    if str(device).startswith('mps'):torch.mps.synchronize()
    elif str(device).startswith('cuda'):torch.cuda.synchronize()


def infer_rows(model,characters,rows,data,device='mps',batch=8,channel_order='bgr',target=False,save_probabilities=None):
    model.eval();records=[];probabilities=[];synchronize(device);started=time.perf_counter()
    for start in range(0,len(rows),batch):
        chunk=rows[start:start+batch];arrays=[];present=[]
        for row in chunk:
            image=cv2.imread(str(Path(data)/row['image']))
            if image is None:raise ValueError('missing image '+row['image'])
            keep=True
            if target:image,keep=filter_color(image,row['target_color'])
            arrays.append(prepare_image(image,channel_order)[0]);present.append(keep)
        with torch.no_grad():
            output=model(torch.from_numpy(np.stack(arrays)).to(device)).last_hidden_state.float().cpu().numpy()
        if save_probabilities is not None:probabilities.append(output)
        for row,pred,keep in zip(chunk,decode_probabilities(output,characters),present):
            records.append(dict(id=row['id'],image=row['image'],truth=row['answer'] if target else row['text'],
                raw_prediction=pred['raw_text'],prediction=pred['text'],confidence=pred['confidence'],
                status='suggested' if keep and pred['text'] else 'needs_review',color=row['target_color']))
    synchronize(device);metric=summarize(records);metric['seconds']=time.perf_counter()-started
    metric['by_color']={c:summarize([r for r in records if r['color']==c]) for c in ['all','red','blue','yellow','black']}
    if save_probabilities is not None:np.savez_compressed(save_probabilities,probabilities=np.concatenate(probabilities))
    return records,metric


def save_records(path,records):
    Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
