"""Generate versioned, unreviewed MPS drafts without writing human annotations."""
import argparse
import collections
import datetime
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
COLORS={'red','blue','yellow','black'}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def history_labels(raw):
    labels={}
    for line in raw.decode().splitlines():
        if line.strip():
            label=json.loads(line);labels[label['id']]=label
    return labels


def pending_rows(rows,labels):
    ids=[r['id'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate manifest identifiers')
    return [r for r in rows if r['id'] not in labels]


def validate_proposal(record):
    if record['status']!='suggested':raise ValueError('automatic output must remain suggested')
    if len(record['text'])!=len(record['colors']) or any(c not in COLORS for c in record['colors']):
        raise ValueError('invalid per-character colors')
    if record['target_color'] not in COLORS:raise ValueError('invalid target color')
    expected=''.join(c for c,col in zip(record['text'],record['colors']) if col==record['target_color'])
    if record['answer']!=expected:raise ValueError('annotation answer inconsistent with text/colors')


def annotation_proposal(row,prediction,source):
    text=prediction['full_text'];colors=prediction['full_colors']
    target=(row.get('requested_colors') or ['black'])[0]
    answer=''.join(c for c,col in zip(text,colors) if col==target)
    evidence=prediction['evidence']
    disagreement=evidence['localized_answer']!=evidence['masked']['text']
    warnings=['自动文字与逐字颜色均须人工核对；模型分数不是正确概率']
    if len(text) not in [4,6]:warnings.append('字符数不在常见4/6范围，请检查漏字或多字')
    if not text or any(s['confidence']<.85 for s in prediction['full_characters']):
        warnings.append('部分文字模型分数偏低，请重点核对')
    if any('\u4e00'<=c<='\u9fff' for c in text):warnings.append('含中文，请重点核对近形字')
    if disagreement:warnings.append('原图定位与颜色过滤两路结果不同，请核对目标字符')
    if answer!=prediction['answer']:
        warnings.append('逐字草稿目标为“'+answer+'”，另一分支建议“'+prediction['answer']+'”；以原图人工确认为准')
    characters=[dict(s,uncertain=bool(disagreement or s['confidence']<.85)) for s in prediction['full_characters']]
    record=dict(id=row['id'],image=row.get('image'),split=row.get('split'),text=text,
        raw_text=evidence['full']['raw_text'],colors=colors,target_color=target,answer=answer,
        status='suggested',confidence=evidence['full']['confidence'],characters=characters,warnings=warnings,
        pipeline_answer=prediction['answer'],pipeline_status=prediction['status'],
        pipeline_selected_view=prediction['selected_view'],
        masked_prediction=evidence['masked']['text'],localized_prediction=evidence['localized_answer'],
        case_policy='ASCII letters normalized to uppercase',image_sha256=row['id'],**source)
    validate_proposal(record)
    return record


def encode_records(records):
    return ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records).encode()


def activate_proposals(data,run,rows,results,history_at_start):
    """Atomically activate drafts; refuse observed history changes during staging.

    The review service always gives human labels priority, including saves made
    after the final history check or after this atomic replacement.
    """
    data,run=Path(data),Path(run)
    current=(data/'annotations.jsonl').read_bytes()
    if not current.startswith(history_at_start):raise ValueError('human history was rewritten; activation refused')
    human=history_labels(current);pending=pending_rows(rows,human)
    by_id={}
    allowed={r['id'] for r in rows}
    for record in results:
        validate_proposal(record)
        if record['id'] in by_id or record['id'] not in allowed:raise ValueError('invalid/duplicate proposal id')
        by_id[record['id']]=record
    missing=[r['id'] for r in pending if r['id'] not in by_id]
    if missing:raise ValueError('missing pending predictions; activation refused')
    selected=[by_id[r['id']] for r in pending]
    active=data/'proposals.jsonl';old=active.read_bytes() if active.is_file() else b''
    with (run/'previous-active-proposals.jsonl').open('xb') as stream:stream.write(old)
    (run/'annotations-at-activation.jsonl').write_bytes(current)
    payload=encode_records(selected);(run/'activated-proposals.jsonl').write_bytes(payload)
    fd,temporary=tempfile.mkstemp(prefix='.proposals-mps-',suffix='.tmp',dir=data)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(payload);stream.flush();os.fsync(stream.fileno())
        if (active.read_bytes() if active.is_file() else b'')!=old:
            raise ValueError('active proposals changed concurrently; old version retained')
        if (data/'annotations.jsonl').read_bytes()!=current:
            raise ValueError('human history changed during activation; active proposals retained')
        os.replace(temporary,active)
    finally:
        if Path(temporary).exists():Path(temporary).unlink()
    return dict(activated=len(selected),manual_records_at_activation=len(human),
        skipped_new_human_records=len(results)-len(selected),previous_active_sha256=hashlib.sha256(old).hexdigest(),
        active_sha256=hashlib.sha256(payload).hexdigest(),human_annotations_written=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/real-v1')
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['mps','cpu','cuda'],default='mps')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--activate',action='store_true')
    a=p.parse_args()
    if a.batch<1:raise ValueError('positive batch required')
    a.output.mkdir(parents=True,exist_ok=False)
    history=(a.data/'annotations.jsonl').read_bytes();labels=history_labels(history)
    rows=json.loads((a.data/'manifest.json').read_text());pending=pending_rows(rows,labels)
    (a.output/'annotations-at-start.jsonl').write_bytes(history)
    (a.output/'pending-manifest.json').write_text(json.dumps(pending,ensure_ascii=False,indent=2))
    config=json.loads((a.bundle/'color-config.json').read_text())
    for file in json.loads((a.bundle/'manifest.json').read_text()):
        if digest(a.bundle/file['path'])!=file['sha256']:raise ValueError('bundle integrity mismatch: '+file['path'])
    source=dict(model='PP-OCRv5 server real fine-tune, synthetic warmup, lr3e-5 epoch7',
        bundle_revision=a.bundle.name,weights_sha256=digest(a.bundle/'model/model.safetensors'),
        color_config_sha256=digest(a.bundle/'color-config.json'),proposal_run=a.output.name)
    (a.output/'provenance.json').write_text(json.dumps(dict(source=source,bundle=str(a.bundle.resolve()),
        color_config=config,data=str(a.data.resolve()),device=a.device,batch=a.batch,
        manual_at_start=dict(collections.Counter(l['status'] for l in labels.values())),
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),ensure_ascii=False,indent=2))
    import cv2
    import numpy as np
    import torch
    from mps_ocr import load_model,prepare_image,synchronize
    from ctc_tokens import decode_probabilities
    from colors import filter_color
    from proposals import ctc_spans
    from mps_predict import build_result
    if os.getenv('PYTORCH_ENABLE_MPS_FALLBACK')=='1':raise RuntimeError('disable silent MPS fallback')
    torch.set_num_threads(2);model,characters=load_model(a.bundle/'model',a.device);model.eval()
    results=[];started=time.perf_counter()
    with (a.output/'proposals.jsonl').open('x',encoding='utf-8') as stream:
        for start in range(0,len(pending),a.batch):
            chunk=pending[start:start+a.batch];images=[];masked=[];present=[]
            for row in chunk:
                image_path=a.data/row['image']
                if digest(image_path)!=row['id']:raise ValueError('input image identity mismatch')
                im=cv2.imread(str(image_path))
                if im is None:raise ValueError('unreadable source image')
                target=(row.get('requested_colors') or ['black'])[0]
                view,keep=filter_color(im,target);images.append(im);masked.append(view);present.append(keep)
            views=images+masked;prepared=[prepare_image(im,'bgr') for im in views]
            with torch.inference_mode():
                probabilities=model(torch.from_numpy(np.stack([r[0] for r in prepared])).to(a.device)).last_hidden_state.float().cpu().numpy()
            decoded=decode_probabilities(probabilities,characters);predictions=[]
            for index,(prob,decoded_row,(_,width)) in enumerate(zip(probabilities,decoded,prepared)):
                im=views[index];spans=ctc_spans(prob,characters,im.shape[1],width)
                if ''.join(s['text'] for s in spans)!=decoded_row['text']:raise ValueError('CTC alignment mismatch')
                predictions.append(dict(text=decoded_row['text'],raw_text=decoded_row['raw_text'],
                    confidence=decoded_row['confidence'],spans=spans,
                    mask_present=True if index<len(chunk) else bool(present[index-len(chunk)])))
            for index,(row,im) in enumerate(zip(chunk,images)):
                target=(row.get('requested_colors') or ['black'])[0]
                result=build_result(im,target,predictions[index],predictions[index+len(chunk)],config,source)
                record=annotation_proposal(row,result,source);results.append(record)
                stream.write(json.dumps(record,ensure_ascii=False)+'\n')
            stream.flush()
            if start%(a.batch*10)==0:print('generated',len(results),'/',len(pending),flush=True)
    synchronize(a.device)
    report=dict(suggestions=len(results),manual_records_at_start=len(labels),
        human_annotations_written=False,elapsed_seconds=time.perf_counter()-started,
        source=source,policy='unreviewed annotation assistance only; full text/colors form the annotation answer; pipeline alternative is retained separately')
    if a.activate:report['activation']=activate_proposals(a.data,a.output,rows,results,history)
    else:report['activation']=None
    (a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (a.output/'exit-code.txt').write_text('0\n')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
