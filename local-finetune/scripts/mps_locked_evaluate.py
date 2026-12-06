"""Evaluate every frozen candidate on the already-seen historical reference.

Never calibrates, trains or chooses a winner. The winner and all input hashes must
be sealed before this process starts. Uses the same predictor as the image CLI.
"""
import argparse
import datetime
import json
import os
import shutil
import time
from pathlib import Path

from experiment_lock import load_lock, digest


def metrics(records):
    from real_metrics import summarize
    result = summarize(records)
    result.update(empty_prediction_count=sum(not r['prediction'] for r in records),
                  empty_truth_count=sum(not r['truth'] for r in records),
                  nonempty_exact=sum(r['prediction'] == r['truth'] and bool(r['prediction']) for r in records))
    return result


def grouped(records, originals):
    groups = {c:[i for i,r in enumerate(originals) if r['target_color']==c]
              for c in ['black','blue','red','yellow']}
    groups.update(contains_chinese=[i for i,r in enumerate(originals) if any('\u4e00'<=c<='\u9fff' for c in r['text'])],
                  alphanumeric=[i for i,r in enumerate(originals) if not any('\u4e00'<=c<='\u9fff' for c in r['text'])],
                  length4=[i for i,r in enumerate(originals) if len(r['text'])==4],
                  length6=[i for i,r in enumerate(originals) if len(r['text'])==6])
    return {name:metrics([records[i] for i in indices]) for name,indices in groups.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu','mps','cuda'], default='mps')
    args = parser.parse_args()
    lock = load_lock(args.lock)
    if lock.get('purpose')!='historical-reference':
        raise ValueError('A complete historical-reference selection lock is required')
    started_utc=datetime.datetime.now(datetime.timezone.utc)
    if datetime.datetime.fromisoformat(lock['locked_utc'])>started_utc:
        raise ValueError('Selection lock timestamp is later than reference evaluation')
    if lock.get('historical_reference_is_fresh_blind_test', True):
        raise ValueError('Reference must be explicitly identified as already seen')
    if os.getenv('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError('Silent MPS fallback is disabled for this experiment')
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.lock, args.out/'selection-lock.json')
    try:
        import cv2
        import torch
        from mps_ocr import load_model, read_records, synchronize
        from mps_predict import predict_image, validate_color_config
        from real_metrics import uppercase_ascii
        torch.set_num_threads(2)
        data = Path(lock['data'])
        rows = read_records(data, 'reviewed', 'test')
        if len(rows) != lock['samples']['historical_reference'] or len({r['id'] for r in rows}) != len(rows):
            raise ValueError('Historical reference sample count or identity changed')
        result = dict(selected_variant=lock['selected_variant'], lock_sha256=digest(args.lock),
            locked_before_reference=True,reference_started_utc=started_utc.isoformat(),
            historical_reference_is_fresh_blind_test=False, selection_modified=False,
            labels='Original frozen human labels; unconfirmed corrections are not applied.',
            scope='Evaluate locked candidates only. No training, calibration, checkpoint or parameter selection.',
            samples=len(rows), device=args.device, variants=[])
        for variant in lock['variants']:
            print('evaluating', variant['id'], flush=True)
            model, characters = load_model(variant['model'], 'cpu')
            state = torch.load(variant['checkpoint'], map_location='cpu', weights_only=False)
            source_characters = state.get('contract',{}).get('characters') if state.get('schema')==2 else state.get('characters')
            if source_characters != characters:
                raise ValueError('Locked checkpoint vocabulary mismatch')
            model.load_state_dict(state['model'], strict=True)
            del state
            model.to(args.device).eval()
            config = validate_color_config(json.loads(Path(variant['color_config']).read_text()))
            outputs=[]; full=[]; target=[]; masked=[]
            conditional_colors_correct=conditional_colors_total=0
            synchronize(args.device); started=time.perf_counter()
            for row in rows:
                image=cv2.imread(str(data/row['image']))
                prediction=predict_image(model,characters,image,row['target_color'],config,
                    device=args.device,channel_order=variant['channel_order'],sources={'variant_id':variant['id']})
                evidence=prediction['evidence']
                raw_full=evidence['full']['raw_text']
                raw_target=(evidence['masked']['raw_text'] if prediction['selected_view']=='baseline' else
                    ''.join(s.get('raw_text',s['text']) for s in prediction['full_characters'] if s['color']==row['target_color']))
                if uppercase_ascii(raw_target)!=prediction['answer']:
                    raise ValueError('Raw and canonical target decoding disagree')
                def record(truth, raw, canonical, status):
                    return dict(id=row['id'],truth=truth,raw_prediction=raw,prediction=canonical,status=status,color=row['target_color'])
                full.append(record(row['text'],raw_full,prediction['full_text'],'suggested' if raw_full else 'needs_review'))
                target.append(record(row['answer'],raw_target,prediction['answer'],prediction['status']))
                mask=evidence['masked']
                masked.append(record(row['answer'],mask['raw_text'],mask['text'],
                    'suggested' if mask['text'] and mask['mask_present'] else 'needs_review'))
                if prediction['full_text']==row['text'] and len(prediction['full_colors'])==len(row['colors']):
                    conditional_colors_total+=len(row['colors'])
                    conditional_colors_correct+=sum(a==b for a,b in zip(prediction['full_colors'],row['colors']))
                outputs.append(dict(id=row['id'],image=row['image'],full_truth=row['text'],truth=row['answer'],
                    true_colors=row['colors'],**prediction))
            synchronize(args.device)
            inference_seconds=time.perf_counter()-started
            directory=args.out/variant['id'];directory.mkdir()
            for name,records in [('full',full),('target',target),('hsv',masked),('evidence',outputs)]:
                (directory/(name+'-predictions.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
            summary=dict(id=variant['id'],full=metrics(full),target=metrics(target),hsv_target=metrics(masked),
                full_groups=grouped(full,rows),target_groups=grouped(target,rows),
                color_accuracy_conditioned_on_correct_full_text=dict(correct=conditional_colors_correct,total=conditional_colors_total,
                    accuracy=conditional_colors_correct/conditional_colors_total if conditional_colors_total else None),
                inference_seconds=inference_seconds)
            (directory/'metrics.json').write_text(json.dumps(summary,indent=2))
            result['variants'].append(summary)
            print(variant['id'],'full',summary['full']['accepted_exact'],'target',summary['target']['accepted_exact'],'/',len(rows),flush=True)
            del model
            if args.device=='mps':torch.mps.empty_cache()
        load_lock(args.lock)  # Recheck every locked input after all predictions.
        result['models']=[dict(name=r['id'],metrics=dict(full=r['full'],target=r['target'],hsv_target=r['hsv_target']),
                               groups=dict(full=r['full_groups'],target=r['target_groups'])) for r in result['variants']]
        (args.out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        (args.out/'exit-code.txt').write_text('0\n')
    except BaseException:
        (args.out/'exit-code.txt').write_text('1\n')
        raise
