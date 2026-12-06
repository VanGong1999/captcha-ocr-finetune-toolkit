"""Lock one development-selected pipeline BEFORE evaluating the final test.

The lock hashes inference sources, model/config, validation evidence, all frozen
data bytes and exposure policy. Test scoring never fits a parameter.
"""
import argparse
import json
import math
from pathlib import Path
import time

from experiment_lock import digest,seal_lock,load_lock
from full_data_eval_core import canonical_record,score_business

PURPOSE='full-data-final-test'
RUNTIME_SOURCES=('full_data_final.py','full_data_evaluate.py','experiment_lock.py','full_data_predict.py',
    'full_data_eval_core.py','full_data_postprocess.py','model_probability_adapter.py',
    'ctc_compact_cache.py','ctc_beam_candidate.py','ctc_force_align_candidate.py',
    'mps_predict.py','mps_ocr.py','mps_resume.py','ctc_tokens.py','proposals.py',
    'colors.py','color_experiments_localize.py','color_experiments_generic.py',
    'tax_captcha.py','evaluation_data.py','real_metrics.py')
CACHE_SOURCES=('full_data_evaluate.py','mps_ocr.py','model_probability_adapter.py',
               'colors.py','tax_captcha.py','evaluation_data.py')


def cache_source_hashes():
    root=Path(__file__).resolve().parent
    return {name:digest(root/name) for name in CACHE_SOURCES}


def runtime_source_hashes():
    root=Path(__file__).resolve().parent
    return {name:digest(root/name) for name in RUNTIME_SOURCES}


def predictions_path(variant):
    return Path(variant.get('validation_predictions',str(Path(variant['validation_metrics']).with_name('predictions.json'))))


def required_inputs(payload,*,source_root=None):
    source_root=Path(source_root) if source_root is not None else Path(__file__).resolve().parent
    data=Path(payload['data']).resolve()
    required={source_root/name for name in RUNTIME_SOURCES}
    required.update(data/name for name in ('frozen-manifest.json','annotations-snapshot.jsonl'))
    required.add(Path(payload['selection_policy']))
    # Image paths/splits only: sealing does not inspect test annotation truth.
    for row in json.loads((data/'frozen-manifest.json').read_text()):
        image=(data/row['image']).resolve()
        if not image.is_relative_to(data):raise ValueError('Image path escapes frozen data')
        required.add(image)
    for variant in payload['variants']:
        model=Path(variant['model'])
        weights=list(model.glob('*.safetensors'))+list(model.glob('pytorch_model*.bin'))
        if not weights:raise ValueError('Selected model has no local HF weights')
        required.update(weights);required.update(model.glob('*.index.json'))
        required.update([model/'config.json',model/'preprocessor_config.json',
            Path(variant['checkpoint']),Path(variant['checkpoint']+'.sha256'),
            Path(variant['pipeline_config']),Path(variant['validation_cache']),Path(variant['validation_metrics'])])
        required.add(predictions_path(variant))
    return {path.resolve() for path in required}


def validate_final_inputs(payload,*,source_root=None):
    if payload.get('purpose')!=PURPOSE:raise ValueError('Wrong final lock purpose')
    if len(payload['variants'])!=1 or payload['variants'][0]['id']!=payload['selected_variant']:
        raise ValueError('Final evaluation requires exactly one selected pipeline')
    listed={Path(r['path']).resolve() for r in payload['input_files']}
    missing=required_inputs(payload,source_root=source_root)-listed
    if missing:raise ValueError('Final resources unlocked: '+', '.join(map(str,sorted(missing))))


def validate_selection(variant,data):
    from full_data_predict import validate_pipeline
    from model_probability_adapter import PROBABILITY_POLICY
    from evaluation_data import read_records
    model=Path(variant['model']);checkpoint=Path(variant['checkpoint'])
    cache=json.loads(Path(variant['validation_cache']).read_text())
    metrics=json.loads(Path(variant['validation_metrics']).read_text())
    pipeline=json.loads(Path(variant['pipeline_config']).read_text())
    chars=json.loads((model/'preprocessor_config.json').read_text())['character_list']
    validate_pipeline(pipeline,chars)
    if metrics.get('test_evaluated') is not False or metrics.get('all_rows_included') is not True:
        raise ValueError('Selection requires development-only complete validation evidence')
    if (cache.get('schema')!='full-data-inference-cache-v1' or not cache.get('records')
            or any(r['row']['split'] not in ('train','val') for r in cache['records'])):
        raise ValueError('Selection cache must contain only train/val')
    expected=[r for split in ('train','val') for r in read_records(data,'reviewed',split)]
    expected_splits={r['id']:r['split'] for r in expected}
    cached_splits={r['row']['id']:r['row']['split'] for r in cache['records']}
    if len(cached_splits)!=len(cache['records']) or cached_splits!=expected_splits:
        raise ValueError('Selection cache must contain every frozen train/val ID with its fixed split')
    if (cache.get('probability_policy')!=PROBABILITY_POLICY
            or cache.get('preprocessing')!=dict(height=48,padded_width=320,channel_order='bgr')
            or cache.get('annotations_sha256')!=digest(Path(data)/'annotations-snapshot.jsonl')
            or cache.get('frozen_manifest_sha256')!=digest(Path(data)/'frozen-manifest.json')):
        raise ValueError('Validation data/preprocessing/probability contract differs from final runtime')
    if cache.get('inference_sources_sha256')!=cache_source_hashes():
        raise ValueError('Inference source differs from cached model inference')
    model_files={p.name:digest(p) for p in model.iterdir() if p.is_file() and
                 (p.name in ('config.json','preprocessor_config.json') or p.suffix in ('.safetensors','.bin') or p.name.endswith('.index.json'))}
    if cache.get('model_files_sha256')!=model_files:
        raise ValueError('HF model resources differ from cached inference')
    if metrics.get('runtime_sources_sha256')!=runtime_source_hashes():
        raise ValueError('Runtime sources differ from validation decoding')
    predictions=json.loads(predictions_path(variant).read_text())
    for split in ('train','val'):
        split_rows=[canonical_record(r) for r in expected if r['split']==split]
        split_predictions=[p for p in predictions if p.get('split')==split]
        if score_business(split_rows,split_predictions)!=metrics.get(split):
            raise ValueError('Complete validation predictions/metrics mismatch')
    if len(predictions)!=len(expected):raise ValueError('Extra or missing validation predictions')
    if metrics.get('override_sha256') is not None:
        raise ValueError('Explicit corrected-truth final policy is required before selecting overridden metrics')
    if (cache['checkpoint_sha256']!=digest(checkpoint) or cache['characters']!=chars
            or Path(cache['model']).resolve()!=model.resolve()
            or Path(cache['source_data']).resolve()!=Path(data).resolve()
            or metrics['cache_manifest_sha256']!=digest(variant['validation_cache'])):
        raise ValueError('Selected model/data/validation evidence mismatch')
    if (pipeline['color']!=metrics['config'] or pipeline['decoder']['method']!=metrics['method']
            or any(pipeline['decoder'][k]!=metrics[k] for k in ('beam_width','top_k'))):
        raise ValueError('Selected pipeline differs from validation configuration')
    if pipeline['decoder']['method'].startswith('tax_') and pipeline['decoder']['allowed_indices']!=cache['tax_allowed_indices']:
        raise ValueError('Selected constrained vocabulary differs from validation cache')


def wilson95(correct,total):
    if not total:return None
    z=1.959963984540054;p=correct/total;d=1+z*z/total
    center=(p+z*z/(2*total))/d
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/d
    return [max(0.,center-half),min(1.,center+half)]


def final_metrics(rows,predictions,policy):
    ids=[r['id'] for r in rows]
    old=policy['historically_exposed_test_ids'];fresh=policy['newly_held_out_test_ids']
    if (len(ids)!=len(set(ids)) or len(old)!=len(set(old)) or len(fresh)!=len(set(fresh))
            or set(old)&set(fresh) or set(old)|set(fresh)!=set(ids)):
        raise ValueError('Exposure policy must partition every test ID exactly once')
    result={}
    for name,wanted in [('all_test',set(ids)),('historically_exposed',set(old)),('newly_held_out',set(fresh))]:
        metric=score_business([r for r in rows if r['id'] in wanted],
                              [p for p in predictions if p['id'] in wanted])
        metric['accepted_accuracy']=metric['accepted_exact']/metric['n'] if metric['n'] else None
        metric['accepted_accuracy_wilson95']=wilson95(metric['accepted_exact'],metric['n'])
        result[name]=metric
    return result


def evaluate(args):
    payload=load_lock(args.lock);validate_final_inputs(payload)
    variant=payload['variants'][0];validate_selection(variant,payload['data'])
    args.out.mkdir(parents=True,exist_ok=False)
    import cv2
    import torch
    from mps_ocr import load_model
    from mps_resume import verified_digest
    from full_data_predict import predict_image
    from evaluation_data import read_records
    torch.set_num_threads(2)
    model,chars=load_model(Path(variant['model']),'cpu')
    verified_digest(Path(variant['checkpoint']))
    state=torch.load(variant['checkpoint'],map_location='cpu',weights_only=False)
    saved_chars=state.get('contract',{}).get('characters') if state.get('schema')==2 else state.get('characters')
    if saved_chars!=chars:raise ValueError('Final checkpoint vocabulary mismatch')
    model.load_state_dict(state['model'],strict=True);del state;model.to(args.device)
    pipeline=json.loads(Path(variant['pipeline_config']).read_text())
    data=Path(payload['data']);rows=[canonical_record(r) for r in read_records(data,'reviewed','test')]
    policy=json.loads(Path(payload['selection_policy']).read_text())
    # Validate partition before any model inference.
    final_metrics(rows,[dict(id=r['id'],full_text='',answer='',status='error') for r in rows],policy)
    predictions=[];started=time.perf_counter()
    for row in rows:
        try:
            image=cv2.imread(str(data/row['image']))
            if image is None:raise ValueError('Input image unreadable')
            result=predict_image(model,chars,image,row['target_mode'],pipeline,device=args.device)
            pred=dict(id=row['id'],full_text=result['full_text'],answer=result['answer'],
                status=result['status'],full_colors=result['full_colors'],selected_view=result['selected_view'])
        except Exception as exc:
            pred=dict(id=row['id'],full_text='',answer='',status='error',error=type(exc).__name__+': '+str(exc))
        predictions.append(dict(pred,text_truth=row['text'],answer_truth=row['truth_answer'],target_mode=row['target_mode']))
    metrics=final_metrics(rows,predictions,policy)
    # Recheck every locked byte after inference before certifying the report.
    load_lock(args.lock);validate_final_inputs(payload)
    report=dict(metrics,lock_sha256=digest(args.lock),selected_variant=payload['selected_variant'],
        device=args.device,torch=torch.__version__,seconds=time.perf_counter()-started,
        all_rows_included=True,parameters_fitted_on_test=False,
        policy='Strict exact answers; ASCII uppercase; Chinese retained; empty/errors count as failures.')
    (args.out/'predictions.json').write_text(json.dumps(predictions,ensure_ascii=False,indent=2))
    (args.out/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (args.out/'exit-code.txt').write_text('0\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    lock=sub.add_parser('lock')
    for name in ('model','checkpoint','pipeline-config','validation-cache','validation-metrics','data','selection-policy','out'):
        lock.add_argument('--'+name,type=Path,required=True)
    lock.add_argument('--candidate-id',required=True)
    ev=sub.add_parser('evaluate');ev.add_argument('--lock',type=Path,required=True);ev.add_argument('--out',type=Path,required=True)
    ev.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    args=parser.parse_args()
    if args.command=='evaluate':evaluate(args);return
    variant={k:str(getattr(args,k).resolve()) for k in ('model','checkpoint','pipeline_config','validation_cache','validation_metrics')}
    variant['id']=args.candidate_id;validate_selection(variant,args.data)
    payload=dict(purpose=PURPOSE,data=str(args.data.resolve()),selection_policy=str(args.selection_policy.resolve()),
        selected_variant=args.candidate_id,variants=[variant],selection_basis='Complete validation only; final test not evaluated')
    payload['input_files']=[dict(path=str(p),sha256=digest(p)) for p in sorted(required_inputs(payload))]
    validate_final_inputs(payload);seal_lock(args.out,payload)
    print(json.dumps(dict(lock=str(args.out),input_files=len(payload['input_files']))))


if __name__=='__main__':main()
