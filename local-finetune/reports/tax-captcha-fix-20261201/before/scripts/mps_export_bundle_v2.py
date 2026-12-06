"""Export the locked winner as a standalone HF inference bundle and verify it.

Packaging revision 2 adds the optional checkpoint CLI's digest helper dependency.
The locked v1 exporter and its original output remain unchanged.
Training checkpoints and Adam remain in their original versioned runs.
"""
import argparse
import json
import shutil
from pathlib import Path

from experiment_lock import load_lock, digest


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','mps','cuda'],default='mps')
    args=parser.parse_args()
    lock=load_lock(args.lock)
    variant=next(r for r in lock['variants'] if r['id']==lock['selected_variant'])
    args.out.mkdir(parents=True,exist_ok=False)
    import cv2
    import torch
    from mps_ocr import load_model,read_records
    from mps_predict import predict_image
    torch.set_num_threads(2)
    original,characters=load_model(variant['model'],'cpu')
    state=torch.load(variant['checkpoint'],map_location='cpu',weights_only=False)
    source_characters=state.get('contract',{}).get('characters') if state.get('schema')==2 else state.get('characters')
    if characters!=source_characters:raise ValueError('Winner vocabulary mismatch')
    original.load_state_dict(state['model'],strict=True)
    del state
    model_dir=args.out/'model'
    original.save_pretrained(model_dir,safe_serialization=True)
    shutil.copy2(Path(variant['model'])/'preprocessor_config.json',model_dir/'preprocessor_config.json')
    shutil.copy2(variant['color_config'],args.out/'color-config.json')
    shutil.copy2(args.lock,args.out/args.lock.name)
    shutil.copy2(Path(str(args.lock)+'.sha256'),args.out/(args.lock.name+'.sha256'))
    root=Path(__file__).resolve().parents[1]
    source_names=['mps_predict.py','mps_resume.py','mps_ocr.py','ctc_tokens.py','proposals.py','colors.py',
                  'color_experiments_generic.py','color_experiments_localize.py','real_metrics.py','evaluation_data.py']
    (args.out/'scripts').mkdir()
    for name in source_names:shutil.copy2(root/'scripts'/name,args.out/'scripts'/name)
    shutil.copy2(root/'reports/accuracy-goal/requirements-mps-actual.txt',args.out/'requirements-mps-actual.txt')
    restored,restored_characters=load_model(model_dir,'cpu')
    same_tensors=characters==restored_characters and all(torch.equal(value,restored.state_dict()[key]) for key,value in original.state_dict().items())
    if not same_tensors:raise ValueError('HF export changed model tensors or vocabulary')
    original.to(args.device).eval();restored.to(args.device).eval()
    config=json.loads((args.out/'color-config.json').read_text())
    cache={r['id']:r for r in json.loads(Path(variant['validation_cache']).read_text())}
    data=Path(lock['data']);rows=read_records(data,'reviewed','val');comparisons=[]
    for index,row in enumerate(rows):
        image=cv2.imread(str(data/row['image']))
        before=predict_image(original,characters,image,row['target_color'],config,device=args.device,channel_order=variant['channel_order'])
        after=predict_image(restored,characters,image,row['target_color'],config,device=args.device,channel_order=variant['channel_order'])
        keys=['full_text','full_colors','answer','selected_view','status']
        exported_equal=all(before[k]==after[k] for k in keys)
        cached=cache[row['id']]
        cache_equal=all(after[k]==cached[k] for k in ['full_text','full_colors','answer'])
        if 'selected_view' in cached:cache_equal=cache_equal and after['selected_view']==cached['selected_view']
        elif 'view' in cached:cache_equal=cache_equal and after['selected_view']==cached['view']
        if cached.get('status') in ['suggested','needs_review']:cache_equal=cache_equal and after['status']==cached['status']
        comparisons.append(dict(id=row['id'],exported_prediction_equal=exported_equal,cached_batch_prediction_equal=cache_equal))
        if not exported_equal or not cache_equal:raise ValueError('Bundle/CLI/cache prediction mismatch: '+row['id'])
        if index==0:
            shutil.copy2(data/row['image'],args.out/'example.png')
            (args.out/'example-result.json').write_text(json.dumps(after,ensure_ascii=False,indent=2))
            (args.out/'example-info.json').write_text(json.dumps(dict(id=row['id'],split='val',target_color=row['target_color'],truth=row['answer']),ensure_ascii=False,indent=2))
    verification=dict(verified=True,packaging_revision=2,exporter_script_sha256=digest(Path(__file__)),selected_variant=variant['id'],source_checkpoint=variant['checkpoint'],source_checkpoint_sha256=digest(variant['checkpoint']),
        all_model_tensors_bitwise_equal=same_tensors,state_tensors=len(original.state_dict()),
        validation_images=len(rows),validation_predictions=comparisons,device=args.device,
        standalone_hf_model=True,training_optimizer_preserved_at_source=True,
        note='HF weights are inference exports. Resume training from retained versioned PT checkpoints with their contracts; this export is not an Adam conversion.')
    (args.out/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2))
    (args.out/'provenance.json').write_text(json.dumps(dict(variant=variant,selection_lock_sha256=digest(args.lock),
        preprocessing=dict(channel_order=variant['channel_order'],height=48,padded_width=320,normalization='value / 127.5 - 1',right_padding=0),
        training_checkpoint_is_included=False,training_checkpoint_retained=variant['checkpoint'],
        tested_device=args.device,cuda_multi_gpu_tested=False),ensure_ascii=False,indent=2))
    (args.out/'使用说明.txt').write_text(f'''验证码识别推理包

在本目录使用已安装依赖的Python运行：
python scripts/mps_predict.py --model model --color-config color-config.json --image example.png --target-color {rows[0]['target_color']} --device mps

example-info.json记录示例的原始目标颜色；对其它图片把--image和--target-color改为实际值。
Mac使用--device mps；CPU使用cpu。CUDA参数入口已提供，四卡训练尚未在本机实测。
输入为原始彩色验证码。输出包括完整文字、逐字颜色和指定颜色答案。
suggested是待人工审核的草稿；空答案或缺失遮罩返回needs_review，置信度不是实际正确概率。
本包无需原官方预训练文件目录；model目录已包含微调后的safetensors、配置和字表。
requirements-mps-actual.txt记录本机环境；CUDA机器需要匹配其驱动的PyTorch构建。
完整Adam和训练状态仍保留于provenance.json记录的原始PT检查点，不以推理导出替代训练恢复。
验证成绩来自反复开发的22图；59图属于已曝光历史参考，均不是新独立盲测。
''')
    load_lock(args.lock)
    files=[p for p in args.out.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    manifest=[dict(path=p.relative_to(args.out).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(files)]
    (args.out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    (args.out/'SHA256SUMS.txt').write_text(''.join(r['sha256']+'  '+r['path']+'\n' for r in manifest))
    print(json.dumps(dict(bundle=str(args.out),selected_variant=variant['id'],verified=True,validation_images=len(rows)),ensure_ascii=False))
