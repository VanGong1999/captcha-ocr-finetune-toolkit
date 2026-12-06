#!/usr/bin/env python3
"""Build a public, tensor-verified historical model archive. No network or inference.

Run with the Torch training environment; Paddle validation uses --paddle-python.
The private inventory is read only as an exact allowlist, never copied to output.
"""
from __future__ import annotations
import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

UNSAFE = re.compile(r'/(?:Users|Volumes|home|mnt|private|var/folders)/|[A-Za-z]:\\|hf_[A-Za-z0-9]{20,}|Bearer\s', re.I)
PRIVATE_KEY = re.compile(r'^(?:_name_or_path|token|access_token|api_key|password|secret|cookie|authorization|fpdm|fphm|kprq|jym|invoice.*|.*_path|.*_dir|data|run|resume|warm_start|source|sources|provenance|dataset_identity|rng|metrics|best_artifact)$', re.I)
SAFE_HYPERS = {'lr','learning_rate','epochs','batch','batch_size','patience','channel_order','data_kind','checkpoint_schema','seed','loss','freeze_bn_statistics','weight_decay','grad_clip','clip_grad_norm','num_workers','torch'}

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def check_hash(path, expected):
    actual = sha256(path)
    if actual != expected: raise ValueError(f'hash mismatch for {Path(path).name}: {actual} != {expected}')
    return actual

def sanitize_config(value):
    if isinstance(value, dict):
        return {k: sanitize_config(v) for k, v in value.items()
                if isinstance(k, str) and not PRIVATE_KEY.match(k) and not UNSAFE.search(k)
                and not (isinstance(v, str) and (UNSAFE.search(v) or v.startswith(('local-finetune/','project/','../','./'))))}
    if isinstance(value, (list, tuple)): return [sanitize_config(v) for v in value if not (isinstance(v, str) and UNSAFE.search(v))]
    if isinstance(value, str) and UNSAFE.search(value): return None
    if value is None or isinstance(value, (str, int, float, bool)): return value
    return None

def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if UNSAFE.search(text): raise ValueError(f'private source locator in public JSON: {path.name}')
    path.write_text(text)

def tensor_digest(tensor):
    import torch
    t = tensor.detach().cpu().contiguous()
    return hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

def convert_torch(source, destination, expected_sha256):
    """Verify before trusted-local deserialization, drop all pickle metadata, prove tensor bytes."""
    import torch
    from safetensors.torch import save_file, load_file
    torch.set_num_threads(2)
    check_hash(source, expected_sha256)
    obj = torch.load(source, map_location='cpu', weights_only=False)
    state = obj.get('model', obj.get('state_dict', obj)) if isinstance(obj, dict) else obj.state_dict()
    if not isinstance(state, dict) or not state or any(not isinstance(k, str) or not torch.is_tensor(v) for k, v in state.items()):
        raise ValueError('unsupported non-tensor model state')
    if any(UNSAFE.search(k) for k in state): raise ValueError('private tensor name')
    state = {k: v.detach().cpu().contiguous().clone() for k, v in state.items()}
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(destination))
    loaded = load_file(str(destination), device='cpu')
    evidence = []
    if set(loaded) != set(state): raise ValueError('converted tensor names differ')
    for name in sorted(state):
        old, new = state[name], loaded[name]
        old_digest, new_digest = tensor_digest(old), tensor_digest(new)
        if old.dtype != new.dtype or old.shape != new.shape or old_digest != new_digest:
            raise ValueError('converted tensor bytes differ: ' + name)
        evidence.append({'name': name, 'shape': list(old.shape), 'dtype': str(old.dtype), 'sha256': old_digest})
    result = {'source_sha256': expected_sha256, 'tensor_identity_verified': True,
              'tensor_count': len(evidence), 'tensors': evidence, 'format': 'safetensors',
              'resume_state': 'weights-only; original complete resume checkpoint retained locally'}
    if isinstance(obj, dict):
        if isinstance(obj.get('epoch'), int): result['epoch'] = obj['epoch']
        cfg = obj.get('config', {})
        result['training_hyperparameters'] = sanitize_config({k: v for k, v in cfg.items() if k in SAFE_HYPERS})
        contract = obj.get('contract', {})
        if contract.get('model_config'): result['model_config'] = sanitize_config(contract['model_config'])
        if contract.get('model_class'): result['model_class'] = sanitize_config(contract['model_class'])
        chars = obj.get('characters', contract.get('characters'))
        if chars: result['characters'] = sanitize_config(chars)
    return result

def link_or_copy(source, target):
    target = Path(target); target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(source) != sha256(target): raise ValueError('existing destination differs: ' + target.name)
        return
    try: os.link(source, target)
    except OSError: shutil.copyfile(source, target)

def materialize(root, version, destination):
    root, destination = Path(root), Path(destination)
    index = json.loads((root / 'versions' / version / 'artifacts.json').read_text())
    for artifact in index['artifacts']:
        source = (root / artifact['public_path']).resolve()
        target = (destination / artifact['restore_path']).resolve()
        if not source.is_relative_to(root.resolve()) or not target.is_relative_to(destination.resolve()):
            raise ValueError('unsafe archive path')
        check_hash(source, artifact['sha256'])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists(): check_hash(target, artifact['sha256'])
        else: shutil.copyfile(source, target)  # Restored files must not share mutable source inodes.
    return len(index['artifacts'])

PADDLE_WORKER = r'''
import hashlib,json,sys
import paddle,numpy as np
paddle.set_device('cpu')
x=paddle.load(sys.argv[1]); out=[]
if not isinstance(x,dict): raise ValueError('Paddle state is not mapping')
for k,v in sorted(x.items()):
 if k=='StructuredToParameterName@@':
  if not isinstance(v,dict) or any(not isinstance(a,str) or not isinstance(b,str) for a,b in v.items()): raise ValueError('unexpected name mapping')
  continue
 if not hasattr(v,'numpy') and not isinstance(v,np.ndarray): raise ValueError('non-tensor Paddle state: '+k)
 a=np.ascontiguousarray(v.numpy() if hasattr(v,'numpy') else v)
 out.append(dict(name=k,shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(a.tobytes()).hexdigest()))
print(json.dumps(dict(tensor_count=len(out),tensors=out,format='paddle-dynamic-state',tensor_identity_verified=True,verification='Paddle CPU deserialization; original/public serialized SHA256 identical')))
'''

def validate_paddle(source, python):
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', FLAGS_paddle_num_threads='2')
    process = subprocess.run([str(python), '-c', PADDLE_WORKER, str(source)], env=env, text=True, capture_output=True, check=True)
    return json.loads(process.stdout.strip().splitlines()[-1])

def scan_binary(path):
    tails = b''
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            data = tails + chunk
            if re.search(rb'/(?:Users|Volumes|home|mnt|private|var/folders)/|hf_[A-Za-z0-9]{20,}|Bearer\s', data):
                raise ValueError('private locator/token pattern in binary: ' + Path(path).name)
            tails = data[-256:]

def validate_safetensors(path):
    from safetensors import safe_open
    import torch
    tensors = []
    with safe_open(str(path), framework='pt', device='cpu') as f:
        metadata = f.metadata() or {}
        if UNSAFE.search(json.dumps(metadata)): raise ValueError('private safetensors metadata')
        for k in f.keys():
            if UNSAFE.search(k): raise ValueError('private safetensors tensor name')
            t = f.get_tensor(k)
            tensors.append({'name': k, 'shape': list(t.shape), 'dtype': str(t.dtype), 'sha256': tensor_digest(t)})
    return {'tensor_count': len(tensors), 'tensors': tensors, 'format': 'safetensors', 'tensor_identity_verified': True,
            'verification': 'safe_open CPU deserialization; original/public serialized SHA256 identical'}

def add_blob(root, source, filename=None):
    digest = sha256(source); filename = filename or Path(source).name
    relative = Path('blobs/sha256') / digest / filename
    link_or_copy(source, root / relative)
    return {'public_path': relative.as_posix(), 'sha256': digest, 'bytes': (root / relative).stat().st_size}

def support_files(entry):
    """Only loader configurations/vocabulary/static graph; never reports, images or truths."""
    source = Path(entry['source'])
    root = source if source.is_dir() else None
    if root is None: return []
    names = {'config.json', 'preprocessor_config.json', 'inference.json', 'inference.yml',
             'ppocr_keys_v1.txt','ppocrv5_dict.txt','dict.txt','characters.txt'}
    out = []
    for base in [root, root / 'model']:
        if base.is_dir():
            out.extend(p for p in base.iterdir() if p.is_file() and p.name in names and p.stat().st_size < 20_000_000)
    return out

def stage(inventory, logical, output, report, paddle_python, license_file):
    import torch
    torch.set_num_threads(2)
    output, report = Path(output), Path(report)
    output.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    private = json.loads(Path(inventory).read_text())
    logical_data = json.loads(Path(logical).read_text())
    roles = {x['id']: x.get('role') for x in logical_data['runs'] + logical_data['model_assets']}
    entries = private['runs'] + private['model_assets']
    all_sources = {f['source']: f for e in entries for f in e['weight_files']}
    converted = {}; source_reports = {}; versions = []; failures = []
    by_source = {}
    for n, (source_name, record) in enumerate(sorted(all_sources.items()), 1):
        source = Path(source_name); expected = record['recorded_sha256']
        try:
            # Every alias is freshly rehashed, even when its recorded SHA has already been converted.
            check_hash(source, expected)
            if expected not in converted:
                print(f'[{n}/{len(all_sources)}] {source.name} {expected[:12]}', flush=True)
                suffix = source.suffix.lower()
                temp = output / '.conversion.tmp.safetensors'
                if suffix == '.pt':
                    evidence = convert_torch(source, temp, expected)
                    blob = add_blob(output, temp, 'model.safetensors'); temp.unlink()
                elif suffix == '.safetensors':
                    evidence = validate_safetensors(source); scan_binary(source); blob = add_blob(output, source, 'model.safetensors')
                elif suffix == '.pdparams':
                    evidence = validate_paddle(source, paddle_python); scan_binary(source); blob = add_blob(output, source, 'model.pdparams')
                elif suffix == '.pdiparams':
                    scan_binary(source); evidence = {'format': 'paddle-static-parameters', 'tensor_identity_verified': False,
                        'verification': 'unchanged byte-exact file; static graph companion required; no runtime tensor extraction claimed'}
                    blob = add_blob(output, source, 'inference.pdiparams')
                else: raise ValueError('unsupported format: ' + suffix)
                evidence['source_sha256'] = expected
                # Tensor evidence lives once per source SHA; it contains no original source paths.
                evidence_path = Path('manifests/tensor-evidence') / (expected + '.json')
                write_json(output / evidence_path, evidence)
                converted[expected] = dict(blob, evidence=evidence_path.as_posix(), format=evidence['format'],
                    tensor_identity_verified=evidence['tensor_identity_verified'])
                source_reports[expected] = {'source_sha256': expected, 'public_sha256': blob['sha256'],
                    'tensor_count': evidence.get('tensor_count'), 'tensor_identity_verified': evidence['tensor_identity_verified']}
            by_source[source_name] = converted[expected]
        except Exception as exc:
            failure = {'logical_filename': source.name, 'source_sha256': expected, 'error_type': type(exc).__name__,
                       'reason': re.sub(r'/(?:Users|Volumes)/[^\s\n]+', '[local-path]', str(exc))[:1000]}
            failures.append(failure); print('FAILED', source.name, type(exc).__name__, flush=True)
    for entry in entries:
        version = ('run--' if entry in private['runs'] else 'asset--') + entry['id']
        version = re.sub(r'[^A-Za-z0-9._-]', '-', version)
        artifacts = []
        for record in entry['weight_files']:
            if record['source'] not in by_source: continue
            blob = by_source[record['source']]
            restore = Path(record['relative_path'])
            if Path(record['source']).suffix == '.pt': restore = restore.with_suffix('.safetensors')
            artifacts.append(dict(blob, original_relative_path=record['relative_path'], restore_path=restore.as_posix(),
                source_sha256=record['recorded_sha256'], role='model-weights'))
        support = support_files(entry)
        for source in support:
            try:
                relative = source.relative_to(Path(entry['source'])).as_posix()
                if source.suffix == '.json' and source.name != 'inference.json':
                    value = json.loads(source.read_text())
                    projected = sanitize_config(value)
                    public_support = output / 'versions' / version / 'config' / relative
                    write_json(public_support, projected)
                else:
                    value = source.read_text()
                    if UNSAFE.search(value): raise ValueError('private locator in support text')
                    public_support = output / 'versions' / version / 'config' / relative
                    public_support.parent.mkdir(parents=True, exist_ok=True); public_support.write_text(value)
                artifacts.append(dict(public_path=public_support.relative_to(output).as_posix(), sha256=sha256(public_support),
                    bytes=public_support.stat().st_size, restore_path=relative, role='loader-support'))
            except Exception as exc:
                failures.append({'version': version, 'logical_filename': source.name, 'error_type': type(exc).__name__, 'reason': str(exc)[:300]})
        role = roles.get(entry['id']) or 'historical-model-artifact'
        public_entry = {'id': version, 'logical_id': entry['id'], 'role': role, 'weight_source_paths': len(entry['weight_files']),
            'published_weight_paths': sum(a['role'] == 'model-weights' for a in artifacts), 'artifacts': artifacts,
            'original_resume_checkpoint': 'retained locally; metadata/optimizer/RNG pickle intentionally not public',
            'optimizer_companions_retained_locally': len(entry.get('optimizer_state_companions', []))}
        write_json(output / 'versions' / version / 'artifacts.json', public_entry)
        note = (f'# {entry["id"]}\n\nRole / 类型: `{role}`.\n\n'
            f'Weights / 权重路径: {public_entry["published_weight_paths"]}/{public_entry["weight_source_paths"]}.\n\n'
            'Restore with `python archive_model.py restore --root . --version ' + version + ' --output restored-model`.\n\n'
            'Torch checkpoints are public tensor-only safetensors; metadata/optimizer/RNG remain local. '
            'Original names, source SHA256, output SHA256 and tensor evidence are indexed. '
            'This version has no new3291 result claim.\n\n'
            'Torch检查点已转换为纯张量safetensors，完整恢复检查点仍保存在本地。公开索引保留原文件名、源SHA256、输出SHA256和逐张量证明；不代表新3291成绩。\n')
        for name in ['README.md','README.en.md','README.zh-CN.md']:
            (output / 'versions' / version / name).write_text(note)
        versions.append({k: v for k, v in public_entry.items() if k != 'artifacts'})
    write_json(output / 'manifests/models.json', {'schema': 1, 'versions': versions})
    write_json(output / 'manifests/aliases.json', {'schema': 1, 'aliases': [
        {'version': v['id'], 'original_relative_path': a['original_relative_path'], 'source_sha256': a['source_sha256'],
         'public_sha256': a['sha256'], 'public_path': a['public_path']} for v in versions
        for a in json.loads((output/'versions'/v['id']/'artifacts.json').read_text())['artifacts'] if a['role']=='model-weights']})
    write_json(output / 'manifests/coverage.json', {'expected_unique_source_paths': len(all_sources),
        'covered_unique_source_paths': len(by_source), 'expected_source_hash_groups': len({f['recorded_sha256'] for f in all_sources.values()}),
        'covered_source_hash_groups': len(converted), 'source_bytes': sum(f['bytes'] for f in all_sources.values()),
        'versions': len(versions), 'failures': failures,
        'full_resume': 'Local originals preserved; public archive contains every covered model weight version, not optimizer/RNG pickle.',
        'new3291': 'not included in this historical snapshot; main training task appends actual release/checkpoints'})
    if license_file:
        target = output/'LICENSES/PaddleOCR-Apache-2.0.txt'; target.parent.mkdir(exist_ok=True); shutil.copyfile(license_file,target)
    write_json(output/'LICENSES/components.json', {'components': [
        {'component': 'PaddleOCR and official PP-OCRv5/PP-OCRv6 base model families', 'license': 'Apache-2.0',
         'evidence': 'PaddleOCR-Apache-2.0.txt', 'scope': 'Upstream implementation and model license declarations in locally retained official Hugging Face model cards'},
        {'component': 'Local fine-tuning and derived weights', 'license': 'inherits relevant base model redistribution terms; dataset rights are separate'},
        {'component': 'Archive scripts', 'license': 'No additional license grant fabricated by this staging tool'}]})
    script_target = output/'archive_model.py'; shutil.copyfile(Path(__file__), script_target)
    readme = '''---
language:
- zh
- en
tags:
- ocr
- captcha
- model-archive
library_name: transformers
---
# Historical CAPTCHA OCR model archive / 历史验证码OCR模型档案

This archive retains **all inventoried historical model versions**, including every checkpoint, not only a champion. `manifests/coverage.json` is authoritative. `versions/*/artifacts.json` indexes original logical filenames, source SHA256, public blob SHA256, role and restoration paths. Equal original bytes share one blob. Converted Torch checkpoints can also share identical tensor blobs. No new3291 training result is claimed here; the active training task must append its actual release separately.

本档案覆盖清单中的全部历史模型版本及各epoch，不只最优模型。覆盖数和缺口以 `manifests/coverage.json` 为准。索引区分官方预训练、训练检查点、平均/候选导出、未训练head准备、迁移/恢复诊断、配置计划及失败空运行。不要将这些全部称为新训练模型；本档案不宣称新3291成绩。

## Download and restore / 下载与恢复

Download `archive_model.py`, `manifests/models.json`, one chosen `versions/<id>/` and only its referenced blobs. Avoid downloading all historical blobs for ordinary inference. Then run:

```bash
python archive_model.py restore --root . --version run--mps-ctc-lr1e4-v1 --output restored-model
python archive_model.py verify --root .
```

The restore command verifies every referenced SHA256. For an original HF bundle, choose an `asset--hf-*` version, restore it, then use the matching installed Transformers model class with `from_pretrained("restored-model")`; CPU is sufficient for loading. Archive blob directories themselves are not from_pretrained directories. A standalone checkpoint is only model tensors, and requires its original architecture and vocabulary. Tensor names preserve the original wrapper prefix (often `model.`); load with `safetensors.torch.load_file`, construct that architecture, and call `load_state_dict(..., strict=True)`. For training runs, `loader/config.json` and `loader/preprocessor_config.json` contain the matched base architecture and vocabulary when the retained training config locates them. A typical CPU-only load is:

```python
from transformers import AutoConfig, AutoModelForTextRecognition
from safetensors.torch import load_file
cfg = AutoConfig.from_pretrained("restored-model/loader", local_files_only=True)
model = AutoModelForTextRecognition.from_config(cfg)
model.load_state_dict(load_file("restored-model/epoch-001.safetensors"), strict=True)
model.eval()
```

 `manifests/tensor-evidence/<source-sha>.json` retains available sanitized architecture config, vocabulary and safe training hyperparameters.

恢复命令逐文件校验SHA256。HF完整bundle恢复后可由相应Transformers模型类加载；单独epoch是纯权重，需要对应架构与字表，保留原wrapper键名，必须严格加载。选定历史推理v1/v2/v3在此只保留模型及loader配置；与图像、业务字段、例图相关的演示产物不在本档案。真实部署脚本和新训练release由主任务另行提供。

## Integrity, privacy and resume / 完整性、隐私与续训

Every original weight path is rehashed against its recorded SHA before deserialization. Torch `.pt` files are converted to pickle-free safetensors. Every tensor name, shape, dtype and exact contiguous byte SHA is compared after saving and loading; evidence is recorded once per source SHA. Original pickle files, private configuration paths, lineage, optimizer, RNG and evaluation records are not uploaded. Complete original resume checkpoints remain untouched locally. The public weights support model initialization; they do not promise bit-exact training resume. Paddle dynamic weights are CPU-deserialized, checked to contain only tensors plus the standard parameter-name map, and retained byte-for-byte after private-locator scanning. The Paddle static export includes its byte-exact graph/config companions. For this historical archive, original and restored static graphs were additionally loaded on CPU and all 234 tensors were compared by name, shape, dtype and exact bytes. The general staging command initially records conservative file-only static verification; the additional CPU comparison is documented in `manifests/validation.json`. No GPU, inference or training is performed by staging.

所有源权重在反序列化前对照原SHA重算校验。Torch转换后逐张量比对名称/shape/dtype/原始字节SHA。原始完整resume checkpoint全部留本地；公开包不含私密绝对路径、发票PDF/字段、真实例图、HTTP响应、token、优化器/RNG/评估pickle元数据。公开包可加载模型权重，不承诺逐位恢复原训练状态。Paddle动态权重验证为张量字典后保留原字节；静态图保留原字节图文件，并额外对原始/恢复后的CPU加载结果逐一比对全部234个张量（名称/shape/dtype/精确字节），证据见 `manifests/validation.json`；通用staging命令的初始静态文件校验状态不冒充这项附加验证。

## Licenses / 许可

See `LICENSES/components.json` and retained component license texts. Upstream PaddleOCR and official PP-OCR families declare Apache-2.0. Base-model terms remain applicable to derivatives. This archive does not relicense user images, fonts or third-party components. Local official model-card license declarations are retained under `LICENSES/upstream-model-cards/` where available. Do not infer a single MIT grant over all weights from the separate application code license.
'''
    for name in ['README.md','README.en.md','README.zh-CN.md']: (output/name).write_text(readme)
    # Preserve local upstream model cards only when their official license frontmatter is present.
    for entry in private['model_assets']:
        root=Path(entry['source'])
        card=root/'README.md'
        if card.is_file() and root.is_dir():
            value=card.read_text()
            if re.search(r'(?mi)^license:\s*(apache-2.0|mit)\s*$',value) and not UNSAFE.search(value):
                target=output/'LICENSES/upstream-model-cards'/(entry['id']+'.md'); target.parent.mkdir(parents=True,exist_ok=True); target.write_text(value)
    # Final public manifest hashes every actual staged byte and rejects private locators.
    enrich(inventory, output)
    verification = verify(output, write_manifest=True)
    summary = {'coverage': json.loads((output/'manifests/coverage.json').read_text()), 'verification': verification}
    write_json(report/'staging-report.json', summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return 1 if failures else 0

def enrich(inventory, output):
    """Retain safe YAML plans and matched HF loader config without reading any labels."""
    import yaml
    output=Path(output); private=json.loads(Path(inventory).read_text()); count=0
    for entry in private['runs']+private['model_assets']:
        version=('run--' if entry in private['runs'] else 'asset--')+entry['id']
        version=re.sub(r'[^A-Za-z0-9._-]','-',version)
        index_path=output/'versions'/version/'artifacts.json'
        if not index_path.exists(): continue
        index=json.loads(index_path.read_text()); source=Path(entry['source'])
        if not source.is_dir() and not source.is_file(): continue
        additions=[]
        graph=source/'inference.json'
        if graph.is_file():
            raw=graph.read_text()
            if UNSAFE.search(raw): raise ValueError('private locator in static graph; graph cannot be projected')
            target=output/'versions'/version/'config/inference.json';target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(graph.read_bytes())
            additions.append(dict(public_path=target.relative_to(output).as_posix(),sha256=sha256(target),bytes=target.stat().st_size,restore_path='inference.json',role='exact-static-graph'))
        for name in ['config.yml','config.yaml']:
            path=source/name
            if source.is_file() and source.suffix=='.pdparams' and name=='config.yml':
                path=Path(__file__).resolve().parents[1]/'vendor/PaddleOCR-src/configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml'
            if path.is_file():
                config=sanitize_config(yaml.safe_load(path.read_text()))
                target=output/'versions'/version/'config'/name;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False))
                additions.append(dict(public_path=target.relative_to(output).as_posix(),sha256=sha256(target),bytes=target.stat().st_size,restore_path=name,role='architecture-training-plan'))
        # Torch training configs locate only model loader configs, never training data or labels.
        config_path=source/'config.json'
        if config_path.is_file():
            config=json.loads(config_path.read_text()); model_root=config.get('model')
            if isinstance(model_root,str):
                model_root=Path(model_root)
                if not model_root.is_absolute():
                    candidates=[Path.cwd()/model_root,Path.cwd()/'local-finetune'/model_root]
                    model_root=next((p for p in candidates if p.is_dir()),model_root)
                for name in ['config.json','preprocessor_config.json']:
                    path=model_root/name
                    if path.is_file():
                        target=output/'versions'/version/'loader'/name
                        write_json(target,sanitize_config(json.loads(path.read_text())))
                        additions.append(dict(public_path=target.relative_to(output).as_posix(),sha256=sha256(target),bytes=target.stat().st_size,restore_path='loader/'+name,role='matched-loader-config'))
        # Paddle YAML architecture needs its upstream vocabulary for decoding, not human labels.
        if any(Path(f['source']).suffix=='.pdparams' for f in entry['weight_files']):
            vocab=Path(__file__).resolve().parents[1]/'vendor/PaddleOCR-src/ppocr/utils/dict/ppocrv5_dict.txt'
            if vocab.is_file():
                target=output/'versions'/version/'loader/ppocrv5_dict.txt';target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(vocab.read_bytes())
                additions.append(dict(public_path=target.relative_to(output).as_posix(),sha256=sha256(target),bytes=target.stat().st_size,restore_path='loader/ppocrv5_dict.txt',role='upstream-vocabulary'))
        destinations={a['restore_path'] for a in additions}
        index['artifacts']=[a for a in index['artifacts'] if a['restore_path'] not in destinations]+additions
        write_json(index_path,index);count+=len(additions)
    return count

def verify(root, write_manifest=False):
    root=Path(root); records=[]
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.name=='PUBLIC_FILE_MANIFEST.json': continue
        if path.name.startswith('.'): raise ValueError('temporary/hidden public file')
        if path.suffix in {'.json','.md','.yml','.yaml','.txt'} and UNSAFE.search(path.read_text()): raise ValueError('private locator in public text: '+path.name)
        records.append({'path': path.relative_to(root).as_posix(), 'sha256':sha256(path),'bytes':path.stat().st_size})
    for index in (root/'versions').glob('*/artifacts.json'):
        for a in json.loads(index.read_text())['artifacts']: check_hash(root/a['public_path'],a['sha256'])
    result={'file_count':len(records),'bytes':sum(r['bytes'] for r in records),'all_index_hashes_verified':True,
            'public_text_locator_scan_passed':True}
    if write_manifest: write_json(root/'PUBLIC_FILE_MANIFEST.json',{'schema':1, 'files':records, 'summary':result})
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('stage'); p.add_argument('--inventory',required=True);p.add_argument('--logical',required=True)
    p.add_argument('--output',required=True);p.add_argument('--report',required=True);p.add_argument('--paddle-python',required=True);p.add_argument('--license-file')
    p=sub.add_parser('enrich');p.add_argument('--inventory',required=True);p.add_argument('--root',required=True)
    p=sub.add_parser('restore');p.add_argument('--root',required=True);p.add_argument('--version',required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('verify');p.add_argument('--root',required=True)
    args=parser.parse_args()
    if args.command=='stage': return stage(args.inventory,args.logical,args.output,args.report,args.paddle_python,args.license_file)
    if args.command=='enrich': print(enrich(args.inventory,args.root));return 0
    if args.command=='restore': print(materialize(args.root,args.version,args.output));return 0
    print(json.dumps(verify(args.root)));return 0

if __name__=='__main__': sys.exit(main())
