"""Isolated PP-OCRv6 medium-config CPU export and one-step capability probe.

No validation/test, network, GPU, registration, promotion, or resume operations.
TRAIN full texts come only from the original TRAIN split file, whose bytes are
unchanged in colorfix-v2 (the correction changes colors/target answer only).
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import string
import sys
import time

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

REVISION = '024cad6a831de75c2c3c26e711ba8c4a82ccd24b'
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def files(path):
    return {str(p.relative_to(path)): sha(p) for p in sorted(path.rglob('*')) if p.is_file()}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--vocabulary', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--probe-out', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--lr', type=float, default=1e-5)
    a = p.parse_args()
    for key in ('model', 'data', 'vocabulary', 'out', 'probe_out', 'report'):
        setattr(a, key, getattr(a, key).resolve())
    if a.out.exists() or a.probe_out.exists():
        raise FileExistsError('export and probe destinations must be new')
    if not str(a.out).startswith('/path/to/external-volume/') or not str(a.probe_out).startswith('/path/to/external-volume/'):
        raise ValueError('sizeable outputs must be on SSD')
    a.report.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    import torch
    import transformers
    from transformers import AutoModelForTextRecognition
    from domain_head_candidate import slice_linear, validate_characters
    from mps_ocr import prepare_image, freeze_bn
    from ctc_tokens import encode_texts
    import cv2
    import numpy as np
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.random.default_generator.manual_seed(20261201)
    np.random.seed(20261201)
    source_files = files(a.model)
    processor = json.loads((a.model / 'preprocessor_config.json').read_text())
    chars = processor['character_list']
    validate_characters(chars)
    original_config = json.loads((a.model / 'config.json').read_text())
    if original_config['model_type'] != 'pp_ocrv6_small_rec' or original_config['hidden_size'] != 192:
        raise ValueError('this helper is bound to pinned V6 medium configuration')
    # Read only TRAIN full labels/images, never a mixed split manifest/snapshot.
    train_file = a.data / 'train.txt'
    train = []
    for line in train_file.read_text().splitlines():
        image, text = line.split('\t', 1)
        if not image.startswith('images/') or not text:
            raise ValueError('invalid TRAIN record')
        train.append(dict(id=Path(image).stem, image=image, text=text))
    if len({r['id'] for r in train}) != len(train):
        raise ValueError('duplicate TRAIN ids')
    public = set(a.vocabulary.read_text().replace('\r', '').replace('\n', ''))
    train_chars = set(''.join(r['text'] for r in train))
    if train_chars - set(chars[1:]):
        raise ValueError('TRAIN characters absent from source')
    requested = public | train_chars | set(string.ascii_letters + string.digits)
    keep = [0] + [i for i, c in enumerate(chars[1:], 1) if c in requested]
    load_start = time.perf_counter()
    model = AutoModelForTextRecognition.from_pretrained(str(a.model), local_files_only=True, dtype='auto').cpu()
    if type(model).__name__ != 'PPOCRV6SmallRecForTextRecognition':
        raise ValueError('unexpected V6 model implementation')
    if not isinstance(model.head.head, torch.nn.Linear) or model.head.head.out_features != len(chars):
        raise ValueError('unsupported final raw linear head')
    if model.config.head_out_channels != len(chars):
        raise ValueError('head/config/vocabulary mismatch')
    load_seconds = time.perf_counter() - load_start
    source_state = model.state_dict()
    old_head = model.head.head
    model.head.head = slice_linear(old_head, keep)
    model.config.head_out_channels = len(keep)
    selected_chars = [chars[i] for i in keep]
    processor['character_list'] = selected_chars
    a.out.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(a.out)
    write(a.out / 'preprocessor_config.json', processor)
    reload_start = time.perf_counter()
    reloaded = AutoModelForTextRecognition.from_pretrained(str(a.out), local_files_only=True, dtype='auto').cpu()
    actual = reloaded.state_dict()
    head_keys = {'head.head.weight', 'head.head.bias'}
    if set(source_state) != set(actual):
        raise ValueError('export state key mismatch')
    for key in source_state:
        expected = source_state[key][keep] if key in head_keys else source_state[key]
        if expected.dtype != actual[key].dtype or not torch.equal(expected, actual[key]):
            raise ValueError('source-to-reload tensor mismatch: ' + key)
    if json.loads((a.out / 'preprocessor_config.json').read_text())['character_list'] != selected_chars:
        raise ValueError('export vocabulary order mismatch')
    if reloaded.config.head_out_channels != len(keep):
        raise ValueError('export config mismatch')
    reloaded_state = reloaded.state_dict()
    if set(model.state_dict()) != set(reloaded_state) or any(not torch.equal(t, reloaded_state[k]) for k, t in model.state_dict().items()):
        raise ValueError('full export reload parity mismatch')
    reload_seconds = time.perf_counter() - reload_start
    implementation = Path(inspect.getsourcefile(type(reloaded))).resolve()
    helper_sources = [ROOT / 'scripts' / name for name in ('domain_head_candidate.py', 'mps_train.py', 'mps_ocr.py', 'ctc_tokens.py')]
    metadata = dict(schema='v6-domain-pretrained-probe-v1', candidate_only=True, enabled=False,
        source_model=str(a.model), source_hf_revision=REVISION, revision_provenance='operator-pinned source directory; no network access',
        source_hf_sha256=source_files, source_config=original_config,
        source_classes=len(chars), candidate_classes=len(keep), dropped_classes=len(chars)-len(keep),
        source_character_list_sha256=json_hash(chars), candidate_character_list_sha256=json_hash(selected_chars),
        source_character_list=chars, candidate_character_list=selected_chars,
        keep_index_mapping=[dict(new_index=j, original_index=i, character=chars[i]) for j, i in enumerate(keep)],
        class_selection=dict(public_vocabulary=str(a.vocabulary), public_vocabulary_sha256=sha(a.vocabulary),
            train_source=str(train_file), train_source_sha256=sha(train_file), train_records=len(train),
            train_label_text_sha256=json_hash([[r['id'], r['text']] for r in train]),
            train_hash_format='UTF-8 compact JSON ordered [[id,text],...] in train.txt order',
            requested_characters_absent_from_source=sorted(requested-set(chars[1:])),
            sources='blank 0 plus public vocabulary, original TRAIN full-text characters, ASCII letters/digits; original class order',
            mixed_annotation_snapshot_opened=False, validation_labels_opened=False, test_labels_opened=False),
        implementation=dict(class_name=type(reloaded).__name__, source_path=str(implementation), source_sha256=sha(implementation),
            helper_sources_sha256={str(f): sha(f) for f in helper_sources}, raw_logit_hook='head.head'),
        verification=dict(blank_index=0, blank_character=repr(chars[0]), exact_selected_linear_rows=True,
            exact_selected_bias_rows=True, exact_all_nonhead_tensors=True, exact_full_state_reload=True,
            exact_state_keys_shapes_dtypes=True, source_files_unchanged=files(a.model)==source_files),
        device='cpu', torch_threads=2, torch=torch.__version__, transformers=transformers.__version__,
        timing=dict(load_seconds=load_seconds, reload_parity_seconds=reload_seconds),
        limitations='Operator capability smoke only. No training accuracy/performance, validation score, promotion, or optimizer resume claim.')
    write(a.out / 'domain-head-metadata.json', metadata)
    exported_files = files(a.out)
    del model, source_state, actual, old_head, reloaded_state
    import gc
    gc.collect()
    # Choose deterministic TRAIN-only mix including CJK; do not score recognition.
    cjk = [r for r in train if any('\u4e00' <= c <= '\u9fff' for c in r['text'])]
    ascii_rows = [r for r in train if all(ord(c) < 128 for c in r['text'])]
    chosen = cjk[:4] + ascii_rows[:4]
    if len(chosen) != 8 or not cjk:
        raise ValueError('need eight TRAIN examples including CJK')
    arrays = []
    images = []
    for row in chosen:
        path = a.data / row['image']
        pixels = cv2.imread(str(path))
        if pixels is None:
            raise ValueError('missing TRAIN image')
        arrays.append(prepare_image(pixels, 'bgr')[0])
        images.append(dict(**row, file_sha256=sha(path), original_shape=list(pixels.shape)))
    inputs = torch.from_numpy(np.stack(arrays)).to('cpu')
    targets, lengths = encode_texts([r['text'] for r in chosen], selected_chars)
    captured = {}
    handle = reloaded.head.head.register_forward_hook(lambda module, args, out: captured.update(raw_logits=out))
    reloaded.train()
    freeze_bn(reloaded)
    optimizer = torch.optim.AdamW(reloaded.parameters(), lr=a.lr, weight_decay=1e-4)
    before = {name: param.detach().clone() for name, param in reloaded.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    forward_start = time.perf_counter()
    output = reloaded(inputs).last_hidden_state
    logits = captured['raw_logits']
    probability_error = (logits.float().softmax(-1).to(logits.dtype) - output).abs().max().item()
    if probability_error != 0.0:
        raise ValueError('raw linear hook does not exactly reproduce returned softmax')
    if logits.shape[:2] != output.shape[:2] or logits.shape[-1] != len(selected_chars):
        raise ValueError('unexpected raw logit layout')
    minimum_steps = [len(t)+sum(x==y for x, y in zip(t, t[1:])) for t in targets]
    if any(n > logits.shape[1] for n in minimum_steps):
        raise ValueError('invalid CTC alignment length')
    if any(index == 0 for target in targets for index in target):
        raise ValueError('blank in labels')
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=False)(logits.float().log_softmax(-1).transpose(0, 1),
        torch.tensor(sum(targets, []), dtype=torch.long),
        torch.tensor([logits.shape[1]]*len(chosen), dtype=torch.long), torch.tensor(lengths, dtype=torch.long))
    if not torch.isfinite(loss).item():
        raise ValueError('nonfinite loss')
    forward_seconds = time.perf_counter() - forward_start
    backward_start = time.perf_counter()
    loss.backward()
    with_grad = [n for n, param in reloaded.named_parameters() if param.grad is not None]
    if not with_grad or any(not torch.isfinite(param.grad).all().item() for param in reloaded.parameters() if param.grad is not None):
        raise ValueError('missing/nonfinite gradient')
    norm = torch.nn.utils.clip_grad_norm_(reloaded.parameters(), 5., error_if_nonfinite=True)
    clipped_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(param.grad.detach()) for param in reloaded.parameters() if param.grad is not None])).item()
    optimizer.step()
    backward_seconds = time.perf_counter() - backward_start
    changes = {n: float((param.detach()-before[n]).abs().max()) for n, param in reloaded.named_parameters()}
    changed = [n for n, delta in changes.items() if delta > 0]
    if not changed or not all(torch.isfinite(param).all().item() for param in reloaded.parameters()):
        raise ValueError('step did not produce finite parameter change')
    handle.remove()
    a.probe_out.mkdir(parents=True, exist_ok=False)
    checkpoint = a.probe_out / 'cpu-one-step-weights-only.pt'
    # Deliberately no optimizer/RNG/schedule state: not an exact-resume checkpoint.
    payload = dict(schema='v6-cpu-one-step-weights-only-v1', model=reloaded.state_dict(),
        characters=selected_chars, source_model=str(a.out), source_hf_revision=REVISION,
        source_model_sha256=exported_files, device='cpu', optimizer_restored=False, training_steps=1)
    torch.save(payload, checkpoint)
    checksum = sha(checkpoint)
    Path(str(checkpoint)+'.sha256').write_text(checksum+'  '+checkpoint.name+'\n')
    loaded = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if set(loaded['model']) != set(reloaded.state_dict()) or any(not torch.equal(t, loaded['model'][k]) for k, t in reloaded.state_dict().items()):
        raise ValueError('poststep saved weights reload mismatch')
    report = dict(schema='v6-cpu-capability-smoke-v1', completed=True, device='cpu', torch_threads=2,
        model_export=str(a.out), poststep_checkpoint=str(checkpoint), poststep_checkpoint_sha256=checksum,
        poststep_bytes=checkpoint.stat().st_size, source_hf_revision=REVISION,
        export_metadata_sha256=sha(a.out/'domain-head-metadata.json'),
        probe_records=images, source_ids=[r['id'] for r in chosen], raw_linear_hook='head.head',
        model_class=type(reloaded).__name__, implementation_path=str(implementation),
        input_shape=list(inputs.shape), raw_logits_shape=list(logits.shape), output_shape=list(output.shape),
        dtypes=dict(input=str(inputs.dtype), raw_logits=str(logits.dtype), output=str(output.dtype),
            parameter_counts={str(dtype): sum(param.numel() for param in reloaded.parameters() if param.dtype==dtype) for dtype in set(param.dtype for param in reloaded.parameters())}),
        softmax_contract=dict(exact_equal=probability_error==0, max_absolute_error=probability_error),
        ctc=dict(blank=0, loss=float(loss.detach()), finite_loss=True, target_lengths=lengths,
            required_alignment_steps=minimum_steps, zero_infinity=False, path='raw_logits.float().log_softmax(-1).transpose(0,1) -> torch.nn.CTCLoss'),
        gradients=dict(finite=True, norm_before_clip=float(norm), norm_after_clip=clipped_norm,
            clip_max_norm=5., parameter_tensors_with_grad=len(with_grad)),
        fresh_optimizer=dict(type='AdamW', lr=a.lr, weight_decay=1e-4, steps=1, optimizer_saved=False),
        parameters=dict(changed_tensors=len(changed), total_tensors=len(changes), max_absolute_change=max(changes.values()),
            final_linear_weight_max_change=changes['head.head.weight'], changed_names=changed),
        integrity=dict(original_pretrained_files_unchanged=files(a.model)==source_files,
            exported_untrained_files_unchanged=files(a.out)==exported_files, poststep_weights_exact_reload=True),
        timing=dict(load_seconds=load_seconds, reload_parity_seconds=reload_seconds,
            forward_loss_seconds=forward_seconds, backward_clip_step_seconds=backward_seconds,
            total_seconds=time.perf_counter()-started), max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        runtime=dict(torch=torch.__version__, transformers=transformers.__version__),
        limitations='CPU operator/capability smoke only, eight TRAIN images, one optimization step. No accuracy claim, no validation/test inference, no completed fine-tuning, no optimizer resume capability, no MPS compatibility claim.')
    if not all(report['integrity'].values()):
        raise ValueError('file/tensor integrity failure')
    write(a.probe_out/'probe-result.json', report)
    write(a.report/'probe-result.json', report)
    print(json.dumps({k: report[k] for k in ('completed', 'raw_logits_shape', 'softmax_contract', 'ctc', 'gradients', 'parameters', 'timing', 'max_rss_bytes', 'integrity')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
