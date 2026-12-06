"""CPU-only, opt-in domain head export; never registers or replaces a model.

Selection uses public vocabulary, frozen reviewed TRAIN texts and ASCII only.
No images are opened. Validation/test texts never contribute to selection.
"""
import argparse
import hashlib
import json
from pathlib import Path
import string

from evaluation_data import read_records


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_characters(characters):
    if (not isinstance(characters, list) or not characters
            or not isinstance(characters[0], str)
            or any(not isinstance(c, str) or not c for c in characters[1:])
            or len(set(characters)) != len(characters)):
        raise ValueError('invalid or duplicate character table (blank must be index 0)')


def select_classes(characters, data, vocabulary):
    validate_characters(characters)
    data, vocabulary = Path(data), Path(vocabulary)
    if not (data / 'frozen-manifest.json').is_file():
        raise ValueError('a frozen reviewed dataset is required')
    # read_records supplies the established snapshot semantics. Only returned
    # TRAIN texts are consumed here; no held-out labels enter hashes/selection.
    train = read_records(data, 'reviewed', 'train')
    public = set(vocabulary.read_text(encoding='utf-8').replace('\r', '').replace('\n', ''))
    train_chars = set(''.join(row['text'] for row in train))
    missing_train = train_chars - set(characters[1:])
    if missing_train:
        raise ValueError('TRAIN characters absent from source table: ' + repr(sorted(missing_train)))
    requested = public | train_chars | set(string.ascii_letters + string.digits)
    keep = [0] + [i for i, c in enumerate(characters[1:], 1) if c in requested]
    # Ordered id/text pairs make the TRAIN-only provenance independently reproducible.
    text_payload = json.dumps([[row['id'], row['text']] for row in train],
                              ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return dict(keep_indices=keep, train_records=len(train),
                train_label_text_sha256=hashlib.sha256(text_payload).hexdigest(),
                train_hash_format='UTF-8 compact JSON ordered [[id,text],...] from reviewed train',
                public_vocabulary_sha256=file_sha256(vocabulary),
                requested_characters_absent_from_source=sorted(requested - set(characters[1:])))


def slice_linear(source, keep_indices):
    import torch
    if not isinstance(source, torch.nn.Linear):
        raise ValueError('expected torch.nn.Linear classification head')
    if (not keep_indices or keep_indices[0] != 0
            or any(type(i) is not int for i in keep_indices)
            or keep_indices != sorted(set(keep_indices))
            or keep_indices[-1] >= source.out_features):
        raise ValueError('indices must retain blank 0 and strictly increase within head')
    target = torch.nn.Linear(source.in_features, len(keep_indices),
                             bias=source.bias is not None,
                             device=source.weight.device, dtype=source.weight.dtype)
    indices = torch.tensor(keep_indices, device=source.weight.device)
    with torch.no_grad():
        target.weight.copy_(source.weight.index_select(0, indices))
        if source.bias is not None:
            target.bias.copy_(source.bias.index_select(0, indices))
    target.weight.requires_grad_(source.weight.requires_grad)
    if source.bias is not None: target.bias.requires_grad_(source.bias.requires_grad)
    target.train(source.training)
    return target


def load_checkpoint(path, model, characters):
    # Existing strict weight-only loader validates sidecar before deserializing,
    # then checks full character order, key set, shapes and dtypes before loading.
    from mps_warmstart import warm_start_model
    return warm_start_model(path, model, characters)


def export_candidate(model_directory, data, vocabulary, out, checkpoint=None):
    import torch
    from transformers import AutoModelForTextRecognition
    model_directory, out = Path(model_directory).resolve(), Path(out).resolve()
    if out.exists(): raise FileExistsError('candidate output must be a NEW directory: ' + str(out))
    if out == model_directory or model_directory in out.parents:
        raise ValueError('candidate must be outside the original model directory')
    source_files = {str(path.relative_to(model_directory)): file_sha256(path)
                    for path in sorted(model_directory.rglob('*')) if path.is_file()}
    processor = json.loads((model_directory / 'preprocessor_config.json').read_text())
    characters = processor['character_list']
    selection = select_classes(characters, data, vocabulary)
    model = AutoModelForTextRecognition.from_pretrained(
        str(model_directory), local_files_only=True, dtype='auto').cpu()
    if model.config.head_out_channels != len(characters) or model.head.head.out_features != len(characters):
        raise ValueError('source head/character table mismatch')
    lineage = load_checkpoint(checkpoint, model, characters) if checkpoint else None
    indices = selection['keep_indices']
    original_head = model.head.head
    model.head.head = slice_linear(original_head, indices)
    model.config.head_out_channels = len(indices)
    processor['character_list'] = [characters[i] for i in indices]
    out.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(out)
    (out / 'preprocessor_config.json').write_text(json.dumps(processor, ensure_ascii=False, indent=2))
    # Prove export/reload without inference, images, GPU, or a training step.
    reloaded = AutoModelForTextRecognition.from_pretrained(str(out), local_files_only=True, dtype='auto').cpu()
    if reloaded.config.head_out_channels != len(indices): raise ValueError('reloaded config mismatch')
    expected = model.state_dict(); actual = reloaded.state_dict()
    if set(expected) != set(actual) or any(not torch.equal(expected[k], actual[k]) for k in expected):
        raise ValueError('export reload state mismatch')
    if not torch.equal(reloaded.head.head.weight, original_head.weight[indices]):
        raise ValueError('selected weight rows mismatch')
    if original_head.bias is not None and not torch.equal(reloaded.head.head.bias, original_head.bias[indices]):
        raise ValueError('selected bias rows mismatch')
    reloaded_chars = json.loads((out / 'preprocessor_config.json').read_text())['character_list']
    if reloaded_chars != [characters[i] for i in indices]: raise ValueError('reloaded character order mismatch')
    current = {str(path.relative_to(model_directory)): file_sha256(path)
               for path in sorted(model_directory.rglob('*')) if path.is_file()}
    if current != source_files: raise ValueError('source HF files changed during export')
    metadata = dict(schema='domain-head-candidate-v1', candidate_only=True, enabled=False,
                    device='cpu', source_model=str(model_directory), source_hf_sha256=source_files,
                    checkpoint_lineage=lineage, source_pt_sha256=lineage['parent_checkpoint_sha256'] if lineage else None,
                    vocabulary=str(Path(vocabulary).resolve()), data=str(Path(data).resolve()),
                    source_classes=len(characters), candidate_classes=len(indices),
                    dropped_classes=len(characters) - len(indices), **selection,
                    keep_index_mapping=[dict(new_index=j, original_index=i, character=characters[i])
                                        for j, i in enumerate(indices)],
                    verification=dict(exact_selected_linear_rows=True, exact_full_state_reload=True,
                                      source_files_unchanged=True, images_opened=0, inference_runs=0, training_steps=0),
                    limitations='No accuracy or speed claim. Public vocabulary plus TRAIN and ASCII does not guarantee '
                                'coverage of all future official-site characters. Retain original full-head fallback. '
                                'Do not adopt until subsequent original-validation evaluation supports it.')
    (out / 'domain-head-metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'data', 'vocabulary', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args(argv)
    torch_threads = 2
    import torch
    torch.set_num_threads(torch_threads)
    result = export_candidate(args.model, args.data, args.vocabulary, args.out, args.checkpoint)
    print(json.dumps({key: result[key] for key in ('source_classes', 'candidate_classes', 'dropped_classes', 'verification')}, indent=2))


if __name__ == '__main__': main()
