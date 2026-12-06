"""Immutable experiment selection and content checks before reference evaluation."""
import datetime
import hashlib
import json
from pathlib import Path

REFERENCE_SOURCES = ('experiment_lock.py','mps_locked_evaluate.py','mps_predict.py','mps_ocr.py',
                     'ctc_tokens.py','proposals.py','colors.py','color_experiments_generic.py',
                     'color_experiments_localize.py','real_metrics.py','evaluation_data.py')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _validate(payload):
    ids = [row['id'] for row in payload['variants']]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('empty or duplicate variant list')
    if payload['selected_variant'] not in ids:
        raise ValueError('selected winner is not a locked variant')
    for row in payload['input_files']:
        if digest(row['path']) != row['sha256']:
            raise ValueError('locked input changed: ' + row['path'])
    if payload.get('purpose') == 'historical-reference':
        validate_reference_inputs(payload)


def validate_reference_inputs(payload, *, source_root=None):
    """Check that no referenced inference resource is omitted from the hash list.

    File content verification happens in _validate, before this closure check.
    The optional source root allows a self-contained CPU fixture.
    """
    if payload.get('purpose') != 'historical-reference':
        raise ValueError('not a historical-reference selection lock')
    from evaluation_data import read_records
    source_root=Path(source_root) if source_root is not None else Path(__file__).resolve().parent
    data=Path(payload['data']).resolve()
    required={source_root/name for name in REFERENCE_SOURCES}
    required.update(data/name for name in ['frozen-manifest.json','annotations-snapshot.jsonl','train.txt','val.txt'])
    required.add(Path(payload['selection_policy']))
    for row in read_records(data,'reviewed','all'):
        image=(data/row['image']).resolve()
        if not image.is_relative_to(data):
            raise ValueError('reference image path escapes frozen data')
        required.add(image)
    for variant in payload['variants']:
        model=Path(variant['model'])
        weights=list(model.glob('*.safetensors'))+list(model.glob('pytorch_model*.bin'))
        if not weights:
            raise ValueError('locked variant has no local HF weights')
        required.update(weights)
        required.update(model.glob('*.index.json'))
        required.update([model/'config.json',model/'preprocessor_config.json',
                         Path(variant['checkpoint']),Path(variant['checkpoint']+'.sha256'),Path(variant['color_config'])])
        if variant.get('validation_cache'):
            required.add(Path(variant['validation_cache']))
    listed={Path(row['path']).resolve() for row in payload['input_files']}
    missing=sorted(str(path.resolve()) for path in required if path.resolve() not in listed)
    if missing:
        raise ValueError('missing/unlocked referenced inputs: '+', '.join(missing))


def seal_lock(path, payload):
    path = Path(path)
    if path.exists() or Path(str(path)+'.sha256').exists():
        raise FileExistsError('previous experiment lock must be preserved: ' + str(path))
    _validate(payload)
    value = dict(payload, locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2))
    with Path(str(path)+'.sha256').open('x') as stream:
        stream.write(digest(path)+'  '+path.name+'\n')
    return value


def load_lock(path):
    path = Path(path)
    fields = Path(str(path)+'.sha256').read_text().strip().split('  ', 1)
    if len(fields) != 2 or fields[1] != path.name or digest(path) != fields[0]:
        raise ValueError('experiment lock changed or checksum invalid')
    value = json.loads(path.read_text())
    _validate(value)
    return value
