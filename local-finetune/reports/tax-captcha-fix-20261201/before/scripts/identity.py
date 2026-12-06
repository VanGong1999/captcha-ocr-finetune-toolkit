"""Machine-independent identity of dataset pixels, labels and dictionary order."""
import hashlib
from pathlib import Path


def dataset_identity(data, dictionary):
    data = Path(data).resolve()
    identity = {'dictionary_sha256': hashlib.sha256(Path(dictionary).read_bytes()).hexdigest()}
    names = set()
    for split in ['train', 'val']:
        listing = data / f'{split}.txt'
        identity[split + '_labels_sha256'] = hashlib.sha256(listing.read_bytes()).hexdigest()
        for line in listing.read_text().splitlines():
            names.add(line.split('\t')[0])
    h = hashlib.sha256()
    for name in sorted(names):
        path = (data / name).resolve()
        if not path.is_relative_to(data):
            raise ValueError('image path escapes dataset')
        h.update(name.encode() + b'\0' + hashlib.sha256(path.read_bytes()).digest())
    identity['images_sha256'] = h.hexdigest()
    return identity


def require_same_identity(previous, current):
    if previous != current:
        raise ValueError('resume dataset/dictionary identity mismatch; use --weights for a new data stage')


def require_exact_model_state(params, expected):
    if set(params) != set(expected) or any(list(params[k].shape) != list(expected[k].shape) for k in expected):
        raise ValueError('checkpoint has missing/extra keys or shape mismatches; partial loading forbidden')
