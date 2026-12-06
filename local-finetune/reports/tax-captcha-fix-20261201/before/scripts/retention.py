import hashlib
import shutil
from pathlib import Path


def archive_checkpoint(root, prefix):
    root = Path(root)
    history = root / 'history'
    history.mkdir(exist_ok=True)
    number = 1 + max([int(p.name) for p in history.iterdir() if p.name.isdigit()] or [0])
    dest = history / f'{number:06d}'
    dest.mkdir()
    sums = []
    for suffix in ['.pdparams', '.pdopt', '.states']:
        source = root / (prefix + suffix)
        if not source.is_file():
            raise FileNotFoundError(source)
        target = dest / source.name
        shutil.copy2(source, target)
        sums.append(f'{hashlib.sha256(target.read_bytes()).hexdigest()}  {target.name}\n')
    (dest / 'SHA256SUMS.txt').write_text(''.join(sums))
    return dest
