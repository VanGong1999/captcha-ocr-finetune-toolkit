"""Standalone inference script closure shared by versioned exporters."""
from pathlib import Path
import shutil

RUNTIME_SCRIPTS = (
    'mps_predict.py', 'mps_resume.py', 'mps_ocr.py', 'ctc_tokens.py',
    'proposals.py', 'colors.py', 'color_experiments_generic.py',
    'color_experiments_localize.py', 'real_metrics.py', 'evaluation_data.py',
    'tax_captcha.py',
)


def copy_runtime_scripts(source, destination):
    source, destination = Path(source), Path(destination)
    for name in RUNTIME_SCRIPTS:
        if not (source/name).is_file():
            raise ValueError('Missing runtime dependency: ' + name)
    destination.mkdir(parents=True, exist_ok=False)
    for name in RUNTIME_SCRIPTS:
        shutil.copy2(source/name, destination/name)
