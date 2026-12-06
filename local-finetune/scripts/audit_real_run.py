"""Check checkpoint retention, frozen BN buffers and finite real-model/Adam state."""
import argparse
import json
from pathlib import Path
import numpy as np
import paddle
from backup import digest
from identity import dataset_identity


def finite_tree(value):
    if isinstance(value,dict):return all(finite_tree(v) for v in value.values())
    if isinstance(value,(list,tuple)):return all(finite_tree(v) for v in value)
    if isinstance(value,paddle.Tensor):value=value.numpy()
    if isinstance(value,np.ndarray) and value.dtype.kind in 'fc':return bool(np.isfinite(value).all())
    if isinstance(value,float):return bool(np.isfinite(value))
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--initial',type=Path,required=True);p.add_argument('--report-dir',type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    assert (a.run/'exit-code.txt').read_text().strip()=='0'
    assert json.loads((a.run/'dataset-identity.json').read_text())==dataset_identity(a.data,root/'vendor/PaddleOCR-src/ppocr/utils/dict/ppocrv5_dict.txt')
    revisions=0
    for sums in (a.run/'history').glob('*/SHA256SUMS.txt'):
        for line in sums.read_text().splitlines():
            sha,name=line.split('  ',1);assert digest(sums.parent/name)==sha
        revisions+=1
    for line in (a.run/'selected/SHA256SUMS.txt').read_text().splitlines():
        sha,name=line.split('  ',1);assert digest(a.run/'selected'/name)==sha
    initial=paddle.load(str(a.initial));selected=paddle.load(str(a.run/'selected/model.pdparams'))
    assert set(initial)==set(selected)
    assert finite_tree(selected)
    optimizer=paddle.load(str(a.run/'selected/model.pdopt'));assert finite_tree(optimizer)
    bn=[k for k in selected if k.endswith(('._mean','._variance'))]
    assert all(np.array_equal(np.asarray(initial[k]),np.asarray(selected[k])) for k in bn)
    changed=[k for k in selected if not np.array_equal(np.asarray(initial[k]),np.asarray(selected[k]))]
    assert changed
    report=dict(complete=True,checkpoint_revisions_verified=revisions,selected_checksum_verified=True,
                selected_state_items=len(selected),changed_state_items=len(changed),bn_buffers_unchanged=len(bn),
                all_model_and_adam_values_finite=True,data_identity_verified=True,model_prefix=str(a.run/'selected/model'))
    (a.report_dir/'real-run-verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
