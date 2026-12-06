"""Select among completed immutable checkpoints using validation only."""
import argparse
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path
from backup import digest


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--report-dir',type=Path,required=True)
    a=p.parse_args()
    if (a.run/'exit-code.txt').read_text().strip()!='0':raise RuntimeError('training is not successfully complete')
    root=Path(__file__).resolve().parents[1];seen=set();candidates=[]
    for directory in sorted((a.run/'history').iterdir()):
        sums=directory/'SHA256SUMS.txt'
        if not sums.is_file():continue
        for line in sums.read_text().splitlines():
            sha,name=line.split('  ',1)
            if digest(directory/name)!=sha:raise ValueError('archive checksum mismatch')
        weight=next(directory.glob('*.pdparams'));sha=digest(weight)
        if sha in seen:continue
        seen.add(sha);out=a.report_dir/'validation-candidates'/directory.name
        log=a.report_dir/f'selection-{directory.name}.log'
        with log.open('w') as stream:
            subprocess.run([sys.executable,str(root/'scripts/evaluate_real.py'),'--data',str(a.data),
                '--weights',str(weight),'--split','val','--output',str(out)],stdout=stream,stderr=subprocess.STDOUT,check=True)
        metric=json.loads((out/'metrics.json').read_text())
        candidates.append(dict(checkpoint=str(weight.with_suffix('')),sha256=sha,output=str(out),metrics=metric))
        print(directory.name,'full',metric['full']['accepted_exact'],'/22', 'CER',metric['full']['cer'],flush=True)
    if not candidates:raise RuntimeError('no immutable checkpoint candidates')
    best=min(candidates,key=lambda c:(-c['metrics']['full']['accepted_exact'],c['metrics']['full']['cer']))
    selection=dict(selection_split='val',rule='full-string accepted exact descending then character error rate ascending',
        test_labels_used=False,selected=best,candidates=candidates,
        locked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (a.report_dir/'checkpoint-selection.json').write_text(json.dumps(selection,ensure_ascii=False,indent=2))
    dest=a.run/'selected';dest.mkdir(exist_ok=False)
    for suffix in ['.pdparams','.pdopt','.states']:
        shutil.copy2(Path(best['checkpoint']+suffix),dest/('model'+suffix))
    for name in ['config.yml','dataset-identity.json','invocation.json']:
        shutil.copy2(a.run/name,dest/name)
    (dest/'SHA256SUMS.txt').write_text(''.join(digest(f)+'  '+f.name+'\n' for f in sorted(dest.iterdir()) if f.is_file()))
    shutil.copytree(Path(best['output']),a.report_dir/'after-val')
    print('LOCKED SELECTION:',dest/'model',flush=True)
