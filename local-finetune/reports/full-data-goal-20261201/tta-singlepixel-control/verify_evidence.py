"""Read-only source/data/model verification, with results only in this report."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from full_data_eval_core import prediction_from_cache, score_business

def read(name):
    return json.loads((OUT/name).read_text())

def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def main():
    assert (OUT/'exit-code.txt').read_text().strip()=='0'
    report=read('metrics.json')
    manifest=read('monitor-manifest.json')
    declaration=read('declaration.json')
    assert manifest['schema'].startswith('monitor-only-')
    assert manifest['validated_runtime_cache'] is False
    assert manifest['shifts']==[-1,0,1]
    assert report['test_evaluated'] is False
    assert report['manifest_sha256']==sha(OUT/'monitor-manifest.json')
    assert read('provenance.json')['script_sha256']==sha(OUT/'run_control.py')
    before=read('protected-hashes-before.json')
    after=read('protected-hashes-after.json')
    assert before==after
    for path,value in before.items():
        assert sha(path)==value, path
    assert read('preservation-check.json')['all_unchanged']
    rows=[e['row'] for e in manifest['records']]
    assert len(rows)==111 and len({r['id'] for r in rows})==111
    assert all(r['split']=='val' for r in rows)
    assert len(manifest['characters'])==3634
    packs=0
    for entry in manifest['records']:
        for view in ('full','masked'):
            info=entry[view]
            if info is None:
                continue
            assert info['resized_width']<=320
            for variant in ('baseline','mean'):
                saved=info[variant]
                path=OUT/saved['path']
                assert sha(path)==saved['sha256']
                with np.load(path,allow_pickle=False) as raw:
                    packed={k:raw[k] for k in raw.files}
                packed['original_classes']=int(packed['original_classes'])
                packed['top_k']=int(packed['top_k'])
                assert packed['probabilities'].shape[0]==40
                assert packed['original_classes']==3634
                rebuilt=prediction_from_cache(packed,manifest['characters'],method='greedy',
                    original_width=entry['original_width'],resized_width=info['resized_width'],
                    padded_width=320,top_k=16)
                rebuilt['mask_present']=info['mask_present']
                assert rebuilt==saved['decoded']
                packs+=1
    assert packs==328
    predictions=read('predictions.json')
    for variant in ('baseline','mean'):
        assert score_business(rows,predictions[variant])==report['metrics'][variant]
    assert declaration['config_fitted']=='prior TRAIN only; no refit'
    assert report['baseline_parity']==(report['metrics']['baseline']==report['reference_val'])
    result=dict(verified=True,records=111,views=164,probability_packs=packs,
        packed_greedy_decodes_reproduced=packs,scoring_reproduced=True,
        protected_files_rehashed=len(before),all_protected_bytes_unchanged=True,
        baseline_parity=report['baseline_parity'],baseline_business_exact=report['metrics']['baseline']['business_exact'],
        mean_business_exact=report['metrics']['mean']['business_exact'],
        final_test_inference=False,script_sha256=sha(__file__))
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    main()
