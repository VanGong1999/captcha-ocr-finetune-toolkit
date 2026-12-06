"""One-time explicit real-TRAIN oversampling; bytes and all record fields preserved.

Stdlib only. No Torch, models, GPU, network, new pixels or new human labels.
"""
from pathlib import Path
from collections import Counter
import hashlib,json,shutil

BASE=Path('/path/to/captcha-assets/full-data-goal-20261201/data')
SOURCE=BASE/'real-mask-balanced12000-replay-colorfix-20261201-v1'
OUTPUT=BASE/'real-mask-balanced12000-real5-replay-colorfix-20261201-v1'
REPORT=Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    if OUTPUT.exists():raise FileExistsError(OUTPUT)
    source_sha={name:sha(SOURCE/name) for name in ('manifest.json','provenance.json','train.txt','val.txt','test.txt')}
    original=json.loads((SOURCE/'manifest.json').read_text())
    assert Counter(r['split'] for r in original)=={'train':14373,'val':111}
    assert len({r['id'] for r in original})==len({r['image'] for r in original})==14484
    assert all(r.get('included',True) and r['split'] in ('train','val') for r in original)
    origin_counts=Counter(r['source_origin']['kind'] for r in original if r['split']=='train')
    assert origin_counts=={'real':2373,'synthetic':12000}
    assert all(r['source_origin']['kind']=='real' for r in original if r['split']=='val')
    weighted=[]
    for row in original:
        factor=5 if row['split']=='train' and row['source_origin']['kind']=='real' else 1
        weighted.extend([row]*factor)
    assert Counter(r['split'] for r in weighted)=={'train':23865,'val':111}
    OUTPUT.mkdir(parents=True,exist_ok=False)
    copied=[]
    for row in original:
        source=(SOURCE/row['image']).resolve();destination=OUTPUT/row['image']
        assert source.is_relative_to(SOURCE) and destination.resolve().is_relative_to(OUTPUT)
        checksum=sha(source);assert checksum==row['id']
        destination.parent.mkdir(parents=True,exist_ok=True)
        with source.open('rb') as reader,destination.open('xb') as writer:shutil.copyfileobj(reader,writer)
        assert sha(destination)==checksum
        copied.append(dict(image=row['image'],file_sha256=checksum))
    dump(OUTPUT/'manifest.json',weighted)
    for split in ('train','val','test'):
        with (OUTPUT/f'{split}.txt').open('x',encoding='utf-8') as f:
            f.writelines(f"{r['image']}\t{r['text']}\n" for r in weighted if r['split']==split)
    policy=dict(schema='explicit-real-train-repeat-v1',source_dataset=str(SOURCE),source_files_sha256=source_sha,
                unique_train=14373,effective_train_exposures=23865,unique_val=111,effective_val=111,
                real_repeat=5,synthetic_repeat=1,real_unique=2373,real_effective_exposures=11865,synthetic_unique=12000,synthetic_effective_exposures=12000,
                effective_real_to_synthetic_ratio=11865/12000,
                record_order='preserve source manifest order; each real TRAIN row occurs five adjacent times',
                repeated_id_image_text='explicit sampling weight; not independent samples or new reviewed labels',
                truth_fields='all source record fields retained exactly; no new human review',
                images='each unique source file copied once, without re-encoding; no new pixels',
                split_policy='source unique TRAIN/VAL membership unchanged; VAL unrepeated; no TEST records',
                hypothesis='controlled test of real-domain forgetting from synthetic-heavy batches; no improvement claimed',
                training_started=False,asset_registered=False)
    dump(OUTPUT/'sampling-policy.json',policy)
    dump(OUTPUT/'provenance.json',dict(schema='weighted-mixed-origin-replay-v1',source_dataset=str(SOURCE),source_files_sha256=source_sha,
         source_provenance=json.loads((SOURCE/'provenance.json').read_text()),sampling_policy='sampling-policy.json',
         assembly_script_sha256=sha(Path(__file__)),record_truth_source_unchanged=True,independent_new_human_labels=False,
         test_data_read=False,unique_pixel_split_protection='inherited from immutable source; all unique file bytes identical',training_started=False))
    for name,value in source_sha.items():assert sha(SOURCE/name)==value
    dump(REPORT/'assembly-report.json',dict(status='assembled',**policy,output=str(OUTPUT),
         output_manifest_sha256=sha(OUTPUT/'manifest.json'),copied_unique_files=len(copied),files=copied))
    print(json.dumps(dict(output=str(OUTPUT),unique_train=14373,effective_train=23865,val=111,unique_files=14484)))


if __name__=='__main__':main()
