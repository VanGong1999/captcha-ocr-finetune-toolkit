"""Independent stdlib-only check of ordered sampling weights and unique bytes."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[3]
REPORT=Path(__file__).resolve().parent
BASE=Path('/path/to/captcha-assets/full-data-goal-20261201/data')
SOURCE=BASE/'real-mask-balanced12000-replay-colorfix-20261201-v1'
OUTPUT=BASE/'real-mask-balanced12000-real5-replay-colorfix-20261201-v1'
sys.path.insert(0,str(ROOT/'scripts'))
from evaluation_data import read_records


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    original=json.loads((SOURCE/'manifest.json').read_text());weighted=json.loads((OUTPUT/'manifest.json').read_text())
    source={r['id']:r for r in original};assert len(source)==14484
    groups=defaultdict(list)
    for r in weighted:
        assert r==source[r['id']]  # All fields and nested truth origins identical, including VAL.
        groups[r['id']].append(r)
    assert set(groups)==set(source)
    position=0;exposures=Counter();unique=Counter();files=set()
    for r in original:
        repeat=5 if r['split']=='train' and r['source_origin']['kind']=='real' else 1
        assert len(groups[r['id']])==repeat and all(x==r for x in groups[r['id']])
        assert weighted[position:position+repeat]==[r]*repeat;position+=repeat
        src=SOURCE/r['image'];dest=OUTPUT/r['image']
        assert sha(src)==sha(dest)==r['id'] and src.read_bytes()==dest.read_bytes()
        files.add(r['image'])
        if r['split']=='train':
            exposures[r['source_origin']['kind']]+=repeat;unique[r['source_origin']['kind']]+=1
    assert position==len(weighted)==23976
    assert len(files)==len([p for p in (OUTPUT/'images').rglob('*') if p.is_file()])==14484
    assert exposures=={'real':11865,'synthetic':12000} and unique=={'real':2373,'synthetic':12000}
    source_train={r['id'] for r in original if r['split']=='train'};source_val={r['id'] for r in original if r['split']=='val'}
    train=read_records(OUTPUT,'synthetic','train');val=read_records(OUTPUT,'synthetic','val')
    assert len(train)==23865 and len(val)==111
    assert {r['id'] for r in train}==source_train and not source_val & {r['id'] for r in train}
    assert val==[r for r in original if r['split']=='val']
    f=next(r for r in val if r['id']=='c973c26bab6ac23ce3cdc3104285f6939960a37761dbd5f5e6bea7802a050b8f')
    assert f['text']=='军7U29F' and f['colors'][-1]=='red' and f['target_color']=='red' and f['answer']=='U2F'
    for split in ('train','val','test'):
        lines=''.join(f"{r['image']}\t{r['text']}\n" for r in weighted if r['split']==split)
        assert (OUTPUT/f'{split}.txt').read_text()==lines
    assert (OUTPUT/'val.txt').read_bytes()==(SOURCE/'val.txt').read_bytes()
    assert (OUTPUT/'test.txt').read_bytes()==b'' and all(r['split'] in ('train','val') for r in weighted)
    policy=json.loads((OUTPUT/'sampling-policy.json').read_text())
    for name,value in policy['source_files_sha256'].items():assert sha(SOURCE/name)==value
    assert 'torch' not in sys.modules
    result=dict(status='verified_not_registered_or_trained',source=str(SOURCE),output=str(OUTPUT),unique_train=14373,effective_train=23865,
                val=111,test=0,unique_train_origin_counts=dict(unique),effective_train_origin_counts=dict(exposures),
                all_same_id_records_exactly_equal=True,all_record_fields_identical_to_source=True,
                unique_copied_files=14484,file_bytes_and_file_sha256_identical=14484,
                val_unrepeated_and_exactly_original=111,val_final_red_F_answer_U2F_preserved=True,
                source_metadata_sha256_unchanged=True,train_membership_exactly_source_train=True,
                pixel_split_protection='inherited byte-identically; no new independent images or pixels',
                torch_imported=False,model_loaded=False,training_started=False,gpu_used=False,network_used=False,asset_registered=False,
                manifests_sha256=dict(source=sha(SOURCE/'manifest.json'),weighted=sha(OUTPUT/'manifest.json')),
                claim='Explicit oversampling weights only; no measured improvement claimed')
    with (REPORT/'independent-verification.json').open('x',encoding='utf-8') as out:json.dump(result,out,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
