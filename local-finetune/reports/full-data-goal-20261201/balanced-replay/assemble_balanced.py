"""One-time CPU-only assembly; no product API changes or real truth reads."""
import argparse
from collections import Counter,defaultdict
import hashlib,json
from pathlib import Path
import shutil
import cv2

EXTERNAL=Path('/path/to/captcha-assets/full-data-goal-20261201/data')
REPORT=Path(__file__).resolve().parent
PUBLIC=EXTERNAL/'synthetic-original-full-18000-20261201-v1'
BLACK=EXTERNAL/'synthetic-black-chinese4-20261201-v1'
OUT=EXTERNAL/'synthetic-balanced-color6000-black4-6000-20261201-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2)


def pixel(path):
    im=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if im is None:raise ValueError('image decode failed')
    return hashlib.sha256(str(im.shape).encode()+im.tobytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--black-audit',type=Path,required=True)
    args=parser.parse_args()
    audit=json.loads(args.black_audit.read_text())
    # Audit content is preserved and SHA-bound; explicit root approval is required before invoking.
    if OUT.exists():raise FileExistsError(OUT)
    metadata={p:{'manifest':json.loads((p/'manifest.json').read_text()),'provenance':json.loads((p/'provenance.json').read_text())} for p in (PUBLIC,BLACK)}
    source_shas={str(p/name):sha(p/name) for p in (PUBLIC,BLACK) for name in ('manifest.json','provenance.json')}
    vocabulary=set(metadata[PUBLIC]['provenance']['supported_chinese'])
    assert len(vocabulary)==3564
    rows=[]; selection=Counter(); coverage=Counter(); source_ids=set(); pixels={}; exclusions=[]
    for source,kind in ((PUBLIC,'public-color'),(BLACK,'black-chinese4')):
        for index,record in enumerate(metadata[source]['manifest']):
            if record['split']=='val':category='synthetic-val'
            elif record['split']=='train' and source==BLACK:category='black4-train'
            elif record['split']=='train':
                text=record['text']; chinese=sum(c in vocabulary for c in text); ascii_count=sum(c.isascii() and c.isalnum() for c in text)
                category='mixed6-train' if len(text)==6 and chinese==3 and ascii_count==3 else 'ascii4-train' if len(text)==4 and ascii_count==4 else 'unselected'
                if selection[category]>={'mixed6-train':3600,'ascii4-train':2400}.get(category,0):continue
            else:raise ValueError('unexpected synthetic split')
            if record['split']=='train' and source==BLACK:
                assert len(record['text'])==4 and sum(c in vocabulary for c in record['text']) in (1,2)
                assert record['colors']==['black']*4 and record['target_color']=='all' and record['answer']==record['text']
            assert record['status']=='synthesized' and record['truth_status']=='synthesized' and record['label_source']=='generator'
            if record['id'] in source_ids:raise ValueError('duplicate source id')
            source_ids.add(record['id'])
            path=source/record['image']; file_sha=sha(path); key=pixel(path)
            item=dict(record,id=file_sha,image=f'images/{kind}/{index:06d}-{file_sha}{path.suffix}',included=True,
                      source_origin=dict(dataset=str(source),source_id=record['id'],source_image=record['image'],selection_index=index,
                                         selection_category=category,source_manifest_sha256=source_shas[str(source/'manifest.json')],
                                         source_record=record),assembly_pixel_sha256=key)
            if key in pixels:
                prior=pixels[key]
                if prior['split']!=item['split']:raise ValueError('cross-synthetic-split pixel duplicate')
                truth=('text','colors','answer','target_color')
                if item['split']!='train' or any(prior[k]!=item[k] for k in truth):raise ValueError('conflicting or validation duplicate pixels')
                item['included']=False
                exclusions.append(dict(image=item['image'],reason='same_train_pixels_same_truth',retained_image=prior['image']))
            else:pixels[key]=item
            rows.append(item); selection[category]+=1
            if source==PUBLIC and record['split']=='train' and item['included']:coverage.update(c for c in record['text'] if c in vocabulary)
    assert selection['mixed6-train']==3600 and selection['ascii4-train']==2400 and selection['black4-train']==6000 and selection['synthetic-val']==768
    assert len(coverage)==3564 and all(coverage[c]>=3 for c in vocabulary)
    for path,value in source_shas.items():assert sha(Path(path))==value
    OUT.mkdir(parents=True,exist_ok=False)
    for item in rows:
        destination=OUT/item['image'];destination.parent.mkdir(parents=True,exist_ok=True)
        origin=item['source_origin'];source=Path(origin['dataset'])/origin['source_image']
        with source.open('rb') as src,destination.open('xb') as dest:shutil.copyfileobj(src,dest)
        assert sha(destination)==item['id']
    included=[r for r in rows if r['included']]
    provenance=dict(schema='controlled-balanced-synthetic-train-v1',sources_sha256=source_shas,assembly_script_sha256=sha(Path(__file__)),
                    black_audit=dict(path=str(args.black_audit.resolve()),sha256=sha(args.black_audit),result=audit),
                    selection_policy='first 3600 len6 3 public-Chinese+3 ASCII and first 2400 pureASCII len4 in public TRAIN manifest order; all 6000 black4 TRAIN; both synthetic VAL unchanged',
                    selected_by='synthetic TRAIN planned distribution only',real_val_or_test_labels_read=False,source_images_deleted=False,
                    independent_human_review=False,status='synthesized',label_source='original generators retained per record',
                    counts=dict(Counter(r['split'] for r in included)),selection_counts=dict(selection),public_chinese_coverage=len(coverage),public_chinese_min_count=min(coverage.values()),
                    duplicate_exclusions=exclusions)
    dump(OUT/'manifest.json',included);dump(OUT/'provenance.json',provenance)
    for split in ('train','val'):
        with (OUT/f'{split}.txt').open('x',encoding='utf-8') as f:f.writelines(f"{r['image']}\t{r['text']}\n" for r in included if r['split']==split)
    dump(REPORT/'balanced-source-assembly.json',dict(**provenance,copied_files=len(rows),manifest_sha256=sha(OUT/'manifest.json'),source_chinese_coverage=dict(coverage),
                                                  selection=[dict(output_image=r['image'],file_sha256=r['id'],source_origin=r['source_origin'],included=r['included']) for r in rows]))
    print(json.dumps(dict(output=str(OUT),counts=provenance['counts'],selection_counts=dict(selection),public_chinese_min_count=min(coverage.values()))))


if __name__=='__main__':main()
