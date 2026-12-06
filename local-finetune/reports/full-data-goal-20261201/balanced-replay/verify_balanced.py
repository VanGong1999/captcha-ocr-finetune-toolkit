"""Independent byte/truth/split verification after controlled assembly and replay."""
from pathlib import Path
from collections import Counter
import hashlib,json
import cv2

ROOT=Path(__file__).resolve().parents[3]
REPORT=Path(__file__).resolve().parent
EXTERNAL=Path('/path/to/captcha-assets/full-data-goal-20261201/data')
PUBLIC=EXTERNAL/'synthetic-original-full-18000-20261201-v1'
BLACK=EXTERNAL/'synthetic-black-chinese4-20261201-v1'
BALANCED=EXTERNAL/'synthetic-balanced-color6000-black4-6000-20261201-v1'
REPLAY=EXTERNAL/'real-mask-balanced12000-replay-colorfix-20261201-v1'
REAL=ROOT/'data/real-full-masked-colorfix-20261201-v2'
FROZEN=ROOT/'data/real-reviewed-20261201-full-colorfix-v2'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pixels(p):
 im=cv2.imread(str(p));assert im is not None
 return hashlib.sha256(im.tobytes()+str(im.shape).encode()).hexdigest()
def load(p):return json.loads((p/'manifest.json').read_text())
def dump(name,obj):
 with (REPORT/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)

# Reconstruct planned order independently before looking at any real VAL label.
public=load(PUBLIC);black=load(BLACK)
vocab=set(json.loads((PUBLIC/'provenance.json').read_text())['supported_chinese'])
mixed=[i for i,r in enumerate(public) if r['split']=='train' and len(r['text'])==6 and sum(c in vocab for c in r['text'])==3 and sum(c in '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ' for c in r['text'])==3][:3600]
ascii4=[i for i,r in enumerate(public) if r['split']=='train' and len(r['text'])==4 and all(c in '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ' for c in r['text'])][:2400]
expected_indices=set(mixed+ascii4)
expected_public=[i for i,r in enumerate(public) if i in expected_indices or r['split']=='val']
balanced=load(BALANCED);assert Counter(r['split'] for r in balanced)=={'train':12000,'val':768}
balanced_provenance=json.loads((BALANCED/'provenance.json').read_text())
assert balanced_provenance['black_audit']['result']['manifest_sha256']==sha(BLACK/'manifest.json')
assert balanced_provenance['black_audit']['sha256']==sha(Path(balanced_provenance['black_audit']['path']))
assert balanced_provenance['assembly_script_sha256']==sha(REPORT/'assemble_balanced.py')
assert [r['source_origin']['selection_index'] for r in balanced if r['source_origin']['dataset']==str(PUBLIC)]==expected_public
assert [r['source_origin']['selection_index'] for r in balanced if r['source_origin']['dataset']==str(BLACK)]==list(range(len(black)))
ids=set();px={};coverage=Counter();selected=Counter()
for r in balanced:
 o=r['source_origin'];source=PUBLIC if o['dataset']==str(PUBLIC) else BLACK;original=(public if source==PUBLIC else black)[o['selection_index']]
 assert o['source_record']==original
 for k,v in original.items():
  if k not in ('id','image'):assert r[k]==v
 path=source/original['image'];dest=BALANCED/r['image']
 assert path.read_bytes()==dest.read_bytes() and sha(dest)==r['id']
 assert o['source_id'] not in ids;ids.add(o['source_id'])
 key=pixels(dest);assert key not in px;px[key]=r['split']
 assert (r['status'],r['truth_status'],r['label_source'])==('synthesized','synthesized','generator')
 if r['split']=='train':
  selected[o['selection_category']]+=1
  if source==PUBLIC:coverage.update(c for c in r['text'] if c in vocab)
assert selected=={'mixed6-train':3600,'ascii4-train':2400,'black4-train':6000}
assert len(vocab)==3564 and all(coverage[c]>=3 for c in vocab)
for path,value in json.loads((BALANCED/'provenance.json').read_text())['sources_sha256'].items():assert sha(Path(path))==value
source_verification=dict(status='verified',train=12000,val=768,copy_bytes_and_file_sha_verified=12768,
 source_id_duplicates=0,pixel_duplicates=0,selection_counts=dict(selected),public_chinese_covered=len(coverage),public_chinese_minimum=min(coverage.values()),
 real_labels_read_for_selection=False,source_manifests_unchanged=True)
dump('balanced-source-independent-verification.json',source_verification)

# Preserve real VAL truth, including the user-confirmed red final F; never open TEST annotations.
real=load(REAL);replay=load(REPLAY);assert Counter(r['split'] for r in replay)=={'train':14373,'val':111}
protected=set()
for r in real:
 if r['split']=='val':protected.add(pixels(REAL/r['image']))
frozen=json.loads((FROZEN/'frozen-manifest.json').read_text());test_count=0
for r in frozen:
 if r['split']=='test':protected.add(pixels(FROZEN/r['image']));test_count+=1
source_lookup={str(REAL):{r['image']:r for r in real},str(BALANCED):{r['image']:r for r in balanced}}
train_pixels=set();origin=Counter();states=Counter();vals=[]
for r in replay:
 o=r['source_origin'];source=Path(o['dataset']);original=source_lookup[str(source)][o['source_image']]
 assert o['source_record']==original
 for k,v in original.items():
  if k not in ('id','image','source_origin'):assert r[k]==v
 src=source/o['source_image'];dest=REPLAY/r['image']
 assert src.read_bytes()==dest.read_bytes() and sha(dest)==r['id'] and r['included']
 if r['split']=='train':
  key=pixels(dest);assert key not in protected and key not in train_pixels;train_pixels.add(key)
  origin[o['kind']]+=1;states[r['truth_status']]+=1
 else:
  assert source==REAL and r['id']==original['id'];vals.append(r)
assert origin=={'real':2373,'synthetic':12000} and states=={'reviewed':2373,'synthesized':12000}
assert len(vals)==111 and {r['id'] for r in vals}=={r['id'] for r in real if r['split']=='val'}
f=next(r for r in vals if r['id']=='c973c26bab6ac23ce3cdc3104285f6939960a37761dbd5f5e6bea7802a050b8f')
assert f['text']=='军7U29F' and f['colors'][-1]=='red' and f['answer']=='U2F' and f['target_color']=='red'
assert (REPLAY/'test.txt').read_bytes()==b''
for path,value in json.loads((REPLAY/'provenance.json').read_text())['sources_sha256'].items():assert sha(Path(path))==value
result=dict(status='verified',train=14373,val=111,test=0,train_origins=dict(origin),train_truth_states=dict(states),
 files_bytes_and_sha_verified=14484,validation_truth_and_origin_fields_verified=111,user_confirmed_final_red_F_retained=True,
 train_pixel_duplicates=0,train_val_or_test_pixel_collisions=0,frozen_test_images_checked=test_count,test_annotations_opened=False,
 source_manifests_unchanged=True,synthetic_val_in_replay=0,asset_registered=False)
dump('replay-independent-verification.json',result)
print(json.dumps(dict(balanced_source=source_verification,replay=result),ensure_ascii=False,indent=2))
