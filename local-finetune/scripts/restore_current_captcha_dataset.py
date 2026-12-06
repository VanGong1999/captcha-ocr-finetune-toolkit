"""Restore embedded-image public Parquet into the native frozen training layout.

Preserves existing TRAIN/VAL/TEST roles. Does not collect, relabel, resplit or train.
Remote downloads and pinned revision selection are explicit separate steps.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tempfile
from PIL import Image
from tax_captcha import answer_for, parse_prompt


def encoded(value):
    return json.dumps(value,ensure_ascii=False,indent=2)+'\n'


def restore_records(records,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Refusing to overwrite an existing dataset')
    checked=[];ids=set();pixels={}
    for row in records:
        ident=row.get('id','');split=row.get('split');mode=row.get('target_mode')
        if not isinstance(ident,str) or not re.fullmatch('[0-9a-f]{64}',ident):raise ValueError('Invalid original image id')
        if ident in ids:raise ValueError('Repeated original id, including across frozen splits')
        if split not in ('train','val','test'):raise ValueError('Invalid frozen split')
        if row.get('status')!='reviewed' or row.get('included') is not True:raise ValueError('Current data must be reviewed and included')
        if row.get('requested_modes')!=[mode] or mode not in ('all','black','blue','red','yellow'):raise ValueError('Canonical question mode mismatch')
        if row.get('source_prompt') is not None and parse_prompt(row['source_prompt'])!=mode:
            raise ValueError('Original source prompt disagrees with canonical question mode')
        text=row.get('text');colors=row.get('colors')
        if not isinstance(text,str) or not text or any(c in text for c in '\r\n\t'):raise ValueError('Invalid complete transcription')
        if not isinstance(colors,list) or answer_for(text,colors,mode)!=row.get('answer'):raise ValueError('Answer differs from complete text and per-character colors')
        image=row.get('image',{});raw=image.get('bytes') if isinstance(image,dict) else None
        if not isinstance(raw,bytes) or hashlib.sha256(raw).hexdigest()!=ident or row.get('image_sha256')!=ident:raise ValueError('Original image bytes/SHA mismatch')
        try:
            with Image.open(io.BytesIO(raw)) as im:
                if im.format!='PNG':raise ValueError('Expected original PNG bytes')
                rgb=im.convert('RGB');key=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        except (OSError,SyntaxError) as error:raise ValueError('Invalid PNG image') from error
        if key in pixels and pixels[key]!=split:raise ValueError('Decoded image pixels cross frozen splits')
        pixels[key]=split;ids.add(ident)
        # Ignore embedded paths completely: names are derived from verified SHA256.
        safe={k:v for k,v in row.items() if k not in ('image','file_name')}
        safe.update(image=f'images/{ident}.png',target_color=mode,truth_status='reviewed',
                    evaluation_label='model-assisted human reviewed',pixel_sha256=key)
        checked.append((safe,raw))
    if not checked:raise ValueError('No reviewed original records')
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix='.restore-current-',dir=output.parent))
    try:
        (temporary/'images').mkdir()
        rows=[row for row,_ in checked]
        labels=[]
        for row,raw in checked:
            (temporary/row['image']).write_bytes(raw)
            labels.append({k:row.get(k) for k in ('id','text','colors','target_color','answer','status','label_source','reviewed_at')})
        (temporary/'manifest.json').write_text(encoded(rows))
        (temporary/'frozen-manifest.json').write_text(encoded(rows))
        # Leading id is required by TRAIN-only mask builder's holdout guard.
        annotations=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in labels)
        (temporary/'annotations-snapshot.jsonl').write_text(annotations)
        for split in ('train','val','test'):
            (temporary/f'{split}.txt').write_text(''.join(f'{r["image"]}\t{r["text"]}\n' for r in rows if r['split']==split))
        policy=dict(schema='public-current-native-restore-v1',training_allowed=True,
                    frozen_roles_preserved=True,blind=False,
                    evaluation_label='model-assisted human reviewed',
                    public_metadata_retained=True,original_source_manifest_byte_identity=False,
                    note='Native layout is reconstructed from canonical public columns; source snapshot metadata remains in the historical archive. Never tune on TEST.')
        (temporary/'policy.json').write_text(encoded(policy))
        result=dict(status='verified',schema='public-current-native-restore-v1',originals=len(rows),
                    counts=dict(Counter(r['split'] for r in rows)),
                    frozen_roles_preserved=True,image_bytes_verified=True,
                    annotations_sha256=hashlib.sha256(annotations.encode()).hexdigest())
        (temporary/'restore-receipt.json').write_text(encoded(result))
        if output.exists():raise FileExistsError('Destination appeared during restoration')
        temporary.rename(output)
        return result
    finally:
        if temporary.exists():shutil.rmtree(temporary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet-dir',required=True,type=Path,help='Directory with train.parquet, validation.parquet, test.parquet')
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    import pyarrow.parquet as pq
    records=[]
    for public,native in (('train','train'),('validation','val'),('test','test')):
        rows=pq.read_table(args.parquet_dir/f'{public}.parquet').to_pylist()
        if any(r.get('split')!=native for r in rows):raise ValueError('Parquet partition disagrees with original frozen split')
        records.extend(rows)
    print(encoded(restore_records(records,args.output)),end='')

if __name__=='__main__':main()
