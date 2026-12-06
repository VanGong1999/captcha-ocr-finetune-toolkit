"""Build an offline, field-projected HF dataset package without modifying sources.

Only known manifest/annotation/provenance filenames are read. Arbitrary collector
sidecars, HTTP/session payloads, invoices, weights and probability caches are never
copied. Existing image bytes are hard-linked when possible, otherwise copied.
"""
import argparse
import csv
from collections import Counter
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tax_captcha import parse_prompt, requested_mode as canonical_requested_mode, answer_for

MODES = {'all', 'black', 'red', 'blue', 'yellow'}
COLORS = {'black', 'red', 'blue', 'yellow', 'unknown'}
EVENT_FILES = ['annotations.jsonl','annotations-snapshot.jsonl','annotations-at-start.jsonl','annotations-at-activation.jsonl']
DRAFT_FILES = ['proposals.jsonl','activated-proposals.jsonl','previous-active-proposals.jsonl']
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
PRIVATE = re.compile(r'/(?:Users|Volumes|home|mnt|private|tmp|var|root|opt)/|https?://[^\s\"<>]*\?|file://|[A-Za-z]:\\|\bBearer\s|\bhf_[A-Za-z0-9]{12,}|\bgh[pousr]_[A-Za-z0-9]{12,}|-----BEGIN .*PRIVATE KEY|[?&](?:token|session|invoice|fphm|fpdm|jym)=', re.I)
PUBLIC_KEYS = {'id','data_version','source_domain','text','colors','answer','target_mode','requested_modes','source_prompt','split','source_original_split','status','included','parent_id','view','label_source','reviewed_at','captured_at','evaluation_label','exposure','image_sha256','file_name','event_index','source_index','label_alignment','raw_target_color','raw_requested_colors','raw_requested_modes','raw_answer','target_resolution','target_answer_status','raw_color_instruction'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read_json(path):
    with Path(path).open() as stream:return json.load(stream)


def read_jsonl(path):
    with Path(path).open() as stream:return [json.loads(line) for line in stream if line.strip()]


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def write_jsonl(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')


def safe_text(value,limit=20000):
    if value is None:return None
    if not isinstance(value,(str,int,float,bool)):raise ValueError('non-scalar value in public field')
    value=str(value)
    if len(value)>limit or value.startswith('/') or PRIVATE.search(value) or '\x00' in value:raise ValueError('private or invalid value in public field')
    return value


def safe_id(value):
    value=safe_text(value,256)
    if value is None or not re.fullmatch(r'[\w.:-]+',value) or '..' in value:raise ValueError('unsafe public ID')
    return value


def mode(value):
    names={'红色':'red','蓝色':'blue','黄色':'yellow','黑色':'black','全部':'all'}
    value=names.get(value,value)
    return value if value in MODES else 'unknown'



def raw_mode_values(value):
    if value is None:return []
    if isinstance(value,str):value=[value]
    if not isinstance(value,list):raise ValueError('invalid raw question metadata')
    return [safe_text(v,128) for v in value]


def resolve_public_target(row,*,domain,question_context=None):
    """Prompt > explicit modes > legacy colors. Never infer literal black from a legacy proxy."""
    question={k:v for k,v in (question_context or {}).items() if k in {'source_prompt','prompt','requested_modes','requested_colors','target_color','mode'}}
    question.update({k:v for k,v in row.items() if k in {'source_prompt','prompt','requested_modes','requested_colors','target_color','mode'} and v is not None})
    context_prefix='manifest_context:' if question_context else ''
    prompt=question.get('source_prompt',question.get('prompt'))
    if prompt is not None:
        try:target=parse_prompt(prompt)
        except ValueError:return 'unknown',['unknown'],context_prefix+'unknown_prompt'
        return target,[target],context_prefix+'source_prompt'
    explicit=question.get('requested_modes')
    if explicit:
        if not isinstance(explicit,list) or any(v not in MODES for v in explicit):return 'unknown',['unknown'],context_prefix+'unknown_explicit_requested_modes'
        return canonical_requested_mode({'requested_modes':explicit}),list(dict.fromkeys(explicit)),context_prefix+'explicit_requested_modes'
    legacy=question.get('requested_colors')
    if legacy:
        if not isinstance(legacy,list) or any(v not in MODES for v in legacy):return 'unknown',['unknown'],context_prefix+'unknown_legacy_requested_colors'
        mapped=list(dict.fromkeys('all' if v=='black' else v for v in legacy))
        return canonical_requested_mode({'requested_colors':legacy}),mapped,context_prefix+'legacy_requested_colors_black_is_all'
    declared=mode(question.get('target_color',question.get('mode')))
    if declared in MODES and (declared!='black' or domain=='synthetic-captcha'):
        return declared,[declared],context_prefix+('generated_target_color' if domain=='synthetic-captcha' else 'declared_nonblack_target_color')
    return 'unknown',['unknown'],context_prefix+('ambiguous_black_without_question_metadata' if declared=='black' else 'missing_question_metadata')


def public_record(row, *, version, domain, question_context=None):
    """Positive projection: no arbitrary nested source payload can survive."""
    status=row.get('status') or row.get('truth_status') or ('reviewed' if row.get('text') is not None else 'unreviewed')
    status=safe_text(status,128)
    text=row.get('text',row.get('expected_all',row.get('ground_truth')))
    colors=[] if status=='unreadable' else row.get('colors') or []
    if not isinstance(colors,list) or any(c not in COLORS for c in colors):raise ValueError('invalid public character colors')
    target,requested,resolution=resolve_public_target(row,domain=domain,question_context=question_context)
    if status=='unreadable':text=None;colors=[]
    text=safe_text(text)
    answer=None;answer_status='unavailable'
    if text is not None and target in MODES and len(text)==len(colors) and all(c in MODES-{'all'} for c in colors):
        answer=answer_for(text,colors,target)
        answer_status='derived_model_draft_not_truth' if status=='suggested' else 'derived_from_complete_text_and_colors'
    raw_answer=safe_text(row.get('answer',row.get('expected_target')))
    label_source=row.get('label_source')
    if label_source is None:
        label_source='generated' if row.get('truth_status')=='synthesized' or domain=='synthetic-captcha' else 'model_assisted_human' if 'assisted' in str(row.get('evaluation_label','')) else 'human_reviewed_assistance_unspecified' if status=='reviewed' else 'unspecified'
    result=dict(id=safe_id(row.get('id') or row.get('parent_id') or 'unnamed'),data_version=safe_id(version),source_domain=safe_text(domain,128),
        text=text,colors=colors,answer=answer,target_mode=target,requested_modes=requested,
        raw_target_color=safe_text(row.get('target_color',row.get('mode')),128),raw_color_instruction=safe_text(row.get('color_instruction'),128),raw_requested_colors=raw_mode_values(row.get('requested_colors')),raw_requested_modes=raw_mode_values(row.get('requested_modes')),raw_answer=raw_answer,target_resolution=resolution,target_answer_status=answer_status,
        source_prompt=safe_text(row.get('source_prompt',row.get('prompt')),1024),split=safe_text(row.get('split','unspecified'),128),
        source_original_split=safe_text(row.get('source_original_split',row.get('split','unspecified')),128),
        status=status,included=bool(row.get('included',True)),parent_id=safe_text(row.get('parent_id'),256),
        view=safe_text(row.get('view'),128),label_source=safe_text(label_source,256),reviewed_at=safe_text(row.get('reviewed_at'),128),
        captured_at=safe_text(row.get('captured_at'),128),evaluation_label=safe_text(row.get('evaluation_label'),256),
        exposure=safe_text(row.get('exposure'),256),label_alignment='aligned' if text is not None and len(text)==len(colors) else 'not_available' if not colors else 'historical_mismatch')
    return result


def image_source(root,relative):
    root=Path(root).resolve();rel=Path(relative)
    if rel.is_absolute() or '..' in rel.parts:raise ValueError('image path escapes source root')
    path=root/rel
    if path.is_symlink() or not path.resolve().is_relative_to(root):raise ValueError('image symlink escapes source root')
    if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():raise ValueError('missing or non-image manifest reference')
    return path


def link_or_copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():return
    try:os.link(source,target)
    except OSError as error:
        if error.errno not in {errno.EXDEV,errno.EPERM,errno.EACCES,errno.ENOTSUP}:raise
        shutil.copyfile(source,target)


class ImageStore:
    def __init__(self,output):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.cache={};self.blobs={};self.id_images={}

    def add(self,source,identifier=None):
        source=Path(source);st=source.stat();key=(str(source.resolve()),st.st_size,st.st_mtime_ns)
        if key not in self.cache:
            sha=digest(source)
            relative=self.blobs.get(sha) or ('archive/images/'+sha[:2]+'/'+sha+source.suffix.lower())
            destination=self.output/relative
            if destination.exists() and destination.stat().st_size!=st.st_size:raise ValueError('existing blob size mismatch')
            link_or_copy(source,destination);self.cache[key]=(relative,sha);self.blobs[sha]=relative
        relative,sha=self.cache[key]
        if identifier:self.id_images[str(identifier)]=(relative,sha)
        return relative,sha


def source_rows(root):
    root=Path(root)
    for name in ['manifest.json','frozen-manifest.json']:
        path=root/name
        if path.is_file():
            data=read_json(path)
            if isinstance(data,dict):data=data.get('samples',data.get('records',[]))
            if not isinstance(data,list):raise ValueError('manifest is not a record list')
            return data,path
    return [],None


def label_events(root):
    out=[]
    for name in EVENT_FILES:
        path=Path(root)/name
        if path.is_file():out.extend(read_jsonl(path))
    return out


def row_domain(row,spec):
    if row.get('truth_status')=='synthesized' or row.get('kind')=='synthetic' or spec['id'].startswith(('synthetic','original-style')):return 'synthetic-captcha'
    if spec['id'].startswith('public-ocr-study'):return 'public-document-benchmark'
    if spec['id'].startswith('legacy-fpyzm'):return 'legacy-captcha-bundled'
    if 'metadata-only' in spec['id']:return 'external-metadata-only'
    if spec['id']=='captcha-evaluation-20261130':return 'historical-captcha-evaluation'
    return 'real-captcha'


def font_sources(root):
    """Publish names, hashes and known role only, never original paths."""
    output=[]
    path=Path(root)/'provenance.json'
    if not path.is_file():return output
    data=read_json(path)
    sources=data.get('sources',data.get('source_bindings',{}))
    if not isinstance(sources,dict):return output
    for role,value in sources.items():
        if not isinstance(value,dict):continue
        sha=value.get('sha256')
        if sha and re.fullmatch('[0-9a-f]{64}',str(sha)):
            name=Path(str(value.get('path','unknown'))).name
            output.append(dict(role=safe_id(role),name=safe_text(name,256),sha256=sha,redistribution_license='not established by this package; font binaries not redistributed'))
    return output



def archive_unindexed_images(spec,store,referenced):
    """Keep generated image remnants as excluded artifacts, without making labels."""
    root=Path(spec.get('image_root',spec['source']));folder=root/'images';output=[]
    if folder.is_dir():
        for path in sorted(folder.rglob('*')):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:continue
            relative_source=path.relative_to(root).as_posix()
            if relative_source in referenced:continue
            relative,sha=store.add(image_source(root,relative_source))
            row=public_record(dict(id='unindexed-'+sha,split='archive_only',status='unindexed_image_archive_only',included=False),version=spec['id'],domain=row_domain({},spec))
            row.update(file_name=relative,image_sha256=sha);output.append(row)
    if output:write_jsonl(store.output/'archive/versions'/spec['id']/'unindexed-images.jsonl',output)
    return output


def stage_version(spec,store):
    root=Path(spec['source']);image_root=Path(spec.get('image_root',root));version=safe_id(spec['id'])
    dest=store.output/'archive/versions'/version
    rows,manifest=source_rows(root) if root.is_dir() else ([],None)
    if not rows and root.is_dir() and (root/'labels.csv').is_file() and 'metadata-only' in version:
        with (root/'labels.csv').open() as stream:
            rows=[dict(id=Path(r['filename']).stem,text=r['label'],status='external_labels_without_images',label_source='external_csv_no_images',split='unassigned') for r in csv.DictReader(stream)]
        manifest=root/'labels.csv'
    events=label_events(root) if root.is_dir() else []
    question_contexts={str(r['id']):r for r in rows if r.get('id')}
    latest={str(x['id']):x for x in events if 'id' in x}
    metadata=[];images=set();missing=0
    for index,original in enumerate(rows):
        row=dict(original);row.setdefault('id',str(row.get('sha256') or f'row-{index:06d}'))
        if str(row['id']) in latest:row.update({k:v for k,v in latest[str(row['id'])].items() if k not in {'image','split'}})
        public=public_record(row,version=version,domain=row_domain(row,spec))
        if row.get('image'):
            relative,sha=store.add(image_source(image_root,row['image']),row['id']);public.update(file_name=relative,image_sha256=sha);images.add(sha)
        elif str(row['id']) in store.id_images:
            relative,sha=store.id_images[str(row['id'])];public.update(file_name=relative,image_sha256=sha);images.add(sha)
        else:public.update(file_name=None,image_sha256=None);missing+=1
        metadata.append(public)
    unindexed=archive_unindexed_images(spec,store,{str(r['image']) for r in rows if r.get('image')})
    images.update(r['image_sha256'] for r in unindexed)
    history=[]
    for index,event in enumerate(events):
        if not event.get('id'):continue
        out=public_record(event,version=version,domain=row_domain(event,spec),question_context=question_contexts.get(str(event['id'])));out['event_index']=index
        history.append(out)
    # Model proposals are exported only as explicitly suggested, field-projected records.
    for draft_file in DRAFT_FILES:
        if not root.is_dir() or not (root/draft_file).is_file():continue
        proposals=[]
        for index,row in enumerate(read_jsonl(root/draft_file)):
            if not row.get('id'):continue
            row={**row,'status':'suggested'};out=public_record(row,version=version,domain=row_domain(row,spec),question_context=question_contexts.get(str(row['id'])));out['event_index']=index
            proposals.append(out)
        if proposals:write_jsonl(dest/('model-drafts.jsonl' if draft_file=='proposals.jsonl' else 'model-drafts.'+draft_file),proposals)
    source_meta={p.name:digest(p) for p in [manifest,*(root/n for n in EVENT_FILES+DRAFT_FILES+['provenance.json'] if root.is_dir())] if p is not None and p.is_file()}
    report=dict(id=version,role=spec.get('role','archive'),rows=len(metadata),unique_image_blobs=len(images),record_split_counts=dict(Counter(r['split'] for r in metadata)),status_counts=dict(Counter(r['status'] for r in metadata)),review_events=len(history),unindexed_image_files=len(unindexed),rows_without_image=missing,source_metadata_sha256=source_meta,font_and_generator_sources=font_sources(root) if root.is_dir() else [],license='See DATA_PROVENANCE.md; no blanket MIT license is asserted')
    write_jsonl(dest/'metadata.jsonl',metadata);write_jsonl(dest/'review-history.jsonl',history);write_json(dest/'index.json',report)
    return report


def stage_current(source,store,*,unreadable_sources=(),expected_counts=None):
    source=Path(source);rows,_=source_rows(source);counts=Counter();seen={};unreadable={}
    prompts={}
    for metadata_root,image_root in unreadable_sources:
        original,_=source_rows(metadata_root)
        mapping={str(x['id']):x for x in original}
        for row in original:prompts[str(row['id'])]=row
        latest={str(x['id']):x for x in label_events(metadata_root) if 'id' in x}
        for identifier,event in latest.items():
            if event.get('status')=='unreadable':
                raw=dict(mapping[identifier]);raw.update(event);raw['source_original_split']=mapping[identifier].get('split','unspecified')
                unreadable[identifier]=(raw,Path(image_root))
    groups={};current=[]
    for original in rows:
        if original.get('status')!='reviewed' or not original.get('included',True):continue
        row=dict(original);identifier=str(row['id']);prompt=prompts.get(identifier,{})
        for k in ['source_prompt','requested_modes','captured_at']: 
            if k not in row and k in prompt:row[k]=prompt[k]
        if identifier in prompts and 'source_prompt' in prompt:row.setdefault('label_source','model_assisted_human')
        split=row['split']
        if split not in {'train','val','test'}:raise ValueError('invalid current split')
        relative,sha=store.add(image_source(source,row['image']),identifier)
        if sha in seen:raise ValueError('duplicate current original image, including cross-split duplicate')
        seen[sha]=split;public=public_record(row,version='current-real-20261206-v1',domain='real-captcha')
        # Preserve final historical/new holdout grouping without private provenance objects.
        dataset=row.get('source_dataset')
        public['exposure']='new_assisted_holdout_final_once' if dataset=='live' and split=='test' else 'historical_test_exposed_or_development' if split=='test' else 'training' if split=='train' else 'development_validation'
        name=sha+'.png';destination=store.output/'data'/split/name
        link_or_copy(store.output/relative,destination);public.update(file_name=name,image_sha256=sha)
        groups.setdefault(split,[]).append(public);counts[split]+=1;current.append(public)
    if expected_counts is not None and dict(counts)!=expected_counts:raise ValueError('current split count mismatch')
    for split,items in groups.items():write_jsonl(store.output/'data'/split/'metadata.jsonl',items)
    bad=[]
    for identifier,(row,image_root) in sorted(unreadable.items()):
        relative,sha=store.add(image_source(image_root,row['image']),identifier)
        if sha in seen:raise ValueError('unreadable duplicates reviewed current image')
        public=public_record(row,version='current-real-20261206-v1',domain='real-captcha');name=sha+'.png'
        link_or_copy(store.output/relative,store.output/'unreadable'/name);public.update(file_name=name,image_sha256=sha);bad.append(public)
    write_jsonl(store.output/'unreadable/metadata.jsonl',bad)
    report=dict(reviewed=len(current),unreadable=len(bad),unique_current_originals=len(current)+len(bad),split_counts=dict(counts),empty_reviewed_answers=sum(r['answer']=='' for r in current),mode_counts=dict(Counter(r['target_mode'] for r in current)),label_alignment_counts=dict(Counter(r['label_alignment'] for r in current)))
    write_json(store.output/'current-summary.json',report);return report


def verify_package(output,*,expected_current,expected_unreadable):
    """Hash every image and check all references, fields, splits and private markers."""
    from PIL import Image
    output=Path(output).resolve();errors=[];counts={};hash_cache={};image_count=0
    for path in output.rglob('*'):
        if path.is_symlink():raise ValueError('public package contains symlink')
        if not path.is_file():continue
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            sha=digest(path);hash_cache[str(path)]=sha;image_count+=1
            try:
                with Image.open(path) as im:im.verify()
            except OSError as error:raise ValueError('invalid staged image') from error
        elif path.suffix in {'.json','.jsonl','.md','.txt','.yaml','.yml'}:
            if PRIVATE.search(path.read_text()):raise ValueError('private marker in staged text')
        elif path.suffix not in {'.npy'} and path.name not in {'.gitattributes'}:raise ValueError('unexpected public artifact type')
    seen_current={}
    for path in output.rglob('*.jsonl'):
        for row in read_jsonl(path):
            if not set(row)<=PUBLIC_KEYS:raise ValueError('unexpected public record field')
            if row.get('file_name'):
                base=path.parent if path.parent.name in {'train','val','test','unreadable'} else output
                # Symlinks were already refused for the complete package walk.
                # Use the verified image inventory instead of re-resolving every replay row.
                ref=Path(os.path.normpath(base/row['file_name']))
                if not ref.is_relative_to(output) or str(ref) not in hash_cache:raise ValueError('missing or escaped public image reference')
                if hash_cache[str(ref)]!=row['image_sha256']:raise ValueError('public image hash mismatch')
            if path.parent.parent==output/'data':
                sha=row['image_sha256']
                if sha in seen_current:raise ValueError('current duplicate across splits')
                seen_current[sha]=path.parent.name
    for split,want in expected_current.items():
        path=output/'data'/split/'metadata.jsonl';rows=read_jsonl(path)
        counts[split]=len(rows)
        if len(rows)!=want:raise ValueError('ImageFolder row count mismatch')
        if {x['file_name'] for x in rows}!={x.name for x in path.parent.iterdir() if x.suffix.lower() in IMAGE_EXTENSIONS}:raise ValueError('ImageFolder images/metadata mismatch')
    if len(read_jsonl(output/'unreadable/metadata.jsonl'))!=expected_unreadable:raise ValueError('unreadable count mismatch')
    return dict(verified=True,current_split_counts=counts,unreadable=expected_unreadable,image_paths_hashed_and_opened=image_count,private_text_marker_matches=0,all_metadata_fields_allowlisted=True,all_image_references_valid=True)


def stage_legacy_arrays(spec,store):
    import numpy as np
    from PIL import Image
    root=Path(spec['source']);version=spec['id'];dest=store.output/'archive/versions'/version;dest.mkdir(parents=True,exist_ok=True)
    if root.is_file():
        with root.open('rb') as stream:
            version_header=np.lib.format.read_magic(stream)
            if version_header==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
            elif version_header==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
            else:raise ValueError('unsupported incomplete numeric-array header')
        if dtype.kind not in 'fiub' or len(shape)!=4:raise ValueError('incomplete archive must be a numeric image array')
        sha=digest(root);target=store.output/'archive/incomplete-arrays'/f'{sha}.npy';link_or_copy(root,target)
        report=dict(id=version,role='incomplete-truncated-array-not-a-training-dataset',rows=0,unique_image_blobs=0,array_sha256=sha,array_bytes=root.stat().st_size,declared_shape=list(shape),dtype=str(dtype),array_file=target.relative_to(store.output).as_posix(),source_metadata_sha256={})
        write_json(dest/'index.json',report);return report
    arrays={n:np.load(root/n,allow_pickle=False,mmap_mode='r') for n in ['inputs.npy','labels_str.npy','labels_color.npy']}
    vocabulary=(root.parent.parent/'string.txt').read_text();rows=[]
    for name in ['string.txt','color.txt']:
        table=root.parent.parent/name
        safe_text(table.read_text())
        target=store.output/'archive/legacy-tables'/name;link_or_copy(table,target)
    for i,pixels in enumerate(arrays['inputs.npy']):
        image=np.rint((pixels+1)*127.5).clip(0,255).astype('uint8');tmp=dest/f'row-{i:06d}.png';Image.fromarray(image,'RGB').save(tmp)
        relative,sha=store.add(tmp);tmp.unlink()
        text=''.join(vocabulary[int(k)] for k in arrays['labels_str.npy'][i]);colors=[['red','yellow','blue','black'][int(k)] for k in arrays['labels_color.npy'][i]]
        record=public_record(dict(id=f'legacy-{i:06d}',text=text,colors=colors,target_color='all',answer=text,split='test',status='bundled_label_not_independently_relabelled',label_source='legacy_bundled_numeric_labels',source_index=i),version=version,domain='legacy-captcha-bundled')
        record.update(source_index=i,file_name=relative,image_sha256=sha);rows.append(record)
    array_metadata={}
    for name in arrays:
        q=root/name;sha=digest(q);target=store.output/'archive/legacy-arrays'/sha[:2]/(sha+'.npy');link_or_copy(q,target)
        array_metadata[name]=dict(sha256=sha,shape=list(arrays[name].shape),dtype=str(arrays[name].dtype),file_name=target.relative_to(store.output).as_posix())
    write_jsonl(dest/'metadata.jsonl',rows)
    report=dict(id=version,role='legacy-bundled-labels-not-independent-test',rows=len(rows),unique_image_blobs=len(rows),arrays=array_metadata,character_table_sha256=digest(root.parent.parent/'string.txt'),source_metadata_sha256={})
    write_json(dest/'index.json',report);return report


def write_cards(output,summary,versions):
    output=Path(output)
    yaml='''---
language:
- zh
- en
task_categories:
- image-to-text
tags:
- captcha
- optical-character-recognition
- character-color
- model-assisted-annotation
configs:
- config_name: current
  default: true
  data_files:
  - split: train
    path: data/train/**
  - split: validation
    path: data/val/**
  - split: test
    path: data/test/**
---
'''
    zh='''# 发票查验验证码数据：全部新旧标注与历史档案

[English](README.en.md) · [数据schema](SCHEMA.md) · [来源与许可](DATA_PROVENANCE.md)

本仓库保存本项目此前爬取并标注的全部验证码及新3291批次，包含真实原图、完整文字、逐字颜色、题目模式、目标答案、必要审核事件与历史划分。当前唯一原图4773张：4750条reviewed监督样本（旧1471、新3279），23张不可读（旧11、新12）。旧新原图无交集。原图内容完整保留，私有原响应、票据字段和会话内容未进入此包。

## 当前训练与评测划分

|划分|旧图|新图|合计|
|---|---:|---:|---:|
|train|1188|2313|3501|
|validation|111|483|594|
|test|172|483|655|

23张不可读原图独立保存在unreadable/，不混入监督split；文字和答案为null、颜色为空，并保留原划分及审核状态。当前有效监督空答案为{empty}条；不可读的null不是有效空字符串答案。完整文字/逐字颜色对齐计数：{alignment}。

新3291最初以采集测试角色取得，在明确授权新训练后按父图像素分组、固定seed 20261206分成新train/val/test；原有旧图划分不改。已经用于辅助模型校准的61张全部进入train，不是留出测试。新483张test仅供模型/管线锁定后的最终一次评估；这份数据包不报告模型准确率，也不将数据公开等同于实际测试已完成。

整个新批次经过模型预填加人工审核，属于模型辅助审核数据，不能称独立盲测。旧172 test包含已参与过开发/检查的历史数据，尤其旧59张已曝光；旧172与新483应单独报告，不把它们合称655张全新盲测。历史版本中同一图片可能曾被称test或用于审核；当前分割不会抹去这种接触史。

## 读取当前ImageFolder

仅data/下的current配置是默认监督集，archive/与unreadable/均不是默认训练输入。数据卡的current配置只指向data/train、data/val、data/test。远端发布状态由实际仓库访问与commit核对，不由本卡预先宣称。

```python
from huggingface_hub import snapshot_download
from datasets import load_dataset
local = snapshot_download(
    "gong0907/tax-invoice-captcha-datasets", repo_type="dataset",
    allow_patterns=["data/**", "README.md", "SCHEMA.md"],
    # 可填入已发布commit作为revision，固定数据版本。
)
data = load_dataset("imagefolder", data_files={
    "train": local + "/data/train/**",
    "validation": local + "/data/val/**",
    "test": local + "/data/test/**",
})
```

每个split的metadata.jsonl以file_name对应同目录PNG。请同时下载metadata与图片。公开文件清单见files.json与SHA256SUMS.txt；清单不自包含其自身hash。

## 全部历史数据与版本

archive/versions.json逐项列出{versions}个逻辑版本/记录。包含旧父集、早期328监督快照、旧空监督导出、全文审核与颜色修订、模型辅助31/61快照、采集片段、完整新3291冻结源、当前合并和掩膜派生版本，以及所有本地已有合成训练/压力/补充测试版本。没有覆盖旧标签或用新split冒充历史split。

每版本metadata.jsonl保存当时记录及split，review-history.jsonl按原事件顺序保留有意义的标注字段与event_index；model-drafts.jsonl明确为suggested，不是真值。图像以archive/images/<hash前缀>/<sha256>.<ext>跨版本共享。file_name在archive metadata中相对仓库根目录；它不是可直接混入ImageFolder的当前样本行。父图、掩膜、不同颜色视图、重放采样行与不同版本不能相加当新增照片。加权real5保留重复采样行。

合成原图、黑色汉字、颜色均衡、6000/18000训练集、supplemental3000等单列synthetic-captcha域；合成标签并非人工真实站点标签，合成test不证明线上成功率。每版本index.json列生成器/字体名称和已有hash，字体文件没有随包再分发。

旧fpyzm测试644条由完整numeric数组使用原字符/颜色表解码；uint8图按round((x+1)*127.5)还原。原始数组保留在archive/legacy-arrays，状态为bundled_label_not_independently_relabelled，不能称新人工审核。31张与历史57图基准重合；与旧模型训练的独立性未知。截断旧train数组仅作incomplete-truncated-array档案保留，不构成完整训练集。metadata-only外部标签记录没有图片，不宣传100000可用图像。

历史16个公开文档裁剪及P02D后验变换使用独立public-document-benchmark域，只作OCR研究档案，不计入4773验证码；P02D不是新独立样本。所有来源与权利边界见DATA_PROVENANCE.md。

## 字段与题目语义

text保留图片从左到右完整文字和原大小写；colors逐字符对齐。target_mode/requested_modes取all、black、red、blue、yellow或unknown；all=全部文字，black=真正黑字，未知提示不以black兜底。source_prompt有原始提示文字时保留；历史图没有可核实提示时为null，不伪造题目。

保留id、image_sha256、parent_id、data_version、split/source_original_split、status/included、label_source、reviewed_at、captured_at、view及exposure等必要字段。labels和完整provenance没有原封复制；绝对路径、proposal_provenance、完整网址查询、HTTP/session、私人票据字段、密钥及概率cache均已从公开字段投影中排除。完整私有来源仍保留本地，公共index只记录元数据SHA或版本ID。

语义修订说明：派生target_mode/requested_modes/answer按真实source_prompt优先，其次显式requested_modes，再按legacy requested_colors解释（历史black通道=all）。仅显式requested_modes=['black']或真实黑色题目才为literal black。当前506条错误的派生black模式已改为all；另171条的target_mode原本all、但requested_modes仍由旧black通道错误转来，亦已修正。原legacy黑通道共677条，raw字段仍保留black。当前模式all2192/blue1495/red1036/yellow27，literal black为0；4750条答案与canonical answer_for一致，答案改动0。raw_*保留当时原始字段；历史孤立black标签缺题目上下文时不猜测，派生模式/答案为unknown/null。合成器直接target_color黑色按其生成器定义为字面黑色。

本仓库不报告新模型成绩。权重与所有历史模型档案：[HF模型](https://huggingface.co/gong0907/tax-invoice-captcha-ocr)。代码：[GitHub](https://github.com/VanGong1999/tax-invoice-captcha-ocr)。各链接的实际创建/公开状态需以Hub/GitHub为准。
'''.replace('{empty}',str(summary['empty_reviewed_answers'])).replace('{alignment}',json.dumps(summary['label_alignment_counts'],ensure_ascii=False)).replace('{versions}',str(len(versions)))
    en='''# Invoice-verification CAPTCHA datasets: all old/new annotations and historical versions

[中文](README.zh-CN.md) · [Schema](SCHEMA.md) · [Provenance and terms](DATA_PROVENANCE.md)

This archive retains every previously crawled and annotated CAPTCHA in this project together with the new3291 batch: original images, complete text, character colors, prompt modes, answers, meaningful review events and historical split lineage. There are 4,773 unique current originals: 4,750 reviewed examples (1,471 historical + 3,279 new) and 23 unreadable examples (11 historical + 12 new). The old/new image sets do not overlap. Private invoice fields, HTTP responses and session material are excluded.

## Current splits and exposure

|Split|Historical|New|Total|
|---|---:|---:|---:|
|train|1188|2313|3501|
|validation|111|483|594|
|test|172|483|655|

Unreadables remain in unreadable/ outside supervision, with null text/answer and empty colors, retaining their original split and review status. There are {empty} reviewed empty-string answers; null unreadable labels are a separate concept. Text/color alignment counts: {alignment}.

The new batch was originally collected under a test/review role and was subsequently authorized for training. Its parent pixel groups were split using seed 20261206, while historical image splits were preserved. The 61 examples previously used for assisted calibration are forced into train. The new 483 test examples are reserved for a single final evaluation after model and pipeline locking. This dataset package publishes no model scores and does not claim that evaluation has happened.

New annotations are model-assisted human review, not independent blind labels. Historical172 includes previously examined/development-exposed material, particularly the old59 set. Report historical172 and new483 separately; do not describe all655 as a new blind test. Historical roles and prior exposure remain visible in archived versions.

## Load current ImageFolder

Only data/ is the default supervised dataset. The current dataset-card configuration restricts files to data/train, data/val and data/test; archive/ and unreadable/ must not be automatically mixed into training.

```python
from huggingface_hub import snapshot_download
from datasets import load_dataset
local = snapshot_download(
    "gong0907/tax-invoice-captcha-datasets", repo_type="dataset",
    allow_patterns=["data/**", "README.md", "SCHEMA.md"],
    # Set revision to an actually published commit for reproducibility.
)
data = load_dataset("imagefolder", data_files={
    "train": local + "/data/train/**",
    "validation": local + "/data/val/**",
    "test": local + "/data/test/**",
})
```

Each split's metadata.jsonl file_name points to a PNG in the same directory. Download images and metadata together. files.json and SHA256SUMS.txt cover public file bytes; the checksum lists do not hash themselves. Publication availability is verified by the publisher against actual commits, not asserted by this prepared card.

## Historical archive

archive/versions.json indexes {versions} logical versions or records: the real parent set, initial328-reviewed snapshot, empty-supervision export, full reviewed and color-corrected versions, assisted31/61 snapshots, collection fragments, the frozen full new3291 source, current merged/masked versions, and all retained synthetic training/stress/supplemental-test versions. Historical labels and split assignments remain intact instead of being overwritten with the latest split.

Each version has metadata.jsonl and review-history.jsonl, the latter retaining meaningful fields in original event order with event_index. model-drafts.jsonl is explicitly suggested, never human truth. Shared image content lives under archive/images/<hash-prefix>/<sha256>.<ext>; archived file_name is relative to the repository root. Parent images, masks, color views, repeated weighted sampling rows and snapshots are not additional independent photographs. The real5 archive retains repeated sampling rows.

Synthetic original-style, black-Chinese, balanced-color, 6000/18000 and supplemental3000 sets use a separate synthetic-captcha domain. Synthetic labels are not real-site human annotations, and synthetic test scores would not establish online success. Per-version indexes provide generator/font names and recorded hashes; font binaries are not redistributed.

The complete legacy fpyzm test644 arrays are decoded with the original character/color tables; PNG pixels are reconstructed with round((x+1)*127.5). Original arrays are retained under archive/legacy-arrays. Labels are bundled_label_not_independently_relabelled, not new human review; 31 rows overlap the historical57 benchmark and independence from legacy model training is unknown. The truncated legacy train array is retained only as incomplete material, not a usable complete training set. External metadata-only material has no image archive and is not described as100000 available images.

The 16 public-document OCR crops and post-hoc P02D transform are separately marked public-document-benchmark and are excluded from the4,773 CAPTCHA count; P02D creates no new independent sample. See provenance and rights notes before reuse.

## Semantics, privacy and model links

text retains complete left-to-right text and original case. colors aligns one-to-one with characters where available. target_mode/requested_modes use all, black, red, blue, yellow or unknown: all selects every character, black selects genuinely black characters. Unknown prompts never silently become black. source_prompt is retained when verified; missing historical prompts remain null.

Public records include IDs/hashes, parent/version, current/original split, review/inclusion status, label source, dates, view and exposure. Source dictionaries are rebuilt from a positive field allowlist. Absolute local paths, nested proposal provenance, URL queries, HTTP/session material, private invoice values, keys and probability caches are excluded. Full private provenance remains local; public indexes retain metadata hashes or version identifiers only.

Semantic correction: derive modes from actual source_prompt first, explicit requested_modes second, then legacy requested_colors (whose historical black channel means all). Literal black requires an explicit black mode or a recognized black prompt. The506 incorrect derived black target modes are now all. Another171 records already had target_mode all but their requested_modes still reflected the legacy black proxy; those are corrected too. All677 original legacy-black values remain intact in raw fields. Current modes are all2192/blue1495/red1036/yellow27, with0 literal-black examples. All4750 answers match canonical answer_for and0 answers changed. raw_* fields preserve original source-row values; isolated historical black labels without question context remain unknown/null rather than being guessed. Synthetic target_color black follows its generator's literal-color definition.

This dataset card contains no new model results. [Model and historical checkpoint archive](https://huggingface.co/gong0907/tax-invoice-captcha-ocr) · [Code](https://github.com/VanGong1999/tax-invoice-captcha-ocr). Verify actual repository availability and release commits when using the links.
'''.replace('{empty}',str(summary['empty_reviewed_answers'])).replace('{alignment}',json.dumps(summary['label_alignment_counts'])).replace('{versions}',str(len(versions)))
    schema='''# Public record schema / 公开记录结构

Current ImageFolder: file_name is split-local; archive metadata: file_name is relative to repository root. image_sha256 is a SHA256 over exact image-file bytes, not decoded pixels. No private source path is needed to resolve a public image.

|Field|Type / meaning|
|---|---|
|id, data_version|String sample/version identifiers; duplicate IDs can occur as deliberate replay rows|
|file_name, image_sha256|Image location and exact file hash; null for record-only metadata|
|text|Complete original-case text; null for unreadable or unavailable truth|
|colors|Ordered character colors: black/red/blue/yellow/unknown; empty when unavailable|
|answer|Answer for target_mode; empty string is a known empty answer, null means unknown|
|target_mode, requested_modes|Canonical derived modes: prompt first, then explicit modes, then legacy requested_colors with black mapped to all; unknown prompts fail closed|
|raw_target_color, raw_color_instruction, raw_requested_colors, raw_requested_modes, raw_answer|Original source-row question/answer values, preserved without semantic rewriting; these are historical fields, not the canonical target|
|target_resolution, target_answer_status|Resolution authority and whether answer was recomputed from complete text/colors or remains unavailable|
|source_prompt|Verified displayed prompt, or null where unavailable|
|split, source_original_split|Version-specific assignment and known previous/source role|
|status, included|Review/generation/exclusion status and original inclusion flag; inclusion alone does not establish supervision eligibility|
|parent_id, view|Parent/derived-view lineage when recorded|
|label_source|Human, model-assisted, generated, legacy bundled, or explicitly unspecified source|
|reviewed_at, captured_at|Source review/capture date when present|
|evaluation_label, exposure|Model-assisted/development/seen/held-out limitations|
|label_alignment|aligned, not_available, or historical_mismatch; never silently repairs history|
|event_index, source_index|Original review-event order or legacy array row, where applicable|
|source_domain|real-captcha, synthetic-captcha, legacy-captcha-bundled, historical-captcha-evaluation, public-document-benchmark, external-metadata-only|

Archived incomplete/suggestion metadata must be filtered by status and validated for the intended task. History is not automatically a train set. Source SHA256 values identify the complete private source metadata while exposing none of its private fields. They are not signatures or proof of a license.
'''
    provenance='''# Data provenance, fonts and redistribution notes / 来源、字体与权利说明

Real CAPTCHA source: inv-veri.chinatax.gov.cn, collected for the owner's OCR project. Public fields contain a known source category and prompt, never full request/response/session data. The publisher authorized public distribution; this package does not claim that this authorization establishes third-party copyright ownership or a statutory license. No blanket MIT license is assigned to real images or labels.

真实验证码来自上述官方域。公开授权不被解释为自动取得第三方版权；真实图片和标注不默认MIT。原始来源JSON、私有票据、会话及绝对路径保留在本地，本包仅发布验证码内容及必要字段。

Synthetic generators derive from the ticket-captcha project and local reproducible wrappers. The upstream ticket-captcha code has an MIT notice (copyright2021 yczha); that code license does not automatically cover captured images, model weights or fonts. Each synthetic version's index.json records generator/font names and hashes when existing provenance provides them. Font binaries are intentionally not copied. No unverified font license is invented; consult the font's own distribution terms before regenerating/reusing assets.

合成器代码许可与生成图片、字体的权利分别列明。index中的hash用于定位既存来源，不是许可证。部分版本来源信息未在旧metadata中完整保留，缺失不补造。

Legacy fpyzm numeric arrays originate from the bundled historical project; collection dates, original relabeling and independence from legacy training are unverified. The package retains them as historical bundled data with unspecified redistribution terms, and marks the truncated training file explicitly incomplete. Small legacy numeric tables required to interpret original labels are included with their own hashes.

Public-document benchmark material:16 crops were obtained from publicly available raw.githubusercontent.com-hosted OCR examples (printed, handwriting, table, formula). They are a separate historical research domain, not private invoice PDFs and not additional real CAPTCHAs. The image-level original source metadata is retained locally; public metadata exposes only the known domain and hashes. This package does not assert MIT rights for those examples. P02D is a post-hoc transform of an existing crop.

No invoice PDFs, private invoice identifiers, private HTTP payloads, credentials, model weights or probability caches are included. This card intentionally omits a blanket repository-level license tag. Component rights and known gaps remain explicit; users must apply applicable source terms.
'''
    unindexed_count=sum(v.get('unindexed_image_files',0) for v in versions)
    zh+='\n另保留'+str(unindexed_count)+'张未列入历史manifest的生成残留图，单独记录于unindexed-images.jsonl，status为unindexed_image_archive_only、included=false、无伪造标签，不加入任何监督split。\n'
    en+='\nAnother '+str(unindexed_count)+' unindexed generated image remnants are retained separately in unindexed-images.jsonl as excluded archive-only material with null labels, outside every supervised split.\n'
    (output/'README.zh-CN.md').write_text(zh)
    (output/'README.en.md').write_text(en)
    (output/'README.md').write_text(yaml+zh+'\n---\n\n'+en)
    (output/'SCHEMA.md').write_text(schema)
    (output/'DATA_PROVENANCE.md').write_text(provenance)
    (output/'.gitattributes').write_text('*.png filter=lfs diff=lfs merge=lfs -text\n*.jpg filter=lfs diff=lfs merge=lfs -text\n*.npy filter=lfs diff=lfs merge=lfs -text\n')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory',type=Path,required=True);parser.add_argument('--current',type=Path,required=True)
    parser.add_argument('--live-images',type=Path,required=True);parser.add_argument('--old-images',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.output.is_symlink():raise ValueError('symlink output refused')
    current=args.current.resolve();store=ImageStore(args.output.resolve())
    if store.output==current or store.output.is_relative_to(current):raise ValueError('output must be separate from original data')
    sources=[(current/'source-snapshots/old',args.old_images),(current/'source-snapshots/live',args.live_images)]
    summary=stage_current(current,store,unreadable_sources=sources,expected_counts={'train':3501,'val':594,'test':655})
    if summary['reviewed']!=4750 or summary['unreadable']!=23:raise ValueError('full real-image coverage mismatch')
    versions=[];inventory=read_json(args.inventory)
    specs=list(inventory['datasets'])
    ids={s['id'] for s in specs}
    for spec in list(specs):
        root=Path(spec['source'])
        if spec['id']=='proposal-runs' and root.is_dir():
            for child in sorted(root.iterdir()):
                identifier='proposal-runs-'+child.name
                if child.is_dir() and identifier not in ids:
                    specs.append(dict(id=identifier,source=str(child),role='model-draft-history-not-human-truth'));ids.add(identifier)
    specs.append(dict(id='new3291-frozen-source-20261206-v1',source=str(current/'source-snapshots/live'),image_root=str(args.live_images),role='frozen-model-assisted-human-reviewed-source'))
    for spec in specs:
        if spec['id'].startswith('legacy-fpyzm'):result=stage_legacy_arrays(spec,store)
        elif Path(spec['source']).is_file():
            relative,sha=store.add(Path(spec['source']))
            row=public_record(dict(id=spec['id'],split='diagnostic',status='posthoc_transform',text=None),version=spec['id'],domain='public-document-benchmark');row.update(file_name=relative,image_sha256=sha)
            write_jsonl(store.output/'archive/versions'/spec['id']/'metadata.jsonl',[row]);result=dict(id=spec['id'],rows=1,role='posthoc-transform-no-new-independent-sample',unique_image_blobs=1,source_metadata_sha256={})
            write_json(store.output/'archive/versions'/spec['id']/'index.json',result)
        else:result=stage_version(spec,store)
        versions.append(result);print(json.dumps(dict(version=spec['id'],rows=result['rows']),ensure_ascii=False),flush=True)
    write_json(store.output/'archive/versions.json',versions)
    # Cards are generated separately from reviewed static prose, never copied from source provenance.
    write_json(store.output/'package-manifest.json',dict(schema='public-captcha-dataset-v1',current=summary,archive_versions=len(versions),archive_unique_image_blobs=len(store.blobs),privacy='positive field projection; original private provenance remains local',model_results='not included'))
    write_cards(store.output,summary,versions)
    verified=verify_package(store.output,expected_current={'train':3501,'val':594,'test':655},expected_unreadable=23)
    # Final file hashes also cover public labels and all allowed original legacy arrays.
    checks=[]
    for path in sorted(store.output.rglob('*')):
        if path.is_file() and path.name not in {'SHA256SUMS.txt','files.json'}:checks.append(dict(path=path.relative_to(store.output).as_posix(),bytes=path.stat().st_size,sha256=digest(path)))
    write_json(store.output/'files.json',checks)
    (store.output/'SHA256SUMS.txt').write_text(''.join(x['sha256']+'  '+x['path']+'\n' for x in checks))
    write_json(args.report,dict(**verified,current=summary,archive_versions=len(versions),archive_unique_image_blobs=len(store.blobs),public_file_paths=len(checks)+2,bytes=sum(x['bytes'] for x in checks),upload_folder=str(store.output)))
    print(json.dumps(dict(verified=True,output=str(store.output),current=summary,archive_versions=len(versions)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
