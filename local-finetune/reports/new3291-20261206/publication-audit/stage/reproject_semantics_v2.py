"""Rebuild metadata only from immutable original sources; never touch images or training."""
from pathlib import Path
from collections import Counter
import csv,json,sys
sys.path.insert(0,str(Path.cwd()/'local-finetune/scripts'))
import stage_public_captcha_datasets as s
from tax_captcha import requested_mode,parse_prompt,answer_for
root=Path('/path/to/captcha-assets/new3291-goal-20261206/publish/hf-datasets-v1')
report=Path(__file__).parent
current=Path('/path/to/captcha-assets/new3291-goal-20261206/data/real-reviewed3291-plus-old-full-v1')
receipt=s.read_json(report/'verification.json')
s.write_json(report/'verification.before-semantic-fix.json',receipt)
inv=s.read_json(report.parent/'PRIVATE-current-inventory.json')
versions=s.read_json(root/'archive/versions.json');version_index={x['id']:x for x in versions}
specs={x['id']:x for x in inv['datasets']}
proposal_root=Path(specs['proposal-runs']['source'])
for child in proposal_root.iterdir():
    if child.is_dir():specs['proposal-runs-'+child.name]=dict(id='proposal-runs-'+child.name,source=str(child),role='model-draft-history-not-human-truth')
specs['new3291-frozen-source-20261206-v1']=dict(id='new3291-frozen-source-20261206-v1',source=str(current/'source-snapshots/live'),role='frozen-model-assisted-human-reviewed-source')
changes={};source_checks=0

def project_file(path,source_rows,version,domain_fn,context=None,history=False):
    previous=s.read_jsonl(path);assert len(previous)==len(source_rows),(version,path.name,'row-count')
    rows=[];counts=Counter()
    for i,(raw,old) in enumerate(zip(source_rows,previous)):
        raw=dict(raw)
        raw.setdefault('id',str(raw.get('sha256') or f'row-{i:06d}'))
        assert str(raw['id'])==old['id'],(version,path.name,i,'id')
        new=s.public_record(raw,version=version,domain=domain_fn(raw),question_context=(context or {}).get(str(raw['id'])))
        for key in ['file_name','image_sha256','event_index','source_index']:
            if key in old:new[key]=old[key]
        if new['target_mode']!=old['target_mode']:counts['mode_changes']+=1
        if new['requested_modes']!=old['requested_modes']:counts['requested_modes_changes']+=1
        if new['answer']!=old['answer']:counts['answer_changes']+=1
        if new['status']!=old['status'] or new['text']!=old['text'] or new['colors']!=old['colors']:raise ValueError('semantic reprojection must preserve label/status')
        rows.append(new)
    s.write_jsonl(path,rows)
    return dict(rows=len(rows),**dict(counts))

for version in versions:
    identifier=version['id'];folder=root/'archive/versions'/identifier;spec=specs.get(identifier)
    if not spec:raise ValueError('missing source specification')
    source=Path(spec['source'])
    for name,want in version.get('source_metadata_sha256',{}).items():
        assert s.digest(source/name)==want,(identifier,name,'source metadata changed')
        source_checks+=1
    files={}
    if source.is_file() or identifier.startswith('legacy-fpyzm'):
        path=folder/'metadata.jsonl'
        if path.exists():
            previous=s.read_jsonl(path);inputs=[]
            for old in previous:
                # Array-converted legacy data is an explicit full-text view, not a fabricated website prompt.
                raw={k:old[k] for k in ['id','text','colors','status','included','split','label_source'] if k in old}
                if identifier=='legacy-fpyzm-test':raw['target_color']='all'
                inputs.append(raw)
            files[path.name]=project_file(path,inputs,identifier,lambda r:'legacy-captcha-bundled' if identifier.startswith('legacy-fpyzm') else 'public-document-benchmark')
    else:
        original,manifest=s.source_rows(source)
        if not original and (source/'labels.csv').is_file() and 'metadata-only' in identifier:
            with (source/'labels.csv').open() as stream:original=[dict(id=Path(r['filename']).stem,text=r['label'],status='external_labels_without_images',label_source='external_csv_no_images',split='unassigned') for r in csv.DictReader(stream)]
        events=s.label_events(source);latest={str(e['id']):e for e in events if e.get('id')}
        contexts={str(r['id']):r for r in original if r.get('id')}
        inputs=[]
        for i,raw in enumerate(original):
            row=dict(raw);row.setdefault('id',str(row.get('sha256') or f'row-{i:06d}'))
            if str(row['id']) in latest:row.update({k:v for k,v in latest[str(row['id'])].items() if k not in {'image','split'}})
            inputs.append(row)
        metadata=folder/'metadata.jsonl'
        if metadata.exists():files[metadata.name]=project_file(metadata,inputs,identifier,lambda r:s.row_domain(r,spec))
        history=folder/'review-history.jsonl'
        if history.exists():files[history.name]=project_file(history,[e for e in events if e.get('id')],identifier,lambda r:s.row_domain(r,spec),context=contexts,history=True)
        for draft in s.DRAFT_FILES:
            input_file=source/draft
            output_file=folder/('model-drafts.jsonl' if draft=='proposals.jsonl' else 'model-drafts.'+draft)
            if input_file.exists() and output_file.exists():
                inputs=[{**r,'status':'suggested'} for r in s.read_jsonl(input_file) if r.get('id')]
                files[output_file.name]=project_file(output_file,inputs,identifier,lambda r:s.row_domain(r,spec),context=contexts)
    orphan_file=folder/'unindexed-images.jsonl'
    if orphan_file.exists():
        previous=s.read_jsonl(orphan_file);inputs=[{k:r[k] for k in ['id','split','status','included']} for r in previous]
        files[orphan_file.name]=project_file(orphan_file,inputs,identifier,lambda r:s.row_domain(r,spec))
    version['semantic_view_schema']='canonical-question-v2-with-source-raw-fields'
    version['semantic_projection_changes_from_first_stage']=files
    s.write_json(folder/'index.json',version);changes[identifier]=files
    print(identifier,flush=True)
s.write_json(root/'archive/versions.json',versions)

old_current={}
for split in ['train','val','test']:
    for row in s.read_jsonl(root/'data'/split/'metadata.jsonl'):old_current[row['id']]=row
live,_=s.source_rows(current/'source-snapshots/live');live={r['id']:r for r in live}
source_rows,_=s.source_rows(current)
new_by_split={k:[] for k in ['train','val','test']};counts=Counter();mode_changes=Counter();answer_changes=0;requested_changes=0;mode_ids=[]
for raw in source_rows:
    row=dict(raw)
    for key in ['source_prompt','requested_modes','captured_at']:
        if key not in row and key in live.get(row['id'],{}):row[key]=live[row['id']][key]
    if row['id'] in live:row.setdefault('label_source','model_assisted_human')
    target=requested_mode(row)
    if row.get('source_prompt'):assert parse_prompt(row['source_prompt'])==target
    want=answer_for(row['text'],row['colors'],target)
    new=s.public_record(row,version='current-real-20261206-v1',domain='real-captcha');old=old_current[row['id']]
    assert new['target_mode']==target and new['answer']==want
    for key in ['file_name','image_sha256','exposure']:new[key]=old[key]
    assert new['image_sha256']==row['id']
    if old['target_mode']!=target:mode_changes[old['target_mode']+'->'+target]+=1;mode_ids.append(row['id'])
    answer_changes+=old['answer']!=want;requested_changes+=old['requested_modes']!=new['requested_modes'];counts[target]+=1
    new_by_split[row['split']].append(new)
assert dict(counts)=={'all':2192,'blue':1495,'red':1036,'yellow':27}
assert dict(mode_changes)=={'black->all':506} and answer_changes==0
for split,rows in new_by_split.items():s.write_jsonl(root/'data'/split/'metadata.jsonl',rows)
old_unreadable={r['id']:r for r in s.read_jsonl(root/'unreadable/metadata.jsonl')};unreadable=[]
for name in ['old','live']:
    metadata_root=current/'source-snapshots'/name;original,_=s.source_rows(metadata_root);original={r['id']:r for r in original}
    latest={r['id']:r for r in s.label_events(metadata_root)}
    for identifier,event in latest.items():
        if event.get('status')!='unreadable':continue
        raw={**original[identifier],**event};raw['source_original_split']=original[identifier]['split']
        row=s.public_record(raw,version='current-real-20261206-v1',domain='real-captcha')
        for key in ['file_name','image_sha256']:row[key]=old_unreadable[identifier][key]
        unreadable.append(row)
assert len(unreadable)==23
s.write_jsonl(root/'unreadable/metadata.jsonl',sorted(unreadable,key=lambda r:r['id']))
summary=s.read_json(root/'current-summary.json');summary['mode_counts']=dict(counts);summary['canonical_semantics_version']='question-v2-prompt-explicit-legacy';summary['mode_changes_from_first_stage']=506;summary['answer_changes_from_first_stage']=0
s.write_json(root/'current-summary.json',summary)
package=s.read_json(root/'package-manifest.json');package.update(schema='public-captcha-dataset-v2',current=summary,question_semantics='source_prompt > explicit requested_modes > legacy requested_colors (black means all); raw fields retained')
s.write_json(root/'package-manifest.json',package)
s.write_cards(root,summary,versions)
audit=dict(verified=True,current_rows=4750,mode_counts=dict(counts),mode_changes=dict(mode_changes),requested_modes_changed=requested_changes,answer_changes=answer_changes,literal_black_current=0,all_answers_match_canonical=True,prompt_vs_explicit_conflicts=0,source_metadata_hashes_unchanged=source_checks,changed_mode_ids=mode_ids,archive_projection_changes=changes)
s.write_json(report/'semantic-audit-v2.json',audit)
print(json.dumps({k:v for k,v in audit.items() if k not in ['changed_mode_ids','archive_projection_changes']},ensure_ascii=False,indent=2))
