"""Read metadata only. No weight deserialization, inference, network, copying, or hashing."""
from pathlib import Path
from collections import Counter,defaultdict
import json,re,os,datetime
BASE=Path.cwd(); P=BASE/'local-finetune'; OUT=P/'reports/new3291-20261206/publication-audit'
def load(p):return json.loads(Path(p).read_text())
def save(name,data): (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def files(p):
 if p.is_file():return [p]
 out=[]
 if not p.is_dir():return out
 for root,ds,fs in os.walk(p,followlinks=False):
  ds[:]=[d for d in ds if d not in {'.venv','.venv-mps-full-data','__pycache__','.git','node_modules'}]
  out.extend(Path(root)/f for f in fs if f!='.DS_Store' and not (Path(root)/f).is_symlink())
 return out
OLD=load(P/'huggingface-documentation/models/model-catalog.json'); WORK=load(P/'huggingface-documentation/full-data-20261201-working-v1/working-catalog.json'); DS=load(P/'huggingface-documentation/datasets/dataset-catalog.json')
known={}
logical_hashes={}
for m in OLD['versions']:
 for g in m.get('groups',[]):
  known[g['source_path']]=g.get('sha256')
  logical_hashes[(m['id'],g.get('relative_weight'))]=(g.get('sha256'),g.get('bytes'))
for m in WORK['models']:
 for x in m.get('checkpoints',[])+m.get('files',[]):
  f=x.get('file',''); f=str(P/f[8:]) if f.startswith('project/') else f
  known[f]=x.get('sha256')
assets=[]
for f in sorted((P/'reports/external-assets').glob('*.json')):
 d=load(f); root=Path(d['path']); rec=[]
 for x in d['files']:
  q=root/x['path']; known[str(q)]=x.get('sha256'); rec.append(dict(path=x['path'],recorded_bytes=x['size'],exists=q.is_file(),current_bytes=q.stat().st_size if q.is_file() else None,sha256=x.get('sha256')))
 assets.append(dict(id=d['archive_name'],logical_id=root.name,source=str(root),kind=d['kind'],registered_files=len(rec),recorded_bytes=sum(x['recorded_bytes'] for x in rec),missing=sum(not x['exists'] for x in rec),size_mismatches=sum(x['exists'] and x['current_bytes']!=x['recorded_bytes'] for x in rec),files=rec))
roots={str(x.resolve()):dict(id=x.name,source=str(x.resolve()),origin='local-runs') for x in (P/'runs').iterdir() if x.is_dir()}
for f in sorted((P/'reports/external-runs').glob('*.json')):
 d=load(f); q=Path(d['path']);roots[str(q.resolve())]=dict(id=q.name,source=str(q),origin='external-run-registry',pointer=str(f.relative_to(BASE)))
weight_suffixes={'.pt','.pdparams','.pdiparams','.safetensors','.onnx','.h5','.pb'}
run_entries=[]; artifact_files=[]
def record_weight(q,root):
 h=known.get(str(q));ev='existing catalog/asset registry' if h else None
 if not h and root.is_dir():
  prior=logical_hashes.get((root.name,q.relative_to(root).as_posix()))
  if prior and prior[1]==q.stat().st_size:h=prior[0];ev='historical logical-version/relative-path hash plus current size; relocated root, not rehashed'
 side=Path(str(q)+'.sha256')
 if side.is_file():
  s=side.read_text().strip().split()[0]
  if re.fullmatch('[0-9a-fA-F]{64}',s):h=s.lower();ev='existing SHA256 sidecar (not rehashed)'
 return dict(relative_path=q.relative_to(root).as_posix() if root.is_dir() else q.name,source=str(q),bytes=q.stat().st_size,recorded_sha256=h,hash_evidence=ev)
for d in roots.values():
 q=Path(d['source']); fs=files(q); ws=[record_weight(x,q) for x in fs if x.suffix in weight_suffixes];opt=[x for x in fs if x.suffix in {'.pdopt','.states'}]
 meta={}
 for n in ['summary.json','status.json']:
  if (q/n).is_file():
   z=load(q/n);meta[n]={k:z[k] for k in ['completed_epochs','best_epoch','best_validation_exact','status','stopped_early'] if k in z}
 role='configuration-only' if not ws and q.name.startswith('cuda-') else 'failed-probe-no-checkpoint' if not ws else 'diagnostic/resume-probe' if 'resume-proof' in q.name else 'training-run'
 d.update(role=role,exists=q.is_dir(),weight_files=ws,weight_paths=len(ws),weight_bytes=sum(x['bytes'] for x in ws),optimizer_state_files=len(opt),optimizer_state_bytes=sum(x.stat().st_size for x in opt),optimizer_state_companions=[dict(relative_path=x.relative_to(q).as_posix(),source=str(x),bytes=x.stat().st_size) for x in opt],support_candidates=[dict(relative_path=x.relative_to(q).as_posix(),source=str(x),bytes=x.stat().st_size,review_required=True) for x in fs if x.name in {'config.json','training-contract.json','dataset-identity.json','source-sha256.json','invocation.json','summary.json','history.json','best.json','warm-start.json','resume-report.json','report.json'} or x.name.endswith('.sha256')],metadata=meta)
 run_entries.append(d);artifact_files.extend(ws)
model_roots=[]
for q in sorted((P/'models').iterdir()):
 if q.name=='.DS_Store':continue
 ws=[record_weight(x,q) for x in files(q) if x.suffix in weight_suffixes]
 model_roots.append(dict(id=q.name,source=str(q),exists=q.exists(),weight_paths=len(ws),weight_bytes=sum(x['bytes'] for x in ws),weight_files=ws));artifact_files.extend(ws)
# Prepared artifacts located by the historical working catalog can live under reports/.
for m in WORK['models']:
 src=m.get('source','')
 if src.startswith('project/reports/'):
  q=P/src[8:]; ws=[record_weight(x,q) for x in files(q) if x.suffix in weight_suffixes]
  if ws:model_roots.append(dict(id=m['id'],source=str(q),origin='working-catalog-reports-artifact',historical_role=m['role'],weight_paths=len(ws),weight_bytes=sum(x['bytes'] for x in ws),weight_files=ws));artifact_files.extend(ws)
for q in sorted((P/'exports').iterdir()):
 ws=[record_weight(x,q) for x in files(q) if x.suffix in weight_suffixes]
 model_roots.append(dict(id='export-'+q.name,source=str(q),exists=q.exists(),weight_paths=len(ws),weight_bytes=sum(x['bytes'] for x in ws),weight_files=ws));artifact_files.extend(ws)
for a in assets:
 q=Path(a['source']);ws=[record_weight(q/x['path'],q) for x in a['files'] if Path(x['path']).suffix in weight_suffixes and x['exists']]
 if ws:model_roots.append(dict(id=a['logical_id'],source=a['source'],origin='external-asset-registry',weight_paths=len(ws),weight_bytes=sum(x['bytes'] for x in ws),weight_files=ws));artifact_files.extend(ws)
# Dataset metadata is assembled from existing catalogs and directory entry metadata; no label/raw-response files are opened.
datasets={}
for x in DS['datasets']:
 datasets[x['id']]=dict(id=x['id'],role='historical-dataset',record_counts=x.get('included_splits'),historical_catalog_image_count=x.get('source_image_files'),catalog_as_of='2026-12-01',source=x.get('source_path'))
for x in WORK['datasets']:
 y=datasets.setdefault(x['id'],dict(id=x['id'])); y.update(role=x['role'],record_counts=x['record_counts'],lineage_note=x.get('lineage_note'),catalog_as_of=WORK['generated_utc'])
for q in (P/'data').iterdir():
 if not q.is_dir():continue
 y=datasets.setdefault(q.name,dict(id=q.name,role='unclassified-data-directory'));fs=files(q)
 y.update(source=str(q),exists=True,metadata_file_count=len(fs),metadata_bytes=sum(x.stat().st_size for x in fs),image_file_count=sum(x.suffix.lower() in {'.png','.jpg','.jpeg','.webp','.bmp'} for x in fs))
for a in assets:
 if '/data/' in a['source'] or 'metadata-only' in a['logical_id']:
  y=datasets.setdefault(a['logical_id'],dict(id=a['logical_id'],role='unclassified-registered-data'));y.update(source=a['source'],exists=Path(a['source']).is_dir(),metadata_file_count=a['registered_files'],metadata_bytes=a['recorded_bytes'],image_file_count=sum(Path(x['path']).suffix.lower() in {'.png','.jpg','.jpeg','.webp','.bmp'} for x in a['files']),registry_kind=a['kind'],registry_pointer=a['id'])
# Public code candidates: contents are scanned only for path/credential indicator categories, never printed.
candidates=[]
groups=[('local-training','local-finetune/scripts'),('local-tests','local-finetune/tests'),('upstream-ticket','captcha-workspace/ticket-captcha/src'),('upstream-tests','captcha-workspace/ticket-captcha/tests'),('legacy-fpyzm','captcha-workspace/captcha/fpyzm'),('historical-benchmark','测试记录/scripts'),('historical-research','研究与实测记录/scripts'),('historical-research-source','研究与实测记录/sources')]
for group,folder in groups:
 for q in files(BASE/folder):
  if 'vendor' in q.parts or q.suffix not in {'.py','.html','.js','.ts','.sh','.txt','.toml','.yml','.yaml'}:continue
  s=q.read_text(errors='replace');flags=[]
  checks={'absolute-local-path':r'/(?:Users|Volumes|home|mnt)/','credential-indicator':r'(?i)(?:api[_-]?key|access[_-]?token|password|secret|oss_access|authorization|bearer)','business-field-reference':r'(?i)(?:invoice|发票|fphm|fpdm|kprq|jym)','network-or-session-code':r'(?i)(?:requests\.|urllib|cookie|session|fetch\()'}
  for name,pat in checks.items():
   lines=[i for i,l in enumerate(s.splitlines(),1) if re.search(pat,l)]
   if lines:flags.append(dict(category=name,line_numbers=lines))
  candidates.append(dict(source=q.relative_to(BASE).as_posix(),bytes=q.stat().st_size,component=group,status='candidate-needs-sanitization-review' if flags else 'candidate-static-review-only',review_flags=flags,target_hint='training/scripts/' +q.name if group=='local-training' else 'tests/'+q.name if group=='local-tests' else None))
for q in [P/'requirements-training.txt',P/'requirements-macos.lock.txt',BASE/'captcha-workspace/ticket-captcha/main.py',BASE/'captcha-workspace/ticket-captcha/LICENSE']:
 candidates.append(dict(source=q.relative_to(BASE).as_posix(),bytes=q.stat().st_size,component='environment-or-entrypoint-or-license',status='candidate-needs-manual-review'))
unique_paths={x['source']:x for x in artifact_files}
hashes=defaultdict(list)
for x in unique_paths.values():
 if x['recorded_sha256']:hashes[x['recorded_sha256']].append(x['source'])
summary=dict(generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),method='filesystem metadata plus existing registries/catalogs/SHA256 sidecars; no hash recomputation/model load/network',registered_run_entries=len(run_entries),run_weight_paths=sum(x['weight_paths'] for x in run_entries),run_weight_bytes=sum(x['weight_bytes'] for x in run_entries),run_optimizer_state_files=sum(x['optimizer_state_files'] for x in run_entries),run_optimizer_state_bytes=sum(x['optimizer_state_bytes'] for x in run_entries),unique_weight_source_paths=len(unique_paths),unique_weight_path_bytes=sum(x['bytes'] for x in unique_paths.values()),weight_paths_with_recorded_hash=sum(bool(x['recorded_sha256']) for x in unique_paths.values()),recorded_full_file_hash_groups=len(hashes),same_hash_extra_paths=sum(len(x)-1 for x in hashes.values()),registered_asset_entries=len(assets),registered_asset_bytes=sum(x['recorded_bytes'] for x in assets),dataset_entries=len(datasets),code_candidates=len(candidates),new3291_model_status='not trained or evaluated by this audit; no new-result claim')
private=dict(summary=summary,runs=run_entries,model_assets=model_roots,datasets=list(datasets.values()),registered_assets=assets,same_hash_aliases=[dict(sha256=h,paths=ps) for h,ps in hashes.items() if len(ps)>1],visibility='PRIVATE LOCAL ONLY: absolute source locators and unsanitized registry names; never upload this file')
save('PRIVATE-current-inventory.json',private)
public=dict(summary=summary,warning='planning manifest, not proof of upload, license clearance, full cryptographic integrity, or new3291 results',runs=[{k:v for k,v in x.items() if k in {'id','role','exists','weight_paths','weight_bytes','optimizer_state_files','optimizer_state_bytes','metadata'}} for x in run_entries],model_assets=[{k:v for k,v in x.items() if k in {'id','weight_paths','weight_bytes','exists','origin'}} for x in model_roots],datasets=[{k:v for k,v in x.items() if k not in {'source','registry_pointer'}} for x in datasets.values()],historical_model_card_counts=OLD['counts'],historical_snapshot_warning='2026-12-01 catalog and working snapshot contain stale status/metrics; retain as history, do not call these current new3291 results')
asset_role_map={'PP-OCRv5_mobile_rec_pretrained.pdparams': 'upstream-pretrained-weights-only', 'diagnostic-restored-bn.pdparams': 'diagnostic-bn-restoration', 'hf-mobile': 'empty-local-directory-not-a-model', 'hf-server-full-data-20261201': 'upstream-pretrained', 'hf-v5-domain-mixed-e09-20261201-v1': 'trained-weights-only-export', 'hf-v5-domain-mixed-e14-colorfix-20261201-v1': 'trained-weights-only-export', 'domain-head-pretrained-candidate': 'untrained-head-preparation', 'export-frozen-bn': 'paddle-static-inference-export', 'domain-balanced-e03-e04-average-v1': 'averaged-weights-only-no-optimizer-rng', 'hf-domain-balanced-e03-e04-average-v1': 'averaged-weights-only-export', '485a9a9781535ad477de3b1eea5f96a2e7300d8d': 'upstream-pretrained-mobile', '542979d7cc3791732bb12af35313a6840952d79f': 'upstream-pretrained-server', 'hf-v6-domain-pretrained-probe-20261201-v1': 'untrained-pretrained-domain-probe', 'hf-v6-medium-20261201': 'upstream-pretrained', 'migration-probe-v1': 'migration-diagnostic', '20261201-v1': 'selected-inference-bundle-v1', '20261201-v2': 'selected-inference-bundle-v2', '20261201-v3': 'selected-inference-bundle-v3-mode-semantics-no-new-training', 'server-migration-v1': 'migration-diagnostic', 'v6-cpu-one-step-probe-20261201-v1': 'one-step-training-probe-weights-only'}
for m in public['model_assets']:m['role']=asset_role_map.get(m['id'],'unclassified-needs-source-review')
public['current_dataset_report_from_main_task']={'status': 'reported verified by main task dataset agent; authoritative frozen manifest required before release', 'old_new_image_overlap': 0, 'unique_original_images': 4773, 'reviewed': 4750, 'reviewed_old': 1471, 'reviewed_new': 3279, 'unreadable': 23, 'unreadable_old': 11, 'unreadable_new': 12, 'preserve': 'all old/new reviewed images, unreadables, historical annotations/corrections/split lineage; not only newest version'}
public['historical_checkpoint_group_limits']={'incomplete_resume_groups_recorded_by_old_catalog': 3, 'note': 'Use original missing-file facts; never synthesize optimizer/state. New checkpoint schema and runtime compatibility require main-task validation.'}
save('public-logical-inventory.DRAFT.json',public)
save('github-code-candidates.DRAFT.json',dict(status='not an upload allowlist until review flags are resolved',candidates=candidates,exclude=['all real images and real labels','all model weights and checkpoints including embedded arrays','all data/, models/, runs/, external-assets/, external-runs/, exports/, eval-cache/','raw responses, cookies, sessions, captured headers','invoice PDFs/CSVs and business field values','tokens, keys, credential files, .env','venvs, caches, private logs, absolute local source locators','old generated reports with actual images or private provenance']))
print(json.dumps(summary,ensure_ascii=False,indent=2))
print('RUNS',[(x['id'],x['role'],x['weight_paths']) for x in run_entries])
print('MISSING ASSETS',[(x['logical_id'],x['missing'],x['size_mismatches']) for x in assets if x['missing'] or x['size_mismatches']])
