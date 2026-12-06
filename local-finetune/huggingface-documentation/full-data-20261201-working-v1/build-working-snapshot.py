"""Additive local documentation only. No inference, network, training, TEST evaluation or old documentation edits."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import hashlib,json,sys,re,os
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];EXT=Path('/path/to/captcha-assets/full-data-goal-20261201');REP=ROOT/'reports/full-data-goal-20261201'
J=lambda p:json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def logical(p):
 s=str(p)
 for root,prefix in [(EXT,'external-full-data'),(ROOT,'project')]:
  if s==str(root):return prefix
  if s.startswith(str(root)+'/'):return prefix+'/'+s[len(str(root))+1:]
 return s
now=datetime.now(timezone.utc).isoformat();status_bytes=(REP/'status.json').read_bytes();status=json.loads(status_bytes)
oldfiles=sorted((ROOT/'huggingface-documentation/models').rglob('README*.md'))+[ROOT/'huggingface-documentation/models/model-catalog.json']
oldhash={str(p):sha(p) for p in oldfiles}
registry=[]
for p in sorted((ROOT/'reports/external-assets').glob('*.json')):
 a=J(p)
 if str(EXT) in a['path']:registry.append((p,a))
runpaths=[ROOT/'runs/full-data-server-pretrained-lr1e4-v1',ROOT/'runs/full-data-server-synthetic6000-prewarm-v1']
runptr={}
for p in (ROOT/'reports/external-runs').glob('*.json'):
 a=J(p)
 if str(EXT) in a['path']:runpaths.append(Path(a['path']));runptr[a['path']]=p
runpaths=sorted(set(runpaths));active=Path(status['current_run'])
models=[];datasets=[];aux=[];inventory=[];problems=[];hashes={};hashsource={}
for ptr,a in registry:
 for x in a['files']:
  p=Path(a['path'])/x['path'];hashes[str(p)]=x['sha256'];hashsource[str(p)]=logical(ptr)
for report in ['official-server-model-verification.json','v6-official-model-verification.json']:
 d=J(REP/report);r=ROOT/'models/hf-server-full-data-20261201' if report.startswith('official') else EXT/'models/hf-v6-medium-20261201'
 fs=d['files'];fs=fs.items() if isinstance(fs,dict) else [(x['file'],x['sha256']) for x in fs]
 for f,h in fs:hashes[str(r/f)]=h;hashsource[str(r/f)]=logical(REP/report)
# A private locator inventory is deliberately separate from publishable catalog/cards.
def file_record(p,owner,role='support',expected=None,allow_rehash=False):
 p=Path(p)
 if not p.is_file():problems.append('missing: '+logical(p));return None
 st=p.stat();h=hashes.get(str(p));e=hashsource.get(str(p))
 side=Path(str(p)+'.sha256')
 if side.is_file() and p.suffix=='.pt':
  parts=side.read_text().strip().split();h=parts[0];e=logical(side)
  if len(parts)<2 or parts[1].lstrip('*')!=p.name or not re.fullmatch('[0-9a-f]{64}',h):problems.append('bad sidecar: '+logical(side))
 if not h and (p.stat().st_size<8*1024*1024 or allow_rehash):h=sha(p);e='CPU SHA256 generated for quiescent file'
 end=p.stat()
 if (st.st_size,st.st_mtime_ns)!=(end.st_size,end.st_mtime_ns):problems.append('changed during snapshot: '+logical(p));return None
 if expected is not None and st.st_size!=expected:problems.append('registered byte-size mismatch: '+logical(p))
 rec=dict(artifact=owner,file=logical(p),bytes=st.st_size,sha256=h,sha256_evidence=e,mtime_ns=st.st_mtime_ns,role=role)
 inventory.append(dict(**rec,private_source_path=str(p)));return rec
for run in runpaths:
 isactive=run==active;summary=J(run/'summary.json') if (run/'summary.json').is_file() and not isactive else None;c=J(run/'config.json')
 m=dict(id=run.name,role='active-training' if isactive else 'completed-training',status='RUNNING' if isactive else 'COMPLETED',source=logical(run),pointer=logical(runptr[str(run)]) if str(run) in runptr else None,planned_epochs=c.get('epochs'),summary=summary,configuration={k:c.get(k) for k in ['device','epochs','batch','lr','patience','seed','checkpoint_schema','data_kind','channel_order','freeze_bn_statistics'] if k in c},checkpoints=[])
 # Do not inherit initialization best.json as active training's best result.
 if not isactive and (run/'best.json').exists():m['run_best_epoch']=J(run/'best.json').get('epoch')
 for p in sorted(run.glob('*.pt')):
  if p.name.endswith('.tmp') or not Path(str(p)+'.sha256').is_file():continue
  rec=file_record(p,m['id'],'checkpoint'); epoch=int(re.search(r'(\d+)',p.stem).group(1));rec.update(epoch=epoch,stage='initialization' if epoch==0 else 'completed-epoch',resume='schema2; requires matching actual records, source contract, vocabulary, RNG and optimizer layout')
  metrics=run/(p.stem+'-metrics.json')
  if metrics.exists():
   d=J(metrics);rec['metrics']={k:{x:d[k].get(x) for x in ['samples','accepted_exact','raw_case_exact','cer','needs_review']} for k in ['full','target'] if k in d};rec['metric_domain']='synthetic256' if 'prewarm' in run.name else 'real111 full + legacy HSV target diagnostic';rec['metric_source']=logical(metrics)
  rec['required_support']=[logical(x) for x in [Path(str(p)+'.sha256'),run/'config.json',run/'training-contract.json',run/'dataset-identity.json',run/'source-sha256.json']];m['checkpoints'].append(rec)
 for p in sorted(run.rglob('*')):
  if not p.is_file() or p.suffix=='.pt' or p.name.endswith('.tmp') or p.suffix=='.log':continue
  if isactive and p.name in ['history.json','best.json']:continue
  file_record(p,m['id'])
 m['retained_checkpoint_count']=len(m['checkpoints']);models.append(m)
# Additional actual HF directories and non-resumable averaging state, not a final selected bundle.
hfdirs=[(ROOT/'models/hf-server-full-data-20261201','pretrained','PaddlePaddle/PP-OCRv5_server_rec_safetensors','542979d7cc3791732bb12af35313a6840952d79f'),(ROOT/'models/hf-v5-domain-mixed-e09-20261201-v1','weights-only-derived','PaddlePaddle/PP-OCRv5_server_rec_safetensors',None),(ROOT/'models/hf-v5-domain-mixed-e14-colorfix-20261201-v1','weights-only-derived','PaddlePaddle/PP-OCRv5_server_rec_safetensors',None),(REP/'domain-head/candidate-hf','probe-untrained','PaddlePaddle/PP-OCRv5_server_rec_safetensors',None),(EXT/'models/hf-v6-medium-20261201','pretrained','PaddlePaddle/PP-OCRv6_medium_rec_safetensors','024cad6a831de75c2c3c26e711ba8c4a82ccd24b'),(EXT/'models/hf-domain-balanced-e03-e04-average-v1','weights-only-average','PaddlePaddle/PP-OCRv5_server_rec_safetensors',None)]
for r,role,base,rev in hfdirs:
 mid=r.name if r.name!='candidate-hf' else 'domain-head-pretrained-candidate';m=dict(id=mid,role=role,status='PREPARED_NOT_FINAL',source=logical(r),library_name='transformers',base_model=base,pinned_revision=rev,resumable=False,files=[])
 pp=J(r/'preprocessor_config.json');chars=pp['character_list'];m['character_list_count']=len(chars);m['character_list_sha256']=hashlib.sha256(json.dumps(chars,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest();m['character_hash_encoding']='UTF-8 compact JSON list, ensure_ascii=False, separators comma/colon'
 for p in sorted(r.glob('*')):
  if p.is_file() and p.name not in ['.DS_Store']:m['files'].append(file_record(p,mid,'weight' if p.suffix=='.safetensors' else 'support',allow_rehash=p.suffix=='.safetensors' and str(p) not in hashes))
 if role=='probe-untrained':m['note']='Vocabulary-restricted official pretrained probe; not enabled/trained/deployed.'
 if role=='weights-only-average':m['note']='Equal epoch03/04 trainable-parameter average; identical buffers retained. No Adam/RNG, not resumable, not SWA claim, not final lock/export.'
 models.append(m)
r=EXT/'averaging-candidates/domain-balanced-e03-e04-average-v1';mid=r.name+'-weights-only-pt';m=dict(id=mid,role='weights-only-average',source=logical(r),resumable=False,status='PREPARED_NOT_FINAL',files=[])
for p in r.glob('*'):
 if p.is_file():m['files'].append(file_record(p,mid,'weight' if p.suffix=='.pt' else 'provenance'))
models.append(m)
# Dataset names are actual directories; never open current human-history/live-review files.
dataroots=sorted([p for p in (ROOT/'data').glob('*') if p.is_dir() and ('full' in p.name or 'replay' in p.name)])
dataroots+=sorted(p for p in (EXT/'data').glob('*') if p.is_dir() and not any(x in p.name for x in ['real-assisted','real-blind']))
byroot={a['path']:(ptr,a) for ptr,a in registry}
for r in dataroots:
 mid=r.name;manifest=next((r/n for n in ['frozen-manifest.json','manifest.json'] if (r/n).exists()),None)
 rows=J(manifest) if manifest else [];rows=rows if isinstance(rows,list) else rows.get('records',rows.get('files',[]));counts=Counter();images=set()
 for x in rows:
  if x.get('included',True):counts[x.get('split','unspecified')]+=1
  if x.get('image'):images.add(x['image'])
 if (r/'export-report.json').exists():
  er=J(r/'export-report.json');counts={k:er[k] for k in ['train','val','test'] if k in er}
 d=dict(id=mid,source=logical(r),role='frozen-test-only' if 'supplemental-test' in mid else 'real-reviewed' if mid.startswith('real-reviewed') else 'derived-training-views-or-replay' if 'real-' in mid else 'generated-synthetic',record_counts=dict(counts),manifest=logical(manifest) if manifest else None,unique_image_references=len(images),test_evaluated=False)
 if 'real5' in mid:d.update(unique_training_views=14373,effective_training_rows=23865,oversampling_note='Repeated real views are sampling multiplicity, not additional photos; see sampling-policy.json')
 if 'masked' in mid:d['lineage_note']='1188 original training images plus 1185 mask views = 2373 training views, not independent photos.'
 if 'full-colorfix-v2' in mid:d['correction']='One user-confirmed F-to-red correction; parent v1 and original history preserved.'
 if 'supplemental-test' in mid:d['test_note']='Frozen synthetic stress test, not real-site accuracy; canonical-v2 is current. Not run or used for selection.'
 if 'balanced-color6000-black4-6000' in mid:d['lineage_note']='Combines existing 6000 color and 6000 black-Chinese4 training examples, not 12000 new real photographs.'
 dsfiles=[]
 for p in sorted(r.glob('*')):
  if p.is_file() and p.name not in ['.DS_Store','annotations-snapshot.jsonl']:dsfiles.append(file_record(p,mid,'dataset-index-or-provenance'))
 d['index_files']=dsfiles
 if str(r) in byroot:
  ptr,a=byroot[str(r)];d.update(registered_asset=a['archive_name'],registry_pointer=logical(ptr),registry_manifest_sha256=a['manifest_sha256'],registered_files=len(a['files']),registered_bytes=sum(x['size'] for x in a['files']))
  missing=[];mismatch=[]
  for x in a['files']:
   p=r/x['path']
   if not p.is_file():missing.append(x['path'])
   elif p.stat().st_size!=x['size']:mismatch.append(x['path'])
  d['registered_file_stat_check']=dict(missing=missing,size_mismatches=mismatch)
  problems.extend(mid+': missing '+x for x in missing);problems.extend(mid+': size mismatch '+x for x in mismatch)
 else:
  missing=[name for name in images if not (r/name).is_file()];d['image_reference_stat_check']=dict(checked=len(images),missing=missing);problems.extend(mid+': missing '+x for x in missing)
 datasets.append(d)
# Non-dataset immutable assets: caches and external-label CSV metadata only.
knownroots={x['source'] for x in models+datasets}
for ptr,a in registry:
 if logical(a['path']) in knownroots:continue
 role='external-labels-only' if 'metadata-only' in a['archive_name'] else 'evaluation-cache'
 aux.append(dict(id=a['archive_name'],role=role,source=logical(a['path']),registry_pointer=logical(ptr),registry_manifest_sha256=a['manifest_sha256'],files=len(a['files']),bytes=sum(x['size'] for x in a['files']),image_pack_downloaded=False if role=='external-labels-only' else None))
# Read formal selection records; never turn development metrics into final test evidence.
formal=J(REP/'selection-domain-balanced-average-e03-e04-greedy-colorfix-v2.json')
metric_summary=dict(domain_average=dict(full_exact=formal['full_exact'],accepted_exact=formal['accepted_exact'],n=formal['n'],full_cer=formal['full_cer'],contract_status=formal['status'],final_lock_created=formal['final_lock_created'],test_evaluated=formal['test_evaluated']),source=logical(REP/'selection-domain-balanced-average-e03-e04-greedy-colorfix-v2.json'))
for n in ['mixed-e09','mixed-e14','domain-balanced-e03','domain-balanced-e05']:
 p=REP/('eval-'+n+'-greedy-colorfix-v2/metrics.json')
 if p.exists():
  d=J(p);metric_summary[n]={'source':logical(p),'top_level_keys':list(d)}
# Catalog references only logical paths; private locator inventory is not publishable.
catalog=dict(schema='full-data-working-snapshot-v1',generated_utc=now,authoritative_status_updated_utc=status.get('updated_utc'),status_source=logical(REP/'status.json'),status_source_sha256=hashlib.sha256(status_bytes).hexdigest(),scope='ADDITIVE WORKING SNAPSHOT; original24-model catalog unchanged; no final promotion',models=models,datasets=datasets,auxiliary_assets=aux,development_metrics=metric_summary,active_run=dict(id=active.name,status='RUNNING',pid=status.get('current_process_pid'),exec_session=status.get('current_exec_session'),planned_epochs=status.get('planned_epochs'),authoritative_completed_epochs=status.get('current_run_completed_epochs'),note='Do not inherit stale top-level previous-run metrics or initialization best.json; only committed checkpoints with sidecars are enumerated.'),pending_gates=J(REP/'completion-gates.json')['remaining'],new_real_review=dict(status='MODEL_ASSISTED_NOT_BLIND_NOT_TRAINING',initial_rows=1,initial_model_drafts=1,initial_human_labels=0,target_ceiling=500,note='Status snapshot counts only; active human history was not opened. Not 500 collected samples.'),data_boundaries=dict(real_train=1188,real_val=111,real_test=172,historical_exposed_test=59,new_previously_unexposed_test=113,correction='one confirmed F-to-red in new v2; old data unchanged',external_chinese_label_csv_rows=100000,external_image_pack_downloaded=False,available_external_chinese_images=0),privacy='Only logical artifact paths in this catalog. Private absolute locator inventory is separate and must not be uploaded.')
catalog['active_run']['observed_committed_completed_epochs']=[x['epoch'] for m in models if m['role']=='active-training' for x in m['checkpoints'] if x['epoch']>0]
# Formal per-candidate scores: business pipeline differs from raw per-epoch HSV diagnostics.
for key,item in metric_summary.items():
 if isinstance(item,dict) and 'source' in item and key!='domain_average':
  p=ROOT/item['source'][len('project/'):];d=J(p)
  item.update(validation={k:d['val'].get(k) for k in ['n','full_exact','full_cer','business_exact','accepted_exact','coverage']},test_evaluated=d['test_evaluated'],calibration_split=d['calibration_split']);item.pop('top_level_keys',None)
for item in aux:
 ptr,a=next((p,a) for p,a in registry if a['archive_name']==item['id']);missing=[];bad=[]
 for x in a['files']:
  f=Path(a['path'])/x['path']
  if not f.is_file():missing.append(x['path'])
  elif f.stat().st_size!=x['size']:bad.append(x['path'])
 item['stat_check']=dict(missing=missing,size_mismatches=bad);problems.extend(item['id']+': missing '+x for x in missing);problems.extend(item['id']+': size mismatch '+x for x in bad)
meta='---\nlanguage:\n  - zh\n  - en\ntags:\n  - optical-character-recognition\n  - work-in-progress\n---\n\n'
def cards(directory,zh,en,extra=''):
 directory.mkdir(parents=True,exist_ok=True)
 prefix=meta.replace('---\n\n',extra+'---\n\n') if extra else meta
 for name,text in [('README.zh-CN.md',zh),('README.en.md',en),('README.md','[中文](README.zh-CN.md) · [English](README.en.md)\n\n'+zh+'\n---\n\n'+en)]:
  (directory/name).write_text(prefix+text)
noticezh=f'生成 UTC：`{now}`；状态源更新时间：`{status.get("updated_utc")}`。这是本地新增工作快照，尚非最终推荐/发布包；旧 24 版本文档不变。无上传、下载、模型加载、GPU 工作或 TEST 推理。许可由所有者分别确认；不推定图片、标注、脚本、权重具有同一许可。\n\n'
noticeen=f'Generated UTC: `{now}`; status-source timestamp: `{status.get("updated_utc")}`. This additive local working snapshot is not a final recommendation or release bundle; the old 24-version documentation is unchanged. No upload, download, model load, GPU work or TEST inference was performed. The owner must confirm redistribution terms separately for images, labels, scripts and weights.\n\n'
modeltable='| Model/run | Role/status | Retained checkpoint files |\n|---|---|---:|\n'
for m in models:
 mid=m['id'];modeltable+=f"| [{mid}](models/{mid}/README.md) | {m['role']} / {m['status']} | {m.get('retained_checkpoint_count',0)} |\n"
 z=f'# {mid}\n\n'+noticezh+f"角色：`{m['role']}`；状态：`{m['status']}`。来源逻辑 ID：`{m['source']}`。\n\n"
 e=f'# {mid}\n\n'+noticeen+f"Role: `{m['role']}`; status: `{m['status']}`. Logical source ID: `{m['source']}`.\n\n"
 if m['role']=='active-training':
  z+='按本次状态快照标为 RUNNING：计划 4 轮、lr=1e-5，从平均候选仅取模型参数开始新优化器。已提交 epoch000 是初始化，不代表完成训练；没有当前 run 的 best/completion 声明。不读取或哈希活动 `.tmp` 文件。\n\n';e+='RUNNING in the status snapshot: four planned epochs at LR 1e-5, model-only initialization from the average with a fresh optimizer. Committed epoch000 is initialization, not a completed epoch. No current-run best/completion claim. Active .tmp files are neither read nor hashed.\n\n'
 if m.get('summary'):
  text=json.dumps(m['summary'],ensure_ascii=False);z+='该 run 独立 summary：`'+text+'`。full-text best 与业务颜色选择 best 可能不同；不把最优分数套给所有 epoch。\n\n';e+='This run’s own summary: `'+text+'`. Full-text best and business-color best can differ; best scores do not apply to every epoch.\n\n'
 if 'configuration' in m:z+='配置：`'+json.dumps(m['configuration'])+'`。\n\n';e+='Configuration: `'+json.dumps(m['configuration'])+'`.\n\n'
 if m.get('library_name'):
  z+=f"HF 格式，字表 {m['character_list_count']} 项，严格顺序字符 hash：`{m['character_list_sha256']}`（UTF-8 紧凑 JSON）。基础模型 `{m['base_model']}`；固定上游 revision `{m.get('pinned_revision') or '派生产物，见来源'}`。配置/预处理/字表需匹配，使用 AutoModelForTextRecognition；裸模型不能代替完整颜色业务管线。无 Adam/RNG，不能直接严格续训。\n\n"
  e+=f"HF format, {m['character_list_count']} ordered vocabulary entries; character-list SHA256 `{m['character_list_sha256']}` (compact UTF-8 JSON). Base model `{m['base_model']}`; pinned upstream revision `{m.get('pinned_revision') or 'derived artifact; see lineage'}`. Use matching configuration/preprocessing/vocabulary with AutoModelForTextRecognition. A bare model is not the full color business pipeline. No Adam/RNG; not an exact-resume state.\n\n"
 if m.get('note'):z+='来源边界：'+m['note']+'\n\n';e+='Provenance boundary: '+m['note']+'\n\n'
 fs=m.get('checkpoints',m.get('files',[]));t='| File | Bytes | SHA256 | Epoch metrics |\n|---|---:|---|---|\n'
 for f in fs:
  if not f:continue
  mt=json.dumps(f.get('metrics',{}),ensure_ascii=False)
  t+=f"| `{f['file'].split(m['source']+'/')[-1]}` | {f['bytes']} | `{f['sha256'] or 'not recorded'}` | {mt if mt!='{}' else 'not assigned'} |\n"
 z+=t+'\nPyTorch schema2 保存组须保留对应 checksum、配置、actual-record 身份、训练 contract、代码、最佳模型引用和 RNG/Adam。不同数据阶段的 warm-start 不等于恢复。epoch000 是阶段初始化。完整组及文件大小/来源 SHA 见工作 catalog。\n';e+=t+'\nPyTorch schema2 states require their checksums, config, actual-record identity, contract, source code, best-model reference and RNG/Adam. A new-data warm-start is not resume. epoch000 initializes a stage. See the working catalog for file groups, byte counts and SHA evidence.\n'
 extra=f"library_name: transformers\npipeline_tag: image-to-text\nbase_model: {m['base_model']}\n" if m.get('library_name') else ''
 cards(OUT/'models'/mid,z,e,extra)
datatable='| Dataset version | Record counts | Role |\n|---|---|---|\n'
for d in datasets:
 mid=d['id'];datatable+=f"| [{mid}](datasets/{mid}/README.md) | `{json.dumps(d['record_counts'])}` | {d['role']} |\n"
 z=f'# {mid}\n\n'+noticezh+f"角色：`{d['role']}`。来源逻辑 ID：`{d['source']}`。冻结 manifest 统计：`{json.dumps(d['record_counts'])}`；图像引用去重数 `{d['unique_image_references']}`（引用不是新增独立照片数）。\n\n"
 e=f'# {mid}\n\n'+noticeen+f"Role: `{d['role']}`. Logical source ID: `{d['source']}`. Frozen-manifest counts: `{json.dumps(d['record_counts'])}`; distinct image references: `{d['unique_image_references']}` (references are not additional independent photos).\n\n"
 for k in ['lineage_note','correction','test_note','oversampling_note']:
  if k in d:z+=d[k]+'\n\n';e+=d[k]+'\n\n'
 if 'real5' in mid:z+='训练独特视图 14373，按采样权重有效行 23865；不是 23865 个不同图像。\n\n';e+='14373 unique training views and 23865 effective weighted rows; not 23865 distinct images.\n\n'
 z+='原始真实图、掩膜衍生图、合成图、replay 与 oversampling 不可作为独立真实样本相加。train/val/test 的父图继承、字表、空目标/拒绝策略及出处必须保留；不把合成压力测试称真实站点成功率。当前未做最终 TEST 评估。已有 registry 文件检查只核存在与大小，沿用已有 SHA，未重新读取全部图像字节。\n';e+='Original real images, masks, synthetic images, replay and oversampling cannot be summed as independent real samples. Preserve parent splits, vocabulary, empty/rejection policy and provenance. Synthetic stress-test scores are not real-site success rates. No final TEST evaluation is reported. Registry checks use existence/size and recorded SHA values, without rehashing every image.\n'
 cards(OUT/'datasets'/mid,z,e)
zh='# 全量数据训练：新增工作快照 v1\n\n'+noticezh+'当前正式开发验证：平均 e03/e04 候选整串 **96/111**、业务完整答案 **102/111（91.89%）**，来自独立 contract 审核后的正式 selection 报告；未达到或宣称 95%，未创建最终锁，未做最终测试。domain-balanced e03 同为业务 102/111；e05 是整串 96/111 的 run-best，不能把 e03 业务成绩转给 e05。mixed e09/e14 的 canonical 业务成绩均为 100/111。原始每轮 HSV target 是次要诊断，不等同 canonical 业务管线。\n\n当前 real5 低学习率 run 标为 **RUNNING**；不继承 status 顶层遗留的前阶段 epoch/best 字段。平均模型仅对 e03/e04 可训练参数求均值，缓冲区保持一致，weights-only PT/HF 都无 Adam/RNG，不能直接恢复训练。独立审核先发现通用 helper 跨数据/轨迹校验缺口，但核实实际此对 checkpoint 同 run、同完整配置、同记录身份；不把 helper 早期缺口误称已验证产物失效。独立 v2 follow-up 已补齐同轨迹校验，9 项新增 CPU 回归通过，并在不重导出/改写 v1 的前提下验证实际 e03/e04 身份；后续新配对应使用 v2。\n\n## 模型与训练版本\n\n'+modeltable+'\n## 数据版本\n\n真实原图冻结划分为 **1188 train / 111 val / 172 test**；test 中 59 已曝光、113 新留出须分开报告。v2 只应用用户确认的一处 F→红色修订，旧数据/原始人工历史未修改。2373 真实训练视图=1188 原图+1185 掩膜；weighted real5 为14373独特视图/23865有效采样行，均不可称新增照片。\n\n'+datatable+'\ncanonical-v2 合成3000 TEST已冻结，未运行、未用于选择，且不是独立真实站点测试。外部中文 CSV 仅100000条标签，图片包未下载，可用图片数不得记100000。新500真实图请求目前状态仅首1张+1条模型草稿/人工0；主动人工历史未读取，模型辅助审核不属于独立盲测或训练集，不能称已收集500张。\n\n## 证据与待完成门槛\n\n来源：[工作 catalog](working-catalog.json)、[本次核验](verification.json)。私有源路径仅在 PRIVATE-file-locators.jsonl，不能公开上传。正式证据逻辑 ID：`project/reports/full-data-goal-20261201/selection-domain-balanced-average-e03-e04-greedy-colorfix-v2.json`、`project/reports/full-data-goal-20261201/review/checkpoint-average-candidate-review.md`。native 既有状态记录211项、196通过/15跳过、0失败/错误；这是来源中的历史检查记录，不是本次重跑结果。\n\n待完成：结束当前训练并按 canonical111VAL 比较；选择并封存最终 model/decoder/color/runtime/data/source 锁；实际导出所选模型并验证111VAL与独立CLI一致；锁后运行真实172并分59/113报告、单独运行合成3000；最终双语卡/完整catalog；静止状态的完整SSD核验备份。此前completed-stages备份只覆盖先前阶段，不等于全任务最终备份。本次仅新增工作快照，不完成这些发布门槛。\n'
en='# Full-data training: additive working snapshot v1\n\n'+noticeen+'The formal development result for the equal epoch03/04 average is **96/111 full-text exact** and **102/111 complete business-answer exact (91.89%)**, from the validated development-contract selection report. No 95% achievement, final lock or final TEST result is claimed. Domain-balanced epoch03 also scores 102/111 business exact. Epoch05 is the full-text run-best at 96/111; epoch03 business results do not apply to epoch05. Mixed epoch09/14 each score 100/111 canonical business exact. Per-epoch legacy HSV target diagnostics are a different pipeline.\n\nThe lower-LR real5 run is **RUNNING**. Stale top-level status metrics from previous stages are not inherited. The average combines epoch03/04 trainable parameters and preserves identical buffers; its weights-only PT/HF artifacts contain no Adam/RNG and cannot directly resume training. Independent review identified a generic helper trajectory/data-validation gap but verified that this actual pair shares a run, complete config and stored record identity; the generic gap does not invalidate the verified pair. The independently reviewed v2 follow-up resolves the same-trajectory gate, passes nine new tiny CPU regressions and validates this actual pair without rewriting/re-exporting v1. Use v2 for additional pairs.\n\n## Models and training versions\n\n'+modeltable+'\n## Dataset versions\n\nFrozen real-image splits: **1188 train / 111 val / 172 test**, with 59 previously exposed and 113 newly held-out test images requiring separate reporting. V2 applies only one user-confirmed F-to-red correction; old data and original human history remain unchanged. The 2373 real training views comprise 1188 originals plus 1185 masks. Weighted real5 contains14373 unique views/23865 effective sampled rows, not new photographs.\n\n'+datatable+'\nCanonical-v2 synthetic3000 TEST is frozen, unevaluated and unused for selection; it is not independent real-site testing. The external Chinese CSV contains100000 labels only; the image pack was not downloaded, so it is not100000 available images. The new500 request currently has only the first1 image,1 model draft and0 human labels according to status. Active human history was not opened. Model-assisted review is neither independent blind testing nor training;500 collected images is not claimed.\n\n## Evidence and remaining gates\n\nSee [working catalog](working-catalog.json) and [snapshot verification](verification.json). Private source locators are isolated in PRIVATE-file-locators.jsonl and must not be published. Formal evidence IDs: `project/reports/full-data-goal-20261201/selection-domain-balanced-average-e03-e04-greedy-colorfix-v2.json` and `project/reports/full-data-goal-20261201/review/checkpoint-average-candidate-review.md`. The source status records an existing native suite of211 items,196 passed/15 skipped with0 failures/errors; this snapshot did not rerun that suite.\n\nRemaining: finish current training and compare canonical111VAL candidates; seal final model/decoder/color/runtime/data/source closure; actually export the selected model and verify111VAL/standalone CLI parity; after locking, evaluate real172 separately as59/113 and synthetic3000 separately; finish final bilingual cards/catalog; create and verify a quiescent complete SSD snapshot. The earlier completed-stages backup covers earlier stages only. This working snapshot does not complete these release gates.\n'
cards(OUT,zh,en)
counts=dict(new_training_runs=len(runpaths),completed_training_runs=sum(m['role']=='completed-training' for m in models),active_training_runs=sum(m['role']=='active-training' for m in models),committed_run_checkpoints=sum(len(m.get('checkpoints',[])) for m in models),hf_model_directories=len(hfdirs),standalone_weights_only_pt=1,model_records=len(models),dataset_version_directories=len(datasets),auxiliary_asset_records=len(aux),cataloged_model_and_dataset_index_files=len(inventory),registered_asset_directories=len(registry))
catalog['counts']=counts
(OUT/'working-catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n')
(OUT/'PRIVATE-file-locators.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in inventory))
oldchanged=[str(p) for p in oldfiles if oldhash[str(p)]!=sha(p)]
privacy=[]
for p in [OUT/'working-catalog.json',*OUT.rglob('README*.md')]:
 s=p.read_text()
 if any(x in s for x in ['/Users/','/Volumes/','/home/','/mnt/','http://127.0.0.1','invoice','token.json']):privacy.append(p.relative_to(OUT).as_posix())
verification=dict(generated_utc=now,counts=counts,problems=problems,old_documentation_changed=oldchanged,public_document_private_path_or_fixture_leaks=privacy,checkpoint_sha_missing=[x['file'] for m in models for x in m.get('checkpoints',[]) if not x['sha256']],hf_weight_sha_missing=[x['file'] for m in models for x in m.get('files',[]) if x and x['role']=='weight' and not x['sha256']],native_snapshot_checks='JSON parsed; sidecar format; current file presence/size; character-list hash; old-document fingerprints; public-text privacy scan',model_loading=False,gpu_operations=False,test_evaluation=False,active_human_history_read=False,active_temporary_weight_hashed=False,published=False)
(OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(verification,ensure_ascii=False,indent=2))
if problems or oldchanged or privacy:sys.exit(1)
