from pathlib import Path
import json,subprocess,hashlib,psutil,requests,re,datetime,yaml
Q=Path(__file__).resolve().parents[1];B=Q.parent/'ocr-benchmark-20261130-203230';m=json.loads((Q/'manifest.json').read_text());before=json.loads((Q/'services-before.json').read_text());names=[s['name'].lstrip('/') for s in before];raw=json.loads(subprocess.check_output(['docker','inspect',*names]));after=[{'name':z['Name'],'id':z['Id'],'image':z['Config']['Image'],'startedAt':z['State']['StartedAt'],'status':z['State']['Status'],'oomKilled':z['State']['OOMKilled'],'restartCount':z['RestartCount']} for z in raw];(Q/'services-after.json').write_text(json.dumps(after,indent=2));old={s['name']:s for s in before};state={s['name']:{'same_id':s['id']==old[s['name']]['id'],'same_started_at':s['startedAt']==old[s['name']]['startedAt'],'same_restart_count':s['restartCount']==old[s['name']]['restartCount'],'running':s['status']=='running','oom_killed':s['oomKilled']} for s in after}
session=requests.Session();session.trust_env=False;health={}
for name,url in [('ppocr','http://127.0.0.1:50101/health'),('ppocr_status','http://127.0.0.1:50101/status'),('glm','http://127.0.0.1:8022/health'),('glm_load','http://127.0.0.1:8022/load'),('paddlevl','http://127.0.0.1:8014/health')]:
 r=session.get(url,timeout=5);health[name]={'http':r.status_code,'body':r.text}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();snapshots=m['samples']+json.loads((Q/'followup-manifest.json').read_text())['samples'];hashes=all(sha(Q/s['image'])==s['sha256'] for s in snapshots);sources=all(sha(Q/'sources'/p)==v['sha256'] for p,v in m['downloads'].items());annot=json.loads((Q/'sources/OmniDocBench_demo.json').read_text());annots={(p['page_info']['image_path'],z['anno_id']):z for p in annot for z in p['layout_dets']};annotation_match=all(s['annotation']==annots[(s['source_page'],s['annotation_id'])] for s in m['samples'])
borrow=json.loads((B/'borrowed-files-before.json').read_text());protected=all(sha(p)==h for p,h in borrow.items());om=json.loads((B/'manifest.json').read_text());protected_original_images=all(sha(s['source'])==s['sha256'] for s in om['samples'] if s['kind']=='real');old_unchanged=True
for line in (B/'SHA256SUMS.txt').read_text().splitlines():
 h,p=line.split('  ',1);old_unchanged &= sha(B/p)==h
active=[]
for p in psutil.process_iter(['pid','cmdline']):
 try:
  if any(str(Q/'scripts'/f) in (p.info['cmdline'] or []) for f in ['worker.py','run.py']):active.append(p.info)
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
logs={}
for name in names:
 r=subprocess.run(['docker','logs','--since',m['frozenAt'],name],capture_output=True,text=True);lines=(r.stdout+'\n'+r.stderr).splitlines();matches=[s for s in lines if re.search(r'out of memory|\bOOM\b|CUDA error|Killed process',s,re.I)];logs[name]={'exit_code':r.returncode,'inspected_lines':len(lines),'oom_cuda_error_lines':matches};(Q/'logs'/f'{name}-oom-audit.json').write_text(json.dumps(logs[name],ensure_ascii=False,indent=2))
resources=[json.loads(l) for p in (Q/'logs').glob('*-resources.jsonl') for l in p.read_text().splitlines()];runs=[json.loads(p.read_text()) for p in (Q/'logs').glob('*-summary.json')];records=[json.loads(l) for p in (Q/'responses').glob('*/records.jsonl') for l in p.read_text().splitlines()]
result={'verified_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'formal_calls':sum(not r['engine'].endswith('_up3') for r in records),'diagnostic_calls':sum(r['engine'].endswith('_up3') for r in records),'all_call_status_ok':all(r['status']=='ok' for r in records),'length_limited_glm_outputs':sum(r.get('finish_reason')=='length' for r in records),'all_run_exit_codes_zero':all(r['returncode']==0 for r in runs),'no_supervisor_resource_kills':all(r['termination_reason'] is None for r in runs),'resource_samples':len(resources),'min_available_ram_gib':min(r['host_available_bytes'] for r in resources)/1024**3,'service_checks':state,'health_after':health,'oom_audit':logs,'active_benchmark_workers':active,'services_started_or_stopped_by_benchmark':[],'frozen_input_hashes_unchanged':hashes,'downloaded_source_image_hashes_unchanged':sources,'official_annotations_unchanged':annotation_match,'borrowed_old_datasets_weights_code_unchanged':protected,'original_local_captcha_files_unchanged':protected_original_images,'previous_benchmark_all_registered_files_unchanged':old_unchanged}
(Q/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
facts={'measured_at':result['verified_at'],'model_files':[],'muggle_configs':{}}
paths=[Path('/home/ubuntu/miniconda3/lib/python3.13/site-packages/ddddocr')/f for f in ['common_old.onnx','common.onnx']]+[Path('/mnt/sda/tmp/.venv-muggle-ocr/lib/python3.11/site-packages/muggle_ocr')/f for f in ['ocr.pb','captcha.pb']]+[Path('/mnt/sda/tmp/captcha/fpyzm/model/fpyzm_ctc_weights.h5')]
for p in paths:facts['model_files'].append({'file':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
for p in Path('/mnt/sda/tmp/.venv-muggle-ocr/lib/python3.11/site-packages/muggle_ocr').glob('*.yaml'):
 d=yaml.safe_load(p.read_text());facts['muggle_configs'][p.name]={'sha256':sha(p),'FieldParam':d['FieldParam'],'NeuralNet':d['NeuralNet']}
(Q/'local-model-facts.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2))
assert len(records)==147 and all(r['status']=='ok' for r in records);assert len(runs)==12 and all(r['returncode']==0 and r['termination_reason'] is None for r in runs)
assert all(s['same_id'] and s['same_started_at'] and s['same_restart_count'] and s['running'] and not s['oom_killed'] for s in state.values());assert all(v['http']==200 for v in health.values());assert all(v['exit_code']==0 and not v['oom_cuda_error_lines'] for v in logs.values())
assert not active and hashes and sources and annotation_match and protected and protected_original_images and old_unchanged
print(json.dumps({k:v for k,v in result.items() if k not in ['oom_audit','service_checks','health_after']},ensure_ascii=False,indent=2))
