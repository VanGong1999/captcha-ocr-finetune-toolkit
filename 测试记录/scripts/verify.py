from pathlib import Path
import json,hashlib,subprocess,requests,psutil,re,datetime
Q=Path(__file__).resolve().parents[1];m=json.loads((Q/'manifest.json').read_text());before=json.loads((Q/'services-before.json').read_text());names=[s['name'].lstrip('/') for s in before];raw=json.loads(subprocess.check_output(['docker','inspect',*names]));after=[{'name':z['Name'],'id':z['Id'],'image':z['Config']['Image'],'startedAt':z['State']['StartedAt'],'status':z['State']['Status'],'oomKilled':z['State']['OOMKilled'],'restartCount':z['RestartCount'],'memoryLimit':z['HostConfig']['Memory'],'initPid':z['State']['Pid']} for z in raw];(Q/'services-after.json').write_text(json.dumps(after,indent=2))
old={s['name']:s for s in before};service_check={s['name']:{'same_container':old[s['name']]['id']==s['id'],'same_start_time':old[s['name']]['startedAt']==s['startedAt'],'restart_count_unchanged':old[s['name']]['restartCount']==s['restartCount'],'running':s['status']=='running','oom_killed':s['oomKilled']} for s in after}
health={};session=requests.Session();session.trust_env=False
for name,url in [('ppocr','http://127.0.0.1:50101/health'),('ppocr_status','http://127.0.0.1:50101/status'),('glm','http://127.0.0.1:8022/health'),('glm_load','http://127.0.0.1:8022/load'),('paddlevl','http://127.0.0.1:8014/health')]:
 try:r=session.get(url,timeout=5);health[name]={'http':r.status_code,'body':r.text}
 except Exception as e:health[name]={'error':str(e)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
frozen=all(sha(Q/s['image'])==s['sha256'] for s in m['samples']);source=all(sha(s['source'])==s['sha256'] for s in m['samples'] if s['kind']=='real');borrow=json.loads((Q/'borrowed-files-before.json').read_text());borrowed={p:sha(p)==h for p,h in borrow.items()}
active=[]
for p in psutil.process_iter(['pid','cmdline']):
 try:
  args=p.info['cmdline'] or []
  if str(Q/'scripts/worker.py') in args or str(Q/'scripts/run.py') in args:active.append(p.info)
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
logs={}
for name in names:
 r=subprocess.run(['docker','logs','--since',m['frozenAt'],name],capture_output=True,text=True);lines=(r.stdout+'\n'+r.stderr).splitlines();matches=[s for s in lines if re.search(r'out of memory|\bOOM\b|CUDA error|Killed process',s,re.I)];logs[name]={'log_command_returncode':r.returncode,'inspected_lines':len(lines),'oom_or_cuda_error_lines':matches};(Q/'logs'/f'{name}-oom-audit.json').write_text(json.dumps(logs[name],ensure_ascii=False,indent=2))
original=json.loads((Q/'environment-before.json').read_text());git=subprocess.check_output(['git','status','--porcelain'],cwd=Q.parents[1],text=True);(Q/'environment-after.json').write_text(json.dumps({'memory':psutil.virtual_memory()._asdict(),'gpuCsv':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used,memory.free','--format=csv,noheader'],text=True),'sourceGitStatus':git},ensure_ascii=False,indent=2))
result={'verified_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'frozen_sample_hashes_unchanged':frozen,'original_current_sample_hashes_unchanged':source,'borrowed_datasets_weights_code_hashes_unchanged':all(borrowed.values()),'borrowed_file_checks':borrowed,'source_git_status_unchanged':git==original['sourceGitStatus'],'service_checks':service_check,'service_health_after':health,'services_started_by_benchmark':[],'active_benchmark_worker_or_supervisor_processes':active,'service_oom_log_audit':logs}
(Q/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['borrowed_file_checks','service_oom_log_audit']},ensure_ascii=False,indent=2))
assert frozen and source and all(borrowed.values()) and not active
assert all(s['same_container'] and s['same_start_time'] and s['restart_count_unchanged'] and s['running'] and not s['oom_killed'] for s in service_check.values())
assert all(v.get('http')==200 for v in health.values())
assert not any(d['oom_or_cuda_error_lines'] for d in logs.values())
