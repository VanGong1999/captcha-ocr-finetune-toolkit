"""Bounded sequential Xet legacy-xorb official Hub publication of the fully verified model history."""
import os,logging,json,hashlib,time
from pathlib import Path
os.environ['HF_HUB_DISABLE_XET']='0'
os.environ['HF_XET_CLIENT_LEGACY_DIRECT_XORB_UPLOAD']='1'
os.environ['HF_XET_FIXED_UPLOAD_CONCURRENCY']='4'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
logging.disable(logging.CRITICAL)
from huggingface_hub import HfApi,CommitOperationAdd,hf_hub_download
ROOT=Path('/path/to/captcha-assets/new3291-goal-20261206/publish/hf-models-archive-v2')
REPORT=Path(__file__).resolve().parent/'remote-publication'
REPO='gong0907/tax-invoice-captcha-ocr'
EXPECTED='fd80348671f35b8a837d79bc2e582422092528afbe615c835be58db6463c2404'
CACHE=ROOT.parents[1]/'tools/hf-remote-verification-cache'
def digest(p):
 with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def record(name,v):(REPORT/name).write_text(json.dumps(v,indent=2)+'\n')
def lfs_sha(remote):return remote.lfs.get('sha256') if isinstance(remote.lfs,dict) else remote.lfs.sha256

def main():
 start=time.monotonic();manifest=ROOT/'PUBLIC_FILE_MANIFEST.json'
 if digest(manifest)!=EXPECTED:raise ValueError('Frozen history manifest changed')
 rows=json.loads(manifest.read_text())['files']+[dict(path=manifest.name,bytes=manifest.stat().st_size,sha256=EXPECTED)]
 if len(rows)!=538:raise ValueError('Unexpected history file count')
 for row in rows:
  path=ROOT/row['path']
  if path.is_symlink() or not path.resolve().is_relative_to(ROOT):raise ValueError('Unsafe archive path')
  if path.stat().st_size!=row['bytes'] or digest(path)!=row['sha256']:raise ValueError('Frozen history bytes changed')
 api=HfApi()
 if api.whoami()['name']!='gong0907':raise ValueError('Unexpected HF account')
 info=api.repo_info(REPO,files_metadata=True)
 if info.private:raise ValueError('Expected public model repository')
 existing={x.rfilename:x for x in info.siblings};pending=[];skipped=0
 for row in rows:
  remote=existing.get('history/'+row['path'])
  if remote and remote.size==row['bytes']:
   if remote.lfs:
    same=lfs_sha(remote)==row['sha256']
   elif remote.blob_id:
    raw=(ROOT/row['path']).read_bytes()
    same=remote.blob_id==hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
   else:
    same=digest(hf_hub_download(REPO,remote.rfilename,revision=info.sha,cache_dir=CACHE))==row['sha256']
   if same:skipped+=1;continue
  pending.append(row)
 # Metadata and small files first; subsequent commits target at most 270 MB and 40 files.
 pending.sort(key=lambda r:(r['bytes']>=1_000_000,r['path']))
 batches=[];batch=[];size=0
 for row in pending:
  if batch and (len(batch)>=40 or size+row['bytes']>270_000_000):batches.append(batch);batch=[];size=0
  batch.append(row);size+=row['bytes']
 if batch:batches.append(batch)
 record('history-v2-upload-start.json',dict(repo_id=REPO,files=538,pending_files=len(pending),already_verified=skipped,batches=len(batches),bytes=sum(r['bytes'] for r in pending),manifest_sha256=EXPECTED))
 print(json.dumps(dict(status='uploading',files=len(pending),batches=len(batches),already_verified=skipped)),flush=True)
 commits=[]
 for index,batch in enumerate(batches,1):
  head=api.repo_info(REPO).sha
  # Bounded retry; never overwrite the standard root model or use forced history.
  for attempt in range(1,3):
   try:
    commit=api.create_commit(REPO,parent_commit=head,num_threads=1,
      operations=[CommitOperationAdd(path_in_repo='history/'+r['path'],path_or_fileobj=ROOT/r['path']) for r in batch],
      commit_message=f'Preserve complete trained model history: batch {index}/{len(batches)}')
    break
   except Exception as error:
    if attempt==2 or api.repo_info(REPO).sha!=head:raise
    print(json.dumps(dict(status='retry',batch=index,error_type=type(error).__name__,attempt=attempt)),flush=True);time.sleep(3)
  item=dict(batch=index,revision=commit.oid,files=len(batch),bytes=sum(r['bytes'] for r in batch),elapsed_seconds=time.monotonic()-start)
  commits.append(item);record('history-v2-upload-progress.json',dict(status='uploading',completed_batches=index,total_batches=len(batches),commits=commits,already_verified=skipped));print(json.dumps(item),flush=True)
 revision=api.repo_info(REPO).sha
 anonymous=HfApi(token=False).repo_info(REPO,revision=revision,files_metadata=True)
 if anonymous.private:raise ValueError('Anonymous model history unavailable')
 remotes={r.rfilename:r for r in anonymous.siblings};checked=[]
 for row in rows:
  path='history/'+row['path'];remote=remotes.get(path)
  if remote is None or remote.size!=row['bytes']:raise ValueError('Remote history size differs')
  if remote.lfs:got=lfs_sha(remote);method='anonymous-lfs-sha256-and-size'
  else:got=digest(hf_hub_download(REPO,path,revision=revision,token=False,cache_dir=CACHE));method='anonymous-download-sha256'
  if got!=row['sha256']:raise ValueError('Remote history SHA differs')
  checked.append(dict(path=path,sha256=got,verification=method))
 record('history-v2-remote-verification.json',dict(status='verified',repo_id=REPO,revision=revision,files=538,bytes=sum(r['bytes'] for r in rows),verified=checked,seconds=time.monotonic()-start))
 print(json.dumps(dict(status='verified',repo_id=REPO,revision=revision,files=538)),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as error:
  value=dict(status='failed',error_type=type(error).__name__,http_status=getattr(getattr(error,'response',None),'status_code',None),reason=str(error) if isinstance(error,ValueError) else 'Upload stopped; verified completed commits are retained. Remote signed parameters suppressed.')
  record('history-v2-upload-failure.json',value);print(json.dumps(value),flush=True);raise SystemExit(1)
