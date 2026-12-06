import os,logging,json,hashlib,time
from pathlib import Path
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
logging.disable(logging.CRITICAL)
from huggingface_hub import HfApi,CommitOperationAdd,hf_hub_download
ROOT=Path('/path/to/captcha-assets/new3291-goal-20261206/publish/hf-model-release-v1')
REPORT=Path(__file__).resolve().parent/'remote-publication'
REPO='gong0907/tax-invoice-captcha-ocr'
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def record(name,v):(REPORT/name).write_text(json.dumps(v,indent=2)+'\n')
def main():
 start=time.monotonic();api=HfApi()
 if api.whoami()['name']!='gong0907':raise ValueError('Unexpected account')
 if sha(ROOT/'MANIFEST.json')!='bc0b616248dcedbead94c2da0e123a9edd445dc78af41b3cad6e90cdcfda8a05':raise ValueError('Model manifest changed')
 files=sorted(p for p in ROOT.rglob('*') if p.is_file())
 if len(files)!=14 or any(p.is_symlink() for p in files):raise ValueError('Unexpected standard release files')
 expected={p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in files}
 api.create_repo(REPO,repo_type='model',private=False,exist_ok=True)
 head=api.repo_info(REPO).sha
 result=api.create_commit(REPO,repo_type='model',parent_commit=head,num_threads=1,
  operations=[CommitOperationAdd(path_in_repo=p.relative_to(ROOT).as_posix(),path_or_fileobj=p) for p in files],
  commit_message='Publish validated 3291-label fine-tuned best model as standard sharded HF root')
 record('standard-model-upload-commit.json',dict(repo_id=REPO,revision=result.oid,seconds=time.monotonic()-start))
 info=HfApi(token=False).repo_info(REPO,revision=result.oid,files_metadata=True)
 if info.private:raise ValueError('Anonymous visibility failed')
 siblings={x.rfilename:x for x in info.siblings};verified=[]
 for name,item in expected.items():
  remote=siblings.get(name)
  if remote is None or remote.size!=item['bytes']:raise ValueError('Remote size mismatch: '+name)
  if remote.lfs:
   got=remote.lfs.get('sha256') if isinstance(remote.lfs,dict) else remote.lfs.sha256
   method='anonymous-lfs-sha256-and-size'
  else:
   got=sha(hf_hub_download(REPO,name,revision=result.oid,token=False,cache_dir=ROOT.parents[1]/'tools/hf-remote-verification-cache'));method='anonymous-download-sha256'
  if got!=item['sha256']:raise ValueError('Remote SHA mismatch: '+name)
  verified.append(dict(path=name,sha256=got,verification=method))
 record('standard-model-remote-verification.json',dict(status='verified',repo_id=REPO,revision=result.oid,files=14,verified=verified,seconds=time.monotonic()-start))
 print(json.dumps(dict(status='verified',repo_id=REPO,revision=result.oid,files=14)),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  result=dict(status='failed',error_type=type(e).__name__,http_status=getattr(getattr(e,'response',None),'status_code',None),reason=str(e) if isinstance(e,ValueError) else 'Remote transfer failed; signed URLs suppressed')
  record('standard-model-upload-failure.json',result);print(json.dumps(result),flush=True);raise SystemExit(1)
