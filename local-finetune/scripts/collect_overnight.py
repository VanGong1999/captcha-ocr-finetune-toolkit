"""One explicit overnight collection, slower pacing, stop on any restriction.

Reuses the reviewed ordinary browser, fixed-fixture preflight, same-response
image/prompt adapter and atomic image store. No retries or restart scheduler.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from collect_real_blind_test import (BrowserBackend,CollectionStop,CollectionStore,
    VerifiedGenerationAdapter,atomic_publish,json_bytes,validate_fixture,safe_request_metadata)

PROJECT=Path(__file__).resolve().parents[1]
ASSETS=Path('/path/to/captcha-assets/full-data-goal-20261201')
UTC=dt.timezone.utc
REVIEWED_CORE_SHA='5b3111d9efc99dae7822ffbab941506b7b95e63160ded7fc88fd20457f2f79f0'

def now():return dt.datetime.now(UTC)

def parse_deadline(value,current=None):
    if value is None:return None
    current=now() if current is None else current
    if re.fullmatch(r'\d{2}:\d{2}',value):
        hour,minute=map(int,value.split(':'))
        local=current.astimezone(ZoneInfo('Asia/Shanghai'))
        deadline=local.replace(hour=hour,minute=minute,second=0,microsecond=0)
        if deadline<=local:deadline+=dt.timedelta(days=1)
        return deadline.astimezone(UTC)
    deadline=dt.datetime.fromisoformat(value.replace('Z','+00:00'))
    if deadline.tzinfo is None:raise ValueError('Deadline requires a timezone')
    return deadline.astimezone(UTC)

def validate_options(cap,minimum,maximum,deadline):
    if type(cap) is not int or not 1<=cap<=10000:raise ValueError('Night request cap must be1..10000')
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in [minimum,maximum]):raise ValueError('Finite intervals required')
    if not 30<=minimum<=maximum<=300:raise ValueError('Collection intervals must satisfy30<=min<=max<=300 seconds')
    if deadline is not None and (not isinstance(deadline,dt.datetime) or deadline.tzinfo is None):raise ValueError('Aware deadline required')

def wait_before_deadline(seconds,deadline,clock,sleeper):
    if deadline is None:
        sleeper(seconds);return
    remaining=(deadline-clock()).total_seconds()
    if remaining<=0:raise CollectionStop('night_deadline')
    sleeper(min(seconds,remaining))
    if clock()>=deadline:raise CollectionStop('night_deadline')

class NightGenerationAdapter(VerifiedGenerationAdapter):
    def __init__(self,out,budget,minimum,maximum,deadline,*,clock=now,sleeper=time.sleep):
        validate_options(budget,minimum,maximum,deadline)
        self.deadline=deadline;self.clock=clock;self.deadline_hit=False
        def bounded_sleep(seconds):
            try:wait_before_deadline(seconds,deadline,clock,sleeper)
            except CollectionStop:self.deadline_hit=True;raise
        # Keep the reviewed short route preflight. The long night delay belongs
        # BEFORE a UI refresh, not inside an already-created XHR (site timeout20s).
        super().__init__(out,min(budget,500),5,10,sleeper=bounded_sleep)
        self.budget=budget;self.night_minimum=minimum;self.night_maximum=maximum

    def install(self,backend,fixture):
        super().install(backend,fixture)
        def failed(request):
            value=str(getattr(request,'failure','') or '')
            match=re.search(r'net::[A-Z0-9_]+',value)
            record=dict(safe_request_metadata(request),error_code=match.group(0) if match else 'unspecified')
            fd=os.open(self.private/'request-failures.jsonl',os.O_WRONLY|os.O_APPEND|os.O_CREAT,0o600)
            with os.fdopen(fd,'wb') as stream:stream.write((json.dumps(record,ensure_ascii=False)+'\n').encode());stream.flush();os.fsync(stream.fileno())
        backend.page.on('requestfailed',failed)

    def before_request(self,request):
        generation=self.is_generation(request)
        if generation and self.deadline is not None and self.clock()>=self.deadline:
            self.deadline_hit=True;raise CollectionStop('night_deadline')
        if generation and self.last_sent is not None and time.monotonic()-self.last_sent<self.night_minimum:
            raise CollectionStop('night_pacing_violation')
        previous=(self.sent,self.pending,self.last_sent)
        super().before_request(request)
        # DOM fixture checks may themselves span the deadline, even when no
        # pacing sleep was needed. The route has not been released yet.
        if generation and self.deadline is not None and self.clock()>=self.deadline:
            self.sent,self.pending,self.last_sent=previous
            self.deadline_hit=True;raise CollectionStop('night_deadline')

def save_failure_diagnostics(backend,reason):
    """Read the owned failure page locally; never issue another site action."""
    backend.failure=getattr(backend,'failure',None) or reason
    page=getattr(backend,'page',None);private=getattr(getattr(backend,'pair_reader',None),'private',None)
    if page is None or private is None:return
    private=Path(private)
    if private.is_symlink() or not private.is_dir():return
    errors=[]
    def keep(name,data):
        fd=os.open(private/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
    for name,reader in [
        ('failure-body.txt',lambda:page.locator('body').inner_text(timeout=3000)),
        ('failure-dom.html',lambda:page.content()),
        ('failure-images.json',lambda:json.dumps(page.locator('img').evaluate_all("imgs => imgs.map(x => {const r=x.getBoundingClientRect();return {id:x.id,className:x.className,alt:x.alt,width:r.width,height:r.height,display:getComputedStyle(x).display,visibility:getComputedStyle(x).visibility,sourceType:x.src.startsWith('data:image/')?x.src.split(';')[0]:'url'};})"),ensure_ascii=False))]:
        try:keep(name,reader().encode())
        except Exception as exc:errors.append(dict(stage=name,error_type=type(exc).__name__))
    screenshot=private/'failure-page.png'
    try:
        fd=os.open(screenshot,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.close(fd)
        page.screenshot(path=str(screenshot),full_page=True,timeout=3000)
    except Exception as exc:errors.append(dict(stage='screenshot',error_type=type(exc).__name__))
    keep('failure-diagnostic.json',json_bytes(dict(stop_reason=reason,errors=errors,read_only=True,requests_or_retries_performed=False)))

def run_night(backend,store,fixture,cap,minimum,maximum,deadline,*,clock=now,sleeper=time.sleep,uniform=random.uniform):
    fixture=validate_fixture(fixture);validate_options(cap,minimum,maximum,deadline)
    attempts=0;reason='attempt_cap';code=1;initial=len(store.live_rows)
    adapter=getattr(backend,'pair_reader',None)
    try:
        if deadline is not None and clock()>=deadline:raise CollectionStop('night_deadline')
        backend.open(fixture)
        for _ in range(cap+20):
            if deadline is not None and clock()>=deadline:raise CollectionStop('night_deadline')
            if getattr(adapter,'sent',0)>=cap and not getattr(adapter,'queue',[]) and not getattr(adapter,'pending',False):
                reason='request_budget_reached';code=0;break
            # The initial field-blur image has already been requested. Consume
            # it immediately; subsequent requests wait BEFORE the image click.
            initial_pair=(attempts==0 and getattr(adapter,'sent',0)>0 and
                (getattr(adapter,'queue',[]) or getattr(adapter,'pending',False)))
            if not initial_pair:wait_before_deadline(uniform(minimum,maximum),deadline,clock,sleeper)
            attempts+=1
            source,prompt=backend.refresh()
            stored=store.save(source,prompt,proof=getattr(backend,'last_proof',None))
            progress=dict(utc=clock().isoformat(),new_images=len(store.seen),generation_requests=getattr(adapter,'sent',None),
                initial_images=initial,total_images=initial+len(store.seen),deadline=deadline.isoformat() if deadline is not None else None,phase='collecting')
            atomic_publish(store.out/'progress.json',json_bytes(progress))
            if stored:print(json.dumps(progress),flush=True)
            if len(store.seen)>=cap:reason='request_budget_reached';code=0;break
    except CollectionStop as exc:
        reason=exc.code
        if reason=='night_deadline' or (reason=='generation_preflight_failed' and getattr(adapter,'deadline_hit',False)):
            reason='night_deadline';code=0
    except KeyboardInterrupt:reason='manual_interrupt';code=130
    except ValueError:reason='invalid_png_or_unknown_prompt'
    except Exception:reason='browser_or_collection_error'
    finally:
        # Playwright reads/close pump callbacks. Latch the stop first so those
        # callbacks cannot release an autonomous request after collection ends.
        backend.failure=getattr(backend,'failure',None) or reason
        if code not in (0,130):
            try:save_failure_diagnostics(backend,reason)
            except Exception:pass
        try:backend.close()
        except Exception:
            if code==0:reason='browser_close_error';code=1
    summary=dict(schema='overnight-tax-capture-v1',source_alias=fixture['alias'],requested_count=cap,
        actual_count=len(store.seen),actual_generation_requests=getattr(adapter,'sent',None),
        initial_annotation_count=initial,total_images=initial+len(store.seen),attempts=attempts,
        stop_reason=reason,exit_code=code,automatic_retries=False,automatic_restart=False,
        min_interval=minimum,max_interval=maximum,deadline=deadline.isoformat() if deadline is not None else None,
        invoice_query_performed=False,model_inference_performed=False,training_allowed=False,
        backend_failure=getattr(backend,'failure',None),rejected_requests=getattr(backend,'rejected',[]))
    store.finish(summary)
    atomic_publish(store.out/'progress.json',json_bytes(dict(utc=clock().isoformat(),
        new_images=len(store.seen),generation_requests=getattr(adapter,'sent',None),
        initial_images=initial,total_images=initial+len(store.seen),deadline=deadline.isoformat() if deadline is not None else None,
        phase='stopped',stop_reason=reason,exit_code=code)))
    print(json.dumps(summary),flush=True)
    return summary

def _restore_startup_locked(data,archive):
    if (data/'manifest.json').read_bytes()!=(archive/'manifest-before.json').read_bytes():
        raise ValueError('Live manifest changed; refuse rollback over a newer writer')
    for name in ['summary.json','exit-code.txt']:
        saved=archive/name
        if saved.exists() and not (data/name).exists():atomic_publish(data/name,saved.read_bytes())
    old=(archive/'policy-before.json').read_bytes();current=(data/'policy.json').read_bytes()
    if current==(archive/'policy-after.json').read_bytes():atomic_publish(data/'policy.json',old,expected=current)

def restore_live_startup(data,session):
    data=Path(data).resolve();archive=data/'provenance/collection-stops'/session
    with (data/'.collector.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _restore_startup_locked(data,archive)

def prepare_live(data,session,cap,minimum=60,maximum=90):
    from annotate_assisted_test import load_rows
    data=Path(data).resolve()
    with (data/'.collector.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,_,_=load_rows(data)
        archive=data/'provenance/collection-stops'/session;archive.mkdir(parents=True,exist_ok=False)
        old=(data/'policy.json').read_bytes()
        atomic_publish(archive/'policy-before.json',old)
        atomic_publish(archive/'manifest-before.json',(data/'manifest.json').read_bytes())
        policy=json.loads(old);policy.update(planned_max_images=len(rows)+cap,
            active_collection='explicitly requested overnight run',active_request_cap=cap,
            active_interval_seconds=[minimum,maximum],automatic_restart=False)
        atomic_publish(archive/'policy-after.json',json_bytes(policy))
        try:
            for name in ['summary.json','exit-code.txt']:
                p=data/name
                if p.exists():os.rename(p,archive/name)
            atomic_publish(data/'policy.json',json_bytes(policy),expected=old)
            atomic_publish(archive/'prepared.json',json_bytes(dict(initial_images=len(rows),request_cap=cap)))
        except BaseException:
            _restore_startup_locked(data,archive);raise
    return len(rows)

def initialize_store(output,alias,data):
    # A failed __init__ may retain a live flock in its traceback. Keep an
    # explicit reference so it can be closed BEFORE rollback takes that lock.
    candidate=None
    try:
        candidate=CollectionStore.__new__(CollectionStore)
        CollectionStore.__init__(candidate,output,alias,annotation_data=data)
        return candidate
    except BaseException:
        if candidate is not None and getattr(candidate,'live_lock',None):candidate.close()
        restore_live_startup(data,Path(output).name)
        raise

def start_prefill(data,output,total_cap):
    python=PROJECT/'.venv-mps-full-data/bin/python'
    command=[str(python),str(PROJECT/'scripts/generate_full_data_proposals.py'),'--data',str(data),
        '--model',str(ASSETS/'models/hf-domain-balanced-e03-e04-average-v1'),
        '--checkpoint',str(ASSETS/'averaging-candidates/domain-balanced-e03-e04-average-v1/weights-only.pt'),
        '--pipeline-config',str(PROJECT/'reports/full-data-goal-20261201/pipeline-domain-balanced-average-e03-e04-greedy-colorfix-v2.json'),
        '--output',str(output),'--device','cpu','--watch','--interval','5','--max-rows',str(total_cap)]
    logfile=output.with_suffix('.log');logfile.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(logfile,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as log:
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
    return process

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture-config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--annotation-data',type=Path,required=True);parser.add_argument('--until',default=None,
        help='Optional deadline (HH:MM or ISO timestamp); omit to run until manually stopped')
    parser.add_argument('--max-requests',type=int,default=10000)
    parser.add_argument('--min-interval',type=float,default=60);parser.add_argument('--max-interval',type=float,default=90)
    parser.add_argument('--prefill',action='store_true')
    action=parser.add_mutually_exclusive_group(required=True);action.add_argument('--collect',action='store_true');action.add_argument('--plan-only',action='store_true')
    args=parser.parse_args(argv);awake=None;store=None;worker=None
    try:
        fixture=validate_fixture(json.loads(args.fixture_config.read_text()))
        deadline=parse_deadline(args.until);validate_options(args.max_requests,args.min_interval,args.max_interval,deadline)
        plan=dict(schema='overnight-tax-capture-plan-v1',source_alias=fixture['alias'],request_cap=args.max_requests,
            deadline=deadline.isoformat() if deadline is not None else None,min_interval=args.min_interval,max_interval=args.max_interval,
            no_automatic_retries=True,no_automatic_restart=True,invoice_query_allowed=False,
            browser='ordinary single session; existing reviewed request/response guards',
            collector_core_sha256=hashlib.sha256(Path(__file__).with_name('collect_real_blind_test.py').read_bytes()).hexdigest())
        if plan['collector_core_sha256']!=REVIEWED_CORE_SHA:raise ValueError('Reviewed collector core changed')
        if args.plan_only:print(json.dumps(plan,ensure_ascii=False,indent=2));return 0
        if not Path('/path/to/external-volume').is_mount():raise ValueError('External SSD is not mounted')
        if args.out.exists():raise ValueError('Existing raw directory refused')
        output,data=args.out.resolve(),args.annotation_data.resolve()
        if output.is_relative_to(data) or data.is_relative_to(output):raise ValueError('Raw and live paths must be separate')
        initial=prepare_live(args.annotation_data,args.out.name,args.max_requests,args.min_interval,args.max_interval)
        store=initialize_store(args.out,fixture['alias'],args.annotation_data)
        atomic_publish(args.out/'night-plan.json',json_bytes(plan))
        awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if args.prefill:
            worker_output=ASSETS/'proposal-runs'/('overnight-'+args.out.name)
            worker=start_prefill(args.annotation_data,worker_output,initial+args.max_requests)
            atomic_publish(args.out/'prefill-worker.json',json_bytes(dict(pid=worker.pid,output=str(worker_output))))
        adapter=NightGenerationAdapter(args.out,args.max_requests,args.min_interval,args.max_interval,deadline)
        result=run_night(BrowserBackend(adapter,headless=True),store,fixture,args.max_requests,args.min_interval,args.max_interval,deadline)
        if worker:
            try:worker.wait(timeout=15)
            except subprocess.TimeoutExpired:pass  # It drains pending drafts; terminal capture markers stop its watch.
            atomic_publish(args.out/'prefill-status.json',json_bytes(dict(pid=worker.pid,exit_code=worker.poll(),draining=worker.poll() is None)))
        return result['exit_code']
    except Exception:
        print('Night collector stopped safely; check configuration and retained files. No automatic retry.',file=sys.stderr)
        return 1
    finally:
        if store:
            if not (store.out/'summary.json').exists():
                try:store.finish(dict(schema='overnight-tax-capture-v1',exit_code=1,stop_reason='startup_or_collection_error',actual_count=len(store.seen),automatic_retries=False,automatic_restart=False))
                except Exception:pass
            store.close()
        if awake:
            awake.terminate()
            try:awake.wait(timeout=5)
            except subprocess.TimeoutExpired:awake.kill()

if __name__=='__main__':raise SystemExit(main())
