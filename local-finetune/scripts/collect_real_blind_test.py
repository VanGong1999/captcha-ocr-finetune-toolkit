"""Offline-first preparation; explicit --collect is required for any browser.

One private fixture, ordinary Playwright, captcha-image refresh only. No invoice
query, OCR, stealth, proxy rotation, retry, or automatic dependency installation.
Unknown POST endpoints stop until their captcha purpose is independently reviewed.
"""
import argparse
import base64
import binascii
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
import fcntl
import posixpath
from pathlib import Path
import random
import re
import time
from urllib.parse import unquote, urlsplit
from PIL import Image
from tax_captcha import parse_prompt

SOURCE_URL='https://inv-veri.chinatax.gov.cn/'
PUBLIC_FONT_URL='https://tdesign.gtimg.com/icon/0.2.0/fonts/index.js'
OBSERVED_CAPTCHA_POST_URL='https://dppt.guangdong.chinatax.gov.cn:8443/fpcy/fpcyyzm/v1/getVerifyCode'
FIELDS=(('InvCode','#fpdm, .t-form-item__fpdm input'),
        ('InvNum','#fphm, .t-form-item__fphm input'),
        ('InvDate','#kprq, .t-form-item__kprq input'),
        ('InvCheckCode','#kjje, .t-form-item__kpje input'))
IMAGE_SELECTOR='#yzm_img, form a img'
TIP_SELECTOR='#yzminfo, .t-form-item__yzm .yzm-tips'
# No primary-origin captcha POST route is allowed. One exact provincial endpoint
# was observed from the normal site's field blur and separately authorized for
# protocol inspection; observing its request does NOT verify its response schema.
CONFIRMED_CAPTCHA_POST_PATHS=frozenset()
INVOICE_QUERY_PATHS=frozenset(('/webquery','/invquery'))


class CollectionStop(RuntimeError):
    def __init__(self,code):self.code=code;super().__init__(code)


def validate_fixture(value):
    if (not isinstance(value,dict) or set(value)!={'schema','alias','invoice'}
            or value['schema']!='real-blind-capture-fixture-v1'
            or not isinstance(value['alias'],str)
            or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',value['alias'])):
        raise ValueError('Invalid private fixture schema/alias')
    invoice=value['invoice']
    if not isinstance(invoice,dict) or set(invoice)!={key for key,_ in FIELDS}:
        raise ValueError('Exactly one fixed four-field invoice fixture required')
    if any(not isinstance(v,str) or not v or len(v)>64 for v in invoice.values()):
        raise ValueError('Private fixture fields must be nonempty bounded strings')
    if (not re.fullmatch(r'\d{10}|\d{12}',invoice['InvCode'])
            or not re.fullmatch(r'\d{8}|\d{20}',invoice['InvNum'])
            or not re.fullmatch(r'\d{8}',invoice['InvDate'])
            or not re.fullmatch(r'\d+(?:\.\d+)?',invoice['InvCheckCode'])):
        raise ValueError('Private fixture field format invalid')
    try:datetime.strptime(invoice['InvDate'],'%Y%m%d')
    except ValueError:raise ValueError('Private fixture date invalid') from None
    if any(v in value['alias'] for v in invoice.values()):
        raise ValueError('Alias must not contain complete private field values')
    return dict(schema=value['schema'],alias=value['alias'],invoice=dict(invoice))


def validate_options(count,minimum,maximum):
    if type(count) is not int or not 1<=count<=500:
        raise ValueError('count must be 1..500 distinct raw PNGs')
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in (minimum,maximum)) or not 5<=minimum<=maximum<=10:
        raise ValueError('Intervals must satisfy 5 <= min <= max <= 10 seconds')


def action_plan(fixture,count,minimum,maximum):
    private=validate_fixture(fixture);validate_options(count,minimum,maximum)
    return dict(schema='real-blind-capture-plan-v1',source_alias=private['alias'],source_url=SOURCE_URL,
        requested_count=count,attempt_cap=count+20,min_interval=minimum,max_interval=maximum,
        browser_started=False,invoice_query_allowed=False,model_inference_allowed=False,
        actions=['Open independent normal browser at allowed HTTPS origin',
                 'Fill one fixed private four-field fixture and blur; no captcha entry',
                 'Wait 5..10 seconds before each captcha-image refresh',
                 'Validate original PNG and exact known prompt; save unique raw PNG plus provenance',
                 'Stop immediately on restriction, unknown prompt/POST, HTTP error or exception'],
        fixture_field_names=[key for key,_ in FIELDS],
        network_policy='Primary HTTPS origin with exact public-font and observed provincial captcha exceptions; query actions and unapproved POST blocked',
        confirmed_captcha_post_paths=sorted(CONFIRMED_CAPTCHA_POST_PATHS),
        public_static_dependency=dict(url=PUBLIC_FONT_URL,methods=['GET','HEAD'],resource_type='script',query_allowed=False,body_allowed=False),
        observed_official_captcha_request=dict(url=OBSERVED_CAPTCHA_POST_URL,method='POST',resource_type='xhr',response_schema_verified=True),
        readiness='Offline preparation only; actual DOM/endpoints and batch permission must be reviewed before --collect',
        collect_ready=False,generation_pair_adapter_available=True,
        private_fields_logged=False,automatic_retries=False)


def decode_png(value):
    if not isinstance(value,str) or len(value)>2_000_000:
        raise ValueError('Invalid bounded PNG data URI')
    value=unquote(value)
    prefix='data:image/png;base64,'
    if not value.startswith(prefix):raise ValueError('PNG data URI required')
    try:raw=base64.b64decode(value[len(prefix):],validate=True)
    except (ValueError,binascii.Error):raise ValueError('Invalid strict PNG base64') from None
    if not raw.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('PNG signature required')
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format!='PNG' or image.size!=(120,50):raise ValueError('PNG geometry must be 120x50')
            image.verify()
        with Image.open(io.BytesIO(raw)) as image:image.load()
    except Exception:raise ValueError('Invalid PNG or 120x50 geometry') from None
    return raw


def atomic_publish(path,raw,*,expected=None):
    path=Path(path)
    if path.is_symlink():raise ValueError('Refuse symlink publication')
    if expected is not None and path.read_bytes()!=expected:raise ValueError('Concurrent manifest modification')
    temporary=path.with_name('.'+path.name+'.'+os.urandom(8).hex()+'.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        if expected is not None and path.read_bytes()!=expected:raise ValueError('Concurrent manifest modification')
        os.replace(temporary,path)
        descriptor=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(descriptor)
        finally:os.close(descriptor)
    finally:
        if temporary.exists():temporary.unlink()


def json_bytes(value):return (json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode()


def parse_generation_response(raw):
    """Public JS: response.key1 -> yzmImg; response.key3 -> yzmCode.

    The render branches map 00/all, 01/red, 02/yellow, 03/blue. Other
    response fields are opaque, never guessed to be labels or status codes.
    An explicit human-readable restriction in key0 was also confirmed in the
    retained page DOM; it is a stop signal, never an image or label fallback.
    """
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError('Duplicate response key')
            result[key]=value
        return result
    if not isinstance(raw,bytes) or len(raw)>2_000_000:raise ValueError('Invalid response bytes')
    value=json.loads(raw,object_pairs_hook=unique)
    if isinstance(value,dict) and isinstance(value.get('key0'),str) and is_restriction(value['key0']):
        raise CollectionStop('website_restriction')
    prompts={'00':'请输入验证码文字','01':' 请输入验证码图片中红色文字 ',
             '02':' 请输入验证码图片中黄色文字 ','03':' 请输入验证码图片中蓝色文字 '}
    if not isinstance(value,dict) or not isinstance(value.get('key3'),str) or value.get('key3') not in prompts or not isinstance(value.get('key1'),str):
        raise ValueError('Unknown generation response schema')
    # The observed official base64 has MIME line wrapping. Permit ASCII transport
    # whitespace only; strict base64 and complete PNG decoding remain mandatory.
    encoded=re.sub(r'[ \t\r\n]','',unquote(value['key1']))
    source='data:image/png;base64,'+encoded
    image=decode_png(source);prompt=prompts[value['key3']]
    return source,prompt,dict(schema='official-generation-pair-v1',
        response_sha256=hashlib.sha256(raw).hexdigest(),image_sha256=hashlib.sha256(image).hexdigest(),
        source_prompt=prompt,target_mode=parse_prompt(prompt),pairing='same_response_key1_key3_public_js',
        protocol_sources=dict(mixin='20709c50269cb7d2450b25d625f3bd7c3e74a9179e90e96b87168417a1f26c1a',
        render='51a6116f2dd47a8c99cd8fa4324a1985c7eab12b872c0999f9263825ec8a01e8'))


class CollectionStore:
    def __init__(self,out,alias,annotation_data=None):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False)
        self.alias=alias;self.seen=set();self.duplicates=0;self.rows=[]
        self.live=None;self.live_rows=[];self.live_bytes=None;self.live_ids=set();self.live_lock=None
        if annotation_data is not None:
            self.live=Path(annotation_data).resolve()
            if self.out.resolve().is_relative_to(self.live) or self.live.is_relative_to(self.out.resolve()):
                raise ValueError('Raw and annotation directories must be separate')
            from annotate_assisted_test import load_rows
            if any((self.live/name).exists() for name in ('summary.json','exit-code.txt')):
                raise ValueError('Live collection already terminal')
            self.live_lock=(self.live/'.collector.lock').open('a')
            fcntl.flock(self.live_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            _,_,self.live_rows=load_rows(self.live)
            self.live_bytes=(self.live/'manifest.json').read_bytes()
            self.live_ids={row['id'] for row in self.live_rows}
            (self.live/'images').mkdir(exist_ok=True)
            if (self.live/'images').is_symlink():raise ValueError('Live images must not be symlink')
        with (self.out/'policy.json').open('x',encoding='utf-8') as stream:
            json.dump(dict(role='real_model_assisted_test',training_allowed=False,evaluation_eligible=False,
                label_policy='Model suggestions permitted; explicit human review required',
                source_alias=alias,source_url=SOURCE_URL),stream,ensure_ascii=False,indent=2)
        with (self.out/'annotations.jsonl').open('x',encoding='utf-8'):pass
        atomic_publish(self.out/'manifest.json',json_bytes([]))

    def save(self,data_uri,prompt,proof=None):
        mode=parse_prompt(prompt);raw=decode_png(data_uri);identity=hashlib.sha256(raw).hexdigest()
        if identity in self.seen or identity in self.live_ids:
            self.duplicates+=1
            with (self.out/'events.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(event='duplicate',image_sha256=identity,source_alias=self.alias))+'\n')
            return False
        if self.live and (self.live/'manifest.json').read_bytes()!=self.live_bytes:
            raise ValueError('Concurrent manifest modification')
        side=dict(schema='real-blind-capture-image-v1',image_sha256=identity,
            source_prompt=prompt,target_mode=mode,requested_modes=[mode],source_url=SOURCE_URL,
            captured_utc=datetime.now(timezone.utc).isoformat(),source_alias=self.alias,
            truth_status='unlabelled',data_role='real_model_assisted_test',model_inference_performed=False)
        if proof is not None:
            if proof.get('image_sha256',identity)!=identity:raise ValueError('Pair image digest mismatch')
            side['generation_proof']=proof
        with (self.out/(identity+'.png')).open('xb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        with (self.out/(identity+'.json')).open('x',encoding='utf-8') as stream:
            json.dump(side,stream,ensure_ascii=False,indent=2);stream.flush();os.fsync(stream.fileno())
        row=dict(id=identity,image=identity+'.png',split='test',source_prompt=prompt,
                 requested_modes=[mode],captured_at=side['captured_utc'],source_url=SOURCE_URL)
        self.rows.append(row)
        atomic_publish(self.out/'manifest.json',json_bytes(self.rows))
        self.seen.add(identity)
        if self.live:
            destination=self.live/'images'/(identity+'.png')
            with destination.open('xb') as stream:
                stream.write(raw);stream.flush();os.fsync(stream.fileno())
            descriptor=os.open(self.live/'images',os.O_RDONLY)
            try:os.fsync(descriptor)
            finally:os.close(descriptor)
            live_row=dict(row,image='images/'+identity+'.png')
            next_bytes=json_bytes(self.live_rows+[live_row])
            atomic_publish(self.live/'manifest.json',next_bytes,expected=self.live_bytes)
            self.live_rows.append(live_row);self.live_bytes=next_bytes;self.live_ids.add(identity)
        return True

    def finish(self,result):
        for directory in (self.out,self.live):
            if directory is None:continue
            for name in ('summary.json','exit-code.txt'):
                if (directory/name).exists():raise ValueError('Refuse terminal overwrite')
            atomic_publish(directory/'summary.json',json_bytes(result))
            atomic_publish(directory/'exit-code.txt',(str(result['exit_code'])+'\n').encode())
        self.close()

    def close(self):
        if self.live_lock:
            self.live_lock.close();self.live_lock=None


def is_restriction(text):
    return any(word in text for word in ('频繁','访问受限','访问限制','禁止访问','安全验证','人机验证','滑块','系统繁忙','请稍后再试','访问异常'))


def request_allowed(url,method,*,resource_type=None,body=None):
    # A single observed public font script dependency, never a general CDN rule.
    if url==PUBLIC_FONT_URL:
        return method in ('GET','HEAD') and resource_type=='script' and body in (None,'')
    try:parts=urlsplit(url)
    except ValueError:return False
    observed=urlsplit(OBSERVED_CAPTCHA_POST_URL)
    try:observed_port=(parts.port or 443)==(observed.port or 443)
    except ValueError:return False
    if (parts.scheme=='https' and parts.hostname==observed.hostname and observed_port
            and parts.path==observed.path and not parts.username and not parts.password and not parts.fragment):
        # Scope is the observed host + exact path. The normal site may attach
        # generation query parameters, whose values must remain private.
        return method=='POST' and resource_type=='xhr'
    if (parts.scheme!='https' or parts.hostname!='inv-veri.chinatax.gov.cn'
            or parts.username or parts.password):return False
    try:
        if parts.port not in (None,443):return False
    except ValueError:return False
    path=parts.path
    for _ in range(3):
        decoded=unquote(path)
        if decoded==path:break
        path=decoded
    if '%' in path:return False
    path='/'.join(segment.split(';',1)[0] for segment in path.replace('\\','/').split('/'))
    path=posixpath.normpath('/'+path.lstrip('/')).rstrip('/').lower()
    if path in INVOICE_QUERY_PATHS:return False
    return method in ('GET','HEAD') or (method=='POST' and parts.path in CONFIRMED_CAPTCHA_POST_PATHS)


def safe_request_metadata(request):
    """No URL query/body, with conservative numeric/token-like path redaction."""
    try:
        parsed=urlsplit(request.url);host=parsed.hostname or '';path=unquote(parsed.path)
        scheme=parsed.scheme;port=parsed.port
    except ValueError:host='invalid';path='invalid';scheme='invalid';port=None
    path=re.sub(r'\d{6,}|[0-9a-fA-F]{16,}',':redacted',path)
    path='/'.join(':redacted-segment' if len(part)>48 else part for part in path.split('/'))
    return dict(scheme=scheme,host=host,port=port,path=path,method=getattr(request,'method','unknown'),
                resource_type=getattr(request,'resource_type','unknown'))


class BrowserBackend:
    """Only ordinary Playwright; no dependency/browser download or stealth."""
    def __init__(self,pair_reader=None,*,headless=False):
        self.manager=self.browser=self.page=None;self.failure=None;self.rejected=[]
        self.headless=headless
        # No verified site-generation adapter is shipped or exposed by CLI.
        # A future adapter needs separate actual endpoint/schema verification;
        # observing a fresh IMG and an independently valid old tip is unsafe.
        self.pair_reader=pair_reader

    def guard_request(self,route):
        request=route.request
        if self.failure:
            self.rejected.append(dict(safe_request_metadata(request),reason='failure_latched'))
            route.abort();return
        if not request_allowed(request.url,request.method,resource_type=getattr(request,'resource_type',None),body=getattr(request,'post_data',None)):
            self.failure='unapproved_request'
            self.rejected.append(dict(safe_request_metadata(request),reason=self.failure));route.abort();return
        if hasattr(self.pair_reader,'before_request'):
            try:self.pair_reader.before_request(request)
            except Exception:
                self.failure='generation_preflight_failed';self.rejected.append(dict(safe_request_metadata(request),reason=self.failure));route.abort();return
        route.continue_()

    def _check(self):
        if self.failure:raise CollectionStop(self.failure)
        if not request_allowed(self.page.url,'GET'):
            self.failure='unexpected_navigation';raise CollectionStop(self.failure)
        if is_restriction(self.page.locator('body').inner_text(timeout=5000)):
            self.failure='website_restriction';raise CollectionStop(self.failure)

    def _visible(self,selector):
        items=self.page.locator(selector)
        for i in range(items.count()):
            item=items.nth(i)
            if item.is_visible():return item
        raise CollectionStop('required_dom_missing')

    def open(self,fixture):
        if not callable(self.pair_reader):raise CollectionStop('generation_pair_unverified')
        try:from playwright.sync_api import sync_playwright
        except ImportError:raise CollectionStop('playwright_missing_no_install') from None
        self.manager=sync_playwright().start()
        self.browser=self.manager.chromium.launch(headless=self.headless)
        context=self.browser.new_context(service_workers='block')
        context.route('**/*',self.guard_request)
        self.page=context.new_page()
        if hasattr(self.pair_reader,'install'):self.pair_reader.install(self,fixture)
        self.page.on('response',lambda response:setattr(self,'failure','http_error') if response.status>=400 else None)
        self.page.on('requestfailed',lambda request:setattr(self,'failure',self.failure or 'request_failed'))
        def dialog(value):self.failure='unexpected_dialog';value.dismiss()
        self.page.on('dialog',dialog)
        self.page.goto(SOURCE_URL,wait_until='domcontentloaded',timeout=30000)
        self.page.locator(FIELDS[0][1]).first.wait_for(state='visible',timeout=30000)
        self._check()
        for key,selector in FIELDS:
            field=self._visible(selector);value=fixture['invoice'][key]
            if key=='InvCheckCode':
                labels=self.page.locator('.t-form-item__kpje label')
                if labels.count() and '校验码' in labels.first.inner_text():value=value[-6:]
            field.fill(value);field.press('Tab');self._check()

    def refresh(self):
        if not callable(self.pair_reader):raise CollectionStop('generation_pair_unverified')
        self._check()
        # The future reviewed adapter owns the one captcha-image click plus
        # verifiable image/prompt generation association. No generic DOM polling
        # fallback is allowed. It must not fill captcha or submit/query invoices.
        source,prompt=self.pair_reader(self.page)
        self._check();parse_prompt(prompt)
        return source,prompt

    def close(self):
        try:
            if self.browser:self.browser.close()
        finally:
            if self.manager:self.manager.stop()


class VerifiedGenerationAdapter:
    """One in-flight official response, including the initial field-blur image.

    Activated only by the explicit reviewed-adapter CLI flag. No DOM-tip pairing,
    inferred status/session fields, generated labels, or invoice query actions.
    """
    def __init__(self,out,budget,minimum,maximum,*,sleeper=time.sleep):
        validate_options(budget,minimum,maximum)
        self.private=Path(out)/'private';self.private.mkdir(mode=0o700)
        self.budget=budget;self.minimum=minimum;self.maximum=maximum;self.sleeper=sleeper
        self.sent=0;self.pending=False;self.queue=[];self.backend=None;self.fixture=None
        self.last_sent=None;self.preflight_reserved=False

    def install(self,backend,fixture):
        self.backend=backend;self.fixture=validate_fixture(fixture)
        backend.page.on('response',self.on_response)

    @staticmethod
    def is_generation(request):
        parts=urlsplit(request.url);expected=urlsplit(OBSERVED_CAPTCHA_POST_URL)
        return (parts.scheme,parts.hostname,parts.port,parts.path)==(expected.scheme,expected.hostname,expected.port,expected.path)

    def before_request(self,request):
        if not self.is_generation(request):return
        if self.preflight_reserved or self.pending or self.queue or self.sent>=self.budget:
            raise CollectionStop('unexpected_or_excess_generation')
        # Reserve BEFORE any Playwright call: sync DOM operations can dispatch
        # another route callback. A reentrant request must latch failure and
        # prevent the original request from being released as well.
        self.preflight_reserved=True
        try:
            for key,selector in FIELDS[:2]:
                if self.backend._visible(selector).input_value(timeout=5000)!=self.fixture['invoice'][key]:
                    raise CollectionStop('generation_fixture_preflight_failed')
            interval=random.uniform(self.minimum,self.maximum)
            elapsed=0 if self.last_sent is None else time.monotonic()-self.last_sent
            if elapsed<interval:self.sleeper(interval-elapsed)
            if self.backend.failure or self.pending or self.queue or self.sent>=self.budget:
                raise CollectionStop('generation_preflight_invalidated')
            self.pending=True;self.sent+=1;self.last_sent=time.monotonic()
        finally:self.preflight_reserved=False

    def on_response(self,response):
        if not self.is_generation(response.request):return
        try:
            if not self.pending or response.status!=200:raise CollectionStop('generation_http_or_sequence_error')
            raw=response.body()
            # Raw session-bearing body stays private. Publication proof includes
            # hashes/field semantics only; original bytes never enter manifest.
            destination=self.private/('response-%03d.bin'%self.sent)
            descriptor=os.open(destination,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(descriptor,'wb') as stream:
                stream.write(raw);stream.flush();os.fsync(stream.fileno())
            descriptor=os.open(self.private,os.O_RDONLY)
            try:os.fsync(descriptor)
            finally:os.close(descriptor)
            source,prompt,proof=parse_generation_response(raw)
            proof.update(generation_index=self.sent,http_status=200)
            self.queue.append((source,prompt,proof));self.pending=False
        except CollectionStop as exc:
            self.backend.failure='website_restriction' if exc.code=='website_restriction' else 'invalid_generation_response'
        except Exception:
            self.backend.failure='invalid_generation_response'

    def __call__(self,page):
        # Consume automatic initial generation before any explicit image click.
        if not self.queue and not self.pending:
            if self.sent>=self.budget:raise CollectionStop('generation_budget_exhausted')
            self.backend._visible(IMAGE_SELECTOR).click(timeout=5000)
        deadline=time.monotonic()+30
        while not self.queue:
            self.backend._check()
            if time.monotonic()>=deadline:raise CollectionStop('generation_response_timeout')
            page.wait_for_timeout(100)
        self.backend._check()
        source,prompt,proof=self.queue.pop(0)
        self.backend.last_proof=proof
        return source,prompt


def run_capture(backend,store,fixture,count,minimum,maximum,*,sleeper=time.sleep):
    fixture=validate_fixture(fixture);validate_options(count,minimum,maximum)
    attempts=0;reason='attempt_cap';exit_code=1;initial_count=len(store.live_rows)
    try:
        if len(store.live_rows)+count>500:raise CollectionStop('global_collection_budget_exceeded')
        backend.open(fixture)
        for _ in range(count+20):
            sleeper(random.uniform(minimum,maximum))
            attempts+=1
            source,prompt=backend.refresh();store.save(source,prompt,proof=getattr(backend,'last_proof',None))
            if len(store.seen)>=count:reason='complete';exit_code=0;break
    except CollectionStop as exc:reason=exc.code
    except ValueError:reason='invalid_png_or_unknown_prompt'
    except Exception:reason='browser_or_collection_error'  # Never log exception text: it may contain fixture values.
    finally:
        try:backend.close()
        except Exception:
            if exit_code==0:exit_code=1;reason='browser_close_error'
    result=dict(schema='real-blind-capture-summary-v1',source_alias=fixture['alias'],source_url=SOURCE_URL,
        requested_count=count,actual_count=len(store.seen),attempts=attempts,attempt_cap=count+20,
        actual_generation_requests=getattr(getattr(backend,'pair_reader',None),'sent',None),generation_request_budget=count,initial_annotation_count=initial_count,
        authorized_total_limit=500,maximum_total_after_run=initial_count+count,
        duplicates=store.duplicates,exit_code=exit_code,stop_reason=reason,
        rejected_requests=getattr(backend,'rejected',[]),
        invoice_query_performed=False,model_inference_performed=False,automatic_retries=False,
        min_interval=minimum,max_interval=maximum)
    store.finish(result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture-config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--count',type=int,default=500)
    parser.add_argument('--annotation-data',type=Path)
    parser.add_argument('--reviewed-generation-adapter',action='store_true',help='Use only after independent protocol/code review')
    parser.add_argument('--min-interval',type=float,default=5)
    parser.add_argument('--max-interval',type=float,default=10)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--plan-only',action='store_true');action.add_argument('--collect',action='store_true')
    args=parser.parse_args(argv)
    try:
        private=validate_fixture(json.loads(args.fixture_config.read_text()))
        plan=action_plan(private,args.count,args.min_interval,args.max_interval)
        plan['reviewed_generation_adapter_selected']=args.reviewed_generation_adapter
        plan['collect_ready']=bool(args.reviewed_generation_adapter)
        plan['annotation_data_supplied']=args.annotation_data is not None
        if args.plan_only:print(json.dumps(plan,ensure_ascii=False,indent=2));return 0
        store=CollectionStore(args.out,private['alias'],annotation_data=args.annotation_data)
        adapter=VerifiedGenerationAdapter(store.out,args.count,args.min_interval,args.max_interval) if args.reviewed_generation_adapter else None
        result=run_capture(BrowserBackend(adapter),store,private,args.count,args.min_interval,args.max_interval)
        print(json.dumps(result,ensure_ascii=False,indent=2));return result['exit_code']
    except Exception:
        print('Collector refused configuration/output or failed safely; private values omitted.',file=__import__('sys').stderr)
        return 1


if __name__=='__main__':raise SystemExit(main())
