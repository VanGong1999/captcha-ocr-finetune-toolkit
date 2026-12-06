"""Explicit single-attempt UI driver; never reconstructs official encrypted POSTs.

DOM and endpoint paths are grounded in retained public website JS (2026-12-01).
No live verification of this driver has been performed. A reviewed exact-URL
profile is mandatory. Unknown official result codes require manual review.
"""
import base64
import json
import math
from pathlib import Path
import re
import time
import threading
from urllib.parse import unquote,urlsplit

SOURCE='https://inv-veri.chinatax.gov.cn/'
PUBLIC_FONT='https://tdesign.gtimg.com/icon/0.2.0/fonts/index.js'
SELECTORS=(('InvCode','#fpdm, .t-form-item__fpdm input'),
           ('InvNum','#fphm, .t-form-item__fphm input'),
           ('InvDate','#kprq, .t-form-item__kprq input'),
           ('InvCheckCode','#kjje, .t-form-item__kpje input'))
IMAGE='#yzm_img, form a img'
TIP='#yzminfo, .t-form-item__yzm .yzm-tips'


def validate_profile(value):
    if not isinstance(value,dict) or set(value)!={'schema','reviewed','captcha_url','query_url'}:
        raise ValueError('Exact reviewed UI profile required')
    if value['schema']!='reviewed-official-ui-profile-v1' or value['reviewed'] is not True:
        raise ValueError('Official URLs must be independently reviewed before enabling this profile')
    for name,suffix in (('captcha_url','/fpcyyzm/v1/getVerifyCode'),('query_url','/fpcyConctroller/v1/queryFpcyxx')):
        if not isinstance(value[name],str) or '?' in value[name] or '#' in value[name] or any(ord(char)<33 or ord(char)==127 for char in value[name]):
            raise ValueError('Profile endpoint must not contain query/fragment/control characters')
        parts=urlsplit(value[name])
        if parts.scheme!='https' or not parts.hostname or not parts.hostname.endswith('.chinatax.gov.cn'):
            raise ValueError('Official HTTPS host required')
        if parts.username is not None or parts.password is not None or parts.query or parts.fragment or parts.path!='/fpcy'+suffix:
            raise ValueError('Exact public-JS endpoint path required, without credentials/query/fragment')
        if parts.port not in (None,443,8443):raise ValueError('Unreviewed official port')
    if urlsplit(value['captcha_url']).netloc!=urlsplit(value['query_url']).netloc:
        raise ValueError('Captcha/query URLs must use the same reviewed provincial origin')
    return dict(value)


def match_endpoint(profile,url):
    """Exact reviewed origin/effective-port/path; optional raw decimal t only."""
    if not isinstance(url,str) or '#' in url or any(ord(char)<33 or ord(char)==127 for char in url):return None
    try:
        actual=urlsplit(url)
        if actual.scheme!='https' or actual.username is not None or actual.password is not None:return None
        if '?' in url and re.fullmatch(r't=[0-9]{1,16}',actual.query) is None:return None
        port=actual.port if actual.port is not None else 443
        for name in ('captcha_url','query_url'):
            reviewed=urlsplit(profile[name]);reviewed_port=reviewed.port if reviewed.port is not None else 443
            if actual.hostname==reviewed.hostname and port==reviewed_port and actual.path==reviewed.path:return name
    except (ValueError,TypeError):return None
    return None


def restriction(text):
    return isinstance(text,str) and any(term in text for term in ('超过查验次数','过于频繁','访问频繁','频率限制','超过当日','稍后再试'))


def parse_official_result(value):
    """Only known negative semantics are normalized; no success code is guessed."""
    result=dict(status='requires_manual_review',authenticity=None,official_result=False)
    if not isinstance(value,dict):return result
    # Case variants were seen in official JS and the retained negative sample.
    code=value.get('cyjgDm',value.get('CyjgDm'))
    message=value.get('cyjgMsg',value.get('CyjgMsg'))
    if not isinstance(code,(str,int)) or isinstance(code,bool):return result
    result['official_result']=True
    # Do not export an arbitrary untrusted string/code that may contain fields.
    if re.fullmatch(r'\d{1,3}',str(code)):result['official_code']=str(code)
    if restriction(message):result['status']='rate_limited'
    elif str(code)=='97' and isinstance(message,str) and '验证码错误' in message:result['status']='captcha_error'
    # Positive/negative invoice-authenticity codes remain deliberately unclassified
    # until a reviewed official semantic map with representative evidence exists.
    return result


def parse_generation(value):
    modes={'00':'请输入验证码文字','01':'请输入验证码图片中红色文字',
           '02':'请输入验证码图片中黄色文字','03':'请输入验证码图片中蓝色文字'}
    if not isinstance(value,dict) or value.get('key3') not in modes or not isinstance(value.get('key1'),str):
        raise ValueError('Unknown generation response schema')
    if restriction(value.get('key0')):raise ValueError('Website restriction')
    encoded=re.sub(r'[ \t\r\n]','',unquote(value['key1']))
    if len(encoded)>2_000_000:raise ValueError('Generation image too large')
    raw=base64.b64decode(encoded,validate=True)
    if not raw.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('Generation PNG required')
    return raw,modes[value['key3']]


class RequestPolicy:
    def __init__(self,profile):
        self.profile=validate_profile(profile);self.generations=0;self.queries=0;self.submitting=False;self.stopped=False
    def stop(self):
        if self.stopped:return False
        self.stopped=True;self.submitting=False
        return True
    def allow(self,url,method):
        if self.stopped:return False
        endpoint=match_endpoint(self.profile,url)
        if endpoint is not None:
            if method=='OPTIONS':return True
            if method!='POST':return False
            if endpoint=='captcha_url':
                if self.generations>=1 or self.submitting:return False
                self.generations+=1;return True
            if not self.submitting or self.queries>=1:return False
            self.queries+=1;return True
        if method not in ('GET','HEAD'):return False
        try:parts=urlsplit(url)
        except (ValueError,TypeError):return False
        if url==PUBLIC_FONT:return True
        # Static resources only on the primary official origin; query-like paths
        # and all provincial requests outside the two exact endpoints are blocked.
        return (parts.scheme=='https' and parts.netloc=='inv-veri.chinatax.gov.cn'
                and not parts.username and not parts.fragment
                and not re.search(r'query|verifycode|fpcyyzm',parts.path,re.I))


class WebsiteAttemptCoordinator:
    """Serialize complete website attempts; cooldown starts when the last ends.

    One challenge's captcha -> OCR -> query stays timely. Cooldown applies only
    before a different attempt. This lock is never used by local-only inference.
    """
    def __init__(self,interval=75,*,clock=time.monotonic,sleeper=time.sleep):
        if not math.isfinite(interval) or interval<60:
            raise ValueError('Website attempt cooldown must be at least 60 seconds')
        self.interval=interval;self.clock=clock;self.sleeper=sleeper
        self.lock=threading.Lock();self.last_finished=None;self.restriction_latched=False

    def run(self,action):
        with self.lock:
            if self.restriction_latched:
                return dict(status='rate_limited',authenticity=None,official_result=False,
                            network_performed=False,attempts=0,automatic_retries=False,
                            stop_reason='prior_website_restriction_in_this_process')
            waiting=self.clock()
            if self.last_finished is not None:
                remaining=self.interval-(self.clock()-self.last_finished)
                while remaining>0:
                    self.sleeper(min(remaining,1.0))
                    remaining=self.interval-(self.clock()-self.last_finished)
            waited=(self.clock()-waiting)*1000
            result=None
            try:
                result=action()
                if result.get('status') in ('rate_limited','website_restriction'):
                    self.restriction_latched=True
                result.update(cooldown_wait_ms=waited,website_attempt_interval_seconds=self.interval,
                              website_attempts_serialized=True)
                return result
            finally:
                # A dependency/configuration failure without network does not
                # consume the website quota. An unexpected exception is treated
                # conservatively because it could follow an actual request.
                if result is None or result.get('network_performed',False):
                    self.last_finished=self.clock()


_PROCESS_WEBSITE_COORDINATOR=WebsiteAttemptCoordinator()


class ReviewedBrowserDriver:
    def __init__(self,profile,*,headed=False,coordinator=None):
        self.profile=validate_profile(profile);self.headed=headed
        self.coordinator=coordinator if coordinator is not None else _PROCESS_WEBSITE_COORDINATOR
    @classmethod
    def from_file(cls,path,*,headed=False):
        try:value=json.loads(Path(path).read_text())
        except Exception:raise ValueError('Cannot read reviewed official profile') from None
        return cls(value,headed=headed)

    def verify(self,invoice,runtime):
        from invoice_verifier import validate_invoice
        private=validate_invoice(invoice)
        return self.coordinator.run(lambda:self._verify(private,runtime))

    def _verify(self,invoice,runtime):
        from invoice_verifier import validate_invoice
        private=validate_invoice(invoice)
        result=dict(status='adapter_error',authenticity=None,official_result=False,network_performed=False,
                    attempts=0,automatic_retries=False)
        try:from playwright.sync_api import sync_playwright
        except ImportError:return dict(result,status='official_adapter_unavailable')
        policy=RequestPolicy(self.profile);state={'failure':None,'generation':None,'official':None,'received':False}
        timings={};begin=time.perf_counter()
        def fail(code):
            if policy.stop() and not state['failure']:state['failure']=code
        def abort_stopped(route):
            # Aborted shutdown work can itself emit requestfailed or throw.
            # A terminal attempt never acquires a new failure from cleanup.
            try:route.abort()
            except Exception:pass
        def guard(route):
            if policy.stopped:abort_stopped(route);return
            request=route.request
            if not policy.allow(request.url,request.method):fail('unreviewed_or_excess_request');abort_stopped(route);return
            route.continue_()
        def response(value):
            if policy.stopped:return
            request=value.request
            if value.status==429:fail('rate_limited');return
            if value.status>=400:fail('network_error');return
            if request.method!='POST':return
            endpoint=match_endpoint(self.profile,request.url)
            try:
                if endpoint=='captcha_url':
                    state['generation']=parse_generation(value.json())
                elif endpoint=='query_url':
                    state['received']=True
                    state['official']=parse_official_result(value.json())
            except Exception:
                if endpoint=='query_url':
                    state['received']=True;state['official']=parse_official_result(None)
                else:fail('generation_schema_unverified')
        def visible(page,selector):
            candidates=page.locator(selector)
            for index in range(candidates.count()):
                item=candidates.nth(index)
                if item.is_visible():return item
            raise ValueError('Required reviewed DOM missing')
        def check(page):
            if state['failure']:raise ValueError('Website stopped')
            parts=urlsplit(page.url)
            if parts.scheme!='https' or parts.netloc!='inv-veri.chinatax.gov.cn':fail('unexpected_navigation');raise ValueError('Navigation stopped')
            if restriction(page.locator('body').inner_text(timeout=5000)):fail('rate_limited');raise ValueError('Website restriction')
        def wait(page,predicate,seconds=30):
            deadline=time.perf_counter()+seconds
            while True:
                check(page)
                if time.perf_counter()>=deadline:fail('response_timeout');raise ValueError('Website timeout')
                matched=predicate()
                # DOM reads may take time: a match arriving after the bound is
                # not permission to OCR or submit an expired challenge.
                if time.perf_counter()>=deadline:fail('response_timeout');raise ValueError('Website timeout')
                if matched:return
                page.wait_for_timeout(100)
        try:
            with sync_playwright() as manager:
                browser=manager.chromium.launch(headless=not self.headed)
                try:
                    context=browser.new_context(service_workers='block')
                    context.route('**/*',guard)
                    page=context.new_page();page.on('response',response)
                    page.on('requestfailed',lambda request:fail('network_error') if not policy.stopped else None)
                    def dialog(value):fail('unexpected_dialog');value.dismiss()
                    page.on('dialog',dialog)
                    result['network_performed']=True
                    page.goto(SOURCE,wait_until='domcontentloaded',timeout=30000)
                    page.locator(SELECTORS[1][1]).first.wait_for(state='visible',timeout=30000);check(page)
                    for key,selector in SELECTORS:
                        # Full digital invoices can have an empty code; never fill a hidden code field.
                        if key=='InvCode' and not private[key]:continue
                        field=visible(page,selector);text=private[key]
                        if key=='InvCheckCode':
                            labels=page.locator('.t-form-item__kpje label')
                            if labels.count() and '校验码' in labels.first.inner_text():text=text[-6:]
                        field.fill(text);field.press('Tab');check(page)
                    if not state['generation'] and policy.generations==0:visible(page,IMAGE).click(timeout=5000)
                    wait(page,lambda:state['generation'] is not None)
                    generation=state['generation'];raw,prompt=generation
                    try:expected_mode=runtime.parse_prompt(prompt)
                    except Exception:
                        fail('generation_schema_unverified');raise ValueError('Unparseable generation prompt') from None
                    if expected_mode is None:
                        fail('generation_schema_unverified');raise ValueError('Unparseable generation prompt')
                    def rendered_challenge_matches():
                        # The response callback may precede Vue's image/tip update.
                        # Keep one response fixed; never OCR a stale DOM challenge.
                        if state['generation'] is not generation:
                            fail('challenge_generation_changed');return False
                        try:
                            source=unquote(visible(page,IMAGE).get_attribute('src',timeout=1000) or '')
                            if not source.startswith('data:image/png;base64,'):return False
                            image=base64.b64decode(re.sub(r'[ \t\r\n]','',source.split(',',1)[1]),validate=True)
                            if image!=raw:return False
                            dom_prompt=visible(page,TIP).inner_text(timeout=1000)
                            dom_mode=runtime.parse_prompt(dom_prompt)
                            return dom_mode is not None and dom_mode==expected_mode
                        except Exception:return False
                    wait(page,rendered_challenge_matches)
                    check(page)
                    timings['open_fill_captcha_ms']=(time.perf_counter()-begin)*1000
                    predict_begin=time.perf_counter();suggestion=runtime.predict_bytes(raw,prompt)
                    timings['captcha_pipeline_ms']=(time.perf_counter()-predict_begin)*1000
                    if suggestion.get('status')!='suggested' or not suggestion.get('answer'):
                        fail('captcha_requires_review');raise ValueError('Captcha needs review')
                    check(page)
                    visible(page,'#yzm, .t-form-item__yzm input').fill(suggestion['answer'])
                    # Only this phase can release one exact query POST. Normal UI owns encryption.
                    policy.submitting=True;submitted=time.perf_counter()
                    buttons=page.locator('form button[type="submit"]')
                    if buttons.count()!=1:raise ValueError('Unreviewed submit DOM')
                    if re.sub(r'\s+','',buttons.first.inner_text())!='查验':raise ValueError('Unreviewed submit label')
                    buttons.first.click(timeout=5000)
                    wait(page,lambda:state['received'])
                    result.update(state['official'] or parse_official_result(None))
                    timings['official_submit_response_ms']=(time.perf_counter()-submitted)*1000
                    # Raw response can be encrypted. Only known error text may classify it;
                    # a preview appearing is not proof of authenticity.
                    page.wait_for_timeout(200)
                    if result['status']=='requires_manual_review':
                        messages=' '.join(page.locator('.t-message').all_text_contents())
                        if restriction(messages):result['status']='rate_limited'
                        elif '验证码错误' in messages:result.update(status='captcha_error',official_result=True)
                finally:
                    policy.stop()
                    browser.close()
        except Exception:
            policy.stop()
            if result['status']=='adapter_error':
                failure=state['failure']
                result['status']=failure if failure in ('rate_limited','network_error') else 'requires_manual_review'
        timings['end_to_end_ms']=(time.perf_counter()-begin)*1000
        result.update(attempts=policy.queries,captcha_requests=policy.generations,timings_ms=timings,
                      stop_reason=state['failure'] or ('unclassified_official_response_or_dom' if result['status']=='requires_manual_review' else None),
                      driver_live_validated=False)
        return result
