import base64
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import official_driver as d

PROFILE={'schema':'reviewed-official-ui-profile-v1','reviewed':True,
 'captcha_url':'https://dppt.guangdong.chinatax.gov.cn:8443/fpcy/fpcyyzm/v1/getVerifyCode',
 'query_url':'https://dppt.guangdong.chinatax.gov.cn:8443/fpcy/fpcyConctroller/v1/queryFpcyxx'}

class OfficialTests(unittest.TestCase):
    def test_requires_explicit_reviewed_profile(self):
        with self.assertRaises(ValueError):d.validate_profile(dict(PROFILE,reviewed=False))
    def test_profile_rejects_wrong_scheme_host_and_query_string(self):
        for url in ('http://dppt.guangdong.chinatax.gov.cn/a','https://chinatax.gov.cn.evil.invalid/a',PROFILE['query_url']+'?token=secret'):
            with self.assertRaises(ValueError):d.validate_profile(dict(PROFILE,query_url=url))
    def test_known_captcha_error_is_not_invoice_authenticity(self):
        result=d.parse_official_result({'CyjgDm':'97','CyjgMsg':'验证码错误！'})
        self.assertEqual(result['status'],'captcha_error')
        self.assertIsNone(result['authenticity'])
        self.assertTrue(result['official_result'])
    def test_unknown_even_success_like_code_requires_manual_review(self):
        result=d.parse_official_result({'cyjgDm':'7','invoiceData':{'private':'not logged'}})
        self.assertEqual(result['status'],'requires_manual_review')
        self.assertIsNone(result['authenticity'])
        self.assertNotIn('private',json.dumps(result))
    def test_rate_limit_message_stops(self):
        self.assertEqual(d.parse_official_result({'cyjgDm':'x','cyjgMsg':'超过查验次数'})['status'],'rate_limited')
    def test_network_budget_allows_one_captcha_and_one_explicit_query(self):
        policy=d.RequestPolicy(PROFILE)
        self.assertTrue(policy.allow(PROFILE['captcha_url'],'POST'))
        self.assertFalse(policy.allow(PROFILE['captcha_url'],'POST'))
        self.assertFalse(policy.allow(PROFILE['query_url'],'POST'))
        policy.submitting=True
        self.assertTrue(policy.allow(PROFILE['query_url'],'POST'))
        self.assertFalse(policy.allow(PROFILE['query_url'],'POST'))
    def test_network_policy_blocks_other_posts_and_query_get(self):
        policy=d.RequestPolicy(PROFILE)
        self.assertFalse(policy.allow('https://inv-veri.chinatax.gov.cn/webquery','POST'))
        self.assertFalse(policy.allow(PROFILE['query_url'],'GET'))
        self.assertFalse(policy.allow('https://example.invalid/','GET'))
        self.assertTrue(policy.allow('https://inv-veri.chinatax.gov.cn/','GET'))
    def test_generation_parser_keeps_image_and_prompt_from_same_response(self):
        raw=b'\x89PNG\r\n\x1a\nfictional'
        image,prompt=d.parse_generation({'key1':base64.b64encode(raw).decode(),'key3':'01','token':'PRIVATE'})
        self.assertEqual(image,raw)
        self.assertEqual(prompt,'请输入验证码图片中红色文字')
        with self.assertRaises(ValueError):d.parse_generation({'key1':'x','key3':'88'})
    def test_fixture_alias_and_response_message_never_returned(self):
        result=d.parse_official_result({'cyjgDm':'unknown','cyjgMsg':'private invoice field 00000000'})
        self.assertNotIn('00000000',json.dumps(result))

class EndpointCompatibilityTests(unittest.TestCase):
    def test_strict_shared_matcher_accepts_only_optional_decimal_timestamp(self):
        for name in ['captcha_url','query_url']:
            for suffix in ['', '?t=1', '?t=1700000000001', '?t='+'9'*16]:
                self.assertEqual(d.match_endpoint(PROFILE,PROFILE[name]+suffix),name)
        default={key:(value.replace(':8443','') if key.endswith('_url') else value) for key,value in PROFILE.items()}
        self.assertEqual(d.match_endpoint(default,default['captcha_url'].replace('.gov.cn/','.gov.cn:443/')),'captcha_url')

    def test_bad_query_origin_path_or_credentials_never_match_or_consume_budget(self):
        base=PROFILE['captcha_url']
        bad=[base+suffix for suffix in ['?','?t=','?x=1','?t=1&t=2','?t=1&x=2','?%74=1','?t=%31','?t=+1','?t=1.0','?t=１２３','?t='+'1'*17,'?t=1;other=2','?t=1#','?t=1#fragment','?t=1%20']]
        bad += [base.replace('https:','http:'),base.replace(':8443',':443'),base.replace('dppt.guangdong','other'),base+'/',base.replace('getVerifyCode','%67etVerifyCode'),base.replace('https://','https://user@'),base.replace('https://','https://@'),base.replace('https://','https://\n'),base+'#']
        policy=d.RequestPolicy(PROFILE)
        for url in bad:
            with self.subTest(case=bad.index(url)):
                self.assertIsNone(d.match_endpoint(PROFILE,url));self.assertFalse(policy.allow(url,'POST'))
        self.assertEqual((policy.generations,policy.queries),(0,0))
        for suffix in ['?','?t=1']:
            with self.assertRaises(ValueError):d.validate_profile(dict(PROFILE,captcha_url=base+suffix))

    def test_timestamp_variations_do_not_reset_budget_and_stop_still_denies_all(self):
        policy=d.RequestPolicy(PROFILE)
        for endpoint in ['captcha_url','query_url']:
            if endpoint=='query_url':policy.submitting=True
            self.assertTrue(policy.allow(PROFILE[endpoint]+'?t=1','OPTIONS'))
            self.assertTrue(policy.allow(PROFILE[endpoint]+'?t=1','POST'))
            self.assertFalse(policy.allow(PROFILE[endpoint]+'?t=2','POST'))
        self.assertEqual((policy.generations,policy.queries),(1,1));policy.stop()
        for endpoint in ['captcha_url','query_url']:
            for method in ['GET','POST','OPTIONS']:
                self.assertFalse(policy.allow(PROFILE[endpoint]+'?t=3',method))
        self.assertEqual((policy.generations,policy.queries),(1,1))

class FakeClock:
    def __init__(self):self.now=0.;self.waits=[]
    def __call__(self):return self.now
    def sleep(self,seconds):self.waits.append(seconds);self.now+=seconds

class AttemptCoordinationTests(unittest.TestCase):
    def test_completed_attempts_have_default_75_second_spacing(self):
        clock=FakeClock();coordinator=d.WebsiteAttemptCoordinator(clock=clock,sleeper=clock.sleep)
        events=[]
        def action():
            events.append(('captcha',clock()))
            clock.now+=2
            events.append(('query',clock()))
            return {'status':'requires_manual_review','network_performed':True}
        coordinator.run(action);coordinator.run(action)
        self.assertEqual(events,[('captcha',0),('query',2),('captcha',77),('query',79)])
        self.assertEqual(sum(clock.waits),75)

    def test_spacing_below_60_seconds_is_rejected(self):
        for interval in (0,5,59.99):
            with self.assertRaises(ValueError):d.WebsiteAttemptCoordinator(interval=interval)

    def test_rate_limit_latches_before_another_queued_attempt(self):
        clock=FakeClock();coordinator=d.WebsiteAttemptCoordinator(clock=clock,sleeper=clock.sleep)
        calls=[]
        def restricted():
            calls.append(1);return {'status':'rate_limited','network_performed':True,'authenticity':None}
        coordinator.run(restricted);second=coordinator.run(restricted)
        self.assertEqual(calls,[1])
        self.assertEqual(second['status'],'rate_limited')
        self.assertFalse(second['network_performed'])
        self.assertEqual(clock.waits,[])

    def test_two_driver_instances_share_one_process_coordinator(self):
        first=d.ReviewedBrowserDriver(PROFILE);second=d.ReviewedBrowserDriver(PROFILE)
        self.assertIs(first.coordinator,second.coordinator)

    def test_concurrent_callers_never_overlap_network_attempts(self):
        clock=FakeClock();coordinator=d.WebsiteAttemptCoordinator(clock=clock,sleeper=clock.sleep)
        first_inside=threading.Event();release_first=threading.Event();second_called=threading.Event()
        events=[];errors=[]
        def first():
            events.append('first-start');first_inside.set()
            if not release_first.wait(2):raise AssertionError('test coordination timed out')
            events.append('first-end');return {'status':'finished','network_performed':True}
        def second():
            events.append('second-start');return {'status':'finished','network_performed':True}
        def invoke(action,entered=None):
            try:
                if entered:entered.set()
                coordinator.run(action)
            except BaseException as error:errors.append(error)
        a=threading.Thread(target=invoke,args=(first,));a.start()
        self.assertTrue(first_inside.wait(2))
        b=threading.Thread(target=invoke,args=(second,second_called));b.start()
        self.assertTrue(second_called.wait(2))
        self.assertEqual(events,['first-start'])
        release_first.set();a.join(2);b.join(2)
        self.assertFalse(a.is_alive());self.assertFalse(b.is_alive());self.assertEqual(errors,[])
        self.assertEqual(events,['first-start','first-end','second-start'])
        self.assertEqual(sum(clock.waits),75)

    def test_local_captcha_inference_does_not_wait_for_website_lock(self):
        import invoice_verifier as v
        coordinator=d.ReviewedBrowserDriver(PROFILE).coordinator
        class LocalRuntime:
            def predict_bytes(self,raw,prompt):return {'answer':'fictional','status':'suggested'}
        outputs=[]
        with coordinator.lock:
            worker=threading.Thread(target=lambda:outputs.append(v.captcha_result(LocalRuntime(),b'fictional','请输入验证码文字')))
            worker.start();worker.join(1)
            completed=not worker.is_alive()
        worker.join(1)
        self.assertTrue(completed,'Local inference incorrectly blocked on website serialization')
        self.assertEqual(outputs[0]['captcha']['answer'],'fictional')

    def test_missing_local_dependency_does_not_consume_website_cooldown(self):
        clock=FakeClock();coordinator=d.WebsiteAttemptCoordinator(clock=clock,sleeper=clock.sleep)
        action=lambda:{'status':'official_adapter_unavailable','network_performed':False}
        coordinator.run(action);coordinator.run(action)
        self.assertEqual(clock.waits,[])

# Offline event-loop fakes: never import/start the real Playwright/browser.
FAKE_INVOICE={'InvCode':'000000000000','InvNum':'00000000','InvDate':'20260101','InvCheckCode':'000000'}
FAKE_PNG=b'\x89PNG\r\n\x1a\nfictional-current'
OLD_PNG=b'\x89PNG\r\n\x1a\nfictional-old'
RED='请输入验证码图片中红色文字'
BLUE='请输入验证码图片中蓝色文字'

class OfflineRuntime:
    def __init__(self,page,none_mode=False):self.page=page;self.none_mode=none_mode;self.predictions=[]
    def parse_prompt(self,prompt):
        if self.none_mode:return None
        if prompt==RED:return 'red'
        if prompt==BLUE:return 'blue'
        raise ValueError('fictional unparseable prompt')
    def predict_bytes(self,raw,prompt):
        self.predictions.append((self.page.frame,raw,prompt))
        return {'status':'suggested','answer':'fictional'}

class OfflineRoute:
    def __init__(self,environment,url,method):
        self.environment=environment;self.request=SimpleNamespace(url=url,method=method);self.allowed=False;self.aborted=False
    def continue_(self):
        self.allowed=True
        if self.request.method=='POST' and self.request.url.split('?',1)[0]==PROFILE['captcha_url']:
            payload={'key1':base64.b64encode(FAKE_PNG).decode(),'key3':'01'}
            self.environment.page.emit('response',SimpleNamespace(request=self.request,status=200,json=lambda:payload))
        elif self.request.method=='POST' and self.request.url.split('?',1)[0]==PROFILE['query_url']:
            self.environment.page.emit('response',SimpleNamespace(request=self.request,status=200,json=lambda:{'CyjgDm':'97','CyjgMsg':'验证码错误！'}))
    def abort(self):
        self.aborted=True;self.environment.page.emit('requestfailed',self.request)
        if self.environment.closing:raise RuntimeError('fictional closing abort')

class OfflineLocator:
    def __init__(self,page,selector):self.page=page;self.selector=selector
    @property
    def first(self):return self
    def count(self):return 0 if self.selector=='.t-form-item__kpje label' else 1
    def nth(self,index):return self
    def is_visible(self):return self.page.frame>=self.page.ready_after if self.selector in (d.IMAGE,d.TIP) else True
    def wait_for(self,**kwargs):return None
    def fill(self,text):return None
    def press(self,key):return None
    def get_attribute(self,name,**kwargs):
        if self.page.mode=='late_match':self.page.clock.sleep(31)
        raw=OLD_PNG if self.page.mode=='wrong_image' or self.page.frame<self.page.ready_after else FAKE_PNG
        return 'data:image/png;base64,'+base64.b64encode(raw).decode()
    def inner_text(self,**kwargs):
        if self.selector==d.TIP:return BLUE if self.page.mode=='wrong_prompt' else ('unknown' if self.page.mode=='unknown_prompt' else RED)
        if self.selector=='form button[type="submit"]':return 'not-reviewed' if self.page.mode=='bad_submit' else '查验'
        return ''
    def all_text_contents(self):return []
    def click(self,**kwargs):
        self.page.environment.send(self.page.environment.endpoint_url(PROFILE['query_url']),'POST')

class OfflinePage:
    url=d.SOURCE
    def __init__(self,environment,clock,mode,ready_after):
        self.environment=environment;self.clock=clock;self.mode=mode;self.ready_after=ready_after;self.frame=0;self.events={}
    def on(self,name,callback):self.events[name]=callback
    def emit(self,name,value):
        if name in self.events:self.events[name](value)
    def locator(self,selector):return OfflineLocator(self,selector)
    def goto(self,*args,**kwargs):
        if self.mode=='early_restriction':
            request=SimpleNamespace(url=d.SOURCE,method='GET')
            self.emit('response',SimpleNamespace(request=request,status=429,json=lambda:{}))
            raise RuntimeError('fictional navigation failure after restriction')
        self.environment.send(self.environment.endpoint_url(PROFILE['captcha_url']),'POST')
    def wait_for_timeout(self,milliseconds):self.clock.sleep(milliseconds/1000);self.frame+=1

class OfflineBrowser:
    def __init__(self,environment):self.environment=environment
    def new_context(self,**kwargs):return self.environment
    def close(self):
        self.environment.closing=True
        for url in (PROFILE['captcha_url'],PROFILE['query_url']):
            try:self.environment.send(url,'POST')
            except RuntimeError:self.environment.close_callback_errors+=1

class OfflinePlaywright:
    def __init__(self,clock,mode='success',ready_after=3,timestamped=False):
        self.clock=clock;self.closing=False;self.routes=[];self.close_callback_errors=0;self.timestamped=timestamped
        self.page=OfflinePage(self,clock,mode,ready_after);self.browser=OfflineBrowser(self)
        self.chromium=SimpleNamespace(launch=lambda **kwargs:self.browser)
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def route(self,pattern,callback):self.guard=callback
    def new_page(self):return self.page
    def endpoint_url(self,url):return url+'?t=1700000000001' if self.timestamped else url
    def send(self,url,method):
        route=OfflineRoute(self,url,method);self.routes.append((self.closing,route));self.guard(route)

class TerminalAndRenderedChallengeTests(unittest.TestCase):
    def attempt(self,mode='success',ready_after=3,none_mode=False,timestamped=False):
        clock=FakeClock();environment=OfflinePlaywright(clock,mode,ready_after,timestamped);runtime=OfflineRuntime(environment.page,none_mode)
        package=ModuleType('playwright');module=ModuleType('playwright.sync_api');module.sync_playwright=lambda:environment
        package.sync_api=module;package.__path__=[]
        with patch.dict(sys.modules,{'playwright':package,'playwright.sync_api':module}),patch.object(d.time,'perf_counter',clock):
            result=d.ReviewedBrowserDriver(PROFILE)._verify(FAKE_INVOICE,runtime)
        return result,environment,runtime,clock

    def test_timestamped_requests_and_responses_flow_through_the_offline_driver(self):
        result,environment,runtime,clock=self.attempt(ready_after=0,timestamped=True)
        active=[route for closing,route in environment.routes if not closing]
        self.assertEqual(len(active),2);self.assertTrue(all(route.allowed and '?t=' in route.request.url for route in active))
        self.assertEqual(len(runtime.predictions),1);self.assertEqual(result['captcha_requests'],1);self.assertEqual(result['attempts'],1)
        self.assertEqual(result['status'],'captcha_error');self.assertIsNone(result['authenticity'])

    def test_policy_stop_is_idempotent_and_denies_every_request_without_budget_changes(self):
        policy=d.RequestPolicy(PROFILE);self.assertTrue(policy.stop());self.assertFalse(policy.stop())
        policy.submitting=True
        for url in [PROFILE['captcha_url'],PROFILE['query_url'],d.SOURCE,d.PUBLIC_FONT]:
            for method in ['POST','OPTIONS','GET','HEAD']:
                self.assertFalse(policy.allow(url,method))
        self.assertEqual((policy.generations,policy.queries),(0,0))

    def test_closing_queued_posts_cannot_spend_budget_or_replace_terminal_result(self):
        for mode,ready in [('early_restriction',3),('bad_submit',0),('success',0)]:
            with self.subTest(mode=mode):
                result,environment,runtime,clock=self.attempt(mode,ready)
                closing=[route for during_close,route in environment.routes if during_close]
                self.assertEqual(len(closing),2);self.assertTrue(all(route.aborted and not route.allowed for route in closing))
                self.assertEqual(environment.close_callback_errors,0)
                self.assertEqual(result['attempts'],1 if mode=='success' else 0)
                self.assertEqual(result['captcha_requests'],0 if mode=='early_restriction' else 1)
                self.assertNotEqual(result['stop_reason'],'network_error');self.assertNotEqual(result['stop_reason'],'unreviewed_or_excess_request')
                if mode=='early_restriction':self.assertEqual(result['status'],'rate_limited')
                if mode=='success':self.assertEqual(result['status'],'captcha_error');self.assertIsNone(result['authenticity'])

    def test_generation_before_vue_render_waits_for_matching_image_and_prompt(self):
        result,environment,runtime,clock=self.attempt(ready_after=3)
        self.assertEqual(len(runtime.predictions),1)
        self.assertGreaterEqual(runtime.predictions[0][0],3)
        self.assertEqual(runtime.predictions[0][1:],(FAKE_PNG,RED))
        self.assertEqual(result['attempts'],1);self.assertEqual(result['status'],'captcha_error')
        self.assertGreaterEqual(sum(clock.waits),.3)

    def test_never_matching_or_unparseable_dom_times_out_without_ocr_or_query(self):
        for mode in ['wrong_image','wrong_prompt','unknown_prompt']:
            with self.subTest(mode=mode):
                result,environment,runtime,clock=self.attempt(mode,0)
                self.assertEqual(runtime.predictions,[]);self.assertEqual(result['attempts'],0)
                self.assertEqual(result['status'],'requires_manual_review');self.assertIsNone(result['authenticity'])
                self.assertEqual(result['stop_reason'],'response_timeout');self.assertLess(clock.now,31)

    def test_render_match_after_deadline_cannot_reach_ocr_or_query(self):
        result,environment,runtime,clock=self.attempt('late_match',0)
        self.assertEqual(runtime.predictions,[]);self.assertEqual(result['attempts'],0)
        self.assertEqual(result['stop_reason'],'response_timeout')

    def test_none_prompt_parse_cannot_be_treated_as_a_matching_prompt(self):
        result,environment,runtime,clock=self.attempt(ready_after=0,none_mode=True)
        self.assertEqual(runtime.predictions,[]);self.assertEqual(result['attempts'],0)
        self.assertEqual(result['status'],'requires_manual_review');self.assertIsNone(result['authenticity'])

if __name__=='__main__':unittest.main()
