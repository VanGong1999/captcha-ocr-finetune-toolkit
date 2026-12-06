import base64
import json
from pathlib import Path
import sys
import threading
import time
import unittest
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

if __name__=='__main__':unittest.main()
