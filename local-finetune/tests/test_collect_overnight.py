"""Offline night-loop tests: fake browser and synthetic images only."""
import datetime as dt
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import time
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from test_collect_real_blind_test import fixture,uri
import collect_real_blind_test as core

class Clock:
    def __init__(self):self.value=dt.datetime(2026,12,1,16,tzinfo=dt.timezone.utc);self.waits=[]
    def now(self):return self.value
    def sleep(self,seconds):self.waits.append(seconds);self.value+=dt.timedelta(seconds=seconds)

class Browser:
    def __init__(self,values):self.values=iter(values);self.opened=False;self.closed=False;self.calls=0;self.pair_reader=types.SimpleNamespace(sent=0,queue=[],pending=False,deadline_hit=False)
    def open(self,private):self.opened=True
    def refresh(self):
        self.calls+=1;self.pair_reader.sent+=1;v=next(self.values)
        if isinstance(v,Exception):raise v
        return v,'请输入红色文字'
    def close(self):self.closed=True

class NightTests(unittest.TestCase):
    def api(self):return importlib.import_module('collect_overnight')
    def run_fake(self,values,cap=3,seconds=3600):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        store=core.CollectionStore(Path(tmp.name)/'raw','tail9605');browser=Browser(values);clock=Clock()
        result=self.api().run_night(browser,store,fixture(),cap,60,90,clock.now()+dt.timedelta(seconds=seconds),clock=clock.now,sleeper=clock.sleep,uniform=lambda a,b:a)
        return result,browser,store,clock

    def test_normal_continues_until_explicit_request_cap(self):
        r,b,s,c=self.run_fake([uri(21),uri(22),uri(23)])
        self.assertEqual((r['actual_count'],r['actual_generation_requests'],b.calls),(3,3,3))
        self.assertEqual(r['stop_reason'],'request_budget_reached');self.assertEqual(r['exit_code'],0)
        self.assertTrue(b.closed);self.assertTrue(all(x>=60 for x in c.waits))
        self.assertEqual(len(json.loads((s.out/'manifest.json').read_text())),3)

    def test_restriction_stops_without_retry_and_retains_first_image(self):
        r,b,s,c=self.run_fake([uri(21),core.CollectionStop('website_restriction'),uri(22)])
        self.assertEqual((r['actual_count'],b.calls),(1,2));self.assertEqual(r['stop_reason'],'website_restriction')
        self.assertEqual(r['exit_code'],1);self.assertFalse(r['automatic_retries']);self.assertTrue(b.closed)
        self.assertEqual(len(list(s.out.glob('*.png'))),1)

    def test_terminal_progress_replaces_collecting_snapshot_and_matches_stop_summary(self):
        result,_,store,_=self.run_fake([uri(21),core.CollectionStop('website_restriction'),uri(22)])
        progress=json.loads((store.out/'progress.json').read_text())
        self.assertEqual(progress['phase'],'stopped')
        self.assertEqual(progress['stop_reason'],'website_restriction')
        self.assertEqual(progress['exit_code'],1)
        self.assertEqual((progress['new_images'],progress['total_images']),(1,1))
        self.assertEqual(progress['generation_requests'],2)
        self.assertEqual(progress['stop_reason'],result['stop_reason'])

    def test_deadline_prevents_next_request_and_initial_expiry_never_opens(self):
        r,b,_,_=self.run_fake([uri(21),uri(22)],cap=9,seconds=120)
        self.assertEqual((b.calls,r['actual_count'],r['stop_reason']),(1,1,'night_deadline'))
        r,b,_,_=self.run_fake([],seconds=0)
        self.assertFalse(b.opened);self.assertEqual(r['stop_reason'],'night_deadline')

    def test_unknown_prompt_or_browser_error_stops(self):
        r,b,_,_=self.run_fake([RuntimeError('private should never escape'),uri(22)])
        self.assertEqual(b.calls,1);self.assertEqual(r['stop_reason'],'browser_or_collection_error')
        self.assertNotIn('private',json.dumps(r))

    def test_extended_adapter_preserves_core_guards_and_slows_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();a=self.api().NightGenerationAdapter(Path(tmp),10000,60,90,clock.now()+dt.timedelta(hours=8),clock=clock.now,sleeper=clock.sleep)
            self.assertIsInstance(a,core.VerifiedGenerationAdapter)
            self.assertEqual((a.budget,a.night_minimum,a.night_maximum),(10000,60,90))
            self.assertIs(a.is_generation,core.VerifiedGenerationAdapter.is_generation)
            self.assertEqual(a.on_response.__func__,core.VerifiedGenerationAdapter.on_response)
            with self.assertRaises(core.CollectionStop):a.sleeper(8*3600+1)
            self.assertTrue(a.deadline_hit)

    def test_fast_unbounded_and_naive_options_refused(self):
        a=self.api();now=Clock().now()
        for cap,minimum,maximum,deadline in [(0,60,90,now),(10001,60,90,now),(True,60,90,now),(5,10,20,now),(5,60,float('nan'),now),(5,60,90,now.replace(tzinfo=None))]:
            with self.assertRaises(ValueError):a.validate_options(cap,minimum,maximum,deadline)

    def test_half_minute_loop_retains_image_and_stops_on_restriction(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=core.CollectionStore(Path(tmp)/'raw','tail9605')
            browser=Browser([uri(31),core.CollectionStop('website_restriction'),uri(32)])
            clock=Clock()
            try:
                result=self.api().run_night(browser,store,fixture(),3,30,30,
                    clock.now()+dt.timedelta(hours=1),clock=clock.now,
                    sleeper=clock.sleep,uniform=lambda a,b:a)
            except ValueError as exc:
                self.fail('Explicit30second collection must be supported: '+str(exc))
            self.assertEqual(clock.waits,[30,30])
            self.assertEqual((browser.calls,result['actual_count']),(2,1))
            self.assertEqual(result['stop_reason'],'website_restriction')
            self.assertFalse(result['automatic_retries'])
            self.assertFalse(result['automatic_restart'])
            self.assertEqual(len(list(store.out.glob('*.png'))),1)

    def test_half_minute_adapter_rejects_early_request_and_accepts_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock()
            try:
                adapter=self.api().NightGenerationAdapter(Path(tmp),10,30,30,
                    clock.now()+dt.timedelta(hours=1),clock=clock.now,sleeper=clock.sleep)
            except ValueError as exc:
                self.fail('Explicit30second adapter must be supported: '+str(exc))
            adapter.last_sent=100
            request=types.SimpleNamespace(url=core.OBSERVED_CAPTCHA_POST_URL)
            with patch('time.monotonic',return_value=129.9):
                with self.assertRaises(core.CollectionStop) as stopped:adapter.before_request(request)
            self.assertEqual(stopped.exception.code,'night_pacing_violation')
            self.assertEqual(adapter.sent,0)
            self.assertFalse(adapter.pending)
            self.assertEqual(clock.waits,[])
            values=iter([fixture()['invoice']['InvCode'],fixture()['invoice']['InvNum']])
            adapter.backend=types.SimpleNamespace(failure=None,
                _visible=lambda selector:types.SimpleNamespace(input_value=lambda **kwargs:next(values)))
            adapter.fixture=fixture()
            with patch('time.monotonic',return_value=130):adapter.before_request(request)
            self.assertEqual(adapter.sent,1)
            self.assertTrue(adapter.pending)
            self.assertEqual(clock.waits,[])

    def test_initial_network_request_is_not_held_for_the_long_night_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=Clock();a=self.api().NightGenerationAdapter(Path(tmp),100,60,90,c.now()+dt.timedelta(hours=8),clock=c.now,sleeper=c.sleep)
            values=iter([fixture()['invoice']['InvCode'],fixture()['invoice']['InvNum']])
            a.backend=types.SimpleNamespace(failure=None,_visible=lambda selector:types.SimpleNamespace(input_value=lambda **kwargs:next(values)))
            a.fixture=fixture();a.before_request(types.SimpleNamespace(url=core.OBSERVED_CAPTCHA_POST_URL))
            self.assertEqual(a.sent,1);self.assertLessEqual(sum(c.waits),10,'Do not hold an existing XHR across the20s website timeout')

    def test_unexpected_too_early_request_is_refused_without_route_sleep(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=Clock();a=self.api().NightGenerationAdapter(Path(tmp),100,60,90,c.now()+dt.timedelta(hours=8),clock=c.now,sleeper=c.sleep)
            a.last_sent=time.monotonic()-30
            with self.assertRaises(core.CollectionStop):a.before_request(types.SimpleNamespace(url=core.OBSERVED_CAPTCHA_POST_URL))
            self.assertEqual(c.waits,[]);self.assertEqual(a.sent,0)

    def test_deadline_hhmm_is_next_local_morning(self):
        a=self.api();now=dt.datetime(2026,12,1,16,tzinfo=dt.timezone.utc)
        self.assertEqual(a.parse_deadline('08:00',now),dt.datetime(2026,12,2,0,tzinfo=dt.timezone.utc))
        with self.assertRaises(ValueError):a.parse_deadline('bad',now)

    def test_no_deadline_is_allowed_for_continuous_collection(self):
        a=self.api();now=Clock().now()
        self.assertIsNone(a.parse_deadline(None,now))
        a.validate_options(10000,60,90,None)

    def test_no_deadline_continues_until_request_cap(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        store=core.CollectionStore(Path(tmp.name)/'raw','tail9605');browser=Browser([uri(21),uri(22),uri(23)]);clock=Clock()
        r=self.api().run_night(browser,store,fixture(),3,60,90,None,clock=clock.now,sleeper=clock.sleep,uniform=lambda a,b:a)
        b=browser
        self.assertEqual((r['actual_count'],b.calls,r['stop_reason']),(3,3,'request_budget_reached'))

    def test_deadline_crossing_fixture_preflight_never_releases_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();deadline=clock.now()+dt.timedelta(seconds=10)
            a=self.api().NightGenerationAdapter(Path(tmp),10,60,90,deadline,clock=clock.now,sleeper=clock.sleep)
            values=iter([fixture()['invoice']['InvCode'],fixture()['invoice']['InvNum']])
            def visible(selector):
                clock.sleep(6);return types.SimpleNamespace(input_value=lambda **kwargs:next(values))
            a.backend=types.SimpleNamespace(failure=None,_visible=visible);a.fixture=fixture();a.last_sent=time.monotonic()-301
            with self.assertRaises(core.CollectionStop):a.before_request(types.SimpleNamespace(url=core.OBSERVED_CAPTCHA_POST_URL))
            self.assertTrue(a.deadline_hit);self.assertEqual(a.sent,0);self.assertFalse(a.pending)

    def test_startup_failure_restores_prior_live_terminal_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'live';data.mkdir()
            (data/'policy.json').write_text(json.dumps(dict(role='real_model_assisted_test',training_allowed=False)))
            (data/'manifest.json').write_text('[]\n');(data/'annotations.jsonl').write_text('')
            before={'summary.json':b'{"exit_code":1,"old":true}\n','exit-code.txt':b'1\n'}
            for name,value in before.items():(data/name).write_bytes(value)
            config=root/'fixture.json';config.write_text(json.dumps(fixture()))
            with patch.object(Path,'is_mount',return_value=True),patch.object(core.CollectionStore,'__init__',side_effect=OSError('synthetic failed start')):
                code=self.api().main(['--fixture-config',str(config),'--out',str(root/'raw'),'--annotation-data',str(data),'--until','2030-01-01T00:00:00Z','--collect'])
            self.assertEqual(code,1)
            for name,value in before.items():self.assertEqual((data/name).read_bytes(),value)
            self.assertEqual((data/'annotations.jsonl').read_bytes(),b'')

    def test_constructor_failure_after_lock_releases_lock_before_rollback(self):
        api=self.api()  # Import before patching the core, retaining real night atomic I/O.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'live';data.mkdir()
            (data/'policy.json').write_text(json.dumps(dict(role='real_model_assisted_test',training_allowed=False)))
            (data/'manifest.json').write_text('[]\n');(data/'annotations.jsonl').write_text('')
            before={'summary.json':b'{"exit_code":1,"old":true}\n','exit-code.txt':b'1\n'}
            for name,value in before.items():(data/name).write_bytes(value)
            config=root/'fixture.json';config.write_text(json.dumps(fixture()))
            with patch.object(Path,'is_mount',return_value=True),patch.object(core,'atomic_publish',side_effect=OSError('synthetic post-lock store failure')):
                code=api.main(['--fixture-config',str(config),'--out',str(root/'raw'),'--annotation-data',str(data),'--until','2030-01-01T00:00:00Z','--collect'])
            self.assertEqual(code,1)
            for name,value in before.items():self.assertEqual((data/name).read_bytes(),value)

    def test_initial_pending_response_is_drained_at_single_request_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            b=Browser([])
            def opened(f):b.opened=True;b.pair_reader.sent=1;b.pair_reader.pending=True
            def refreshed():b.calls+=1;b.pair_reader.pending=False;return uri(21),'请输入红色文字'
            b.open=opened;b.refresh=refreshed;c=Clock();s=core.CollectionStore(Path(tmp)/'raw','tail9605')
            r=self.api().run_night(b,s,fixture(),1,60,90,c.now()+dt.timedelta(hours=1),clock=c.now,sleeper=c.sleep,uniform=lambda a,b:a)
            self.assertEqual((r['actual_count'],r['actual_generation_requests'],b.calls),(1,1,1))

    def test_failure_diagnostics_are_private_read_only_and_do_not_replace_stop_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            private=Path(tmp)/'raw/private';private.mkdir(parents=True,mode=0o700)
            class Body:
                def inner_text(self,**kwargs):return 'synthetic body only'
                def evaluate_all(self,code):return []
            class Page:
                def locator(self,selector):return Body()
                def content(self):return '<html>synthetic diagnostic</html>'
                def screenshot(self,**kwargs):Path(kwargs['path']).write_bytes(b'synthetic screenshot')
            b=types.SimpleNamespace(page=Page(),pair_reader=types.SimpleNamespace(private=private))
            self.api().save_failure_diagnostics(b,'required_dom_missing')
            self.assertEqual((private/'failure-body.txt').read_text(),'synthetic body only')
            self.assertEqual(json.loads((private/'failure-diagnostic.json').read_text())['stop_reason'],'required_dom_missing')
            for path in private.iterdir():self.assertEqual(path.stat().st_mode&0o777,0o600)

    def test_real_browser_open_forwards_headless_choice_without_other_launch_changes(self):
        launches=[]
        class Field:
            @property
            def first(self):return self
            def wait_for(self,**kwargs):pass
            def count(self):return 0
            def fill(self,value):pass
            def press(self,value):pass
        class Page:
            def on(self,*args):pass
            def goto(self,*args,**kwargs):pass
            def locator(self,*args):return Field()
        class Context:
            def route(self,*args):pass
            def new_page(self):return Page()
        class Chrome:
            def new_context(self,**kwargs):self.context_args=kwargs;return Context()
        def launch(**kwargs):launches.append(kwargs);return Chrome()
        manager=types.SimpleNamespace(chromium=types.SimpleNamespace(launch=launch))
        api=types.ModuleType('playwright.sync_api');api.sync_playwright=lambda:types.SimpleNamespace(start=lambda:manager)
        with patch.dict(sys.modules,{'playwright.sync_api':api}):
            for mode in [False,True]:
                b=core.BrowserBackend(lambda page:None,headless=mode)
                b._check=lambda:None;b._visible=lambda selector:Field()
                b.open(fixture())
                self.assertEqual(b.browser.context_args,{'service_workers':'block'})
        self.assertEqual(launches,[{'headless':False},{'headless':True}])

    def test_stop_is_latched_before_diagnostic_browser_reads(self):
        api=self.api();observed=[]
        with patch.object(api,'save_failure_diagnostics',side_effect=lambda backend,reason:observed.append(getattr(backend,'failure',None))):
            result,b,_,_=self.run_fake([core.CollectionStop('required_dom_missing')])
        self.assertEqual(result['stop_reason'],'required_dom_missing')
        self.assertEqual(observed,['required_dom_missing'])

if __name__=='__main__':unittest.main()
