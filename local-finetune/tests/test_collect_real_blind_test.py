"""Offline collector contract tests; browser/network never initialized."""
import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import quote
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


def fixture():
    return dict(schema='real-blind-capture-fixture-v1',alias='csv-row10-invoice-tail9605',
                invoice=dict(InvCode='123456789012',InvNum='12349605',InvDate='20260102',InvCheckCode='987654'))


def png(value=20,size=(120,50)):
    stream=io.BytesIO();Image.new('RGB',size,(value,40,60)).save(stream,format='PNG');return stream.getvalue()


def uri(value=20):
    return 'data:image/png;base64,'+quote(base64.b64encode(png(value)).decode(),safe='')


class Backend:
    def __init__(self,values):self.values=iter(values);self.closed=False
    def open(self,private):pass
    def refresh(self):
        item=next(self.values)
        if isinstance(item,Exception):raise item
        return item,'请输入红色文字'
    def close(self):self.closed=True


class CollectorTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('collect_real_blind_test'),'Offline collector missing')
        return __import__('collect_real_blind_test')

    def test_real_percent_encoded_png_and_strict_geometry(self):
        api=self.api();self.assertEqual(api.decode_png(uri()),png())
        bad=['data:image/jpeg;base64,AAAA','data:image/png;base64,@@@@',
             'data:image/png;base64,'+base64.b64encode(b'not png').decode(),
             'data:image/png;base64,'+base64.b64encode(png(size=(121,50))).decode()]
        for value in bad:
            with self.subTest(value=value[:25]),self.assertRaises(ValueError):api.decode_png(value)

    def test_only_one_private_fixture_and_sanitized_offline_plan(self):
        api=self.api();valid=api.validate_fixture(fixture());plan=api.action_plan(valid,500,5,10)
        text=json.dumps(plan);self.assertIn('tail9605',text)
        for value in fixture()['invoice'].values():self.assertNotIn(value,text)
        self.assertFalse(plan['browser_started']);self.assertFalse(plan['invoice_query_allowed'])
        for bad in ([fixture()],dict(fixture(),extra='unexpected'),dict(fixture(),invoice=[fixture()['invoice']])):
            with self.assertRaises(ValueError):api.validate_fixture(bad)
        for options in ((501,5,10),(0,5,10),(True,5,10),(1,4.99,10),(1,10,5),(1,5,float('nan'))):
            with self.subTest(options=options),self.assertRaises(ValueError):api.action_plan(valid,*options)

    def test_unknown_prompt_writes_nothing_and_existing_images_never_overwrite(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'raw';store=api.CollectionStore(out,'tail9605')
            with self.assertRaises(ValueError):store.save(uri(),'未知题目')
            self.assertEqual(list(out.glob('*.png')),[])
            self.assertTrue(store.save(uri(),'请输入验证码文字'))
            ident=hashlib.sha256(png()).hexdigest();before=(out/(ident+'.png')).read_bytes()
            self.assertFalse(store.save(uri(),'请输入验证码文字'))
            self.assertEqual(before,(out/(ident+'.png')).read_bytes())
            side=json.loads((out/(ident+'.json')).read_text());self.assertEqual(side['target_mode'],'all')
            self.assertEqual(side['source_prompt'],'请输入验证码文字');self.assertIn('captured_utc',side)
            self.assertNotIn('invoice',side)
            with self.assertRaises(FileExistsError):api.CollectionStore(out,'tail9605')

    def test_unique_count_duplicate_and_finite_cap(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            backend=Backend([uri(),uri(),uri(21)]);waits=[]
            result=api.run_capture(backend,api.CollectionStore(Path(tmp)/'raw','tail9605'),fixture(),2,5,5,sleeper=waits.append)
            self.assertEqual((result['actual_count'],result['attempts'],result['duplicates'],result['exit_code']),(2,3,1,0))
            self.assertTrue(backend.closed);self.assertTrue(all(x>=5 for x in waits))
            manifest_path=Path(tmp)/'raw/manifest.json'
            self.assertTrue(manifest_path.is_file(),'Annotation-compatible manifest missing')
            manifest=json.loads(manifest_path.read_text())
            self.assertEqual(len(manifest),2)
            allowed={'id','image','split','source_prompt','requested_modes','captured_at','source_url'}
            for row in manifest:
                self.assertEqual(set(row),allowed)
                self.assertEqual(row['split'],'test')
                self.assertEqual(row['requested_modes'],['red'])
            backend=Backend([uri()]*23)
            result=api.run_capture(backend,api.CollectionStore(Path(tmp)/'cap','tail9605'),fixture(),2,5,5,sleeper=lambda _:None)
            self.assertEqual((result['actual_count'],result['attempts'],result['exit_code']),(1,22,1))

    def test_error_stops_once_preserves_completed_images_and_hides_private_exception(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            backend=Backend([uri(),RuntimeError('private 123456789012 987654'),uri(21)])
            out=Path(tmp)/'raw'
            result=api.run_capture(backend,api.CollectionStore(out,'tail9605'),fixture(),3,5,5,sleeper=lambda _:None)
            self.assertEqual((result['actual_count'],result['attempts'],result['exit_code']),(1,2,1))
            self.assertEqual(len(list(out.glob('*.png'))),1);self.assertTrue(backend.closed)
            self.assertNotIn('123456789012',(out/'summary.json').read_text())
            self.assertNotIn('987654',(out/'summary.json').read_text())
            self.assertEqual((out/'exit-code.txt').read_text(),'1\n')

    def test_unknown_prompt_and_restrictions_stop_without_retry(self):
        api=self.api()
        for text in ('请求过于频繁，请稍后再试','访问受限','安全验证'):
            self.assertTrue(api.is_restriction(text))
        self.assertFalse(api.is_restriction('请输入红色文字'))
        with tempfile.TemporaryDirectory() as tmp:
            class Unknown(Backend):
                def refresh(self):return uri(),'未知验证码模式'
            result=api.run_capture(Unknown([]),api.CollectionStore(Path(tmp)/'raw','tail9605'),fixture(),3,5,5,sleeper=lambda _:None)
            self.assertEqual((result['attempts'],result['actual_count'],result['exit_code']),(1,0,1))

    def test_site_limit_stop_keeps_first_real_png_without_advancing_to_third(self):
        api=self.api()
        with tempfile.TemporaryDirectory() as tmp:
            backend=Backend([uri(),api.CollectionStop('website_restriction'),uri(21)])
            out=Path(tmp)/'raw'
            result=api.run_capture(backend,api.CollectionStore(out,'tail9605'),fixture(),3,5,5,sleeper=lambda _:None)
            self.assertEqual((result['attempts'],result['actual_count'],result['exit_code']),(2,1,1))
            self.assertEqual(result['stop_reason'],'website_restriction')
            self.assertEqual(len(list(out.glob('*.png'))),1)
            self.assertEqual(next(backend.values),uri(21))

    def test_origin_and_query_policy_fail_closed_without_blocking_captcha_get(self):
        api=self.api()
        self.assertTrue(api.request_allowed(api.SOURCE_URL,'GET'))
        self.assertTrue(api.request_allowed(api.SOURCE_URL+'yzmQuery','GET'))
        for url,method in (('http://inv-veri.chinatax.gov.cn/','GET'),('https://example.org/','GET'),
                           ('https://inv-veri.chinatax.gov.cn.evil.test/','GET'),
                           (api.SOURCE_URL+'WebQuery','GET'),(api.SOURCE_URL+'unknown','POST')):
            self.assertFalse(api.request_allowed(url,method))
        for path in ('/WebQuery','//WebQuery','/a/../WebQuery','/WebQuery;anything','/%252e%252e/WebQuery'):
            with self.subTest(path=path):self.assertFalse(api.request_allowed(api.SOURCE_URL.rstrip('/')+path,'GET'))

    def test_failure_latches_and_blocks_even_later_allowed_get(self):
        api=self.api();backend=api.BrowserBackend()
        self.assertTrue(hasattr(backend,'guard_request'),'Latching route guard missing')
        class Route:
            def __init__(self,url,method):
                self.request=type('Request',(),dict(url=url,method=method))();self.actions=[]
            def abort(self):self.actions.append('abort')
            def continue_(self):self.actions.append('continue')
        denied=Route(api.SOURCE_URL+'unknown','POST');later=Route(api.SOURCE_URL,'GET')
        backend.guard_request(denied);backend.guard_request(later)
        self.assertEqual(denied.actions,['abort']);self.assertEqual(later.actions,['abort'])

    def test_unverified_generation_pairing_stops_before_browser_and_never_returns_stale_prompt(self):
        api=self.api();backend=api.BrowserBackend()
        with self.assertRaisesRegex(api.CollectionStop,'generation_pair_unverified'):backend.open(fixture())
        self.assertIsNone(backend.manager);self.assertIsNone(backend.browser)
        with self.assertRaisesRegex(api.CollectionStop,'generation_pair_unverified'):backend.refresh()

    def test_only_observed_public_font_static_dependency_is_allowed_without_query_body(self):
        api=self.api();url='https://tdesign.gtimg.com/icon/0.2.0/fonts/index.js'
        import inspect
        self.assertIn('resource_type',inspect.signature(api.request_allowed).parameters,'Static-only dependency contract missing')
        for method in ('GET','HEAD'):
            self.assertTrue(api.request_allowed(url,method,resource_type='script',body=None))
        for changed,method,kind,body in ((url+'?invoice=12349605','GET','script',None),
                (url,'POST','script',None),(url,'GET','script','private'),
                (url.replace('index.js','other.js'),'GET','script',None),
                (url,'GET','fetch',None),('https://evil.test/index.js','GET','script',None)):
            with self.subTest(url=changed):
                self.assertFalse(api.request_allowed(changed,method,resource_type=kind,body=body))

    def test_rejected_request_metadata_has_no_query_body_or_full_numeric_path_values(self):
        api=self.api();self.assertTrue(hasattr(api,'safe_request_metadata'),'Sanitized route evidence missing')
        request=type('Request',(),dict(url='https://evil.test/api/12349605?token=secret',method='POST',resource_type='fetch',post_data='987654'))()
        meta=api.safe_request_metadata(request);text=json.dumps(meta)
        self.assertEqual(set(meta),{'scheme','host','port','path','method','resource_type'})
        self.assertEqual(meta['scheme'],'https');self.assertIsNone(meta['port'])
        for private in ('secret','token','12349605','987654','?'):self.assertNotIn(private,text)

    def test_only_observed_official_provincial_captcha_post_is_allowed_for_protocol_inspection(self):
        api=self.api();url='https://dppt.guangdong.chinatax.gov.cn:8443/fpcy/fpcyyzm/v1/getVerifyCode'
        self.assertTrue(api.request_allowed(url,'POST',resource_type='xhr',body='private-site-payload'))
        self.assertTrue(api.request_allowed(url+'?site-generation=opaque','POST',resource_type='xhr',body='private-site-payload'))
        for changed,method,kind in ((url,'GET','xhr'),
                (url+'/other','POST','xhr'),(url.replace('guangdong','other'),'POST','xhr'),
                (url,'POST','fetch'),(url.replace('https:','http:'),'POST','xhr'),
                (url.replace(':8443',':8444'),'POST','xhr'),(url.replace(':8443',''),'POST','xhr')):
            with self.subTest(url=changed):self.assertFalse(api.request_allowed(changed,method,resource_type=kind,body='private'))

    def test_plan_cli_never_imports_playwright_and_default_cannot_collect(self):
        self.api()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);private=root/'fixture.json';private.write_text(json.dumps(fixture()))
            out=root/'raw'
            args=[sys.executable,str(ROOT/'scripts/collect_real_blind_test.py'),'--fixture-config',str(private),'--out',str(out),'--count','2']
            no_action=subprocess.run(args,capture_output=True,text=True)
            self.assertNotEqual(no_action.returncode,0);self.assertFalse(out.exists())
            result=subprocess.run(args+['--plan-only'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);self.assertFalse(out.exists())
            plan=json.loads(result.stdout);self.assertFalse(plan['browser_started'])
            for value in fixture()['invoice'].values():self.assertNotIn(value,result.stdout+result.stderr)

    def test_real_collector_output_loads_annotation_server_with_empty_human_history(self):
        api=self.api()
        import annotate_assisted_test as blind
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();out=root/'raw'
            store=api.CollectionStore(out,'tail9605')
            result=api.run_capture(Backend([uri()]),store,fixture(),1,5,5,sleeper=lambda _:None)
            self.assertEqual(result['exit_code'],0)
            self.assertTrue((out/'policy.json').is_file(),'Real-blind annotation policy missing')
            self.assertTrue((out/'annotations.jsonl').is_file(),'Empty human history missing')
            self.assertEqual((out/'annotations.jsonl').read_bytes(),b'')
            rows,policy,_=blind.load_rows(out)
            self.assertEqual((len(rows),policy['role'],policy['training_allowed']),(1,'real_model_assisted_test',False))
            dictionary=root/'dict.txt';dictionary.write_text('A\n中\n')
            server=blind.create_server(out,dictionary,0)
            try:self.assertGreater(server.server_address[1],0)
            finally:server.server_close()
            (out/'annotations.jsonl').write_text('preserve append history')
            before=(out/'policy.json').read_bytes()
            with self.assertRaises(FileExistsError):api.CollectionStore(out,'tail9605')
            self.assertEqual((out/'annotations.jsonl').read_text(),'preserve append history')
            self.assertEqual((out/'policy.json').read_bytes(),before)


class VerifiedProtocolTests(unittest.TestCase):
    def test_same_response_image_and_all_four_color_codes(self):
        import collect_real_blind_test as api
        encoded=base64.b64encode(png()).decode()
        wrapped='\r\n'.join(encoded[i:i+64] for i in range(0,len(encoded),64))
        for code,mode in [('00','all'),('01','red'),('02','yellow'),('03','blue')]:
            source,prompt,proof=api.parse_generation_response(json.dumps(dict(key1=wrapped,key3=code,key0='opaque',key6='private-token')).encode())
            self.assertEqual(api.decode_png(source),png())
            self.assertEqual(api.parse_prompt(prompt),mode)
            self.assertEqual(proof['image_sha256'],hashlib.sha256(png()).hexdigest())
            self.assertNotIn('private-token',json.dumps(proof))
        for bad in (dict(key1=encoded,key3='04'),dict(key1=encoded),dict(key1='@@@@',key3='00'),dict(key1=base64.b64encode(png(size=(121,50))).decode(),key3='00')):
            with self.assertRaises(ValueError):api.parse_generation_response(json.dumps(bad).encode())

    def test_atomic_live_append_preserves_history_proposals_and_first_row(self):
        import collect_real_blind_test as api
        import annotate_assisted_test as assisted
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();live=root/'live';initial=api.CollectionStore(live,'tail9605')
            self.assertEqual(json.loads((live/'manifest.json').read_text()),[])
            initial.save(uri(19),'请输入验证码文字')
            first=json.loads((live/'manifest.json').read_text())[0]
            (live/'annotations.jsonl').write_text('human sentinel')
            (live/'proposals.jsonl').write_text('suggestion sentinel')
            raw=api.CollectionStore(root/'raw','tail9605',annotation_data=live)
            raw.save(uri(),'请输入红色文字',proof={'response_sha256':'abc'})
            rows=json.loads((live/'manifest.json').read_text())
            self.assertEqual(rows[0],first);self.assertEqual(len(rows),2)
            self.assertEqual((live/'annotations.jsonl').read_text(),'human sentinel')
            self.assertEqual((live/'proposals.jsonl').read_text(),'suggestion sentinel')
            self.assertEqual(len(assisted.load_rows(live)[0]),2)
            self.assertFalse(raw.save(uri(19),'请输入验证码文字'))
            raw.finish(dict(exit_code=0,actual_count=1))
            self.assertEqual((live/'exit-code.txt').read_text(),'0\n')
            self.assertEqual(json.loads((live/'summary.json').read_text())['actual_count'],1)

    def test_adapter_requires_dom_preflight_and_caps_real_requests(self):
        import collect_real_blind_test as api
        with tempfile.TemporaryDirectory() as tmp:
            class Locator:
                def __init__(self,value):self.value=value
                def input_value(self,timeout):return self.value
            class Backend:
                last_proof=None;failure=None
                def _visible(self,selector):return Locator(fixture()['invoice'][api.FIELDS[0 if 'fpdm' in selector else 1][0]])
            adapter=api.VerifiedGenerationAdapter(Path(tmp),1,5,5,sleeper=lambda _:None)
            adapter.backend=Backend();adapter.fixture=fixture()
            request=type('Request',(),dict(url=api.OBSERVED_CAPTCHA_POST_URL,method='POST',resource_type='xhr'))()
            adapter.before_request(request)
            self.assertEqual(adapter.sent,1)
            with self.assertRaises(api.CollectionStop):adapter.before_request(request)
            (Path(tmp)/'bad').mkdir()
            fresh=api.VerifiedGenerationAdapter(Path(tmp)/'bad',1,5,5,sleeper=lambda _:None)
            fresh.backend=Backend();fresh.backend._visible=lambda _:Locator('wrong')
            fresh.fixture=fixture()
            with self.assertRaises(api.CollectionStop):fresh.before_request(request)
            self.assertEqual(fresh.sent,0)

    def test_initial_generation_consumed_without_refresh_and_raw_response_private(self):
        import collect_real_blind_test as api
        with tempfile.TemporaryDirectory() as tmp:
            class Backend:
                failure=None;last_proof=None
                def _check(self):
                    if self.failure:raise api.CollectionStop(self.failure)
                def _visible(self,selector):raise AssertionError('Must not click for queued initial generation')
            adapter=api.VerifiedGenerationAdapter(Path(tmp),1,5,5,sleeper=lambda _:None)
            adapter.backend=Backend();adapter.pending=True;adapter.sent=1
            request=type('Request',(),dict(url=api.OBSERVED_CAPTCHA_POST_URL))()
            body=json.dumps(dict(key1=base64.b64encode(png()).decode(),key3='02',key6='private-token')).encode()
            response=type('Response',(),dict(request=request,status=200,body=lambda self:body))()
            adapter.on_response(response)
            source,prompt=adapter(object())
            self.assertEqual(api.decode_png(source),png());self.assertEqual(api.parse_prompt(prompt),'yellow')
            self.assertEqual(adapter.sent,1);self.assertFalse(adapter.pending)
            saved=Path(tmp)/'private/response-001.bin'
            self.assertEqual(saved.read_bytes(),body);self.assertEqual(saved.stat().st_mode&0o777,0o600)
            self.assertNotIn('private-token',json.dumps(adapter.backend.last_proof))
            with self.assertRaisesRegex(api.CollectionStop,'budget_exhausted'):adapter(object())

    def test_bad_generation_response_latches_failure_without_queue(self):
        import collect_real_blind_test as api
        with tempfile.TemporaryDirectory() as tmp:
            adapter=api.VerifiedGenerationAdapter(Path(tmp),1,5,5)
            adapter.backend=type('Backend',(),dict(failure=None))();adapter.pending=True;adapter.sent=1
            request=type('Request',(),dict(url=api.OBSERVED_CAPTCHA_POST_URL))()
            response=type('Response',(),dict(request=request,status=200,body=lambda _:b'{"key3":"04"}'))()
            adapter.on_response(response)
            self.assertEqual(adapter.backend.failure,'invalid_generation_response');self.assertEqual(adapter.queue,[])

    def test_explicit_frequency_message_is_latched_as_restriction_with_private_response_retained(self):
        import collect_real_blind_test as api
        with tempfile.TemporaryDirectory() as tmp:
            adapter=api.VerifiedGenerationAdapter(Path(tmp),2,5,5)
            adapter.backend=type('Backend',(),dict(failure=None))()
            adapter.pending=True;adapter.sent=1
            request=type('Request',(),dict(url=api.OBSERVED_CAPTCHA_POST_URL))()
            body=json.dumps(dict(key0='您的访问过于频繁，请稍后再试',key1='',key2='',
                key3='',key4='',key5='',key6='',requestId='private-request-sentinel')).encode()
            response=type('Response',(),dict(request=request,status=200,body=lambda self:body))()
            adapter.on_response(response)
            self.assertEqual(adapter.backend.failure,'website_restriction')
            self.assertEqual(adapter.queue,[])
            self.assertEqual(adapter.sent,1)
            saved=Path(tmp)/'private/response-001.bin'
            self.assertEqual(saved.read_bytes(),body)
            self.assertEqual(saved.stat().st_mode&0o777,0o600)

    def test_manifest_change_during_temp_fsync_is_not_overwritten(self):
        import collect_real_blind_test as api
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'manifest.json';target.write_bytes(b'[]')
            real_fsync=api.os.fsync
            def change(descriptor):
                target.write_bytes(b'[{"concurrent":true}]');real_fsync(descriptor)
            with patch.object(api.os,'fsync',side_effect=change):
                with self.assertRaises(ValueError):api.atomic_publish(target,b'[{"ours":true}]',expected=b'[]')
            self.assertEqual(target.read_bytes(),b'[{"concurrent":true}]')

    def test_live_prefix_plus_requested_generations_cannot_exceed_500(self):
        import collect_real_blind_test as api
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);live=root/'live';initial=api.CollectionStore(live,'tail9605')
            initial.save(uri(),'请输入验证码文字')
            store=api.CollectionStore(root/'raw','tail9605',annotation_data=live)
            class NoOpen(Backend):
                opened=False
                def open(self,fixture):self.opened=True
            backend=NoOpen([])
            result=api.run_capture(backend,store,fixture(),500,5,5,sleeper=lambda _:None)
            self.assertFalse(backend.opened);self.assertEqual(result['actual_count'],0)
            self.assertEqual(result['stop_reason'],'global_collection_budget_exceeded')

    def test_reentrant_route_during_dom_preflight_cannot_send_second_or_first(self):
        import collect_real_blind_test as api
        with tempfile.TemporaryDirectory() as tmp:
            adapter=api.VerifiedGenerationAdapter(Path(tmp),1,5,5,sleeper=lambda _:None)
            backend=api.BrowserBackend(adapter);adapter.backend=backend;adapter.fixture=fixture()
            class Route:
                def __init__(self):
                    self.actions=[];self.request=type('Request',(),dict(url=api.OBSERVED_CAPTCHA_POST_URL,method='POST',resource_type='xhr',post_data='opaque'))()
                def abort(self):self.actions.append('abort')
                def continue_(self):self.actions.append('continue')
            first,second=Route(),Route();called=[]
            class Locator:
                def __init__(self,selector):self.selector=selector
                def input_value(self,timeout):
                    if not called:
                        called.append(True);backend.guard_request(second)
                    key='InvCode' if 'fpdm' in self.selector else 'InvNum'
                    return fixture()['invoice'][key]
            backend._visible=Locator
            backend.guard_request(first)
            self.assertEqual(first.actions,['abort']);self.assertEqual(second.actions,['abort'])
            self.assertEqual(adapter.sent,0);self.assertIsNotNone(backend.failure)

    def test_live_manifest_external_change_refuses_publication(self):
        import collect_real_blind_test as api
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);live=root/'live';api.CollectionStore(live,'tail9605')
            store=api.CollectionStore(root/'raw','tail9605',annotation_data=live)
            (live/'manifest.json').write_text('[{"external": true}]')
            with self.assertRaises(ValueError):store.save(uri(),'请输入验证码文字')
            store.close()


if __name__=='__main__':unittest.main()
