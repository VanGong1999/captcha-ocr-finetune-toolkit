"""Offline pacing integration: one real adapter and wholly synthetic browser/data."""
import base64
import datetime as dt
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(PROJECT/'scripts'), str(PROJECT/'tests')]
import collect_overnight as night
import collect_real_blind_test as core
from test_collect_real_blind_test import fixture, png
from test_collect_overnight import Clock


class PacingReview(unittest.TestCase):
    def test_real_adapter_with_shared_monotonic_waits_before_click(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            origin = clock.now()
            def monotonic(): return (clock.now()-origin).total_seconds()
            out = Path(tmp)/'raw'
            store = core.CollectionStore(out,'synthetic')
            adapter = night.NightGenerationAdapter(out,3,60,90,origin+dt.timedelta(hours=1),clock=clock.now,sleeper=clock.sleep)
            releases = []
            route_delays = []
            callbacks = {}
            class Backend:
                failure = None
                closed = False
                pair_reader = adapter
                page = types.SimpleNamespace(on=lambda name,callback:callbacks.setdefault(name,[]).append(callback))
                def _check(self):
                    if self.failure: raise core.CollectionStop(self.failure)
                def _visible(self,selector):
                    if selector == core.IMAGE_SELECTOR: return types.SimpleNamespace(click=lambda **kwargs:self.release())
                    key = 'InvCode' if selector == core.FIELDS[0][1] else 'InvNum'
                    return types.SimpleNamespace(input_value=lambda **kwargs:fixture()['invoice'][key])
                def release(self):
                    request = types.SimpleNamespace(url=core.OBSERVED_CAPTCHA_POST_URL)
                    started = monotonic()
                    adapter.before_request(request)
                    route_delays.append(monotonic()-started)
                    releases.append(monotonic())
                    raw = json.dumps(dict(key1=base64.b64encode(png(20+adapter.sent)).decode(),key3='01')).encode()
                    adapter.on_response(types.SimpleNamespace(request=request,status=200,body=lambda:raw))
                def open(self,private):
                    adapter.install(self,private)
                    self.release()
                def refresh(self): return adapter(self.page)
                def close(self): self.closed = True
            backend = Backend()
            with patch.object(core.time,'monotonic',side_effect=monotonic),patch.object(core.random,'uniform',side_effect=lambda low,high:low):
                result = night.run_night(backend,store,fixture(),3,60,90,origin+dt.timedelta(hours=1),clock=clock.now,sleeper=clock.sleep,uniform=lambda low,high:low)
            self.assertEqual(result['actual_count'],3)
            self.assertEqual(releases,[5,65,125])
            self.assertEqual(route_delays,[5,0,0])
            self.assertEqual(clock.waits,[5,60,60])
            self.assertTrue(backend.closed)

    def test_new_adapter_reentrant_route_aborts_both(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            adapter = night.NightGenerationAdapter(Path(tmp),10,60,90,clock.now()+dt.timedelta(hours=1),clock=clock.now,sleeper=clock.sleep)
            backend = core.BrowserBackend(adapter)
            adapter.backend = backend
            adapter.fixture = fixture()
            class Route:
                def __init__(self):
                    self.actions = []
                    self.request = types.SimpleNamespace(url=core.OBSERVED_CAPTCHA_POST_URL,method='POST',resource_type='xhr',post_data='opaque')
                def abort(self): self.actions.append('abort')
                def continue_(self): self.actions.append('continue')
            first,second = Route(),Route()
            called = []
            def visible(selector):
                def value(**kwargs):
                    if not called:
                        called.append(True)
                        backend.guard_request(second)
                    key = 'InvCode' if selector == core.FIELDS[0][1] else 'InvNum'
                    return fixture()['invoice'][key]
                return types.SimpleNamespace(input_value=value)
            backend._visible = visible
            backend.guard_request(first)
            self.assertEqual((first.actions,second.actions),(['abort'],['abort']))
            self.assertEqual(adapter.sent,0)
            self.assertEqual(backend.failure,'generation_preflight_failed')

    def test_failure_diagnostic_contains_no_query_body_or_failure_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            adapter = night.NightGenerationAdapter(Path(tmp),10,60,90,clock.now()+dt.timedelta(hours=1),clock=clock.now,sleeper=clock.sleep)
            callbacks = {}
            backend = types.SimpleNamespace(page=types.SimpleNamespace(on=lambda event,callback:callbacks.setdefault(event,[]).append(callback)))
            adapter.install(backend,fixture())
            request = types.SimpleNamespace(url='https://example.invalid/captcha?secret=DO_NOT_RETAIN',method='POST',resource_type='xhr',post_data='PRIVATE_BODY',failure='net::ERR_ABORTED PRIVATE_FAILURE_SUFFIX')
            callbacks['requestfailed'][0](request)
            raw = (adapter.private/'request-failures.jsonl').read_text()
            self.assertIn('net::ERR_ABORTED',raw)
            for private in ['DO_NOT_RETAIN','PRIVATE_BODY','PRIVATE_FAILURE_SUFFIX']:
                self.assertNotIn(private,raw)

    def test_diagnostics_after_dom_failure_cannot_release_new_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            out = Path(tmp)/'raw'
            store = core.CollectionStore(out,'synthetic')
            adapter = night.NightGenerationAdapter(out,3,60,90,clock.now()+dt.timedelta(hours=1),clock=clock.now,sleeper=clock.sleep)
            backend = core.BrowserBackend(adapter,headless=True)
            adapter.backend = backend
            adapter.fixture = fixture()
            adapter.last_sent = core.time.monotonic()-301
            class Route:
                actions = []
                request = types.SimpleNamespace(url=core.OBSERVED_CAPTCHA_POST_URL,method='POST',resource_type='xhr',post_data='synthetic')
                def abort(self): self.actions.append('abort')
                def continue_(self): self.actions.append('continue')
            route = Route()
            def visible(selector):
                key = 'InvCode' if selector == core.FIELDS[0][1] else 'InvNum'
                return types.SimpleNamespace(input_value=lambda **kwargs:fixture()['invoice'][key])
            backend._visible = visible
            def body(**kwargs):
                backend.guard_request(route)
                return 'synthetic body'
            class Page:
                def locator(self,selector):return types.SimpleNamespace(inner_text=body,evaluate_all=lambda _:[])
                def content(self):return '<html>synthetic</html>'
                def screenshot(self,**kwargs):Path(kwargs['path']).write_bytes(b'fake')
            backend.page = Page()
            backend.open = lambda _:None
            def failed_refresh():raise core.CollectionStop('required_dom_missing')
            backend.refresh = failed_refresh
            backend.close = lambda:None
            result = night.run_night(backend,store,fixture(),3,60,90,clock.now()+dt.timedelta(hours=1),clock=clock.now,sleeper=clock.sleep,uniform=lambda a,b:a)
            self.assertEqual(result['stop_reason'],'required_dom_missing')
            self.assertEqual(route.actions,['abort'])
            self.assertEqual(adapter.sent,0)


if __name__=='__main__': unittest.main(verbosity=2)
