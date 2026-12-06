"""Review-only synthetic probes. No network, browser runtime, model, or real data."""
import datetime as dt
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(PROJECT/'scripts'), str(PROJECT/'tests')]
import collect_overnight as night
import collect_real_blind_test as core
from test_collect_real_blind_test import fixture, uri
from test_collect_overnight import Clock, Browser


class ReviewProbes(unittest.TestCase):
    def live(self, root):
        data = root/'live'
        data.mkdir()
        (data/'policy.json').write_text(json.dumps(dict(role='real_model_assisted_test', training_allowed=False)))
        (data/'manifest.json').write_text('[]\n')
        (data/'summary.json').write_bytes(b'{"exit_code":1,"old":true}\n')
        (data/'exit-code.txt').write_bytes(b'1\n')
        return data

    def test_deadline_cannot_elapse_during_fixture_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            deadline = clock.now()+dt.timedelta(seconds=10)
            adapter = night.NightGenerationAdapter(Path(tmp), 10, 60, 90, deadline, clock=clock.now, sleeper=clock.sleep)
            values = iter([fixture()['invoice']['InvCode'], fixture()['invoice']['InvNum']])
            def visible(selector):
                clock.sleep(6)
                return types.SimpleNamespace(input_value=lambda **kwargs:next(values))
            adapter.backend = types.SimpleNamespace(failure=None, _visible=visible)
            adapter.fixture = fixture()
            adapter.last_sent = time.monotonic()-301
            with self.assertRaises(core.CollectionStop):
                adapter.before_request(types.SimpleNamespace(url=core.OBSERVED_CAPTCHA_POST_URL))
            self.assertGreater(clock.now(), deadline)
            self.assertEqual(adapter.sent, 0)
            self.assertFalse(adapter.pending)

    def test_startup_failure_restores_live_terminal_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = self.live(root)
            config = root/'fixture.json'
            config.write_text(json.dumps(fixture()))
            with patch.object(Path, 'is_mount', return_value=True), patch.object(night, 'CollectionStore', side_effect=OSError('synthetic startup failure')):
                code = night.main(['--fixture-config',str(config),'--out',str(root/'raw'),'--annotation-data',str(data),'--until','2030-01-01T00:00:00Z','--collect'])
            self.assertEqual(code, 1)
            self.assertEqual((data/'summary.json').read_bytes(),b'{"exit_code":1,"old":true}\n')
            self.assertEqual((data/'exit-code.txt').read_bytes(),b'1\n')
            self.assertEqual((data/'provenance/collection-stops/raw/summary.json').read_bytes(),b'{"exit_code":1,"old":true}\n')

    def test_normal_archive_retains_exact_bytes_and_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self.live(Path(tmp))
            before = {name:(data/name).read_bytes() for name in ['summary.json','exit-code.txt','policy.json','manifest.json']}
            self.assertEqual(night.prepare_live(data,'run-1',99), 0)
            archive = data/'provenance/collection-stops/run-1'
            for name in ['summary.json','exit-code.txt']:
                self.assertEqual((archive/name).read_bytes(), before[name])
            self.assertEqual((archive/'policy-before.json').read_bytes(),before['policy.json'])
            self.assertEqual((data/'manifest.json').read_bytes(),before['manifest.json'])
            self.assertFalse(json.loads((data/'policy.json').read_text())['training_allowed'])

    def test_manual_interrupt_closes_browser_and_publishes_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = core.CollectionStore(Path(tmp)/'raw','synthetic')
            browser = Browser([uri(21)])
            clock = Clock()
            def stop(_): raise KeyboardInterrupt
            result = night.run_night(browser,store,fixture(),3,60,90,clock.now()+dt.timedelta(hours=1),clock=clock.now,sleeper=stop)
            self.assertEqual((result['exit_code'],result['stop_reason']),(130,'manual_interrupt'))
            self.assertTrue(browser.closed)
            self.assertEqual(browser.calls,0)
            self.assertEqual((store.out/'exit-code.txt').read_text(),'130\n')

    def test_one_request_cap_drains_pending_initial_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = core.CollectionStore(Path(tmp)/'raw','synthetic')
            browser = Browser([uri(21)])
            def open_initial(private):
                browser.opened = True
                browser.pair_reader.sent = 1
                browser.pair_reader.pending = True
            browser.open = open_initial
            def refresh_initial():
                browser.calls += 1
                browser.pair_reader.pending = False
                return uri(21), '请输入红色文字'
            browser.refresh = refresh_initial
            clock = Clock()
            result = night.run_night(browser,store,fixture(),1,60,90,clock.now()+dt.timedelta(hours=1),clock=clock.now,sleeper=clock.sleep)
            self.assertEqual((result['actual_count'],result['actual_generation_requests'],browser.calls),(1,1,1))
            self.assertEqual(result['stop_reason'],'request_budget_reached')

    def test_constructor_failure_after_live_lock_restores_terminal_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = self.live(root)
            config = root/'fixture.json'
            config.write_text(json.dumps(fixture()))
            with patch.object(Path, 'is_mount', return_value=True), patch.object(core, 'atomic_publish', side_effect=OSError('synthetic raw manifest write failure')):
                code = night.main(['--fixture-config',str(config),'--out',str(root/'raw'),'--annotation-data',str(data),'--until','2030-01-01T00:00:00Z','--collect'])
            self.assertEqual(code, 1)
            self.assertEqual((data/'summary.json').read_bytes(),b'{"exit_code":1,"old":true}\n')
            self.assertEqual((data/'exit-code.txt').read_bytes(),b'1\n')


if __name__=='__main__': unittest.main(verbosity=2)
