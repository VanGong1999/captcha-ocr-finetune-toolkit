import base64
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import invoice_verifier as v

# Entirely fictitious input; never derived from user invoices.
INVOICE={'InvCode':'000000000000','InvNum':'00000000','InvDate':'20260101','InvCheckCode':'000000'}

class FakeRuntime:
    device='cpu'
    cold_start_ms=1.0
    identity={'pipeline_sha256':'fictional-test-digest','torch_version':'fictional'}
    def predict_bytes(self,raw,prompt):
        return {'status':'suggested','answer':'虚构','target_mode':'all',
                'timings_ms':{'preprocess':1.,'inference':2.,'postprocess':1.,'total':4.}}
    def predict_batch(self,items):
        return [self.predict_bytes(*item) for item in items]

class InvoiceFieldContractTests(unittest.TestCase):
    def test_twenty_digit_number_rejects_nonempty_code_without_echoing_fields(self):
        number='1'*20
        for code in ['2'*10,'3'*12]:
            with self.subTest(code_length=len(code)):
                with self.assertRaises(ValueError) as error:v.validate_invoice(dict(INVOICE,InvNum=number,InvCode=code))
                self.assertNotIn(number,str(error.exception));self.assertNotIn(code,str(error.exception))

    def test_supported_number_code_pairs_remain_accepted(self):
        for number,code in [('1'*8,'2'*10),('1'*8,'3'*12),('1'*20,'')]:
            with self.subTest(number_length=len(number),code_length=len(code)):
                value=dict(INVOICE,InvNum=number,InvCode=code)
                self.assertEqual(v.validate_invoice(value),value)

    def test_eight_digit_number_still_requires_code(self):
        with self.assertRaises(ValueError):v.validate_invoice(dict(INVOICE,InvCode=''))

class Driver:
    def __init__(self):self.calls=0
    def verify(self,invoice,runtime):
        self.calls+=1
        return {'status':'rate_limited','authenticity':None,'official_result':True}

class VerifierTests(unittest.TestCase):
    def test_dry_run_redacts_input_and_does_not_run_driver(self):
        driver=Driver()
        result=v.verify_invoice(INVOICE,driver=driver)
        self.assertEqual(result['status'],'dry_run')
        self.assertIsNone(result['authenticity'])
        self.assertEqual(driver.calls,0)
        serialized=json.dumps(result)
        for value in INVOICE.values():self.assertNotIn(value,serialized)

    def test_explicit_submit_refuses_unreviewed_adapter(self):
        result=v.verify_invoice(INVOICE,submit=True,runtime=FakeRuntime())
        self.assertEqual(result['status'],'official_adapter_unavailable')
        self.assertFalse(result['official_result'])
        self.assertIsNone(result['authenticity'])

    def test_rejects_bad_date_without_echoing_private_value(self):
        bad=dict(INVOICE,InvDate='20999999')
        with self.assertRaises(ValueError) as caught:v.validate_invoice(bad)
        self.assertNotIn('20999999',str(caught.exception))

    def test_model_suggestion_is_not_authenticity(self):
        result=v.captcha_result(FakeRuntime(),b'fictional','请输入验证码文字')
        self.assertEqual(result['captcha']['answer'],'虚构')
        self.assertIsNone(result['authenticity'])
        self.assertFalse(result['official_result'])

    def test_batch_stops_on_rate_limit_and_does_not_retry(self):
        driver=Driver();sleeps=[]
        result=v.verify_batch([INVOICE]*3,submit=True,runtime=FakeRuntime(),driver=driver,
                              interval=75,sleeper=sleeps.append)
        self.assertEqual(driver.calls,1)
        self.assertEqual(result['processed'],1)
        self.assertEqual(result['stopped_reason'],'rate_limited')
        self.assertEqual(sleeps,[])

    def test_submit_batch_refuses_fast_interval(self):
        for interval in (.1,5,59.99):
            with self.assertRaises(ValueError):v.verify_batch([INVOICE],submit=True,interval=interval)

    def test_real_batch_defaults_to_75_seconds_between_finished_attempts(self):
        class SuccessfulDriver:
            def verify(self,invoice,runtime):return {'status':'official_response_received','authenticity':None,'official_result':True}
        sleeps=[]
        result=v.verify_batch([INVOICE]*2,submit=True,runtime=FakeRuntime(),driver=SuccessfulDriver(),sleeper=sleeps.append)
        self.assertEqual(result['processed'],2)
        self.assertEqual(sleeps,[75])
        parsed=v.build_parser().parse_args(['batch','--csv','fictional.csv'])
        self.assertEqual(parsed.interval,75)

    def test_dry_run_batch_has_no_website_wait(self):
        sleeps=[]
        result=v.verify_batch([INVOICE]*2,interval=0,sleeper=sleeps.append)
        self.assertEqual(result['processed'],2)
        self.assertEqual(sleeps,[])

    def test_benchmark_reports_separate_phases_device_and_batch(self):
        report=v.benchmark(FakeRuntime(),[(b'fake','请输入验证码文字')]*3,
                           repeats=2,warmup=1,batch_size=2,source='synthetic')
        self.assertEqual(report['source'],'synthetic')
        self.assertEqual(report['samples'],6)
        self.assertEqual(report['batch_size'],2)
        self.assertEqual(report['device'],'cpu')
        self.assertEqual(report['cold_start_ms'],1.0)
        self.assertEqual(report['runtime_identity']['pipeline_sha256'],'fictional-test-digest')
        self.assertEqual(report['phase_ms_per_image']['inference']['p50'],2.)
        self.assertIn('p95',report['phase_ms_per_image']['total'])
        self.assertGreater(report['throughput_images_per_second'],0)
        self.assertFalse(report['official_end_to_end_measured'])

    def test_benchmark_requires_explicit_synthetic_or_val(self):
        with self.assertRaises(ValueError):v.benchmark(FakeRuntime(),[(b'x','x')],source='test')

    def test_api_defaults_to_loopback_and_redacts_invoice(self):
        server=v.make_server('127.0.0.1',0,FakeRuntime())
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            url=f'http://127.0.0.1:{server.server_port}/v1/invoice'
            data=json.dumps({'invoice':INVOICE}).encode()
            with urllib.request.urlopen(urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})) as reply:
                result=json.load(reply)
            self.assertEqual(result['status'],'dry_run')
            for value in INVOICE.values():self.assertNotIn(value,json.dumps(result))
        finally:server.shutdown();server.server_close();thread.join()

    def test_http_invoice_endpoint_rejects_submit_instead_of_starting_website(self):
        with self.assertRaises(ValueError):
            v.dispatch_api('/v1/invoice',{'invoice':INVOICE,'submit':True},FakeRuntime())

    def test_api_rejects_non_loopback(self):
        with self.assertRaises(ValueError):v.make_server('0.0.0.0',0,FakeRuntime())

    def test_api_captcha_uses_bytes_and_does_not_accept_arbitrary_paths(self):
        result=v.dispatch_api('/v1/captcha',{'image_base64':base64.b64encode(b'fake').decode(),
                                          'prompt':'请输入验证码文字'},FakeRuntime())
        self.assertEqual(result['captcha']['answer'],'虚构')
        with self.assertRaises(ValueError):v.dispatch_api('/v1/captcha',{'image_path':'/etc/passwd'},FakeRuntime())

    def test_private_json_accepts_existing_fixture_without_exposing_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'private.json'
            path.write_text(json.dumps({'schema':'real-blind-capture-fixture-v1','alias':'private-alias','invoice':INVOICE}))
            self.assertEqual(v.read_invoice(path),INVOICE)
            self.assertNotIn('private-alias',json.dumps(v.verify_invoice(v.read_invoice(path))))

    def test_csv_preserves_leading_zeros_and_never_exports_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'private.csv'
            path.write_text(','.join(INVOICE)+'\n'+','.join(INVOICE.values())+'\n')
            rows=v.read_invoice_csv(path)
            self.assertEqual(rows,[INVOICE])
            result=v.verify_batch(rows)
            self.assertEqual(result['results'][0]['row'],1)
            self.assertNotIn('InvNum',json.dumps(result))

if __name__=='__main__':unittest.main()
