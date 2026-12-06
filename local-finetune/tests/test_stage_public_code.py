"""Publication boundaries: stage source code only, never private data."""
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/stage_public_code.py'


def module():
    spec = importlib.util.spec_from_file_location('stage_public_code', SCRIPT)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


class CodePublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'workspace'
        self.root.mkdir()
        self.destination = Path(self.temp.name) / 'public'

    def put(self, path, text):
        path = self.root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_only_allowlisted_source_trees_and_extensions(self):
        self.put('local-finetune/scripts/a.py', 'VALUE = 1\n')
        self.put('local-finetune/tests/test_a.py', 'assert True\n')
        for path in ['local-finetune/data/secret.py',
                     'local-finetune/scripts/private.pdf',
                     'local-finetune/scripts/invoice.csv',
                     'local-finetune/scripts/weights.safetensors',
                     'local-finetune/scripts/.env',
                     'local-finetune/scripts/__pycache__/cached.py']:
            self.put(path, 'private\n')
        result = module().stage(self.root, self.destination)
        paths = {r['path'] for r in result['files']}
        self.assertEqual(paths, {'local-finetune/scripts/a.py', 'local-finetune/tests/test_a.py'})

    def test_includes_document_builders_without_generated_pdfs(self):
        builders = (
            '训练方案与资料/build_plan.py',
            'local-finetune/huggingface-documentation/build-public-documentation.py',
            'local-finetune/huggingface-documentation/full-data-20261201-working-v1/build-working-snapshot.py',
            'local-finetune/huggingface-documentation/datasets/build_cards.py',
        )
        for name in builders:
            self.put(name, 'VALUE = 1\n')
            self.put(str(Path(name).with_suffix('.pdf')), 'generated document')
        paths = {row['path'] for row in module().stage(self.root, self.destination)['files']}
        self.assertEqual(paths, set(builders))

    def test_reject_symlink_before_copy(self):
        source = self.put('private.py', 'secret\n')
        link = self.root / 'local-finetune/scripts/leak.py'
        link.parent.mkdir(parents=True)
        link.symlink_to(source)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            module().stage(self.root, self.destination)

    def test_reject_symlink_in_allowlist_ancestor_inside_workspace(self):
        private = self.root / 'private/scripts'
        private.mkdir(parents=True)
        (private / 'leak.py').write_text('VALUE = 1\n')
        (self.root / 'local-finetune').symlink_to(self.root / 'private', target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            module().stage(self.root, self.destination)
        self.assertFalse(self.destination.exists())

    def test_original_application_can_import_staged_src_and_requirements(self):
        base = 'captcha-workspace/ticket-captcha/'
        self.put(base + 'main.py', 'from src.app.predict import VALUE\nprint(VALUE)\n')
        self.put(base + 'src/__init__.py', 'from pathlib import Path\nassert (Path(__file__).resolve().parents[1] / "assets/vocabulary.txt").is_file()\n')
        self.put(base + 'src/app/__init__.py', '')
        self.put(base + 'src/app/predict.py', 'VALUE = 7\n')
        self.put(base + 'src/app/requirements.txt', 'numpy\n')
        self.put(base + 'assets/vocabulary.txt', 'A\nB\n')
        module().stage(self.root, self.destination)
        app = self.destination / base
        result = subprocess.run([sys.executable, '-B', str(app / 'main.py')],
                                text=True, capture_output=True, check=True)
        self.assertEqual(result.stdout.strip(), '7')
        self.assertEqual((app / 'src/app/requirements.txt').read_text(), 'numpy\n')

    def test_upstream_source_bootstrap_is_projected_without_raw_metadata(self):
        relative = 'local-finetune/reports/source-tree-complete.json'
        row = {'path': 'ppocr/example.py', 'type': 'blob', 'sha': 'a' * 40, 'url': 'not needed'}
        self.put(relative, json.dumps({'tree': [row], 'private_payload': 'do not publish'}))
        self.put('local-finetune/reports/other.json', '{"private":true}')
        module().stage(self.root, self.destination)
        public = json.loads((self.destination / relative).read_text())
        self.assertEqual(public, {'tree': [{key: row[key] for key in ('path', 'type', 'sha')}]})
        self.assertFalse((self.destination / 'local-finetune/reports/other.json').exists())

    def test_reject_actual_private_field_and_token_without_echoing_value(self):
        invoice = '123456789012349605'
        self.put('local-finetune/scripts/a.py', 'VALUE = ' + repr(invoice) + '\n')
        with self.assertRaises(ValueError) as error:
            module().stage(self.root, self.destination, private_values=[invoice])
        self.assertNotIn(invoice, str(error.exception))
        self.put('local-finetune/scripts/a.py', 'TOKEN = "hf_' + 'x' * 32 + '"\n')
        with self.assertRaisesRegex(ValueError, 'credential'):
            module().stage(self.root, self.destination)

    def test_reject_other_provider_tokens_and_missing_private_fixture_mapping(self):
        for prefix in ['github' + '_pat_', 'sk-' + 'proj-']:
            self.put('local-finetune/scripts/a.py', 'TOKEN = ' + repr(prefix + 'x' * 40) + '\n')
            with self.assertRaisesRegex(ValueError, 'credential'):
                module().stage(self.root, self.destination)
        path = self.put('private-fixture.json', '{}')
        with self.assertRaisesRegex(ValueError, 'invoice'):
            module().fixture_values([path])
        path.write_text(json.dumps({'invoice': {'InvDate': '20990102'}}))
        self.assertEqual(module().fixture_values([path]), {'20990102'})

    def test_personal_paths_are_replaced_in_public_copy_only(self):
        personal_prefix = '/' + 'Users' + '/' + 'sample' + '/'
        source = self.put('local-finetune/scripts/a.py', 'ROOT = "' + personal_prefix + 'Documents/project"\n')
        original = source.read_bytes()
        result = module().stage(self.root, self.destination)
        target = self.destination / 'local-finetune/scripts/a.py'
        self.assertNotIn(personal_prefix, target.read_text())
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(result['files'][0]['transformations'], ['personal-path-placeholder'])
        target.write_text('changed\n')
        self.assertEqual(source.read_bytes(), original)

    def test_machine_asset_prefix_is_generic_in_public_copy(self):
        prefix = '/' + 'Volumes' + '/' + 'TECLAST' + '/captcha-finetune-20261130'
        source = self.put('local-finetune/scripts/a.py', 'ASSETS = ' + repr(prefix + '/models') + '\n')
        before = source.read_bytes()
        module().stage(self.root, self.destination)
        public = (self.destination / 'local-finetune/scripts/a.py').read_text()
        self.assertNotIn(prefix, public)
        self.assertIn('/path/to/captcha-assets/models', public)
        self.assertEqual(source.read_bytes(), before)

    def test_syntax_error_and_existing_destination_fail_closed(self):
        self.put('local-finetune/scripts/a.py', 'bad python!\n')
        with self.assertRaisesRegex(ValueError, 'syntax'):
            module().stage(self.root, self.destination)
        self.assertFalse(self.destination.exists())
        self.put('local-finetune/scripts/a.py', 'VALUE = 1\n')
        self.destination.mkdir()
        with self.assertRaises(FileExistsError):
            module().stage(self.root, self.destination)


    def test_historical_report_python_is_archived_but_report_data_is_excluded(self):
        self.put('local-finetune/reports/history/working.py','VALUE = 1\n')
        self.put('local-finetune/reports/history/broken.py','old invalid syntax!\n')
        for path in ['local-finetune/reports/history/private/secret.py',
                     'local-finetune/reports/history/data/data.py','local-finetune/reports/history/models/model.py',
                     'local-finetune/reports/history/runs/run.py','local-finetune/reports/history/__pycache__/cache.py',
                     'local-finetune/reports/history/result.json','local-finetune/reports/history/test.log',
                     'local-finetune/reports/history/invoice.pdf','local-finetune/reports/history/image.png']:
            self.put(path,'private artifact')
        receipt=module().stage(self.root,self.destination)
        by_path={row['path']:row for row in receipt['files']}
        self.assertEqual(set(by_path),{'local-finetune/reports/history/working.py','local-finetune/reports/history/broken.py'})
        self.assertEqual(by_path['local-finetune/reports/history/working.py']['compile_status'],'passed')
        broken=by_path['local-finetune/reports/history/broken.py']
        self.assertEqual(broken['compile_status'],'historical-syntax-error');self.assertTrue(broken['reference_only'])
        self.assertEqual((self.destination/'local-finetune/reports/history/broken.py').read_text(),'old invalid syntax!\n')

    def test_report_source_symlink_is_rejected_before_any_copy(self):
        original=self.put('outside.py','VALUE = 1\n')
        link=self.root/'local-finetune/reports/history/leak.py';link.parent.mkdir(parents=True);link.symlink_to(original)
        with self.assertRaisesRegex(ValueError,'symlink'):module().stage(self.root,self.destination)
        self.assertFalse(self.destination.exists())

    def test_exact_docs_and_source_hash_manifest_are_projected_without_other_report_json(self):
        docs=['local-finetune/invoice-verifier/README.zh-CN.md','local-finetune/macos-acceleration/README.md',
              'local-finetune/macos-acceleration/RESULTS.md','local-finetune/macos-acceleration/NATIVE_LAYOUT_RESULTS.md']
        for name in docs:self.put(name,'public documentation\n')
        manifest='local-finetune/reports/new3291-20261206/macos-acceleration/implementation-manifest.json'
        self.put(manifest,json.dumps({'torch':'2.15.0','python':'3.12.13','source_sha256':{'kernel.py':'a'*64},'private_payload':'not public','status':'private status'}))
        self.put('local-finetune/reports/new3291-20261206/macos-acceleration/other.json','{}')
        receipt=module().stage(self.root,self.destination)
        self.assertEqual({row['path'] for row in receipt['files']},set(docs+[manifest]))
        public=json.loads((self.destination/manifest).read_text())
        self.assertEqual(public,{'schema':'public-source-hashes-v1','source_sha256':{'kernel.py':'a'*64},'torch':'2.15.0','python':'3.12.13'})

    def test_source_hash_projection_rejects_unsafe_names_and_non_digest_values(self):
        manifest='local-finetune/reports/new3291-20261206/macos-acceleration/implementation-manifest.json'
        for hashes in [{'../private.py':'a'*64},{'kernel.py':'not-a-hash'}]:
            self.put(manifest,json.dumps({'source_sha256':hashes}))
            with self.assertRaises(ValueError):module().stage(self.root,self.destination)
            self.assertFalse(self.destination.exists())

    def test_server_ips_and_ssh_hosts_are_rejected_without_echoing_values(self):
        ip='.'.join(['203','0','113','7']);ip6=':'.join(['2001','db8','','42'])
        for statement in ['SERVER_IP = '+repr(ip),'URL = '+repr('https://'+ip+':8443/path'),
                          'SSH = '+repr('ssh deploy@'+ip),'HOST = '+repr(ip6),
                          'URL = '+repr('https://['+ip6+']:8443/path'),
                          'COMMAND = '+repr('ssh deploy@'+'internal-prod'+'.invalid-host')]:
            self.put('local-finetune/scripts/server.py','# public header\n'+statement+'\n')
            with self.assertRaises(ValueError) as error:module().stage(self.root,self.destination)
            self.assertNotIn(ip,str(error.exception));self.assertNotIn(ip6,str(error.exception))
            self.assertIn(':2:',str(error.exception));self.assertFalse(self.destination.exists())

    def test_loopback_bind_and_package_versions_are_preserved(self):
        text='HOST = "127.0.0.1"\nBIND = "0.0.0.0"\nURL = "http://localhost:8765"\nOPENCV_VERSION = "4.10.0.84"\n'
        source=self.put('local-finetune/scripts/server.py',text)
        self.put('local-finetune/scripts/requirements.txt','opencv-python==4.10.0.84\n')
        module().stage(self.root,self.destination)
        self.assertEqual((self.destination/source.relative_to(self.root)).read_text(),text)

    def test_private_invoice_filenames_are_rejected_before_path_generalization(self):
        name='private-demo'+'-invoice.pdf'
        self.put('local-finetune/scripts/a.py','# header\nPDF = '+repr('/local/private/'+name)+'\n')
        with self.assertRaises(ValueError) as error:module().stage(self.root,self.destination,private_filenames=[name])
        self.assertNotIn(name,str(error.exception));self.assertIn(':2:',str(error.exception));self.assertFalse(self.destination.exists())

    def test_fixture_filename_extraction_keeps_values_separate_and_never_stages_fixtures(self):
        name='private-demo'+'-invoice.pdf'
        fixture=self.put('private/example.json',json.dumps({'invoice':{'InvDate':'20990102'},'source_pdf_path':'/local/private/'+name}))
        obj=module();self.assertIn(name,obj.fixture_filenames([fixture]))
        self.assertEqual(obj.fixture_values([fixture]),{'20990102'})


    def test_python_slice_and_hf_proof_field_names_are_not_hosts_or_secrets(self):
        name='hf_'+'reload_all_tensors_bitwise_equal'
        text='result = dict('+name+'=True)\nresult['+repr(name)+']\nimage = pixels[::2]\n'
        self.put('local-finetune/scripts/proof.py',text)
        module().stage(self.root,self.destination)
        self.assertEqual((self.destination/'local-finetune/scripts/proof.py').read_text(),text)

    def test_code_template_concatenation_is_not_a_literal_secret_but_real_assignment_is(self):
        self.put('local-finetune/scripts/template.py',"prefix = 'demo'\ncode = 'TOKEN = ' + repr(prefix + 'x' * 40)\n")
        module().stage(self.root,self.destination)
        secret='opaque-'+'z'*25
        other=self.root.parent/'other'
        self.put('local-finetune/scripts/template.py','API_KEY = '+repr(secret)+'\n')
        with self.assertRaises(ValueError) as error:module().stage(self.root,other)
        self.assertNotIn(secret,str(error.exception));self.assertFalse(other.exists())

    def test_ipv4_version_in_a_python_template_with_a_prior_url_is_not_an_address(self):
        text='text = '+repr('URL="http://localhost:1"\nOPENCV_VERSION="4.10.0.84"\n')+'\n'
        self.put('local-finetune/scripts/template.py',text)
        module().stage(self.root,self.destination)

    def test_precise_mps_lock_is_allowed_without_opening_arbitrary_text(self):
        self.put('local-finetune/requirements-mps.lock.txt','torch==2.15.0\n')
        self.put('local-finetune/arbitrary.txt','private')
        result=module().stage(self.root,self.destination)
        self.assertEqual([row['path'] for row in result['files']],['local-finetune/requirements-mps.lock.txt'])


    def test_metadata_keyword_does_not_exempt_a_secret_in_its_value(self):
        name='hf_'+'reload_all_tensors_bitwise_equal';secret='hf_'+'z'*32
        self.put('local-finetune/scripts/proof.py','proof = dict('+name+'='+repr(secret)+')\n')
        with self.assertRaises(ValueError) as error:module().stage(self.root,self.destination)
        self.assertNotIn(secret,str(error.exception));self.assertFalse(self.destination.exists())

    def test_generic_secret_json_value_is_rejected_without_provider_prefix(self):
        secret='opaque-'+'z'*25
        self.put('local-finetune/invoice-verifier/config.example.json',json.dumps({'api_key':secret}))
        with self.assertRaises(ValueError) as error:module().stage(self.root,self.destination)
        self.assertNotIn(secret,str(error.exception));self.assertFalse(self.destination.exists())


    def test_artificial_sentinel_policy_cannot_exempt_provider_tokens_or_private_values(self):
        obj=module();relative='local-finetune/tests/artificial.py';sentinel='opaque-'+'test'*8
        obj.APPROVED_TEST_SENTINELS={relative:{1:hashlib.sha256(sentinel.encode()).hexdigest()}}
        self.put(relative,'TOKEN = '+repr(sentinel)+'\n')
        obj.stage(self.root,self.destination)
        with self.assertRaises(ValueError):obj.stage(self.root,self.root.parent/'private-rejected',private_values=[sentinel])
        provider='hf_'+'z'*32
        obj.APPROVED_TEST_SENTINELS={relative:{1:hashlib.sha256(provider.encode()).hexdigest()}}
        self.put(relative,'TOKEN = '+repr(provider)+'\n')
        with self.assertRaises(ValueError):obj.stage(self.root,self.root.parent/'provider-rejected')

    def test_nested_python_slice_template_does_not_exempt_real_ipv6_in_that_template(self):
        address=':'.join(['2001','db8','','42'])
        text='template = '+repr('HOST="'+address+'"\nimage = pixels[::2]\n')+'\n'
        self.put('local-finetune/scripts/template.py',text)
        with self.assertRaises(ValueError) as error:module().stage(self.root,self.destination)
        self.assertNotIn(address,str(error.exception));self.assertFalse(self.destination.exists())


    def test_literal_ssh_host_setting_is_sensitive_without_a_command(self):
        host='internal-'+'production.local'
        self.put('local-finetune/scripts/server.py','SSH_HOST = '+repr(host)+'\n')
        with self.assertRaises(ValueError) as error:module().stage(self.root,self.destination)
        self.assertNotIn(host,str(error.exception));self.assertFalse(self.destination.exists())

    def test_scoped_ipv6_in_url_is_not_lost_at_zone_suffix(self):
        address='fe80'+'::'+'1%en0'
        self.put('local-finetune/scripts/server.py','URL = '+repr('http://['+address+']/')+'\n')
        with self.assertRaises(ValueError) as error:module().stage(self.root,self.destination)
        self.assertNotIn(address,str(error.exception));self.assertFalse(self.destination.exists())


    def test_exact_owned_nonpython_sources_are_included_without_generated_reports(self):
        paths=['local-finetune/开始夜间采集.command','local-finetune/start-labeling.command',
               'local-finetune/reports/collection-30-second-20261203-225549/before/开始夜间采集.command',
               'local-finetune/reports/collection-stall-diagnosis-20261204-002526/before/开始夜间采集.command',
               'local-finetune/reports/fixes/20261130-annotation/start-labeling.before.command',
               'local-finetune/reports/annotation-navigation-fix-20261201/before-annotation.html',
               'local-finetune/reports/tax-captcha-fix-20261201/before/scripts/annotation.html']
        for name in paths:self.put(name,'#!/bin/zsh\necho old\n' if name.endswith('.command') else '<script>const TOKEN=TOKEN;</script>')
        for name in ['local-finetune/reports/rendered/report.html','local-finetune/reports/tmp/view.html','local-finetune/reports/extracts/official.js']:
            self.put(name,'generated capture')
        result=module().stage(self.root,self.destination)
        self.assertEqual({row['path'] for row in result['files']},set(paths))
        for row in result['files']:
            if row['path'].startswith('local-finetune/reports/'):self.assertTrue(row['reference_only'])

    def test_precise_launchers_use_explicit_environment_templates_and_preserve_originals(self):
        name='private-demo'+'-fixture.json';relative='local-finetune/开始夜间采集.command'
        source=self.put(relative,'#!/bin/zsh\necho '+repr('/local/private/'+name)+'\n');before=source.read_bytes()
        result=module().stage(self.root,self.destination,private_filenames=[name])
        public=(self.destination/relative).read_text()
        for variable in ['OCR_PROJECT_ROOT','OCR_PYTHON','OCR_PRIVATE_FIXTURE','OCR_COLLECTION_OUT','OCR_ANNOTATION_DATA','OCR_COLLECTION_LOG']:self.assertIn(variable,public)
        self.assertNotIn(name,public);self.assertEqual(source.read_bytes(),before)
        self.assertIn('portable-launcher-template-explicit-env',result['files'][0]['transformations'])
        self.assertNotEqual(result['files'][0]['source_sha256'],result['files'][0]['sha256'])
        subprocess.run(['/bin/zsh','-n',str(self.destination/relative)],check=True,capture_output=True)

    def test_portable_launcher_conversion_still_rejects_provider_keys_and_real_fields(self):
        obj=module();relative='local-finetune/start-labeling.command';field='123456789'+'012345678'
        for value,protected in [('hf_'+'z'*32,()),(field,[field])]:
            self.put(relative,'#!/bin/zsh\necho '+repr(value)+'\n')
            with self.assertRaises(ValueError) as error:obj.stage(self.root,self.destination,private_values=protected)
            self.assertNotIn(value,str(error.exception));self.assertFalse(self.destination.exists())
        self.put('local-finetune/scripts/unapproved.command','echo "private-demo-fixture.json"\n')
        self.put(relative,'#!/bin/zsh\necho safe\n')
        with self.assertRaises(ValueError):obj.stage(self.root,self.destination,private_filenames=['private-demo-fixture.json'])


if __name__ == '__main__':
    unittest.main()
