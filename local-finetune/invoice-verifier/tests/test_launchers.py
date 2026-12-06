"""Execute the Unix launcher with local fake interpreters, never a model/browser."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

RUN_SH=Path(__file__).resolve().parents[1]/'run.sh'

class UnixLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.base=Path(self.temporary.name).resolve();self.repository=self.base/'repository with spaces'
        self.tool=self.repository/'local-finetune/invoice-verifier';self.tool.mkdir(parents=True)
        self.launcher=self.tool/'run.sh';shutil.copyfile(RUN_SH,self.launcher);self.launcher.chmod(0o755)
        (self.tool/'launcher.py').write_text("raise AssertionError('fake interpreter must not execute the model launcher')\n")
        self.capture=self.base/'captured arguments.bin';self.other=self.base/'unrelated Finder working directory';self.other.mkdir()
        self.path_bin=self.base/'fake system bin';self.path_bin.mkdir();self.fake(self.path_bin/'python3','system')
        self.env=dict(os.environ,PATH=str(self.path_bin)+os.pathsep+os.defpath,LAUNCHER_TEST_CAPTURE=str(self.capture))
        self.env.pop('INVOICE_VERIFIER_PYTHON',None)
        self.arguments=['--model','model directory with spaces','--note','literal;$(not executed)', 'quote"value','', '--', '--extra-flag']

    def fake(self,path,label):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('#!/bin/sh\nprintf \'%s\\0\' '+repr(label)+' "$0" "$@" > "$LAUNCHER_TEST_CAPTURE"\n')
        path.chmod(0o755);return path

    def execute(self,expected):
        completed=subprocess.run([str(self.launcher),*self.arguments],cwd=self.other,env=self.env,capture_output=True,text=True)
        self.assertEqual(completed.returncode,0,completed.stderr)
        values=self.capture.read_bytes().split(b'\0')[:-1];values=[value.decode() for value in values]
        self.assertEqual(values[0],expected)
        self.assertEqual(values[2:],[str(self.tool/'launcher.py'),*self.arguments])
        return Path(values[1]).resolve()

    def legacy(self):return self.fake(self.repository/'local-finetune/.venv-mps-full-data/bin/python','legacy')
    def root_venv(self):return self.fake(self.repository/'.venv/bin/python','root-venv')
    def root_mps(self):return self.fake(self.repository/'.venv-mps/bin/python','root-mps')

    def test_explicit_override_wins_and_preserves_spaced_path_and_arguments(self):
        self.legacy();self.root_venv();self.root_mps()
        override=self.fake(self.base/'explicit interpreter directory'/'python with spaces','override')
        self.env['INVOICE_VERIFIER_PYTHON']=str(override)
        self.assertEqual(self.execute('override'),override)

    def test_legacy_environment_stays_ahead_of_both_repository_environments(self):
        legacy=self.legacy();self.root_venv();self.root_mps()
        self.assertEqual(self.execute('legacy'),legacy)

    def test_repository_root_venv_is_discovered_before_root_mps_environment(self):
        root=self.root_venv();self.root_mps()
        self.assertEqual(self.execute('root-venv'),root)

    def test_repository_root_mps_environment_is_discovered_without_activation(self):
        root=self.root_mps()
        self.assertEqual(self.execute('root-mps'),root)

    def test_system_python3_fallback_is_preserved(self):
        self.assertEqual(self.execute('system'),self.path_bin/'python3')

if __name__=='__main__':unittest.main()
