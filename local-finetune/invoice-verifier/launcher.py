#!/usr/bin/env python3
"""One-click launcher. Reads only explicit local configuration; never installs."""
import json
import os
from pathlib import Path
import sys
from invoice_verifier import main


def launch():
    config_path=Path(os.environ.get('INVOICE_VERIFIER_CONFIG',Path(__file__).with_name('config.local.json')))
    try:
        config=json.loads(config_path.read_text()) if config_path.exists() else {}
        allowed={'model','pipeline_config','scripts','device','threads'}
        if not isinstance(config,dict) or set(config)-allowed:raise ValueError()
        options=[]
        for key in ('model','pipeline_config','scripts','device','threads'):
            value=os.environ.get('INVOICE_VERIFIER_'+key.upper(),config.get(key))
            if value is not None:options.extend(['--'+key.replace('_','-'),str(value)])
    except Exception:
        print('本机配置读取失败，请检查 config.local.json；不会打印配置内容。',file=sys.stderr);return 2
    return main(options+(sys.argv[1:] or ['serve']))

if __name__=='__main__':raise SystemExit(launch())
