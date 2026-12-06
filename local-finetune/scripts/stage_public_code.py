"""Stage a reviewable code-only snapshot; never upload or change source files.

Explicit source trees and file suffixes form the allowlist. Private invoice
fixtures may be supplied only to reject accidental embedded field values.
The fixtures themselves and arbitrary JSON/data/model/report files are excluded.
"""
import argparse
import ast
import hashlib
import json
import ipaddress
from urllib.parse import quote, urlsplit
from pathlib import Path
import re

TREES = (
    'local-finetune/scripts', 'local-finetune/tests',
    'local-finetune/invoice-verifier', 'local-finetune/macos-acceleration',
    'captcha-workspace/ticket-captcha/src',
    'captcha-workspace/ticket-captcha/tests',
    'captcha-workspace/captcha/fpyzm',
    '测试记录/scripts', '研究与实测记录/scripts', '研究与实测记录/sources',
)
CODE_SUFFIXES = {'.py', '.html', '.js', '.css', '.sh', '.command', '.cmd', '.metal'}
EXACT_FILES = (
    'local-finetune/requirements-training.txt',
    'local-finetune/requirements-macos.lock.txt',
    'local-finetune/requirements-mps.lock.txt',
    'local-finetune/requirements-data.txt',
    'captcha-workspace/ticket-captcha/main.py',
    'captcha-workspace/ticket-captcha/LICENSE',
    'captcha-workspace/ticket-captcha/requirements.txt',
    'captcha-workspace/ticket-captcha/assets/vocabulary.txt',
    'local-finetune/vendor/PaddleOCR-src/LICENSE',
    'local-finetune/reports/source-tree-complete.json',
    'local-finetune/invoice-verifier/README.zh-CN.md',
    'local-finetune/invoice-verifier/.gitignore',
    'local-finetune/macos-acceleration/README.md',
    'local-finetune/macos-acceleration/RESULTS.md',
    'local-finetune/macos-acceleration/NATIVE_LAYOUT_RESULTS.md',
    'local-finetune/reports/new3291-20261206/macos-acceleration/implementation-manifest.json',
    '研究与实测记录/scripts/vendor/apted/resources/correctness_test_cases.json',
    '研究与实测记录/scripts/vendor/apted/resources/mini.json',
    'local-finetune/invoice-verifier/config.example.json',
    'local-finetune/invoice-verifier/official-profile.example.json',
    'captcha-workspace/captcha/fpyzm/color.txt',
    'captcha-workspace/captcha/fpyzm/string.txt',
    'local-finetune/开始夜间采集.command',
    'local-finetune/start-labeling.command',
    'local-finetune/reports/collection-30-second-20261203-225549/before/开始夜间采集.command',
    'local-finetune/reports/collection-stall-diagnosis-20261204-002526/before/开始夜间采集.command',
    'local-finetune/reports/fixes/20261130-annotation/start-labeling.before.command',
    'local-finetune/reports/annotation-navigation-fix-20261201/before-annotation.html',
    'local-finetune/reports/tax-captcha-fix-20261201/before/scripts/annotation.html',
    '训练方案与资料/build_plan.py',
    'local-finetune/huggingface-documentation/build-public-documentation.py',
    'local-finetune/huggingface-documentation/full-data-20261201-working-v1/build-working-snapshot.py',
    'local-finetune/huggingface-documentation/datasets/build_cards.py',
)
EXCLUDED_PARTS = {'__pycache__', 'node_modules', '.git', 'private', 'data', 'models',
                  'runs', 'reports', 'cache', 'eval-cache'}
PERSONAL_PATH = re.compile('/' + 'Users' + r'/[^/\s\x22\x27<>]+/')
TEMP_PATH = re.compile('/' + 'var/folders' + r'/[^\s\x22\x27<>]+')
CREDENTIAL = re.compile(r'\b(?:hf_|gh[pousr]_|github_pat_|sk-(?:proj-)?)[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY|\bBearer\s+[A-Za-z0-9._-]{20,}')


REPORT_TREE = 'local-finetune/reports'
SOURCE_HASH_MANIFEST = 'local-finetune/reports/new3291-20261206/macos-acceleration/implementation-manifest.json'
VERSION_FIELDS = ('torch', 'transformers', 'python', 'macos')
IPV4 = re.compile(r'(?<![A-Za-z0-9_.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![A-Za-z0-9_.])')
IPV6 = re.compile(r'(?<![A-Za-z0-9_])(?:\[[0-9A-Fa-f:.%]+\]|[0-9A-Fa-f]*:[0-9A-Fa-f:.%]+)(?:%[A-Za-z0-9_.-]+)?')
SECRET_ASSIGNMENT = re.compile(r"\b(?:password|passwd|api[_-]?key|access[_-]?token|secret[_-]?key|token|secret)(?:['\"])?\s*[:=]\s*(['\"])([^'\"\r\n]{8,})\1", re.I)


# Individually reviewed artificial test controls; never provider tokens/fixture fields.
APPROVED_TEST_SENTINELS = {'local-finetune/tests/test_stage_public_captcha_datasets.py': {34: '91be6248e5b132369b8d47a582bf8acf679bcc1e3a51f93c09aea9da3ee891c1', 70: '9784d97073529487d86f7d3e6eb61c16dda2eaa24ae99d30d7fff0b1e787e33c', 130: '30e5e191af862c2229b928baf6442f0dad43f5cd992c9c8a1881dcb35000d05e'}}


OWNED_NONPYTHON_SOURCES = ('local-finetune/开始夜间采集.command', 'local-finetune/start-labeling.command', 'local-finetune/reports/collection-30-second-20261203-225549/before/开始夜间采集.command', 'local-finetune/reports/collection-stall-diagnosis-20261204-002526/before/开始夜间采集.command', 'local-finetune/reports/fixes/20261130-annotation/start-labeling.before.command', 'local-finetune/reports/annotation-navigation-fix-20261201/before-annotation.html', 'local-finetune/reports/tax-captcha-fix-20261201/before/scripts/annotation.html')
PORTABLE_LAUNCHERS = {'local-finetune/开始夜间采集.command': (60, 90, False), 'local-finetune/start-labeling.command': None, 'local-finetune/reports/collection-30-second-20261203-225549/before/开始夜间采集.command': (60, 75, True), 'local-finetune/reports/collection-stall-diagnosis-20261204-002526/before/开始夜间采集.command': (30, 30, True), 'local-finetune/reports/fixes/20261130-annotation/start-labeling.before.command': None}


class PublicationScanError(ValueError):
    """Only safe source coordinates/categories, never matched secret values."""
    def __init__(self, findings):
        self.findings = findings
        super().__init__('; '.join(f"{row['path']}:{row['line']}:{row['category']}" for row in findings))


def historical_python(relative):
    relative = Path(relative)
    return relative.parts[:2] == ('local-finetune', 'reports') and relative.suffix == '.py'


def historical_tool_source(relative):
    relative=Path(relative)
    return historical_python(relative) or (relative.parts[:2]==('local-finetune','reports') and relative.as_posix() in OWNED_NONPYTHON_SOURCES)


def portable_launcher_template(relative):
    """Only individually allowlisted launchers lose machine/private defaults."""
    name=Path(relative).as_posix();variant=PORTABLE_LAUNCHERS[name]
    lines=['#!/bin/zsh','set -euo pipefail','umask 077',
           '# Portable public template; configure paths explicitly, keep private fixtures local.',
           'task_project="${OCR_PROJECT_ROOT:?Set the local-finetune directory}"',
           'task_python="${OCR_PYTHON:?Set the Python executable}"']
    if variant is None:
        lines+=['task_data="${OCR_DATA:?Set the annotation data directory}"',
                'task_dictionary="${OCR_DICTIONARY:?Set the dictionary file}"']
        curl="curl --noproxy '*' --max-time 2 --fail --silent" if name=='local-finetune/start-labeling.command' else 'curl --fail --silent'
        lines += ["if "+curl+" http://127.0.0.1:8766/data > /dev/null; then", "  open 'http://127.0.0.1:8766'",'  exit 0','fi',
                  'exec "$task_python" "$task_project/scripts/annotate.py" --data "$task_data" --dict "$task_dictionary" --open "$@"']
    else:
        minimum,maximum,until=variant
        lines+=['task_fixture="${OCR_PRIVATE_FIXTURE:?Set your private fixture JSON path; never commit it}"',
                'task_out="${OCR_COLLECTION_OUT:?Set a new collection output directory}"',
                'task_annotation="${OCR_ANNOTATION_DATA:?Set the annotation data directory}"',
                'task_log="${OCR_COLLECTION_LOG:?Set the collection log path}"',
                'mkdir -p "${task_log:h}"',
                '"$task_python" "$task_project/scripts/collect_overnight.py" --fixture-config "$task_fixture" --out "$task_out" --annotation-data "$task_annotation" '
                +('--until 08:00 ' if until else '')+'--min-interval '+str(minimum)+' --max-interval '+str(maximum)+' --max-requests 10000 --prefill --collect "$@" 2>&1 | tee "$task_log"']
    return '\n'.join(lines)+'\n'


def _placeholder(value):
    lowered = value.lower()
    return (not value or lowered in {'localhost', '127.0.0.1', '0.0.0.0', '::1', '::', 'github.com', 'example.com',
                                     'example.org', 'example.net', 'change-me', 'replace-me', 'replace_me', 'not-a-real-token'}
            or lowered.startswith(('your_', 'your-', 'example_', 'example-', '<', '$'))
            or lowered.endswith(('.example', '.invalid')) or value in {'SERVER_HOST', 'REMOTE_HOST', 'SERVER_IP', 'HOST'})


def _ssh_literal_host(value):
    if _placeholder(value): return False
    try: host=urlsplit(value if '://' in value else '//'+value).hostname
    except ValueError: return False
    if not host or _placeholder(host): return False
    try:
        address=ipaddress.ip_address(host)
        if address.is_loopback or address.is_unspecified: return False
    except ValueError: pass
    return bool(re.fullmatch(r'[A-Za-z0-9_.:-]+',host))


def _software_version_prefix(text, start):
    left = text[text.rfind('\n', 0, start)+1:start]
    if re.search(r'[A-Za-z][A-Za-z0-9+.-]*://[^\s\"\']*$', left): return False
    if re.search(r"(?:opencv(?:[-_]python)?|opencv_runtime|[A-Za-z_][A-Za-z0-9_]*version)[\w\s:=\"'<>!~.-]*$", left, re.I):
        return True
    return bool(re.fullmatch(r'\s*[A-Za-z][A-Za-z0-9_.-]*(?:\[[A-Za-z0-9_,.-]+\])?\s*(?:==|===|~=|>=|<=)\s*', left))


def _python_scan_context(text, relative):
    if Path(relative).suffix!='.py': return None
    try: tree=ast.parse(text)
    except SyntaxError: return None
    lines=text.splitlines(keepends=True);starts=[];position=0
    for line in lines: starts.append(position);position+=len(line)
    def point(line,column):
        return starts[line-1]+len(lines[line-1].encode('utf-8')[:column].decode('utf-8'))
    def span(node):
        return point(node.lineno,node.col_offset),point(node.end_lineno,node.end_col_offset)
    metadata=re.compile(r'hf_(?:reload|strict_reload|model|averaging|and_pt|zero_probe)_[a-z0-9_]+(?:_equal|_sha256|_verified)$')
    secret_key=re.compile(r'(?:.*_)?(?:password|passwd|api_key|access_token|secret_key|token|secret)$',re.I)
    metadata_spans=[];slices=[];secrets=[];hosts=[]
    def metadata_node(node,value):
        if isinstance(value,str) and metadata.fullmatch(value):
            start,end=span(node)
            # Exempt only the exact schema identifier, never its keyword value.
            position=text.find(value,start,end)
            if position>=0:metadata_spans.append((position,position+len(value)))
    def secret(node,key,value):
        if key.lower() in {'ssh_host','ssh_server','ssh_hostname','remote_host','remote_server','server_host'} and isinstance(value,ast.Constant) and isinstance(value.value,str) and _ssh_literal_host(value.value):
            hosts.append(span(node)[0])
        if secret_key.fullmatch(key) and isinstance(value,ast.Constant) and isinstance(value.value,str) and len(value.value)>=8 and not _placeholder(value.value):
            secrets.append((span(node)[0], hashlib.sha256(value.value.encode()).hexdigest()))
    for node in ast.walk(tree):
        if isinstance(node,ast.Slice): slices.append(span(node))
        elif isinstance(node,ast.Constant) and isinstance(node.value,str):
            # Code-template strings can contain Python slices. Inspect syntax
            # without executing templates; direct IPv6 string values stay hosts.
            start,end=span(node);raw=text[start:end]
            for code_line in node.value.splitlines():
                try: nested=ast.parse(code_line)
                except SyntaxError: continue
                for item in ast.walk(nested):
                    if isinstance(item,ast.Slice):
                        segment=ast.get_source_segment(code_line,item)
                        if segment:
                            for match in re.finditer(re.escape(segment),raw):slices.append((start+match.start(),start+match.end()))
        elif isinstance(node,ast.keyword) and node.arg:
            metadata_node(node,node.arg);secret(node,node.arg,node.value)
        elif isinstance(node,ast.Name): metadata_node(node,node.id)
        elif isinstance(node,ast.Attribute): metadata_node(node,node.attr)
        elif isinstance(node,ast.Dict):
            for key,value in zip(node.keys,node.values):
                if isinstance(key,ast.Constant) and isinstance(key.value,str): metadata_node(key,key.value);secret(key,key.value,value)
        elif isinstance(node,ast.Subscript) and isinstance(node.slice,ast.Constant): metadata_node(node.slice,node.slice.value)
        elif isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in {'get','pop','setdefault'} and node.args and isinstance(node.args[0],ast.Constant):
            metadata_node(node.args[0],node.args[0].value)
        elif isinstance(node,(ast.Assign,ast.AnnAssign)):
            targets=node.targets if isinstance(node,ast.Assign) else [node.target]
            for target in targets:
                key=target.id if isinstance(target,ast.Name) else target.attr if isinstance(target,ast.Attribute) else ''
                secret(node,key,node.value)
    return dict(metadata_spans=metadata_spans,slices=slices,secrets=secrets,hosts=hosts)


def sensitive_findings(text, relative, private_values=(), private_filenames=()):
    """Scan literal secrets/addresses; distinguish code symbols/slices/versions."""
    findings=[];context=_python_scan_context(text,relative)
    def add(start,category): findings.append(dict(path=Path(relative).as_posix(),line=text.count('\n',0,start)+1,category=category))
    for match in CREDENTIAL.finditer(text):
        if context and any(start<=match.start() and match.end()<=end for start,end in context['metadata_spans']): continue
        add(match.start(),'credential')
    if context:
        for start in context['hosts']: add(start,'ssh-host')
        for start,value_sha in context['secrets']:
            line=text.count('\n',0,start)+1
            if APPROVED_TEST_SENTINELS.get(Path(relative).as_posix(),{}).get(line)!=value_sha:
                add(start,'credential-assignment')
    else:
        for match in re.finditer(r"\b(?:ssh_host|ssh_server|ssh_hostname|remote_host|remote_server|server_host)(?:['\"])?\s*[:=]\s*(['\"])([^'\"\r\n]+)\1",text,re.I):
            if _ssh_literal_host(match.group(2)): add(match.start(),'ssh-host')
        for match in SECRET_ASSIGNMENT.finditer(text):
            if not _placeholder(match.group(2)): add(match.start(),'credential-assignment')
    for value in private_values:
        if len(str(value))>=6:
            for match in re.finditer(re.escape(str(value)),text): add(match.start(),'private-business-field')
    for name in private_filenames:
        if len(name)<6: continue
        for variant in {name,quote(name),json.dumps(name,ensure_ascii=True)[1:-1]}:
            for match in re.finditer(re.escape(variant),text,re.I): add(match.start(),'private-filename')
    for pattern in (IPV4,IPV6):
        for match in pattern.finditer(text):
            candidate=match.group().strip('[]')
            try: address=ipaddress.ip_address(candidate)
            except ValueError: continue
            if address.is_loopback or address.is_unspecified: continue
            if address.version==4 and _software_version_prefix(text,match.start()): continue
            inner_start=match.start()+int(match.group().startswith('['));inner_end=match.end()-int(match.group().endswith(']'))
            if address.version==6 and context and any(start<=inner_start and inner_end<=end for start,end in context['slices']): continue
            add(match.start(),'server-ipv'+str(address.version))
    offset=0
    for line in text.splitlines(keepends=True):
        if re.search(r'\b(?:ssh|scp|sftp)\b|\bSSH[_A-Z]*\s*[:=]',line,re.I):
            matches=list(re.finditer(r'[A-Za-z0-9_.-]+@([A-Za-z0-9_.-]+|\[[0-9A-Fa-f:.%]+\])',line))
            matches+=list(re.finditer(r'\b(?:ssh|scp|sftp)\s+(?:-\S+\s+)*([A-Za-z][A-Za-z0-9_.-]*)',line))
            for match in matches:
                host=match.group(1)
                if not _placeholder(host) and not (host in {'deploy','user','root'} and '@' in line[match.start():]): add(offset+match.start(1),'ssh-host')
        offset+=len(line)
    return sorted({(row['path'],row['line'],row['category']) for row in findings})


def scan_public_text(text, relative, private_values=(), private_filenames=()):
    """Stable safe-coordinate scanner for final editorial text; no writes."""
    return _finding_dicts(sensitive_findings(text, relative, private_values, private_filenames))


def _finding_dicts(findings):
    return [dict(path=path, line=line, category=category) for path,line,category in findings]


def checked_source(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('unsafe source path')
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError('symlink in source ancestry: ' + relative.as_posix())
    if not path.resolve().is_relative_to(root):
        raise ValueError('source escapes workspace')
    return path


def candidates(root):
    root = Path(root).resolve()
    chosen = set()
    for tree in TREES:
        folder = checked_source(root, tree)
        if not folder.exists():
            continue
        for path in folder.rglob('*'):
            relative = path.relative_to(root)
            if any(part in EXCLUDED_PARTS or part.startswith('.venv') for part in relative.parts):
                continue
            checked_source(root, relative)
            if path.is_file() and (path.suffix in CODE_SUFFIXES or path.name == 'requirements.txt'):
                chosen.add(relative)
    folder = checked_source(root, REPORT_TREE)
    if folder.exists():
        for path in folder.rglob('*'):
            relative = path.relative_to(root)
            if any(part in EXCLUDED_PARTS - {'reports'} or part.startswith('.venv') for part in relative.parts):
                continue
            checked_source(root, relative)
            if path.is_file() and path.suffix == '.py': chosen.add(relative)
    for name in EXACT_FILES:
        path = checked_source(root, name)
        if path.is_file():
            chosen.add(Path(name))
    return sorted(chosen, key=lambda p: p.as_posix())


def project_source_hashes(text):
    source = json.loads(text)
    hashes = source.get('source_sha256') if isinstance(source, dict) else None
    if not isinstance(hashes, dict) or not hashes: raise ValueError('source hash mapping required')
    projected = {}
    for name, sha in hashes.items():
        if (not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts or '\\' in name
                or any(ord(char)<32 for char in name) or Path(name).suffix not in CODE_SUFFIXES | {'.md'}
                or any(part in EXCLUDED_PARTS - {'reports'} for part in Path(name).parts)
                or not isinstance(sha, str) or not re.fullmatch('[0-9a-f]{64}', sha)):
            raise ValueError('invalid source hash identity')
        projected[name] = sha
    result = dict(schema='public-source-hashes-v1', source_sha256=projected)
    for key in VERSION_FIELDS:
        if key in source:
            version = source[key]
            if not isinstance(version, str) or not re.fullmatch(r'[0-9][0-9A-Za-z.+_-]{0,60}', version):
                raise ValueError('invalid public version identity')
            result[key] = version
    return json.dumps(result, ensure_ascii=False, indent=2)+'\n'


def compile_record(original, public, relative):
    if relative.suffix != '.py': return dict(compile_status='not-python', reference_only=historical_tool_source(relative))
    historical = historical_python(relative)
    try: compile(public, relative.as_posix(), 'exec')
    except SyntaxError as error:
        if not historical:
            raise PublicationScanError([dict(path=relative.as_posix(), line=error.lineno or 1, category='core-syntax-error')]) from None
        try: compile(original, relative.as_posix(), 'exec')
        except SyntaxError as original_error:
            return dict(compile_status='historical-syntax-error', reference_only=True,
                        compile_error=dict(type='SyntaxError', line=original_error.lineno or 1, offset=original_error.offset))
        raise PublicationScanError([dict(path=relative.as_posix(), line=error.lineno or 1, category='transformation-syntax-error')]) from None
    return dict(compile_status='passed', reference_only=historical)


def prepare_public_text(raw, relative, private_values=(), private_filenames=()):
    relative = Path(relative)
    try: original = raw.decode('utf-8')
    except UnicodeDecodeError:
        raise PublicationScanError([dict(path=relative.as_posix(), line=1, category='non-utf8-source')]) from None
    text = original
    if relative.as_posix() == 'local-finetune/reports/source-tree-complete.json':
        source = json.loads(text)
        if not isinstance(source, dict) or not isinstance(source.get('tree'), list):
            raise ValueError('invalid public upstream source tree')
        entries = []
        for row in source['tree']:
            path = row.get('path')
            if not isinstance(path, str) or Path(path).is_absolute() or '..' in Path(path).parts:
                raise ValueError('unsafe upstream source path')
            if row.get('type') not in {'blob', 'tree', 'commit'} or not re.fullmatch('[0-9a-f]{40}', str(row.get('sha'))):
                raise ValueError('invalid upstream source identity')
            entries.append({key: row[key] for key in ('path', 'type', 'sha', 'size') if key in row})
        text = json.dumps({'tree': entries}, ensure_ascii=False, indent=2) + '\n'
    if relative.as_posix() == SOURCE_HASH_MANIFEST: text = project_source_hashes(text)
    portable=relative.as_posix() in PORTABLE_LAUNCHERS
    if portable:
        # No provider-key, server-host or real private business field exemption.
        # Only private filename/path defaults are replaced by this exact template.
        raw_findings=sensitive_findings(original,relative,private_values,())
        if raw_findings:raise PublicationScanError(_finding_dicts(raw_findings))
        text=portable_launcher_template(relative)
    findings = sensitive_findings(text, relative, private_values, private_filenames)
    findings += sensitive_findings(relative.as_posix(), relative, private_values, private_filenames)
    if findings: raise PublicationScanError(_finding_dicts(sorted(set(findings))))
    transformations = ['portable-launcher-template-explicit-env'] if portable else []
    if relative.as_posix() == SOURCE_HASH_MANIFEST: transformations.append('source-hash-version-projection')
    replacements = (
        (str(Path(__file__).resolve().parents[2]) + '/', '/path/to/ocr-workspace/'),
        ('/' + 'Volumes' + '/' + 'TECLAST' + '/captcha-finetune-20261130', '/path/to/captcha-assets'),
        ('/' + 'Volumes' + '/' + 'TECLAST', '/path/to/external-volume'),
    )
    for source, replacement in replacements:
        if source in text:
            text = text.replace(source, replacement)
            if 'machine-path-placeholder' not in transformations: transformations.append('machine-path-placeholder')
    if PERSONAL_PATH.search(text) or TEMP_PATH.search(text):
        text = PERSONAL_PATH.sub('/path/to/user/', text)
        text = TEMP_PATH.sub('/path/to/local-temporary-file', text)
        transformations.append('personal-path-placeholder')
    compilation = compile_record(original, text, relative)
    return text.encode('utf-8'), transformations, compilation


def public_text(raw, relative, private_values, private_filenames=()):
    data, transformations, _ = prepare_public_text(raw, relative, private_values, private_filenames)
    return data, transformations


def scan_stage_inputs(root, private_values=(), private_filenames=()):
    """Safe audit result: no matched values/snippets, and no output tree writes."""
    root = Path(root).resolve(); findings = []
    for relative in candidates(root):
        raw = checked_source(root, relative).read_bytes()
        if len(raw)>5_000_000: findings.append(dict(path=relative.as_posix(), line=1, category='oversized-source')); continue
        try: prepare_public_text(raw, relative, private_values, private_filenames)
        except PublicationScanError as error: findings.extend(error.findings)
    return findings


def stage(root, destination, private_values=(), private_filenames=()):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists(): raise FileExistsError('stage destination already exists')
    prepared = []
    for relative in candidates(root):
        source = checked_source(root, relative); raw = source.read_bytes()
        if len(raw)>5_000_000: raise ValueError('oversized code file requires manual review: '+relative.as_posix())
        data, transformations, compilation = prepare_public_text(raw, relative, private_values, private_filenames)
        prepared.append((relative, raw, data, transformations, compilation))
    # Validation remains entirely before creation. Copies share no source inode.
    destination.mkdir(parents=True)
    files = []
    for relative, raw, data, transformations, compilation in prepared:
        target = destination / relative; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(data)
        if relative.suffix in {'.sh', '.command'}: target.chmod(0o755)
        files.append(dict(path=relative.as_posix(), bytes=len(data), source_bytes=len(raw),
                          source_sha256=hashlib.sha256(raw).hexdigest(), sha256=hashlib.sha256(data).hexdigest(),
                          transformations=transformations, source_role='historical-reference' if historical_tool_source(relative) else 'current-source-or-support',
                          **compilation))
    history=[row for row in files if historical_python(Path(row['path']))]
    receipt=dict(schema='public-code-stage-v2', status='staged-awaiting-review',
                 scope='Allowlisted current source + historical report Python + exact support/docs/positive JSON projections only',
                 invoice_fixtures_uploaded=False, model_weights_uploaded=False, dataset_files_uploaded=False,
                 historical_sources_reference_only=True,
                 approved_artificial_test_sentinels=APPROVED_TEST_SENTINELS,
                 coverage=dict(selected_files=len(files),historical_python_files=len(history),
                               historical_unique_source_sha256=len({row['source_sha256'] for row in history}),
                               historical_bytes=sum(row['source_bytes'] for row in history),
                               historical_syntax_errors=sum(row['compile_status']=='historical-syntax-error' for row in history),
                               current_python_files=sum(Path(row['path']).suffix=='.py' and row not in history for row in files)),files=files)
    (destination/'CODE_SOURCE_MANIFEST.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    return receipt


def fixture_values(paths):
    values = set()
    for path in paths:
        data = json.loads(Path(path).read_text())
        invoice = data.get('invoice') if isinstance(data, dict) else None
        if not isinstance(invoice, dict) or not invoice:
            raise ValueError('invalid private fixture invoice mapping')
        for key, value in invoice.items():
            if isinstance(value, (str, int)):
                if len(str(value)) >= 6:
                    values.add(str(value))
    return values


def fixture_filenames(paths):
    names = set()
    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if isinstance(child, str) and re.search(r'(?:path|filename|file_name)$', key, re.I):
                    name = Path(child).name
                    if len(name)>=6: names.add(name)
                elif isinstance(child, (dict, list)): visit(child)
        elif isinstance(value, list):
            for child in value: visit(child)
    for path in paths:
        path = Path(path); names.add(path.name); visit(json.loads(path.read_text()))
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--private-fixture', type=Path, action='append', default=[])
    args = parser.parse_args()
    values, filenames = fixture_values(args.private_fixture), fixture_filenames(args.private_fixture)
    if args.audit_only:
        findings = scan_stage_inputs(args.root, values, filenames)
        print(json.dumps({'status': 'blocked' if findings else 'scan-passed', 'findings': findings}, ensure_ascii=False)); return
    if args.destination is None: parser.error('--destination required for staging')
    try: result = stage(args.root, args.destination, values, filenames)
    except PublicationScanError as error:
        print(json.dumps({'status': 'blocked', 'findings': error.findings}, ensure_ascii=False)); raise SystemExit(2)
    print(json.dumps({'status': result['status'], 'files': len(result['files']), 'coverage': result['coverage']}))


if __name__ == '__main__':
    main()
