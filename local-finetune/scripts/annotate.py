"""Local, append-only annotation service. Labels require an explicit human review."""
import argparse
import datetime
import json
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from pipeline import validate_label
from proposals import review_draft

HTML_PATH = Path(__file__).with_name('annotation.html')


def serve(data, dictionary, port, open_browser=False):
    rows = json.loads((data / 'manifest.json').read_text())
    for row in rows:
        if not row.get('requested_modes'):
            row['requested_modes'] = ['all' if c == 'black' else c for c in row.get('requested_colors', [])]
    # Label rare yellow first, preserving the fixed split and identifier.
    rows.sort(key=lambda r: ('yellow' not in r['requested_colors'], r['id']))
    by_id = {r['id']: r for r in rows}
    vocabulary = set(dictionary.read_text().splitlines()) | {' '}
    token = os.environ.get('CAPTCHA_ANNOTATION_TOKEN') or secrets.token_urlsafe(32)
    labels = {}
    labels_lock = threading.Lock()
    history = data / 'annotations.jsonl'
    for line in history.read_text().splitlines():
        l = json.loads(line)
        labels[l['id']] = l

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def send(self, body, mime='application/json', code=200):
            if isinstance(body, dict):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/':
                return self.send(HTML_PATH.read_text(encoding='utf-8').replace('TOKEN', token).encode(), 'text/html; charset=utf-8')
            if self.path == '/data':
                suggestions = {}
                suggestions_path = data / 'suggestions.jsonl'
                if suggestions_path.is_file():
                    for line in suggestions_path.read_text().splitlines():
                        prediction = json.loads(line)
                        suggestions[prediction['id']] = prediction
                with labels_lock:
                    snapshot = dict(labels)
                proposals = {}
                proposal_path = data / 'proposals.jsonl'
                if proposal_path.is_file():
                    for line in proposal_path.read_text().splitlines():
                        proposal = json.loads(line)
                        proposals[proposal['id']] = proposal
                drafts = {row['id']: review_draft(row, snapshot.get(row['id']), proposals.get(row['id'])) for row in rows}
                return self.send(dict(rows=rows, labels=snapshot, suggestions=suggestions, proposals=proposals, drafts=drafts))
            if self.path.startswith('/image/') and self.path[7:] in by_id:
                return self.send((data / by_id[self.path[7:]]['image']).read_bytes(), 'image/png')
            self.send(dict(error='not found'), code=404)

        def do_POST(self):
            if self.path != '/label' or self.headers.get('X-Annotation-Token') != token:
                return self.send(dict(error='forbidden'), code=403)
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length < 1 or length > 10000:
                    raise ValueError('invalid request size')
                label = json.loads(self.rfile.read(length))
                row = by_id[label['id']]
                if label.get('status') == 'reviewed':
                    validate_label(row, label, vocabulary)
                elif label.get('status') != 'unreadable':
                    raise ValueError('invalid status')
                fields = {'id', 'text', 'colors', 'target_color', 'answer', 'status'}
                label = {k: v for k, v in label.items() if k in fields}
                label['reviewed_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                with labels_lock:
                    with history.open('a', encoding='utf-8') as f:
                        f.write(json.dumps(label, ensure_ascii=False) + '\n')
                        f.flush()
                        os.fsync(f.fileno())
                    labels[label['id']] = label
                self.send(dict(ok=True))
            except (ValueError, KeyError, TypeError) as e:
                self.send(dict(error=str(e)), code=400)

    print(f'Annotation URL: http://127.0.0.1:{port}', flush=True)
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    if open_browser:
        import webbrowser
        threading.Timer(.5, lambda: webbrowser.open(f'http://127.0.0.1:{port}')).start()
    server.serve_forever()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--dict', type=Path, required=True)
    p.add_argument('--port', type=int, default=8766)
    p.add_argument('--open', action='store_true')
    a = p.parse_args()
    serve(a.data, a.dict, a.port, a.open)
