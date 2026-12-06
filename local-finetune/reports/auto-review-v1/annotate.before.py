"""Local, append-only annotation service. Labels require an explicit human review."""
import argparse
import datetime
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from pipeline import validate_label

HTML = '''<!doctype html><meta charset="utf-8"><title>验证码人工标注</title>
<style>body{font:18px system-ui;max-width:880px;margin:30px auto;background:#f6f7f9}button,input,select{font:inherit;padding:9px;margin:5px}section{background:white;padding:24px;border-radius:12px}img{width:600px;height:250px;image-rendering:pixelated;border:1px solid #ccc}#msg{white-space:pre-wrap}small{color:#555}</style>
<h1>验证码标注 · 原图与逐字颜色</h1><p id="progress"></p><section>
<img id="img"><p id="meta"></p><p id="suggestion" style="color:#a34b00"></p><label>从左到右完整文字 <input id="text" autocomplete="off" oninput="characters()"></label>
<div id="colors"></div><p>本次目标颜色 <select id="target" onchange="answer()"><option>black</option><option>red</option><option>blue</option><option>yellow</option></select></p>
<p>目标答案：<strong id="answer"></strong></p>
<button onclick="save('reviewed')">已逐字核实，保存并下一张</button><button onclick="save('unreadable')">无法辨认，记录并跳过</button><button onclick="move(-1)">上一张</button><button onclick="move(1)">下一张</button>
<p><small>不要猜字；不确定请跳过。颜色按字符填充判断。保存会追加记录，保留所有历史版本。预测建议不是人工真值。</small></p><p id="msg"></p></section>
<script>
const token='TOKEN'; let rows=[],labels={},suggestions={},idx=0;
const el=id=>document.getElementById(id);
function characters(values=[]){let old=[...el('colors').querySelectorAll('select')].map(x=>x.value);el('colors').replaceChildren();[...el('text').value].forEach((c,i)=>{let label=document.createElement('label');label.textContent=c;let s=document.createElement('select');for(let col of ['black','red','blue','yellow']){let o=document.createElement('option');o.textContent=col;s.append(o)}s.value=values[i]||old[i]||'black';s.onchange=answer;label.append(s);el('colors').append(label)});answer()}
function answer(){el('answer').textContent=[...el('text').value].filter((c,i)=>el('colors').querySelectorAll('select')[i]?.value===el('target').value).join('')||'（空答案）'}
function show(){let r=rows[idx],l=labels[r.id];el('img').src='/image/'+r.id;el('meta').textContent='固定集合：'+r.split+'；原始目标色：'+r.requested_colors.join(', ');el('suggestion').textContent=suggestions[r.id]?'模型建议（未经审核）：'+suggestions[r.id].text:'';el('text').value=l?.text||'';el('target').value=l?.target_color||r.requested_colors[0]||'black';characters(l?.colors||[]);el('progress').textContent=(idx+1)+' / '+rows.length+'；已审核 '+Object.values(labels).filter(x=>x.status==='reviewed').length+' 张';el('msg').textContent='';}
function move(n){idx=Math.max(0,Math.min(rows.length-1,idx+n));show()}
async function save(status){let r=rows[idx];let l={id:r.id,text:el('text').value,colors:[...el('colors').querySelectorAll('select')].map(x=>x.value),target_color:el('target').value,answer:el('answer').textContent==='（空答案）'?'':el('answer').textContent,status};let res=await fetch('/label',{method:'POST',headers:{'Content-Type':'application/json','X-Annotation-Token':token},body:JSON.stringify(l)});let data=await res.json();if(!res.ok){el('msg').textContent=data.error;return}labels[r.id]=l;move(1)}
fetch('/data').then(r=>r.json()).then(d=>{rows=d.rows;labels=d.labels;suggestions=d.suggestions;idx=Math.max(0,rows.findIndex(r=>!labels[r.id]));show()})
</script>'''


def serve(data, dictionary, port, open_browser=False):
    rows = json.loads((data / 'manifest.json').read_text())
    # Label rare yellow first, preserving the fixed split and identifier.
    rows.sort(key=lambda r: ('yellow' not in r['requested_colors'], r['id']))
    by_id = {r['id']: r for r in rows}
    vocabulary = set(dictionary.read_text().splitlines()) | {' '}
    token = secrets.token_urlsafe(32)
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
                return self.send(HTML.replace('TOKEN', token).encode(), 'text/html; charset=utf-8')
            if self.path == '/data':
                suggestions = {}
                suggestions_path = data / 'suggestions.jsonl'
                if suggestions_path.is_file():
                    for line in suggestions_path.read_text().splitlines():
                        prediction = json.loads(line)
                        suggestions[prediction['id']] = prediction
                with labels_lock:
                    snapshot = dict(labels)
                return self.send(dict(rows=rows, labels=snapshot, suggestions=suggestions))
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
                        import os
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
