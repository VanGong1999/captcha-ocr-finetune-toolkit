"""Isolated human-only real blind TEST annotation. Never read model suggestions."""
import argparse
import datetime
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import threading

from pipeline import validate_label
from tax_captcha import answer_for, parse_prompt

HTML_PATH=Path(__file__).with_name('blind_test_annotation.html')
ASCII_UPPER=str.maketrans('abcdefghijklmnopqrstuvwxyz','ABCDEFGHIJKLMNOPQRSTUVWXYZ')
MANIFEST_FIELDS={'id','image','split','source_prompt','source_prompts','requested_modes',
                 'captured_at','source_url','collector','sha256','size'}


def load_rows(data):
    policy=json.loads((data/'policy.json').read_text())
    if policy.get('role')!='real_blind_test' or policy.get('training_allowed') is not False:
        raise ValueError('policy must declare real_blind_test and training_allowed=false')
    rows=json.loads((data/'manifest.json').read_text())
    if not isinstance(rows,list):raise ValueError('manifest must be a list')
    clean=[];seen=set()
    for row in rows:
        if not isinstance(row,dict) or set(row)-MANIFEST_FIELDS:
            raise ValueError('Unexpected manifest field; model truth/predictions forbidden')
        if row.get('split')!='test':raise ValueError('blind annotation accepts TEST only')
        ident=row['id']
        if ident in seen:raise ValueError('duplicate image id')
        seen.add(ident)
        image=(data/row['image']).resolve()
        if not image.is_relative_to(data):raise ValueError('image path escapes data')
        if not image.is_file() or hashlib.sha256(image.read_bytes()).hexdigest()!=ident:
            raise ValueError('image fileSHA differs from id')
        prompt=row.get('source_prompt')
        if prompt is None:
            prompts=row.get('source_prompts',[])
            if len(prompts)!=1:raise ValueError('one exact source prompt required')
            prompt=prompts[0]
        mode=parse_prompt(prompt)
        if row.get('requested_modes',[mode])!=[mode]:raise ValueError('requested mode differs from source prompt')
        if any(parse_prompt(p)!=mode for p in row.get('source_prompts',[])):
            raise ValueError('conflicting source prompts')
        clean.append(dict(id=ident,image=row['image'],split='test',source_prompt=prompt,requested_modes=[mode]))
    return clean,dict(role='real_blind_test',training_allowed=False)


def checked_annotation(row,label,vocabulary):
    if not isinstance(label,dict) or label.get('id')!=row['id']:raise ValueError('unknown annotation id')
    mode=row['requested_modes'][0]
    if label.get('target_color')!=mode:raise ValueError('question mode is fixed by original source prompt')
    text=label.get('text','');colors=label.get('colors',[]);answer=label.get('answer','')
    if not isinstance(text,str) or not isinstance(answer,str) or not isinstance(colors,list):raise ValueError('invalid label types')
    result=dict(id=row['id'],text=text.translate(ASCII_UPPER),colors=colors,target_color=mode,
                answer=answer.translate(ASCII_UPPER),status=label.get('status'))
    if result['status']=='reviewed':
        validate_label(row,result,vocabulary)
        if result['answer']!=answer_for(result['text'],colors,mode):raise ValueError('answer mismatch')
    elif result['status']=='unreadable':
        # Partial human input may be retained, but it is never asserted as truth.
        if len(text)>25 or any(c in text for c in '\t\n\r') or any(c not in ('','black','red','blue','yellow') for c in colors):
            raise ValueError('invalid partial annotation')
        result['answer']=''
    else:raise ValueError('status must be reviewed or unreadable')
    return result


def create_server(data,dictionary,port=8767):
    data,dictionary=Path(data).resolve(),Path(dictionary)
    rows,policy=load_rows(data);by_id={r['id']:r for r in rows}
    vocabulary=set(dictionary.read_text().splitlines())|{' '}
    history=data/'annotations.jsonl'
    if not history.is_file():raise ValueError('append-only annotations.jsonl must exist')
    annotations={};lock=threading.Lock();token=secrets.token_urlsafe(32)
    for line in history.read_text().splitlines():
        label=json.loads(line)
        if label.get('label_source')!='human':raise ValueError('blind history accepts human annotations only')
        checked_annotation(by_id[label['id']],label,vocabulary)
        annotations[label['id']]=label

    class Handler(BaseHTTPRequestHandler):
        timeout=10

        def send(self,body,mime='application/json; charset=utf-8',code=200):
            if isinstance(body,dict):body=json.dumps(body,ensure_ascii=False).encode()
            self.send_response(code)
            for key,value in [('Content-Type',mime),('Content-Length',str(len(body))),('Cache-Control','no-store'),('X-Content-Type-Options','nosniff')]:self.send_header(key,value)
            self.end_headers();self.wfile.write(body)

        def do_GET(self):
            if self.path=='/':
                return self.send(HTML_PATH.read_text().replace('TOKEN_PLACEHOLDER',json.dumps(token)).encode(),'text/html; charset=utf-8')
            if self.path=='/data':
                with lock:snapshot=dict(annotations)
                return self.send(dict(rows=rows,annotations=snapshot,policy=policy))
            if self.path.startswith('/image/') and self.path[7:] in by_id:
                row=by_id[self.path[7:]];content=(data/row['image']).read_bytes()
                if hashlib.sha256(content).hexdigest()!=row['id']:return self.send(dict(error='图片文件已改变'),code=409)
                return self.send(content,'image/png')
            self.send(dict(error='not found'),code=404)

        def do_POST(self):
            if self.path!='/label' or self.headers.get('X-Annotation-Token')!=token:
                return self.send(dict(error='forbidden'),code=403)
            try:
                length=int(self.headers.get('Content-Length','0'))
                if length<1 or length>10000:raise ValueError('invalid request size')
                incoming=json.loads(self.rfile.read(length));row=by_id[incoming['id']]
                label=checked_annotation(row,incoming,vocabulary)
                if hashlib.sha256((data/row['image']).read_bytes()).hexdigest()!=row['id']:raise ValueError('image changed; annotation refused')
                label.update(reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),label_source='human',
                             source_prompt=row['source_prompt'],requested_modes=row['requested_modes'])
                with lock:
                    with history.open('a',encoding='utf-8') as stream:
                        stream.write(json.dumps(label,ensure_ascii=False)+'\n');stream.flush();os.fsync(stream.fileno())
                    annotations[row['id']]=label
                self.send(dict(ok=True,annotation=label))
            except (ValueError,KeyError,TypeError) as exc:self.send(dict(error=str(exc)),code=400)
            except OSError as exc:self.send(dict(error='保存未确认：'+str(exc)),code=500)

    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    server.daemon_threads=True;server.annotation_token=token
    return server


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--dict',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8767);parser.add_argument('--open',action='store_true')
    args=parser.parse_args();server=create_server(args.data,args.dict,args.port)
    print(f'Blind TEST annotation URL: http://127.0.0.1:{server.server_port}',flush=True)
    if args.open:
        import webbrowser
        threading.Timer(.5,lambda:webbrowser.open(f'http://127.0.0.1:{server.server_port}')).start()
    try:server.serve_forever()
    finally:server.server_close()


if __name__=='__main__':main()
