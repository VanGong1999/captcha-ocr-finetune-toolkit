"""Isolated model-assisted TEST review. Explicit human saves only; never training."""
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
from generate_mps_proposals import validate_proposal

HTML_PATH=Path(__file__).with_name('assisted_test_annotation.html')
ASCII_UPPER=str.maketrans('abcdefghijklmnopqrstuvwxyz','ABCDEFGHIJKLMNOPQRSTUVWXYZ')
MANIFEST_FIELDS={'id','image','split','source_prompt','source_prompts','requested_modes',
                 'captured_at','source_url','collector','sha256','size'}


def load_rows(data):
    policy=json.loads((data/'policy.json').read_text())
    if policy.get('role')!='real_model_assisted_test' or policy.get('training_allowed') is not False:
        raise ValueError('policy must declare real_model_assisted_test and training_allowed=false')
    rows=json.loads((data/'manifest.json').read_text())
    if not isinstance(rows,list):raise ValueError('manifest must be a list')
    clean=[];seen=set()
    for row in rows:
        if not isinstance(row,dict) or set(row)-MANIFEST_FIELDS:
            raise ValueError('Unexpected manifest field; model truth/predictions forbidden')
        if row.get('split')!='test':raise ValueError('assisted review accepts TEST only')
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
    return clean,dict(role='real_model_assisted_test',training_allowed=False),rows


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
    rows,policy,raw_rows=load_rows(data);by_id={r['id']:r for r in rows}
    vocabulary=set(dictionary.read_text().splitlines())|{' '}
    history=data/'annotations.jsonl'
    if not history.is_file():raise ValueError('append-only annotations.jsonl must exist')
    annotations={};lock=threading.Lock();token=secrets.token_urlsafe(32)
    proposals={};archive={}
    for line in history.read_text().splitlines():
        label=json.loads(line)
        if label.get('label_source') not in ('human','model_assisted_human'):raise ValueError('human review history required')
        checked_annotation(by_id[label['id']],label,vocabulary)
        annotations[label['id']]=label
        reference=label.get('proposal_provenance')
        if reference:archive[reference['sha256']]=reference

    def refresh_manifest():
        nonlocal raw_rows
        latest,_,raw=load_rows(data)
        if len(raw)<len(raw_rows) or raw[:len(raw_rows)]!=raw_rows:
            raise ValueError('manifest must append only; existing rows cannot change, disappear or reorder')
        rows[:]=latest;raw_rows=raw
        by_id.update({r['id']:r for r in latest})

    def refresh_proposals():
        path=data/'proposals.jsonl';latest={}
        if path.is_file():
            for line in path.read_text().splitlines(keepends=True):
                if not line.endswith(('\n','\r')):break  # An append in progress is not a complete draft.
                if not line.strip():continue
                proposal=json.loads(line);ident=proposal['id']
                if ident not in by_id:continue
                validate_proposal(proposal)
                if proposal['target_color']!=by_id[ident]['requested_modes'][0]:raise ValueError('proposal question mode differs from source prompt')
                if proposal.get('image_sha256',ident)!=ident:raise ValueError('proposal image SHA differs')
                encoded=json.dumps(proposal,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
                reference=dict(sha256=hashlib.sha256(encoded).hexdigest(),record=proposal)
                archive[reference['sha256']]=reference;latest[ident]=reference
        proposals.clear();proposals.update(latest)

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
                try:
                    with lock:
                        refresh_manifest();refresh_proposals()
                        snapshot=dict(annotations)
                        drafts={r['id']:snapshot.get(r['id']) or proposals.get(r['id'],{}).get('record',{}) for r in rows}
                        result=dict(rows=list(rows),annotations=snapshot,proposals=dict(proposals),drafts=drafts,policy=policy)
                    return self.send(result)
                except (ValueError,KeyError,TypeError,OSError) as exc:return self.send(dict(error=str(exc)),code=409)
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
                incoming=json.loads(self.rfile.read(length))
                with lock:
                    refresh_manifest();refresh_proposals();row=by_id[incoming['id']]
                    label=checked_annotation(row,incoming,vocabulary)
                    reference=incoming.get('proposal_sha256')
                    proposal=archive.get(reference) if reference is not None else None
                    if reference is not None and (proposal is None or proposal['record']['id']!=row['id']):raise ValueError('unknown displayed proposal reference')
                    label.update(reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),label_source='model_assisted_human',
                                 source_prompt=row['source_prompt'],requested_modes=row['requested_modes'],proposal_provenance=proposal)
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
    print(f'Assisted TEST review URL: http://127.0.0.1:{server.server_port}',flush=True)
    if args.open:
        import webbrowser
        threading.Timer(.5,lambda:webbrowser.open(f'http://127.0.0.1:{server.server_port}')).start()
    try:server.serve_forever()
    finally:server.server_close()


if __name__=='__main__':main()
