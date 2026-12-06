"""Temporary PNG/urllib fixtures only; never operate the real annotation service."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import shutil
import subprocess
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
try:
    import annotate_blind_test as blind
except ImportError:
    blind=None


class BlindAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        (self.root/'images').mkdir();self.dictionary=self.root/'dict.txt';self.dictionary.write_text('A\nB\n中\n')
        image=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l9sAAAAASUVORK5CYII=')
        self.ident=hashlib.sha256(image).hexdigest();(self.root/f'images/{self.ident}.png').write_bytes(image)
        self.rows=[dict(id=self.ident,image=f'images/{self.ident}.png',split='test',source_prompt='请输入黑色文字',requested_modes=['black'])]
        (self.root/'policy.json').write_text(json.dumps(dict(role='real_blind_test',training_allowed=False)))
        (self.root/'annotations.jsonl').touch()

    def write(self):
        (self.root/'manifest.json').write_text(json.dumps(self.rows,ensure_ascii=False))

    def start(self):
        self.assertIsNotNone(blind,'independent blind annotation service missing');self.write()
        server=blind.create_server(self.root,self.dictionary,0)
        thread=threading.Thread(target=lambda:server.serve_forever(poll_interval=.01),daemon=True);thread.start()
        self.addCleanup(lambda:(server.shutdown(),server.server_close(),thread.join(timeout=2)))
        self.server=server;self.url=f'http://127.0.0.1:{server.server_port}'

    def get(self,path):
        with urllib.request.urlopen(self.url+path,timeout=2) as r:return r.read()

    def post(self,payload,token=True):
        headers={'Content-Type':'application/json'}
        if token:headers['X-Annotation-Token']=self.server.annotation_token
        request=urllib.request.Request(self.url+'/label',data=json.dumps(payload).encode(),headers=headers)
        try:
            with urllib.request.urlopen(request,timeout=2) as r:return r.status,json.loads(r.read())
        except urllib.error.HTTPError as r:
            with r:return r.code,json.loads(r.read())

    def label(self,**changes):
        return dict(dict(id=self.ident,text='a中',colors=['black','red'],target_color='black',answer='a',status='reviewed'),**changes)

    def test_blind_payload_ignores_invalid_proposals_and_preserves_fixed_prompt_mode(self):
        (self.root/'proposals.jsonl').write_text('INVALID MUST NEVER READ MODEL DATA')
        (self.root/'suggestions.jsonl').write_text('INVALID MUST NEVER READ MODEL DATA')
        self.start();data=json.loads(self.get('/data'))
        self.assertEqual(set(data),{'rows','annotations','policy'})
        self.assertEqual(data['annotations'],{})
        self.assertEqual(data['rows'][0]['source_prompt'],'请输入黑色文字')
        self.assertEqual(data['rows'][0]['requested_modes'],['black'])
        self.assertNotIn('text',data['rows'][0]);self.assertEqual(self.get('/image/'+self.ident),(self.root/self.rows[0]['image']).read_bytes())

    def test_rejects_train_duplicate_id_wrong_sha_and_model_truth_manifest(self):
        self.assertIsNotNone(blind,'independent blind annotation service missing')
        original=dict(self.rows[0])
        cases=[[dict(original,split='train')],[original,original],[dict(original,id='0'*64)],[dict(original,text='MODEL')],[dict(original,requested_modes=['all'])]]
        for rows in cases:
            with self.subTest(rows=rows):
                self.rows=rows;self.write()
                with self.assertRaises(ValueError):blind.create_server(self.root,self.dictionary,0)

    def test_save_requires_complete_explicit_colors_fixed_mode_and_csrf(self):
        self.start()
        for label in [self.label(colors=['black','']),self.label(colors=['black']),self.label(target_color='all',answer='a中')]:
            self.assertEqual(self.post(label)[0],400)
        self.assertEqual(self.post(self.label(),token=False)[0],403)
        self.assertEqual((self.root/'annotations.jsonl').read_text(),'')
        code,data=self.post(self.label());self.assertEqual(code,200)
        self.assertEqual(data['annotation']['text'],'A中');self.assertEqual(data['annotation']['answer'],'A')

    def test_append_only_history_retains_edits_and_unreadable_without_guess(self):
        self.start();self.assertEqual(self.post(self.label())[0],200)
        self.assertEqual(self.post(self.label(colors=['red','black'],answer='中'))[0],200)
        self.assertEqual(self.post(self.label(status='unreadable',text='',colors=[],answer=''))[0],200)
        history=[json.loads(line) for line in (self.root/'annotations.jsonl').read_text().splitlines()]
        self.assertEqual([r['status'] for r in history],['reviewed','reviewed','unreadable'])
        self.assertEqual(history[0]['answer'],'A');self.assertEqual(history[1]['answer'],'中')
        self.assertEqual(json.loads(self.get('/data'))['annotations'][self.ident]['status'],'unreadable')
        self.assertTrue(all(r['label_source']=='human' for r in history))

    def test_concurrent_saves_append_whole_events_and_memory_matches_durable_history(self):
        self.start()
        texts=['A','B','AB','BA']
        with ThreadPoolExecutor(max_workers=4) as executor:
            results=list(executor.map(lambda text:self.post(self.label(text=text,colors=['black']*len(text),answer=text)),texts))
        self.assertTrue(all(code==200 for code,_ in results))
        events=[json.loads(line) for line in (self.root/'annotations.jsonl').read_text().splitlines()]
        self.assertEqual(len(events),4);self.assertEqual({event['text'] for event in events},set(texts))
        self.assertEqual(json.loads(self.get('/data'))['annotations'][self.ident],events[-1])

    def test_all_prompt_retains_red_character_and_cannot_be_changed_to_black(self):
        self.rows[0].update(source_prompt='请输入验证码文字',requested_modes=['all']);self.start()
        self.assertEqual(self.post(self.label())[0],400)
        code,data=self.post(self.label(target_color='all',answer='a中'));self.assertEqual(code,200)
        self.assertEqual(data['annotation']['answer'],'A中')

    @unittest.skipUnless(shutil.which('node'),'requires Node for actual UI timeout handler')
    def test_ui_timeout_retains_input_reenables_buttons_and_prev_next_work(self):
        self.assertIsNotNone(blind,'independent blind annotation service missing')
        script=r"""
const fs=require('fs'),vm=require('vm'),http=require('http'),assert=require('assert/strict');
(async()=>{
 let expire,received;
 const arrived=new Promise(resolve=>received=resolve);
 const server=http.createServer((req,res)=>received());
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 function node(tag='div'){
  return {tag,value:'',textContent:'',disabled:false,children:[],append(x){this.children.push(x)},replaceChildren(){this.children=[]},querySelectorAll(tag){let out=[];for(const child of this.children){if(child.tag===tag)out.push(child);out.push(...child.querySelectorAll(tag));}return out}};
 }
 const nodes={};const document={getElementById:id=>nodes[id]||(nodes[id]=node()),createElement:tag=>node(tag)};
 const scope={document,AbortController,setTimeout:fn=>{expire=fn;return 1},clearTimeout:()=>{},fetch:(path,options)=>fetch(`http://127.0.0.1:${server.address().port}${path}`,options)};
 vm.createContext(scope);
 let source=fs.readFileSync(process.argv[1],'utf8').split('<script>')[1].split('</script>')[0];
 source=source.slice(0,source.lastIndexOf("\nfetch('/data')")).replace('TOKEN_PLACEHOLDER',JSON.stringify('fixture'));
 vm.runInContext(source,scope);
 vm.runInContext("rows=[{id:'a',source_prompt:'请输入验证码文字',requested_modes:['all']},{id:'b',source_prompt:'请输入黑色文字',requested_modes:['black']}];show();",scope);
 document.getElementById('text').value='A中';vm.runInContext('characters()',scope);
 assert.deepEqual(document.getElementById('colors').querySelectorAll('select').map(x=>x.value),['','']);
 assert.equal(document.getElementById('save').disabled,true);
 vm.runInContext('allBlack()',scope);
 assert.deepEqual(document.getElementById('colors').querySelectorAll('select').map(x=>x.value),['black','black']);
 let pending;
 try{
  pending=vm.runInContext("save('reviewed')",scope);
  await Promise.race([arrived,new Promise((_,reject)=>setTimeout(()=>reject(Error('no request')),1500))]);
  expire();await new Promise(resolve=>setTimeout(resolve,40));
  assert.equal(vm.runInContext('saving',scope),false);assert.equal(vm.runInContext('idx',scope),0);
  assert.equal(document.getElementById('text').value,'A中');assert.ok(document.getElementById('msg').textContent.includes('超时'));
  for(const id of ['save','skip','prev','next','allBlack','text'])assert.equal(document.getElementById(id).disabled,false);
  assert.equal(vm.runInContext('Object.keys(annotations).length',scope),0);
  vm.runInContext('move(1)',scope);assert.equal(vm.runInContext('idx',scope),1);
  vm.runInContext('move(-1)',scope);assert.equal(vm.runInContext('idx',scope),0);assert.equal(document.getElementById('text').value,'A中');
 }finally{server.closeAllConnections();await new Promise(resolve=>server.close(resolve));if(pending)await pending.catch(()=>{});}
})().catch(error=>{console.error(error);process.exitCode=1});
"""
        result=subprocess.run(['node','-e',script,str(blind.HTML_PATH)],capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_empty_manifest_serves_ready_ui_and_navigation_resources(self):
        self.rows=[];self.start();self.assertEqual(json.loads(self.get('/data'))['rows'],[])
        html=self.get('/').decode()
        self.assertIn('待采集真实图片',html);self.assertIn('请选择',html);self.assertIn('全部黑色',html)
        self.assertIn('上一张',html);self.assertIn('下一张',html);self.assertNotIn('TOKEN_PLACEHOLDER',html)


if __name__=='__main__':unittest.main()
