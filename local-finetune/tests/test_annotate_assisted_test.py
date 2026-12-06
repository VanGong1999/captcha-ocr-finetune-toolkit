"""Isolated HTTP fixtures for model-assisted TEST review; no model is loaded."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
try:
    import annotate_assisted_test as assisted
except ImportError:
    assisted=None


class AssistedReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        (self.root/'images').mkdir();self.dictionary=self.root/'dict.txt';self.dictionary.write_text('A\nB\n中\n')
        (self.root/'policy.json').write_text(json.dumps(dict(role='real_model_assisted_test',training_allowed=False)))
        (self.root/'annotations.jsonl').touch();self.rows=[];self.add_row()

    def add_row(self):
        image=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l9sAAAAASUVORK5CYII=')+bytes([len(self.rows)])
        ident=hashlib.sha256(image).hexdigest();(self.root/f'images/{ident}.png').write_bytes(image)
        row=dict(id=ident,image=f'images/{ident}.png',split='test',source_prompt='请输入黑色文字',requested_modes=['black'])
        self.rows.append(row);self.publish();return row

    def publish(self):
        temp=self.root/'manifest.tmp';temp.write_text(json.dumps(self.rows,ensure_ascii=False));os.replace(temp,self.root/'manifest.json')

    def proposal(self,text='A中',colors=None):
        return dict(id=self.rows[0]['id'],text=text,colors=colors or ['black','red'],target_color='black',answer=text[0],
                    pipeline_answer='B',status='suggested',weights_sha256='model-evidence',unknown_extra={'opaque':'read-only'})

    def write_proposal(self,proposal):
        with (self.root/'proposals.jsonl').open('a') as f:f.write(json.dumps(proposal,ensure_ascii=False)+'\n')

    def start(self):
        self.assertIsNotNone(assisted,'independent assisted review service missing')
        server=assisted.create_server(self.root,self.dictionary,0);self.server=server
        thread=threading.Thread(target=lambda:server.serve_forever(poll_interval=.01),daemon=True);thread.start()
        self.addCleanup(lambda:(server.shutdown(),server.server_close(),thread.join(timeout=2)))
        self.url=f'http://127.0.0.1:{server.server_port}'

    def request(self,path='/data',label=None):
        request=urllib.request.Request(self.url+path)
        if label is not None:request=urllib.request.Request(self.url+'/label',data=json.dumps(label).encode(),headers={'X-Annotation-Token':self.server.annotation_token,'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request,timeout=2) as r:return r.status,json.loads(r.read())
        except urllib.error.HTTPError as r:
            with r:return r.code,json.loads(r.read())

    def label(self,ref=None,**updates):
        return dict(dict(id=self.rows[0]['id'],text='A中',colors=['black','red'],target_color='black',answer='A',status='reviewed',proposal_sha256=ref),**updates)

    def test_suggested_draft_never_creates_human_history_and_answers_are_separate(self):
        self.write_proposal(self.proposal());self.start();code,data=self.request();self.assertEqual(code,200)
        self.assertEqual(data['drafts'][self.rows[0]['id']]['status'],'suggested')
        prop=data['proposals'][self.rows[0]['id']]['record'];self.assertEqual((prop['answer'],prop['pipeline_answer']),('A','B'))
        self.assertEqual(data['annotations'],{});self.assertEqual((self.root/'annotations.jsonl').read_text(),'')

    def test_save_keeps_seen_proposal_provenance_and_human_always_wins(self):
        original=self.proposal();self.write_proposal(original);self.start();data=self.request()[1]
        ref=data['proposals'][self.rows[0]['id']]['sha256']
        self.write_proposal(self.proposal('B中'));self.request()  # New latest model draft while a human edits the old one.
        code,saved=self.request(label=self.label(ref));self.assertEqual(code,200)
        label=saved['annotation'];self.assertEqual(label['label_source'],'model_assisted_human')
        self.assertEqual(label['proposal_provenance']['record'],original)
        self.assertEqual(label['proposal_provenance']['sha256'],ref)
        self.assertEqual(self.request()[1]['drafts'][self.rows[0]['id']]['text'],'A中')
        self.assertEqual(len((self.root/'annotations.jsonl').read_text().splitlines()),1)

    def test_fixed_mode_and_incomplete_colors_are_rejected_manual_no_draft_is_allowed(self):
        self.start()
        for bad in (self.label(colors=['black']),self.label(target_color='all',answer='A中')):
            self.assertEqual(self.request(label=bad)[0],400)
        code,data=self.request(label=self.label());self.assertEqual(code,200)
        self.assertIsNone(data['annotation']['proposal_provenance'])

    def test_manifest_can_only_append_and_new_proposals_do_not_reset_humans(self):
        self.start();self.assertEqual(self.request(label=self.label())[0],200)
        second=self.add_row();self.write_proposal(dict(self.proposal(),id=second['id']))
        code,data=self.request();self.assertEqual(code,200);self.assertEqual(len(data['rows']),2)
        self.assertIn(self.rows[0]['id'],data['annotations'])
        old=[dict(r) for r in self.rows]
        for changed in ([old[1],old[0]],[old[0]], [dict(old[0],source_prompt='请输入红色文字',requested_modes=['red']),old[1]]):
            self.rows=changed;self.publish();self.assertEqual(self.request()[0],409)
        self.rows=old;self.publish();self.assertEqual(self.request()[0],200)

    def run_ui_scenario(self,scenario):
        """Execute the shipped JavaScript; only DOM and HTTP boundaries are fixtures."""
        self.assertIsNotNone(assisted,'independent assisted review service missing')
        script=r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
function node(tag='div'){return {tag,value:'',textContent:'',disabled:false,children:[],append(x){this.children.push(x)},replaceChildren(){this.children=[]},querySelectorAll(tag){let a=[];for(const x of this.children){if(x.tag===tag)a.push(x);a.push(...x.querySelectorAll(tag));}return a}}}
const nodes={},document={getElementById:id=>nodes[id]||(nodes[id]=node()),createElement:node};
const row=id=>({id,source_prompt:'请输入黑色文字',requested_modes:['black']});
const human=(id,status='reviewed')=>({id,text:'A',colors:['black'],status,reviewed_at:'2026-12-01T22:00:00Z',proposal_provenance:null});
const prop=(id,sha,text='A中')=>({sha256:sha,record:{id,text,colors:['black','red'],answer:text[0],pipeline_answer:sha,status:'suggested'}});
let data={rows:[],annotations:{},proposals:{}},posted=[],reply='ok',release;
const scope={document,AbortController,setTimeout:()=>1,clearTimeout:()=>{},fetch:async(path,options)=>{
 if(path==='/data')return {ok:true,json:async()=>data};
 assert.equal(path,'/label');const label=JSON.parse(options.body);posted.push(label);
 if(reply==='held')await new Promise(resolve=>release=resolve);
 if(reply==='error')return {ok:false,json:async()=>({error:'fixture failure'})};
 return {ok:true,json:async()=>({ok:true,annotation:{...label,reviewed_at:'2026-12-01T23:00:00Z',proposal_provenance:label.proposal_sha256?{sha256:label.proposal_sha256,record:{...prop(label.id,label.proposal_sha256).record}}:null}})};
}};
vm.createContext(scope);
let source=fs.readFileSync(process.argv[1],'utf8').split('<script>')[1].split('</script>')[0];
source=source.slice(0,source.lastIndexOf('\nrefreshQueue();')).replace('TOKEN_PLACEHOLDER',JSON.stringify('fixture'));
vm.runInContext(source,scope);
const run=code=>vm.runInContext(code,scope),current=()=>run('rows[idx]?.id');
(async()=>{
"""+scenario+r"""
})().catch(error=>{console.error(error);process.exitCode=1});
"""
        result=subprocess.run(['node','-e',script,str(assisted.HTML_PATH)],capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    @unittest.skipUnless(shutil.which('node'),'requires Node to execute the actual UI')
    def test_js_initial_load_resumes_first_unrecorded_and_keeps_history_navigation(self):
        self.run_ui_scenario(r"""
data={rows:['a','b','c','d'].map(row),annotations:{a:human('a'),b:human('b','unreadable')},proposals:{c:prop('c','pending-model')}};
await run('refreshQueue()');
assert.equal(current(),'c','initial load must skip both reviewed and unreadable human history');
assert.match(nodes.resumePending.textContent,/继续未审核.*2/);
run('move(-1)');assert.equal(current(),'b');assert.match(nodes.state.textContent,/无法辨认/);
run('move(-1)');assert.equal(current(),'a');
run('move(1);move(1);move(1)');assert.equal(current(),'d','history navigation must include every row');
data.rows.push(row('e'));await run('refreshQueue()');assert.equal(current(),'d','refresh must not autojump from untouched current inputs');
assert.match(nodes.resumePending.textContent,/继续未审核.*3/);
run('continueUnreviewed()');assert.equal(current(),'c');
assert.equal(posted.length,0,'continuing and history navigation never save');
""")

    @unittest.skipUnless(shutil.which('node'),'requires Node to execute the actual UI')
    def test_js_continue_preserves_dirty_text_colors_and_exact_old_proposal(self):
        self.run_ui_scenario(r"""
const old=prop('a','old-model');
data={rows:['a','b'].map(row),annotations:{a:{...human('a'),proposal_provenance:old}},proposals:{a:old,b:prop('b','other-model')}};
await run('refreshQueue()');run('move(-1)');
nodes.text.value='B中';run('textChanged();allBlack()');
assert.deepEqual(nodes.colors.querySelectorAll('select').map(x=>x.value),['black','black']);
run("allColor('yellow')");assert.deepEqual(nodes.colors.querySelectorAll('select').map(x=>x.value),['yellow','yellow']);
nodes.colors.querySelectorAll('select')[1].value='blue';nodes.colors.querySelectorAll('select')[1].onchange();
data={...data,rows:[...data.rows,row('c')],proposals:{a:prop('a','new-model','中A'),b:prop('b','other-model')}};
await run('refreshQueue()');assert.equal(current(),'a');assert.equal(nodes.text.value,'B中');
run('continueUnreviewed()');assert.equal(current(),'b');
run('move(-1)');assert.equal(current(),'a');assert.equal(nodes.text.value,'B中');
assert.deepEqual(nodes.colors.querySelectorAll('select').map(x=>x.value),['yellow','blue']);
assert.equal(run('activeProposalRef'),'old-model');assert.ok(nodes.pipelineAnswer.textContent.endsWith('old-model'));
reply='error';await run("save('reviewed')");
assert.equal(current(),'a');assert.equal(nodes.resumePending.disabled,false);assert.equal(nodes.text.value,'B中');
assert.deepEqual(nodes.colors.querySelectorAll('select').map(x=>x.value),['yellow','blue']);
assert.equal(posted[0].proposal_sha256,'old-model');assert.match(nodes.msg.textContent,/失败/);
run('continueUnreviewed();move(-1)');assert.equal(nodes.text.value,'B中');assert.equal(run('activeProposalRef'),'old-model');
reply='held';const pending=run("save('reviewed')");assert.equal(nodes.resumePending.disabled,true);
await run('refreshQueue()');assert.equal(nodes.resumePending.disabled,true,'refresh must not re-enable continue during a save');
run('continueUnreviewed()');assert.equal(current(),'a','continue must be blocked while saving');
release();await pending;assert.equal(current(),'b');assert.equal(nodes.resumePending.disabled,false);
""")

    @unittest.skipUnless(shutil.which('node'),'requires Node to execute the actual UI')
    def test_js_save_advances_to_unrecorded_wraps_and_stays_when_all_recorded(self):
        self.run_ui_scenario(r"""
data={rows:['a','b','c','d'].map(row),annotations:{b:human('b'),d:human('d','unreadable')},proposals:{a:prop('a','a-model'),c:prop('c','c-model')}};
await run('refreshQueue()');assert.equal(current(),'a');run('move(1);move(1)');assert.equal(current(),'c');
await run("save('unreadable')");assert.equal(current(),'a','save must wrap and skip human records');assert.equal(posted[0].status,'unreadable');
assert.match(nodes.resumePending.textContent,/继续未审核.*1/);
await run("save('reviewed')");assert.equal(current(),'a','last save must stay on the saved row');
assert.match(nodes.msg.textContent,/全部.*记录/);assert.match(nodes.resumePending.textContent,/继续未审核.*0/);
run('move(1)');assert.equal(current(),'b');run('continueUnreviewed()');assert.equal(current(),'b');assert.match(nodes.msg.textContent,/全部.*记录/);
data.rows.push(row('e'));await run('refreshQueue()');assert.equal(current(),'b','new append must wait for explicit navigation');
run('continueUnreviewed()');assert.equal(current(),'e');assert.match(nodes.resumePending.textContent,/继续未审核.*1/);
""")

    @unittest.skipUnless(shutil.which('node'),'requires Node to execute the actual UI')
    def test_js_empty_queue_then_initial_append_and_all_recorded_initial_load(self):
        self.run_ui_scenario(r"""
await run('refreshQueue()');assert.equal(nodes.workspace.hidden,true);assert.match(nodes.resumePending.textContent,/继续未审核.*0/);
data={rows:['a','b'].map(row),annotations:{a:human('a')},proposals:{}};
await run('refreshQueue()');assert.equal(current(),'b');assert.equal(nodes.workspace.hidden,false);
run('rows=[];annotations={};idx=0');data.annotations.b=human('b','unreadable');
await run('refreshQueue()');assert.equal(current(),'a');assert.match(nodes.msg.textContent,/全部.*记录/);
""")

    @unittest.skipUnless(shutil.which('node'),'requires Node to execute the actual UI')
    def test_js_refresh_preserves_edit_and_next_uses_latest_draft(self):
        self.assertIsNotNone(assisted,'independent assisted review service missing')
        script=r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
function node(tag='div'){return {tag,value:'',textContent:'',disabled:false,children:[],append(x){this.children.push(x)},replaceChildren(){this.children=[]},querySelectorAll(tag){let a=[];for(const x of this.children){if(x.tag===tag)a.push(x);a.push(...x.querySelectorAll(tag));}return a}}}
const nodes={},document={getElementById:id=>nodes[id]||(nodes[id]=node()),createElement:node};
const prop=(text,colors,answer,sha)=>({sha256:sha,record:{id:'a',text,colors,answer,pipeline_answer:sha==='old'?'OLD':sha==='new'?'NEW':'SECOND',status:'suggested'}});
const a={id:'a',source_prompt:'请输入黑色文字',requested_modes:['black']},b={...a,id:'b'};
let data={rows:[a],annotations:{},proposals:{a:prop('A中',['black','red'],'A','old')}};
let posted=null;const oldRecord=data.proposals.a.record;
const scope={document,AbortController,setTimeout:()=>1,clearTimeout:()=>{},fetch:async(path,options)=>{
 if(path==='/label'){posted=JSON.parse(options.body);return {ok:true,json:async()=>({ok:true,annotation:{...posted,reviewed_at:'2026-12-01T22:59:00Z',proposal_provenance:posted.proposal_sha256?{sha256:posted.proposal_sha256,record:oldRecord}:null}})};}
 assert.equal(path,'/data');return {ok:true,json:async()=>data};
}};
vm.createContext(scope);
let source=fs.readFileSync(process.argv[1],'utf8').split('<script>')[1].split('</script>')[0];
source=source.slice(0,source.lastIndexOf('\nrefreshQueue();')).replace('TOKEN_PLACEHOLDER',JSON.stringify('fixture'));
vm.runInContext(source,scope);
(async()=>{
 await vm.runInContext('refreshQueue()',scope);
 assert.equal(nodes.text.value,'A中');assert.ok(nodes.draftAnswer.textContent.includes('A'));assert.ok(nodes.pipelineAnswer.textContent.includes('OLD'));
 nodes.text.value='B中';vm.runInContext('textChanged();allBlack()',scope);
 data={rows:[a,b],annotations:{},proposals:{a:prop('AB',['red','red'],'','new'),b:prop('中A',['red','black'],'A','second')}};
 await vm.runInContext('refreshQueue()',scope);
 assert.equal(vm.runInContext('idx',scope),0);assert.equal(nodes.text.value,'B中');
 assert.deepEqual(nodes.colors.querySelectorAll('select').map(x=>x.value),['black','black']);
 assert.equal(vm.runInContext('activeProposalRef',scope),'old');assert.equal(vm.runInContext('Object.keys(annotations).length',scope),0);
 vm.runInContext('move(1)',scope);assert.equal(nodes.text.value,'中A');assert.equal(vm.runInContext('activeProposalRef',scope),'second');
 vm.runInContext('move(-1)',scope);assert.equal(nodes.text.value,'B中');assert.equal(vm.runInContext('activeProposalRef',scope),'old');
 assert.ok(nodes.draftAnswer.textContent.endsWith('A'),'dirty old draft must display the old color-derived answer');
 assert.ok(nodes.pipelineAnswer.textContent.endsWith('OLD'),'sidebar must display the actual referenced old pipeline branch');
 await vm.runInContext("save('reviewed')",scope);assert.equal(posted.proposal_sha256,'old');assert.equal(posted.text,'B中');
 vm.runInContext('move(-1)',scope);assert.ok(nodes.pipelineAnswer.textContent.endsWith('OLD'),'saved human provenance must keep the referenced proposal sidebar');
 data={rows:[a,b],annotations:{a:{id:'a',text:'A',colors:['red'],status:'reviewed',reviewed_at:'2026-12-01T23:00:00Z'}},proposals:data.proposals};
 await vm.runInContext('refreshQueue()',scope);assert.equal(nodes.text.value,'B中');
 vm.runInContext('drafts={};show()',scope);assert.equal(nodes.text.value,'A');assert.ok(nodes.pipelineAnswer.textContent.endsWith('暂无'),'a manual human annotation without proposal provenance must not borrow the latest model sidebar');
 vm.runInContext("annotations.a={id:'a',text:'B',colors:['black'],status:'reviewed',reviewed_at:'2026-12-01T23:00:02Z'}",scope);
 data.annotations.a={id:'a',text:'A',colors:['red'],status:'reviewed',reviewed_at:'2026-12-01T23:00:01Z'};
 await vm.runInContext('refreshQueue()',scope);vm.runInContext('show()',scope);assert.equal(nodes.text.value,'B','late refresh must not replace a newer confirmed human save');
 const c={...a,id:'c'};vm.runInContext("rows.push({id:'c',source_prompt:'请输入黑色文字',requested_modes:['black']});idx=2;show()",scope);
 nodes.text.value='A中';vm.runInContext('textChanged();allBlack()',scope);assert.equal(vm.runInContext('activeProposalRef',scope),null);
 const late=prop('B中',['black','red'],'B','late-manual');late.record.id='c';
 data={rows:[a,b,c],annotations:data.annotations,proposals:{...data.proposals,c:late}};
 await vm.runInContext('refreshQueue()',scope);vm.runInContext('move(-1);move(1)',scope);
 assert.equal(nodes.text.value,'A中');assert.equal(vm.runInContext('activeProposalRef',scope),null);
 assert.ok(nodes.draftAnswer.textContent.endsWith('暂无'));assert.ok(nodes.pipelineAnswer.textContent.endsWith('暂无'),'independent manual input must not borrow a newly arrived model branch');
 await vm.runInContext("save('reviewed')",scope);assert.equal(posted.proposal_sha256,null);
 assert.equal(vm.runInContext('rows[idx].id',scope),'b','save should wrap to the remaining unrecorded row');
 vm.runInContext('move(1)',scope);assert.equal(vm.runInContext('rows[idx].id',scope),'c');
 assert.ok(nodes.pipelineAnswer.textContent.endsWith('暂无'),'saved independent manual history must not borrow a newly arrived model branch');
})().catch(error=>{console.error(error);process.exitCode=1});
"""
        result=subprocess.run(['node','-e',script,str(assisted.HTML_PATH)],capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    @unittest.skipUnless(shutil.which('node'),'requires Node for real HTTP timeout')
    def test_actual_js_timeout_restores_navigation_and_keeps_input(self):
        self.assertIsNotNone(assisted,'independent assisted review service missing')
        script=r"""
const fs=require('fs'),vm=require('vm'),http=require('http'),assert=require('assert/strict');
(async()=>{
 let expire,received;const arrived=new Promise(resolve=>received=resolve);
 const server=http.createServer((req,res)=>received());await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 function node(tag='div'){return {tag,value:'',textContent:'',disabled:false,children:[],append(x){this.children.push(x)},replaceChildren(){this.children=[]},querySelectorAll(tag){let a=[];for(const x of this.children){if(x.tag===tag)a.push(x);a.push(...x.querySelectorAll(tag));}return a}}}
 const nodes={},document={getElementById:id=>nodes[id]||(nodes[id]=node()),createElement:node};
 const scope={document,AbortController,setTimeout:fn=>{expire=fn;return 1},clearTimeout:()=>{},fetch:(path,options)=>fetch(`http://127.0.0.1:${server.address().port}${path}`,options)};
 vm.createContext(scope);let source=fs.readFileSync(process.argv[1],'utf8').split('<script>')[1].split('</script>')[0];source=source.slice(0,source.lastIndexOf('\nrefreshQueue();')).replace('TOKEN_PLACEHOLDER',JSON.stringify('fixture'));vm.runInContext(source,scope);
 vm.runInContext("rows=[{id:'a',source_prompt:'请输入验证码文字',requested_modes:['all']},{id:'b',source_prompt:'请输入黑色文字',requested_modes:['black']}];show();",scope);
 document.getElementById('text').value='A中';vm.runInContext('textChanged();allBlack()',scope);
 let pending;
 try{
  pending=vm.runInContext("save('reviewed')",scope);
  assert.equal(nodes.resumePending.disabled,true);vm.runInContext('continueUnreviewed()',scope);assert.equal(vm.runInContext('idx',scope),0);
  await Promise.race([arrived,new Promise((_,reject)=>setTimeout(()=>reject(Error('no request')),1500))]);expire();await new Promise(resolve=>setTimeout(resolve,40));
  assert.equal(vm.runInContext('saving',scope),false);assert.equal(vm.runInContext('idx',scope),0);assert.equal(nodes.text.value,'A中');assert.ok(nodes.msg.textContent.includes('超时'));
  for(const id of ['save','skip','prev','next','resumePending','allBlack','text'])assert.equal(nodes[id].disabled,false);
  assert.equal(vm.runInContext('Object.keys(annotations).length',scope),0);vm.runInContext('move(1);move(-1)',scope);assert.equal(nodes.text.value,'A中');
 }finally{server.closeAllConnections();await new Promise(resolve=>server.close(resolve));if(pending)await pending.catch(()=>{});}
})().catch(error=>{console.error(error);process.exitCode=1});
"""
        result=subprocess.run(['node','-e',script,str(assisted.HTML_PATH)],capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_empty_collection_queue_and_later_append(self):
        self.rows=[];self.publish();self.start();self.assertEqual(self.request()[1]['rows'],[])
        self.add_row();self.assertEqual(len(self.request()[1]['rows']),1)


if __name__=='__main__':unittest.main()
