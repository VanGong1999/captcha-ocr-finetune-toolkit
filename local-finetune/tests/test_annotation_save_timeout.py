"""Execute the actual UI save handler against a real stalled HTTP response."""
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


class AnnotationTimeoutTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'requires Node for the browser JS handler')
    def test_editing_full_text_clears_all_character_colors(self):
        script = r'''
const fs=require('fs'), vm=require('vm'), assert=require('assert/strict');
function node(tag='div'){return {tag,value:'',textContent:'',children:[],append(x){this.children.push(x)},replaceChildren(){this.children=[]},querySelectorAll(tag){let out=[];for(const child of this.children){if(child.tag===tag)out.push(child);out.push(...child.querySelectorAll(tag));}return out}}}
const nodes={text:node('input'),colors:node('div'),target:node('select'),answer:node('strong')};
nodes.text.value='AB';nodes.target.value='all';
const scope={document:{getElementById:id=>nodes[id],createElement:tag=>node(tag)}};
vm.createContext(scope);
const source=fs.readFileSync(process.argv[1],'utf8').split('<script>')[1].split('</script>')[0];
vm.runInContext(source.slice(0,source.lastIndexOf("\nfetch('/data')")),scope);
vm.runInContext("characters(['black','red']); textChanged();",scope);
assert.deepEqual(nodes.colors.querySelectorAll('select').map(x=>x.value),['','']);
'''
        result = subprocess.run(['node', '-e', script, str(ROOT/'scripts/annotation.html')], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(shutil.which('node'), 'requires Node for the browser JS handler')
    def test_stalled_save_unlocks_controls_and_preserves_input(self):
        script = r'''
const fs=require('fs'), vm=require('vm'), http=require('http'), assert=require('assert/strict');
(async()=>{
  let requests=0, expire;
  let requestReceived;
  const received=new Promise(resolve=>{requestReceived=resolve;});
  const server=http.createServer((req,res)=>{ requests++; requestReceived(); /* intentionally no response */ });
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  const nodes={save:{disabled:false},text:{value:'A'},colors:{querySelectorAll:()=>[{value:'black'}]},
    target:{value:'all'},answer:{textContent:'A'},pending:{checked:true},msg:{textContent:''}};
  const scope={document:{getElementById:id=>nodes[id]},AbortController,
    setTimeout:fn=>{expire=fn;return 1;},clearTimeout:()=>{},
    fetch:(path,options)=>fetch(`http://127.0.0.1:${server.address().port}${path}`,options)};
  vm.createContext(scope);
  const html=fs.readFileSync(process.argv[1],'utf8');
  const source=html.split('<script>')[1].split('</script>')[0];
  vm.runInContext(source.slice(0,source.lastIndexOf("\nfetch('/data')")).replace(/\\n/g,'\n'),scope);
  let pending;
  try {
    vm.runInContext("queue=[{id:'a'},{id:'b'}];rows=queue;",scope);
    pending=vm.runInContext("save('reviewed')",scope);
    await Promise.race([received,new Promise((resolve,reject)=>setTimeout(()=>reject(Error('request not received')),1500))]);
    if(expire) expire();
    await new Promise(resolve=>setTimeout(resolve,40));
    assert.equal(vm.runInContext('saving',scope),false,'a stalled save must not leave navigation locked');
    assert.equal(nodes.save.disabled,false);
    assert.equal(nodes.text.value,'A','unsaved input must remain visible');
    assert.equal(vm.runInContext('idx',scope),0,'a timed out save must not advance');
    assert.equal(vm.runInContext('Object.keys(labels).length',scope),0,'unconfirmed save is not a human label');
    assert.ok(nodes.msg.textContent.includes('超时'));
    assert.equal(requests,1,'no automatic retry');
  } finally {
    server.closeAllConnections(); await new Promise(resolve=>server.close(resolve));
    if(pending) await pending.catch(()=>{});
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
        result = subprocess.run(['node', '-e', script, str(ROOT/'scripts/annotation.html')], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
