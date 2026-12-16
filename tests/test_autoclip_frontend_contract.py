"""Exercise the actual host adapter with fault-injected HTTP outcomes; no providers."""
import os,subprocess,shutil
from pathlib import Path
import pytest
pytestmark=pytest.mark.skipif(os.getenv('PORTAL_BROWSER_TESTS')!='1',reason='Existing dedicated portal gate installs the isolated frontend build dependencies')

def test_unknown_export_acknowledgements_require_the_exact_admitted_job(tmp_path):
    node=shutil.which('node')
    if not node:pytest.skip('Node installed by frontend CI gate')
    root=Path(__file__).resolve().parents[1]
    harness=tmp_path/'adapter.cjs'
    harness.write_text(r"""
const assert=require('node:assert/strict'),vm=require('node:vm'),path=require('node:path');
const root=process.argv[2];const esbuild=require(require.resolve('esbuild',{paths:[path.join(root,'studio_frontend'),...(process.env.NODE_PATH||'').split(path.delimiter).filter(Boolean)]}));
(async()=>{
const built=await esbuild.build({entryPoints:[path.join(root,'autoclip_components/upstream_studio/frontend/src/features/studio/api.ts')],bundle:true,write:false,format:'cjs',platform:'node'});
const sandbox={module:{exports:{}},exports:{},console,URLSearchParams,crypto:{randomUUID:()=> 'save-correlation'},window:{RippedEngineConfig:{base:'/api/ripped-shorts/review/isolated/clip/existing:short:1/engine',scope:'scope',readonly:false,frozen:false}}};
vm.runInNewContext(built.outputFiles[0].text,sandbox);const api=sandbox.module.exports.studioApi;
assert.equal(api.compatibleSource('scope','retained'),api.source('scope'),'Readiness must not reload unchanged retained footage');
const draft={id:'draft',revision:2};let calls=[];
const workspace=(id)=>({drafts:[draft],jobs:[{job_id:id,draft_id:'draft',revision:2,status:'completed'}]});
sandbox.fetch=async(url,options)=>{calls.push(options.method);return options.method==='POST'?{ok:false,status:409,json:async()=>({detail:'Approval or source gate blocked'})}:{ok:true,json:async()=>workspace('media-unrelated')};};
await assert.rejects(()=>api.export('scope','draft',2,draft),/gate blocked/);assert.deepEqual(calls,['POST']);
calls=[];sandbox.fetch=async(url,options)=>{calls.push(options.method);if(options.method==='POST')throw Error('Interrupted response');return {ok:true,json:async()=>workspace('media-unrelated')};};
await assert.rejects(()=>api.export('scope','draft',2,draft),/Interrupted/);assert.deepEqual(calls,['POST','GET']);
calls=[];sandbox.fetch=async(url,options)=>{calls.push(options.method);if(options.method==='POST')return{ok:false,status:502,json:async()=>({detail:'Interrupted after commit'})};return{ok:true,json:async()=>workspace('actual-admitted-job')};};
assert.equal((await api.export('scope','draft',2,draft)).job_id,'actual-admitted-job');assert.deepEqual(calls,['POST','GET']);
calls=[];sandbox.fetch=async(url,options)=>{calls.push(options.method);if(options.method==='PUT')throw Error('Lost save acknowledgement');return{ok:true,json:async()=>({drafts:[draft],jobs:[],ripped_save_receipt:'save-correlation'})};};
assert.equal((await api.save('scope',draft)).revision,2);assert.deepEqual(calls,['PUT','GET']);
// Source preparation uses the same API/status authority even after a lost ack.
sandbox.window.RippedEngineConfig.sourceAvailable=false;calls=[];
sandbox.fetch=async(url,options)=>{calls.push(options.method);return {ok:true,json:async()=>({status:options.method==='POST'?'running':'completed',version:'retained'})};};
assert.equal((await api.preparePreview('scope',false)).status,'running');
assert.equal(sandbox.window.RippedEngineConfig.sourceAvailable,false);
assert.equal((await api.previewStatus('scope')).status,'completed');
assert.equal(sandbox.window.RippedEngineConfig.sourceAvailable,true);assert.deepEqual(calls,['POST','GET']);
sandbox.window.RippedEngineConfig.sourceAvailable=false;calls=[];
sandbox.fetch=async(url,options)=>{calls.push(options.method);if(options.method==='POST')throw Error('Lost preparation response');return {ok:true,json:async()=>({status:'completed',version:'retained'})};};
await assert.rejects(()=>api.preparePreview('scope',false),/Lost preparation/);
await api.previewStatus('scope');assert.equal(sandbox.window.RippedEngineConfig.sourceAvailable,true);assert.deepEqual(calls,['POST','GET']);
console.log('Exact admitted export, known rejection and lost save acknowledgement contracts passed');
})().catch(e=>{console.error(e);process.exitCode=1});
""",encoding='utf-8')
    result=subprocess.run([node,str(harness),str(root)],capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stdout+result.stderr
