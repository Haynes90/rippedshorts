"""Owner-session startup and truthful gallery regressions; no production actions."""
import copy
import json
import shutil
import subprocess
import pytest
from test_editorial_framing_review import review
from test_finished_clip_review import render_fixture,read_state


def node(tmp_path,body):
    if not shutil.which('node'):pytest.skip('Node required for player interaction regression')
    from mobile_review_ui import SCRIPT
    script=SCRIPT.removeprefix('<script>').removesuffix('</script>')
    p=tmp_path/'player.cjs';p.write_text(body[0]+script+body[1],encoding='utf-8')
    run=subprocess.run(['node',str(p)],capture_output=True,text=True)
    assert run.returncode==0,run.stderr


def test_saved_owner_position_never_seeks_automatically_during_metadata(tmp_path):
    node(tmp_path,('''
const assert=require('node:assert/strict');let seeks=0;const saved=new Map([['ripped-position:owner:a:v','12']]);
const localStorage={getItem:k=>saved.get(k)||'',setItem:(k,v)=>saved.set(k,v)};
const TOKEN='owner',INITIAL={request_id:'r'},state={};
const video={readyState:1,duration:30,addEventListener(){},get currentTime(){return 0},set currentTime(v){seeks++;throw new Error('Not seekable yet')}};
const resume={hidden:true,textContent:''},card={dataset:{asset:'a',mediaRevision:'v'},addEventListener(){},scrollIntoView(){},querySelector:s=>s==='[data-resume-preview]'?resume:null,querySelectorAll:()=>[video]};
const document={readyState:'loading',addEventListener(){},getElementById:()=>null,querySelector:s=>card,querySelectorAll:s=>s==='.clip-card'?[card]:[]};
const requestAnimationFrame=f=>f();const window={addEventListener(){}};
''','''
initializeMobileReview();assert.equal(seeks,0,'Opening a gallery must not force a saved seek before native playback');
assert.equal(saved.get('ripped-position:owner:a:v'),'12');assert.equal(resume.hidden,false);
'''))


def test_explicit_restart_recovers_player_without_owner_or_network_writes(tmp_path):
    node(tmp_path,('''
const assert=require('node:assert/strict');const TOKEN='owner',INITIAL={},state={};
const document={readyState:'loading',addEventListener(){}};let loads=0,plays=0;
const saved=new Map();const localStorage={getItem:k=>saved.get(k),setItem:(k,v)=>saved.set(k,v)};
const owner={caption:'Exact owner words 🌱',decision:{choice:'pending_owner_review',version:2}};const before=JSON.stringify(owner);
const video={currentTime:12,paused:true,pause(){this.paused=true},load(){loads++;this.currentTime=0},play(){plays++;return Promise.reject({name:'NotAllowedError'})}};
const status={textContent:''},card={dataset:{asset:'a',mediaRevision:'v'},querySelector:()=>null};
function clipParts(){return {card,video,status}}function updateClipControls(){}
function fetch(){throw new Error('Player recovery must never submit an owner action')}
''','''
(async()=>{await restartReviewPreview('a');assert.equal(loads,1);assert.equal(plays,1);
assert.equal(JSON.stringify(owner),before);assert.match(card.dataset.playerMessage,/Play|audio/i);
})().catch(e=>{console.error(e);process.exitCode=1});
'''))


def test_resume_requires_available_seek_range_and_preserves_saved_progress(tmp_path):
    node(tmp_path,('''
const assert=require('node:assert/strict');const TOKEN='owner',INITIAL={},state={};
const document={readyState:'loading',addEventListener(){}};const saved=new Map([['ripped-position:owner:a:v','12']]);
const localStorage={getItem:k=>saved.get(k),setItem:(k,v)=>saved.set(k,v)};let seeks=0,plays=0;
const video={readyState:1,duration:30,seekable:{length:0,start:()=>0,end:()=>30},set currentTime(v){seeks++;this.position=v},play(){plays++;return Promise.resolve()}};
const card={dataset:{asset:'a',mediaRevision:'v'}},status={textContent:''};
function clipParts(){return {card,video,status}}function updateClipControls(){}
''','''
(async()=>{await resumeReviewPreview('a');assert.equal(seeks,0);assert.equal(saved.get('ripped-position:owner:a:v'),'12');
video.seekable.length=1;await resumeReviewPreview('a');assert.equal(seeks,1);assert.equal(video.position,12);assert.equal(plays,1);
})().catch(e=>{console.error(e);process.exitCode=1});
'''))


def test_held_candidate_keeps_identity_in_separate_collapsed_processing_section(review):
    r=review;render_fixture(r)
    import finished_clip_review as finished,clip_review_ui as ui
    first=finished.clips('existing',read_state(r))[0]
    fourth={**copy.deepcopy(first),'asset_id':'existing:short:4','number':'4'}
    held={'asset_id':'existing:short:3','format':'9:16','number':'3','finished':False,
          'title':'Retained candidate','label':'Preview unavailable — awaiting boundary resolution',
          'explanation':'Complete passage and safe cut points remain unresolved.'}
    page=ui.finished_cards([first,fourth],r['token'],statuses=[held])
    assert page.index('id="clip-existing-short-1"')<page.index('id="clip-existing-short-4"')<page.index('id="candidate-processing"')<page.index('id="held-existing-short-3"')
    assert '<details id="candidate-processing">' in page
    section=page.split('id="held-existing-short-3"',1)[1].split('</article>',1)[0]
    assert 'Short 3' in section and 'not a rendered preview' in section
    assert '<video' not in section and 'data-clip-action' not in section


def test_exact_owner_query_and_technical_token_resolve_identical_media(review,monkeypatch):
    r=review;render_fixture(r);before=read_state(r)
    tech=r['web'].ensure_review_session('existing',purpose='technical_validation')['token']
    from pathlib import Path
    media=Path(r['artifact']['local_path']).read_bytes()
    monkeypatch.setattr(r['storage'],'drive_metadata',lambda _:dict(mimeType='video/mp4',size=len(media),trashed=False))
    monkeypatch.setattr(r['storage'],'download_drive',lambda _,path,metadata:path.write_bytes(media))
    page=r['client'].get('/review/'+r['token']+'?stage=final&utm_source=chatgpt.com')
    assert page.status_code==200
    for token in (r['token'],tech):
        url='/api/ripped-shorts/review/'+token+'/clip/existing:short:1/media'
        for rg in ('bytes=0-1','bytes=1-','bytes=-4'):
            result=r['client'].get(url,headers={'Range':rg,'User-Agent':'iPhone Safari protocol probe, not device verification'})
            assert result.status_code==206 and result.headers['accept-ranges']=='bytes'
            assert int(result.headers['content-length'])==len(result.content)
    assert read_state(r)==before
