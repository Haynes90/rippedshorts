import re
import shutil
import subprocess

import pytest
from test_editorial_framing_review import review
from test_finished_clip_review import render_fixture


def test_existing_review_api_can_return_one_authorized_card_without_scripts(review):
    r=review;render_fixture(r)
    url='/api/ripped-shorts/review/'+r['token']+'?asset_id=existing:short:1'
    result=r['client'].get(url)
    assert result.status_code==200
    assert result.json()['asset_id']=='existing:short:1'
    assert '<script>' not in result.json()['clip_html']
    other=r['web'].ensure_review_session('other')['token']
    assert r['client'].get(url.replace(r['token'],other)).status_code==404


def test_rendered_review_scripts_parse_and_save_paths_never_reload(review,tmp_path):
    if not shutil.which('node'):pytest.skip('Node required for JavaScript regression checks')
    r=review;render_fixture(r)
    page=r['client'].get('/review/'+r['token']).text
    assert 'location.reload()' not in page
    assert 'data-approve-next' in page and '>Approve</button>' in page and '>Previous</button>' in page
    for index,script in enumerate(re.findall(r'<script>(.*?)</script>',page,re.S)):
        path=tmp_path/f'review-{index}.js';path.write_text(script,encoding='utf-8')
        result=subprocess.run(['node','--check',str(path)],capture_output=True,text=True)
        assert result.returncode==0,result.stderr


def test_approve_next_requires_copy_save_and_authoritative_approval_acknowledgment(tmp_path):
    if not shutil.which('node'):pytest.skip('Node required for browser interaction checks')
    from mobile_review_ui import SCRIPT
    script=SCRIPT.removeprefix('<script>').removesuffix('</script>')
    harness='''
const assert=require('node:assert/strict');let moved=0,saves=0,approved=false;
const card={dataset:{asset:'a'},querySelector:s=>s==='[data-navigation-status]'?{textContent:'',setAttribute(){}}:s==='.asset[data-index]'?{dataset:{index:'0'}}:null};
const document={readyState:'loading',addEventListener(){},getElementById(){return card;}};
const TOKEN='isolated',state={},INITIAL={request_id:'r'};
async function saveAsset(){saves++;}async function clipDecision(){return approved;}
async function refreshReviewState(){return {clips:[{asset_id:'a',approval_current:true}]};}
'''+script+'''
navigateReview=()=>moved++;
(async()=>{await approveAndNext('a');assert.equal(saves,1);assert.equal(moved,0);
approved=true;await approveAndNext('a');assert.equal(moved,1);
saveAsset=async()=>{throw new Error('HTTP 409');};await approveAndNext('a');assert.equal(moved,1);
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
    path=tmp_path/'approve-next.cjs';path.write_text(harness,encoding='utf-8')
    result=subprocess.run(['node',str(path)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_refresh_keeps_existing_player_and_dirty_editor_nodes(tmp_path):
    if not shutil.which('node'):pytest.skip('Node required for browser interaction checks')
    from mobile_review_ui import SCRIPT
    script=SCRIPT.removeprefix('<script>').removesuffix('</script>')
    harness='''
const assert=require('node:assert/strict');let requests=0,initialized=0;
const player={currentTime:12},editor={value:'Unsaved owner text 🌱'},card={player};
const document={readyState:'loading',addEventListener(){},getElementById:id=>id==='asset-0'?editor:card};
const TOKEN='isolated',state={},INITIAL={request_id:'r'};
async function fetch(){requests++;throw new Error('Existing cards must not be fetched again');}
function initializeClipReviews(){initialized++;}function initializeCopyCards(){}
'''+script+'''
initializeMobileReview=()=>{};
(async()=>{await synchronizeReviewCards({clips:[{asset_id:'a'}],items:[{asset_id:'a',index:0}]});
assert.equal(requests,0);assert.equal(initialized,1);assert.equal(player.currentTime,12);assert.equal(editor.value,'Unsaved owner text 🌱');
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
    path=tmp_path/'preserve-nodes.cjs';path.write_text(harness,encoding='utf-8')
    result=subprocess.run(['node',str(path)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_maximum_mixed_gallery_has_inert_urls_and_no_copy_player_duplicates(review):
    from html.parser import HTMLParser
    from copy import deepcopy
    from test_finished_clip_review import read_state,save_state
    r=review;state=render_fixture(r);clip=state['result']['segments'][0];rendered=state['candidate_reviews']['0']
    state['result']['segments']=[dict(deepcopy(clip),candidate_number=i+1) for i in range(20)]
    state['candidate_reviews']={str(i):deepcopy(rendered) for i in range(20)}
    state['topic_result']={'segments':[dict(deepcopy(clip),candidate_number=i+1) for i in range(20)]}
    state['topic_reviews']={str(i):dict(status='rendered',segment_url=rendered['clip_url']) for i in range(20)}
    save_state(r,state);before=read_state(r)
    class Players(HTMLParser):
        def __init__(self):super().__init__();self.rows=[]
        def handle_starttag(self,tag,attrs):
            if tag=='video':self.rows.append(dict(attrs))
    parsed=Players();parsed.feed(r['client'].get('/review/'+r['token']).text)
    assert len(parsed.rows)==40
    assert all('src' not in row and row.get('data-preview-src') and row.get('preload')=='none' for row in parsed.rows)
    assert read_state(r)==before
