"""Synthetic isolated copy/title contracts; no private production fixture."""
import ast,asyncio,json,logging,os,re,sqlite3,sys
import shutil,subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from typing import Any
import pytest
import caption_review_web as web
from caption_checkpoints import missing_copy_fields,transport_copy,editor_revision


def load_function(name,namespace):
    path=Path(__file__).parents[1]/'telegram_intake.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace[name]


@pytest.mark.parametrize('kind',['9:16_SHORT','16:9_HIGHLIGHT'])
def test_existing_generator_suggests_clip_specific_title(kind,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','isolated-test-key')
    response=Mock();response.json.return_value={'choices':[{'message':{'content':json.dumps({'assets':[
        dict(asset_id='asset',video_title='Why seeds need dry storage',social_caption='Caption',
             video_description='Description',hashtags='#Seeds')]})}}]}
    requests=SimpleNamespace(post=Mock(return_value=response))
    namespace=dict(os=os,re=re,json=json,Any=Any,requests=requests,read_google_doc_text=lambda ref:'',
        get_rows=lambda *args:[],RIPPED_LOG_SHEET_ID='isolated',logger=logging.getLogger('test'),
        _normalize_hashtags=lambda value:value or '')
    generate=load_function('_generate_schedule_copy',namespace)
    result=generate([dict(asset_id='asset',asset_type=kind,transcript='Keep seeds dry to protect their viability.')],'TCB','Episode')
    assert result[0]['video_title']=='Why seeds need dry storage'
    assert 'Keep seeds dry' in requests.post.call_args.kwargs['json']['messages'][1]['content']


@pytest.mark.parametrize('kind',['9:16_SHORT','16:9_HIGHLIGHT'])
def test_title_visible_and_required_for_both_formats(kind):
    item=dict(index=0,asset_type=kind,candidate_number=1,user_edited=False,copy_status='pending',
        complete_post='Caption',video_title='Suggested title',asset_id='asset',copy_revision='revision',
        favorite=False,editorial_hold=False,selection_feedback='',preview_url='',regeneration_count=0)
    page=web._card_html(item,'isolated-token')
    assert 'Video Title' in page and 'id="title-0"' in page and 'Suggested title' in page
    assert 'video title' in missing_copy_fields(dict(asset_type=kind,social_caption='Caption',video_description='Description'))
    exact='Owner’s title 🌱'
    wire=transport_copy(dict(asset_type=kind,video_title='Stale AI suggestion'),
                        dict(asset_type=kind,video_title=exact,post_text='Exact body\n#Seeds',post_editor_version=1))
    assert wire['video_title']==exact and wire['hashtags']==''


@pytest.mark.parametrize('kind',['9:16_SHORT','16:9_HIGHLIGHT'])
def test_actual_save_commits_custom_title_and_survives_reopen(tmp_path,monkeypatch,kind):
    path=tmp_path/'isolated.db'
    def connect():
        db=sqlite3.connect(path);db.row_factory=sqlite3.Row;return db
    state=dict(copy_drafts=[dict(asset_id='asset',asset_type=kind,video_title='AI suggestion',
        social_caption='Original caption',video_description='Original description',copy_status='pending')],
        website_clip_reviews={'asset':{'choice':'approve','media_revision':'unchanged'}},unrelated='preserved')
    with connect() as db:
        db.execute('CREATE TABLE telegram_requests(request_id TEXT,state_json TEXT,user_id TEXT,updated_at TEXT)')
        db.execute('INSERT INTO telegram_requests VALUES(?,?,?,?)',('request',json.dumps(state),'owner','before'))
    def read():
        with connect() as db:return db.execute('SELECT * FROM telegram_requests').fetchone()
    monkeypatch.setattr(web,'connect',connect);monkeypatch.setattr(web,'_request_row',lambda rid:read())
    monkeypatch.setattr(web,'_session',lambda token:{'request_id':'request'})
    monkeypatch.setattr(web,'_payload_for_session',lambda token:{'completed':1,'regenerated':0})
    monkeypatch.setitem(sys.modules,'telegram_intake',SimpleNamespace(_checkpoint_copy_edit=Mock()))
    monkeypatch.setattr(__import__('intelligence_workflow'),'observe',Mock())
    title='Owner’s title: “Seed saving!” 🌱'
    async def body():return dict(video_title=title,complete_post='Exact body\n\n#Seeds',
        copy_revision=editor_revision(state['copy_drafts'][0]),action='save')
    result=asyncio.run(web.save_review_asset('isolated',0,SimpleNamespace(json=body)))
    after=json.loads(read()['state_json']);saved=after['copy_drafts'][0]
    assert result['status']=='saved' and saved['video_title']==title and saved['user_edited']
    assert after['website_clip_reviews']==state['website_clip_reviews'] and after['unrelated']=='preserved'
    assert not after.get('schedule_requested_at')
    with pytest.raises(web.HTTPException,match='') as error:
        asyncio.run(web.save_review_asset('isolated',0,SimpleNamespace(json=body)))
    assert error.value.status_code==409


def test_browser_request_body_keeps_short_title(tmp_path):
    if not shutil.which('node'):pytest.skip('Existing Node required for frontend script execution')
    source=Path(web.__file__).read_text(encoding='utf-8')
    script=source[source.index('function bodyFor('):source.index('const copySaves=')].replace('{{','{').replace('}}','}')
    prefix="const document={getElementById:id=>id==='asset-0'?{dataset:{type:'9:16_SHORT',copyRevision:'saved'}}:id==='title-0'?{value:'Owner title 🌱'}:{value:'Exact body',checked:false}};\n"
    result=subprocess.run(['node','-e',prefix+script+'\nconsole.log(JSON.stringify(bodyFor(0,"save")))'],capture_output=True,text=True,encoding='utf-8',check=True)
    body=json.loads(result.stdout)
    assert body['video_title']=='Owner title 🌱' and body['complete_post']=='Exact body' and body['copy_revision']=='saved'


def test_generating_only_missing_title_preserves_manual_body(tmp_path,monkeypatch):
    path=tmp_path/'isolated.db'
    def connect():
        db=sqlite3.connect(path);db.row_factory=sqlite3.Row;return db
    old=dict(asset_id='asset',asset_type='9:16_SHORT',transcript='Complete clip transcript',
        video_title='',social_caption='Owner’s exact caption\n#Seeds',post_editor_version=1,
        post_text='Owner’s exact caption\n#Seeds',user_edited=True,copy_status='edited')
    state={'copy_drafts':[old],'show_id':'TCB','website_clip_reviews':{'asset':{'choice':'approve'}}}
    with connect() as db:
        db.execute('CREATE TABLE telegram_requests(request_id TEXT,state_json TEXT,user_id TEXT,updated_at TEXT)')
        db.execute('INSERT INTO telegram_requests VALUES(?,?,?,?)',('request',json.dumps(state),'owner','before'))
    def read():
        with connect() as db:return db.execute('SELECT * FROM telegram_requests').fetchone()
    monkeypatch.setattr(web,'connect',connect);monkeypatch.setattr(web,'_session',lambda token:{'request_id':'request'})
    monkeypatch.setattr(web,'_request_row',lambda rid:read())
    monkeypatch.setattr(web,'_payload_for_session',lambda token:{'regenerated':1,'items':[{'index':0,**json.loads(read()['state_json'])['copy_drafts'][0]}]})
    generate=Mock(return_value=[{**old,'video_title':'Suggested seed-storage title','social_caption':'Do not overwrite owner body'}])
    monkeypatch.setitem(sys.modules,'telegram_intake',SimpleNamespace(_generate_schedule_copy=generate,_state_vid_title=lambda s:'Episode'))
    monkeypatch.setattr(__import__('production_intelligence'),'cached_analysis',lambda key,fn:fn())
    monkeypatch.setattr(__import__('finished_clip_review'),'clips',lambda *a:[{'asset_id':'asset','media_revision':'unchanged'}])
    web.regenerate_review_asset('isolated',0,missing_only=True)
    saved=json.loads(read()['state_json'])['copy_drafts'][0]
    assert saved['video_title']=='Suggested seed-storage title' and saved['copy_status']=='pending'
    assert saved['social_caption']==old['social_caption'] and saved['post_text']==old['post_text'] and saved['user_edited']
    assert json.loads(read()['state_json'])['website_clip_reviews']==state['website_clip_reviews']
