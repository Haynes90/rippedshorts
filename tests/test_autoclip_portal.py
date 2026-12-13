import json
from copy import deepcopy
from unittest.mock import Mock
import pytest
from test_review_copy_save import editor
from test_editorial_framing_review import review
from test_finished_clip_review import read_state,save_state


def prepare(r,monkeypatch):
    import finished_clip_review as finished
    state=read_state(r)
    actual=finished.clips('existing',state)[0]
    state['preview_first_version']=1;save_state(r,state)
    monkeypatch.setattr(finished,'clips',lambda rid,state:[actual])
    executor=Mock();monkeypatch.setattr(r['tg'],'RENDER_EXECUTOR',executor)
    return actual,executor


def test_settings_save_is_durable_idempotent_and_not_an_approval(editor,monkeypatch):
    r=editor;clip,executor=prepare(r,monkeypatch);before=read_state(r)
    endpoint='/api/ripped-shorts/review/'+r['token']+'/clip/'+clip['asset_id']+'/video-settings'
    body=dict(media_revision=clip['media_revision'],version=0,settings=dict(mode='blurred',captions=False))
    first=r['client'].post(endpoint,json=body);assert first.status_code==200,first.text
    second=r['client'].post(endpoint,json=body);assert second.status_code==200
    assert first.json()['video_edit']['id']==second.json()['video_edit']['id']
    saved=read_state(r)
    for key in ['website_clip_reviews','copy_drafts','result','candidate_reviews']:assert saved[key]==before[key]
    assert saved['vertical_edits'][clip['asset_id']]['status']=='pending'
    assert not saved.get('schedule_requested_at')
    # No video work occurs in the HTTP persistence transaction.
    assert executor.submit.call_count==2


@pytest.mark.parametrize('change',[{'media_revision':'stale'},{'version':9},{'settings':{'captions':'false'}},{'settings':{'mode':'invalid'}}])
def test_invalid_edit_preserves_media_and_owner_work(editor,monkeypatch,change):
    r=editor;clip,executor=prepare(r,monkeypatch);before=read_state(r)
    body=dict(media_revision=clip['media_revision'],version=0,settings=dict(mode='single',captions=True));body.update(change)
    result=r['client'].post('/api/ripped-shorts/review/'+r['token']+'/clip/'+clip['asset_id']+'/video-settings',json=body)
    assert result.status_code==409 and result.json()['detail']
    assert read_state(r)==before;executor.submit.assert_not_called()


def test_horizontal_edit_is_not_admitted(editor,monkeypatch):
    r=editor;clip,executor=prepare(r,monkeypatch);clip['format']='16:9';before=read_state(r)
    result=r['client'].post('/api/ripped-shorts/review/'+r['token']+'/clip/'+clip['asset_id']+'/video-settings',json=dict(media_revision=clip['media_revision'],version=0,settings={}))
    assert result.status_code==409;assert read_state(r)==before;executor.submit.assert_not_called()
