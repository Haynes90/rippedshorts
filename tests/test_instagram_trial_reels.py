import hashlib
import json
import pytest
from caption_checkpoints import transport_copy, editor_revision
from workflow_test_status import copy_revision
from test_review_copy_save import editor, review
from test_finished_clip_review import read_state, save_state


def test_regular_keeps_historical_revisions_and_transport():
    legacy = dict(asset_id='asset', asset_type='9:16_SHORT', social_caption='Owner text', video_title='Clip title', copy_status='approved')
    regular = {**legacy, 'instagram_reel_mode':'REGULAR'}
    assert transport_copy(regular) == legacy
    assert editor_revision(legacy) == editor_revision(regular)
    assert copy_revision([legacy]) == copy_revision([regular])
    trial = {**legacy, 'instagram_reel_mode':'TRIAL'}
    assert editor_revision(trial) != editor_revision(legacy)
    assert copy_revision([trial]) != copy_revision([legacy])
    assert transport_copy(trial)['instagram_reel_mode'] == 'TRIAL'


def test_mode_save_reload_and_frozen_submission(editor):
    r = editor
    base = '/api/ripped-shorts/review/' + r['token']
    before = read_state(r)
    item = r['client'].get(base).json()['items'][0]
    page = r['client'].get('/review/' + r['token']).text
    assert 'Regular Reel' in page and 'Trial Reel' in page and 'id="reel-mode-0"' in page
    response = r['client'].post(base + '/asset/0', json={'instagram_reel_mode':'TRIAL', 'copy_revision':item['copy_revision']})
    assert response.status_code == 200
    after = read_state(r)
    saved = r['client'].get(base).json()['items'][0]
    assert saved['instagram_reel_mode'] == 'TRIAL' and saved['copy_revision'] != item['copy_revision']
    assert after['website_clip_reviews'] == before['website_clip_reviews']
    assert after['result'] == before['result'] and after.get('creator_approval') == before.get('creator_approval')
    assert not after.get('schedule_requested_at')
    assert r['client'].post(base + '/asset/0', json={'instagram_reel_mode':'REGULAR', 'copy_revision':item['copy_revision']}).status_code == 409
    after['schedule_master'] = {'shorts_status':'accepted', 'shorts_response':{'asset_group_ids':[saved['asset_id']]}}
    save_state(r, after)
    assert r['client'].post(base + '/asset/0', json={'instagram_reel_mode':'REGULAR', 'copy_revision':saved['copy_revision']}).status_code == 409
    assert read_state(r) == after


@pytest.mark.parametrize('value', [None, '', 'trial', False, {}, 'SS_PERFORMANCE'])
def test_invalid_mode_cannot_change_owner_state(editor, value):
    r = editor
    before = read_state(r)
    base = '/api/ripped-shorts/review/' + r['token']
    item = r['client'].get(base).json()['items'][0]
    assert r['client'].post(base + '/asset/0', json={'instagram_reel_mode':value, 'copy_revision':item['copy_revision']}).status_code == 400
    assert read_state(r) == before


def test_horizontal_has_no_mode_control_and_rejects_trial(editor):
    r = editor
    before = read_state(r)
    before['copy_drafts'][0]['asset_type'] = '16:9_HIGHLIGHT'
    save_state(r, before)
    base = '/api/ripped-shorts/review/' + r['token']
    item = r['client'].get(base).json()['items'][0]
    assert 'id="reel-mode-0"' not in r['client'].get('/review/' + r['token']).text
    assert r['client'].post(base + '/asset/0', json={'instagram_reel_mode':'TRIAL', 'copy_revision':item['copy_revision']}).status_code == 400
    assert read_state(r) == before


def project(rid='one'):
    return {'copy_drafts':[{'asset_id':f'{rid}:short:{i}', 'asset_type':'9:16_SHORT',
                           'copy_status':'pending'} for i in range(1, 5)],
            'instagram_reel_policy':{'version':1, 'mode':'ALTERNATE'}}


def test_project_alternation_resets_stays_stable_and_appends():
    from caption_checkpoints import assign_reel_modes
    first, second = project(), project('two')
    horizontal = {'asset_id':'one:highlight:1', 'asset_type':'16:9_HIGHLIGHT'}
    first['copy_drafts'].insert(1, horizontal)
    for state in (first, second):
        assign_reel_modes(state)
        assert [d.get('instagram_reel_mode','REGULAR') for d in state['copy_drafts'] if d['asset_type']=='9:16_SHORT'] == ['TRIAL','REGULAR','TRIAL','REGULAR']
    assert horizontal == {'asset_id':'one:highlight:1', 'asset_type':'16:9_HIGHLIGHT'}
    before = json.loads(json.dumps(first))
    first['copy_drafts'].reverse()
    assign_reel_modes(first)
    assert first['instagram_reel_policy'] == before['instagram_reel_policy']
    assert sorted(first['copy_drafts'],key=lambda d:d['asset_id']) == sorted(before['copy_drafts'],key=lambda d:d['asset_id'])
    first['copy_drafts'].append({'asset_id':'one:short:0', 'asset_type':'9:16_SHORT'})
    assign_reel_modes(first)
    assert first['copy_drafts'][-1]['instagram_reel_mode']=='TRIAL'
    assert first['instagram_reel_policy']['assignments']['one:short:0']==4
    assert second['instagram_reel_policy']['assignments']['two:short:1']==0


def test_project_random_choices_persist_without_rerolls(monkeypatch):
    from caption_checkpoints import assign_reel_modes, automatic_reel_mode
    from unittest.mock import Mock
    choose=Mock(side_effect=['REGULAR','TRIAL','TRIAL','REGULAR','TRIAL'])
    monkeypatch.setattr('secrets.choice',choose)
    state=project()
    state['instagram_reel_policy']['mode']='RANDOM'
    horizontal={'asset_id':'one:highlight:1','asset_type':'16:9_HIGHLIGHT'}
    state['copy_drafts'].append(horizontal)
    assign_reel_modes(state)
    expected={'one:short:1':'REGULAR','one:short:2':'TRIAL',
              'one:short:3':'TRIAL','one:short:4':'REGULAR'}
    assert state['instagram_reel_policy']['random_modes']==expected
    assert choose.call_count==4
    for draft in state['copy_drafts'][:4]:
        assert draft.get('instagram_reel_mode','REGULAR')==expected[draft['asset_id']]
        assert automatic_reel_mode(state,draft['asset_id'])==expected[draft['asset_id']]
        wire=transport_copy(draft)
        assert wire.get('instagram_reel_mode','REGULAR')==expected[draft['asset_id']]
        assert 'instagram_reel_policy' not in wire and 'random_modes' not in wire
    assert horizontal=={'asset_id':'one:highlight:1','asset_type':'16:9_HIGHLIGHT'}
    before=json.loads(json.dumps(state))
    state=json.loads(json.dumps(state))  # Existing request JSON round-trip.
    state['copy_drafts'].reverse()
    for mode in ('RANDOM','MANUAL','ALTERNATE','RANDOM'):
        state['instagram_reel_policy']['mode']=mode
        assign_reel_modes(state)
        assert [automatic_reel_mode(state,asset) for asset in expected]==list(expected.values())
    assert state['instagram_reel_policy']==before['instagram_reel_policy']
    assert choose.call_count==4
    state['copy_drafts'].append({'asset_id':'one:short:0','asset_type':'9:16_SHORT'})
    assign_reel_modes(state)
    assert choose.call_count==5 and state['copy_drafts'][-1]['instagram_reel_mode']=='TRIAL'
    assert state['instagram_reel_policy']['assignments']['one:short:0']==4


def test_random_policy_preserves_legacy_alternation_and_is_project_local(monkeypatch):
    from caption_checkpoints import assign_reel_modes, automatic_reel_mode
    from unittest.mock import Mock
    first=project()
    assign_reel_modes(first)
    before=json.loads(json.dumps(first))
    first['instagram_reel_policy']['mode']='RANDOM'
    second=project('two')
    second['instagram_reel_policy']['mode']='RANDOM'
    choose=Mock(return_value='REGULAR')
    monkeypatch.setattr('secrets.choice',choose)
    assign_reel_modes(first)
    assert first['copy_drafts']==before['copy_drafts'] and not choose.called
    assert automatic_reel_mode(first,'one:short:1')=='TRIAL'
    assign_reel_modes(second)
    assert choose.call_count==4
    assert automatic_reel_mode(second,'two:short:1')=='REGULAR'
    assert 'two:short:1' not in first['instagram_reel_policy']['assignments']


@pytest.mark.parametrize('policy_mode',['ALTERNATE','RANDOM'])
@pytest.mark.parametrize('protected', [{'copy_status':'approved'}, {'web_review_saved_at':'owner-save'},
                                    {'user_edited':True}, {'instagram_reel_mode':'REGULAR'},
                                    {'instagram_reel_mode':'TRIAL'}, {'frozen':True}])
def test_alternation_preserves_saved_choices_and_their_slots(protected,policy_mode,monkeypatch):
    from caption_checkpoints import assign_reel_modes, transport_copy
    state=project()
    state['instagram_reel_policy']['mode']=policy_mode
    choices=iter(['REGULAR','TRIAL','REGULAR'])
    monkeypatch.setattr('secrets.choice',lambda _:next(choices))
    if protected.get('frozen'):
        state['schedule_master']={'shorts_status':'accepted','shorts_response':{'asset_group_ids':['one:short:1']}}
    else:
        state['copy_drafts'][0].update(protected)
    saved=dict(state['copy_drafts'][0])
    wire=transport_copy(saved)
    assign_reel_modes(state)
    assert state['copy_drafts'][0]==saved and transport_copy(saved)==wire
    assert state['copy_drafts'][1].get('instagram_reel_mode','REGULAR')=='REGULAR'
    assert state['copy_drafts'][2]['instagram_reel_mode']=='TRIAL'
    assert 'instagram_reel_policy' not in transport_copy(state['copy_drafts'][2])


@pytest.mark.parametrize('policy_mode,automatic,override',[
    ('ALTERNATE','TRIAL','REGULAR'),('RANDOM','REGULAR','TRIAL')])
def test_project_policy_save_override_automatic_and_conflict(editor,monkeypatch,policy_mode,automatic,override):
    monkeypatch.setattr('secrets.choice',lambda _:'REGULAR')
    r=editor;state=read_state(r)
    state['copy_drafts'][0]['copy_status']='pending'
    state['copy_drafts'][0].pop('web_review_saved_at',None)
    state['copy_drafts'][0].pop('user_edited',None)
    save_state(r,state)
    base='/api/ripped-shorts/review/'+r['token']
    payload=r['client'].get(base).json()
    revision=payload['instagram_reel_policy_revision']
    assert r['client'].post(base+'/reel-policy',json={'mode':policy_mode,'revision':revision}).status_code==200
    saved=read_state(r)
    assert saved['copy_drafts'][0].get('instagram_reel_mode','REGULAR')==automatic
    assert saved['website_clip_reviews']==state['website_clip_reviews']
    assert saved['result']==state['result'] and not saved.get('schedule_requested_at')
    assert r['client'].post(base+'/reel-policy',json={'mode':'MANUAL','revision':revision}).status_code==409
    item=r['client'].get(base).json()['items'][0]
    assert item['instagram_reel_automatic'] and not item['instagram_reel_mode_override']
    assert r['client'].post(base+'/asset/0',json={'instagram_reel_mode':automatic,'instagram_reel_mode_override':False,'copy_revision':item['copy_revision']}).status_code==200
    assert not read_state(r)['instagram_reel_policy']['overrides']
    item=r['client'].get(base).json()['items'][0]
    assert r['client'].post(base+'/asset/0',json={'instagram_reel_mode':override,'copy_revision':item['copy_revision']}).status_code==200
    assert read_state(r)['instagram_reel_policy']['overrides']=={'existing:short:1':override}
    assert r['client'].get(base).json()['items'][0]['instagram_reel_mode']==override
    item=r['client'].get(base).json()['items'][0]
    assert r['client'].post(base+'/asset/0',json={'instagram_reel_mode':automatic,'instagram_reel_mode_override':False,'copy_revision':item['copy_revision']}).status_code==200
    assert not read_state(r)['instagram_reel_policy']['overrides']
    assert 'value="AUTO" selected' in r['client'].get('/review/'+r['token']).text


@pytest.mark.parametrize('mode',[None,False,'TRIAL',{},'alternate'])
def test_project_policy_invalid_input_preserves_state(editor,mode):
    before=read_state(editor)
    response=editor['client'].post('/api/ripped-shorts/review/'+editor['token']+'/reel-policy',json={'mode':mode})
    assert response.status_code==400 and read_state(editor)==before


def test_project_policy_technical_session_and_invalid_override_are_read_only(editor):
    r=editor;before=read_state(r);base='/api/ripped-shorts/review/'+r['token']
    payload=r['client'].get(base).json()
    assert r['client'].post(base+'/reel-policy',headers={'x-ripped-review-purpose':'technical_validation'},json={
        'mode':'ALTERNATE','revision':payload['instagram_reel_policy_revision']}).status_code==403
    assert r['client'].post(base+'/asset/0',json={'instagram_reel_mode':'REGULAR',
        'instagram_reel_mode_override':False,'copy_revision':payload['items'][0]['copy_revision']}).status_code==409
    assert read_state(r)==before
