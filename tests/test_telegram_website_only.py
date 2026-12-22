import ast
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import BackgroundTasks
from test_editorial_framing_review import review
from test_finished_clip_review import render_fixture, read_state, save_state


@pytest.mark.parametrize('action',['approve','reject','topic_approve','topic_reject','shorts_confirm','shorts_page','topic_page','schedule_now','copy_finish','copy_approve','copy_keep','copy_page','copy_regenerate','copy_edit_caption','copy_edit_title','copy_edit_description','options','rerip','reuse','retry_missing','fresh_start'])
def test_previously_issued_buttons_cannot_change_legacy_records(review,monkeypatch,action):
    r=review;state=render_fixture(r);state.pop('review_interface',None)
    state['copy_drafts'][0]['social_caption']='Exact retained owner wording 🌱'
    save_state(r,state);before=read_state(r)
    for name in ['_handoff_shorts_to_schedule_master','_render_approved','_render_topic_approved']:
        monkeypatch.setattr(r['tg'],name,Mock(side_effect=AssertionError('Telegram must not invoke review/delivery mutations')))
    tasks=BackgroundTasks()
    result=r['tg']._accept_update({'callback_query':{'id':'old-control','data':f'rs:{action}:existing:0','from':{'id':'owner'},'message':{'chat':{'id':'saved-chat'},'message_id':1}}},tasks)
    assert result['status']=='website_review_required'
    assert read_state(r)==before and tasks.tasks==[]
    links=[call.args[1] for call in r['telegram'].call_args_list if call.args[0] in {'sendMessage','editMessageText'}]
    assert len(links)==1
    button=links[0]['reply_markup']['inline_keyboard'][0][0]
    assert button['text']=='Review Clips' and '/review/' in button['url'] and 'callback_data' not in button


def test_legacy_caption_reply_does_not_overwrite_saved_copy(review):
    r=review;render_fixture(r)
    with r['tg']._telegram_db() as db:
        db.execute('INSERT INTO telegram_copy_inputs(prompt_message_id,request_id,asset_index,field,chat_id,user_id,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)',('42','existing',0,'caption','saved-chat','owner','now','now'))
    before=read_state(r)
    result=r['tg']._accept_update({'message':{'from':{'id':'owner'},'chat':{'id':'saved-chat'},'text':'Do not replace my saved caption','reply_to_message':{'message_id':42}}},BackgroundTasks())
    assert result['status']=='website_review_required' and read_state(r)==before


def test_review_notification_is_one_job_link_across_stages(review):
    r=review;render_fixture(r)
    import review_navigation
    review_navigation.notify('existing','shorts','one')
    review_navigation.notify('existing','highlights','two')
    review_navigation.notify('existing','final','three')
    calls=[c.args[0] for c in r['telegram'].call_args_list]
    assert calls.count('sendMessage')==1 and calls.count('editMessageText')==2
    assert 'existing' not in r['telegram'].call_args.args[1]['reply_markup']['inline_keyboard'][0][0]['url'] # bearer session, not another job's token


def test_obsolete_review_builders_and_mutating_callback_branches_are_removed():
    source=(Path(__file__).resolve().parents[1]/'telegram_intake.py').read_text(encoding='utf-8')
    tree=ast.parse(source);names={n.name for n in tree.body if isinstance(n,ast.FunctionDef)}
    assert not names&{'_copy_review_payload','_short_review_page_payload','_short_control_payload','_topic_review_payload'}
    assert 'callback_data": f"rs:' not in source
    assert 'Continue to 16:9' not in source and 'Finish & Schedule' not in source


def test_old_button_cannot_leak_another_owners_review_link(review):
    r=review;render_fixture(r);before=read_state(r)
    result=r['tg']._accept_update({'callback_query':{'id':'wrong-owner','data':'rs:approve:existing:0','from':{'id':'owner'},'message':{'chat':{'id':'other-chat'},'message_id':1}}},BackgroundTasks(),trusted_source=True)
    assert result['status']=='unauthorized' and read_state(r)==before
    r['telegram'].assert_not_called()


def test_retry_loads_only_owner_failure_checkpoint(review,monkeypatch):
    import production_intelligence
    r=review
    retry=Mock()
    monkeypatch.setattr(production_intelligence,'retry_failed',retry)
    state={'stage':'error','retryable':True,'source_intelligence':{'map_id':'saved'},
           'audio_master_ingest':{'job_id':'retained'}}
    save_state(r,state)
    with r['storage'].connect() as db:
        db.execute("UPDATE telegram_requests SET status='error' WHERE request_id='existing'")
    tasks=BackgroundTasks()
    def submit(owner='owner',chat='saved-chat'):
        return r['tg']._accept_update({'message':{'from':{'id':owner},'chat':{'id':chat},
            'text':'/retry existing'}},tasks,trusted_source=True)['status']
    assert submit('other')=='unauthorized'
    assert submit(chat='other')=='unauthorized'
    save_state(r,{**state,'retryable':False})
    assert submit()=='retry_unavailable'
    save_state(r,{**state,'schedule_master':{'shorts_status':'accepted'}})
    assert submit()=='retry_unavailable'
    retry.assert_not_called()
    assert not tasks.tasks
    save_state(r,state)
    assert submit()=='retry_accepted'
    retry.assert_called_once_with('saved')
    assert [(t.func,t.args) for t in tasks.tasks]==[(r['tg']._process,('existing',))]
    assert read_state(r)==state

# Reuse the existing persisted-preview fixture, including exact revision receipts.
from test_boundary_specification import passage
from test_preview_vertical_slice import previews


def _preview_notification_context(previews, monkeypatch):
    import review_navigation as navigation
    p = previews
    monkeypatch.setenv('RIPPED_SHORTS_PUBLIC_URL', 'https://review.example.test')
    monkeypatch.setattr(p['tg'], '_authorized', lambda chat, user: True)
    telegram = Mock(return_value={'ok': True, 'result': {'message_id': 91}})
    monkeypatch.setattr(p['tg'], 'telegram', telegram)
    return navigation, telegram


@pytest.mark.parametrize('lane', ['short', 'highlight'])
def test_preview_ready_notification_requires_current_verified_output(previews, monkeypatch, lane):
    import render_recovery
    p = previews
    navigation, telegram = _preview_notification_context(p, monkeypatch)
    assert navigation.notify('request', 'final', 'previews-preparing')['status'] == 'previews_not_ready'
    telegram.assert_not_called()
    state = p['read']()
    state['result']['segments'][0].update(end=16.1, duration=6.1)
    p['write'](state)
    render_recovery.generate_preview('request', lane, 0, p['source'])
    assert navigation.notify('request', 'final', 'previews-' + lane)['status'] == 'delivered'
    assert 'Verified previews are available' in telegram.call_args.args[1]['text']
    assert navigation.notify('request', 'final', 'same-ready-revision')['status'] == 'already_delivered'
    assert telegram.call_count == 1
    state = p['read']()
    key = 'result' if lane == 'short' else 'topic_result'
    state[key]['segments'][0]['end'] += .1
    p['write'](state)
    assert navigation.notify('request', 'final', 'changed-unverified-boundary')['status'] == 'previews_not_ready'
    assert telegram.call_count == 1
    assert not state.get('website_clip_reviews') and not state.get('schedule_master')


@pytest.mark.parametrize('outbox_state', ['SENDING', 'UNCERTAIN'])
def test_pending_previews_preserve_uncertain_navigation(previews, monkeypatch, outbox_state):
    import hashlib
    from audio_master_handoff import connect
    from durable_jobs import ensure_schema
    navigation, telegram = _preview_notification_context(previews, monkeypatch)
    event = 'clip-review:' + hashlib.sha256(b'request').hexdigest()
    with connect() as db:
        ensure_schema(db)
        db.execute('INSERT INTO durable_outbox(event_id,job_id,destination,state,created_at,updated_at) VALUES(?,?,?,?,?,?)',
                   (event, 'request', 'telegram_review_navigation', outbox_state, 'now', 'now'))
    assert navigation.notify('request', 'final', 'previews-preparing')['status'] == 'verification_required'
    telegram.assert_not_called()
    with connect() as db:
        assert db.execute('SELECT state FROM durable_outbox WHERE event_id=?', (event,)).fetchone()[0] == outbox_state


def test_premature_version_two_notice_updates_same_message_after_verified_preview(previews, monkeypatch):
    import hashlib
    import render_recovery
    from audio_master_handoff import connect
    from durable_jobs import ensure_schema
    from caption_review_web import review_url_for_request
    p = previews
    navigation, telegram = _preview_notification_context(p, monkeypatch)
    url = review_url_for_request('request', 'final')
    old = {'message_id': 88, 'url': url, 'stage': 'final', 'navigation_version': 2}
    event = 'clip-review:' + hashlib.sha256(b'request').hexdigest()
    with connect() as db:
        ensure_schema(db)
        db.execute('INSERT INTO durable_outbox(event_id,job_id,destination,state,receipt,created_at,updated_at) VALUES(?,?,?,?,?,?,?)',
                   (event, 'request', 'telegram_review_navigation', 'COMPLETE', json.dumps(old), 'now', 'now'))
    assert navigation.notify('request', 'final', 'previews-preparing')['status'] == 'previews_not_ready'
    telegram.assert_not_called()
    state = p['read']()
    state['result']['segments'][0].update(end=16.1, duration=6.1)
    p['write'](state)
    render_recovery.generate_preview('request', 'short', 0, p['source'])
    assert navigation.notify('request', 'final', 'previews-short')['status'] == 'delivered'
    assert telegram.call_args.args[0] == 'editMessageText'
    assert telegram.call_args.args[1]['message_id'] == 88
    assert navigation.notify('request', 'final', 'unchanged')['status'] == 'already_delivered'
    assert telegram.call_count == 1

def test_notification_uses_transactional_proof_and_rechecks_ledger_without_state_change(previews, monkeypatch):
    import production_intelligence
    import render_recovery
    from audio_master_handoff import connect
    p = previews
    navigation, telegram = _preview_notification_context(p, monkeypatch)
    state = p['read']()
    state['result']['segments'][0].update(end=16.1, duration=6.1)
    p['write'](state)
    render_recovery.generate_preview('request', 'short', 0, p['source'])
    before = p['read']()
    monkeypatch.setattr(production_intelligence, 'database', Mock(side_effect=AssertionError('Reuse the admitted transaction; do not initialize another ledger')))
    assert navigation.notify('request', 'final', 'previews-short')['status'] == 'delivered'
    with connect() as db:
        db.execute("DELETE FROM intelligence_records WHERE kind='retained_media'")
    assert p['read']() == before
    assert navigation.notify('request', 'final', 'missing-retained-proof')['status'] == 'previews_not_ready'
    assert telegram.call_count == 1
    assert p['read']() == before