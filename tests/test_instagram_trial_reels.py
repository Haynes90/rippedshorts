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
