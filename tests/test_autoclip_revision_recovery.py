from copy import deepcopy
from unittest.mock import Mock
import pytest
import render_recovery as recovery
import vertical_edits as edits
from test_preview_vertical_slice import previews
from test_boundary_specification import passage


def test_existing_unreviewed_preview_revision_preserves_history_and_reuses_receipts(previews,monkeypatch):
    p=previews;monkeypatch.setattr(p['tg'],'SOURCE_DIR',p['tmp']/'sources')
    recovery.generate_preview('request','short',0,p['source'])
    import finished_clip_review as finished
    state=p['read']();clip=next(c for c in finished.clips('request',state) if c['finished'])
    before=deepcopy(state)
    edit=edits.request('request',clip['asset_id'],dict(media_revision=clip['media_revision'],version=0,settings={'mode':'blurred','captions':False}))
    pending=p['read']();visible=next(c for c in finished.clips('request',pending) if c['asset_id']==clip['asset_id'])
    assert visible['finished'] and visible['media_url']==clip['media_url']
    monkeypatch.setattr(p['tg'],'_ensure_render_source',lambda *a:p['source'])
    monkeypatch.setattr(p['tg'],'_purge_expired_local_artifacts',Mock())
    monkeypatch.setattr(__import__('vertical_covers'),'queue',Mock())
    edits.run('request',clip['asset_id'],edit['id'])
    after=p['read']();assert after['vertical_edits'][clip['asset_id']]['status']=='complete'
    revised=next(c for c in finished.clips('request',after) if c['asset_id']==clip['asset_id'])
    assert revised['finished'] and revised['media_revision']!=clip['media_revision']
    assert len(p['calls'])==2 and p['files'].create.call_count==2
    for field in ['website_clip_reviews','copy_drafts','creator_approval']:assert after.get(field)==before.get(field)
    edits.run('request',clip['asset_id'],edit['id'])
    assert len(p['calls'])==2 and p['files'].create.call_count==2


def test_failed_revision_keeps_original_playable_and_does_not_retry_unchanged(previews,monkeypatch):
    p=previews;recovery.generate_preview('request','short',0,p['source'])
    import finished_clip_review as finished
    state=p['read']();clip=next(c for c in finished.clips('request',state) if c['finished'])
    edit=edits.request('request',clip['asset_id'],dict(media_revision=clip['media_revision'],version=0,settings={'mode':'active','captions':True}))
    monkeypatch.setattr(p['tg'],'_ensure_render_source',Mock(side_effect=ValueError('Source unavailable')))
    edits.run('request',clip['asset_id'],edit['id'])
    after=p['read']();assert after['vertical_edits'][clip['asset_id']]['status']=='held'
    visible=next(c for c in finished.clips('request',after) if c['asset_id']==clip['asset_id'])
    assert visible['finished'] and visible['media_revision']==clip['media_revision']
    executor=Mock();monkeypatch.setattr(p['tg'],'RENDER_EXECUTOR',executor)
    edits.resume_pending('request',after);executor.submit.assert_not_called()


def test_worker_interruption_resumes_only_explicit_pending_edit(previews,monkeypatch):
    p=previews;recovery.generate_preview('request','short',0,p['source'])
    import finished_clip_review as finished
    state=p['read']();clip=next(c for c in finished.clips('request',state) if c['finished'])
    edit=edits.request('request',clip['asset_id'],dict(media_revision=clip['media_revision'],version=0,settings={'mode':'blurred','captions':False}))
    state=p['read']();executor=Mock();monkeypatch.setattr(p['tg'],'RENDER_EXECUTOR',executor)
    assert edits.resume_pending('request',state)==1
    assert executor.submit.call_args.args==(edits.run,'request',clip['asset_id'],edit['id'])
    import durable_jobs
    owner='other-worker';action='vertical-edit:'+clip['asset_id']+':'+edit['id']
    assert durable_jobs.claim(p['tg'].DB_PATH,'request',action,owner=owner)
    executor.reset_mock();assert edits.resume_pending('request',state)==0;executor.submit.assert_not_called()
    # Finalized batches are never resumed even after the lease disappears.
    state['schedule_requested_at']='finalized';assert edits.resume_pending('request',state)==0


def test_distinct_original_editor_drafts_have_distinct_render_receipt_identity(previews):
    p=previews;state=p['read']();asset=recovery.asset_id('request','short',state['result']['segments'][0],0)
    before=recovery.preview_ticket('request',state,asset)
    state['result']['segments'][0]['vertical_draft_revision']='a'*64
    first=recovery.preview_ticket('request',state,asset)
    state['result']['segments'][0]['vertical_draft_revision']='b'*64
    second=recovery.preview_ticket('request',state,asset)
    assert len({before['revision'],first['revision'],second['revision']})==3
    assert before['candidate_id']==first['candidate_id']==second['candidate_id']
    state['result']['segments'][0].pop('vertical_draft_revision')
    assert recovery.preview_ticket('request',state,asset)==before


def test_failed_audio_export_retains_exact_sanitized_diagnostics(previews,monkeypatch):
    import finished_clip_review,clip_completion,production_intelligence as evidence
    from boundary_specification import BoundaryReviewRequired
    from workflow_test_status import _render_edit_failures
    p=previews;recovery.generate_preview('request','short',0,p['source']);before=deepcopy(p['read']())
    clip=next(c for c in finished_clip_review.clips('request',before) if c['finished'])
    edit=edits.request('request',clip['asset_id'],dict(media_revision=clip['media_revision'],version=0,settings={'mode':'blurred','captions':False}))
    monkeypatch.setattr(p['tg'],'_ensure_render_source',lambda *a:p['source'])
    failure=BoundaryReviewRequired('EXPORTED_AUDIO_DIFFERS_FROM_SOURCE',edge='start',correlation=.97543,private_text='Never expose private speech')
    monkeypatch.setattr(clip_completion,'render_complete_clip',Mock(side_effect=failure))
    edits.run('request',clip['asset_id'],edit['id']);after=p['read']();held=after['vertical_edits'][clip['asset_id']]
    assert held['status']=='held' and held['failure_evidence_id']
    with evidence.database() as db:projected=_render_edit_failures(db,'request',after)
    assert projected[0]['diagnostics']['category']=='EXPORTED_AUDIO_DIFFERS_FROM_SOURCE'
    assert projected[0]['diagnostics']['correlation']==.97543 and projected[0]['diagnostics']['edge']=='start'
    assert 'private_text' not in str(projected) and 'Never expose' not in str(projected)
    assert after['result']==before['result'] and after.get('website_clip_reviews')==before.get('website_clip_reviews')
    old=deepcopy(after);old['vertical_edits'][clip['asset_id']].pop('failure_evidence_id')
    with evidence.database() as db:missing=_render_edit_failures(db,'request',old)
    assert missing[0]['evidence_available'] is False and 'diagnostics' not in missing[0]


def test_render_failure_evidence_is_bounded_and_explicitly_truncated():
    from boundary_specification import BoundaryReviewRequired
    failure=BoundaryReviewRequired('EXPORTED_AUDIO_DIFFERS_FROM_SOURCE',private_text='x'*50000)
    details=edits._failure_diagnostics(failure)
    assert details['category']=='EXPORTED_AUDIO_DIFFERS_FROM_SOURCE' and details['truncated'] is True
    assert details['original_bytes']>16384 and 'private_text' not in details


def test_normal_processing_has_no_editor_database_dependency(monkeypatch):
    import production_intelligence as evidence
    database=Mock(side_effect=AssertionError('No editor ledger is needed'))
    monkeypatch.setattr(evidence,'database',database)
    assert edits.resume_pending('normal-intake',{'stage':'processing'})==0
    database.assert_not_called()
