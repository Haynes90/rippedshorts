"""Existing source lifecycle and retained-media delivery; isolated SQLite/Drive only."""
import copy
import hashlib
import json
from datetime import datetime,timedelta,timezone
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
import render_recovery as recovery
import production_intelligence as evidence
from test_preview_vertical_slice import previews
from test_boundary_specification import passage
from test_workflow_test_status import complete


@pytest.fixture
def processed(previews,monkeypatch):
    p=previews;tg=p['tg']
    monkeypatch.setenv('DATA_DIR',str(p['tmp']))
    monkeypatch.setattr(tg,'SOURCE_DIR',p['tmp']/'sources')
    service=Mock();service.files.return_value=p['files']
    monkeypatch.setattr(__import__('google_drive'),'drive_service',lambda:service)
    state=p['read']();state['result']['segments']=state['result']['segments'][:1]
    source=tg.SOURCE_DIR/'telegram-request'/'source.mp4';source.parent.mkdir(parents=True)
    source.write_bytes(p['source'].read_bytes());state['video_path']=str(source)
    p['write'](state)
    for lane in recovery.LANES:recovery.generate_preview('request',lane,0,source)
    with evidence.database() as db:
        for lane,(key,_) in recovery.LANES.items():
            recovery._put(db,'preview_discovery_checkpoint','preview-discovery-checkpoint:request:'+lane,
                dict(cursor=1,coverage=['topic-1','full-source'],stop_reason='no_novel_candidates',
                     binding=recovery.preview_source_binding(p['read']()),
                     pool_revision=recovery.digest([{k:c.get(k) for k in ('candidate_id','start','end','transcript','boundary_specification_id')} for c in p['read']()[key]['segments']])))
            recovery._put(db,'preview_discovery_status','preview-discovery-status:request:'+lane,dict(source_scope_count=1))
    return dict(**p,managed_source=source)


def test_source_processing_complete_before_any_owner_or_schedule_approval(processed):
    p=processed;state=p['read']();before=copy.deepcopy(state)
    with evidence.database() as db:result=recovery.source_processing_status(db,'request',state,'both')
    assert result['eligible'] and not result['deferred_assets']
    assert not state.get('website_clip_reviews') and not state.get('schedule_master')
    assert p['read']()==before
    clocks=p['tg']._source_cache_eligibility(set())
    assert clocks[p['managed_source'].parent.resolve()] is not None


@pytest.mark.parametrize('change',['live_lease','budget_checkpoint','missing_coverage','owner_adjustment','pending_candidate','changed_source','changed_boundaries'])
def test_real_processing_dependencies_continue_to_protect_source(processed,change):
    p=processed;state=p['read']()
    with evidence.database() as db:
        if change=='live_lease':
            __import__('durable_jobs').ensure_schema(db)
            db.execute('INSERT INTO durable_job_leases(job_id,action,owner,lease_until,state,updated_at) VALUES(?,?,?,?,?,?)',
                ('request','preview-discovery:short','worker',(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat(),'RUNNING','now'))
        if change in ('budget_checkpoint','missing_coverage'):
            key='preview-discovery-checkpoint:request:short'
            saved=recovery._get(db,key,'preview_discovery_checkpoint')
            if change=='budget_checkpoint':saved['stop_reason']='discovery_time_budget'
            else:saved['coverage']=['topic-1']
            db.execute('UPDATE intelligence_records SET payload=?,digest=? WHERE record_id=?',(evidence.encoded(saved),evidence.identity(saved),key))
        if change=='owner_adjustment':state['website_clip_reviews']={'request:short:12':{'choice':'request_adjustment','feedback':'Keep the complete opening'}}
        if change=='changed_source':state['source_validation']['source_sha256']='changed'
        if change=='changed_boundaries':state['result']['segments'][0]['end']+=1
        if change=='pending_candidate':state['result']['segments'].append({**copy.deepcopy(state['result']['segments'][0]),'candidate_id':'new','candidate_number':88})
        assert not recovery.source_processing_status(db,'request',state,'both')['eligible']


def test_retained_export_duplicates_removed_immediately_without_touching_source_or_media(processed):
    p=processed;root=p['tmp']/'sources'/'telegram-request'/'previews'
    assert not list(root.glob('*.mp4'))
    assert p['managed_source'].is_file()
    assert len(p['objects'])==2 and len(p['blobs'])==2
    with evidence.database() as db:
        assert db.execute("SELECT COUNT(*) FROM intelligence_records WHERE kind='local_artifact_cleanup'").fetchone()[0]==2
    before=copy.deepcopy(p['read']())
    for lane in recovery.LANES:recovery.generate_preview('request',lane,0,p['managed_source'])
    assert p['read']()==before and len(p['calls'])==2 and p['files'].create.call_count==2


def test_source_removal_preserves_real_gallery_copy_and_owner_review(processed):
    p=processed;tg=p['tg'];before=copy.deepcopy(p['read']())
    tg._purge_expired_local_artifacts(paths={p['managed_source']})
    assert not p['managed_source'].exists() and p['read']()==before
    base='/api/ripped-shorts/review/'+p['token']
    with TestClient(p['app']) as client:
        data=client.get(base).json();assert len(data['clips'])==2
        for clip in data['clips']:
            response=client.get(base+'/clip/'+clip['asset_id']+'/media')
            assert response.status_code==200 and response.content
        clip=data['clips'][0]
        saved=client.post(base+'/clip/'+clip['asset_id'],json={'choice':'approve','version':0,'playback_verified':True,'framing_verified':True,'media_revision':clip['media_revision']})
        assert saved.status_code==200 and not saved.json()['scheduling_started']
        assert client.get(base).json()['preview_review_completed']==1
        assert not client.get(base).json()['schedule_requested']
    assert not p['managed_source'].exists() and len(p['calls'])==2


def test_unavailable_or_changed_drive_media_never_releases_local_export(previews,monkeypatch):
    p=previews;tg=p['tg'];monkeypatch.setattr(tg,'SOURCE_DIR',p['tmp']/'sources')
    service=Mock();service.files.return_value=p['files']
    monkeypatch.setattr(__import__('google_drive'),'drive_service',lambda:service)
    original=tg._release_retained_preview_export
    monkeypatch.setattr(tg,'_release_retained_preview_export',lambda *a:0)
    clip=recovery.generate_preview('request','short',0,p['source'])
    state=p['read']();item=recovery.preview_ticket('request',state,'request:short:12')
    path=tg.SOURCE_DIR/'telegram-request'/'previews'/(recovery.digest(item)+'.mp4')
    assert path.is_file()
    obj=p['objects'][next(iter(p['objects']))];obj['trashed']=True
    assert original('request',item,clip,path)==0 and path.is_file()
    obj['trashed']=False;obj['md5Checksum']='changed'
    assert original('request',item,clip,path)==0 and path.is_file()
    p['files'].get.side_effect=ConnectionError('unavailable')
    with pytest.raises(ConnectionError):original('request',item,clip,path)
    assert path.is_file()


def test_external_user_owned_original_is_never_cleanup_eligible(processed):
    p=processed;state=p['read']();state['video_path']=str(p['source']);p['write'](state)
    clocks=p['tg']._source_cache_eligibility(set())
    assert clocks.get(p['source'].parent.resolve()) is None
    assert p['source'].is_file()


def test_inventory_is_read_only_and_identifies_real_duplicate_bytes(processed):
    p=processed;root=p['tmp'];a=root/'review-previews'/'one.mp4';a.parent.mkdir()
    a.write_bytes(b'Identical disposable cache');b=a.with_name('two.mp4');b.write_bytes(a.read_bytes())
    transcript=root/'retained-transcript.json';transcript.write_text('{"private_text":"never_export_this"}')
    before=copy.deepcopy(p['read']());report=p['tg']._storage_inventory()
    assert report['file_count']>=4 and report['categories']['source_video']==p['managed_source'].stat().st_size
    assert any(set(group['paths'])=={'review-previews/one.mp4','review-previews/two.mp4'} for group in report['duplicates'])
    assert 'never_export_this' not in json.dumps(report) and p['read']()==before
    assert a.exists() and b.exists() and transcript.exists()


def test_storage_inventory_requires_both_existing_service_secrets_and_get_is_read_only(processed,monkeypatch):
    p=processed;monkeypatch.setenv('SCHEDULE_MASTER_SHARED_SECRET','schedule-test');monkeypatch.setenv('RIPPED_SHORTS_SHARED_SECRET','operator-test')
    evidence.record('storage_cleanup_inventory','storage-lifecycle-latest',{'phase':'after_cleanup','removed_bytes':123})
    dbpath=p['tmp']/'isolated.db'
    # Flush setup writes before comparing physical DB bytes: closing a read-only
    # WAL snapshot may otherwise checkpoint already committed fixture writes.
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(dbpath)) as db:db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    before=dbpath.read_bytes()
    path='/api/ripped-shorts/test-runs/request?include_storage=true'
    with TestClient(p['app']) as client:
        assert client.get(path).status_code==401
        assert client.get(path,headers={'x-schedule-master-secret':'schedule-test'}).status_code==401
        result=client.get(path,headers={'x-schedule-master-secret':'schedule-test','x-ripped-shorts-secret':'operator-test'})
        assert result.status_code==200 and result.json()['storage'][0]['payload']['removed_bytes']==123
    assert dbpath.read_bytes()==before


def test_concurrent_owner_change_prevents_source_unlink(processed,monkeypatch):
    p=processed;tg=p['tg'];original=tg._source_cache_eligibility
    def changed(*args):
        result=original(*args);state=p['read']();state['copy_drafts']=[{'social_caption':'New owner wording'}];p['write'](state)
        return result
    monkeypatch.setattr(tg,'_source_cache_eligibility',changed)
    tg._purge_expired_local_artifacts(paths={p['managed_source']})
    assert p['managed_source'].exists() and p['read']()['copy_drafts'][0]['social_caption']=='New owner wording'


def test_missing_remote_retention_blocks_full_source_cleanup(processed):
    p=processed
    for obj in p['objects'].values():obj['trashed']=True
    assert p['tg']._source_cache_eligibility(set())[p['managed_source'].parent.resolve()] is None
    p['tg']._purge_expired_local_artifacts(paths={p['managed_source']})
    assert p['managed_source'].exists()


def test_source_cleanup_preserves_transcript_database_and_user_owned_media(processed):
    p=processed;root=p['tmp'];transcript=p['managed_source'].with_name('transcript.json');transcript.write_text('{"retained":true}')
    original=root/'user-original.mp4';original.write_bytes(b'Owner original')
    p['tg']._purge_expired_local_artifacts(paths={p['managed_source'],transcript,original})
    assert not p['managed_source'].exists() and transcript.exists() and original.read_bytes()==b'Owner original'
    assert (root/'isolated.db').exists()


def test_source_removal_preserves_schedule_and_publication_contracts(processed,complete):
    from workflow_test_status import project
    p=processed;state,creators,receipt=complete
    state['video_path']=str(p['managed_source']);before=copy.deepcopy(state)
    initial=project('request',state,creators,receipt)
    p['tg']._purge_expired_local_artifacts(paths={p['managed_source']})
    assert not p['managed_source'].exists()
    after=project('request',state,creators,receipt)
    assert initial['overall_status']==after['overall_status']=='READY_FOR_LIVE_CANARY'
    assert after['checkpoints']['SCHEDULER_ACCEPTED']['status']=='PASSED'
    assert after['public_publication_complete'] is False  # No actual destination operation authorized.
    assert after['real_platform_acknowledgment'] is False
    assert state==before and receipt['asset_group_ids']==initial['checkpoints']['SCHEDULER_ACCEPTED']['evidence']['asset_group_ids']


@pytest.mark.parametrize('marker',['copy_review_completed_at','schedule_requested_at','schedule_master'])
def test_finalized_pre_checkpoint_batch_uses_existing_scope_and_exact_media(processed,marker):
    p=processed;state=p['read']();state[marker]='existing-authoritative-finalization';p['write'](state)
    with evidence.database() as db:
        db.execute("DELETE FROM intelligence_records WHERE kind IN ('preview_discovery_checkpoint','preview_discovery_status')")
        before=copy.deepcopy(state)
        result=recovery.source_processing_status(db,'request',state,'both')
    assert result['eligible'] and p['read']()==before
    assert not state.get('website_clip_reviews')  # Cleanup does not create approvals.
    assert p['tg']._source_cache_eligibility(set())[p['managed_source'].parent.resolve()] is not None


def test_finalization_cannot_release_pending_media_or_live_worker(processed):
    p=processed;state=p['read']();state['schedule_requested_at']='existing-finalization'
    state['result']['segments'].append({**copy.deepcopy(state['result']['segments'][0]),'candidate_id':'pending','candidate_number':90})
    with evidence.database() as db:
        assert not recovery.source_processing_status(db,'request',state,'both')['eligible']
        state['result']['segments'].pop()
        __import__('durable_jobs').ensure_schema(db)
        db.execute('INSERT INTO durable_job_leases(job_id,action,owner,lease_until,state,updated_at) VALUES(?,?,?,?,?,?)',
            ('request','preview-discovery:short','worker',(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat(),'RUNNING','now'))
        assert not recovery.source_processing_status(db,'request',state,'both')['eligible']


@pytest.mark.parametrize('failure',[None,'identity','binding','missing','storage','outside_retained'])
def test_interactive_source_restore_reuses_retention_and_preserves_concurrent_owner_work(processed,monkeypatch,failure):
    import studio_source,workflow_reliability,audio_master_handoff
    p=processed;tg=p['tg'];path=p['managed_source'];original=path.read_bytes();state=p['read']()
    state['parsed']={**state.get('parsed',{}),'video_id':'source'}
    state['source_validation'].update(status='verified',request_id='request',source_id='source',size=len(original),source_sha256=hashlib.sha256(original).hexdigest())
    p['write'](state);path.unlink()
    with evidence.database() as db:
        for lane in recovery.LANES:
            key='preview-discovery-checkpoint:request:'+lane
            checkpoint=recovery._get(db,key,'preview_discovery_checkpoint');checkpoint['binding']=recovery.preview_source_binding(state)
            db.execute('UPDATE intelligence_records SET payload=?,digest=? WHERE record_id=?',(evidence.encoded(checkpoint),evidence.identity(checkpoint),key))
    monkeypatch.setattr(audio_master_handoff,'DATA_DIR',p['tmp'])
    monkeypatch.setattr(workflow_reliability,'storage_admission',lambda *a:{'admitted':failure!='storage'})
    monkeypatch.setattr(tg,'_has_usable_audio',lambda *_:True)
    download=Mock(side_effect=AssertionError('Interactive editing cannot reacquire the source'))
    monkeypatch.setattr(tg,'download_youtube_resilient',download)
    def restore(*_):
        latest=p['read']();latest['copy_drafts']=[{'asset_id':'request:short:12','video_title':'Concurrent owner title'}]
        latest['autoclip_drafts']={'request:short:12':{'draft':{'revision':9}}}
        if failure=='binding':latest['source_validation']['source_sha256']='f'*64
        p['write'](latest)
        if failure=='missing':return {}
        if failure=='outside_retained':
            outside=p['tmp'].parent/'retained-original.mp4';outside.write_bytes(original);return {'video_path':str(outside)}
        path.write_bytes(b'changed source' if failure=='identity' else original)
        return {'video_path':str(path)}
    retained=Mock(side_effect=restore);monkeypatch.setattr(tg,'reuse_from_drive',retained)
    before=p['read']()
    if failure:
        with pytest.raises(ValueError):studio_source.prepare('request','request:short:12',state)
    else:
        assert studio_source.prepare('request','request:short:12',state)['status']=='completed'
        latest=p['read']();assert latest['copy_drafts'][0]['video_title']=='Concurrent owner title'
        assert latest['autoclip_drafts']['request:short:12']['draft']['revision']==9
        assert latest['result']==before['result'] and latest.get('website_clip_reviews')==before.get('website_clip_reviews')
        assert path.read_bytes()==original and retained.call_count==1
        # An actual editor source lease protects the cache, without indefinite retention.
        with evidence.database() as db:
            assert recovery.source_processing_status(db,'request',latest,'both')['reason']=='active_worker'
            db.execute("UPDATE durable_job_leases SET lease_until='2000-01-01T00:00:00+00:00' WHERE action LIKE 'studio-source:%'")
        tg._purge_expired_local_artifacts(paths={path});assert not path.exists()
    download.assert_not_called()
    if failure=='storage':retained.assert_not_called()
    if failure not in ('storage',):assert p['read']()['copy_drafts'][0]['video_title']=='Concurrent owner title'


@pytest.mark.parametrize('condition',['outside','invalid_audio','changed_binding'])
def test_existing_source_preparation_never_deletes_originals_or_accepts_rebinding(processed,monkeypatch,condition):
    import studio_source,audio_master_handoff,workflow_reliability
    p=processed;state=p['read']();path=p['managed_source'];raw=path.read_bytes()
    state['source_validation'].update(status='verified',request_id='request',source_id='source',size=len(raw),source_sha256=hashlib.sha256(raw).hexdigest())
    if condition=='outside':
        path=p['tmp'].parent/'user-owned-original.mp4';path.write_bytes(raw);state['video_path']=str(path)
    p['write'](state);monkeypatch.setattr(audio_master_handoff,'DATA_DIR',p['tmp'])
    monkeypatch.setattr(workflow_reliability,'storage_admission',lambda *a:{'admitted':True})
    def usable(*_):
        if condition=='changed_binding':
            latest=p['read']();latest['source_validation']['source_sha256']='0'*64;p['write'](latest)
        return condition!='invalid_audio'
    monkeypatch.setattr(p['tg'],'_has_usable_audio',usable)
    restore=Mock(side_effect=AssertionError('Already retained source needs no download'));monkeypatch.setattr(p['tg'],'reuse_from_drive',restore)
    with pytest.raises(ValueError):studio_source.prepare('request','request:short:12',state)
    assert path.read_bytes()==raw;restore.assert_not_called()
