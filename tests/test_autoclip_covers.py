from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import hashlib
import pytest
import render_recovery as recovery
import vertical_covers as covers
from test_preview_vertical_slice import previews
from test_boundary_specification import passage

REAL_QUEUE=covers.queue
REAL_SOURCE_PREPARE=__import__('studio_source').prepare


@pytest.fixture
def cover_fixture(previews,monkeypatch):
    p=previews;recovery.generate_preview('request','short',0,p['source'])
    import finished_clip_review as finished
    clip=next(c for c in finished.clips('request',p['read']()) if c['finished'])
    state=p['read']();state['copy_drafts']=[dict(asset_id=clip['asset_id'],asset_type='9:16_SHORT',video_title='Exact owner title',social_caption='Exact owner caption',copy_status='edited',user_edited=True)];state['video_path']=str(p['source']);state['source_validation'].update(status='verified',request_id='request',source_id=state['parsed']['video_id'],size=p['source'].stat().st_size);p['write'](state)
    monkeypatch.setattr(__import__('studio_source'),'prepare',lambda *a,**k:{'status':'completed'})
    images={};files=Mock();uploaded=[];renders=[]
    def create(**kwargs):
        body=kwargs['body'];data=Path(kwargs['media_body']._filename).read_bytes();fid='cover-'+str(len(images))
        images[fid]=dict(id=fid,size=str(len(data)),mimeType='image/jpeg',md5Checksum=hashlib.md5(data).hexdigest(),parents=body['parents'],appProperties=body['appProperties'],trashed=False)
        uploaded.append(fid)
        return SimpleNamespace(execute=lambda:{'id':fid})
    files.create.side_effect=create
    files.get.side_effect=lambda fileId,**kwargs:SimpleNamespace(execute=lambda:deepcopy(images[fileId]))
    files.list.side_effect=lambda **kwargs:SimpleNamespace(execute=lambda:{'files':list(images.values())})
    monkeypatch.setattr(__import__('google_drive'),'drive_service',lambda:SimpleNamespace(files=lambda:files))
    def cover(video,title,destination,**source_context):
        renders.append((str(video),title));destination.write_bytes(b'isolated JPEG fixture '+title.encode())
        return {'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(video).read_bytes()).hexdigest(),'source_frame':source_context.get('origin')}
    monkeypatch.setattr(__import__('vertical_engine'),'cover',cover)
    executor=Mock();monkeypatch.setattr(p['tg'],'RENDER_EXECUTOR',executor)
    monkeypatch.setattr(covers,'queue',REAL_QUEUE)
    return dict(**p,clip=clip,images=images,cover_files=files,uploaded=uploaded,cover_renders=renders,executor=executor)


def test_cover_retention_reuses_receipt_and_preserves_exact_copy(cover_fixture):
    p=cover_fixture;asset=p['clip']['asset_id'];before=deepcopy(p['read']())
    assert covers.queue('request',asset)=='cover_requested'
    covers.generate('request',asset)
    after=p['read']();assert after['cover_requests'][asset]['status']=='complete'
    assert after['vertical_covers'][asset]['title']=='Exact owner title'
    assert p['cover_renders'][0][0]==str(p['source'])  # Original footage, never burned preview.
    assert after['vertical_covers'][asset]['source_frame']['kind']=='video_frame'
    for key in ['copy_drafts','result','website_clip_reviews','creator_approval']:assert after.get(key)==before.get(key)
    assert covers.queue('request',asset)=='already_available'
    covers.generate('request',asset)
    assert len(p['uploaded'])==len(p['cover_renders'])==1 and len(p['calls'])==1
    changed=p['read']();changed['copy_drafts'][0]['social_caption']='New caption only';p['write'](changed)
    assert covers.queue('request',asset)=='already_available'
    assert len(p['cover_renders'])==1


def test_uncertain_accepted_cover_upload_reconciles_without_duplicate(cover_fixture):
    p=cover_fixture;asset=p['clip']['asset_id'];original=p['cover_files'].create.side_effect
    def lost_response(**kwargs):
        original(**kwargs)
        return SimpleNamespace(execute=Mock(side_effect=TimeoutError('isolated lost response')))
    p['cover_files'].create.side_effect=lost_response
    covers.queue('request',asset);covers.generate('request',asset)
    assert p['read']()['cover_requests'][asset]['status']=='held'
    assert len(p['uploaded'])==1
    covers.queue('request',asset);covers.generate('request',asset)
    assert p['read']()['cover_requests'][asset]['status']=='complete'
    assert len(p['uploaded'])==len(p['cover_renders'])==1


def test_unknown_cover_upload_is_not_replayed_when_listing_is_empty(cover_fixture):
    p=cover_fixture;asset=p['clip']['asset_id']
    p['cover_files'].create.side_effect=lambda **kwargs:SimpleNamespace(execute=Mock(side_effect=TimeoutError('isolated unknown outcome')))
    covers.queue('request',asset);covers.generate('request',asset)
    assert p['cover_files'].create.call_count==1
    covers.queue('request',asset);covers.generate('request',asset)
    assert p['cover_files'].create.call_count==1 and p['read']()['cover_requests'][asset]['status']=='held'


def test_preapproval_cover_worker_retains_unselected_artwork_without_copy(cover_fixture):
    p=cover_fixture;asset=p['clip']['asset_id'];state=p['read']();state['copy_drafts']=[];p['write'](state);before=deepcopy(state)
    title=covers.preview_title(state,asset,p['clip'])
    assert covers.queue('request',asset)=='cover_requested'
    covers.generate('request',asset)
    after=p['read']();assert after['cover_requests'][asset]['status']=='complete'
    assert after['vertical_covers'][asset]['title']==title
    assert after['copy_drafts']==[] and len(p['uploaded'])==1
    for key in ('result','website_clip_reviews','creator_approval','schedule_master'):assert after.get(key)==before.get(key)
    assert not after.get('schedule_requested_at')


def test_preview_title_fallback_cannot_admit_native_horizontal_cover(cover_fixture,monkeypatch):
    import finished_clip_review
    p=cover_fixture;before=deepcopy(p['read']());asset=p['clip']['asset_id']
    monkeypatch.setattr(finished_clip_review,'clips',lambda *a:[{**p['clip'],'format':'16:9'}])
    with pytest.raises(ValueError,match='verified playable Short'):covers.queue('request',asset)
    assert p['read']()==before and p['executor'].submit.call_count==0



def test_changed_source_binding_cannot_upload_or_replace_previous_cover(cover_fixture,monkeypatch):
    import vertical_engine
    p=cover_fixture;asset=p['clip']['asset_id'];state=p['read']()
    prior={'receipt_id':'historical-cover','sha256':'preserve-existing-artwork'}
    state['vertical_covers']={asset:deepcopy(prior)};p['write'](state)
    original=vertical_engine.cover
    def change_after_render(*args,**kwargs):
        proof=original(*args,**kwargs);state=p['read']();state['source_validation']['source_sha256']='f'*64;p['write'](state);return proof
    monkeypatch.setattr(vertical_engine,'cover',change_after_render)
    covers.queue('request',asset);covers.generate('request',asset)
    assert p['cover_files'].create.call_count==0
    after=p['read']();assert after['vertical_covers'][asset]==prior
    assert after['cover_requests'][asset]['status']=='held'



def test_cover_source_resource_lease_can_be_reused_for_a_later_revision(cover_fixture,monkeypatch):
    import studio_source,durable_jobs,audio_master_handoff
    p=cover_fixture;asset=p['clip']['asset_id'];owners=[]
    monkeypatch.setattr(studio_source,'prepare',REAL_SOURCE_PREPARE)
    monkeypatch.setattr(p['tg'],'_ensure_render_source',lambda *a,**k:p['source'])
    for _ in range(2):
        result=studio_source.prepare('request',asset,p['read'](),purpose='cover')
        assert result['status']=='completed'
        lease=result['source_lease'];owners.append(lease['owner'])
        durable_jobs.finish(audio_master_handoff.DB_PATH,'request',lease['action'],owner=lease['owner'])
        with __import__('production_intelligence').database() as db:
            assert db.execute('SELECT state FROM durable_job_leases WHERE job_id=? AND action=?',('request',lease['action'])).fetchone()[0]=='RELEASED'
    assert len(set(owners))==2



def test_unknown_cover_contract_holds_once_with_evidence_before_media_work(cover_fixture):
    import production_intelligence as evidence
    p=cover_fixture;asset=p['clip']['asset_id'];covers.queue('request',asset)
    state=p['read']();state['cover_requests'][asset]['source_frame_contract']='unsupported-contract';p['write'](state)
    covers.generate('request',asset)
    held=p['read']()['cover_requests'][asset]
    assert held['status']=='held' and held['failure_stage']=='thumbnail_source_contract'
    assert held['failure_evidence_id'] and held['diagnostics']['retryable'] is False
    assert p['uploaded']==[] and p['cover_renders']==[]
    with evidence.database() as db:
        record=recovery._get(db,held['failure_evidence_id'],'vertical_cover_failure')
    assert record['request_id']=='request' and record['asset_id']==asset
    before=p['executor'].submit.call_count;covers.resume_pending('request',p['read']())
    assert p['executor'].submit.call_count==before
