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


@pytest.fixture
def cover_fixture(previews,monkeypatch):
    p=previews;recovery.generate_preview('request','short',0,p['source'])
    import finished_clip_review as finished
    clip=next(c for c in finished.clips('request',p['read']()) if c['finished'])
    state=p['read']();state['copy_drafts']=[dict(asset_id=clip['asset_id'],asset_type='9:16_SHORT',video_title='Exact owner title',social_caption='Exact owner caption',copy_status='edited',user_edited=True)];p['write'](state)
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
    def cover(video,title,destination):
        renders.append((str(video),title));destination.write_bytes(b'isolated JPEG fixture '+title.encode())
        return {'sha256':hashlib.sha256(destination.read_bytes()).hexdigest()}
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
