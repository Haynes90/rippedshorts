"""Exact retained receipt/playback projection; no provider or render workload."""
from fastapi.testclient import TestClient
from test_preview_vertical_slice import previews
from test_boundary_specification import passage
import render_recovery as recovery

def test_static_verified_short_receives_scoped_playback_compatibility(previews,monkeypatch):
    import caption_review_web as web
    p=previews;s=p['read']();s['result']['segments'][0]['framing']={'points':[{'start':0.,'crop_x':.2,'mode':'crop'}]};p['write'](s)
    clip=recovery.generate_preview('request','short',0,p['source']);before=p['read']();seen=[]
    monkeypatch.setattr(web,'_preview_response',lambda artifact:seen.append(artifact) or {'ok':True})
    with TestClient(p['app']) as client:
        response=client.get('/api/ripped-shorts/review/'+p['token']+'/clip/'+clip['boundary_asset_id']+'/media')
    assert response.status_code==200 and seen[-1].get('vertical_playback') is True
    assert seen[-1]['sha256'] and p['read']()==before

def test_original_editor_export_uses_same_verified_playback_contract(previews):
    import autoclip_project,finished_clip_review
    p=previews;clip=recovery.generate_preview('request','short',0,p['source']);before=p['read']();asset=clip['boundary_asset_id']
    current=next(c for c in finished_clip_review.clips('request',before) if c['asset_id']==asset)
    artifact=autoclip_project.retained_export('request',before,asset,'media-'+current['media_revision'])
    assert artifact.get('vertical_playback') is True and artifact['sha256'] and p['read']()==before
