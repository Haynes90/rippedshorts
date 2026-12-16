
import copy,json
from unittest.mock import Mock
import pytest
from test_finished_clip_review import review,read_state,save_state,render_fixture

@pytest.fixture
def studio(review,monkeypatch):
    r=review;s=render_fixture(r);clip=s['result']['segments'][0];a,b=clip['start'],clip['end'];clip['words']=[dict(start=a+i,end=min(b,a+i+.8),text=text) for i,text in enumerate(['A','complete','thought.'])];save_state(r,s)
    executor=Mock();monkeypatch.setattr(r['tg'],'RENDER_EXECUTOR',executor)
    r['engine']='/api/ripped-shorts/review/'+r['token']+'/clip/existing:short:1/engine';r['executor']=executor
    return r

def test_original_workspace_saved_draft_survives_readback_without_owner_decisions(studio):
    r=studio;before=read_state(r);url=r['engine']
    shell=r['client'].get(url);assert shell.status_code==200 and 'engine-config' in shell.text and "connect-src 'self'" in shell.headers['content-security-policy']
    result=r['client'].get(url+'/studio/asset');assert result.status_code==200;draft=result.json()['drafts'][0]
    draft['caption_appearance']['color_preset']='cinema_yellow';draft['packaging']['cues'][0]['text']='Corrected caption'
    response=r['client'].put(url+'/studio/asset/draft',json=draft);assert response.status_code==200,response.text
    saved=response.json();assert saved['revision']==2
    assert r['client'].get(url+'/studio/asset').json()['drafts'][0]==saved
    assert r['client'].put(url+'/studio/asset/draft',json=draft).json()==saved  # lost acknowledgement
    after=read_state(r)
    for key in ['result','copy_drafts','website_clip_reviews','creator_approval','schedule_requested_at']:assert after.get(key)==before.get(key)
    assert r['executor'].submit.call_count==0

def test_explicit_export_idempotency_and_pending_previous_media(studio):
    r=studio;url=r['engine'];draft=r['client'].get(url+'/studio/asset').json()['drafts'][0];draft['caption_appearance']['size_preset']='large'
    saved=r['client'].put(url+'/studio/asset/draft',json=draft).json()
    body=dict(draft_id='draft',revision=saved['revision'],snapshot=saved)
    first=r['client'].post(url+'/studio/asset/export',json=body);assert first.status_code==200,first.text
    again=r['client'].post(url+'/studio/asset/export',json=body);assert again.status_code==200,again.text
    assert first.json()['job_id']==again.json()['job_id'] and r['executor'].submit.call_count==1
    jobs=r['client'].get(url+'/studio/asset').json()['jobs'];assert jobs[0]['status']=='queued' and jobs[1]['status']=='completed'
    assert not read_state(r).get('schedule_requested_at')

def test_contract_rejects_changed_speech_timing_and_stale_drafts(studio):
    r=studio;url=r['engine'];draft=r['client'].get(url+'/studio/asset').json()['drafts'][0];bad=copy.deepcopy(draft);bad['scenes'][0]['start']+=.1
    assert r['client'].put(url+'/studio/asset/draft',json=bad).status_code==409
    bad=copy.deepcopy(draft);bad['packaging']['cues'][0]['end']+=.01
    assert r['client'].put(url+'/studio/asset/draft',json=bad).status_code==409
    draft['caption_appearance']['size_preset']='large';saved=r['client'].put(url+'/studio/asset/draft',json=draft).json()
    draft['caption_appearance']['size_preset']='small';assert r['client'].put(url+'/studio/asset/draft',json=draft).status_code==409
    assert r['client'].get(url+'/studio/asset').json()['drafts'][0]==saved

def test_technical_and_frozen_sessions_cannot_mutate_engine(studio,monkeypatch):
    import caption_review_web as web
    r=studio;url=r['engine'];draft=r['client'].get(url+'/studio/asset').json()['drafts'][0];before=read_state(r)
    with monkeypatch.context() as m:
        m.setattr(web,'_session',lambda _:dict(request_id='existing',purpose='technical_validation'))
        assert r['client'].put(url+'/studio/asset/draft',json=draft).status_code==403
        assert r['client'].post(url+'/studio/asset/export',json={}).status_code==403
    assert read_state(r)==before
    before['schedule_requested_at']='retained-receipt';save_state(r,before)
    assert r['client'].put(url+'/studio/asset/draft',json=draft).status_code==409
    assert r['client'].get(url+'/studio/asset').status_code==200

def test_cleanup_does_not_prevent_export_playback_or_trigger_source_download(studio,monkeypatch):
    r=studio;url=r['engine'];response=r['client'].get(url+'/studio/asset/source-preview')
    assert response.status_code==200 and response.json()['status']=='failed'
    assert r['client'].get(url+'/studio/asset/source').status_code==409
    assert r['client'].get(url.replace('existing:short:1','existing:highlight:1')+'/studio/asset').status_code==409
    assert r['client'].post(url+'/publish/covers/config',json={}).status_code==404

def test_caption_preview_contract_comes_from_original_whole_cue_painter(studio,monkeypatch):
    import autoclip_project
    r=studio;d=r['client'].get(r['engine']+'/studio/asset').json()['drafts'][0]
    from autoclip_components.engine_imports import PREFIX
    import importlib
    painter=importlib.import_module(PREFIX+'.services.studio.packaging_render')
    monkeypatch.setattr(painter,'_words',lambda *_:pytest.fail('Do not estimate karaoke word timing'))
    contract=autoclip_project.caption_contract(d)
    assert set(contract['positions'])=={'upper','bottom','lower'}
    assert contract['positions']['upper']>contract['positions']['bottom']>contract['positions']['lower']
    assert contract['sizes']['large']>contract['sizes']['medium']>contract['sizes']['small']


@pytest.mark.parametrize('value',[[],3,'invalid'])
def test_malformed_draft_envelope_returns_actionable_conflict(studio,value):
    r=studio;before=read_state(r)
    assert r['client'].put(r['engine']+'/studio/asset/draft',json=value).status_code==409
    assert read_state(r)==before and r['executor'].submit.call_count==0

def test_stale_thumbnail_export_and_nonfinite_frame_are_rejected(studio):
    r=studio;before=read_state(r);url=r['engine']
    for at in ('nan','inf','not-a-number','-1','999999'):
        assert r['client'].get(url+'/studio/asset/frame?at='+at).status_code==409
    assert r['client'].get(url+'/publish/covers/asset/clips/studio-stale/file').status_code==409
    assert r['client'].post(url+'/publish/covers/asset/clips/studio-stale',json={}).status_code==409
    assert read_state(r)==before


def test_pending_draft_preserves_exact_completed_engine_job_and_version(studio,monkeypatch):
    import studio_editor,production_intelligence as evidence
    r=studio;state=read_state(r);data=studio_editor.data
    monkeypatch.setattr(studio_editor,'data',lambda *a,**kw:{**data(*a,**kw),'media_receipt_id':'current-receipt'})
    current=r['client'].get(r['engine']+'/studio/asset').json()['drafts'][0]
    state['vertical_edits']={'existing:short:1':dict(id='new-job',status='pending',created_at='now',engine_draft={**current,'revision':5})};save_state(r,state)
    evidence.record('vertical_edit','vertical-edit:previous-job',dict(request_id='existing',asset_id='existing:short:1',edit=dict(id='previous-job',engine_draft={**current,'revision':4})))
    evidence.record('vertical_success','vertical-edit:previous-job:success',dict(clip=dict(media_receipt_id='current-receipt')))
    jobs=r['client'].get(r['engine']+'/studio/asset').json()['jobs']
    assert jobs[0]['job_id']=='new-job' and jobs[0]['status']=='queued'
    assert jobs[-1]['job_id']=='previous-job' and jobs[-1]['revision']==4 and jobs[-1]['status']=='completed'


def test_embedded_config_escapes_script_termination(studio,monkeypatch):
    import autoclip_project
    r=studio;attack='</script><script>alert(1)</script>'
    monkeypatch.setattr(autoclip_project,'config',lambda *a,**kw:{'title':attack})
    html=r['client'].get(r['engine']).text
    assert attack not in html and '\\u003c/script>' in html



def test_saved_metadata_does_not_admit_initial_video_render(studio):
    r=studio;url=r['engine'];before=read_state(r)
    draft=r['client'].get(url+'/studio/asset').json()['drafts'][0]
    draft['title']='Independent publishing label'
    saved=r['client'].put(url+'/studio/asset/draft',json=draft).json()
    response=r['client'].post(url+'/studio/asset/export',json=dict(draft_id='draft',revision=saved['revision'],snapshot=saved))
    assert response.status_code==409 and 'No video changes' in response.text
    assert r['executor'].submit.call_count==0
    after=read_state(r)
    assert after['result']==before['result'] and after.get('website_clip_reviews')==before.get('website_clip_reviews')
    assert after['autoclip_drafts']['existing:short:1']['draft']['title']==draft['title']


def test_visual_identity_ignores_only_nonvisual_metadata(studio):
    import autoclip_draft
    r=studio;draft=r['client'].get(r['engine']+'/studio/asset').json()['drafts'][0]
    original=autoclip_draft.render_identity(draft)
    changed=copy.deepcopy(draft);changed.update(title='Metadata',revision=99,updated_at='later')
    assert autoclip_draft.render_identity(changed)==original
    changed['caption_appearance']['size_preset']='large'
    assert autoclip_draft.render_identity(changed)!=original
    changed=copy.deepcopy(draft);changed['packaging']['cues'][0]['text']='Caption correction'
    assert autoclip_draft.render_identity(changed)!=original
    changed=copy.deepcopy(draft);changed['scenes'][0]['crop_x']=.75
    assert autoclip_draft.render_identity(changed)!=original


def test_changed_held_draft_compares_with_verified_media_not_failed_settings(studio):
    r=studio;url=r['engine'];before=read_state(r)
    draft=r['client'].get(url+'/studio/asset').json()['drafts'][0]
    draft['subtitles']=False;draft['packaging']['captions_enabled']=False;draft['scenes'][0]['crop_x']=.75
    failed=r['client'].put(url+'/studio/asset/draft',json=draft).json()
    first=r['client'].post(url+'/studio/asset/export',json=dict(draft_id='draft',revision=failed['revision'],snapshot=failed));assert first.status_code==200
    state=read_state(r);state['vertical_edits']['existing:short:1'].update(status='held',error_type='IsolatedRenderFailure');save_state(r,state)
    revised=copy.deepcopy(failed);revised['scenes'][0]['crop_x']=.5
    saved=r['client'].put(url+'/studio/asset/draft',json=revised).json()
    response=r['client'].post(url+'/studio/asset/export',json=dict(draft_id='draft',revision=saved['revision'],snapshot=saved))
    assert response.status_code==200,response.text
    assert response.json()['job_id']!=first.json()['job_id'] and r['executor'].submit.call_count==2
    assert read_state(r)['result']==before['result'] and read_state(r).get('website_clip_reviews')==before.get('website_clip_reviews')
