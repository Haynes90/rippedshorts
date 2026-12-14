import copy,hashlib,json,math
from unittest.mock import Mock
import pytest
import vertical_engine as engine
import vertical_covers
REAL_COVER_QUEUE=vertical_covers.queue
from test_review_copy_save import editor
from test_editorial_framing_review import review
from test_finished_clip_review import read_state,save_state


@pytest.fixture
def studio(editor,monkeypatch):
    r=editor;monkeypatch.setattr(vertical_covers,'queue',REAL_COVER_QUEUE);s=read_state(r)
    s['result']['segments'][0]['words']=[dict(start=10+i,end=10.8+i,text=w) for i,w in enumerate(['Original','complete','thought.'])]
    save_state(r,s);executor=Mock();monkeypatch.setattr(r['tg'],'RENDER_EXECUTOR',executor)
    return r,executor


def test_editor_projection_is_readonly_and_reuses_measured_caption_contract(studio):
    r,executor=studio;before=read_state(r);url='/api/ripped-shorts/review/'+r['token']+'/clip/existing:short:1/editor'
    response=r['client'].get(url);assert response.status_code==200,response.text
    data=response.json();assert data['version']==1 and data['cues'] and data['title']=='Transcript-derived test title'
    assert data['cues'][0]['start']==0 and data['cues'][0]['end']<=20
    assert data['source_url'] is None and not data['frozen']
    assert read_state(r)==before;executor.submit.assert_not_called()
    assert r['client'].get(url.replace('existing:short:1','other:short:1')).status_code==409


def test_visual_corrections_do_not_change_source_text_timing_or_owner_decisions(studio):
    r,executor=studio;before=read_state(r);base='/api/ripped-shorts/review/'+r['token']+'/clip/existing:short:1'
    data=r['client'].get(base+'/editor').json();cue=data['cues'][0]
    response=r['client'].post(base+'/video-settings',json=dict(media_revision=data['media_revision'],version=0,settings=dict(mode='single',manual_crop=.7,captions=True,style={'font_preset':'serif','size_preset':'large'},caption_overrides={cue['id']:cue['text'].upper()})))
    assert response.status_code==200,response.text
    after=read_state(r);assert after['result']==before['result'] and after['website_clip_reviews']==before['website_clip_reviews']
    assert after['copy_drafts']==before['copy_drafts']
    saved=after['vertical_edits']['existing:short:1']['settings'];assert saved['manual_crop']==.7
    assert saved['caption_overrides'][cue['id']]==cue['text'].upper();assert executor.submit.call_count==1


@pytest.mark.parametrize('value',[False,True,'0.3',-1,1.1,float('nan'),float('inf')])
def test_manual_crop_rejects_invalid_numeric_representations(value):
    with pytest.raises(ValueError):engine.settings({'manual_crop':value})


@pytest.mark.parametrize('value',[None,False,[],{'bad':'text'},{'x'*24:''}])
def test_caption_correction_contract_rejects_malformed_values(value):
    with pytest.raises(ValueError):engine.settings({'caption_overrides':value})


def test_unknown_caption_identity_is_rejected_before_revision_admission(studio):
    r,executor=studio;base='/api/ripped-shorts/review/'+r['token']+'/clip/existing:short:1';data=r['client'].get(base+'/editor').json();before=read_state(r)
    result=r['client'].post(base+'/video-settings',json=dict(media_revision=data['media_revision'],version=0,settings={'caption_overrides':{'a'*24:'Unrelated text'}}))
    assert result.status_code==409 and read_state(r)==before;executor.submit.assert_not_called()


def test_default_visual_fingerprint_remains_legacy_compatible():
    old=dict(mode='auto',speaker='left',captions=True,style=dict(font_preset='default',size_preset='medium',color_preset='classic_white',position_preset='bottom'),engine=engine.VERSION)
    assert engine.settings()==old
    assert engine.fingerprint({})==hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()
    assert engine.settings({'manual_crop':0})['manual_crop']==0


def test_caption_override_changes_only_display_text(tmp_path):
    cues=[(0.,1.,'Measured'),(1.,2.,'speech.')];pages=engine.caption_pages(cues);before=copy.deepcopy(cues)
    engine.write_captions(tmp_path/'out.ass',cues,{}, {pages[0]['id']:'MEASURED SPEECH.'})
    assert cues==before and 'MEASURED SPEECH.' in (tmp_path/'out.ass').read_text()
    assert engine.caption_pages(cues)[0]['id']==pages[0]['id']


def test_frozen_and_technical_sessions_cannot_create_visual_or_thumbnail_actions(studio):
    r,executor=studio;before=read_state(r)
    technical=r['web'].ensure_review_session('existing',purpose='technical_validation')['token'];url='/api/ripped-shorts/review/'+technical+'/clip/existing:short:1'
    assert r['client'].get(url+'/editor').json()['readonly'] is True
    assert r['client'].post(url+'/video-settings',json={}).status_code==403
    assert r['client'].post(url+'/cover',json={}).status_code==403
    s=read_state(r);s['schedule_requested_at']='fixture';save_state(r,s)
    normal='/api/ripped-shorts/review/'+r['token']+'/clip/existing:short:1'
    assert r['client'].get(normal+'/editor').json()['frozen'] is True
    assert r['client'].post(normal+'/cover',json={}).status_code==409
    executor.submit.assert_not_called()


def test_thumbnail_options_are_finite_and_independent_of_youtube_title():
    assert engine.cover_options({'title_text':'Different artwork words','frame_time':0,'style':'impact'},'Approved YouTube title',20)==dict(title_text='Different artwork words',frame_time=0.,style='impact')
    for at in [False,-1,20,float('nan')]:
        with pytest.raises(ValueError):engine.cover_options({'frame_time':at},'title',20)


def test_owner_html_has_no_operational_status_and_static_assets_are_bounded(studio):
    r,_=studio;page=r['client'].get('/review/'+r['token']).text
    assert 'Workflow test status' not in page and 'id="workflowStatus"' not in page
    assert 'Open the editor to load its controls' in page and 'studio_review' not in page
    assert page.count('data-review-problem><summary role="button">Reject')==1 and 'Restart Video' in page
    assert r['client'].get('/api/ripped-shorts/studio/studio.js').status_code==200
    assert r['client'].get('/api/ripped-shorts/studio/secret.txt').status_code==404


def test_native_highlights_never_enter_vertical_studio_or_revision_pipeline(studio):
    r,executor=studio;s=read_state(r);s['topic_result']={'segments':[copy.deepcopy(s['result']['segments'][0])]};s['topic_reviews']={'0':{'status':'rendered','segment_url':s['candidate_reviews']['0']['clip_url']}};save_state(r,s);before=read_state(r)
    base='/api/ripped-shorts/review/'+r['token']+'/clip/existing:highlight:1'
    assert r['client'].get(base+'/editor').status_code==409
    assert r['client'].post(base+'/video-settings',json={'settings':{'mode':'blurred'},'media_revision':'not-a-short','version':0}).status_code==409
    assert read_state(r)==before;executor.submit.assert_not_called()


def test_caption_preview_positions_share_the_rendered_safe_margin_contract():
    assert {p:engine.caption_margin({'position_preset':p}) for p in ['upper','bottom','lower']}=={'upper':612,'bottom':420,'lower':334}


from test_autoclip_covers import cover_fixture
from test_preview_vertical_slice import previews
from test_boundary_specification import passage

def test_custom_frame_cover_reuses_exact_receipt_without_changing_publishing_title(cover_fixture,monkeypatch):
    import vertical_covers as covers
    p=cover_fixture;asset=p['clip']['asset_id'];before=copy.deepcopy(p['read']());seen=[];original=engine.cover
    def control(*args,**kwargs):seen.append(kwargs.get('options'));return original(*args)
    monkeypatch.setattr(engine,'cover',control)
    body={'options':{'frame_time':1.,'title_text':'Different thumbnail words','style':'impact'},'media_revision':p['clip']['media_revision'],'video_title':'Exact owner title'}
    assert covers.queue('request',asset,body)=='cover_requested'
    assert covers.queue('request',asset,body)=='cover_requested'
    covers.generate('request',asset);after=p['read']();receipt=after['vertical_covers'][asset]
    assert seen==[body['options']] and receipt['cover_options']==body['options']
    assert receipt['title']=='Exact owner title' and after['copy_drafts']==before['copy_drafts']
    assert covers.queue('request',asset,body)=='already_available';assert p['files'].create.call_count==1


def test_switching_camera_playback_repair_is_lossless_and_scoped(tmp_path, monkeypatch):
    import subprocess, imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    monkeypatch.setenv('FFMPEG_BINARY',exe)
    path = tmp_path/'switch.mp4'
    subprocess.run([exe,'-v','error','-f','lavfi','-i','testsrc2=size=1080x1920:rate=30',
        '-f','lavfi','-i','sine','-t','0.5','-c:v','libx264','-level:v','6.2','-c:a','aac',
        '-bsf:v','h264_metadata=tick_rate=2000000/1','-movflags','+faststart',str(path)],check=True)
    before = path.read_bytes()
    digest = hashlib.sha256(before).hexdigest()
    result = engine.review_stream(path,digest)
    assert result != path and path.read_bytes()==before
    assert bytes.fromhex('6176634301640029') in result.read_bytes()
    assert engine.review_stream(result,hashlib.sha256(result.read_bytes()).hexdigest())==result
    def hashes(source):
        return subprocess.check_output([exe,'-v','error','-i',str(source),'-map','0:v','-map','0:a',
            '-fps_mode','passthrough','-f','streamhash','-hash','sha256','-'])
    assert hashes(path)==hashes(result)
    stamp=result.stat().st_mtime_ns
    assert engine.review_stream(path,digest).stat().st_mtime_ns==stamp
    expected=result.read_bytes()
    result.write_bytes(b'incomplete')
    assert engine.review_stream(path,digest).read_bytes()==expected
