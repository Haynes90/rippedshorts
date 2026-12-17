"""Host trust/fencing contracts around the unchanged pinned renderer; no providers."""
import copy,importlib,json,sys
from pathlib import Path
import pytest
import autoclip_engine as host
from autoclip_components.engine_context import current
from autoclip_components.engine_imports import install,PREFIX

def draft():
 return dict(id='draft',title='Retained fixture',hook='',scenes=[dict(id='scene',label='Verified passage',start=1.,end=3.,evidence='Retained verified boundary')],language='source',aspect='portrait',layout='crop',subtitles=False,original_audio=True,revision=1,updated_at='',origin='fixture')

def test_engine_requires_an_explicit_host_context():
 with pytest.raises(RuntimeError,match='authorized Ripped'):current()

@pytest.mark.parametrize('field,value',[
 ('aspect','landscape'),('aspect','original'),('language','en'),
 ('audio_tracks',[{'id':'unexpected'}]),('html_template','remote'),
 ('creator_pack',{'camera_path':'external'}),('caption_mask',[.1,.2]),('original_audio',False)])
def test_host_rejects_other_authorities_before_loading_or_rendering(tmp_path,field,value):
 data=draft();data[field]=value
 with pytest.raises(ValueError):host.render('source',data,tmp_path/'output.mp4',ffmpeg='unused',ffprobe='unused',checkpoint=lambda:None)
 assert not (tmp_path/'output.mp4').exists()

def test_existing_media_is_never_overwritten(tmp_path):
 output=tmp_path/'verified.mp4';output.write_bytes(b'previous verified media')
 with pytest.raises(ValueError,match='overwrite'):host.render('source',draft(),output,ffmpeg='unused',ffprobe='unused',checkpoint=lambda:None)
 assert output.read_bytes()==b'previous verified media'

@pytest.fixture
def renderer(monkeypatch):
 install();module=importlib.import_module(PREFIX+'.services.studio.render')
 monkeypatch.setattr(module,'_probe',lambda _:dict(duration=5.,video_duration=5.,width=1920,height=1080,fps=30.))
 monkeypatch.setattr(module,'_clamp_scenes_to_video_stream',lambda model,_:model)
 return module

@pytest.mark.parametrize('fault',['degraded','changed_bounds','lost_ownership','missing_export'])
def test_invalid_exports_cannot_replace_saved_media(tmp_path,monkeypatch,renderer,fault):
 previous=tmp_path/'previous.mp4';previous.write_bytes(b'previous verified media');output=tmp_path/'new.mp4';calls=[]
 def checkpoint():
  calls.append(1)
  if fault=='lost_ownership' and len(calls)>1:raise RuntimeError('Lease ownership transferred')
 def encode(*args,**kwargs):
  path=current().directory/'output/studio/revision.mp4';path.parent.mkdir(parents=True)
  if fault!='missing_export':path.write_bytes(b'new export')
  return dict(warnings=['captions degraded'] if fault=='degraded' else [],preview_timeline=[[1.,2. if fault=='changed_bounds' else 3.,0.]])
 monkeypatch.setattr(renderer,'render_draft',encode)
 with pytest.raises((ValueError,RuntimeError)):host.render('source',draft(),output,ffmpeg='unused',ffprobe='unused',checkpoint=checkpoint)
 assert previous.read_bytes()==b'previous verified media' and not output.exists()
 with pytest.raises(RuntimeError):current()

def test_imports_are_namespaced_and_independent_application_is_unavailable():
 install();importlib.import_module(PREFIX+'.services.studio.models')
 assert 'backend' not in sys.modules
 with pytest.raises(ImportError,match='outside the engine boundary'):importlib.import_module(PREFIX+'.services.studio.jobs')

def test_exact_frontend_dependencies_and_lock_are_consistent():
 root=Path(__file__).resolve().parents[1];package=json.loads((root/'studio_frontend/package.json').read_text());lock=json.loads((root/'studio_frontend/package-lock.json').read_text());manifest=json.loads((root/'autoclip_components/upstream_studio/PROVENANCE.json').read_text())
 for name,version in manifest['required_frontend_packages'].items():
  expected=manifest.get('security_overrides',{}).get(name,{}).get('version',version)
  assert package['dependencies'][name]==expected==lock['packages']['']['dependencies'][name]==lock['packages']['node_modules/'+name]['version']


def test_original_detection_and_export_consume_same_verified_camera_input(tmp_path,monkeypatch):
    from autoclip_components.engine_context import CURRENT,Context
    install();framing=importlib.import_module(PREFIX+'.services.studio.framing');calls=[];checks=[]
    monkeypatch.setattr(framing._subprocess,'run',lambda command,**kw:calls.append(command))
    token=CURRENT.set(Context(tmp_path,'configured','configured',lambda:checks.append(True),source_region=(320,0,320,180)))
    try:framing.subprocess.run(['configured','-i','retained.mp4','-vf','scale=480:-2','frame.jpg'])
    finally:CURRENT.reset(token)
    assert calls[0][4]=='crop=320:180:320:0,scale=480:-2' and checks==[True,True]

def test_converted_original_serif_font_is_integrity_bound_and_not_runtime_dependency():
    root=Path(__file__).resolve().parents[1];manifest=json.loads((root/'autoclip_components/upstream_studio/PROVENANCE.json').read_text())
    import hashlib
    for item in manifest['derived_assets']:
        assert hashlib.file_digest((root/'autoclip_components/upstream_studio'/item['file']).open('rb'),'sha256').hexdigest()==item['sha256']
        assert item['pin']==manifest['commit'] and len(item['sources'])>1
    assert 'fonttools' not in (root/'requirements.txt').read_text().lower()


def test_single_and_active_modes_preserve_original_detection(tmp_path):
    from autoclip_components.engine_context import CURRENT,Context
    install();framing=importlib.import_module(PREFIX+'.services.studio.framing')
    model=importlib.import_module(PREFIX+'.services.studio.models')
    fixture=json.loads((Path(__file__).parent/'fixtures/autoclip_two_person_scan.json').read_text())
    data=draft();data['scenes'][0].update(start=0.,end=6.)
    tracks={}
    for mode in ('single','active'):
        token=CURRENT.set(Context(tmp_path,'unused','unused',lambda:None,framing_mode=mode))
        try:tracks[mode]=framing.auto_frame(tmp_path/'not-decoded.mp4',model.Draft.model_validate(data),fixture['width'],fixture['height'],scans=copy.deepcopy(fixture['scans']))['scenes'][0]['crop_track']
        finally:CURRENT.reset(token)
    assert len({p['crop_x'] for p in tracks['active'] if p['mode']=='crop'})>1
    assert tracks['single']==[dict(start=0.,crop_x=.5,mode='fit')]

def test_single_mode_never_selects_a_different_observed_speaker(tmp_path,monkeypatch):
    from autoclip_components.engine_context import CURRENT,Context
    install();tracking=importlib.import_module(PREFIX+'.services.studio.framing_parts.speaker_tracking')
    seen=[];monkeypatch.setattr(tracking._original,'frame_observed',lambda *args:seen.append(args) or [])
    samples=[dict(offset=0.,frontal=[dict(x=.2,w=.1,motion=1),dict(x=.8,w=.1,motion=2)],turned=[],wide=[])]
    original=copy.deepcopy(samples);token=CURRENT.set(Context(tmp_path,'unused','unused',lambda:None,framing_mode='single'))
    try:tracking.frame_observed(samples,0.,6.,.15,[],{},.2)
    finally:CURRENT.reset(token)
    assert samples==original and seen[0][0][0]['frontal']==[samples[0]['frontal'][0]]


def test_portrait_source_audio_preflight_precedes_visual_render(tmp_path,monkeypatch):
    import main,vertical_engine
    calls=[]
    def reject(*args,**kwargs):
        calls.append(kwargs)
        raise RuntimeError('9:16 source has no usable audio stream')
    monkeypatch.setattr(main,'_assert_source_audio',reject)
    monkeypatch.setattr(vertical_engine,'render',lambda *a,**kw:pytest.fail('Silent source must not enter encoder'))
    with pytest.raises(RuntimeError,match='no usable audio stream'):
        main.create_clip_file(tmp_path/'silent.mp4',.2,1.,tmp_path/'output.mp4')
    assert calls==[dict(start=.2,duration=1.,aspect='9:16')]


@pytest.mark.parametrize('prefix',[[],['/usr/bin/nice','-n','10']])
def test_original_priority_wrapper_preserves_ffmpeg_diagnostics(tmp_path,monkeypatch,prefix):
    from autoclip_components.engine_context import CURRENT,Context
    from types import SimpleNamespace
    install();cancel=importlib.import_module(PREFIX+'.core.project_cancellation')
    monkeypatch.setattr(cancel.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=7,stderr='isolated codec failure'))
    context=Context(tmp_path,'configured-ffmpeg','unused',lambda:None);token=CURRENT.set(context)
    try:cancel.run(prefix+['configured-ffmpeg','-i','retained.mp4'])
    finally:CURRENT.reset(token)
    assert context.diagnostics==dict(code=7,stderr='isolated codec failure')


@pytest.mark.parametrize('layout',['blur','fit','crop'])
@pytest.mark.parametrize('source_size',[(640,360),(854,480)])
def test_original_vertical_canvas_emits_square_pixel_media(tmp_path,layout,source_size):
    import importlib,subprocess,imageio_ffmpeg,re
    from autoclip_components.engine_imports import install,PREFIX
    install();export=importlib.import_module(PREFIX+'.services.publish_export')
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();output=tmp_path/'canvas.mp4';w,h=source_size
    graph=';'.join(export._layout_filters(layout,1080,1920))
    subprocess.run([ffmpeg,'-v','error','-y','-f','lavfi','-i',f'testsrc2=size={w}x{h}:rate=1:duration=1','-filter_complex_threads','1','-filter_complex',graph,'-map','[base]','-frames:v','1','-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p',str(output)],check=True,capture_output=True,timeout=30)
    observed=subprocess.run([ffmpeg,'-hide_banner','-i',str(output),'-frames:v','1','-f','null','-'],capture_output=True,text=True,check=True,timeout=15)
    line=next(v for v in observed.stderr.splitlines() if 'Stream #0:0' in v and 'Video:' in v)
    assert re.search(r'1080x1920.*SAR 1:1 DAR 9:16',line),line


def test_horizontal_layout_filter_contract_remains_original():
    import importlib
    from autoclip_components.engine_imports import install,PREFIX
    install();export=importlib.import_module(PREFIX+'.services.publish_export')
    assert hasattr(export,'_original')
    for layout in ('blur','fit','crop'):assert export._layout_filters(layout,1920,1080)==export._original._layout_filters(layout,1920,1080)


@pytest.mark.parametrize('metadata',[{'sample_aspect_ratio':'34304:34587','display_aspect_ratio':'2144:3843'},{'sample_aspect_ratio':'N/A','display_aspect_ratio':'9:16'},{'sample_aspect_ratio':'0:0','display_aspect_ratio':'9:16'},{}])
def test_independent_vertical_guard_rejects_nominal_canvas_with_bad_display(metadata):
    from clip_completion import validate_export_streams,CompletionReviewRequired
    streams=[dict(codec_type='video',width=1080,height=1920,**metadata),dict(codec_type='audio')]
    with pytest.raises(CompletionReviewRequired) as error:validate_export_streams(streams,'9:16',autoclip=True)
    assert error.value.diagnostics['category']=='EXPORT_DISPLAY_ASPECT_INVALID'


def test_verified_square_pixels_and_native_horizontal_contract():
    from clip_completion import validate_export_streams
    square=[dict(codec_type='video',width=1080,height=1920,sample_aspect_ratio='1:1',display_aspect_ratio='9:16'),dict(codec_type='audio')]
    assert validate_export_streams(square,'9:16',autoclip=True)['width']==1080
    native=[dict(codec_type='video',width=1920,height=1080),dict(codec_type='audio')]
    assert validate_export_streams(native,'16:9')['height']==1080
