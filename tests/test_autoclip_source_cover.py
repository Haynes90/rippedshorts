"""Original clean-source thumbnail adapter contracts; no provider/media workloads."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import pytest


def test_locked_extractor_never_substitutes_frame_zero(monkeypatch,tmp_path):
    from autoclip_components import cover_frame as frames
    source=tmp_path/'source.mp4';source.write_bytes(b'fixture')
    calls=[]
    def fail(command,**kwargs):
        calls.append(command);return SimpleNamespace(returncode=1,stderr='sanitized fixture failure',stdout='')
    monkeypatch.setattr(frames.subprocess,'run',fail)
    with pytest.raises(frames.CoverError,match='no frame-zero substitution'):
        frames.extract_frame_jpeg(source,7.125,max_width=480,strict=True)
    assert len(calls)==1 and calls[0][calls[0].index('-ss')+1]=='7.125'


def test_legacy_extractor_retains_explicit_historical_fallback(monkeypatch,tmp_path):
    from autoclip_components import cover_frame as frames
    source=tmp_path/'source.mp4';source.write_bytes(b'fixture');calls=[]
    def run(command,**kwargs):
        calls.append(list(command))
        if len(calls)==2:Path(command[-1]).write_bytes(b'legacy frame-zero JPEG fixture')
        return SimpleNamespace(returncode=1 if len(calls)==1 else 0,stderr='',stdout='')
    monkeypatch.setattr(frames.subprocess,'run',run)
    assert frames.extract_frame_jpeg(source,7.125)==b'legacy frame-zero JPEG fixture'
    assert [c[c.index('-ss')+1] for c in calls]==['7.125','0']


@pytest.fixture
def source_context(tmp_path,monkeypatch):
    import audio_master_handoff as storage
    monkeypatch.setattr(storage,'DATA_DIR',tmp_path)
    source=tmp_path/'source.mp4';source.write_bytes(b'identity-verified original fixture')
    state=dict(parsed={'video_id':'source-id'},video_path=str(source),source_validation=dict(status='verified',request_id='request',
        source_id='source-id',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),size=source.stat().st_size))
    clip=dict(asset_id='request:short:1',bounds=[100.125,120.125],media_revision='approved-video-revision')
    return source,state,clip


def test_clean_frame_clock_and_revision_binding(source_context):
    from studio_source import frame_context
    source,state,clip=source_context
    path,origin=frame_context('request',state,clip,3.5)
    assert path==source and origin['source_timestamp_sec']==103.625 and origin['output_timestamp_sec']==3.5
    assert origin['media_revision']==clip['media_revision'] and origin['clip_range']==clip['bounds']
    assert origin['source_sha256']==state['source_validation']['source_sha256']
    assert origin['timestamp_basis']=='requested_source_seek_not_measured_frame_pts'


@pytest.mark.parametrize('at',[True,-.001,20.,float('inf'),float('nan')])
def test_source_frame_rejects_invalid_or_outside_clip_requests(source_context,at):
    from studio_source import frame_context
    _,state,clip=source_context
    with pytest.raises(ValueError,match='inside'):frame_context('request',state,clip,at)


def test_source_frame_rejects_changed_bytes_without_modification(source_context):
    from studio_source import frame_context
    source,state,clip=source_context;source.write_bytes(b'a different source that must remain unchanged')
    before=source.read_bytes()
    with pytest.raises(ValueError,match='identity changed'):frame_context('request',state,clip,3.)
    assert source.read_bytes()==before



def test_original_automatic_picker_records_consistent_source_and_output_clock(monkeypatch,tmp_path):
    import importlib
    import autoclip_cover as cover
    from autoclip_components.engine_imports import install,PREFIX
    install();cb=importlib.import_module(PREFIX+'.services.cover_brief')
    selector=importlib.import_module(PREFIX+'.services.studio.cover_design')
    source=tmp_path/'source.mp4';source.write_bytes(b'original fixture');seen={}
    def pick(video,scene,rows,**kwargs):
        assert kwargs['context'] is None and kwargs['local_revision']==0
        kwargs['trace'].update(source_timestamp_sec=107.5,kind='video_frame')
        return b'exact source JPEG fixture',None,False
    monkeypatch.setattr(selector,'pick_frame',pick)
    def plan(frame,**kwargs):
        seen.update(kwargs);return SimpleNamespace(status='ready',design={'recipe':'photo_focus'})
    monkeypatch.setattr(cb,'plan',plan);monkeypatch.setattr(cb,'render',lambda *a:(b'rendered JPEG fixture',{}))
    result=cover.render(source,'Title',tmp_path/'cover.jpg',dict(frame_time=.5,title_text='Title'),
        origin=dict(kind='video_frame',clip_range=[100.,120.],source_timestamp_sec=100.5,output_timestamp_sec=.5),automatic=True)
    assert seen['origin']['source_timestamp_sec']==107.5 and seen['origin']['output_timestamp_sec']==7.5
    assert result['source_frame']['source_timestamp_sec']==107.5
    assert seen['origin']['timestamp_basis']=='requested_source_seek_not_measured_frame_pts'



def test_actual_original_frame_selector_uses_local_evidence_without_vision(monkeypatch):
    import importlib
    from unittest.mock import Mock
    from autoclip_components.engine_imports import install,PREFIX
    install();selector=importlib.import_module(PREFIX+'.services.studio.cover_design');framing=importlib.import_module(PREFIX+'.services.studio.framing')
    monkeypatch.setattr(framing,'detect_cuts',lambda *a:[]);monkeypatch.setattr(framing,'split_shots',lambda *a:[(0.,20.)])
    monkeypatch.setattr(selector,'_candidates',lambda *a,**k:[(b'frame-A',.4,5.,True,104.),(b'frame-B',.5,10.,True,110.)])
    vision=Mock(side_effect=AssertionError('No vision provider is authorized by this local path'))
    monkeypatch.setattr(selector,'_choose_with_vision',vision);trace={}
    frame,_,guest=selector.pick_frame(Path('isolated-source'),dict(start=100.,end=120.),[],local_revision=0,context=None,trace=trace)
    assert frame==b'frame-B' and guest is False and trace['source_timestamp_sec']==110.
    vision.assert_not_called()
