"""Source-bound AutoClip audio contract; deterministic fixtures, no model calls."""
import copy,importlib,subprocess,wave
from pathlib import Path
from types import SimpleNamespace
import pytest
import autoclip_audio as audio
import boundary_specification as boundary
from autoclip_components.engine_imports import install,PREFIX
from test_export_sample_origin import audio_export

def test_original_normalization_has_only_exact_sample_clock_adapter():
    install();wrapped=importlib.import_module(PREFIX+'.services.studio.audio');original=importlib.import_module(PREFIX+'.services.studio.original_audio')
    scene=SimpleNamespace(start=1645.793932,end=1719.955704)
    assert wrapped.scene_duration(scene)==scene.end-scene.start
    assert original.scene_duration(scene)!=wrapped.scene_duration(scene)
    measured={'input_i':-16.72,'input_tp':-.36,'input_lra':10.2,'input_thresh':-27.64,'target_offset':1.47}
    assert wrapped.loudnorm_filter(measured)==original.loudnorm_filter(measured)+',asetpts=N/SR/TB'

@pytest.mark.parametrize('change',[{'profile':'unapproved'},{'start':1.},{'source_sha256':'f'*64},{'filters':'arbitrary'},{'sample_rate':16000}])
def test_audio_profile_cannot_choose_processing_or_change_identity(tmp_path,change):
    source=tmp_path/'source';source.write_bytes(b'identity fixture');contract=audio.contract(source,0.,2.);bad={**contract,**change}
    with pytest.raises(boundary.BoundaryReviewRequired,match='IDENTITY_INVALID'):
        with audio.reference(source,0.,2.,bad,contract['source_sha256'],tmp_path):pytest.fail('No reference admitted')
    assert not list(tmp_path.glob('audio-reference-*'))

@pytest.mark.parametrize('bounds',[(True,2.),(-1.,2.),(0.,float('nan')),(3.,2.)])
def test_invalid_canonical_profile_interval_is_rejected_before_io(bounds):
    with pytest.raises(ValueError):audio.contract(Path('not-read'),*bounds)

def test_reference_admission_preserves_existing_storage_floor(monkeypatch):
    import workflow_reliability as reliability
    floor=256*1024**2
    monkeypatch.setenv('HARD_LOCAL_FREE_BYTES',str(floor));monkeypatch.setenv('READINESS_MIN_FREE_PERCENT','5')
    monkeypatch.setattr(reliability.shutil,'disk_usage',lambda _:SimpleNamespace(free=floor+100,total=5*1024**3))
    assert reliability.storage_admission('.',100)['admitted']
    assert not reliability.storage_admission('.',101)['admitted']

@pytest.fixture
def normalized(audio_export,tmp_path,monkeypatch):
    import imageio_ffmpeg
    source,_=audio_export;ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();start,end=.399993,12.700013
    contract=audio.contract(source,start,end)
    with audio.reference(source,start,end,contract,contract['source_sha256'],tmp_path) as (reference,proof):
        output=tmp_path/'normalized.m4a'
        subprocess.run([ffmpeg,'-v','error','-i',str(reference),'-c:a','aac','-b:a','160k',str(output)],capture_output=True,check=True,timeout=60)
        with wave.open(str(reference),'rb') as wav:assert wav.getnframes()==proof['reference_samples']
    assert not list(tmp_path.glob('audio-reference-*'))
    return source,output,start,end,contract,ffmpeg

def test_normalized_aac_passes_strict_independent_fullpass_verification(normalized):
    source,output,start,end,contract,_=normalized
    result=boundary.verify_export(source,output,start,end,audio_contract=contract,canonical_source_sha256=contract['source_sha256'])
    assert result['full_decode'] and result['whole_passage_audio']['minimum_correlation']>=.985
    assert result['whole_passage_audio']['windows']>2 and result['audio_reference']['profile']==audio.PROFILE

@pytest.mark.parametrize('fault',['shift','middle_mute','truncated'])
def test_normalized_profile_rejects_corrupted_speech_without_threshold_change(normalized,tmp_path,fault):
    source,output,start,end,contract,ffmpeg=normalized;bad=tmp_path/'bad.wav'
    args={'shift':['-af','adelay=100|100'], 'middle_mute':['-af',"volume=0:enable='between(t,4,8)'"], 'truncated':['-t',str(end-start-.25)]}[fault]
    subprocess.run([ffmpeg,'-v','error','-i',str(output),*args,'-c:a','pcm_s16le',str(bad)],capture_output=True,check=True,timeout=60)
    with pytest.raises(boundary.BoundaryReviewRequired):boundary.verify_export(source,bad,start,end,audio_contract=contract,canonical_source_sha256=contract['source_sha256'])
