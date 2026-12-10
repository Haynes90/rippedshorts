"""Deterministic non-speech fixtures for the independent audio identity check."""
from array import array
import math
from pathlib import Path
import subprocess
import wave
from types import SimpleNamespace

import pytest
import boundary_specification as boundary


def test_stateful_decoder_tail_uses_the_approved_interval_origin(monkeypatch):
    """Retained HE-AAC replay: a fresh tail seek has different decoder history.

    The real retained control failed at .97952 (AAC) / .98539 (lossless), but
    both exceeded .99975 when decoded from the same approved interval origin.
    This non-speech fault fixture models that state-dependent source decoder.
    """
    start,end=1.399993,13.700013
    clean=array('h',(int(10000*math.sin(i*.173)) for i in range(16000)))
    reset=array('h',(int(10000*math.sin(i*.173+.4)) for i in range(16000)))
    origins=[]
    def run(args,**kwargs):
        at=float(args[args.index('-ss')+1]);path=args[args.index('-i')+1]
        if path=='source':origins.append(at)
        if path=='output' and at==end-start:return SimpleNamespace(returncode=0,stdout=b'')
        data=reset if path=='source' and at!=start else clean
        return SimpleNamespace(returncode=0,stdout=data.tobytes())
    monkeypatch.setattr(subprocess,'run',run)
    monkeypatch.setattr(boundary.speech,'_run',lambda *a:SimpleNamespace(stderr='max_volume: -3.0 dB'))
    assert boundary.verify_export('source','output',start,end)['full_decode']
    assert origins==[start,start]


@pytest.fixture(params=[44100, 48000])
def audio_export(tmp_path, monkeypatch, request):
    import imageio_ffmpeg
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();monkeypatch.setenv('FFMPEG_BINARY',ffmpeg)
    rate=request.param
    source=tmp_path/'source.wav'
    samples=array('h', (int(9000*(.5*math.sin(2*math.pi*1679*i/rate)+
        .3*math.sin(2*math.pi*2737*i/rate)+.2*math.sin(2*math.pi*379*i/rate)))
        for i in range(rate*16)))
    with wave.open(str(source),'wb') as stream:
        stream.setparams((1,2,rate,0,'NONE','not compressed'));stream.writeframes(samples.tobytes())
    def export(start=.399993, duration=12.30002, shift=0., codec='aac'):
        output=tmp_path/('export.m4a' if codec=='aac' else 'export.wav')
        subprocess.run([ffmpeg,'-v','error','-y','-ss',str(start+shift),'-t',str(duration),
            '-i',str(source),'-vn','-c:a',codec,str(output)],capture_output=True,check=True,timeout=60)
        return output,start,start+duration
    return source,export


@pytest.mark.parametrize('codec',['aac','pcm_s16le'])
def test_fractional_export_uses_one_sample_origin_for_both_edges(audio_export,codec):
    source,export=audio_export
    output,start,end=export(codec=codec)
    result=boundary.verify_export(source,output,start,end)
    assert result['full_decode'] is True
    assert all(e['correlation']>=.985 for e in result['source_audio_edges'])


def test_consistent_origin_does_not_accept_shifted_audio(audio_export):
    source,export=audio_export
    output,start,end=export(shift=.013)
    with pytest.raises(boundary.BoundaryReviewRequired,match='EXPORTED_AUDIO_DIFFERS_FROM_SOURCE'):
        boundary.verify_export(source,output,start,end)
