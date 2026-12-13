import json,subprocess,shutil
from pathlib import Path
import pytest
import vertical_engine as v


def test_settings_and_cue_integrity():
    assert v.settings()['mode']=='auto'
    for invalid in ({'captions':'false'},{'mode':'unknown'},{'style':{'position_preset':'unsafe'}},{'secret':'x'}):
        with pytest.raises(ValueError):v.settings(invalid)
    retained=dict(start=0,end=2,text='Whole thought.')
    assert v.caption_cues([retained],1,2)==[(0,1,'Whole thought.')]
    assert retained==dict(start=0,end=2,text='Whole thought.')
    assert v.caption_cues([dict(start=1,end=2,text='Whole thought.',speaker='A')],0,3)==[(1,2,'Whole thought.')]


def test_pinned_geometry_and_missing_face_fallback():
    assert v.geometry.window_fraction(1920,1080,1080,1920)<1
    assert v.tracking.frame_observed([],0,3,.316,[],{})==[dict(start=0,crop_x=.5,mode='fit')]


def test_actual_blurred_caption_render_and_source_audio(tmp_path,monkeypatch):
    ffmpeg=pytest.importorskip('imageio_ffmpeg').get_ffmpeg_exe()
    monkeypatch.setenv('FFMPEG_BINARY',ffmpeg)
    source=tmp_path/'source.mp4';out=tmp_path/'vertical.mp4'
    subprocess.run([ffmpeg,'-v','error','-y','-f','lavfi','-i','testsrc2=size=640x360:rate=10:duration=2','-f','lavfi','-i','sine=frequency=440:duration=2','-threads','2','-c:v','libx264','-c:a','aac','-shortest',str(source)],check=True,timeout=30)
    proof=v.render(source,0.,2.,out,options={'mode':'blurred'},units=[dict(start=0.,end=2.,text='Complete caption with audio.')])
    assert proof['caption_events']==1
    import cv2
    cap=cv2.VideoCapture(str(out))
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))==(1080,1920)
    assert cap.read()[0];cap.release()
    pcm=subprocess.check_output([ffmpeg,'-v','error','-i',str(out),'-vn','-f','s16le','-'])
    assert len(pcm)>1000 and any(pcm)
    subprocess.run([ffmpeg,'-v','error','-i',str(out),'-f','null','-'],check=True,timeout=30)
