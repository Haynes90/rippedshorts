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


def test_measured_projection_excludes_precut_words_and_preserves_point_words():
    source=[dict(start=0.,end=6.4,text='Previous context. Name at Garden has fruit.',words=[
        dict(start=0.,end=.5,word='Previous'),dict(start=.5,end=1.,word='context.'),
        dict(start=4.,end=4.,word='Name'),dict(start=4.,end=4.3,word='at'),
        dict(start=4.3,end=4.6,word='Garden'),dict(start=4.6,end=5.,word='has'),dict(start=5.,end=6.4,word='fruit.')])]
    before=__import__('copy').deepcopy(source)
    cues=v.measured_caption_cues(source,3.2,6.4)
    assert ' '.join(c[2] for c in cues)=='Name at Garden has fruit.'
    assert cues[0]==(0.7999999999999998,1.0999999999999996,'Name at')
    assert source==before


@pytest.mark.parametrize('edge',['start','end'])
def test_partial_measured_word_requires_boundary_reconciliation(edge):
    from boundary_specification import BoundaryReviewRequired
    source=[dict(start=0.,end=3.,text='Complete thought next',words=[dict(start=.2,end=1.,word='Complete'),dict(start=1.,end=2.,word='thought'),dict(start=2.,end=3.,word='next')])]
    with pytest.raises(BoundaryReviewRequired) as error:
        v.measured_caption_cues(source,.3 if edge=='start' else .1,2.0036373 if edge=='end' else 3.1)
    assert error.value.diagnostics['category']=='CAPTION_BOUNDARY_RECONCILIATION_REQUIRED'
    assert error.value.diagnostics['edge']==edge


def test_untimed_partial_segment_is_not_fabricated_or_silently_trimmed():
    from boundary_specification import BoundaryReviewRequired
    unit=dict(start=0.,end=3.,text='Complete original segment.')
    with pytest.raises(BoundaryReviewRequired,match='CAPTION_WORD_TIMING_REQUIRED'):v.measured_caption_cues([unit],1.,3.)
    assert v.measured_caption_cues([unit],0.,3.)==[(0.,3.,unit['text'])]
    # Explicit historical compatibility remains available; old media is immutable.
    assert v.caption_cues([unit],1.,3.)==[(0.,2.,unit['text'])]



def test_measured_projection_preserves_exact_opening_point_not_next_passage_point():
    rows=[dict(word='Name',start=4.,end=4.),dict(word='at',start=4.,end=4.3),
          dict(word='Garden.',start=4.3,end=5.),dict(word='Next',start=5.,end=5.)]
    assert v.measured_caption_cues(rows,4.,5.)==[(0.,.2999999999999998,'Name at'),(.2999999999999998,1.,'Garden.')]
    assert rows[0]['end']==4. and rows[-1]['start']==5.


def test_measured_projection_does_not_fabricate_point_only_display_interval():
    from boundary_specification import BoundaryReviewRequired
    with pytest.raises(BoundaryReviewRequired,match='CAPTION_POSITIVE_TIMING_REQUIRED'):
        v.measured_caption_cues([dict(word='Speech',start=1.,end=1.)],1.,2.)
