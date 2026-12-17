"""Explicit original AutoClip upper-band layout; no provider/video operations."""
import hashlib,io,importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import vertical_engine as engine
from test_autoclip_covers import cover_fixture
from test_preview_vertical_slice import previews
from test_boundary_specification import passage

@pytest.mark.parametrize('recipe',['auto','photo_focus','culture_editorial','tech_question','bold_statement'])
def test_existing_overlay_contract_is_unchanged(recipe):
    legacy=dict(frame_time=1.,title_text='Exact thumbnail wording',style='card',recipe=recipe)
    assert engine.cover_options(legacy,'Published title',10.)==legacy
    assert engine.cover_options({**legacy,'layout':'overlay'},'Published title',10.)==legacy

@pytest.mark.parametrize('layout',[None,True,[],{},'invented'])
def test_unknown_layout_is_rejected(layout):
    with pytest.raises(ValueError,match='layout'):engine.cover_options({'layout':layout},'Title',10.)

@pytest.mark.parametrize('face',[True,False])
def test_upper_band_uses_original_painter_with_exact_frame_focus_and_text(tmp_path,monkeypatch,face):
    from PIL import Image
    from autoclip_components.engine_imports import install,PREFIX
    import autoclip_cover
    install();cb=importlib.import_module(PREFIX+'.services.cover_brief');cd=importlib.import_module(PREFIX+'.services.studio.cover_design')
    image=Image.new('RGB',(640,360),'green');buffer=io.BytesIO();image.save(buffer,format='JPEG');frame=buffer.getvalue()
    source=tmp_path/'source.mp4';source.write_bytes(b'bound source fixture');destination=tmp_path/'cover.jpg'
    proof_source={'frame_sha256':hashlib.sha256(frame).hexdigest(),'size':[640,360],'centre':.25,'face_box':[80,40,160,200]}
    if not face:proof_source.pop('face_box')  # Unsubstantiated centre must not become measured face evidence.
    plan=SimpleNamespace(status='ready',source=proof_source,design={'recipe':'culture_editorial'})
    monkeypatch.setattr(cb,'plan',Mock(return_value=plan));overlay=Mock(side_effect=AssertionError('Band must use original band painter'));monkeypatch.setattr(cb,'render',overlay)
    painter=Mock(wraps=cd.design);monkeypatch.setattr(cd,'design',painter)
    monkeypatch.setattr(__import__('autoclip_components.cover_frame',fromlist=['extract_frame_jpeg']),'extract_frame_jpeg',lambda *a,**k:frame)
    options=engine.cover_options(dict(layout='upper_title_band',title_text='Citrus Needs Drainage',recipe='culture_editorial'),'Published title',10.)
    result=autoclip_cover.render(source,'Published title',destination,options)
    painter.assert_called_once();assert painter.call_args.kwargs['title_lines']==['Citrus Needs Drainage']
    assert painter.call_args.kwargs['crop_centre']==(.25 if face else None) and painter.call_args.kwargs['palette'] is None
    assert Image.open(destination).size==(1080,1920)
    assert result['layout']=='upper_title_band' and result['painter']=='studio.cover_design.design'
    assert result['thumbnail_text_sha256']==hashlib.sha256(b'Citrus Needs Drainage').hexdigest()
    assert result['title_sha256']==hashlib.sha256(b'Published title').hexdigest()
    assert result['source_frame']['frame_sha256']==proof_source['frame_sha256']
    assert result['focus_basis']==('original_detected_frame_centre' if face else 'original_default_centre') and result['focus_centre']==(.25 if face else None)
    overlay.assert_not_called()

def test_layout_changes_use_existing_queue_and_do_not_replace_video(cover_fixture,monkeypatch):
    import vertical_covers as covers
    p=cover_fixture;asset=p['clip']['asset_id'];before=p['read']();options={'layout':'upper_title_band','title_text':'Citrus Needs Drainage'}
    original=engine.cover
    def retained_proof(*args,**kwargs):
        result=original(*args,**kwargs)
        result.update(engine='autoclip-45eea05-original-cover',layout='upper_title_band',painter='studio.cover_design.design',
            thumbnail_text_sha256=hashlib.sha256(options['title_text'].encode()).hexdigest(),font_basis='explicit isolated fixture')
        return result
    monkeypatch.setattr(engine,'cover',retained_proof)
    body=dict(media_revision=p['clip']['media_revision'],video_title='Exact owner title',options=options)
    assert covers.queue('request',asset,body)=='cover_requested';covers.generate('request',asset)
    assert covers.queue('request',asset,body)=='already_available'
    after=p['read']();assert after['vertical_covers'][asset]['cover_options']['layout']=='upper_title_band'
    for key in ('result','candidate_reviews','website_clip_reviews','copy_drafts','schedule_master'):assert after.get(key)==before.get(key)
    proof=after['vertical_covers'][asset]['render_proof']
    assert proof['layout']=='upper_title_band' and proof['painter']=='studio.cover_design.design'
    assert proof['thumbnail_text_sha256']==hashlib.sha256(b'Citrus Needs Drainage').hexdigest()
    import production_intelligence as evidence,render_recovery as recovery
    with evidence.database() as db:
        key=after['vertical_covers'][asset]['receipt_id']
        retained=recovery._get(db,key,'retained_cover');intent=recovery._get(db,key.removesuffix(':success')+':intent','cover_upload_intent')
    assert retained['render_proof']==intent['render_proof']==proof
    assert len(p['calls'])==1 and len(p['uploaded'])==1


@pytest.mark.parametrize('bad_field',['frame_sha256','size','centre'])
def test_upper_band_rejects_unbound_focus_before_painting(tmp_path,monkeypatch,bad_field):
    from PIL import Image
    from autoclip_components.engine_imports import install,PREFIX
    import autoclip_cover
    install();cb=importlib.import_module(PREFIX+'.services.cover_brief');cd=importlib.import_module(PREFIX+'.services.studio.cover_design')
    buffer=io.BytesIO();Image.new('RGB',(640,360),'green').save(buffer,format='JPEG');frame=buffer.getvalue()
    source=tmp_path/'source.mp4';source.write_bytes(b'exact fixture');out=tmp_path/'never.jpg'
    binding=dict(frame_sha256=hashlib.sha256(frame).hexdigest(),size=[640,360],centre=.25,face_box=[80,40,160,200])
    binding[bad_field]={'frame_sha256':'wrong','size':[360,640],'centre':True}[bad_field]
    monkeypatch.setattr(cb,'plan',lambda *a,**k:SimpleNamespace(status='ready',source=binding,design={'recipe':'auto'}))
    painter=Mock();monkeypatch.setattr(cd,'design',painter)
    monkeypatch.setattr(__import__('autoclip_components.cover_frame',fromlist=['extract_frame_jpeg']),'extract_frame_jpeg',lambda *a,**k:frame)
    with pytest.raises(ValueError):autoclip_cover.render(source,'Published',out,engine.cover_options({'layout':'upper_title_band'},'Published',10.))
    painter.assert_not_called();assert not out.exists()
