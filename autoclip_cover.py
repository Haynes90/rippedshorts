"""Original AutoClip frame selection, local cover planning and typesetting."""
import hashlib,importlib,os,tempfile
from pathlib import Path
from autoclip_components.engine_imports import install,PREFIX

SOURCE_FRAME_CONTRACT='autoclip-original-source-frame-v1'

def render(video,title,destination,options,*,origin=None,rows=(),automatic=False,approved_media_sha256=None,checkpoint=lambda:None):
    install();cb=importlib.import_module(PREFIX+'.services.cover_brief')
    from autoclip_components.runtime import get_ffmpeg_path
    from autoclip_components.cover_frame import extract_frame_jpeg
    from autoclip_components.engine_context import CURRENT,Context
    origin=dict(origin or dict(kind='verified_output',source_timestamp_sec=options['frame_time']))
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='autoclip-cover-',dir=Path(destination).parent) as scratch:
        token=CURRENT.set(Context(Path(scratch),get_ffmpeg_path(),os.getenv('FFPROBE_BINARY','ffprobe'),checkpoint))
        try:
            if automatic:
                selector=importlib.import_module(PREFIX+'.services.studio.cover_design');trace={}
                frame,_,_=selector.pick_frame(Path(video),dict(start=origin['clip_range'][0],end=origin['clip_range'][1]),list(rows),
                    local_revision=0,context=None,trace=trace)
                origin.update(trace)
                chosen=origin.get('source_timestamp_sec');start,end=origin['clip_range']
                if type(chosen) not in (int,float) or not __import__('math').isfinite(chosen) or not start<=chosen<end:raise ValueError('Original cover selector returned an out-of-passage frame')
                origin['output_timestamp_sec']=chosen-start
            else:
                frame=extract_frame_jpeg(Path(video),at_sec=origin['source_timestamp_sec'],max_width=1920,strict=origin.get('kind')=='video_frame')
            checkpoint()
            origin.update(frame_sha256=hashlib.sha256(frame).hexdigest(),seek_precision_seconds=.001,
                timestamp_basis='requested_source_seek_not_measured_frame_pts')
            opts=cb.Options(recipe=options.get('recipe','auto'),mode='crop_grade_text_only',frame_time=origin['source_timestamp_sec'])
            brief=cb.plan(frame,title=options['title_text'],strategy='youtube_short',size=(1080,1920),origin=origin,
                rows=list(rows),options=opts,locked=True)
            if brief.status!='ready':raise ValueError('Local cover construction is not ready')
            layout=options.get('layout','overlay');focus=None;focus_basis=None;font_basis=None
            if layout=='upper_title_band':
                # Direct pinned painter reuse, sharing the SAME frame admission,
                # source analysis, queue, fencing and retention as overlay covers.
                import io,math
                from PIL import Image
                selector=importlib.import_module(PREFIX+'.services.studio.cover_design')
                with Image.open(io.BytesIO(frame)) as photo:frame_size=list(photo.size)
                source=brief.source
                if source.get('frame_sha256')!=origin['frame_sha256'] or source.get('size')!=frame_size:
                    raise ValueError('Thumbnail focus does not belong to the exact selected frame')
                if source.get('face_box') is not None:
                    focus=source.get('centre')
                    if type(focus) not in (int,float) or not math.isfinite(focus) or not 0<=focus<=1:
                        raise ValueError('Invalid original thumbnail face centre')
                focus_basis='original_detected_frame_centre' if focus is not None else 'original_default_centre'
                image=selector.design(frame,width=1080,height=1920,title_lines=[options['title_text']],palette=None,crop_centre=focus)
                font=selector._font(24,'Black');font_basis=Path(str(getattr(font,'path',''))).name or type(font).__name__
                painter='studio.cover_design.design';recipe='upper_title_band'
            elif layout=='overlay':
                image,typesetting=cb.render(frame,brief);painter='cover_brief.render';recipe=brief.design['recipe']
            else:raise ValueError('Unknown thumbnail layout')
            checkpoint()
            Path(destination).write_bytes(image)
        finally:CURRENT.reset(token)
    with Path(video).open('rb') as source:source_hash=hashlib.file_digest(source,'sha256').hexdigest()
    return dict(title_sha256=hashlib.sha256(title.encode()).hexdigest(),media_sha256=approved_media_sha256 or source_hash,
        source_frame=origin,source_sha256=source_hash,sha256=hashlib.sha256(image).hexdigest(),
        engine='autoclip-45eea05-original-cover',recipe=recipe,layout=layout,painter=painter,
        thumbnail_text_sha256=hashlib.sha256(options['title_text'].encode()).hexdigest(),
        requested_recipe=options.get('recipe'),focus_centre=focus,focus_basis=focus_basis,
        font_basis=font_basis,applied_palette='azure' if layout=='upper_title_band' else None)
