"""Pinned AutoClip render facade with existing host identity/fencing boundaries.

Not enabled in production until integrated revision and media parity tests pass.
"""
import importlib,math,tempfile,os
from pathlib import Path
from autoclip_components.engine_context import CURRENT,Context
from autoclip_components.engine_imports import install,PREFIX
def render(source,draft,output,*,ffmpeg,ffprobe,checkpoint,words=(),progress=lambda value:None,source_region=None):
 install()
 output=Path(output)
 if output.exists():raise ValueError('Do not overwrite an existing verified export')
 if draft.get('aspect')!='portrait' or draft.get('language')!='source' or draft.get('audio_tracks') or draft.get('html_template') or draft.get('creator_pack') or draft.get('caption_mask'):raise ValueError('Unsupported engine authority or format')
 if not draft.get('original_audio'):raise ValueError('Ripped previews must preserve original audio')
 checkpoint()
 with tempfile.TemporaryDirectory(prefix='autoclip-',dir=output.parent) as scratch:
  token=CURRENT.set(Context(Path(scratch),str(ffmpeg),str(ffprobe),checkpoint,tuple(words),source_region=tuple(source_region) if source_region else None))
  try:
   models=importlib.import_module(PREFIX+'.services.studio.models');renderer=importlib.import_module(PREFIX+'.services.studio.render')
   model=models.Draft.model_validate({k:v for k,v in draft.items() if not k.startswith('ripped_')})
   info=renderer._probe(Path(source))
   if any(not isinstance(info.get(k),(int,float)) or not math.isfinite(info[k]) or info[k]<=0 for k in ('width','height','duration')):raise RuntimeError('Media probe failed. Verify the configured FFprobe binary and retained source streams; no render started.')
   scene_bounds=[(s.start,s.end) for s in model.scenes]
   if len(scene_bounds)!=1:raise ValueError('A Ripped export requires one canonical approved passage')
   if source_region:
    x,y,rw,rh=source_region
    if not all(type(v) is int for v in source_region) or min(x,y)<0 or min(rw,rh)<=0 or x+rw>info['width'] or y+rh>info['height']:raise ValueError('Camera region exceeds verified source dimensions')
   clamped=renderer._clamp_scenes_to_video_stream(model,info)
   if [(s.start,s.end) for s in clamped.scenes]!=scene_bounds:raise ValueError('Source timing would change validated boundaries')
   try:result=renderer.render_draft('asset',Path(source),model,'revision',progress,brand_outro=False)
   except RuntimeError as exc:
    details=CURRENT.get().diagnostics
    if details and str(exc).startswith('渲染镜头失败'):
     raise RuntimeError('FFmpeg render failed with code '+str(details['code'])+': '+details['stderr']) from exc
    raise
   if result.get('warnings'):raise ValueError('Requested visual or audio contract was degraded: '+str(result['warnings']))
   if [(v[0],v[1]) for v in result.get('preview_timeline',[])]!=scene_bounds:raise ValueError('Renderer reinterpreted validated boundaries')
   checkpoint();artifact=Path(scratch)/'output/studio/revision.mp4'
   if not artifact.is_file():raise ValueError('AutoClip export is missing')
   import autoclip_audio
   audio_contract=autoclip_audio.contract(source,*scene_bounds[0])
   os.replace(artifact,output);return {**result,'source_size':[int(info.get('width') or 0),int(info.get('height') or 0)],'audio_contract':audio_contract}
  finally:CURRENT.reset(token)


def check_authority(request_id):
    import production_intelligence as evidence,render_recovery as recovery
    with evidence.database() as db:recovery.preview_authority(db,request_id)

def render_revision(source,candidate,output,draft,*,checkpoint,progress=lambda value:None):
    import json,hashlib,vertical_engine
    options=vertical_engine.settings(candidate.get('vertical_settings'))
    words=candidate.get('caption_units') or candidate.get('words') or []
    bounds=[(s['start'],s['end']) for s in draft['scenes']]
    if bounds!=[(float(candidate['start']),float(candidate['end']))]:raise ValueError('Edited draft does not match the validated boundary specification')
    from autoclip_components.runtime import _CONTEXT
    scoped=_CONTEXT.get() or {};canonical=scoped.get('caption_boundary_specification');pages=[]
    if canonical and draft['subtitles'] and draft['packaging']['captions_enabled']:
        from render_recovery import digest
        words=canonical['speech_units']
        pages=vertical_engine.projected_caption_pages(words,candidate['start'],candidate['end'],vertical_engine.CAPTION_PROJECTION_VERSION,canonical_spec=canonical)
        expected={p['id']:(candidate['start']+p['start'],candidate['start']+p['end']) for p in pages}
        cues=draft['packaging']['cues']
        if (draft.get('ripped_caption_selection_revision')!=digest(words)
            or {c['source_page_id']:(c['start'],c['end']) for c in cues}!=expected or len(cues)!=len(expected)):
            raise ValueError('Canonical caption selection differs from the saved draft; previous video and edits are preserved')
    source_region=draft.get('ripped_source_region')
    result=render(source,draft,output,ffmpeg=os.getenv('FFMPEG_BINARY','ffmpeg'),ffprobe=os.getenv('FFPROBE_BINARY','ffprobe'),checkpoint=checkpoint,words=words,progress=progress,source_region=source_region)
    points=draft['scenes'][0].get('crop_track') or [dict(start=0.,crop_x=draft.get('crop_x',.5),mode='fit' if draft['layout']=='blur' else 'crop')]
    proof=dict(caption_projection=draft.get('ripped_caption_projection'),caption_selection_revision=draft.get('ripped_caption_selection_revision'),engine=vertical_engine.VERSION,render_engine='autoclip-original-45eea05',settings=options,settings_revision=vertical_engine.fingerprint(options),mode=options['mode'],points=points,source_size=result.get('source_size',[0,0]),source_region=source_region,caption_events=len(draft['packaging']['cues']) if draft['subtitles'] else 0,basis='original_autoclip_draft',draft_revision=draft['revision'],draft_sha256=hashlib.sha256(json.dumps(draft,sort_keys=True).encode()).hexdigest(),render_result=result)
    if any(p.get('display_basis') for p in pages):proof['caption_display']=[dict(page_id=p['id'],basis=p['display_basis'],source_start=candidate['start']+p['start'],source_end=candidate['start']+p['end']) for p in pages if p.get('display_basis')]
    Path(output).with_suffix('.framing.json').write_text(json.dumps(proof),encoding='utf-8')
    return result

def auto_frame(source,draft):
    import cv2
    install();capture=cv2.VideoCapture(str(source))
    try:width,height=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:capture.release()
    region=draft.get('ripped_source_region')
    if region:
        x,y,rw,rh=region
        if any(type(v) is not int for v in region) or min(x,y)<0 or min(rw,rh)<=0 or x+rw>width or y+rh>height:raise ValueError('Camera region exceeds verified source dimensions')
        width,height=rw,rh
    token=CURRENT.set(Context(Path(source).parent,os.getenv('FFMPEG_BINARY','ffmpeg'),os.getenv('FFPROBE_BINARY','ffprobe'),lambda:None,framing_mode=draft.get('ripped_framing_mode','auto'),source_region=tuple(region) if region else None))
    try:
        models=importlib.import_module(PREFIX+'.services.studio.models');framing=importlib.import_module(PREFIX+'.services.studio.framing')
        return framing.auto_frame(Path(source),models.Draft.model_validate({k:v for k,v in draft.items() if not k.startswith('ripped_')}),width,height)
    finally:CURRENT.reset(token)
