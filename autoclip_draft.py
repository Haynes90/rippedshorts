"""Validated AutoClip Draft projection; Ripped owns speech and source identities."""
import copy,math,importlib
from autoclip_components.engine_imports import install,PREFIX

def initial(data):
    start,end=data['start'],data['end'];opts=data['settings'];points=data.get('points') or []
    if any(p.get('mode') not in {'crop','fit','tile'} for p in points):raise ValueError('Unknown retained camera framing contract')
    points=[{k:v for k,v in {**p,'mode':'fit' if p.get('mode')=='tile' else p.get('mode')}.items() if k in {'start','crop_x','mode','ease'}} for p in points]
    cues=[dict(start=start+c['start'],end=start+c['end'],text=c['text'],original=c.get('original',c['text']),source_page_id=c['id']) for c in data['cues']]
    region=data.get('source_region') or next((p.get('rect') for p in data.get('points',[]) if p.get('mode')=='tile'),None)
    return dict(ripped_source_region=region,ripped_framing_mode=opts['mode'],id='draft',title=data['title'],hook='',scenes=[dict(id='scene',label='Verified passage',start=start,end=end,evidence='Existing immutable Ripped boundary specification',crop_x=opts.get('manual_crop',.5),crop_track=points or None)],language='source',aspect='portrait',layout='blur' if opts['mode']=='blurred' else 'crop',crop_x=opts.get('manual_crop',.5),title_style='plain',subtitles=opts['captions'],subtitle_mode='single',subtitle_style='clean',caption_appearance=opts['style'],original_audio=True,revision=1,updated_at='',origin='ripped_verified',packaging=dict(version=1,template='interview_zh',audience_language='en',source_language='en',title_lines=[],title_accent_line=0,cues=cues,speakers=[],tags=[],tags_enabled=False,captions_enabled=opts['captions'],title_enabled=False,highlights=[],burned_captions=False,fallback=False,style='classic'))

def validate(value,data):
    install();value=copy.deepcopy(value);mode=value.pop('ripped_framing_mode','auto');region=value.pop('ripped_source_region',None)
    if region is not None and (not isinstance(region,list) or len(region)!=4 or any(type(n) is not int for n in region) or region!=data.get('source_region')):raise ValueError('Camera region must match the verified retained source framing')
    if mode not in {'auto','single','active','blurred'}:raise ValueError('Choose an existing framing mode')
    model=importlib.import_module(PREFIX+'.services.studio.models').Draft.model_validate(value)
    v=model.model_dump(mode='json',exclude_none=True);v['ripped_framing_mode']=mode;v['ripped_source_region']=region
    if model.id!='draft' or model.aspect!='portrait' or model.language!='source' or not model.original_audio or model.audio_tracks or model.html_template or model.creator_pack or model.caption_mask:raise ValueError('Unsupported source, format or audio authority')
    if len(model.scenes)!=1 or model.scenes[0].id!='scene' or (model.scenes[0].start,model.scenes[0].end)!=(data['start'],data['end']):raise ValueError('Speech cuts remain validated by Ripped Shorts. Use Request Adjustment for passage changes; your visual draft is preserved.')
    if not model.packaging or model.packaging.template!='interview_zh' or model.packaging.style!='classic' or model.subtitle_mode!='single' or model.packaging.burned_captions or model.strip_caption_punctuation:raise ValueError('Keep the existing measured whole-cue caption contract')
    if model.packaging.title_lines or model.packaging.speakers or model.packaging.tags or model.packaging.highlights:raise ValueError('Unexpected transcript or editorial metadata')
    measured={c['id']:(data['start']+c['start'],data['start']+c['end']) for c in data['cues']}
    seen=set()
    for cue in model.packaging.cues:
        key=cue.source_page_id
        if key not in measured or key in seen or (cue.start,cue.end)!=measured[key] or not cue.text.strip():raise ValueError('Caption corrections must preserve measured cue identities and timing')
        seen.add(key)
    if seen!=set(measured):raise ValueError('Keep every measured caption cue; toggle captions instead of deleting speech')
    for scene in model.scenes:
        points=scene.crop_track or []
        if any(not math.isfinite(p.start) or not 0<=p.start<scene.end-scene.start for p in points) or any(a.start>=b.start for a,b in zip(points,points[1:])):raise ValueError('Crop trajectory exceeds the verified passage')
    return v

def settings(value,data):
    import vertical_engine
    opts=copy.deepcopy(data['settings']);opts['captions']=bool(value['subtitles'] and value['packaging']['captions_enabled']);opts['style']=value.get('caption_appearance') or {}
    opts.pop('manual_crop',None);opts['mode']='blurred' if value['layout']=='blur' else value.get('ripped_framing_mode','auto')
    cues={c['id']:c for c in data['cues']};opts['caption_overrides']={c['source_page_id']:c['text'] for c in value['packaging']['cues'] if c['text']!=cues[c['source_page_id']]['text']}
    return vertical_engine.settings(opts)


def render_identity(value):
    """Conservative visual snapshot; publishing labels never trigger FFmpeg work.

    Keep every render-affecting field, including unsupported/new fields, unless
    the existing renderer contract explicitly treats it as nonvisual metadata.
    """
    value=copy.deepcopy(value)
    for key in ('id','title','hook','revision','updated_at','origin'):
        value.pop(key,None)
    for scene in value.get('scenes') or []:
        for key in ('label','evidence'):scene.pop(key,None)
    return value
