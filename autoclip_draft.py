"""Validated AutoClip Draft projection; Ripped owns speech and source identities."""
import copy,math,importlib
from autoclip_components.engine_imports import install,PREFIX

def validate_caption_binding(binding):
    keys=('source_sha256','transcript_revision','caption_units_revision')
    if not isinstance(binding,dict) or any(not isinstance(binding.get(k),str) or len(binding[k])!=64 or any(c not in '0123456789abcdef' for c in binding[k]) for k in keys):
        raise ValueError('Authoritative caption source and transcript identities are unavailable; saved work is preserved')
    return binding


def initial(data):
    start,end=data['start'],data['end'];opts=data['settings'];points=data.get('points') or []
    if any(p.get('mode') not in {'crop','fit','tile'} for p in points):raise ValueError('Unknown retained camera framing contract')
    points=[{k:v for k,v in {**p,'mode':'fit' if p.get('mode')=='tile' else p.get('mode')}.items() if k in {'start','crop_x','mode','ease'}} for p in points]
    cues=[dict(start=start+c['start'],end=start+c['end'],text=c['text'],original=c.get('original',c['text']),source_page_id=c['id']) for c in data['cues']]
    region=data.get('source_region') or next((p.get('rect') for p in data.get('points',[]) if p.get('mode')=='tile'),None)
    extra={k:data[v] for k,v in [('ripped_caption_projection','caption_projection'),('ripped_caption_binding','caption_binding'),('ripped_caption_selection_revision','caption_selection_revision')] if v in data and data.get('caption_projection')=='measured-words-v2'}
    return dict(**extra,ripped_source_region=region,ripped_framing_mode=opts['mode'],id='draft',title=data['title'],hook='',scenes=[dict(id='scene',label='Verified passage',start=start,end=end,evidence='Existing immutable Ripped boundary specification',crop_x=opts.get('manual_crop',.5),crop_track=points or None)],language='source',aspect='portrait',layout='blur' if opts['mode']=='blurred' else 'crop',crop_x=opts.get('manual_crop',.5),title_style='plain',subtitles=opts['captions'],subtitle_mode='single',subtitle_style='clean',caption_appearance=opts['style'],original_audio=True,revision=1,updated_at='',origin='ripped_verified',packaging=dict(version=1,template='interview_zh',audience_language='en',source_language='en',title_lines=[],title_accent_line=0,cues=cues,speakers=[],tags=[],tags_enabled=False,captions_enabled=opts['captions'],title_enabled=False,highlights=[],burned_captions=False,fallback=False,style='classic'))

def validate(value,data):
    install();value=copy.deepcopy(value);mode=value.pop('ripped_framing_mode','auto');region=value.pop('ripped_source_region',None)
    projection=value.pop('ripped_caption_projection','legacy-segments-v1');binding=value.pop('ripped_caption_binding',None)
    selection=value.pop('ripped_caption_selection_revision',None)
    if projection=='measured-words-v2' and selection!=data.get('caption_selection_revision'):raise ValueError('Canonical caption selection changed; saved work is preserved')
    if projection!=data.get('caption_projection','legacy-segments-v1') or projection=='measured-words-v2' and binding!=data.get('caption_binding'):raise ValueError('Caption source or projection changed; reconcile saved work before rendering')
    if projection=='measured-words-v2':validate_caption_binding(binding)
    if region is not None and (not isinstance(region,list) or len(region)!=4 or any(type(n) is not int for n in region) or region!=data.get('source_region')):raise ValueError('Camera region must match the verified retained source framing')
    if mode not in {'auto','single','active','blurred'}:raise ValueError('Choose an existing framing mode')
    model=importlib.import_module(PREFIX+'.services.studio.models').Draft.model_validate(value)
    v=model.model_dump(mode='json',exclude_none=True);v['ripped_framing_mode']=mode;v['ripped_source_region']=region
    if projection=='measured-words-v2':v.update(ripped_caption_projection=projection,ripped_caption_binding=binding,ripped_caption_selection_revision=selection)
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
    if value.get('ripped_caption_projection')==vertical_engine.CAPTION_PROJECTION_VERSION:opts['caption_projection']=vertical_engine.CAPTION_PROJECTION_VERSION
    return vertical_engine.settings(opts)


def render_identity(value):
    """Conservative visual snapshot; publishing labels never trigger FFmpeg work.

    Keep every render-affecting field, including unsupported/new fields, unless
    the existing renderer contract explicitly treats it as nonvisual metadata.
    """
    value=copy.deepcopy(value)
    for key in ('id','title','hook','revision','updated_at','origin'):
        value.pop(key,None)
    value.pop('ripped_caption_binding',None)
    value.pop('ripped_caption_selection_revision',None)
    value.pop('ripped_caption_projection',None)  # Version is provenance; actual cue geometry/text owns visual identity.
    if not value.get('subtitles') or not (value.get('packaging') or {}).get('captions_enabled'):
        value.pop('ripped_caption_projection',None)
        if value.get('packaging'):value['packaging'].pop('cues',None)
    for scene in value.get('scenes') or []:
        for key in ('label','evidence'):scene.pop(key,None)
    return value



def reproject_captions(value,old_data,new_data):
    """Move explicit caption corrections by unique measured source occurrence.

    Only presentation changes. Never change source timing, canonical text, old
    saved drafts or immutable export snapshots. Unmappable work remains held.
    """
    from difflib import SequenceMatcher
    from vertical_engine import CAPTION_PROJECTION_VERSION
    if (not old_data.get('caption_binding') or old_data['caption_binding']!=new_data.get('caption_binding')
        or old_data['media_revision']!=new_data['media_revision']
        or (old_data['start'],old_data['end'])!=(new_data['start'],new_data['end'])):
        raise ValueError('Caption source, transcript or media changed; saved edits are preserved for reconciliation')
    validate_caption_binding(old_data['caption_binding'])
    before={p['id']:p for p in old_data['cues']};after=copy.deepcopy(new_data['cues'])
    locations={};duplicates=set()
    for pi,page in enumerate(after):
        for ti,ref in enumerate(page.get('token_refs') or []):
            key=tuple(ref)
            if key in locations:duplicates.add(key)
            locations[key]=(pi,ti)
    replacements={}
    for cue in value['packaging']['cues']:
        page=before[cue['source_page_id']];original=page['original'].split();edited=cue['text'].split()
        if original==edited:continue
        refs=page.get('token_refs')
        if not refs or len(refs)!=len(original):raise ValueError('Saved caption correction needs measured occurrence reconciliation; no edit was discarded')
        for tag,a,b,c,d in SequenceMatcher(a=original,b=edited,autojunk=False).get_opcodes():
            if tag=='equal':continue
            if a==b:raise ValueError('Inserted legacy caption text requires explicit reconciliation; saved work is preserved')
            if sum(original[i:i+b-a]==original[a:b] for i in range(len(original)-(b-a)+1))!=1:
                raise ValueError('Repeated legacy text has ambiguous edit provenance; saved work is preserved')
            keys=[tuple(ref) for ref in refs[a:b]]
            positions=[locations.get(key) for key in keys]
            if any(key in duplicates for key in keys) or any(pos is None for pos in positions):
                raise ValueError('A saved caption edit refers to removed or ambiguous speech; saved work is preserved')
            if b-a==d-c:
                for (pi,ti),replacement in zip(positions,edited[c:d]):replacements.setdefault(pi,[]).append((ti,ti+1,[replacement]))
                continue
            pi,first=positions[0]
            if positions!=[(pi,first+i) for i in range(len(positions))]:
                raise ValueError('A saved correction crosses regrouped caption pages; saved work is preserved')
            replacements.setdefault(pi,[]).append((first,first+len(positions),edited[c:d]))
    for pi,edits in replacements.items():
        words=after[pi]['text'].split()
        for a,b,replacement in sorted(edits,reverse=True):words[a:b]=replacement
        if not words:raise ValueError('A caption page cannot lose all measured speech')
        after[pi]['text']=' '.join(words)
    result=copy.deepcopy(value)
    result['packaging']['cues']=[dict(start=new_data['start']+p['start'],end=new_data['start']+p['end'],
        text=p['text'],original=p['original'],source_page_id=p['id']) for p in after]
    result['ripped_caption_projection']=CAPTION_PROJECTION_VERSION
    result['ripped_caption_binding']=copy.deepcopy(new_data['caption_binding'])
    result['ripped_caption_selection_revision']=new_data.get('caption_selection_revision')
    return result
