"""Read-only Studio projection over existing review, timing and media contracts."""
import json
from pathlib import Path
from urllib.parse import quote


def data(request_id,state,asset,token,*,readonly=False,verified_media=False,caption_projection=None):
    from finished_clip_review import clips
    from render_recovery import preview_items,asset_id,digest
    import vertical_engine as engine
    from clip_review_state import candidate_items,website_first
    clip=next((c for c in clips(request_id,state) if c['asset_id']==asset and c['finished']),None)
    if not clip or clip['format']!='9:16':raise ValueError('Choose a verified Short. Native horizontal editing remains in its existing review workflow.')
    index=next(i for i,c in enumerate(state['result']['segments']) if asset_id(request_id,'short',c,i)==asset)
    original=next((entry[3] for entry in preview_items(request_id,state) if entry[0]==asset),state['result']['segments'][index])
    edit=(state.get('vertical_edits') or {}).get(asset) or {}
    options=((clip.get('framing') or {}).get('settings') or original.get('vertical_settings')) if verified_media else (edit.get('settings') or original.get('vertical_settings'))
    settings=engine.settings(options)
    start,end=map(float,clip['bounds']);units=original.get('words') or state.get('topic_source_segments') or []
    saved=(state.get('autoclip_drafts') or {}).get(asset) or {}
    saved_projection=(saved['draft'].get('ripped_caption_projection','legacy-segments-v1') if saved.get('draft') and not verified_media else None)
    projection=caption_projection or saved_projection or (clip.get('framing') or {}).get('caption_projection') or 'legacy-segments-v1'
    corrections=settings.get('caption_overrides') if settings.get('caption_projection','legacy-segments-v1')==projection else None
    canonical=None;caption_units=units
    if projection==engine.CAPTION_PROJECTION_VERSION and original.get('boundary_specification_id'):
        canonical=__import__('boundary_specification').caption_selection(original,request_id=request_id,asset_id=asset)
        caption_units=canonical['speech_units']
    cues=engine.projected_caption_pages(caption_units,start,end,projection,corrections,canonical_spec=canonical) if caption_units else []
    from production_intelligence import identity
    caption_binding=dict(source_sha256=(state.get('source_validation') or {}).get('source_sha256'),
        transcript_revision=digest(state.get('topic_source_segments') or []),caption_units_revision=digest(units))
    draft=next((d for d in state.get('copy_drafts') or [] if d.get('asset_id')==asset),{})
    title=draft.get('video_title') or clip.get('title') or 'Short'
    source_url=None
    candidate=next((c for c in candidate_items(request_id,state) if c['asset_id']==asset),None) if website_first(state) else None
    proof=state.get('source_validation') or {}
    if candidate and proof.get('status')=='verified' and Path(state.get('video_path') or '/nonexistent').is_file():
        source_url=f'/api/ripped-shorts/review/{token}/candidate/{quote(asset,safe="")}/source?revision='+quote(candidate['revision'],safe='')
    from production_intelligence import identity
    cover=(state.get('vertical_covers') or {}).get(asset) or {}
    ready=bool(cover and cover.get('media_revision')==clip['media_revision'] and cover.get('title_revision')==identity(title))
    cfg=cover.get('cover_options') or dict(frame_time=min(.5,max(0,end-start-.05)),title_text=title,style='card')
    frozen=bool(clip['frozen'] or state.get('schedule_requested_at'))
    return dict(caption_selection_revision=digest(canonical['speech_units']) if canonical else None,caption_projection=projection,caption_binding=caption_binding,media_geometry=(original.get('completion_check') or {}).get('export_media') or {},version=1,asset_id=asset,media_revision=clip['media_revision'],edit_version=edit.get('version',0),title=title,
        media_receipt_id=clip.get('media_receipt_id'),duration=end-start,start=start,end=end,format='9:16',frozen=frozen,readonly=readonly,points=(clip.get('framing') or {}).get('points') or [],settings=settings,cues=cues,
        media_url=f'/api/ripped-shorts/review/{token}/clip/{quote(asset,safe="")}/media?rev='+quote(clip['media_revision'],safe=''),source_url=source_url,
        cover_url=f'/api/ripped-shorts/review/{token}/clip/{quote(asset,safe="")}/cover' if ready else None,
        caption_positions={key:engine.caption_margin({**settings['style'],'position_preset':key})/1920*100 for key in ['upper','bottom','lower']},
        cover_allowed=bool(draft.get('video_title')),cover_ready=ready,cover=cfg,cover_request=(state.get('cover_requests') or {}).get(asset),
        source_region=(clip.get('framing') or {}).get('source_region') or next((p.get('rect') for p in (clip.get('framing') or {}).get('points',[]) if p.get('mode')=='tile'),None),
        message='Submitted media is frozen. Editing cannot change accepted publishing records.' if frozen else 'Technical validation sessions cannot submit owner edits.' if readonly else '')


def caption_evidence(request_id,state,asset_id):
    """Bounded private timing evidence for this exact playable asset; no operations."""
    import math
    from finished_clip_review import clips
    from render_recovery import preview_items
    clip=next((c for c in clips(request_id,state) if c['asset_id']==asset_id and c['finished']),None)
    if not clip or clip['format']!='9:16':raise ValueError('Choose a verified Short')
    from batch_progress import selected_assets
    entries=preview_items(request_id,state) if state.get('preview_first_version')==1 else selected_assets(request_id,state)
    candidate=next((c for asset,_,_,c in entries if asset==asset_id),None)
    if candidate is None:raise ValueError('Exact retained candidate is unavailable')
    start,end=clip['bounds']
    def edges(units):
        found=[]
        for index,u in enumerate(units or []):
            if not isinstance(u,dict):continue
            a,b=u.get('start'),u.get('end')
            if any(type(v) not in (int,float) or not math.isfinite(v) for v in (a,b)) or b<start or a>end:continue
            found.append((index,u))
        chosen=list(dict.fromkeys([i for i,_ in found[:2]]+[i for i,_ in found[-2:]]))
        result=[]
        for index,u in found:
            if index not in chosen:continue
            def bounded(record,keys):
                item={};invalid=[];truncated=[]
                for k in keys:
                    if k not in record:continue
                    v=record[k];limit=8000 if k in {'word','text'} else 128
                    if isinstance(v,str):
                        item[k]=v[:limit]
                        if len(v)>limit:truncated.append(k)
                    elif v is None or type(v) in (int,bool) or type(v) is float and math.isfinite(v):item[k]=v
                    else:invalid.append(k)
                if invalid:item['invalid_fields']=invalid
                if truncated:item['truncated_fields']=truncated
                return item
            item=bounded(u,('start','end','timing_basis','speaker','text','word'));item['index']=index
            raw=u.get('words',[])
            if not isinstance(raw,list):item['invalid_words_type']=type(raw).__name__;raw=[]
            item.update(words=[bounded(w,('start','end','word','text','speaker')) if isinstance(w,dict) else {'invalid_record_type':type(w).__name__} for w in raw[:250]],words_truncated=len(raw)>250)
            result.append(item)
        return dict(overlapping_units=len(found),edge_units=result)
    proof=state.get('source_validation') or {};transcript=state.get('transcript_evidence') or {}
    value=dict(version=1,request_id=request_id,asset_id=asset_id,media_revision=clip['media_revision'],bounds=clip['bounds'],source_sha256=proof.get('source_sha256'),
        transcript_provenance={k:transcript[k] for k in ('revision','origin','provider','contract_version','source_id') if k in transcript},
        candidate=edges(candidate.get('words')),source=edges(state.get('topic_source_segments')))
    if len(json.dumps(value).encode())>131072:raise ValueError('Bounded caption evidence exceeded limit; no processing started')
    return value
