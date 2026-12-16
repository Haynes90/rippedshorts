"""Read-only Studio projection over existing review, timing and media contracts."""
import json
from pathlib import Path
from urllib.parse import quote


def data(request_id,state,asset,token,*,readonly=False,verified_media=False):
    from finished_clip_review import clips
    from render_recovery import preview_items,asset_id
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
    cues=engine.caption_pages(engine.caption_cues(units,start,end),settings.get('caption_overrides')) if units else []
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
    return dict(version=1,asset_id=asset,media_revision=clip['media_revision'],edit_version=edit.get('version',0),title=title,
        media_receipt_id=clip.get('media_receipt_id'),duration=end-start,start=start,end=end,format='9:16',frozen=frozen,readonly=readonly,points=(clip.get('framing') or {}).get('points') or [],settings=settings,cues=cues,
        media_url=f'/api/ripped-shorts/review/{token}/clip/{quote(asset,safe="")}/media?rev='+quote(clip['media_revision'],safe=''),source_url=source_url,
        cover_url=f'/api/ripped-shorts/review/{token}/clip/{quote(asset,safe="")}/cover' if ready else None,
        caption_positions={key:engine.caption_margin({**settings['style'],'position_preset':key})/1920*100 for key in ['upper','bottom','lower']},
        cover_allowed=bool(draft.get('video_title')),cover_ready=ready,cover=cfg,cover_request=(state.get('cover_requests') or {}).get(asset),
        source_region=(clip.get('framing') or {}).get('source_region') or next((p.get('rect') for p in (clip.get('framing') or {}).get('points',[]) if p.get('mode')=='tile'),None),
        message='Submitted media is frozen. Editing cannot change accepted publishing records.' if frozen else 'Technical validation sessions cannot submit owner edits.' if readonly else '')
