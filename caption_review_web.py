"""Temporary mobile copy-review portal for Ripped Shorts."""
from __future__ import annotations

import html
import json
import os
import re
import secrets
import threading
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request, Response

from audio_master_handoff import connect

def _technical_review_read_only(request: Request):
    if request.method in {'GET','HEAD','OPTIONS'}:return
    technical=request.headers.get('x-ripped-review-purpose')=='technical_validation'
    token=request.path_params.get('token')
    if token:
        with _db() as db:
            row=db.execute('SELECT purpose FROM copy_review_sessions WHERE token=?',(token,)).fetchone()
        technical=technical or bool(row and row['purpose']=='technical_validation')
    if technical:raise HTTPException(status_code=403,detail='Technical validation is read-only and cannot submit owner actions')


router = APIRouter(dependencies=[Depends(_technical_review_read_only)])

_REVIEW_TTL_DAYS = max(1, int(os.getenv("COPY_REVIEW_TTL_DAYS", "14")))
_DRIVE_ID_RE = re.compile(r"/file/d/([A-Za-z0-9_-]+)")
_PREVIEW_LOCK = threading.Lock()
_SESSION_SCHEMA_LOCK = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def _public_base_url() -> str:
    value = (
        os.getenv("RIPPED_SHORTS_PUBLIC_URL")
        or os.getenv("RAILWAY_PUBLIC_DOMAIN")
        or ""
    ).strip().rstrip("/")
    if value and not value.startswith(("http://", "https://")):
        value = "https://" + value
    return value


def _db():
    db = connect()
    db.execute(
        "CREATE TABLE IF NOT EXISTS copy_review_sessions ("
        "token TEXT PRIMARY KEY, request_id TEXT NOT NULL, created_at TEXT NOT NULL, "
        "expires_at TEXT NOT NULL, last_opened_at TEXT, completed_at TEXT)"
    )
    with _SESSION_SCHEMA_LOCK:
        if 'purpose' not in {r['name'] for r in db.execute('PRAGMA table_info(copy_review_sessions)')}:
            db.execute("ALTER TABLE copy_review_sessions ADD COLUMN purpose TEXT NOT NULL DEFAULT 'owner_review'")
    return db


def ensure_review_session(request_id: str, *, purpose='owner_review') -> dict[str, str]:
    """Return a live 14-day review link for a Ripped Shorts request."""
    if purpose not in {'owner_review','technical_validation'}:raise ValueError('Unknown review purpose')
    now_dt = _now()
    with _db() as db:
        rows = db.execute(
            "SELECT * FROM copy_review_sessions WHERE request_id=? "
            "ORDER BY created_at DESC",
            (request_id,),
        ).fetchall()
        for row in rows:
            if row['purpose']!=purpose:continue
            try:
                expires = datetime.fromisoformat(str(row["expires_at"]))
            except ValueError:
                continue
            if expires > now_dt and not row["completed_at"]:
                token = str(row["token"])
                base = _public_base_url()
                return {
                    "token": token,
                    "url": f"{base}/review/{token}" if base else "",
                    "expires_at": str(row["expires_at"]),
                }

        token = secrets.token_urlsafe(24)
        expires = now_dt + timedelta(days=_REVIEW_TTL_DAYS)
        db.execute(
            "INSERT INTO copy_review_sessions "
            "(token, request_id, created_at, expires_at, last_opened_at, completed_at, purpose) "
            "VALUES (?,?,?,?,?,?,?)",
            (token, request_id, _iso(now_dt), _iso(expires), "", "",purpose),
        )

    base = _public_base_url()
    return {
        "token": token,
        "url": f"{base}/review/{token}" if base else "",
        "expires_at": _iso(expires),
    }


def review_url_for_request(request_id: str, stage: str = 'final') -> str:
    if stage not in {'shorts', 'highlights', 'editorial', 'framing', 'final'}:
        raise ValueError('Unknown review stage')
    url = ensure_review_session(request_id).get("url", "")
    return url + '?stage=' + stage + '#' + stage if url else ''


def _session(token: str):
    with _db() as db:
        row = db.execute(
            "SELECT * FROM copy_review_sessions WHERE token=?",
            (token,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Review session not found")
        try:
            expires = datetime.fromisoformat(str(row["expires_at"]))
        except ValueError:
            raise HTTPException(status_code=410, detail="Review session expired")
        if expires <= _now():
            raise HTTPException(status_code=410, detail="Review session expired")
        db.execute(
            "UPDATE copy_review_sessions SET last_opened_at=? WHERE token=?",
            (_iso(_now()), token),
        )
        return row


def _request_row(request_id: str):
    with connect() as db:
        row = db.execute(
            "SELECT * FROM telegram_requests WHERE request_id=?",
            (request_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Ripped Shorts request not found")
    return row


def _media_for_state(state: dict[str, Any], request_id: str, verified_clips=None) -> dict[str, str]:
    if state.get('preview_first_version') == 1:
        items = verified_clips if verified_clips is not None else __import__('finished_clip_review').clips(request_id, state)
        return {c['asset_id']:c['media_url'] for c in items if c['finished']}
    media: dict[str, str] = {}
    clips = (state.get("result") or {}).get("segments", [])
    reviews = dict(state.get("candidate_reviews") or {})
    for index, clip in enumerate(clips):
        number = int(clip.get("candidate_number") or index + 1)
        url = str((reviews.get(str(index)) or {}).get("clip_url") or "")
        if url:
            media[f"{request_id}:short:{number}"] = url

    topics = (state.get("topic_result") or {}).get("segments", [])
    topic_reviews = dict(state.get("topic_reviews") or {})
    for index, _segment in enumerate(topics):
        url = str((topic_reviews.get(str(index)) or {}).get("segment_url") or "")
        if url:
            media[f"{request_id}:highlight:{index + 1}"] = url
    return media


def _scheduling_result(request_id, state):
    schedule=state.get('schedule_master') or {}
    receipt=schedule.get('shorts_response') or {}
    accepted=schedule.get('shorts_status')=='accepted' and bool(receipt.get('asset_group_ids'))
    return {'status':'scheduler_accepted' if accepted else 'schedule_requested',
            'request_id':request_id,'receipt':receipt if accepted else {},
            'error':schedule.get('shorts_error') if not accepted else None}


def _drive_preview(url: str) -> str:
    match = _DRIVE_ID_RE.search(url or "")
    if not match:
        return ""
    return f"https://drive.google.com/file/d/{match.group(1)}/preview"


def _payload_for_session(token: str) -> dict[str, Any]:
    from caption_checkpoints import complete_post, editor_revision
    session = _session(token)
    request_id = str(session["request_id"])
    row = _request_row(request_id)
    state = json.loads(row["state_json"])
    drafts = list(state.get("copy_drafts") or [])
    from clip_review_state import website_first, candidate_items, processing_label
    website = website_first(state)
    candidates = candidate_items(request_id,state) if website and state.get('preview_first_version')!=1 else []
    if not website and not drafts and not state.get("result") and not state.get("topic_result"):
        raise HTTPException(status_code=409, detail="Copy review is not ready yet")

    parsed = state.get("parsed") or {}
    video_id = str(parsed.get("video_id") or "")
    title = str(state.get("vid_title") or "").strip() or "Untitled import"
    verified_clips = __import__('finished_clip_review').clips(request_id, state, __import__('clip_review_state').reviews(request_id))
    media = _media_for_state(state, request_id, verified_clips)
    playable_assets = {c['asset_id'] for c in verified_clips if c['finished']}

    items = []
    for index, draft in enumerate(drafts):
        if (website or state.get('preview_first_version') == 1) and str(draft.get('asset_id') or '') not in playable_assets:
            continue  # Keep original draft indexes and records; omit unavailable media from normal review.
        drive_url = media.get(str(draft.get("asset_id") or ""), "")
        cover=(state.get('vertical_covers') or {}).get(draft.get('asset_id')) or {}
        actual=next((c for c in verified_clips if c['asset_id']==draft.get('asset_id')),None)
        cover_current=bool(actual and cover.get('title_revision')==__import__('production_intelligence').identity(draft.get('video_title')) and cover.get('media_revision')==actual['media_revision'])
        thumbnail_selected=bool(draft.get('thumbnail_enabled') and cover_current and (draft.get('thumbnail') or {}).get('receipt_id')==cover.get('receipt_id'))
        items.append(
            {
                "cover_ready":bool((state.get('vertical_covers') or {}).get(str(draft.get('asset_id') or ''),{}).get('title_revision')==__import__('production_intelligence').identity(draft.get('video_title')) and (state.get('vertical_covers') or {}).get(str(draft.get('asset_id') or ''),{}).get('media_revision')==next((c['media_revision'] for c in verified_clips if c['asset_id']==draft.get('asset_id')),None)),
                "cover_receipt_id":cover.get('receipt_id','') if cover_current else '',
                "thumbnail_conflict":bool(draft.get("thumbnail_enabled") and not thumbnail_selected),
                "thumbnail_receipt_id":cover.get('receipt_id','') if thumbnail_selected else '',
                "index": index,
                "asset_id": str(draft.get("asset_id") or ""),
                "asset_type": str(draft.get("asset_type") or ""),
                "candidate_number": int(draft.get("candidate_number") or index + 1),
                "social_caption": str(draft.get("social_caption") or ""),
                "video_title": str(draft.get("video_title") or ""),
                "instagram_reel_mode": draft.get('instagram_reel_mode', 'REGULAR'),
                "instagram_reel_automatic": (state.get('instagram_reel_policy') or {}).get('mode') in ('ALTERNATE', 'RANDOM'),
                "instagram_reel_mode_override": str(draft.get('asset_id') or '') in ((state.get('instagram_reel_policy') or {}).get('overrides') or {}),
                "instagram_reel_automatic_mode": __import__('caption_checkpoints').automatic_reel_mode(state, draft.get('asset_id')),
                "video_description": str(draft.get("video_description") or ""),
                "hashtags": str(draft.get("hashtags") or ""),
                "complete_post": complete_post(draft),
                "copy_revision": editor_revision(draft),
                "copy_status": str(draft.get("copy_status") or "pending"),
                "user_edited": bool(draft.get("user_edited")),
                "regeneration_count": int(draft.get("regeneration_count") or 0),
                "favorite": bool(draft.get('favorite')),
                "editorial_hold": bool(draft.get('editorial_hold')),
                "selection_feedback": str(draft.get('selection_feedback') or ''),
                "drive_url": drive_url,
                "preview_url": ('/api/ripped-shorts/review/'+token+'/clip/'+quote(str(draft.get('asset_id') or ''),safe='')+'/media') if str(draft.get('asset_id') or '') in playable_assets else '',
            }
        )

    from batch_progress import summarize
    batch = summarize(request_id,state)
    candidate_evidence=[]
    for lane,key,review_key in [('9:16','result','candidate_reviews'),('16:9','topic_result','topic_reviews')]:
        for number,clip in enumerate((state.get(key) or {}).get('segments') or [],1):
            review=(state.get(review_key) or {}).get(str(number-1)) or {}
            candidate_evidence.append({'format':lane,'number':number,'candidate_id':clip.get('candidate_id'),
                'title':clip.get('subject_description') or clip.get('title') or next(iter(clip.get('topic_titles') or []),None),
                'transcript':clip.get('transcript'),'reason':clip.get('reason') or clip.get('why_it_will_work'),
                'selection_provenance':clip.get('selection_provenance') or {},
                'review_status':review.get('status','pending'),'error':review.get('render_error'),
                'diagnostics':review.get('render_diagnostics'), 'learning_influence':clip.get('learning_influence'),
                'framing_plan':clip.get('framing_plan')})
    from creator_approval import suggestions, approved_batch, source_suggestions
    creator_brand = str(state.get("show_id") or "").upper()
    creator_required = creator_brand in {"TCB", "TDOG"}
    creator_suggestions = source_suggestions(title, suggestions(creator_brand, str(state.get("youtube_channel_id") or ""))) if creator_required else []
    creator_approval = approved_batch(request_id) if creator_required else None
    completed = sum(
        item["copy_status"] in {"approved", "edited"} or item["user_edited"]
        for item in items
    )
    regenerated = sum(item["regeneration_count"] > 0 for item in items)
    gallery = [c for c in verified_clips if c['finished']] if website or state.get('preview_first_version') == 1 else verified_clips
    schedule_blockers = []
    schedule_copy_blockers = []
    if website or state.get('preview_first_version') == 1:
        if state.get('acceptance_demo'):
            schedule_blockers.append('This acceptance review is not yet enabled for scheduling.')
        # Match the existing handoff's per-clip hold exclusion. A held clip is
        # retained for later review; it must not block unrelated eligible media.
        held_ids = {d.get('asset_id') for d in drafts if d.get('editorial_hold')}
        approved = [c for c in gallery if c['approval_current'] and c['asset_id'] not in held_ids]
        if not approved:
            schedule_blockers.append('Select at least one verified preview.')
        if creator_required and not creator_approval:
            schedule_blockers.append('Confirm the batch collaborators.')
        for clip in approved:
            draft = next((d for d in drafts if d.get('asset_id') == clip['asset_id']), None)
            if not draft or draft.get('copy_status') not in {'approved', 'edited'} or draft.get('editorial_hold') or not complete_post(draft).strip() or not str(draft.get('video_title') or '').strip():
                from caption_checkpoints import missing_copy_fields
                missing = missing_copy_fields(draft) if draft else ['copy draft']
                requirement = ', '.join(missing) or ('remove the scheduling hold' if draft.get('editorial_hold') else 'save and approve the copy')
                message = 'Complete ' + requirement + ' for ' + str(clip['title']) + '.'
                schedule_blockers.append(message)
                schedule_copy_blockers.append({'asset_id':clip['asset_id'], 'message':message})
        from clip_review_state import delivery_blockers
        approved_ids = {c['asset_id'] for c in approved}
        if any(b.split(': ',1)[0] in approved_ids for b in delivery_blockers(request_id,state)):
            schedule_blockers.append('Resolve the selected video edit or framing request.')
    return {
        "request_id": request_id,
        "review_read_only": dict(session).get('purpose','owner_review')=='technical_validation',
        "instagram_reel_policy": (state.get('instagram_reel_policy') or {}).get('mode', 'MANUAL'),
        "instagram_reel_policy_revision": __import__('caption_checkpoints').reel_policy_revision(state),
        "website_first": website,
        "candidates": candidates,
        "candidate_total": len(candidates),
        "candidate_reviewed": sum(bool(c['choice']) for c in candidates),
        "processing_status": (('Partial preview review — candidate processing remains unresolved' if gallery and len(gallery)<len(verified_clips) else
            'Finished-video review ready' if gallery else
            'Preparing rendered previews' if any(c['render_status']=='preview_pending' for c in verified_clips) else
            'No playable previews — candidate validation needs review') if state.get('preview_first_version')==1
            else processing_label(row['status'],state,candidates,gallery)),
        "processing_stage": state.get('stage') or row['status'],
        "preview_first": state.get('preview_first_version')==1,
        "preview_completion": __import__('clip_review_ui').preview_completion(verified_clips) if state.get('preview_first_version')==1 else None,
        "acceptance_demo": bool(state.get('acceptance_demo')),
        "batch_summary": batch,
        "candidate_evidence": candidate_evidence,
        "comparisons": __import__('clip_review_state').reviews(request_id),
        "clips": gallery,
        "preview_statuses": __import__('clip_review_ui').preview_status_items(verified_clips) if state.get('preview_first_version') == 1 else [],
        "schedule_blockers": schedule_blockers,
        "schedule_copy_blockers": schedule_copy_blockers,
        "preview_review_total": sum(bool(c["finished"]) for c in gallery),
        "preview_review_completed": sum(c['decision'].get('choice') in {'approve','reject','unused','request_adjustment'}
            and c.get('decision_verified',False) and (c['decision'].get('choice')!='approve' or c['approval_current']) for c in gallery if c['finished']),
        "creator_brand": creator_brand,
        "creator_required": creator_required,
        "creator_suggestions": creator_suggestions,
        "publishing_metadata_corrections": state.get("publishing_metadata_corrections") or [],
        "creator_approval": creator_approval,
        "title": title,
        "video_id": video_id,
        "source_url": str(parsed.get("source_value") or ""),
        "thumbnail_url": (
            f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg" if video_id else ""
        ),
        "items": items,
        "completed": completed,
        "regenerated": regenerated,
        "total": len(items),
        "expires_at": str(session["expires_at"]),
        "review_complete": bool(state.get("copy_review_completed_at")),
        "schedule_requested": bool(state.get("schedule_requested_at")),
        "scheduling_result": _scheduling_result(request_id,state) if state.get('schedule_requested_at') else None,
    }


def _card_html(item: dict[str, Any], token: str, *, include_preview: bool = True) -> str:
    index = int(item["index"])
    kind = item["asset_type"]
    number = item["candidate_number"]
    status = "Edited" if item["user_edited"] else (
        "Kept" if item["copy_status"] == "approved" else "Pending"
    )
    preview = (f'<video controls playsinline preload="metadata" style="width:100%;max-height:70vh" src="{html.escape(item["preview_url"],quote=True)}"></video>'
               if item.get('preview_url') else '<p role="status">Verified preview unavailable. Review its pending or held status above.</p>')
    if not include_preview:preview=''

    if kind == "9:16_SHORT":
        fields = f"""
          <details data-thumbnail-details><summary>Thumbnail selection</summary><p><button type="button" onclick="requestCover(this,'{html.escape(item['asset_id'],quote=True)}')">Generate title cover</button> <a href="/api/ripped-shorts/review/{token}/clip/{quote(item['asset_id'],safe='')}/cover" target="_blank" rel="noopener">View current cover when ready</a></p>
          <label><input type="checkbox" id="thumbnail-{index}" value="{html.escape(item['cover_receipt_id'],quote=True)}" data-title="{html.escape(item['video_title'],quote=True)}" {'checked' if item['thumbnail_receipt_id'] else ''} {'disabled' if not item['cover_ready'] else ''}> I reviewed this title cover; use it on supported destinations.</label>
          <p>Optional. Cover selection clears when its title or video changes. Save after selecting.</p></details>
          <label>YouTube Shorts title</label>
          <input id="title-{index}" maxlength="100" value="{html.escape(item["video_title"])}">
          <label>Complete caption, including hashtags — social media publishing</label>
          <textarea id="caption-{index}" rows="10">{html.escape(item["complete_post"])}</textarea>
          <label for="reel-mode-{index}">Instagram Reel</label>
          <select id="reel-mode-{index}" data-automatic-mode="{item.get('instagram_reel_automatic_mode','REGULAR')}">{('<option value="AUTO" '+('selected' if not item.get('instagram_reel_mode_override') else '')+'>Automatic — '+item.get('instagram_reel_automatic_mode','REGULAR').title()+'</option>') if item.get('instagram_reel_automatic') else ''}<option value="REGULAR" {'selected' if item.get('instagram_reel_mode','REGULAR')=='REGULAR' and (not item.get('instagram_reel_automatic') or item.get('instagram_reel_mode_override')) else ''}>Regular Reel</option><option value="TRIAL" {'selected' if item.get('instagram_reel_mode')=='TRIAL' and (not item.get('instagram_reel_automatic') or item.get('instagram_reel_mode_override')) else ''}>Trial Reel</option></select>
          <p>Trial is shown to non-followers first, subject to Instagram eligibility. Share it with followers manually in Instagram. Other platforms and collaborator selections stay unchanged.</p>
        """
    else:
        fields = f"""
          <label>Title</label>
          <input id="title-{index}" value="{html.escape(item["video_title"])}">
          <label>Complete description, including hashtags</label>
          <textarea id="description-{index}" rows="10">{html.escape(item["complete_post"])}</textarea>
        """

    missing_button = (f'<button class="secondary" onclick="regenAsset({index}, true)">Generate missing copy</button>'
                      if (item['asset_type']=='9:16_SHORT' and not item['video_title'].strip()) or (not item['user_edited'] and not item['complete_post'].strip()) else '')
    return f"""
      <article class="asset" id="asset-{index}" data-index="{index}" data-asset="{html.escape(item['asset_id'],quote=True)}" data-type="{html.escape(kind)}" data-copy-revision="{item['copy_revision']}">
        <div class="asset-head">
          <div>
            <span class="pill">{'9:16 Short' if kind == '9:16_SHORT' else '16:9 Highlight'}</span>
            <h2>{'Short' if kind == '9:16_SHORT' else 'Highlight'} {number}</h2>
          </div>
          <span class="status" id="status-{index}">{status}</span>
        </div>
        {preview}
        <label><input type="checkbox" id="playback-{index}" style="width:auto" /> I played this clip and confirmed audible audio</label>
        <div class="fields">{fields}</div>
        <label><input type="checkbox" id="favorite-{index}" style="width:auto" {'checked' if item.get('favorite') else ''} /> Favorite — suggest more related quality material</label>
        <label><input type="checkbox" id="hold-{index}" style="width:auto" {'checked' if item.get('editorial_hold') else ''} /> Hold this clip from scheduling</label>
        <label>Selection feedback (optional)</label>
        <textarea id="feedback-{index}" rows="2">{html.escape(item.get('selection_feedback',''))}</textarea>
        <div class="actions">
          {missing_button}
          <button class="secondary" onclick="keepAsset({index})">Keep</button>
          <button class="secondary" onclick="regenAsset({index})">Regenerate</button>
          <button class="primary" onclick="saveAsset({index})">Save</button>
        </div>
        <div class="saved" id="saved-{index}"></div>
      </article>
    """


def _page(payload: dict[str, Any], token: str) -> str:
    from creator_review_ui import section, SCRIPT
    creator_section = section()
    creator_script = SCRIPT
    playable={c["asset_id"] for c in payload.get("clips",[]) if c.get("finished")}
    cards = "".join(_card_html(item, token, include_preview=item["asset_id"] not in playable) for item in payload["items"])
    # Technical failures/provenance stay in durable evidence, not the copy editor.
    expires = html.escape(payload["expires_at"][:10])
    thumb = (
        f'<img class="source-thumb" src="{html.escape(payload["thumbnail_url"])}" '
        'alt="YouTube thumbnail">'
        if payload["thumbnail_url"]
        else ""
    )
    state_json = json.dumps(payload).replace("</", "<\\/")
    token_json = json.dumps(token)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Copy Review</title>
<style>
:root {{ font-family: -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; color:#eef4f8; background:#07131d; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:#07131d; }}
main {{ max-width:760px; margin:0 auto; padding:16px 14px 110px; }}
.source {{ background:#102431; border:1px solid #23404f; border-radius:18px; overflow:hidden; margin-bottom:18px; }}
.source-thumb {{ width:100%; display:block; aspect-ratio:16/9; object-fit:cover; }}
.source-copy {{ padding:16px; }}
h1 {{ font-size:1.25rem; margin:0 0 8px; }}
.meta {{ color:#a9c0cc; font-size:.92rem; }}
.progress {{ position:sticky; top:0; z-index:10; background:rgba(7,19,29,.96); backdrop-filter:blur(10px); padding:10px 0; }}
.progressbar {{ height:8px; background:#1c3442; border-radius:999px; overflow:hidden; }}
.progressbar > div {{ height:100%; background:#5ee0b7; width:0%; transition:width .2s; }}
.progress-text {{ margin-top:7px; font-size:.9rem; color:#c5d6df; }}
.asset {{ background:#102431; border:1px solid #23404f; border-radius:18px; padding:14px; margin:14px 0; }}
.asset-head {{ display:flex; align-items:flex-start; justify-content:space-between; gap:12px; }}
.asset h2 {{ margin:5px 0 10px; font-size:1.1rem; }}
.pill,.status {{ display:inline-block; border-radius:999px; padding:5px 9px; font-size:.78rem; background:#173543; color:#cfe6ef; }}
.status {{ background:#263b31; color:#b9ebcd; }}
.preview {{ width:100%; aspect-ratio:16/9; border:0; border-radius:12px; margin:8px 0 14px; background:#000; }}
.watch {{ display:block; padding:12px; margin:8px 0 14px; border-radius:12px; background:#173543; color:#d8f2ff; text-decoration:none; text-align:center; }}
label {{ display:block; margin:12px 0 6px; color:#bed0da; font-size:.86rem; font-weight:600; }}
textarea,input {{ width:100%; background:#081923; color:#fff; border:1px solid #315163; border-radius:12px; padding:12px; font:inherit; }}
textarea {{ resize:vertical; min-height:72px; }}
.actions {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; margin-top:12px; }}
button {{ border:0; border-radius:12px; padding:12px 8px; font-weight:700; font-size:.95rem; }}
.primary {{ background:#5ee0b7; color:#052016; }}
.secondary {{ background:#1a3442; color:#e5f5fb; }}
.saved {{ min-height:20px; padding-top:8px; color:#aee8cf; font-size:.85rem; }}
.finish {{ position:fixed; left:0; right:0; bottom:0; background:rgba(7,19,29,.97); border-top:1px solid #24414f; padding:10px 14px calc(10px + env(safe-area-inset-bottom)); }}
.finish-inner {{ max-width:760px; margin:0 auto; display:grid; grid-template-columns:1fr; }}
.finish button {{ width:100%; background:#5ee0b7; color:#052016; font-size:1rem; }}
.notice {{ color:#a9c0cc; font-size:.82rem; margin-top:8px; text-align:center; }}
@media (max-width:480px) {{ .actions {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<main>
  {'<p role="status">ISOLATED ACCEPTANCE DEMO — decisions here do not change the production TDOG request.</p>' if payload.get('acceptance_demo') else ''}
  <section class="source">
    <div class="source-copy">
      <div class="meta">Source video</div>
      <h1>{html.escape(payload["title"])}</h1>
      <div class="meta">Review available until {expires}.</div>
    </div>
  </section>

  <details id="batch-publishing" open><summary>Collaborators — whole batch</summary>{creator_section}</details>
  <details id="reel-project-settings"><summary>Instagram Reel choices — this project</summary>
    <label for="reel-project-policy">Default choices for unreviewed Shorts</label>
    <select id="reel-project-policy"><option value="MANUAL" {'selected' if payload.get('instagram_reel_policy') not in ('ALTERNATE','RANDOM') else ''}>Choose each Reel (Regular by default)</option><option value="ALTERNATE" {'selected' if payload.get('instagram_reel_policy')=='ALTERNATE' else ''}>Alternate Trial → Regular</option><option value="RANDOM" {'selected' if payload.get('instagram_reel_policy')=='RANDOM' else ''}>Randomize Trial / Regular</option></select>
    <p>Random choices are saved once for new Shorts. Saved choices and submitted clips stay unchanged. Each Short can override the project choice.</p>
    <button type="button" onclick="saveReelPolicy(this)" {'disabled' if payload.get('review_read_only') else ''}>Save project choices</button><p id="reel-policy-status" role="status"></p>
  </details>
  <div class="review-controls"><div class="progress">
    <div class="progressbar"><div id="bar"></div></div>
    <div class="progress-text" id="progressText"></div>
  </div>

  {__import__('mobile_review_ui').toolbar()}</div>
  <section id="finished-clips"><h2>Review clips</h2>{__import__('clip_review_ui').finished_cards(payload.get('clips', []), token, statuses=())}</section>
  <details id="editing-workflow" {'open' if payload.get('stage') in {'editorial','framing'} else ''}><summary>Compare proposed edits</summary>
  {__import__('clip_review_ui').sections(payload.get('comparisons', []), token)}
  </details>

  {__import__('clip_review_ui').candidate_cards(payload.get('candidates', []),token) if payload.get('website_first') and not payload.get('preview_first') else ''}
  <section id="final"><h2>Final rendered video and copy approval</h2><section id="assets">{cards}</section></section>
  <details id="site-report"><summary>Report a Problem</summary>
    <label>What went wrong with the website?<textarea maxlength="2000" id="site-message"></textarea></label>
    <button type="button" onclick="reportSite(this)" {'disabled' if payload.get('review_read_only') else ''}>Send website feedback</button>
    <p role="status"></p>
  </details>
</main>

<div class="finish">
  <div class="finish-inner">
    <button id="finishButton" {'disabled' if payload.get('schedule_blockers') else ''} onclick="finishReview()">Finish &amp; Schedule</button>
    <div class="notice" id="globalStatus">{html.escape(' '.join(payload.get('schedule_blockers') or [])) or 'Edits save directly to the durable copy record.'}</div>
  </div>
</div>

<script>
const TOKEN = {token_json};
const INITIAL = {state_json};
let state = INITIAL;
{creator_script}

async function reportSite(button){{
  const input=document.getElementById('site-message'),status=button.nextElementSibling;
  button.disabled=true;
  try{{
    const response=await fetch('/api/ripped-shorts/review/'+TOKEN+'/problem',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{message:input.value}})}});
    if(!response.ok)throw new Error('Check your message and session. Your text is preserved.');
    status.textContent='Website feedback saved.';input.value='';
  }}catch(error){{status.textContent=error.message;}}finally{{button.disabled=false;}}
}}
function pageScheduleBlockers(data) {{
  const copyBlocks=data.schedule_copy_blockers||[];
  const blockers=(data.schedule_blockers||[]).filter(b=>!copyBlocks.some(c=>c.message===b&&(data.items||[]).some(i=>i.asset_id===c.asset_id)));
  let eligible=0,held=0;
  for(const item of data.items||[]){{
    if(!(data.clips||[]).some(c=>c.asset_id===item.asset_id&&c.approval_current))continue;
    const index=item.index,card=document.getElementById('asset-'+index);
    if(card?document.getElementById('hold-'+index)?.checked:item.editorial_hold){{held++;continue;}}
    eligible++;
    const text=card?document.getElementById((item.asset_type==='9:16_SHORT'?'caption-':'description-')+index)?.value:item.complete_post;
    const title=card?document.getElementById('title-'+index)?.value:item.video_title;
    const label=item.asset_type==='9:16_SHORT'?'Short '+item.candidate_number:'Highlight '+item.candidate_number;
    if(!text?.trim())blockers.push('Enter the '+(item.asset_type==='9:16_SHORT'?'caption':'description')+' for '+label+'.');
    if(!title?.trim())blockers.push('Enter the video title for '+label+'.');
    if(item.thumbnail_conflict)blockers.push('The selected cover no longer matches '+label+'. Save without it or select the current cover.');
  }}
  if(held&&!eligible)blockers.push('All approved clips have a scheduling hold. Keep the holds or release one explicitly before scheduling.');
  return blockers;
}}
function updateProgress(data=state) {{
  if(data.schedule_requested){{
    const accepted=data.scheduling_result?.status==='scheduler_accepted';
    document.getElementById('finishButton').disabled=accepted;
    document.getElementById('finishButton').textContent=accepted?'Schedule Master acknowledged ✓':'Check scheduling status';
    document.getElementById('globalStatus').textContent=accepted?'Durable Schedule Master receipt confirmed. This does not claim publication.':'Final approval is saved. Check the existing scheduling receipt; your batch will not be resubmitted.';
  }}
  if(data.clips?.length||data.preview_first){{
    const total=data.preview_review_total||0,done=data.preview_review_completed||0;
    document.getElementById('progressText').textContent=`${{done}} of ${{total}} playable previews reviewed`;
    document.getElementById('bar').style.width=total?`${{Math.round(done/total*100)}}%`:'0%';
    if(!data.website_first&&!data.preview_first)return;
  }}
  if(data.website_first&&!data.preview_first){{
    const total=data.candidate_total||0,done=data.candidate_reviewed||0;
    if(!data.clips?.length){{
    document.getElementById('progressText').textContent=total?`${{done}}/${{total}} candidates reviewed`:'No playable previews yet.';
    document.getElementById('bar').style.width=total?`${{Math.round(done/total*100)}}%`:'0%';
    }}
    if(data.schedule_requested)return;
    document.getElementById('finishButton').disabled=(data.schedule_blockers||[]).length>0;
    document.getElementById('globalStatus').textContent=(data.schedule_blockers||[]).join(' ');
    return;
  }}
  if(data.preview_first){{
    const blockers=pageScheduleBlockers(data);
    if(!data.schedule_requested){{
      document.getElementById('finishButton').disabled=blockers.length>0;
      document.getElementById('globalStatus').textContent=blockers.join(' ')||'Selected finished videos are ready for your final scheduling approval.';
    }}
    return;
  }}
  const total = data.total || data.items.length || 0;
  const completed = data.completed || 0;
  const regenerated = data.regenerated || 0;
  document.getElementById('progressText').textContent =
    `${{completed}} of ${{total}} clips reviewed`;
  document.getElementById('bar').style.width =
    total ? `${{Math.round((completed/total)*100)}}%` : '0%';
}}
updateProgress();
{'setInterval(async()=>{if(document.hidden)return;try{await refreshReviewState();}catch(_){}},15000);' if payload.get('website_first') and (payload.get('preview_first') or payload.get('processing_stage') in {'accepted','source_resolution','selection','parallel_format_analysis','processing','retrying','awaiting_render_completion'}) else ''}

async function requestCover(button,asset) {{
  button.disabled=true;
  try {{
    const response=await fetch(`/api/ripped-shorts/review/${{TOKEN}}/clip/${{encodeURIComponent(asset)}}/cover`,{{method:'POST'}});
    const result=await response.json();if(!response.ok)throw new Error(result.detail||'HTTP '+response.status);
    button.textContent='Cover requested — view after processing';
  }}catch(error){{button.textContent='Cover not confirmed: '+error.message;}}
  finally{{button.disabled=false;}}
}}
async function saveReelPolicy(button) {{
  const status=document.getElementById('reel-policy-status');
  if(Array.from(document.querySelectorAll('.asset[data-index]')).some(card=>{{const saved=(state.items||[]).find(i=>i.index===Number(card.dataset.index));return saved&&!sameCopy(bodyFor(saved.index),saved);}})){{status.textContent='Save your clip edits before changing project choices.';return;}}
  button.disabled=true;
  try{{const response=await fetch(`/api/ripped-shorts/review/${{TOKEN}}/reel-policy`,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{mode:document.getElementById('reel-project-policy').value,revision:state.instagram_reel_policy_revision}})}});
    const result=await response.json();if(!response.ok)throw new Error(result.detail||'Project choices were not confirmed');
    await refreshReviewState();status.textContent='Project choices saved.';
  }}catch(error){{status.textContent=error.message+' Refresh to confirm saved project choices before retrying.';}}finally{{button.disabled=false;}}
}}
function bodyFor(index, action='save') {{
  const card = document.getElementById(`asset-${{index}}`);
  const type = card.dataset.type;
  const body = {{action,copy_revision:card.dataset.copyRevision,favorite:document.getElementById('favorite-'+index)?.checked===true,
    editorial_hold:document.getElementById('hold-'+index)?.checked===true,
    selection_feedback:document.getElementById('feedback-'+index)?.value||''}};
  if (type === '9:16_SHORT') {{
    body.video_title=document.getElementById(`title-${{index}}`).value;
    const reelMode=document.getElementById('reel-mode-'+index);
    body.instagram_reel_mode=reelMode?.value==='AUTO'?reelMode.dataset.automaticMode:(reelMode?.value||'REGULAR');
    if(reelMode?.querySelector('option[value="AUTO"]'))body.instagram_reel_mode_override=reelMode.value!=='AUTO';
    const cover=document.getElementById('thumbnail-'+index);
    if(cover)body.thumbnail_receipt_id=cover.checked&&cover.dataset.title===body.video_title?cover.value:'';
    body.complete_post = document.getElementById(`caption-${{index}}`).value;
  }} else {{
    body.video_title = document.getElementById(`title-${{index}}`).value;
    body.complete_post = document.getElementById(`description-${{index}}`).value;
  }}
  return body;
}}

const copySaves=new Map();
function draftKey(index) {{return 'ripped-copy:'+TOKEN+':'+document.getElementById('asset-'+index).dataset.asset;}}
function rememberDraft(index) {{try{{localStorage.setItem(draftKey(index),JSON.stringify(bodyFor(index)));}}catch(_){{}}}}
function clearDraft(index) {{try{{localStorage.removeItem(draftKey(index));}}catch(_){{}}}}
// Native horizontal requests omit the unsupported cover; an empty read field is the same absence.
function sameCopy(a,b) {{return (a.instagram_reel_mode||'REGULAR')===(b.instagram_reel_mode||'REGULAR')&&(!('instagram_reel_mode_override' in a)||a.instagram_reel_mode_override===(b.instagram_reel_mode_override===true))&&['complete_post','video_title','favorite','editorial_hold','selection_feedback','thumbnail_receipt_id'].every(k=>!(k in b)||a[k]===b[k]||(k==='thumbnail_receipt_id'&&a[k]===undefined&&b[k]===''));}}
async function reviewJson(response) {{
  const text=await response.text();let data;
  try{{data=JSON.parse(text);}}catch(_){{throw new Error('HTTP '+response.status+': save response was not JSON; checking the saved copy.');}}
  if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:'HTTP '+response.status+': review request failed.');
  return data;
}}
function applyReviewState(data) {{
  for(const item of data.items||[]){{
    const card=document.getElementById('asset-'+item.index);if(!card)continue;
    const previous=(state.items||[]).find(i=>i.asset_id===item.asset_id);
    const dirty=previous&&!sameCopy(bodyFor(item.index),previous);
    if(!dirty){{
      // A status refresh may observe a save from another tab. Advance the
      // editor and its revision together, never a new revision with old text.
      const text=document.getElementById((item.asset_type==='9:16_SHORT'?'caption-':'description-')+item.index);
      if(text)text.value=item.complete_post||'';
      const title=document.getElementById('title-'+item.index);if(title)title.value=item.video_title||'';
      const mode=document.getElementById('reel-mode-'+item.index);if(mode){{
        let automatic=mode.querySelector('option[value="AUTO"]');
        if(item.instagram_reel_automatic){{
          if(!automatic){{automatic=document.createElement('option');automatic.value='AUTO';mode.prepend(automatic);}}
          mode.dataset.automaticMode=item.instagram_reel_automatic_mode;
          automatic.textContent='Automatic — '+item.instagram_reel_automatic_mode;
        }}else if(automatic)automatic.remove();
        mode.value=item.instagram_reel_automatic&&!item.instagram_reel_mode_override?'AUTO':(item.instagram_reel_mode||'REGULAR');
      }}
      const cover=document.getElementById('thumbnail-'+item.index);if(cover){{cover.value=item.cover_receipt_id||'';cover.dataset.title=item.video_title||'';cover.checked=!!item.thumbnail_receipt_id;cover.disabled=!item.cover_ready;}}
      const favorite=document.getElementById('favorite-'+item.index);if(favorite)favorite.checked=item.favorite===true;
      const hold=document.getElementById('hold-'+item.index);if(hold)hold.checked=item.editorial_hold===true;
      const feedback=document.getElementById('feedback-'+item.index);if(feedback)feedback.value=item.selection_feedback||'';
      card.dataset.copyRevision=item.copy_revision;
    }}else if(sameCopy(bodyFor(item.index),item))card.dataset.copyRevision=item.copy_revision;
    else if(card.dataset.copyRevision!==item.copy_revision){{
      rememberDraft(item.index);
      document.getElementById('saved-'+item.index).textContent='Saved copy changed elsewhere. Your unsaved text is retained; reconcile before saving.';
    }}
  }}
  // One authoritative state application also reconciles existing player cards.
  // Reuse the normal refresh cadence; no second poller or render admission.
  if(typeof refreshClipReview==='function')refreshClipReview(data);
  else{{state=data;updateProgress();}}
}}
async function refreshReviewState() {{
  const data=await reviewJson(await fetch('/api/ripped-shorts/review/'+TOKEN,{{cache:'no-store'}}));
  if(data.request_id!==INITIAL.request_id)throw new Error('Review request mismatch.');
  applyReviewState(data);if(typeof synchronizeReviewCards==='function')await synchronizeReviewCards(data);return data;
}}
async function performCopySave(index, action) {{
  const saved = document.getElementById(`saved-${{index}}`);
  const submitted=bodyFor(index,action);rememberDraft(index);
  saved.textContent = 'Saving…';
  try {{
    const response = await fetch(`/api/ripped-shorts/review/${{TOKEN}}/asset/${{index}}`, {{
      method:'POST',
      headers:{{'Content-Type':'application/json'}},
      body:JSON.stringify({{...submitted,playback_verified:document.getElementById('playback-'+index)?.checked===true}})
    }});
    const data = await reviewJson(response);
    if(data.review)applyReviewState(data.review);
    const acknowledged=(data.review?.items||[]).find(i=>i.index===index);
    if(acknowledged&&sameCopy(acknowledged,submitted))document.getElementById('asset-'+index).dataset.copyRevision=acknowledged.copy_revision;
    if(sameCopy(bodyFor(index),submitted))clearDraft(index);else rememberDraft(index);
    saved.textContent = `Saved ✓ ${{new Date().toLocaleTimeString([],{{hour:'numeric',minute:'2-digit'}})}}`;
    if(data.checkpoint_pending)saved.textContent+=' — learning sync pending; your edit is saved.';
    const item=(data.review?.items||[]).find(i=>i.index===index);
    document.getElementById(`status-${{index}}`).textContent = item?.copy_status==='pending'?'Saved draft — incomplete':action === 'keep' ? 'Kept' : 'Edited';
    return data;
  }} catch (error) {{
    // A failed response can follow a committed save. Read back once, never POST twice.
    try{{
      const data=await refreshReviewState();
      const current=(data.items||[]).find(i=>i.index===index);
      if(current&&['approved','edited'].includes(current.copy_status)&&sameCopy(current,submitted)){{
        document.getElementById('asset-'+index).dataset.copyRevision=current.copy_revision;
        if(sameCopy(bodyFor(index),submitted))clearDraft(index);else rememberDraft(index);
        saved.textContent='Saved ✓ — confirmed by server readback after an interrupted response.';
        return {{status:'saved_reconciled',review:data}};
      }}
    }}catch(_){{}}
    saved.textContent = `Save not confirmed — ${{error.message}} Your text is retained; check saved copy before retrying.`;
    throw error;
  }}
}}
function saveAsset(index, action='save') {{
  if(copySaves.has(index))return copySaves.get(index);
  const operation=performCopySave(index,action).finally(()=>copySaves.delete(index));
  copySaves.set(index,operation);return operation;
}}
function initializeCopyCards() {{document.querySelectorAll('.asset[data-index]').forEach(card=>{{
  if(card.dataset.copyInitialized)return;card.dataset.copyInitialized='1';
  const index=Number(card.dataset.index);
  card.addEventListener('input',()=>{{rememberDraft(index);updateProgress();}});
  let cached;try{{cached=JSON.parse(localStorage.getItem(draftKey(index))||'null');}}catch(_){{}}
  if(!cached)return;
  const restore=()=>{{
    document.getElementById((card.dataset.type==='9:16_SHORT'?'caption-':'description-')+index).value=cached.complete_post;
    if('video_title' in cached)document.getElementById('title-'+index).value=cached.video_title;
    const mode=document.getElementById('reel-mode-'+index);if(mode)mode.value=cached.instagram_reel_mode_override===false?'AUTO':(cached.instagram_reel_mode||'REGULAR');
    const cover=document.getElementById('thumbnail-'+index);if(cover&&'thumbnail_receipt_id' in cached)cover.checked=!!cached.thumbnail_receipt_id&&cover.value===cached.thumbnail_receipt_id;
    document.getElementById('favorite-'+index).checked=cached.favorite===true;
    document.getElementById('hold-'+index).checked=cached.editorial_hold===true;
    document.getElementById('feedback-'+index).value=cached.selection_feedback||'';
    document.getElementById('saved-'+index).textContent='Unsaved text restored. Review it before saving.';
  }};
  if(sameCopy(bodyFor(index),cached)){{clearDraft(index);return;}}
  if(cached.copy_revision===card.dataset.copyRevision){{restore();return;}}
  const button=document.createElement('button');button.type='button';button.textContent='Restore unsaved text';button.onclick=restore;
  const status=document.getElementById('saved-'+index);status.textContent='Newer saved copy exists. Your unsaved text is retained separately. ';status.append(button);
}});}}
initializeCopyCards();

async function keepAsset(index) {{
  await saveAsset(index, 'keep');
}}

async function regenAsset(index, missingOnly=false) {{
  const saved = document.getElementById(`saved-${{index}}`);
  const original=bodyFor(index),stored=(state.items||[]).find(i=>i.index===index);
  if(stored&&!sameCopy(original,stored)){{
    rememberDraft(index);saved.textContent='Your unsaved edits are retained. Save or reconcile them before generating copy.';return;
  }}
  saved.textContent = 'Regenerating…';
  try {{
    const response = await fetch(`/api/ripped-shorts/review/${{TOKEN}}/asset/${{index}}/regenerate?missing_only=${{missingOnly}}`, {{method:'POST'}});
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Regeneration failed');
    if(!sameCopy(bodyFor(index),original)){{
      rememberDraft(index);if(data.review)applyReviewState(data.review);
      saved.textContent='Generated copy is saved, but your newer unsaved text is retained in this editor. Review before saving.';return;
    }}
    if (data.asset_type === '9:16_SHORT') {{
      document.getElementById(`title-${{index}}`).value=data.video_title||'';
      document.getElementById(`caption-${{index}}`).value = data.complete_post || '';
    }} else {{
      document.getElementById(`title-${{index}}`).value = data.video_title || '';
      document.getElementById(`description-${{index}}`).value = data.complete_post || '';
    }}
    document.getElementById(`status-${{index}}`).textContent = 'Pending';
    saved.textContent = 'New draft generated — review and Save or Keep.';
    if(data.review)applyReviewState(data.review);
    clearDraft(index);
  }} catch(error) {{
    saved.textContent = `Regeneration failed — ${{error.message}}`;
  }}
}}

let finishing=false;
async function finishReview() {{
  if(finishing)return;
  finishing=true;
  const button = document.getElementById('finishButton');
  const globalStatus = document.getElementById('globalStatus');
  button.disabled = true;
  button.textContent = 'Saving edits…';
  try {{
    // Finish must use exactly what is currently written in the review fields,
    // even if the user did not tap Save on each individual card first.
    const cards = Array.from(document.querySelectorAll('.asset')).filter(card => card.hasAttribute('data-index')&&
      (!state.preview_first&&!state.website_first||(state.clips||[]).some(c=>c.asset_id===card.dataset.asset&&c.approval_current)));
    for (const card of state.schedule_requested?[]:cards) {{
      const index = Number(card.dataset.index);
      await saveAsset(index, 'save');
    }}
    button.textContent = 'Finishing…';
    let data;
    try{{data=await reviewJson(await fetch(`/api/ripped-shorts/review/${{TOKEN}}/finish`, {{method:'POST'}}));}}
    catch(error){{
      const current=await refreshReviewState();
      if(!current.schedule_requested)throw error;
      data=current.scheduling_result||{{status:'schedule_requested'}};
    }}
    button.textContent = data.status === 'scheduler_accepted' ? 'Schedule Master acknowledged ✓' : 'Scheduling requested';
    globalStatus.textContent = data.status === 'scheduler_accepted' ? 'Receipt confirmed. Check the actual delivery dates below.' : 'Your copy and scheduling request were saved. Scheduling is pending; no successful handoff is claimed.';
  }} catch(error) {{
    button.disabled = false;
    button.textContent = 'Finish & Schedule';
    globalStatus.textContent = `Could not finish: ${{error.message}}`;
  }} finally{{finishing=false;}}
}}
</script>
{__import__('studio_review_ui').SCRIPT}
{__import__('mobile_review_ui').SCRIPT}
</body>
</html>"""


@router.get("/review/{token}")
def copy_review_page(token: str, stage: str = 'final'):
    try:
        payload = _payload_for_session(token)
    except HTTPException as exc:
        if exc.status_code == 410:
            return Response(
                content=(
                    "<!doctype html><meta name='viewport' content='width=device-width'>"
                    "<body style='font-family:system-ui;padding:32px'>"
                    "<h1>This review link has expired.</h1>"
                    "<p>Your Drive videos and previously saved copy are still preserved.</p>"
                    "</body>"
                ),
                media_type="text/html",
                status_code=410,
            )
        raise
    payload['stage'] = stage
    return Response(content=_page(payload, token), media_type="text/html", headers={'Cache-Control':'private, no-store'})


@router.get("/api/ripped-shorts/review/{token}")
def review_data(token: str, asset_id: str | None = None):
    payload = _payload_for_session(token)
    if asset_id is None:
        return payload
    clip = next((c for c in payload['clips'] if c['asset_id']==asset_id),None)
    if not clip:
        raise HTTPException(status_code=404,detail='Clip not available in this review')
    item = next((i for i in payload['items'] if i['asset_id']==asset_id),None)
    return {'request_id':payload['request_id'],'asset_id':asset_id,
            'clip_html':__import__('clip_review_ui').finished_cards([clip],token).split('<script>')[0],
            'copy_html':_card_html(item,token,include_preview=not clip.get('finished')) if item else ''}


@router.post('/api/ripped-shorts/review/{token}/reel-policy')
async def save_reel_policy(token: str, request: Request):
    from caption_checkpoints import reel_policy_revision, assign_reel_modes
    session = _session(token)
    body = await request.json()
    if not isinstance(body, dict) or body.get('mode') not in ('MANUAL', 'ALTERNATE', 'RANDOM'):
        raise HTTPException(status_code=400, detail='Choose Manual, Alternate or Randomize project choices')
    request_id = str(session['request_id'])
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?', (request_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail='Project not found')
        state = json.loads(row['state_json'])
        if body.get('revision') != reel_policy_revision(state):
            raise HTTPException(status_code=409, detail='Project copy or choices changed; refresh before saving')
        policy = state.setdefault('instagram_reel_policy', {'version':1, 'assignments':{}, 'overrides':{}})
        if policy.get('version') != 1:
            raise HTTPException(status_code=409, detail='Project choices version is unsupported')
        policy.update(mode=body['mode'], saved_at=_iso(_now()))
        assign_reel_modes(state)
        db.execute('UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?',
                   (json.dumps(state), _iso(_now()), request_id))
    return {'status':'saved', 'revision':reel_policy_revision(state)}


# Range requests for seven cards must not rehash the same unchanged source.
from functools import lru_cache


@lru_cache(maxsize=32)
def _candidate_source_fingerprint(path, signature):
    import hashlib
    from pathlib import Path
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@router.get('/api/ripped-shorts/review/{token}/candidate/{asset_id}/source')
def candidate_source_media(token: str, asset_id: str, revision: str):
    """Authenticated source excerpt, never a finished export or a download job."""
    import math
    from pathlib import Path
    from audio_master_handoff import DATA_DIR
    from clip_review_state import candidate_items, website_first
    session = _session(token)
    rid = str(session['request_id'])
    state = json.loads(_request_row(rid)['state_json'])
    candidate = next((c for c in candidate_items(rid,state) if c['asset_id']==asset_id),None) if website_first(state) else None
    if not candidate or candidate['revision'] != revision:
        raise HTTPException(status_code=409,detail='Candidate changed or is unavailable; refresh the review')
    proof = state.get('source_validation') or {}
    if (proof.get('status')!='verified' or proof.get('request_id')!=rid
            or proof.get('source_id')!=(state.get('parsed') or {}).get('video_id')
            or not re.fullmatch(r'[0-9a-f]{64}',str(proof.get('source_sha256') or ''))
            or not (state.get('transcript_evidence') or {}).get('timed_segments')):
        raise HTTPException(status_code=409,detail='Verified source identity unavailable')
    try:
        start,end,duration = float(candidate['start']),float(candidate['end']),float(proof['duration'])
        assert all(math.isfinite(v) for v in (start,end,duration)) and 0<=start<end<=duration
        path = Path(state['video_path']).resolve()
        assert path.is_relative_to(Path(DATA_DIR).resolve()) and path.is_file()
        stat = path.stat()
        assert stat.st_size==int(proof['size'])>0
        signature = (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        assert _candidate_source_fingerprint(str(path),signature)==proof['source_sha256']
        current=path.stat()
        assert signature==(current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns,current.st_ctime_ns)
    except (AssertionError,KeyError,ValueError,TypeError,OSError):
        raise HTTPException(status_code=409,detail='Retained source unavailable or changed; no new download was started')
    return _preview_response({'local_path':str(path),'size':stat.st_size})


@router.post('/api/ripped-shorts/review/{token}/problem')
async def report_site_problem(token: str, request: Request):
    from production_intelligence import record, identity, database
    session = _session(token)
    body = await request.json()
    message = body.get('message') if isinstance(body,dict) else None
    if not isinstance(message,str) or not message.strip() or len(message)>2000:
        raise HTTPException(status_code=422,detail='Describe the website problem in up to 2000 characters')
    report = dict(request_id=session['request_id'],message=message.strip())
    evidence=identity(['portal_problem',report])
    with database() as db:
        record('portal_problem',evidence,report,db=db)
        alert=__import__('review_navigation').queue_incident(str(session['request_id']),
            'portal_review','OWNER_REPORTED',evidence,db=db)
    return {'saved':True,'alert_status':alert['alert_status']}


@router.post('/api/ripped-shorts/review/{token}/candidate/{asset_id}')
async def save_candidate_review(token: str, asset_id: str, request: Request):
    session=_session(token)
    try:
        return __import__('clip_review_state').save_candidate(str(session['request_id']),asset_id,await request.json())
    except ValueError as exc:
        raise HTTPException(status_code=409,detail=str(exc))


@router.post('/api/ripped-shorts/review/{token}/candidates/{lane}/confirm')
def confirm_candidate_review(token: str, lane: str, background_tasks: BackgroundTasks):
    session=_session(token);rid=str(session['request_id'])
    try:
        result=__import__('clip_review_state').confirm_candidates(rid,lane)
    except ValueError as exc:
        raise HTTPException(status_code=409,detail=str(exc))
    import telegram_intake as tg
    for item in result.pop('plan'):
        background_tasks.add_task(tg._submit_render,item['lane'],rid,item['index'],result['chat_id'])
    return {**result,'scheduling_started':False}


@router.post('/api/ripped-shorts/review/{token}/comparison/{revision}')
async def save_comparison(token: str, revision: str, request: Request):
    session = _session(token)
    body = await request.json()
    try:
        return __import__('clip_review_state').decide(str(session['request_id']), revision,
            body.get('choice'), body.get('feedback') or '', body.get('version', 0))
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get('/api/ripped-shorts/review/{token}/comparison/{revision}/media/{variant}')
def comparison_media(token: str, revision: str, variant: str):
    """Stream only a registered artifact belonging to this bearer review session."""
    session = _session(token)
    review = next((r for r in __import__('clip_review_state').reviews(str(session['request_id'])) if r['revision_id'] == revision), None)
    artifact = (review or {}).get('media', {}).get(variant)
    if not artifact:
        raise HTTPException(status_code=404, detail='Preview not found')
    return _preview_response(artifact)


def _preview_response(artifact):
    from pathlib import Path
    from fastapi.responses import FileResponse
    from audio_master_handoff import DATA_DIR
    root = Path(DATA_DIR).resolve()
    if artifact.get('local_path'):
        path = Path(artifact['local_path']).resolve()
        if not path.is_relative_to(root):
            raise HTTPException(status_code=403, detail='Preview outside retained storage')
    else:
        # Cache exact private artifact IDs, never arbitrary URLs. A failed download
        # leaves no usable partial file; successful verified files are reused.
        from audio_master_handoff import drive_metadata, download_drive
        file_id = artifact['drive_file_id']
        path = root / 'review-previews' / (file_id + '.mp4')
        with _PREVIEW_LOCK:
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix('.partial')
                try:
                    metadata = drive_metadata(file_id)
                    if metadata.get('mimeType') != 'video/mp4' or metadata.get('trashed') or int(metadata.get('size') or 0) <= 0:
                        raise ValueError('Not an available MP4 review artifact')
                    download_drive(file_id, partial, metadata)
                    if partial.stat().st_size != int(metadata['size']):
                        raise ValueError('Incomplete private preview')
                    partial.replace(path)
                except Exception:
                    partial.unlink(missing_ok=True)
                    raise HTTPException(status_code=503, detail='Private preview unavailable; saved decisions are preserved')
    if not path.is_file() or path.stat().st_size <= 0:
        raise HTTPException(status_code=404, detail='Retained preview missing')
    if artifact.get('size') and path.stat().st_size != int(artifact['size']):
        raise HTTPException(status_code=409, detail='Preview integrity check failed')
    if artifact.get('sha256'):
        import hashlib
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != artifact['sha256']:
                raise HTTPException(status_code=409, detail='Preview fingerprint changed')
        if artifact.get('vertical_playback'):
            from vertical_engine import review_stream
            path = review_stream(path, artifact['sha256'])
    return FileResponse(path, media_type='video/mp4', headers={'Cache-Control': 'private, no-store', 'Referrer-Policy': 'no-referrer'})


@router.get('/api/ripped-shorts/studio/{filename}')
def studio_static(filename: str):
    from pathlib import Path
    from fastapi.responses import FileResponse
    fonts={'font-sans.ttf':'NotoSansSC-Medium.ttf','font-serif.ttf':'NotoSerifSC-Black.ttf'}
    if filename in fonts:return FileResponse(Path(__file__).parent/'autoclip_components/upstream_studio/backend/assets/fonts'/fonts[filename],media_type='font/ttf',headers={'Cache-Control':'public, max-age=3600'})
    if filename not in {'studio.js','studio.css','engine.js','engine.css','THIRD_PARTY_LICENSES.txt'}:raise HTTPException(status_code=404,detail='Editor asset unavailable')
    path=Path(__file__).parent/'static'/'studio'/filename
    return FileResponse(path,media_type='text/javascript' if filename.endswith('.js') else 'text/css' if filename.endswith('.css') else 'text/plain',headers={'Cache-Control':'no-cache'})


@router.get('/api/ripped-shorts/review/{token}/clip/{asset_id}/editor')
def studio_data(token: str,asset_id: str):
    session=_session(token);rid=str(session['request_id']);state=json.loads(_request_row(rid)['state_json'])
    try:return __import__('studio_editor').data(rid,state,asset_id,token,readonly=session['purpose']=='technical_validation')
    except (ValueError,StopIteration) as exc:raise HTTPException(status_code=409,detail=str(exc) or 'Verified Short unavailable')


@router.post('/api/ripped-shorts/review/{token}/clip/{asset_id}/cover')
async def request_title_cover(token: str,asset_id: str,request: Request):
    session=_session(token)
    try:
        body=await request.json() if await request.body() else None
        result=__import__('vertical_covers').queue(str(session['request_id']),asset_id,body) if body else __import__('vertical_covers').queue(str(session['request_id']),asset_id)
    except ValueError as exc:raise HTTPException(status_code=409,detail=str(exc))
    return dict(status=result,scheduling_started=False)


@router.get('/api/ripped-shorts/review/{token}/clip/{asset_id}/cover')
def retained_title_cover(token: str,asset_id: str):
    session=_session(token);rid=str(session['request_id']);state=json.loads(_request_row(rid)['state_json'])
    cover=(state.get('vertical_covers') or {}).get(asset_id)
    from finished_clip_review import clips
    from production_intelligence import identity
    clip=next((c for c in clips(rid,state) if c['asset_id']==asset_id and c['finished']),None)
    draft=next((d for d in state.get('copy_drafts') or [] if d.get('asset_id')==asset_id),None)
    if not cover or not clip or not draft or cover.get('media_revision')!=clip['media_revision'] or cover.get('title_revision')!=identity(draft.get('video_title')):
        raise HTTPException(status_code=404,detail='Current title cover is not ready; saved video is unchanged')
    from pathlib import Path
    from audio_master_handoff import DATA_DIR,drive_metadata,download_drive
    from fastapi.responses import FileResponse
    import hashlib
    path=Path(DATA_DIR)/'review-covers'/(cover['sha256']+'.jpg')
    with _PREVIEW_LOCK:
        if not path.is_file():
            metadata=drive_metadata(cover['file_id'])
            if metadata.get('mimeType')!='image/jpeg' or metadata.get('trashed') or str(metadata.get('size'))!=str(cover['size']) or metadata.get('md5Checksum')!=cover['md5']:raise HTTPException(status_code=409,detail='Cover retention identity changed')
            path.parent.mkdir(parents=True,exist_ok=True);partial=path.with_suffix('.partial')
            try:
                download_drive(cover['file_id'],partial,metadata)
                if hashlib.file_digest(partial.open('rb'),'sha256').hexdigest()!=cover['sha256']:raise ValueError('Cover checksum mismatch')
                partial.replace(path)
            finally:partial.unlink(missing_ok=True)
        if hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=cover['sha256']:raise HTTPException(status_code=409,detail='Cover checksum mismatch')
    return FileResponse(path,media_type='image/jpeg',headers={'Cache-Control':'private, no-store','Referrer-Policy':'no-referrer'})


@router.post('/api/ripped-shorts/review/{token}/clip/{asset_id}/video-settings')
async def save_video_settings(token: str,asset_id: str,request: Request,background_tasks: BackgroundTasks):
    session=_session(token)
    try:
        result=__import__('vertical_edits').request(str(session['request_id']),asset_id,await request.json())
    except (ValueError,TypeError) as exc:
        raise HTTPException(status_code=409,detail=str(exc))
    if result['status']=='pending':
        import telegram_intake as tg
        background_tasks.add_task(tg.RENDER_EXECUTOR.submit,__import__('vertical_edits').run,str(session['request_id']),asset_id,result['id'])
    return dict(status='saved',video_edit=result,scheduling_started=False)


@router.post('/api/ripped-shorts/review/{token}/clip/{asset_id}')
async def save_clip_decision(token: str, asset_id: str, request: Request):
    session = _session(token)
    try:
        import hashlib
        proof=dict(source='owner_website',authentication='bearer_review_link',
            actor_basis='request_recipient_not_independent_identity',session_sha256=hashlib.sha256(token.encode()).hexdigest(),
            action='explicit_editorial_decision',received_at=_iso(_now()))
        result = __import__('finished_clip_review').save(str(session['request_id']), asset_id, await request.json(),authorization=proof)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    if result.get('copy_review_ready') and result['decision']['choice']=='approve':
        state=json.loads(_request_row(str(session['request_id']))['state_json'])
        for index,draft in enumerate(state.get('copy_drafts') or []):
            if draft.get('asset_id')==asset_id and draft.get('asset_type') in {'16:9_HIGHLIGHT','9:16_SHORT'}:
                try:
                    regenerate_review_asset(token,index,missing_only=True)
                except Exception:
                    # The editorial decision is already durable. Copy failure must
                    # never disguise it as a failed Approve or cause a repeated vote.
                    result['copy_generation_pending']=True
                    __import__('logging').getLogger(__name__).exception('Highlight copy preparation pending request=%s',session['request_id'])
    return result


@router.get('/api/ripped-shorts/review/{token}/clip/{asset_id}/media')
def finished_clip_media(token: str, asset_id: str):
    session = _session(token)
    row = _request_row(str(session['request_id']))
    items = __import__('finished_clip_review').clips(str(session['request_id']), json.loads(row['state_json']))
    item = next((c for c in items if c['asset_id'] == asset_id and c['finished']), None)
    match = _DRIVE_ID_RE.search(item['media_url']) if item else None
    if not match:
        raise HTTPException(status_code=409, detail='Verified finished media unavailable; diagnostic comparisons are not final exports')
    artifact={'drive_file_id':match.group(1)}
    if item.get('preview'):
        from production_intelligence import database
        from render_recovery import _get
        with database() as db:
            receipt=_get(db,item.get('media_receipt_id'),'retained_media')
        if not receipt or receipt['remote']['clip_id']!=match.group(1):
            raise HTTPException(status_code=409,detail='Exact preview retention receipt unavailable')
        artifact.update(size=receipt['expected']['bytes'],sha256=receipt['expected']['output_sha256'])
        if item.get('format')=='9:16':
            artifact['vertical_playback']=True
    return _preview_response(artifact)


@router.post("/api/ripped-shorts/review/{token}/asset/{index}")
async def save_review_asset(token: str, index: int, request: Request):
    from caption_checkpoints import editor_revision
    session = _session(token)
    request_id = str(session["request_id"])
    row = _request_row(request_id)
    state = json.loads(row["state_json"])
    drafts = list(state.get("copy_drafts") or [])
    if index < 0 or index >= len(drafts):
        raise HTTPException(status_code=404, detail="Review asset not found")

    body = await request.json()
    action = str(body.get("action") or "save").lower()
    draft = dict(drafts[index])
    if 'instagram_reel_mode' in body:
        if (body['instagram_reel_mode'] not in ('REGULAR', 'TRIAL')
                or draft.get('asset_type') != '9:16_SHORT'):
            raise HTTPException(status_code=400, detail='Choose Regular or Trial for an Instagram Reel')
        if body.get('copy_revision') != editor_revision(draft):
            raise HTTPException(status_code=409, detail='Saved publishing settings changed; reconcile before saving')
    if 'instagram_reel_mode_override' in body:
        if type(body['instagram_reel_mode_override']) is not bool or 'instagram_reel_mode' not in body:
            raise HTTPException(status_code=400, detail='Reel override must accompany a concrete Reel choice')
        if body['instagram_reel_mode_override'] is False:
            policy = state.get('instagram_reel_policy') or {}
            if (policy.get('mode') not in ('ALTERNATE', 'RANDOM') or draft['asset_id'] not in (policy.get('assignments') or {})
                    or body['instagram_reel_mode'] != __import__('caption_checkpoints').automatic_reel_mode(state, draft['asset_id'])):
                raise HTTPException(status_code=409, detail='Automatic Reel choice changed; refresh before saving')
    if 'thumbnail_receipt_id' in body and (not isinstance(body['thumbnail_receipt_id'],str) or body.get('copy_revision')!=editor_revision(draft)):
        raise HTTPException(status_code=409,detail='Cover selection changed; reload and reconcile your saved copy before saving.')
    if 'complete_post' in body:
        if not isinstance(body['complete_post'],str):
            raise HTTPException(status_code=400,detail='Complete post must be text')
        if body.get('copy_revision') != editor_revision(draft):
            raise HTTPException(status_code=409,detail='Saved copy changed; your unsaved text is retained. Refresh and reconcile before saving.')
    from batch_progress import copy_frozen
    if copy_frozen(state,str(draft.get('asset_id') or '')):
        if body.get('instagram_reel_mode', draft.get('instagram_reel_mode', 'REGULAR')) != draft.get('instagram_reel_mode', 'REGULAR'):
            raise HTTPException(status_code=409, detail='Submitted Instagram Reel mode is frozen')
        if 'thumbnail_receipt_id' in body and body['thumbnail_receipt_id']!=((draft.get('thumbnail') or {}).get('receipt_id','') if draft.get('thumbnail_enabled') else ''):
            raise HTTPException(status_code=409,detail='Submitted thumbnail approval is frozen')
        from caption_checkpoints import complete_post
        if 'complete_post' in body and body['complete_post'] != complete_post(draft):
            raise HTTPException(status_code=409,detail='Submitted copy is frozen')
        if any(k in body and body[k]!=draft.get(k, False if k!='selection_feedback' else '') for k in ('favorite','editorial_hold','selection_feedback')):
            raise HTTPException(status_code=409,detail='Submitted approvals and holds are frozen')
        if all(str(body.get(k) or '')==str(draft.get(k) or '') for k in ('social_caption','video_title','video_description','hashtags') if k in body):
            if body.get('playback_verified') is True:
                media_url=_media_for_state(state,request_id).get(str(draft.get('asset_id') or ''))
                if not media_url:
                    raise HTTPException(status_code=409,detail='Rendered media is unavailable')
                with connect() as db:
                    db.execute('BEGIN IMMEDIATE')
                    latest=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()
                    current=json.loads(latest['state_json'])
                    current.setdefault('website_playback_checks',{})[draft['asset_id']]={'verified':True,'media_url':media_url,'verified_by':str(row['user_id'] or 'web_review'),'verified_at':_iso(_now())}
                    db.execute('UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?',(json.dumps(current),_iso(_now()),request_id))
            return {'status':'already_submitted','asset_index':index,
                'completed':sum(d.get('copy_status') in {'approved','edited'} for d in drafts),
                'regenerated':sum(int(d.get('regeneration_count') or 0)>0 for d in drafts)}
        raise HTTPException(status_code=409,detail='Submitted copy is frozen')
    asset_type = str(draft.get("asset_type") or "")
    previous_title=str(draft.get('video_title') or '')
    changed = False
    if 'instagram_reel_mode' in body:
        changed = body['instagram_reel_mode'] != draft.get('instagram_reel_mode', 'REGULAR')
        if body['instagram_reel_mode'] == 'TRIAL':draft['instagram_reel_mode'] = 'TRIAL'
        else:draft.pop('instagram_reel_mode', None)

    if 'complete_post' in body:
        import re
        field='social_caption' if asset_type=='9:16_SHORT' else 'video_description'
        body[field]=body['complete_post']
        body['hashtags']=' '.join(dict.fromkeys(re.findall(r'(?<!\w)#\w+',body['complete_post'],re.UNICODE)))
        draft.update(post_editor_version=1,post_text=body['complete_post'])

    if asset_type == "9:16_SHORT":
        for key in ("social_caption", "video_title", "hashtags"):
            if key=="video_title" and key in body and len(str(body[key]))>100:raise HTTPException(status_code=409,detail="YouTube Shorts title must contain at most 100 characters. Your entered text is preserved.")
            if key in body:
                value = str(body.get(key) or "")
                if value != str(draft.get(key) or ""):
                    changed = True
                draft[key] = value
    else:
        for key in ("video_title", "video_description", "hashtags"):
            if key in body:
                value = str(body.get(key) or "")
                if value != str(draft.get(key) or ""):
                    changed = True
                draft[key] = value

    if 'thumbnail_receipt_id' in body:
        try:thumbnail=__import__('vertical_covers').selected_cover(request_id,state,draft,body['thumbnail_receipt_id'])
        except ValueError as exc:raise HTTPException(status_code=409,detail=str(exc))
        draft['thumbnail_enabled']=bool(thumbnail)
        if thumbnail:draft['thumbnail']=thumbnail
    from caption_checkpoints import missing_copy_fields
    if missing_copy_fields(draft):
        draft['copy_status']='pending'  # Save incomplete text, never approve it.
        if changed:
            draft['user_edited']=True
    elif action == "keep":
        draft["copy_status"] = "approved"
    else:
        draft["copy_status"] = "edited" if changed or draft.get("user_edited") else "approved"
        if changed:
            draft["user_edited"] = True
            draft["edited_fields"] = sorted(
                set(draft.get("edited_fields") or [])
                | {
                    key
                    for key in ("social_caption", "video_title", "video_description", "hashtags")
                    if key in body
                }
            )
    for key in ('favorite','editorial_hold'):
        if key in body:
            if type(body[key]) is not bool:
                raise HTTPException(status_code=400,detail='Feedback flags must be boolean')
            draft[key]=body[key]
    if 'selection_feedback' in body:
        draft['selection_feedback']=str(body['selection_feedback'] or '')[:2000]
    draft["web_review_saved_at"] = _iso(_now())
    drafts[index] = draft
    state["copy_drafts"] = drafts
    state["copy_review_index"] = index
    if body.get('playback_verified') is True:
        media_url=_media_for_state(state,request_id).get(str(draft.get('asset_id') or ''))
        if not media_url:
            raise HTTPException(status_code=409,detail='This clip does not have rendered media yet')
        state.setdefault('website_playback_checks',{})[draft['asset_id']]={'verified':True,'media_url':media_url,'verified_by':str(row['user_id'] or 'web_review'),'verified_at':_iso(_now())}

    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        latest=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()
        current=json.loads(latest['state_json'])
        latest_drafts=list(current.get('copy_drafts') or [])
        matching=next((i for i,d in enumerate(latest_drafts) if d.get('asset_id')==draft.get('asset_id')),None)
        if matching is None or copy_frozen(current,str(draft.get('asset_id') or '')):
            raise HTTPException(status_code=409,detail='Clip changed or was submitted while editing; refresh review')
        if ('complete_post' in body or 'thumbnail_receipt_id' in body or 'instagram_reel_mode' in body) and body['copy_revision'] != editor_revision(latest_drafts[matching]):
            raise HTTPException(status_code=409,detail='Saved copy changed while editing; your text is retained. Refresh before saving.')
        if body.get('instagram_reel_mode_override') is False and (current.get('instagram_reel_policy') or {}).get('mode') not in ('ALTERNATE', 'RANDOM'):
            raise HTTPException(status_code=409,detail='Project choices changed while saving; refresh before saving')
        if draft.get('thumbnail_enabled'):
            checked=__import__('vertical_covers').selected_cover(request_id,current,draft,draft['thumbnail']['receipt_id'],db=db)
            if checked!=draft['thumbnail']:raise HTTPException(status_code=409,detail='Cover receipt changed; refresh before saving')
        if 'thumbnail_receipt_id' in body and (body['thumbnail_receipt_id'] or draft.get('thumbnail')):
            import hashlib
            from production_intelligence import record,identity
            audit=dict(request_id=request_id,asset_id=draft['asset_id'],thumbnail=draft.get('thumbnail'),selected=draft.get('thumbnail_enabled'),source='owner_website',session_sha256=hashlib.sha256(token.encode()).hexdigest(),at=draft['web_review_saved_at'])
            record('thumbnail_selection','thumbnail-selection:'+identity(audit),audit,db=db)
        latest_drafts[matching]=draft
        if 'instagram_reel_mode' in body and (current.get('instagram_reel_policy') or {}).get('mode') in ('ALTERNATE', 'RANDOM'):
            overrides=current['instagram_reel_policy'].setdefault('overrides', {})
            if body.get('instagram_reel_mode_override') is False:
                if body['instagram_reel_mode'] != __import__('caption_checkpoints').automatic_reel_mode(current, draft['asset_id']):
                    raise HTTPException(status_code=409, detail='Automatic Reel choice changed while saving')
                overrides.pop(draft['asset_id'], None)
            else:
                overrides[draft['asset_id']]=body['instagram_reel_mode']
        current['copy_drafts']=latest_drafts
        current['copy_review_index']=matching
        if body.get('playback_verified') is True:
            current.setdefault('website_playback_checks',{})[draft['asset_id']]=state['website_playback_checks'][draft['asset_id']]
        state=current
        db.execute(
            "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
            (json.dumps(state), _iso(_now()), request_id),
        )

    import telegram_intake as tg
    from intelligence_workflow import observe
    try:
        observe(request_id,state)
    except Exception:
        __import__('logging').getLogger(__name__).exception('Review evidence projection pending')
    checkpoint_pending=False
    try:
        tg._checkpoint_copy_edit(request_id, state, draft, str(row["user_id"] or "web_review"))
    except Exception:
        checkpoint_pending=True
        __import__('logging').getLogger(__name__).exception('Copy saved locally; learning checkpoint pending request=%s',request_id)
    # No legacy Telegram callback menu after a website save: long request IDs
    # exceed Telegram's 64-byte limit AFTER the successful database commit.

    if asset_type=='9:16_SHORT' and str(draft.get('video_title') or '')!=previous_title:
        try:__import__('vertical_covers').queue(request_id,str(draft['asset_id']))
        except Exception:__import__('logging').getLogger(__name__).exception('Saved title preserved; cover request pending request=%s',request_id)
    payload = _payload_for_session(token)
    return {
        "status": "saved",
        "asset_index": index,
        "completed": payload["completed"],
        "regenerated": payload["regenerated"],
        "checkpoint_pending": checkpoint_pending,
        "review": payload,
    }


@router.post("/api/ripped-shorts/review/{token}/asset/{index}/regenerate")
def regenerate_review_asset(token: str, index: int, missing_only: bool = False):
    session = _session(token)
    request_id = str(session["request_id"])
    row = _request_row(request_id)
    state = json.loads(row["state_json"])
    drafts = list(state.get("copy_drafts") or [])
    from batch_progress import copy_frozen
    if 0 <= index < len(drafts) and copy_frozen(state,str(drafts[index].get('asset_id') or '')):
        raise HTTPException(status_code=409,detail='Submitted copy is frozen')
    if index < 0 or index >= len(drafts):
        raise HTTPException(status_code=404, detail="Review asset not found")

    import telegram_intake as tg

    old = drafts[index]
    from caption_checkpoints import editor_revision, missing_copy_fields
    short_title_only=bool(missing_only and old.get('asset_type')=='9:16_SHORT' and old.get('user_edited') and not str(old.get('video_title') or '').strip())
    if missing_only and ((old.get('user_edited') and not short_title_only) or not missing_copy_fields(old)):
        payload=_payload_for_session(token)
        return {**next(item for item in payload['items'] if item['index']==index), 'status':'preserved','review':payload}
    if old.get('user_edited') and not short_title_only:
        raise HTTPException(status_code=409,detail='Owner-edited copy is preserved. Edit it directly; automatic regeneration cannot replace it.')
    if not str(old.get('transcript') or '').strip():
        raise HTTPException(status_code=409,detail='Clip transcript is missing; copy generation is held. Your saved text is preserved.')
    def generate():
        return tg._generate_schedule_copy([old],str(state.get('show_id') or ''),tg._state_vid_title(state),
            str((state.get('parsed') or {}).get('source_value') or ''))[0]
    if missing_only:
        import production_intelligence as evidence
        # Existing immutable cache/lease, bound to this clip, transcript, brand,
        # media and prompt version. No full-episode analysis or new cache system.
        clip=next(c for c in __import__('finished_clip_review').clips(request_id,state) if c['asset_id']==old['asset_id'])
        version='review-copy:short-title-v2:' if old.get('asset_type')=='9:16_SHORT' else 'review-copy:v1:'
        key=version+evidence.identity(request_id,old['asset_id'],clip['media_revision'],
            old['transcript'],state.get('show_id'),__import__('os').getenv('OPENAI_METADATA_MODEL','gpt-5-mini'))
        fresh=evidence.cached_analysis(key,generate)
    else:
        fresh=generate()
    if short_title_only:fresh={**old,'video_title':fresh.get('video_title','')}
    if old.get('instagram_reel_mode') == 'TRIAL':fresh['instagram_reel_mode'] = 'TRIAL'
    else:fresh.pop('instagram_reel_mode', None)
    fresh["ai_social_caption"] = fresh.get("social_caption", "")
    if not short_title_only:
        fresh.pop('post_editor_version',None)
        fresh.pop('post_text',None)
    fresh["ai_video_title"] = fresh.get("video_title", "")
    fresh["ai_video_description"] = fresh.get("video_description", "")
    fresh["copy_status"] = "pending"
    fresh["user_edited"] = bool(old.get("user_edited")) if short_title_only else False
    fresh["regenerated_at"] = _iso(_now())
    fresh["regeneration_count"] = int(old.get("regeneration_count") or 0) + 1
    drafts[index] = fresh
    state["copy_drafts"] = drafts
    state["copy_review_index"] = index

    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        latest=json.loads(db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()['state_json'])
        current=list(latest.get('copy_drafts') or [])
        if index>=len(current) or editor_revision(current[index])!=editor_revision(old) or copy_frozen(latest,str(old.get('asset_id') or '')):
            raise HTTPException(status_code=409,detail='Saved copy changed during generation. Your edits are preserved; refresh before using generated copy.')
        current[index]=fresh
        latest['copy_drafts']=current
        state=latest
        db.execute(
            "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
            (json.dumps(state), _iso(_now()), request_id),
        )

    if fresh.get('asset_type')=='9:16_SHORT' and fresh.get('video_title'):
        try:__import__('vertical_covers').queue(request_id,str(fresh['asset_id']))
        except Exception:__import__('logging').getLogger(__name__).exception('Generated title preserved; cover request pending request=%s',request_id)
    payload = _payload_for_session(token)
    current = next(item for item in payload['items'] if item['index']==index)
    return {**current, "status": "regenerated", "regenerated": payload["regenerated"], "review":payload}


@router.post("/api/ripped-shorts/review/{token}/creators")
async def confirm_review_creators(token: str, request: Request):
    session = _session(token)
    row = _request_row(str(session["request_id"]))
    state = json.loads(row["state_json"])
    if (state.get("schedule_master") or {}).get("shorts_status") in {"sending", "accepted"}:
        raise HTTPException(status_code=409, detail="This batch is already submitted; its approval is preserved")
    body = await request.json()
    from creator_approval import confirm_batch, validate_source_choices, suggestions
    try:
        validate_source_choices(state.get('vid_title'), body.get('entries'), suggestions(str(state.get('show_id') or '').upper(),str(state.get('youtube_channel_id') or '')))
        approved = confirm_batch(str(session["request_id"]), str(state.get("show_id") or ""),
            str((state.get("parsed") or {}).get("video_id") or ""),
            str(state.get("youtube_channel_id") or ""), body.get("entries"),
            str(row["user_id"] or "web_review"), body.get("confirmed") is True)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    from workflow_test_status import journal
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        latest=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(str(session['request_id']),)).fetchone()
        current=json.loads(latest['state_json'])
        current['creator_approval']=approved
        journal(str(session['request_id']),current,approved)
        db.execute('UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?',
            (json.dumps(current),_iso(_now()),str(session['request_id'])))
        state=current
    if state.get("schedule_requested_at"):
        import telegram_intake as tg
        tg._notify_render_queue_complete(str(session["request_id"]), str(row["chat_id"]))
    return {"status":"approved", "creator_approval":approved}


def _reconcile_schedule_acceptance(request_id, state):
    """Read back an uncertain committed handoff; never repeat intake here."""
    if not state.get('schedule_requested_at'):
        return False
    from finished_clip_review import clips, blocked_assets
    from workflow_test_status import context, copy_revision, journal
    from creator_approval import approved_batch
    held = {d.get('asset_id') for d in state.get('copy_drafts') or [] if d.get('editorial_hold')}
    selected = {c['asset_id']: c for c in clips(request_id,state)
                if c['finished'] and c['approval_current'] and c['asset_id'] not in held
                and c['asset_id'] not in blocked_assets(request_id,state)}
    receipt = _scheduler_readback(request_id,state)
    if not receipt or not selected:
        return False
    identity = context(request_id,state)
    if any(receipt.get(k) != identity.get(k) for k in
           ('request_id','ripped_shorts_job_id','source_video_id','source_channel_id')):
        return False
    if str(receipt.get('brand_id') or '').upper()!=str(identity.get('brand_id') or '').upper():
        return False
    creators = approved_batch(request_id)
    drafts = [d for d in state.get('copy_drafts') or [] if d.get('asset_id') in selected]
    media = {a.get('asset_id'):a.get('media_url') for a in
             ((receipt.get('upstream_checkpoints') or {}).get('RENDERS_VERIFIED') or {}).get('evidence',{}).get('assets',[])}
    deliveries = receipt.get('delivery_manifest') or []
    if (set(receipt.get('asset_group_ids') or []) != set(selected)
            or receipt.get('approved_caption_revision') != copy_revision(drafts)
            or receipt.get('approved_collaborator_revision') != (creators or {}).get('approval_revision')
            or not receipt.get('scheduler_accepted_at') or not receipt.get('acknowledged_at')
            or any(media.get(asset) != clip['media_url'] for asset,clip in selected.items())
            or {d.get('asset_group_id') for d in deliveries} != set(selected)
            or {d.get('delivery_id') for d in deliveries} != set(receipt.get('delivery_ids') or [])
            or len(deliveries)!=len(set(receipt.get('delivery_ids') or []))
            or any(not str(d.get('delivery_id') or '').startswith(str(d.get('asset_group_id'))+':') for d in deliveries)):
        return False
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        current=json.loads(db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()['state_json'])
        if any(current.get(k)!=state.get(k) for k in ('copy_drafts','website_clip_reviews','candidate_reviews','topic_reviews','creator_approval','result','topic_result','schedule_requested_at','parsed','youtube_channel_id','schedule_master')):
            raise HTTPException(status_code=409,detail='Review changed during receipt reconciliation. Saved work is preserved; no handoff was repeated.')
        schedule=dict(current.get('schedule_master') or {})
        schedule.update(shorts_status='accepted',shorts_response=receipt,
                        shorts_completed_at=receipt['acknowledged_at'],
                        shorts_reconciled_at=_iso(_now()))
        current['schedule_master']=schedule  # Keep the original failure diagnostic.
        journal(request_id,current,creators)
        db.execute('UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?',
                   (json.dumps(current),_iso(_now()),request_id))
    return True


@router.post("/api/ripped-shorts/review/{token}/finish")
def finish_review(token: str):
    session = _session(token)
    request_id = str(session["request_id"])
    row = _request_row(request_id)
    state = json.loads(row["state_json"])
    if state.get('acceptance_demo'):
        raise HTTPException(status_code=409, detail='Isolated demo cannot schedule or publish')
    from finished_clip_review import clips, blocked_assets
    accepted = (state.get('schedule_master') or {}).get('shorts_response') or {}
    if (state.get('schedule_master') or {}).get('shorts_status') == 'accepted' and accepted.get('asset_group_ids'):
        return {'status':'scheduler_accepted','request_id':request_id,'receipt':accepted}
    if state.get('schedule_requested_at'):
        if _reconcile_schedule_acceptance(request_id,state):
            return _scheduling_result(request_id,json.loads(_request_row(request_id)['state_json']))
        return {**_scheduling_result(request_id,state),
                'message':'Final approval is saved. Existing Schedule Master acceptance is not yet confirmed; no handoff was repeated.'}
    held_ids = {d.get('asset_id') for d in state.get('copy_drafts') or [] if d.get('editorial_hold')}
    finished = [c for c in clips(request_id,state) if c['finished'] and c['approval_current'] and c['asset_id'] not in blocked_assets(request_id,state) and c['asset_id'] not in held_ids]
    if not finished:
        raise HTTPException(status_code=409, detail='No approved verified final renders are available. Your saved review choices are preserved; nothing was sent to Schedule Master.')
    eligible_ids = {c['asset_id'] for c in finished}
    blockers = [b for b in __import__('clip_review_state').delivery_blockers(request_id, state) if b.split(': ', 1)[0] in eligible_ids]
    if blockers:
        raise HTTPException(status_code=409, detail='Editorial/framing review or verified rendering required: ' + '; '.join(blockers))
    drafts = list(state.get("copy_drafts") or [])
    if not drafts:
        raise HTTPException(status_code=409, detail="No copy drafts are available")
    from creator_approval import approved_batch, validate_source_choices, suggestions
    if str(state.get("show_id") or "").upper() in {"TCB", "TDOG"}:
        approved=approved_batch(request_id)
        if not approved:
            raise HTTPException(status_code=409, detail="Confirm the featured creators once at the top of this page")
        try:
            validate_source_choices(state.get('vid_title'),approved.get('creators'),suggestions(str(state.get('show_id') or '').upper(),str(state.get('youtube_channel_id') or '')))
        except ValueError as exc:
            raise HTTPException(status_code=409,detail=str(exc)) from None

    from caption_checkpoints import missing_copy_fields
    for draft in drafts:
        if draft.get('asset_id') in eligible_ids and draft.get('thumbnail_enabled'):
            try:
                if __import__('vertical_covers').selected_cover(request_id,state,draft,draft['thumbnail']['receipt_id'])!=draft['thumbnail']:raise ValueError('Cover selection changed')
            except ValueError as exc:raise HTTPException(status_code=409,detail=str(exc))
        if draft.get('asset_id') in eligible_ids and missing_copy_fields(draft):
            raise HTTPException(status_code=409,detail='Enter the complete caption or description and required video title before scheduling: '+str(draft['asset_id'])+' — '+', '.join(missing_copy_fields(draft)))
        if draft.get('asset_id') in eligible_ids and (draft.get('copy_status') not in {'approved','edited'} or draft.get('editorial_hold')):
            raise HTTPException(status_code=409,detail='Finalize selected copy and resolve any scheduling hold for '+str(draft['asset_id']))
    if eligible_ids - {d.get('asset_id') for d in drafts}:
        raise HTTPException(status_code=409,detail='Missing copy drafts for selected videos: '+', '.join(sorted(eligible_ids-{d.get('asset_id') for d in drafts})))
    state.pop("awaiting_copy_input", None)
    state["copy_review_completed_at"] = _iso(_now())
    state["schedule_requested_at"] = _iso(_now())
    state["copy_review_source"] = "temporary_web_review"
    __import__('workflow_test_status').journal(request_id,state,approved_batch(request_id))

    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        current=json.loads(db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()['state_json'])
        # Freeze the exact reviewed snapshot, never overwrite a concurrent edit.
        for field in ('copy_drafts','website_clip_reviews','candidate_reviews','topic_reviews','creator_approval','result','topic_result'):
            if current.get(field)!=state.get(field):
                raise HTTPException(status_code=409,detail='Review changed while finishing. Your saved work is preserved; reload and review the latest copy before scheduling.')
        if current.get('schedule_requested_at'):
            return _scheduling_result(request_id,current)
        current.update({k:state[k] for k in ('copy_review_completed_at','schedule_requested_at','copy_review_source','workflow_test') if k in state})
        current.pop('awaiting_copy_input',None)
        state=current
        db.execute(
            "UPDATE telegram_requests SET status=?, state_json=?, updated_at=? WHERE request_id=?",
            ("awaiting_render_completion", json.dumps(state), _iso(_now()), request_id),
        )
    with _db() as db:
        db.execute(
            "UPDATE copy_review_sessions SET completed_at=? WHERE token=?",
            (_iso(_now()), token),
        )

    import telegram_intake as tg

    try:
        tg._log_copy_learning(request_id, state, drafts, str(row['user_id'] or 'web_review'))
        tg.send(str(row['chat_id']),'Copy approval saved. Schedule Master handoff is pending its durable receipt.')
    except Exception:
        __import__('logging').getLogger(__name__).exception('Final approval saved; notification/learning sync pending request=%s',request_id)
    try:
        tg._notify_render_queue_complete(request_id, str(row['chat_id']))
    except Exception:
        __import__('logging').getLogger(__name__).exception('Final approval saved; existing handoff reconciliation pending request=%s',request_id)
    return _scheduling_result(request_id,json.loads(_request_row(request_id)['state_json']))


@router.get('/api/ripped-shorts/review/{token}/test-status')
def workflow_status(token: str):
    # Existing bearer review token, checked without modifying last_opened_at or DB schema.
    import sqlite3
    import audio_master_handoff as storage
    from contextlib import closing
    from workflow_test_status import project
    with closing(sqlite3.connect(storage.DB_PATH.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        session=db.execute('SELECT * FROM copy_review_sessions WHERE token=?',(token,)).fetchone()
        if not session:
            raise HTTPException(status_code=404,detail='Review session not found')
        if datetime.fromisoformat(session['expires_at']) <= _now():
            raise HTTPException(status_code=410,detail='Review session expired')
        row=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(session['request_id'],)).fetchone()
        if not row:
            raise HTTPException(status_code=404,detail='Request not found')
        state=json.loads(row['state_json'])
    return _workflow_result(session['request_id'],state)


def _scheduler_readback(request_id, state):
    """Existing authenticated GET, shared with completion-based source cleanup."""
    scheduler=None
    target=(os.getenv('SCHEDULE_MASTER_INTERNAL_URL') or os.getenv('SCHEDULE_MASTER_URL') or '').strip().rstrip('/')
    secret=os.getenv('SCHEDULE_MASTER_SHARED_SECRET','').strip()
    if ((state.get('schedule_master') or {}).get('shorts_status')=='accepted' or state.get('schedule_requested_at')) and target and secret:
        import requests
        from urllib.parse import quote
        try:
            response=requests.get(target+'/schedule/test-runs/'+quote(request_id,safe=''),
                headers={'x-schedule-master-secret':secret},timeout=(3,8))
            response.raise_for_status()
            scheduler=response.json()
        except Exception:
            # Do not show stale permission/preflight success while downstream is unavailable.
            scheduler={**((state.get('schedule_master') or {}).get('shorts_response') or {}),
                'publishing_globally_paused':None,'delivery_validation':{'status':'BLOCKED','reason':'SCHEDULER_STATUS_UNAVAILABLE'}}
    return scheduler


def _workflow_result(request_id, state):
    from workflow_test_status import project
    result=project(request_id,state,state.get('creator_approval'),_scheduler_readback(request_id,state))
    if state.get('source_intelligence'):
        from production_intelligence import analysis_status
        result['source_analyses']=analysis_status(state['source_intelligence']['map_id'])
    # Existing hashed selector IDs are not map-prefixed. Expose their exact
    # request-linked hold/status evidence through this existing read-only view.
    import sqlite3
    from audio_master_handoff import DB_PATH
    from contextlib import closing
    result['discovery']={}
    with closing(sqlite3.connect(DB_PATH.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        for lane in ('short','highlight'):
            row=db.execute('SELECT payload FROM intelligence_records WHERE record_id=? AND kind=?',
                ('preview-discovery-checkpoint:'+request_id+':'+lane,'preview_discovery_checkpoint')).fetchone() if db.execute("SELECT 1 FROM sqlite_master WHERE name='intelligence_records'").fetchone() else None
            if row:
                saved=json.loads(row[0]);result['discovery'][lane]={k:saved.get(k) for k in ('cursor','discovery_pass','stop_reason','reconciliation')}
    return result


@router.get('/api/ripped-shorts/test-runs/{request_id}')
def workflow_status_by_request(request_id: str, x_schedule_master_secret: str = Header(default=''),
                               include_operations: bool = False, x_ripped_shorts_secret: str = Header(default=''), include_storage: bool = False, construction_asset: str = ''):
    """Available before a review session exists, using the existing service secret."""
    import secrets
    import sqlite3
    import audio_master_handoff as storage
    from contextlib import closing
    expected=os.getenv('SCHEDULE_MASTER_SHARED_SECRET','').strip()
    if not expected or not secrets.compare_digest(expected,x_schedule_master_secret):
        raise HTTPException(status_code=401,detail='Invalid workflow service secret')
    if include_operations or include_storage:
        operator=os.getenv('RIPPED_SHORTS_SHARED_SECRET','').strip()
        if not operator or not secrets.compare_digest(operator,x_ripped_shorts_secret):
            raise HTTPException(status_code=401,detail='Invalid operator service secret')
    with closing(sqlite3.connect(storage.DB_PATH.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        db.execute('BEGIN')
        row=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404,detail='Request not found')
        state=json.loads(row[0]);result=_workflow_result(request_id,state)
        if construction_asset and not include_operations:raise HTTPException(400,'Construction evidence requires the existing operator scope')
        if include_operations:
            from workflow_test_status import operational_snapshot
            try:result['operations']=operational_snapshot(db,request_id,state,construction_asset=construction_asset or None)
            except ValueError:raise HTTPException(400,'Choose one exact candidate from this request')
        if include_storage:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='intelligence_records'").fetchone():
                rows=db.execute("SELECT record_id,payload,digest FROM intelligence_records WHERE kind='storage_cleanup_inventory' ORDER BY updated_at DESC LIMIT 4").fetchall()
                from production_intelligence import identity
                result['storage']=[dict(record_id=r['record_id'],payload=json.loads(r['payload'])) for r in rows
                    if identity(json.loads(r['payload']))==r['digest']]
        return result




def _metadata_operator(schedule_secret,operator_secret):
    import secrets
    expected=os.getenv('SCHEDULE_MASTER_SHARED_SECRET','').strip()
    operator=os.getenv('RIPPED_SHORTS_SHARED_SECRET','').strip()
    if not expected or not secrets.compare_digest(expected,schedule_secret):
        raise HTTPException(401,'Invalid workflow service secret')
    if not operator or not secrets.compare_digest(operator,operator_secret):
        raise HTTPException(401,'Invalid operator service secret')


@router.get('/api/ripped-shorts/metadata-corrections/{request_id}')
def metadata_correction_preflight(request_id: str,x_schedule_master_secret: str=Header(default=''),
                                  x_ripped_shorts_secret: str=Header(default='')):
    _metadata_operator(x_schedule_master_secret,x_ripped_shorts_secret)
    import publishing_metadata as metadata
    row=_request_row(request_id);state=json.loads(row['state_json'])
    creators,assets=metadata.source_context(request_id,state)
    return metadata.preflight(request_id,state,creators,assets)


@router.post('/api/ripped-shorts/metadata-corrections/{request_id}')
async def record_metadata_correction(request_id: str,request: Request,
        x_schedule_master_secret: str=Header(default=''),x_ripped_shorts_secret: str=Header(default='')):
    """Record current delegated metadata only; never change media or old approvals."""
    _metadata_operator(x_schedule_master_secret,x_ripped_shorts_secret)
    import publishing_metadata as metadata
    body=await request.json()
    row=_request_row(request_id);state=json.loads(row['state_json'])
    creators,assets=metadata.source_context(request_id,state)
    baseline=metadata.original_revision(state)
    supplied=body.get('source_revision') if isinstance(body,dict) else None
    if not isinstance(supplied,str) or not re.fullmatch('[a-f0-9]{64}',supplied):
        raise HTTPException(422,'Bind the original accepted handoff revision')
    if baseline and supplied!=baseline:
        raise HTTPException(409,'Original handoff revision changed')
    # A legacy source may retain only a bare ACK. The consumer must independently
    # match this reference to its immutable original handoff, never infer history.
    try:
        prepared=metadata.prepare(request_id,state,creators,assets,baseline or supplied,body)
    except ValueError as exc:
        raise HTTPException(409,str(exc)) from None
    prepared['record'].setdefault('source_revision_origin','source_original_handoff' if baseline else 'consumer_original_handoff')
    prepared['signature']=metadata.sign(prepared['record'],os.getenv('SCHEDULE_MASTER_SHARED_SECRET','').strip())
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        latest=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()
        if not latest:raise HTTPException(404,'Request not found')
        current=json.loads(latest['state_json'])
        if creators is not None:
            old=db.execute('SELECT approval_json FROM batch_creator_approvals WHERE request_id=?',(request_id,)).fetchone()
            if not old or json.loads(old[0])!=creators:
                raise HTTPException(409,'Creator approval changed; reconcile before correction')
        history=current.get('publishing_metadata_corrections') or []
        existing=next((v for v in history if v['record']['operation_id']==prepared['record']['operation_id']),None)
        if existing:
            if existing['request_hash']!=prepared['request_hash']:raise HTTPException(409,'Metadata operation identity conflict')
            prepared=existing
        else:
            if metadata.state_revision(current)!=metadata.state_revision(state):
                raise HTTPException(409,'Source metadata changed; reconcile before correction')
            current['publishing_metadata_corrections']=[*history,prepared]
            db.execute('UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?',
                (json.dumps(current),_iso(_now()),request_id))
    # Directory registration has its own durable transaction. An interrupted
    # projection is explicit and cannot create an invitation or owner clip review.
    try:
        metadata.register_confirmed_creators(prepared['record'])
    except Exception:
        __import__('logging').getLogger(__name__).exception('Verified creator directory projection pending request=%s',request_id)
        return {**prepared,'directory_projection':'PENDING'}
    return prepared


# Same application/authentication; no independent AutoClip service.
from autoclip_routes import router as _autoclip_router
router.include_router(_autoclip_router)
