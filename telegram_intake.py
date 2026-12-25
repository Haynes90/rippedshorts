"""Telegram-triggered intake for reusable Drive sources and arbitrary YouTube videos."""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import threading
import uuid
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import requests
from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Request, Response

from audio_master_handoff import DB_PATH, SOURCE_DIR, connect, download_drive, drive_metadata, get_job
from source_ingestion import (
    _has_usable_audio,
    download_youtube_resilient,
    ingest_with_audio_master,
    restrict_to_boundary,
    reuse_from_drive,
    select_non_overlapping,
)
from google_drive import read_google_doc_text
from google_sheets import get_rows
from caption_checkpoints import caption_checkpoints
from telegram_quick_edits import is_quick_command
from clipmaster_review import (
    claims_update as clipmaster_claims_update,
    handle_update as handle_clipmaster_update,
    router as clipmaster_review_router,
)
from durable_jobs import durable_job
from render_recovery import guarded_render, current_index, current_asset_id
from workflow_reliability import (
    classify_error,
    latest_incomplete,
    readiness_snapshot,
    upsert_job,
)

router = APIRouter()
router.include_router(clipmaster_review_router)

YOUTUBE_RE = re.compile(
    r"https?://(?:(?:www\.|m\.)?youtube\.com/"
    r"(?:watch\?[^\s]*v=|shorts/|live/|embed/)|youtu\.be/)"
    r"([A-Za-z0-9_-]{6,20})",
    re.I,
)
DRIVE_RE = re.compile(r"https?://drive\.google\.com/(?:file/d/|open\?id=|uc\?(?:[^\s]*&)?id=)([A-Za-z0-9_-]+)", re.I)
_LOCK = threading.RLock()
logger = logging.getLogger("ripped-shorts.telegram")

_SHORT_FRAMEWORK_LIVE_DISABLED = False
_SHORT_FRAMEWORK_LIVE_DISABLED_REASON = ""
_SHORT_FRAMEWORK_LIVE_REFERENCE = ""
_SHORT_FRAMEWORK_LIVE_CACHE = ""
_SHORT_FRAMEWORK_LIVE_CACHE_AT: datetime | None = None
_SHORT_FRAMEWORK_LOCK = threading.RLock()
_TERMINAL_JOB_STAGES = {
    "superseded",
    "cancelled",
    "canceled",
    "complete",
    "completed",
    "published",
    "scheduled",
    "permanent_failure",
}
RIPPED_SHORTS_RENDER_WORKERS = max(
    1, min(2, int(os.getenv("RIPPED_SHORTS_RENDER_WORKERS", "1")))
)
RENDER_EXECUTOR = ThreadPoolExecutor(max_workers=RIPPED_SHORTS_RENDER_WORKERS)
STATUS_EXECUTOR = ThreadPoolExecutor(max_workers=1)
_STATUS_CARD_LAST: dict[str, float] = {}
_INTELLIGENCE_SYNC_PENDING = threading.Event()
RIPPED_LOG_SHEET_ID = (
    os.getenv("RIPPED_SHORTS_LOG_SHEET_ID")
    or os.getenv("PODCAST_SHEET_ID")
    or "14VruBxjaaE9DyPSdBidMeuPHew3nHUC5sRNGXtLCsis"
).strip()
RIPPED_LOG_SHEET_TAB = os.getenv("RIPPED_SHORTS_LOG_SHEET_TAB", "Ripped Shorts").strip()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


_SOURCE_RECOVERY_LOCK = threading.RLock()


def _ensure_render_source(request_id: str, state: dict[str, Any], *, retained_only=False, source_lease=None) -> Path:
    """Return a usable local source file, rehydrating durable media after redeploys."""
    from render_recovery import preview_source_binding
    source_binding=preview_source_binding(state)
    current_value = str(state.get("video_path") or "").strip()
    current = Path(current_value) if current_value else None
    if retained_only and current:
        from audio_master_handoff import DATA_DIR
        if not current.resolve().is_relative_to(Path(DATA_DIR).resolve()):raise ValueError('Source is not pipeline-managed; no file was changed')
    if current and current.is_file() and current.stat().st_size > 0:
        if _has_usable_audio(current):
            return current
        logger.warning(
            "RENDER_SOURCE_LOCAL_REJECT request_id=%s path=%s reason=no_audio_stream",
            request_id,
            current,
        )
        if retained_only:raise ValueError('Retained source audio is invalid; no file was changed')
        current.unlink(missing_ok=True)
        current = None

    parsed = state.get("parsed") or {}
    video_id = str(parsed.get("video_id") or "").strip()
    source_url = str(parsed.get("source_value") or "").strip()
    if not video_id:
        raise RuntimeError(
            "Render source is missing after restart and this job has no YouTube video ID "
            "available for recovery."
        )

    recovery_dir = SOURCE_DIR / video_id
    recovery_dir.mkdir(parents=True, exist_ok=True)

    with _SOURCE_RECOVERY_LOCK:
        # Another render may have already recovered the same source while this one waited.
        with _LOCK, _telegram_db() as db:
            latest = db.execute(
                "SELECT state_json FROM telegram_requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
        if latest:
            latest_state = json.loads(latest["state_json"])
            latest_value = str(latest_state.get("video_path") or "").strip()
            latest_path = Path(latest_value) if latest_value else None
            if retained_only and latest_path:
                from audio_master_handoff import DATA_DIR
                if not latest_path.resolve().is_relative_to(Path(DATA_DIR).resolve()):raise ValueError('Latest source is not pipeline-managed; no file was changed')
            if latest_path and latest_path.is_file() and latest_path.stat().st_size > 0:
                if _has_usable_audio(latest_path):
                    state["video_path"] = str(latest_path)
                    return latest_path
                logger.warning(
                    "RENDER_SOURCE_LATEST_REJECT request_id=%s path=%s reason=no_audio_stream",
                    request_id,
                    latest_path,
                )
                if retained_only:raise ValueError('Latest retained audio is invalid; no file was changed')
                latest_path.unlink(missing_ok=True)

        logger.warning(
            "RENDER_SOURCE_MISSING request_id=%s video_id=%s old_path=%s; "
            "rehydrating from Drive/cache",
            request_id,
            video_id,
            current_value,
        )
        recovered = reuse_from_drive(video_id, recovery_dir)
        recovered_path = recovered.get("video_path")
        if recovered_path:
            path = Path(recovered_path)
        else:
            if retained_only:raise ValueError('Verified retained footage is unavailable; no source acquisition started')
            youtube_url = (
                source_url
                if source_url.startswith("http")
                else f"https://www.youtube.com/watch?v={video_id}"
            )
            logger.warning(
                "RENDER_SOURCE_DRIVE_MISS request_id=%s video_id=%s; "
                "falling back to resilient YouTube acquisition",
                request_id,
                video_id,
            )
            path = download_youtube_resilient(video_id, youtube_url, recovery_dir)

        if retained_only:
            from audio_master_handoff import DATA_DIR
            if not path.resolve().is_relative_to(Path(DATA_DIR).resolve()):raise ValueError('Recovered source is not pipeline-managed; no file was changed')
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(
                f"Recovered render source is unusable for video_id={video_id}: {path}"
            )
        if not _has_usable_audio(path):
            if retained_only:raise ValueError('Recovered retained audio is invalid; no file was changed')
            path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Recovered render source has no audio stream for video_id={video_id}"
            )

        state["video_path"] = str(path)
        state["source_rehydrated_at"] = now()
        with _LOCK, _telegram_db() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()
            if not row:raise ValueError('Source request is unavailable')
            latest_state=json.loads(row['state_json'])
            if preview_source_binding(latest_state)!=source_binding:raise ValueError('Source binding changed during restoration; reconcile before continuing')
            if source_lease:
                from durable_jobs import renew_owned
                if not renew_owned(db,request_id,source_lease['action'],source_lease['owner'],1800):raise ValueError('Source preparation ownership expired')
            if retained_only:
                from boundary_specification import _hash_file
                proof=latest_state.get('source_validation') or {}
                if path.stat().st_size!=proof.get('size') or _hash_file(path)!=proof.get('source_sha256'):raise ValueError('Retained footage identity differs; no transcript or media authority changed')
            # Never replace concurrent captions, decisions, drafts or revision work
            # with the stale state that initiated a potentially slow restoration.
            latest_state.update(video_path=str(path),source_rehydrated_at=state['source_rehydrated_at'])
            db.execute(
                "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
                (json.dumps(latest_state), now(), request_id),
            )
        logger.info(
            "RENDER_SOURCE_REHYDRATED request_id=%s video_id=%s path=%s bytes=%s",
            request_id,
            video_id,
            path,
            path.stat().st_size,
        )
        return path


def _active_request_for_video(video_id: str, preferred_request_id: str = "") -> tuple[str, sqlite3.Row | None]:
    """Return the current non-superseded owner for a YouTube video."""
    with _LOCK, _telegram_db() as db:
        rows = db.execute(
            "SELECT * FROM telegram_requests ORDER BY updated_at DESC"
        ).fetchall()
    preferred = None
    for row in rows:
        state = json.loads(row["state_json"])
        parsed = state.get("parsed") or {}
        if str(parsed.get("video_id") or "").strip() != video_id:
            continue
        status = str(row["status"] or "").lower()
        stage = str(state.get("stage") or status).lower()
        retired = (
            status in _TERMINAL_JOB_STAGES
            or stage in _TERMINAL_JOB_STAGES
            or bool(state.get("superseded_by_request_id"))
        )
        if row["request_id"] == preferred_request_id:
            preferred = row
            if not retired:
                return str(row["request_id"]), row
        if not retired:
            return str(row["request_id"]), row
    return preferred_request_id, preferred


def _submit_render(lane: str, request_id: str, index: int, chat_id: str, *, render_ticket=None):
    """Bind queued work to the current approved asset/revision before execution."""
    from render_recovery import prepare_queue, RenderReviewRequired
    try:
        ticket, reason = prepare_queue(request_id, lane, index)
    except RenderReviewRequired as exc:
        return {"status": "held_requires_review", "reason": str(exc)}
    if ticket is None:
        return {"status": reason}
    if render_ticket and any(ticket[k] != render_ticket[k] for k in ('asset_id','candidate_id','revision')):
        return {"status": "held_revision_changed"}
    renderer = _render_approved if lane == 'short' else _render_topic_approved
    RENDER_EXECUTOR.submit(renderer, request_id, index, chat_id, render_ticket=ticket)
    return {"status": "queued", "asset_id": ticket['asset_id'], "revision": ticket['revision']}


def _queue_missing_approved_renders(request_id: str, chat_id: str, *, asset_id=None, approved_revision=None) -> dict[str, Any]:
    """Retry only this request's selected unfinished assets, never video history."""
    from render_recovery import retry_plan, RenderReviewRequired
    if bool(asset_id) != bool(approved_revision):
        return {"status": "held_requires_review", "reason": "Asset and approved revision are required together"}
    try:
        planned, held = retry_plan(request_id, chat_id)
    except RenderReviewRequired as exc:
        send(chat_id, "⏸ Render retry held: " + str(exc) + ". Existing selections and media were preserved.")
        return {"status": "held_requires_review", "request_id": request_id, "reason": str(exc)}
    if asset_id:
        planned = [item for item in planned if item['asset_id'] == asset_id and item['revision'] == approved_revision]
    queued = [_submit_render(item['lane'], request_id, item['index'], chat_id, render_ticket=item) for item in planned]
    count = sum(item['status'] == 'queued' for item in queued)
    send(chat_id, f"♻️ Queued {count} eligible selected asset(s). Completed clips and validation holds were preserved.")
    return {"status": "missing_renders_queued" if count else "nothing_eligible", "request_id": request_id,
            "count": count, "assets": queued, "protected": held}




def _fresh_start_from_request(
    request_id: str,
    chat_id: str,
    user_id: str,
) -> dict[str, Any]:
    """Create a clean Telegram job while preserving Sheet-based learning."""
    with _LOCK, _telegram_db() as db:
        row = db.execute(
            "SELECT * FROM telegram_requests WHERE request_id=?",
            (request_id,),
        ).fetchone()
        if not row:
            return {"status": "not_found", "request_id": request_id}

        old_state = json.loads(row["state_json"])
        parsed = dict(old_state.get("parsed") or {})
        if not parsed:
            return {"status": "missing_source", "request_id": request_id}

        new_request_id = str(uuid.uuid4())
        stamp = now()
        fresh_state = {
            "stage": "accepted",
            "parsed": parsed,
            "show_id": old_state.get("show_id"),
            "force_rerip": True,
            "reuse_existing": False,
            "fresh_start": True,
            "approval_learning_preserved": True,
            "supersedes_request_id": request_id,
        }
        db.execute(
            "INSERT INTO telegram_requests VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                new_request_id,
                f"fresh-{uuid.uuid4()}",
                str(row["chat_id"]),
                str(user_id or row["user_id"] or ""),
                "accepted",
                str(row["mode"]),
                str(row["source_kind"]),
                str(row["source_value"]),
                json.dumps(fresh_state),
                stamp,
                stamp,
            ),
        )
        old_state["stage"] = "superseded"
        old_state["rebuild_in_progress"] = False
        old_state["superseded_by_request_id"] = new_request_id
        old_state["superseded_at"] = stamp
        db.execute(
            "UPDATE telegram_requests SET status=?, state_json=?, updated_at=? "
            "WHERE request_id=?",
            ("superseded", json.dumps(old_state), stamp, request_id),
        )

    _save(new_request_id, "accepted", fresh_state)
    send(
        chat_id,
        "🧼 Clean start created. The broken Telegram job has been retired, "
        "but your prior approvals and rejections remain in the Podcast sheet and "
        "will still teach the next clip selection.\n"
        f"Old Job ID: {request_id}\nNew Job ID: {new_request_id}",
    )
    threading.Thread(
        target=_process,
        args=(new_request_id,),
        daemon=True,
        name=f"fresh-start-{new_request_id[:8]}",
    ).start()
    return {
        "status": "fresh_start_accepted",
        "old_request_id": request_id,
        "request_id": new_request_id,
    }

def _render_progress_text(request_id: str) -> str:
    with _LOCK, _telegram_db() as db:
        row = db.execute(
            "SELECT state_json FROM telegram_requests WHERE request_id=?", (request_id,)
        ).fetchone()
    if not row:
        return "Render progress unavailable."
    state = json.loads(row["state_json"])
    reviews = dict(state.get("candidate_reviews") or {})
    statuses = [
        str(review.get("status") or "")
        for review in reviews.values()
        if str(review.get("status") or "")
        in {"queued", "rendering", "rendered", "render_failed"}
    ]
    total = len(statuses)
    rendered = sum(status == "rendered" for status in statuses)
    failed = sum(status == "render_failed" for status in statuses)
    rendering = sum(status == "rendering" for status in statuses)
    queued = sum(status == "queued" for status in statuses)
    processed = rendered + failed
    percent = round((processed / total) * 100) if total else 0
    return (
        f"Progress: {processed}/{total} processed ({percent}%)"
        f" | {rendering} rendering | {queued} queued"
        f" | {rendered} rendered | {failed} failed"
    )


def _notify_render_queue_complete(request_id: str, chat_id: str) -> None:
    """Wait for every approved 9:16 and 16:9 render before scheduling."""
    summary = None
    checkpoint_state = None
    checkpoint_status = None
    should_handoff = False
    with _LOCK, _telegram_db() as db:
        row = db.execute(
            "SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)
        ).fetchone()
        if not row:
            return
        state = json.loads(row["state_json"])
        short_reviews = dict(state.get("candidate_reviews") or {})
        topic_reviews = dict(state.get("topic_reviews") or {})
        tracked = {"queued", "rendering", "rendered", "render_failed"}
        statuses = {
            f"short:{index}": str(review.get("status") or "")
            for index, review in short_reviews.items()
            if str(review.get("status") or "") in tracked
        }
        statuses.update(
            {
                f"highlight:{index}": str(review.get("status") or "")
                for index, review in topic_reviews.items()
                if str(review.get("status") or "") in tracked
            }
        )
        active = sum(status in {"queued", "rendering"} for status in statuses.values())
        rendered = sum(status == "rendered" for status in statuses.values())
        failed = sum(status == "render_failed" for status in statuses.values())

        if active:
            if str(state.get("stage") or "") != "awaiting_render_completion":
                state["stage"] = "awaiting_render_completion"
                db.execute(
                    "UPDATE telegram_requests SET status=?, state_json=?, updated_at=? WHERE request_id=?",
                    (
                        "awaiting_render_completion",
                        json.dumps(state),
                        now(),
                        request_id,
                    ),
                )
                checkpoint_state = dict(state)
                checkpoint_status = "awaiting_render_completion"
        elif statuses or state.get("schedule_requested_at"):
            signature = json.dumps(statuses, sort_keys=True)
            state["render_queue_completion_signature"] = signature
            state["render_queue_completed_at"] = now()
            state["rendered_count"] = rendered
            state["render_failed_count"] = failed
            from batch_progress import shared_failure
            shared = shared_failure(state)
            if failed:
                state["stage"] = "batch_blocked" if shared else "awaiting_render_retry"
                checkpoint_status = state["stage"]
                should_handoff = bool(rendered and not shared and state.get("schedule_requested_at"))
            else:
                state["stage"] = "awaiting_review"
                checkpoint_status = "awaiting_review"
                should_handoff = bool(state.get("schedule_requested_at"))
            if state.get("render_queue_completion_signature_notified") != signature:
                state["render_queue_completion_signature_notified"] = signature
                summary = (rendered, failed)
            db.execute(
                "UPDATE telegram_requests SET status=?, state_json=?, updated_at=? WHERE request_id=?",
                (checkpoint_status, json.dumps(state), now(), request_id),
            )
            checkpoint_state = dict(state)

    # Keep Workflow Jobs aligned with the local render state. This was previously
    # omitted, leaving durable jobs stuck at human_review after render failures.
    if checkpoint_state is not None and checkpoint_status is not None:
        _save(request_id, checkpoint_status, checkpoint_state)

    if summary:
        _website_navigation(request_id)

    if should_handoff:
        RENDER_EXECUTOR.submit(
            _handoff_shorts_to_schedule_master, request_id, chat_id
        )



def _copy_review_assets(state: dict[str, Any], request_id: str) -> list[dict[str, Any]]:
    """Build metadata-only records for every approved render, including active ones."""
    assets = []
    reviews = dict(state.get("candidate_reviews") or {})
    clips = (state.get("result") or {}).get("segments", [])
    for index, clip in enumerate(clips):
        status = str((reviews.get(str(index)) or {}).get("status") or "")
        if status not in {"queued", "rendering", "rendered"}:
            continue
        number = int(clip.get("candidate_number") or index + 1)
        assets.append({
            "asset_id": f"{request_id}:short:{number}",
            "asset_type": "9:16_SHORT",
            "candidate_number": number,
            "transcript": str(clip.get("transcript") or ""),
            "title": "",
        })
    topic_reviews = dict(state.get("topic_reviews") or {})
    topics = (state.get("topic_result") or {}).get("segments", [])
    for index, segment in enumerate(topics):
        status = str((topic_reviews.get(str(index)) or {}).get("status") or "")
        if status not in {"queued", "rendering", "rendered"}:
            continue
        number = index + 1
        assets.append({
            "asset_id": f"{request_id}:highlight:{number}",
            "asset_type": "16:9_HIGHLIGHT",
            "candidate_number": number,
            "transcript": str(segment.get("transcript") or ""),
            "title": str(segment.get("title") or ""),
        })
    return assets


def _next_pending_copy_index(
    drafts: list[dict[str, Any]], current_index: int
) -> int:
    """Advance to the next copy draft that still needs a decision."""
    if not drafts:
        return 0
    pending = [
        index
        for index, draft in enumerate(drafts)
        if str(draft.get("copy_status") or "") not in {"approved", "edited"}
        and not bool(draft.get("user_edited"))
    ]
    after = [index for index in pending if index > current_index]
    if after:
        return after[0]
    before = [index for index in pending if index < current_index]
    if before:
        return before[0]
    return max(0, min(len(drafts) - 1, current_index))




def _refresh_copy_review(
    chat_id: str, request_id: str, *, index: int | None = None
) -> None:
    """Compatibility entry point: website navigation only; no Telegram review state."""
    _website_navigation(request_id)


def _resume_saved_copy_review(row) -> bool:
    """Restore human-owned copy work without restarting source processing."""
    state = json.loads(row["state_json"])
    if (
        str(row["status"] or "").lower() in _TERMINAL_JOB_STAGES
        or str(state.get("stage") or "").lower() in _TERMINAL_JOB_STAGES
        or state.get("superseded_by_request_id")
        or state.get("schedule_requested_at")
        or state.get("copy_review_completed_at")
        or not state.get("copy_drafts")
    ):
        return False
    # Refresh reads the durable cursor and edits in place (or replaces a lost
    # Telegram card). Never regenerate copy or clear awaiting_copy_input here.
    _refresh_copy_review(str(row["chat_id"]), str(row["request_id"]))
    return True


def _send_copy_review(
    chat_id: str, request_id: str, drafts: list[dict[str, Any]]
) -> None:
    """Compatibility entry point: website navigation only; no Telegram review state."""
    _website_navigation(request_id)


def _regenerate_copy_draft(request_id: str, index: int, chat_id: str) -> None:
    """Regenerate one draft without blocking Telegram's webhook response."""
    try:
        with _LOCK, _telegram_db() as db:
            row = db.execute(
                "SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)
            ).fetchone()
        if not row:
            return
        state = json.loads(row["state_json"])
        drafts = list(state.get("copy_drafts") or [])
        if index >= len(drafts):
            return
        fresh = _generate_schedule_copy(
            [drafts[index]],
            str(state.get("show_id") or ""),
            _state_vid_title(state),
            str((state.get("parsed") or {}).get("source_value") or ""),
        )[0]
        fresh["copy_status"] = "pending"
        fresh["regenerated_at"] = now()
        fresh["regeneration_count"] = int(drafts[index].get("regeneration_count") or 0) + 1
        drafts[index] = fresh
        state["copy_drafts"] = drafts
        with _LOCK, _telegram_db() as db:
            db.execute(
                "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
                (json.dumps(state), now(), request_id),
            )
        _refresh_copy_review(chat_id, request_id, index=index)
    except Exception:
        logger.exception("Could not regenerate copy request_id=%s index=%s", request_id, index)
        send(chat_id, f"❌ I couldn't regenerate draft {index + 1}. Your previous draft is still saved.")


def _copy_learning_row_values(
    request_id: str,
    state: dict[str, Any],
    draft: dict[str, Any],
    user_id: str,
) -> list[Any]:
    """Build the durable Caption Learning row for one reviewed copy asset."""
    edited = bool(draft.get("user_edited"))
    return [
        now(),
        request_id,
        str(draft.get("asset_id") or ""),
        str(state.get("show_id") or ""),
        str(draft.get("asset_type") or ""),
        _state_vid_title(state),
        str(draft.get("transcript") or ""),
        str(draft.get("ai_social_caption") or draft.get("social_caption") or ""),
        str(draft.get("social_caption") or ""),
        str(draft.get("ai_video_title") or draft.get("video_title") or ""),
        str(draft.get("video_title") or ""),
        str(draft.get("ai_video_description") or draft.get("video_description") or ""),
        str(draft.get("video_description") or ""),
        str(draft.get("hashtags") or ""),
        "EDITED" if edited else "ACCEPTED",
        user_id,
    ]


def _checkpoint_copy_edit(
    request_id: str,
    state: dict[str, Any],
    draft: dict[str, Any],
    user_id: str,
) -> None:
    """Upsert one copy edit immediately so Telegram review survives restarts."""
    try:
        from intelligence_workflow import observe
        observe(request_id,state)
    except Exception:
        logger.exception('Local copy learning evidence pending request_id=%s',request_id)
    import main

    _, _, sheets = main.get_google_services()
    asset_id = str(draft.get("asset_id") or "").strip()
    if not asset_id:
        raise RuntimeError("Edited copy draft is missing asset_id")

    result = sheets.spreadsheets().values().get(
        spreadsheetId=RIPPED_LOG_SHEET_ID,
        range="'Caption Learning'!A1:P5000",
    ).execute()
    values = result.get("values", [])
    target_row = None
    if values:
        header = [
            str(value or "").strip().lower().replace(" ", "_")
            for value in values[0]
        ]
        request_col = header.index("request_id") if "request_id" in header else 1
        asset_col = header.index("asset_id") if "asset_id" in header else 2
        for row_number, row in enumerate(values[1:], start=2):
            request_value = str(
                row[request_col] if request_col < len(row) else ""
            ).strip()
            asset_value = str(
                row[asset_col] if asset_col < len(row) else ""
            ).strip()
            if request_value == request_id and asset_value == asset_id:
                target_row = row_number

    row_values = _copy_learning_row_values(
        request_id,
        state,
        draft,
        user_id,
    )
    if target_row:
        sheets.spreadsheets().values().update(
            spreadsheetId=RIPPED_LOG_SHEET_ID,
            range=f"'Caption Learning'!A{target_row}:P{target_row}",
            valueInputOption="RAW",
            body={"values": [row_values]},
        ).execute()
    else:
        sheets.spreadsheets().values().append(
            spreadsheetId=RIPPED_LOG_SHEET_ID,
            range="'Caption Learning'!A:P",
            valueInputOption="RAW",
            insertDataOption="INSERT_ROWS",
            body={"values": [row_values]},
        ).execute()

    logger.info(
        "COPY_EDIT_CHECKPOINTED request_id=%s asset_id=%s",
        request_id,
        asset_id,
    )


def _caption_learning_checkpoint_map(request_id: str) -> dict[str, dict[str, str]]:
    """Read final reviewed copy from the durable sheet for Schedule Master handoff."""
    try:
        rows = get_rows(
            RIPPED_LOG_SHEET_ID,
            "Caption Learning",
        )
    except Exception:
        logger.exception(
            "Could not read Caption Learning checkpoints request_id=%s",
            request_id,
        )
        return {}

    return caption_checkpoints(rows, request_id)


def _log_copy_learning(
    request_id: str, state: dict[str, Any], drafts: list[dict[str, Any]], user_id: str
) -> None:
    """Persist AI-versus-final wording so later generations learn the user's style."""
    try:
        import main
        _, _, sheets = main.get_google_services()
        source_title = _state_vid_title(state)
        brand_id = str(state.get("show_id") or "")
        values = [
            _copy_learning_row_values(request_id, state, draft, user_id)
            for draft in drafts
        ]
        if values:
            sheets.spreadsheets().values().append(
                spreadsheetId=RIPPED_LOG_SHEET_ID,
                range="'Caption Learning'!A:P",
                valueInputOption="RAW",
                insertDataOption="INSERT_ROWS",
                body={"values": values},
            ).execute()
    except Exception:
        logger.exception("Could not record Caption Learning rows request_id=%s", request_id)


def _normalize_hashtags(value: Any) -> str:
    """Return clean space-separated hashtags from model strings or arrays."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        parts = [str(item or "").strip() for item in value]
        return " ".join(part for part in parts if part)
    if isinstance(value, dict):
        parts = [str(item or "").strip() for item in value.values()]
        return " ".join(part for part in parts if part)
    text = str(value).strip()
    if not text:
        return ""
    # Recover legacy/model output that arrived as a serialized list instead of text.
    if text[:1] in {"[", "("} and text[-1:] in {"]", ")"}:
        try:
            import ast
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple, set)):
                return " ".join(
                    str(item or "").strip()
                    for item in parsed
                    if str(item or "").strip()
                )
        except (ValueError, SyntaxError):
            pass
    return text


def _generate_schedule_copy(
    assets: list[dict[str, Any]],
    show_id: str,
    source_title: str,
    source_url: str = "",
) -> list[dict[str, Any]]:
    """Create ready-to-schedule social copy with mandatory source attribution."""
    brand = str(show_id or "TCB").strip().upper()
    source_title = str(source_title or "").strip()
    source_url = str(source_url or "").strip()

    guide_doc = (
        os.getenv("SOCIAL_COPY_GUIDE_DOC_ID")
        or "1UrndyfvrbZbYP2s7tqhBE5jV72oymboMyoSugnbV-Ug"
    ).strip()
    guide_text = ""
    guide_rules: dict[str, str] = {}
    try:
        guide_text = read_google_doc_text(guide_doc).strip()
        for line in guide_text.splitlines():
            key, separator, value = line.partition(":")
            normalized_key = key.strip().upper()
            if separator and normalized_key in {
                "ATTRIBUTION_FORMAT",
                "SOURCE_LINK_LABEL",
                "SOURCE_CHANNEL_LABEL",
                "TCB_CTA",
                "TCB_ABOUT",
                "TCB_WEBSITE",
                "TCB_INSTAGRAM",
                "TCB_YOUTUBE",
                "TCB_FACEBOOK",
                "TCB_TIKTOK",
                "TCB_EMAIL",
                "TCB_HASHTAGS",
                "TDOG_CTA",
                "TDOG_ABOUT",
                "TDOG_HOST_ANDRE",
                "TDOG_HOST_GRAY",
                "TDOG_HOST_TCB",
                "TDOG_SPONSOR_RETAIN",
                "TDOG_SPONSOR_SONIAS",
                "TDOG_SPONSOR_ANDRES",
                "TDOG_TELEGRAM",
                "TDOG_EMAIL",
                "TDOG_HASHTAGS",
                "AGAPE_CTA",
                "AGAPE_LEADERSHIP",
                "AGAPE_ABOUT",
                "AGAPE_WEDNESDAY",
                "AGAPE_YOUTUBE_URL",
                "AGAPE_FACEBOOK_URL",
                "AGAPE_PASTOR_URL",
                "AGAPE_HASHTAGS",
            }:
                guide_rules[normalized_key] = value.strip()
    except Exception:
        logger.exception("Could not load Social Copy & CTA Guide; using built-in defaults")

    source_show = ""
    source_channel_url = ""
    if source_url and YOUTUBE_RE.search(source_url):
        try:
            oembed = requests.get(
                "https://www.youtube.com/oembed",
                params={"url": source_url, "format": "json"},
                timeout=(5, 20),
            )
            oembed.raise_for_status()
            oembed_data = oembed.json()
            source_show = str(oembed_data.get("author_name") or "").strip()
            source_channel_url = str(oembed_data.get("author_url") or "").strip()
        except Exception:
            logger.warning("Could not resolve source YouTube channel for copy attribution")
    source_show = source_show or "the source channel"

    if brand in {"TDOG", "THE_DOG"}:
        brand_rule = (
            "The Dirt on Gardening: identify the useful gardening idea, reference "
            "the hosts/guest when the transcript supports it, tag known handles only, "
            "and invite viewers to watch or follow The Dirt on Gardening."
        )
    elif brand.startswith("AGAPE"):
        brand_rule = (
            "Agape: Christianity, motivation, and inspiration. Use an inviting CTA "
            "such as See us Sunday or Join us live online when appropriate."
        )
    else:
        brand_rule = (
            "The Chocolate Botanist: lead with the clip's insight or personality and "
            "reference the source show, host, or channel when supported. Never invent tags."
        )

    if brand in {"TDOG", "THE_DOG"}:
        tdog_parts = [
            guide_rules.get(
                "TDOG_CTA",
                "Dig into more practical gardening conversations with The Dirt on Gardening. "
                "Subscribe and join us for the next episode.",
            ),
            guide_rules.get(
                "TDOG_ABOUT",
                "The Dirt on Gardening brings together practical experience, plant knowledge, "
                "honest conversation, and useful ideas for gardeners at every stage.",
            ),
        ]
        hosts = [
            guide_rules.get("TDOG_HOST_ANDRE", ""),
            guide_rules.get("TDOG_HOST_GRAY", ""),
            guide_rules.get("TDOG_HOST_TCB", ""),
        ]
        if any(hosts):
            tdog_parts.append("🎙️ Our Hosts\n" + "\n".join(item for item in hosts if item))
        sponsors = [
            guide_rules.get("TDOG_SPONSOR_RETAIN", ""),
            guide_rules.get("TDOG_SPONSOR_SONIAS", ""),
            guide_rules.get("TDOG_SPONSOR_ANDRES", ""),
        ]
        if any(sponsors):
            tdog_parts.append("🤝 Sponsors\n" + "\n".join(item for item in sponsors if item))
        telegram_url = guide_rules.get("TDOG_TELEGRAM", "")
        if telegram_url:
            tdog_parts.append(f"💬 Join our Telegram: {telegram_url}")
        email = guide_rules.get("TDOG_EMAIL", "")
        if email:
            tdog_parts.append(f"📧 Email us: {email}")
        tdog_hashtags = guide_rules.get("TDOG_HASHTAGS", "")
        if tdog_hashtags:
            tdog_parts.append(tdog_hashtags)
        brand_cta = "\n\n".join(part for part in tdog_parts if part)
    elif brand.startswith("AGAPE"):
        agape_parts = [
            guide_rules.get(
                "AGAPE_CTA",
                "Join us Sundays at 10 a.m. ET at 3601 Bastion Lane, Raleigh, NC, "
                "for our worship experience. We’re the loving place, and everyone is welcome.",
            ),
            guide_rules.get(
                "AGAPE_LEADERSHIP",
                "Agape International COGIC is under the spirited leadership of "
                "Superintendent Braxton D. Bowser Sr. and First Lady Dr. T’Shura Bowser.",
            ),
            guide_rules.get(
                "AGAPE_ABOUT",
                "Agape is an invigorating Christian ministry in Raleigh, North Carolina, "
                "committed to faith, community, love, and making a positive impact throughout "
                "the Triangle.",
            ),
            guide_rules.get(
                "AGAPE_WEDNESDAY",
                "Join Word on Wednesdays at 7 p.m. ET on Zoom.",
            ),
        ]
        youtube_url = guide_rules.get("AGAPE_YOUTUBE_URL", "https://bit.ly/3uLE6Vj")
        facebook_url = guide_rules.get("AGAPE_FACEBOOK_URL", "https://bit.ly/3oDvv5W")
        pastor_url = guide_rules.get("AGAPE_PASTOR_URL", "https://braxtonbowser.com")
        if youtube_url:
            agape_parts.append(f"Subscribe on YouTube: {youtube_url}")
        if facebook_url:
            agape_parts.append(f"Follow us on Facebook: {facebook_url}")
        if pastor_url:
            agape_parts.append(f"Learn more about Pastor Bowser: {pastor_url}")
        hashtags = guide_rules.get(
            "AGAPE_HASHTAGS",
            "#motivation #inspiration #nc2nd #cogic #churchofgodinchrist "
            "#COGICchurch #COGICstrong #agapestrong #teamcogic "
            "#agapeinternational #agapecogic #greatexploits #braxtonbowser",
        )
        if hashtags:
            agape_parts.append(hashtags)
        brand_cta = "\n\n".join(part for part in agape_parts if part)
    else:
        tcb_parts = [
            guide_rules.get(
                "TCB_CTA",
                "Follow and subscribe to The Chocolate Botanist for factual, funny plant "
                "science and gardening conversations. For business, speaking, and media "
                "bookings, email derek@thechocolatebotanist.com.",
            ),
            guide_rules.get(
                "TCB_ABOUT",
                "Derek Haynes—The Chocolate Botanist—is a Black botanist, scientific "
                "communicator, and garden communicator bringing together science, plants, "
                "facts, and humor while cultivating a passion for plants.",
            ),
        ]
        tcb_links = [
            ("Website", guide_rules.get("TCB_WEBSITE", "https://thechocolatebotanist.com")),
            ("Instagram", guide_rules.get("TCB_INSTAGRAM", "https://www.instagram.com/thechocolatebotanist")),
            ("YouTube", guide_rules.get("TCB_YOUTUBE", "https://www.youtube.com/TheChocolateBotanist")),
            ("Facebook", guide_rules.get("TCB_FACEBOOK", "https://www.facebook.com/TheChocolateBotanist")),
            ("TikTok", guide_rules.get("TCB_TIKTOK", "https://www.tiktok.com/@thechocolatebotanist")),
        ]
        tcb_parts.append(
            "Connect with The Chocolate Botanist\n"
            + "\n".join(f"{label}: {url}" for label, url in tcb_links if url)
        )
        tcb_email = guide_rules.get("TCB_EMAIL", "derek@thechocolatebotanist.com")
        if tcb_email:
            tcb_parts.append(f"Business and speaking inquiries: {tcb_email}")
        tcb_hashtags = guide_rules.get("TCB_HASHTAGS", "#TheChocolateBotanist")
        if tcb_hashtags:
            tcb_parts.append(tcb_hashtags)
        brand_cta = "\n\n".join(part for part in tcb_parts if part)

    attribution_format = guide_rules.get(
        "ATTRIBUTION_FORMAT",
        "🎬 Highlight from {source_show}'s video “{video_title}”",
    )
    source_link_label = guide_rules.get("SOURCE_LINK_LABEL", "Watch the original")
    source_channel_label = guide_rules.get(
        "SOURCE_CHANNEL_LABEL", "Explore more from {source_show}"
    )

    def complete_long_description(
        description: str, dynamic_hashtags: str = ""
    ) -> str:
        """Keep the unique hook first and guarantee source credit on every long video."""
        sections = [str(description or "").strip()]
        credit = (
            attribution_format
            .replace("{source_show}", source_show)
            .replace("{video_title}", source_title or "Untitled video")
        )
        if credit.lower() not in sections[0].lower():
            sections.append(credit)
        if source_url and source_url.lower() not in "\n".join(sections).lower():
            sections.append(f"{source_link_label}: {source_url}")
        if source_channel_url and source_channel_url.lower() not in "\n".join(sections).lower():
            channel_label = source_channel_label.replace("{source_show}", source_show)
            sections.append(f"{channel_label}: {source_channel_url}")
        if brand_cta.lower() not in "\n".join(sections).lower():
            sections.append(brand_cta)
        dynamic_hashtags = str(dynamic_hashtags or "").strip()
        if dynamic_hashtags and dynamic_hashtags.lower() not in "\n".join(sections).lower():
            sections.append(dynamic_hashtags)
        return "\n\n".join(section for section in sections if section).strip()[:5000]

    fallback = []
    for asset in assets:
        transcript = str(asset.get("transcript") or "").strip()
        title = str(asset.get("title") or "").strip() or source_title or "Video Highlight"
        if asset.get('asset_type') == '9:16_SHORT' and (not asset.get('title') or title.casefold() == str(source_title or '').strip().casefold()):
            # An honest clip-text fallback, never the parent episode's title.
            # Paid generation below still uses the existing configured copy path.
            title = re.split(r'(?<=[.!?])\s+', re.sub(r'\s+', ' ', transcript), maxsplit=1)[0].strip()
        excerpt = re.sub(r"\s+", " ", transcript)[:280].strip()
        caption = excerpt or f"A highlight from {source_title or 'this conversation'}."
        if brand.startswith("AGAPE"):
            caption = f"{caption}\n\nJoin us live online and see us Sunday."
        fallback.append(
            {
                **asset,
                "social_caption": caption,
                "video_title": title[:100],
                "video_description": complete_long_description(caption),
                "hashtags": "",
                "copy_source": "fallback",
            }
        )

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or not assets:
        return fallback
    compact_assets = [
        {
            "asset_id": asset["asset_id"],
            "asset_type": asset["asset_type"],
            "title": asset.get("title", ""),
            "transcript": str(asset.get("transcript") or "")[:12000],
        }
        for asset in assets
    ]
    learning_examples = ""
    try:
        rows = get_rows(RIPPED_LOG_SHEET_ID, "Caption Learning", "A1:P2000")
        matching = [
            row
            for row in rows
            if str(row.get("brand_id") or "").strip().upper() == brand
            and str(row.get("decision") or "").strip().upper()
            in {"ACCEPTED", "EDITED"}
        ][-25:]
        learning_examples = "\n".join(
            "- "
            + json.dumps(
                {
                    "asset_type": row.get("asset_type", ""),
                    "ai_caption": row.get("ai_caption", ""),
                    "final_caption": row.get("final_caption", ""),
                    "ai_title": row.get("ai_title", ""),
                    "final_title": row.get("final_title", ""),
                    "ai_description": row.get("ai_description", ""),
                    "final_description": row.get("final_description", ""),
                },
                ensure_ascii=False,
            )
            for row in matching
        )[:20000]
    except Exception:
        logger.exception("Could not load Caption Learning examples")

    prompt = (
        "Create publication-ready metadata for each supplied video asset. "
        "Return JSON with an assets array; every item must contain asset_id, "
        "social_caption, video_title, video_description, and hashtags. "
        "For 9:16, also write an independent, transcript-derived YouTube title for "
        "that individual Short. Do not inherit the source episode title. "
        "Write an engaging natural social caption with a hook, useful "
        "context, attribution when known, and a light CTA. Return hashtags only in the "
        "separate hashtags field; do not put hashtags inside social_caption. Do not label "
        "sections with Hook:, Caption:, CTA:, or Hashtags:. "
        "For 16:9, write an SEO-focused YouTube/Facebook title naming the main search topic "
        "naturally, and a fuller, engaging description using relevant keywords from that "
        "individual asset's transcript. Base every claim on that clip, not the full episode "
        "or another asset. Use relevant hashtags, not keyword stuffing. "
        "Put a unique two- or three-sentence hook and summary first. Do not repeat the title. "
        "The system will then append the mandatory source credit, original-video URL, and "
        "brand CTA, so do not invent or duplicate those lines. Keep hashtags out of the "
        "description because they are returned separately. Do not fabricate names, handles, "
        "guests, facts, or links. Avoid clickbait that the transcript does not earn.\n\n"
        f"BRAND RULE:\n{brand_rule}\n\n"
        f"NORMALIZED SOCIAL COPY GUIDE:\n{guide_text or 'Built-in defaults apply.'}\n\n"
        f"PAST AI-TO-FINAL EXAMPLES (imitate the final wording and SEO judgment, "
        f"not stale facts):\n{learning_examples or 'No examples yet.'}\n\n"
        f"SOURCE TITLE:\n{source_title}\n\n"
        f"SOURCE URL:\n{source_url or 'Unavailable'}\n\n"
        f"ASSETS:\n{json.dumps(compact_assets, ensure_ascii=False)}"
    )
    try:
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": os.getenv("OPENAI_METADATA_MODEL", "gpt-5-mini"),
                "messages": [
                    {"role": "system", "content": "Return strict JSON only."},
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
            },
            timeout=(10, 600),
        )
        response.raise_for_status()
        parsed = json.loads(response.json()["choices"][0]["message"]["content"])
        generated = {
            str(item.get("asset_id") or ""): item
            for item in parsed.get("assets", [])
            if item.get("asset_id")
        }
        enriched = []
        for item in fallback:
            copy = generated.get(str(item["asset_id"])) or {}
            generated_hashtags = _normalize_hashtags(copy.get("hashtags"))
            generated_title = str(copy.get('video_title') or item['video_title']).strip()[:100]
            if item.get('asset_type') == '9:16_SHORT' and generated_title.casefold() == str(source_title or '').strip().casefold():
                generated_title = item['video_title']
            enriched.append(
                {
                    **item,
                    "social_caption": str(copy.get("social_caption") or item["social_caption"]).strip(),
                    "video_title": generated_title,
                    "video_description": complete_long_description(
                        str(copy.get("video_description") or item["video_description"]).strip(),
                        generated_hashtags if item.get("asset_type") == "16:9_HIGHLIGHT" else "",
                    ),
                    "hashtags": generated_hashtags,
                    "copy_source": "openai" if copy else item["copy_source"],
                }
            )
        return enriched
    except Exception:
        logger.exception("Schedule copy generation failed; using transcript fallback")
        return fallback


SCHEDULE_OUTBOX_TAB = os.getenv("SCHEDULE_OUTBOX_TAB", "Schedule Handoff Outbox").strip()


def _persist_schedule_outbox(payload: dict[str, Any], status: str = "READY") -> None:
    """Upsert the complete approved handoff before network delivery."""
    import main
    from google_sheets import get_or_create_headers

    _, _, sheets = main.get_google_services()
    headers = [
        "recorded_at", "request_id", "asset_id", "brand_id",
        "youtube_video_id", "youtube_channel_id", "source_url", "source_title",
        "asset_type", "candidate_number", "drive_url", "transcript",
        "duration_seconds", "main_theme", "keywords", "social_caption",
        "video_title", "video_description", "hashtags", "copy_source",
        "handoff_status", "creator_approval_json", "workflow_context_json", "copy_status",
    ]
    if any(a.get('thumbnail') for a in payload.get('assets') or []):headers.extend(['thumbnail_json','media_revision'])
    if any(a.get('instagram_reel_mode') == 'TRIAL' for a in payload.get('assets') or []):headers.append('instagram_reel_mode')
    headers = get_or_create_headers(
        RIPPED_LOG_SHEET_ID, SCHEDULE_OUTBOX_TAB, headers
    )
    def column(number):
        value = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            value = chr(65 + remainder) + value
        return value
    last_column = column(len(headers))
    result = sheets.spreadsheets().values().get(
        spreadsheetId=RIPPED_LOG_SHEET_ID,
        range=f"'{SCHEDULE_OUTBOX_TAB}'!A1:{last_column}5000",
    ).execute()
    values = result.get("values", [])
    existing = {}
    if values:
        normalized = [
            str(value or "").strip().lower().replace(" ", "_")
            for value in values[0]
        ]
        asset_column = normalized.index("asset_id")
        for row_number, row in enumerate(values[1:], start=2):
            asset_id = str(row[asset_column] if asset_column < len(row) else "").strip()
            if asset_id:
                existing[asset_id] = row_number

    rows_to_append = []
    updates = []
    common = {
        "recorded_at": now(),
        "request_id": str(payload.get("request_id") or ""),
        "brand_id": str(payload.get("show_id") or "").upper(),
        "youtube_video_id": str(payload.get("youtube_video_id") or ""),
        "youtube_channel_id": str(payload.get("youtube_channel_id") or ""),
        "source_url": str(payload.get("source_url") or ""),
        "source_title": str(payload.get("source_title") or ""),
        "handoff_status": status,
        "creator_approval_json": json.dumps(payload.get("creator_approval")) if payload.get("creator_approval") else "",
        "workflow_context_json": json.dumps(payload.get("workflow_context")) if payload.get("workflow_context") else "",
    }
    for asset in payload.get("assets") or []:
        row = {
            **common,
            "asset_id": str(asset.get("asset_id") or ""),
            "asset_type": str(asset.get("asset_type") or ""),
            "candidate_number": asset.get("candidate_number") or "",
            "drive_url": str(asset.get("drive_url") or ""),
            "transcript": str(asset.get("transcript") or ""),
            "duration_seconds": asset.get("duration_seconds") or "",
            "main_theme": str(asset.get("main_theme") or ""),
            "keywords": str(asset.get("keywords") or ""),
            "social_caption": str(asset.get("social_caption") or ""),
            "video_title": str(asset.get("video_title") or asset.get("title") or ""),
            "video_description": str(asset.get("video_description") or ""),
            "hashtags": str(asset.get("hashtags") or "") if payload.get("workflow_context") else _normalize_hashtags(asset.get("hashtags")),
            "copy_status": str(asset.get("copy_status") or ""),
            "copy_source": str(asset.get("copy_source") or ""),
            "thumbnail_json":json.dumps(asset["thumbnail"],sort_keys=True) if asset.get("thumbnail") else "",
            "instagram_reel_mode":asset.get('instagram_reel_mode', 'REGULAR'),
            "media_revision":str(asset.get("media_revision") or "") if asset.get("thumbnail") else "",
        }
        ordered = [row.get(header) for header in headers]
        asset_id = row["asset_id"]
        if asset_id in existing:
            row_number = existing[asset_id]
            # Update only owned fields; preserve other columns and formulas.
            for index, header in enumerate(headers, 1):
                if header in row:
                    updates.append({"range": f"'{SCHEDULE_OUTBOX_TAB}'!{column(index)}{row_number}",
                                    "values": [[row[header]]]})
        else:
            rows_to_append.append(ordered)
    if updates:
        sheets.spreadsheets().values().batchUpdate(
            spreadsheetId=RIPPED_LOG_SHEET_ID,
            body={"valueInputOption": "RAW", "data": updates},
        ).execute()
    if rows_to_append:
        sheets.spreadsheets().values().append(
            spreadsheetId=RIPPED_LOG_SHEET_ID,
            range=f"'{SCHEDULE_OUTBOX_TAB}'!A1",
            valueInputOption="RAW",
            insertDataOption="INSERT_ROWS",
            body={"values": rows_to_append},
        ).execute()
    logger.warning(
        "Persisted Schedule Handoff Outbox request_id=%s assets=%s status=%s",
        payload.get("request_id"), len(payload.get("assets") or []), status,
    )


@durable_job("schedule_handoff", idempotent=False)
def _handoff_shorts_to_schedule_master(request_id: str, chat_id: str) -> bool:
    """Send all final rendered 9:16 and 16:9 selections downstream once."""
    target = (
        os.getenv("SCHEDULE_MASTER_INTERNAL_URL")
        or os.getenv("SCHEDULE_MASTER_URL")
        or ""
    ).strip().rstrip("/")
    if not target:
        logger.warning(
            "Schedule Master handoff skipped request_id=%s reason=missing_url",
            request_id,
        )
        send(chat_id, "⚠️ Your Shorts are complete, but Schedule Master is not configured.")
        return False
    with _LOCK, _telegram_db() as db:
        row = db.execute(
            "SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)
        ).fetchone()
        if not row:
            return False
        state = json.loads(row["state_json"])
        from creator_approval import approved_batch
        creators = approved_batch(request_id) if str(state.get("show_id") or "").upper() in {"TCB", "TDOG"} else None
        if str(state.get("show_id") or "").upper() in {"TCB", "TDOG"} and not creators:
            send(chat_id, "Who's featured? Confirm the creators once at the top of the website review before scheduling.")
            return False
        schedule = dict(state.get("schedule_master") or {})
        from batch_progress import shared_failure, submitted_ids
        if schedule.get("shorts_status") == "sending" or shared_failure(state):
            return False
        handed_off = submitted_ids(state)
        if schedule.get('shorts_status')=='accepted' and not handed_off:
            return False  # legacy acceptance with no manifest must stay protected
        reviews = dict(state.get("candidate_reviews") or {})
        clips = (state.get("result") or {}).get("segments", [])
        assets = []
        for index, clip in enumerate(clips):
            review = reviews.get(str(index)) or {}
            if review.get("status") != "rendered" or not review.get("clip_url"):
                continue
            number = int(clip.get("candidate_number") or index + 1)
            assets.append(
                {
                    "asset_id": f"{request_id}:short:{number}",
                    "candidate_number": number,
                    "asset_type": "9:16_SHORT",
                    "drive_url": review["clip_url"],
                    "transcript": str(clip.get("transcript") or ""),
                    "duration_seconds": float(clip.get("duration") or 0),
                    "main_theme": str(
                        (state.get("result") or {}).get("analysis", {}).get("main_theme")
                        or ""
                    ),
                    "keywords": ", ".join(
                        (state.get("result") or {}).get("analysis", {}).get("keywords")
                        or []
                    ),
                }
            )
        topic_reviews = dict(state.get("topic_reviews") or {})
        topics = (state.get("topic_result") or {}).get("segments", [])
        for index, segment in enumerate(topics):
            review = topic_reviews.get(str(index)) or {}
            if review.get("status") != "rendered" or not review.get("segment_url"):
                continue
            number = index + 1
            assets.append(
                {
                    "asset_id": f"{request_id}:highlight:{number}",
                    "candidate_number": number,
                    "asset_type": "16:9_HIGHLIGHT",
                    "drive_url": review["segment_url"],
                    "transcript": str(segment.get("transcript") or ""),
                    "duration_seconds": float(segment.get("duration") or 0),
                    "title": str(segment.get("title") or ""),
                    "summary": str(segment.get("summary") or ""),
                }
            )
        blocked = {item.split(': ', 1)[0] for item in __import__('clip_review_state').delivery_blockers(request_id, state)}
        assets=[a for a in assets if a['asset_id'] not in handed_off and a['asset_id'] not in blocked]
        drafts={d.get('asset_id'):d for d in state.get('copy_drafts') or []}
        if drafts:
            assets=[a for a in assets if drafts.get(a['asset_id'],{}).get('copy_status') in {'approved','edited'} and not drafts.get(a['asset_id'],{}).get('editorial_hold')]
        if not assets:
            send(chat_id, "No new rendered and copy-approved videos are waiting for Schedule Master.")
            return False
        if creators:
            from creator_approval import validate_source_choices, suggestions
            try:
                validate_source_choices(state.get('vid_title') or _state_vid_title(state),creators.get('creators'),suggestions(str(state.get('show_id') or '').upper(),str(state.get('youtube_channel_id') or '')))
            except ValueError as exc:
                send(chat_id,str(exc))
                return False
        schedule["shorts_status"] = "sending"
        schedule["shorts_started_at"] = now()
        state["schedule_master"] = schedule
        db.execute(
            "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
            (json.dumps(state), now(), request_id),
        )
    parsed = state.get("parsed") or {}
    reviewed_copy = {
        str(item.get("asset_id") or ""): item
        for item in (state.get("copy_drafts") or [])
    }
    if reviewed_copy:
        assets = [
            {**asset, **reviewed_copy.get(str(asset.get("asset_id") or ""), {})}
            for asset in assets
        ]
    else:
        # Compatibility fallback for jobs created before the copy-review release.
        assets = _generate_schedule_copy(
            assets,
            str(state.get("show_id") or ""),
            _state_vid_title(state),
            str((state.get("parsed") or {}).get("source_value") or ""),
        )
    checkpoint_copy = _caption_learning_checkpoint_map(request_id)
    if checkpoint_copy:
        assets = [
            {
                **asset,
                **checkpoint_copy.get(str(asset.get("asset_id") or ""), {}),
            }
            for asset in assets
        ]
    from workflow_test_status import journal, context, copy_revision
    from caption_checkpoints import transport_copy
    for asset in assets:
        draft=reviewed_copy.get(str(asset.get('asset_id') or '')) or {}
        if draft.get('thumbnail_enabled') and __import__('vertical_covers').selected_cover(request_id,state,draft,draft['thumbnail']['receipt_id'])!=draft['thumbnail']:
            raise ValueError('Approved thumbnail changed; reconcile before scheduling')
    assets = [transport_copy(asset, reviewed_copy.get(str(asset.get('asset_id') or ''))) for asset in assets]
    journal(request_id,state,creators)
    workflow_context = {**context(request_id,state), 'approved_caption_revision':copy_revision(assets),
        'approved_collaborator_revision':(creators or {}).get('approval_revision'),
        'upstream_checkpoints':state['workflow_test']['checkpoints']}
    payload = {
        "workflow_context":workflow_context,
        "request_id": request_id,
        "youtube_video_id": str(parsed.get("video_id") or ""),
        "youtube_channel_id": str(state.get("youtube_channel_id") or "") or None,
        "show_id": str(state.get("show_id") or "") or None,
        "source_url": str(parsed.get("source_value") or "") or None,
        "source_title": _state_vid_title(state),
        # Ripped Shorts only hands off after "Approve Copy & Schedule".
        "copy_approved": True,
        "creator_approval": creators,
        "assets": assets,
    }
    try:
        _persist_schedule_outbox(payload, "READY")
    except Exception:
        logger.exception(
            "Could not persist Schedule Handoff Outbox request_id=%s", request_id
        )
        send(
            chat_id,
            "❌ Scheduling paused because the durable handoff record could not be saved. "
            "Your rendered videos remain in Drive; use Schedule Now again after Sheets recovers.",
        )
        with _LOCK, _telegram_db() as db:
            row = db.execute(
                "SELECT state_json FROM telegram_requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
            if row:
                latest_state = json.loads(row["state_json"])
                latest_schedule = dict(latest_state.get("schedule_master") or {})
                latest_schedule.update({
                    "shorts_status": "failed",
                    "shorts_error": "Durable Schedule Handoff Outbox write failed",
                    "shorts_failed_at": now(),
                })
                latest_state["schedule_master"] = latest_schedule
                db.execute(
                    "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
                    (json.dumps(latest_state), now(), request_id),
                )
        return False
    headers = {}
    secret = os.getenv("SCHEDULE_MASTER_SHARED_SECRET", "").strip()
    if secret:
        headers["x-schedule-master-secret"] = secret
    try:
        response = requests.post(
            f"{target}/schedule/intake",
            json=payload,
            headers=headers,
            timeout=(10, 60),
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"Schedule Master returned {response.status_code}: {response.text[:1000]}"
            )
        result = response.json()
        try:
            _persist_schedule_outbox(payload, "ACCEPTED")
        except Exception:
            logger.exception(
                "Schedule Handoff Outbox ACK update failed request_id=%s",
                request_id,
            )
        with _LOCK, _telegram_db() as db:
            row = db.execute(
                "SELECT state_json FROM telegram_requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
            latest_state = json.loads(row["state_json"])
            latest_schedule = dict(latest_state.get("schedule_master") or {})
            latest_schedule.update(
                {
                    "shorts_status": "accepted",
                    "shorts_completed_at": now(),
                    "shorts_response": result,
                }
            )
            latest_state["schedule_master"] = latest_schedule
            __import__("workflow_test_status").journal(request_id,latest_state,creators)
            db.execute(
                "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
                (json.dumps(latest_state), now(), request_id),
            )
        try:
            from intelligence_workflow import observe
            observe(request_id,latest_state)
        except Exception:
            logger.exception('Scheduling acknowledged; relational learning projection pending')
        logger.info(
            "Schedule Master accepted Shorts request_id=%s assets=%s track_id=%s",
            request_id,
            len(assets),
            result.get("track_id", ""),
        )
        try:
            send(
                chat_id,
                f"✅ Schedule Master received {len(assets)} newly approved clip(s). Failed or pending selections remain in the batch.",
            )
        except Exception:
            # The downstream receipt and accepted outbox are already durable.
            # A notification failure must not demote them or request a retry.
            logger.exception('Schedule Master acceptance preserved; notification pending request_id=%s',request_id)
        return True
    except Exception as exc:
        logger.exception("Schedule Master Shorts handoff failed request_id=%s", request_id)
        try:
            _persist_schedule_outbox(payload, "RETRY")
        except Exception:
            logger.exception(
                "Schedule Handoff Outbox RETRY update failed request_id=%s",
                request_id,
            )
        with _LOCK, _telegram_db() as db:
            row = db.execute(
                "SELECT state_json FROM telegram_requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
            if row:
                latest_state = json.loads(row["state_json"])
                latest_schedule = dict(latest_state.get("schedule_master") or {})
                latest_schedule.update(
                    {"shorts_status": "failed", "shorts_error": str(exc), "shorts_failed_at": now()}
                )
                latest_state["schedule_master"] = latest_schedule
                db.execute(
                    "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
                    (json.dumps(latest_state), now(), request_id),
                )
        try:
            send(chat_id, f"❌ Schedule Master handoff failed: {str(exc)[:1200]}")
        except Exception:
            logger.exception('Handoff failure preserved; notification pending request_id=%s',request_id)


def _csv_env(name: str) -> set[str]:
    return {item.strip() for item in os.getenv(name, "").split(",") if item.strip()}


def _telegram_db() -> sqlite3.Connection:
    db = connect()
    db.execute(
        "CREATE TABLE IF NOT EXISTS telegram_requests ("
        "request_id TEXT PRIMARY KEY, update_id TEXT UNIQUE, chat_id TEXT NOT NULL, "
        "user_id TEXT NOT NULL, status TEXT NOT NULL, mode TEXT NOT NULL, source_kind TEXT NOT NULL, "
        "source_value TEXT NOT NULL, state_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS telegram_copy_inputs ("
        "prompt_message_id TEXT PRIMARY KEY, request_id TEXT NOT NULL, chat_id TEXT NOT NULL, "
        "user_id TEXT NOT NULL, field TEXT NOT NULL, asset_index INTEGER NOT NULL, "
        "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    return db


def parse_request(text: str) -> dict[str, Any]:
    clean = (text or "").strip()
    youtube = YOUTUBE_RE.search(clean)
    drive = DRIVE_RE.findall(clean)
    lowered = clean.lower()
    # Both editorial lanes are the normal workflow. Merely saying "Ripped Shorts",
    # "clip", "highlight", or "short" must not silently suppress 16:9 highlights.
    # A single-lane run requires an explicit "only" override.
    shorts_only = bool(
        re.search(
            r"\b(?:shorts?|9:16|vertical)(?:\s+(?:clips?|videos?))?\s+only\b"
            r"|\bonly\s+(?:shorts?|9:16|vertical)(?:\s+(?:clips?|videos?))?\b",
            lowered,
        )
    )
    topics_only = bool(
        re.search(
            r"\b(?:topics?|segments?|16:9|horizontal|highlights?)(?:\s+(?:clips?|videos?))?\s+only\b"
            r"|\bonly\s+(?:topics?|segments?|16:9|horizontal|highlights?)(?:\s+(?:clips?|videos?))?\b",
            lowered,
        )
    )
    if shorts_only and not topics_only:
        mode: Literal["shorts", "topics", "both"] = "shorts"
    elif topics_only and not shorts_only:
        mode = "topics"
    else:
        mode = "both"
    if youtube:
        return {"mode": mode, "source_kind": "youtube", "source_value": youtube.group(0), "video_id": youtube.group(1)}
    if drive:
        return {"mode": mode, "source_kind": "drive", "source_value": drive[0], "drive_ids": drive}
    raise ValueError("Send a YouTube link or a Google Drive video link.")


def _youtube_vid_title(youtube_url: str) -> str:
    """Resolve the source YouTube title used as the Drive grouping folder."""
    response = requests.get(
        "https://www.youtube.com/oembed",
        params={"url": youtube_url, "format": "json"},
        timeout=(10, 30),
    )
    response.raise_for_status()
    title = str(response.json().get("title") or "").strip()
    if not title:
        raise RuntimeError("YouTube returned no Vid Title for the Ripped Shorts folder")
    return title


def _drive_vid_title(metadata: dict[str, Any]) -> str:
    """Use the source Drive video's filename as Vid Title, without its video extension."""
    title = str(metadata.get("name") or "").strip()
    title = re.sub(r"\.(mp4|mov|m4v|webm|mkv|avi)$", "", title, flags=re.I).strip()
    if not title:
        raise RuntimeError("The source Drive video has no Vid Title for the Ripped Shorts folder")
    return title


def _state_vid_title(state: dict[str, Any]) -> str:
    """Resolve Vid Title for new and already-pending review state."""
    existing = str(state.get("vid_title") or "").strip()
    if existing:
        return existing
    parsed = state.get("parsed") or {}
    if parsed.get("source_kind") == "youtube":
        return _youtube_vid_title(str(parsed.get("source_value") or ""))
    drive_ids = parsed.get("drive_ids") or []
    if drive_ids:
        return _drive_vid_title(drive_metadata(str(drive_ids[0])))
    raise RuntimeError("Vid Title could not be resolved for the approved Ripped Shorts output")


def _authorized(chat_id: str, user_id: str) -> bool:
    chats, users = _csv_env("TELEGRAM_ALLOWED_CHAT_IDS"), _csv_env("TELEGRAM_ALLOWED_USER_IDS")
    for name in ("TELEGRAM_CHAT_ID", "TELEGRAM_GROUP_CHAT_ID", "Telegram_Group_Chat_ID"):
        existing_chat = os.getenv(name, "").strip()
        if existing_chat:
            chats.add(existing_chat)
    # Fail closed: at least one allow-list must be configured.
    if not chats and not users:
        return False
    return (bool(chats) and chat_id in chats) or (bool(users) and user_id in users)


def _ripped_bot_token() -> str:
    """Use the dedicated Ripped Shorts bot while preserving Railway's current names."""
    for name in (
        "RIPPED_SHORTS_TELEGRAM_BOT_TOKEN",
        "TELEGRAM_RIPPED_BOT_TOKEN",
        "Telegram_ripped_bot_token",
        "TELEGRAM_BOT_TOKEN",
    ):
        token = os.getenv(name, "").strip()
        if token:
            return token
    return ""


def telegram(method: str, payload: dict[str, Any]) -> dict:
    """Send through Telegram without allowing a temporary rate limit to corrupt a job."""
    token = _ripped_bot_token()
    if not token:
        raise RuntimeError("Telegram_ripped_bot_token is not configured")
    last_error = ""
    for attempt in range(1, 7):
        response = requests.post(
            f"https://api.telegram.org/bot{token}/{method}",
            json=payload,
            timeout=(10, 60),
        )
        try:
            data = response.json()
        except ValueError:
            data = {}
        if response.status_code == 429 or int(data.get("error_code") or 0) == 429:
            retry_after = max(
                1, int((data.get("parameters") or {}).get("retry_after") or 1)
            )
            last_error = str(data.get("description") or response.text[:1000])
            logger.warning(
                "Telegram %s rate limited attempt=%s retry_after=%ss",
                method,
                attempt,
                retry_after,
            )
            threading.Event().wait(min(retry_after + 1, 65))
            continue
        if response.status_code != 200 or not data.get("ok", False):
            raise RuntimeError(
                f"Telegram {method} failed ({response.status_code}): "
                f"{data.get('description') or response.text[:1000]}"
            )
        return data
    raise RuntimeError(
        f"Telegram {method} remained rate limited after retries: {last_error}"
    )


def send(chat_id: str, text: str) -> None:
    try:
        telegram("sendMessage", {"chat_id": chat_id, "text": text, "disable_web_page_preview": True})
    except Exception as exc:
        # Plain processing notifications are optional, never approval actions.
        # Review-link delivery retains its existing durable notification outbox.
        logger.warning('RIPPED_NOTIFICATION_FAILED error_type=%s',type(exc).__name__)


def _status_card_text(request_id: str, status: str, state: dict[str, Any]) -> str:
    reviews = dict(state.get("candidate_reviews") or {})
    topics = dict(state.get("topic_reviews") or {})
    short_total = len((state.get("result") or {}).get("segments") or [])
    topic_total = len((state.get("topic_result") or {}).get("segments") or [])
    rendered = sum(
        str(item.get("status") or "") == "rendered"
        for item in [*reviews.values(), *topics.values()]
    )
    active = sum(
        str(item.get("status") or "") in {"queued", "rendering"}
        for item in [*reviews.values(), *topics.values()]
    )
    error = str(state.get("error") or state.get("notification_error") or "")
    return (
        f"📍 Ripped Shorts Job Status\n"
        f"Job: {request_id}\n"
        f"Brand: {state.get('show_id') or 'pending'}\n"
        f"Stage: {state.get('stage') or status}\n"
        f"Shorts: {short_total} candidates\n"
        f"16:9: {topic_total} candidates\n"
        f"Renders: {rendered} complete, {active} active\n"
        f"Next: {state.get('next_action') or 'continue'}"
        + (f"\nBatch: {state['workflow_test']['batch_summary']['status']}"
           f"\nCompleted: {state['workflow_test']['batch_summary']['completed_clips']}/{state['workflow_test']['batch_summary']['selected_clips']} selected"
           if (state.get('workflow_test') or {}).get('batch_summary') else '')
        + (f"\nTest: {state['workflow_test']['overall_status']}"
           f"\nCheckpoint: {state['workflow_test'].get('blocking_stage') or 'complete'}"
           f"\nTest next: {state['workflow_test'].get('next_required_action') or 'review'}"
           if state.get('workflow_test') else '')
        + (
            f"\nError: {classify_error(error)} — {error[:500]}"
            if error
            else ""
        )
    )


def _update_status_card(
    request_id: str, status: str, state: dict[str, Any], chat_id: str
) -> None:
    if not chat_id:
        return
    try:
        # Status updates are queued. Always refresh the latest row so an older
        # queued snapshot cannot overwrite newer workflow state or create a
        # second card before the first card's message ID is persisted.
        with _LOCK, _telegram_db() as db:
            row = db.execute(
                "SELECT status, state_json FROM telegram_requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
        if row:
            status = str(row["status"] or status)
            state = json.loads(row["state_json"])
        text = _status_card_text(request_id, status, state)
        message_id = state.get("status_message_id")
        if message_id:
            try:
                telegram(
                    "editMessageText",
                    {
                        "chat_id": chat_id,
                        "message_id": message_id,
                        "text": text,
                        "disable_web_page_preview": True,
                    },
                )
                return
            except Exception as exc:
                if "message is not modified" in str(exc).lower():
                    return
                logger.warning(
                    "Status card edit failed; creating replacement job_id=%s",
                    request_id,
                )
        result = telegram(
            "sendMessage",
            {
                "chat_id": chat_id,
                "text": text,
                "disable_web_page_preview": True,
            },
        )
        new_message_id = (result.get("result") or {}).get("message_id")
        if new_message_id:
            # Merge only the Telegram message ID into the newest saved state.
            # Never replace the row with the stale state used to render a card.
            with _LOCK, _telegram_db() as db:
                latest = db.execute(
                    "SELECT state_json FROM telegram_requests WHERE request_id=?",
                    (request_id,),
                ).fetchone()
                if latest:
                    latest_state = json.loads(latest["state_json"])
                    latest_state["status_message_id"] = new_message_id
                    db.execute(
                        "UPDATE telegram_requests SET state_json=?, updated_at=? "
                        "WHERE request_id=?",
                        (json.dumps(latest_state), now(), request_id),
                    )
    except Exception:
        logger.exception("JOB_STATUS_CARD_FAILED job_id=%s", request_id)


def _save(request_id: str, status: str, state: dict[str, Any]) -> None:
    from workflow_test_status import journal
    journal(request_id, state)
    state["heartbeat_at"] = now()
    if status != "error":
        state["last_successful_stage"] = str(state.get("stage") or status)
    with _LOCK, _telegram_db() as db:
        db.execute(
            "UPDATE telegram_requests SET status=?, state_json=?, updated_at=? WHERE request_id=?",
            (status, json.dumps(state), now(), request_id),
        )
        row = db.execute(
            "SELECT chat_id, user_id FROM telegram_requests WHERE request_id=?",
            (request_id,),
        ).fetchone()
    try:
        from intelligence_workflow import observe
        observe(request_id, state)
    except Exception:
        logger.exception("Could not persist source review evidence request_id=%s", request_id)
    chat_id = str(row["chat_id"]) if row else ""
    user_id = str(row["user_id"]) if row else ""
    upsert_job(
        RIPPED_LOG_SHEET_ID,
        request_id,
        status,
        state,
        chat_id=chat_id,
        user_id=user_id,
    )
    if str(state.get("show_id") or "").upper() in {"TCB","TDOG"}:
        _queue_source_intelligence_sync()
    STATUS_EXECUTOR.submit(
        _update_status_card,
        request_id,
        status,
        dict(state),
        chat_id,
    )


def _queue_source_intelligence_sync():
    with _LOCK:
        if _INTELLIGENCE_SYNC_PENDING.is_set():
            return
        _INTELLIGENCE_SYNC_PENDING.set()
    STATUS_EXECUTOR.submit(_sync_source_intelligence)


def _sync_source_intelligence():
    try:
        from intelligence_workflow import sync
        sync()
    except Exception:
        logger.exception("Source intelligence Sheets projection pending; SQLite evidence preserved")
    finally:
        _INTELLIGENCE_SYNC_PENDING.clear()


def _reusable_youtube_job(video_id: str) -> dict | None:
    with _LOCK, connect() as db:
        rows = db.execute("SELECT * FROM source_jobs ORDER BY updated_at DESC").fetchall()
    for row in rows:
        manifest = json.loads(row["manifest_json"])
        state = json.loads(row["state_json"])
        if manifest.get("source_youtube_video_id") == video_id:
            video = Path(state.get("video_path", ""))
            transcript = Path(state.get("normalized_transcript_path", ""))
            if video.is_file() and transcript.is_file():
                return {"source_job_id": row["source_job_id"], "video_path": video, "transcript_path": transcript}
    return None


def _segments(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("segments", data) if isinstance(data, dict) else data


def _sentence_complete_candidate(
    candidate: dict, transcript_segments: list[dict], tolerance: float = 0.75
) -> dict:
    """Expand a Short to transcript sentence boundaries when the 90s limit permits."""
    ordered = []
    for item in transcript_segments:
        seg_start = float(item.get("start", 0))
        seg_end = float(item.get("end", seg_start + float(item.get("duration", 0))))
        ordered.append((seg_start, seg_end, str(item.get("text", "")).strip()))
    if not ordered:
        return candidate
    start = float(candidate.get("start", -1))
    end = float(candidate.get("end", start + float(candidate.get("duration", 0))))
    start_index = min(range(len(ordered)), key=lambda i: abs(ordered[i][0] - start))
    end_index = min(range(len(ordered)), key=lambda i: abs(ordered[i][1] - end))
    sentence_end = r"[.!?][\"’']?$"

    # If the previous transcript line did not finish a sentence, this candidate
    # began mid-thought. Walk backward to the prior completed sentence.
    while (
        start_index > 0
        and not re.search(sentence_end, ordered[start_index - 1][2])
        and ordered[end_index][1] - ordered[start_index - 1][0] <= 90
    ):
        start_index -= 1

    # Finish the current sentence, but never grow beyond the Shorts maximum.
    while (
        end_index + 1 < len(ordered)
        and not re.search(sentence_end, ordered[end_index][2])
        and ordered[end_index + 1][1] - ordered[start_index][0] <= 90
    ):
        end_index += 1

    selected = ordered[start_index : end_index + 1]
    completed_start, completed_end = selected[0][0], selected[-1][1]
    return {
        **candidate,
        "start": completed_start,
        "end": completed_end,
        "duration": round(completed_end - completed_start, 3),
        "transcript": " ".join(text for _, _, text in selected),
        "words": [word for segment in transcript_segments for word in segment.get("words", [])
                  if float(word["start"]) >= completed_start and float(word["end"]) <= completed_end],
    }


def validate_complete_candidates(
    payload: dict, transcript_segments: list[dict], tolerance: float = 0.75, maximum: int | None = 20
) -> dict:
    """Reject invented text and enforce complete sentence/thought boundaries."""
    boundaries = []
    for item in transcript_segments:
        start = float(item.get("start", 0))
        end = float(item.get("end", start + float(item.get("duration", 0))))
        boundaries.append((start, end, str(item.get("text", "")).strip()))
    valid, rejected = [], []
    sentence_end = r"[.!?][\"’']?$"
    for original in payload.get("segments", []):
        candidate = _sentence_complete_candidate(
            dict(original), transcript_segments, tolerance
        )
        start = float(candidate.get("start", -1))
        end = float(candidate.get("end", start + float(candidate.get("duration", 0))))
        begins_cleanly = any(
            abs(start - seg_start) <= tolerance for seg_start, _, _ in boundaries
        )
        ends_cleanly = any(
            abs(end - seg_end) <= tolerance for _, seg_end, _ in boundaries
        )
        included = [
            text
            for seg_start, seg_end, text in boundaries
            if seg_start >= start - tolerance and seg_end <= end + tolerance
        ]
        expected = " ".join(included).casefold()
        quoted = str(candidate.get("transcript", "")).strip().casefold()
        candidate_text = str(candidate.get("transcript", "")).strip()
        complete_end = bool(re.search(sentence_end, candidate_text))
        start_position = next(
            (
                idx
                for idx, (seg_start, _, _) in enumerate(boundaries)
                if abs(start - seg_start) <= tolerance
            ),
            None,
        )
        complete_start = bool(
            start_position == 0
            or (
                start_position is not None
                and re.search(sentence_end, boundaries[start_position - 1][2])
            )
        )
        if (
            begins_cleanly
            and ends_cleanly
            and quoted
            and expected
            and (quoted in expected or expected in quoted)
            and end > start
            and end - start <= 90
            and complete_start
            and complete_end
        ):
            candidate.update(
                {"start": start, "end": end, "duration": round(end - start, 3)}
            )
            if any(abs(item["start"]-start)<.001 and abs(item["end"]-end)<.001 for item in valid):
                rejected.append({"start": start, "end": end,
                                 "reason": "Duplicate interval after sentence-boundary expansion"})
            else:
                valid.append(candidate)
        else:
            rejected.append(
                {
                    "start": start,
                    "end": end,
                    "reason": "Unsupported text or incomplete opening/ending thought boundary",
                }
            )
    return {
        **payload,
        "segments": valid if maximum is None else valid[:maximum],
        "validation_rejections": rejected,
    }


def _timecode(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _log_candidate_decision(
    state: dict[str, Any],
    request_id: str,
    index: int,
    decision: str,
    user_id: str,
    *,
    render_status: str,
    clip_url: str = "",
    rendered_at: str = "",
) -> None:
    """Upsert one candidate decision into the Podcast/Ripped Shorts worksheet."""
    import main

    result = state.get("result") or {}
    segments = result.get("segments") or []
    if index >= len(segments):
        logger.info(
            "DECISION_LOG_SKIPPED_RESULT_NOT_READY request_id=%s candidate=%s",
            request_id,
            index + 1,
        )
        return
    candidate = segments[index]
    log_request_id = candidate.get("_sheet_request_id") or request_id
    candidate_number = int(candidate.get("candidate_number") or index + 1)
    analysis = state["result"].get("analysis") or {}
    parsed = state.get("parsed") or {}
    reviewed = (state.get("candidate_reviews") or {}).get(str(index), {})
    row_values = [
        now(),
        log_request_id,
        parsed.get("video_id", ""),
        parsed.get("source_value", ""),
        analysis.get("content_type", ""),
        analysis.get("main_theme", ""),
        ", ".join(str(value) for value in analysis.get("key_ideas", [])),
        ", ".join(str(value) for value in analysis.get("keywords", [])),
        candidate_number,
        float(candidate.get("start", 0)),
        float(candidate.get("end", 0)),
        float(candidate.get("duration", 0)),
        candidate.get("category", ""),
        candidate.get("transcript", ""),
        candidate.get("reason", ""),
        decision,
        reviewed.get("reviewed_at", ""),
        rendered_at,
        clip_url,
        render_status,
        user_id,
    ]
    _, _, sheets = main.get_google_services()
    response = sheets.spreadsheets().values().get(
        spreadsheetId=RIPPED_LOG_SHEET_ID,
        range=f"'{RIPPED_LOG_SHEET_TAB}'!A:U",
    ).execute()
    rows = response.get("values", [])
    target_row = None
    for row_number, values in enumerate(rows[1:], start=2):
        if (
            len(values) > 8
            and str(values[1]) == str(log_request_id)
            and str(values[8]) == str(candidate_number)
        ):
            target_row = row_number
            break
    if target_row is None:
        sheets.spreadsheets().values().append(
            spreadsheetId=RIPPED_LOG_SHEET_ID,
            range=f"'{RIPPED_LOG_SHEET_TAB}'!A:U",
            valueInputOption="RAW",
            insertDataOption="INSERT_ROWS",
            body={"values": [row_values]},
        ).execute()
    else:
        sheets.spreadsheets().values().update(
            spreadsheetId=RIPPED_LOG_SHEET_ID,
            range=f"'{RIPPED_LOG_SHEET_TAB}'!A{target_row}:U{target_row}",
            valueInputOption="RAW",
            body={"values": [row_values]},
        ).execute()


def _approved_clip_history_from_sheet(video_id: str) -> dict[str, list[dict[str, Any]]]:
    """Return approved rendered and unfinished clips for an exact YouTube ID."""
    import main

    _, _, sheets = main.get_google_services()
    response = sheets.spreadsheets().values().get(
        spreadsheetId=RIPPED_LOG_SHEET_ID,
        range=f"'{RIPPED_LOG_SHEET_TAB}'!A:U",
    ).execute()
    rows = response.get("values", [])
    recovered: dict[tuple[float, float], dict[str, Any]] = {}
    for values in rows[1:]:
        padded = list(values) + [""] * (21 - len(values))
        if str(padded[2]).strip() != video_id:
            continue
        if str(padded[15]).strip().lower() != "approved":
            continue
        render_status = str(padded[19]).strip().lower()
        clip_url = str(padded[18]).strip()
        is_rendered = render_status == "rendered" and bool(clip_url)
        try:
            start = float(padded[9])
            end = float(padded[10])
            duration = float(padded[11]) if str(padded[11]).strip() else end - start
            candidate_number = int(float(padded[8]))
        except (TypeError, ValueError):
            logger.warning("Skipping malformed approved Ripped Shorts row for %s", video_id)
            continue
        recovered[(start, end)] = {
            "start": start,
            "end": end,
            "duration": duration,
            "category": padded[12],
            "transcript": padded[13],
            "reason": padded[14],
            "candidate_number": candidate_number,
            "_sheet_request_id": str(padded[1]).strip(),
            "_reviewed_at": str(padded[16]).strip(),
            "_reviewer_user_id": str(padded[20]).strip(),
            "_render_status": render_status,
            "_clip_url": clip_url,
            "_is_rendered": is_rendered,
        }
    ordered = sorted(recovered.values(), key=lambda item: item["candidate_number"])
    return {
        "rendered": [item for item in ordered if item["_is_rendered"]],
        "unfinished": [item for item in ordered if not item["_is_rendered"]],
    }


def _reviewed_short_history_from_sheet(video_id: str) -> list[dict[str, Any]]:
    """Return distinct reviewed shorts, including approvals and rejections."""
    import main

    _, _, sheets = main.get_google_services()
    response = sheets.spreadsheets().values().get(
        spreadsheetId=RIPPED_LOG_SHEET_ID,
        range=f"'{RIPPED_LOG_SHEET_TAB}'!A:U",
    ).execute()
    rows = response.get("values", [])
    found: dict[tuple[float, float], dict[str, Any]] = {}
    for values in rows[1:]:
        padded = list(values) + [""] * (21 - len(values))
        if str(padded[2]).strip() != video_id:
            continue
        try:
            start, end = float(padded[9]), float(padded[10])
            number = int(float(padded[8]))
        except (TypeError, ValueError):
            continue
        found[(start, end)] = {
            "start": start,
            "end": end,
            "transcript": str(padded[13]).strip(),
            "decision": str(padded[15]).strip().lower(),
            "candidate_number": number,
        }
    return sorted(found.values(), key=lambda item: item["candidate_number"])


def _packaged_short_framework_prompt() -> str:
    """Return the last approved framework snapshot shipped with the service."""
    path = Path(__file__).with_name("ripped_shorts_9x16_framework.txt")
    try:
        value = path.read_text(encoding="utf-8").strip()
        if value:
            return value
    except Exception as exc:
        logger.error("Packaged 9:16 framework unavailable: %s", exc)
    return ""


def _configured_short_framework_prompt() -> str:
    """Prefer the editable Google Doc, but stop retrying permanent permission failures."""
    global _SHORT_FRAMEWORK_LIVE_DISABLED
    global _SHORT_FRAMEWORK_LIVE_DISABLED_REASON
    global _SHORT_FRAMEWORK_LIVE_REFERENCE
    global _SHORT_FRAMEWORK_LIVE_CACHE
    global _SHORT_FRAMEWORK_LIVE_CACHE_AT

    packaged = _packaged_short_framework_prompt()
    cache_seconds = max(
        60,
        int(os.getenv("SHORT_FRAMEWORK_CACHE_SECONDS", "600")),
    )

    with _SHORT_FRAMEWORK_LOCK:
        if _SHORT_FRAMEWORK_LIVE_DISABLED:
            return packaged

        if (
            _SHORT_FRAMEWORK_LIVE_CACHE
            and _SHORT_FRAMEWORK_LIVE_CACHE_AT is not None
            and (
                datetime.now(timezone.utc) - _SHORT_FRAMEWORK_LIVE_CACHE_AT
            ).total_seconds() < cache_seconds
        ):
            return _SHORT_FRAMEWORK_LIVE_CACHE

    try:
        rows = get_rows(RIPPED_LOG_SHEET_ID, "Show Config", "A1:AF1000")
        ripped = next(
            (
                row
                for row in rows
                if str(row.get("show_id") or "").strip().upper() == "RIPPED"
            ),
            None,
        )
        reference = str(
            (ripped or {}).get("ai_prompt")
            or (ripped or {}).get("open_ai_prompt")
            or (ripped or {}).get("prompt")
            or ""
        ).strip()

        if not reference:
            with _SHORT_FRAMEWORK_LOCK:
                _SHORT_FRAMEWORK_LIVE_DISABLED = True
                _SHORT_FRAMEWORK_LIVE_DISABLED_REASON = "missing_prompt_reference"
            logger.warning(
                "RIPPED Show Config has no prompt reference; live framework disabled "
                "for this deployment and packaged approved framework will be used"
            )
            return packaged

        configured = read_google_doc_text(reference).strip()
        if configured:
            with _SHORT_FRAMEWORK_LOCK:
                _SHORT_FRAMEWORK_LIVE_REFERENCE = reference
                _SHORT_FRAMEWORK_LIVE_CACHE = configured
                _SHORT_FRAMEWORK_LIVE_CACHE_AT = datetime.now(timezone.utc)
            logger.info(
                "Loaded live 9:16 editorial framework from Google Docs; "
                "caching for %ss",
                cache_seconds,
            )
            return configured

        with _SHORT_FRAMEWORK_LOCK:
            _SHORT_FRAMEWORK_LIVE_DISABLED = True
            _SHORT_FRAMEWORK_LIVE_DISABLED_REASON = "blank_document"
            _SHORT_FRAMEWORK_LIVE_REFERENCE = reference
        logger.warning(
            "Live 9:16 framework was blank; live framework disabled for this "
            "deployment and packaged approved framework will be used"
        )
    except Exception as exc:
        message = str(exc)
        lowered = message.lower()
        permanent_permission_failure = (
            "403" in lowered
            or "permission_denied" in lowered
            or "does not have permission" in lowered
            or "forbidden" in lowered
        )
        if permanent_permission_failure:
            with _SHORT_FRAMEWORK_LOCK:
                _SHORT_FRAMEWORK_LIVE_DISABLED = True
                _SHORT_FRAMEWORK_LIVE_DISABLED_REASON = message[:500]
            logger.warning(
                "Live 9:16 editorial framework permission denied once; disabling "
                "live Google Doc reads for this deployment and using packaged "
                "approved framework instead"
            )
        else:
            logger.warning(
                "Live 9:16 editorial framework temporarily unavailable; using "
                "packaged approved framework for this attempt: %s",
                exc,
            )

    if not packaged:
        raise RuntimeError(
            "Neither the live Google Doc nor the packaged approved 9:16 framework is available"
        )
    return packaged


def _brand_short_prompt(state: dict[str, Any], include_clip_rules: bool = True) -> str:
    show_id = str(state.get("show_id") or "").strip().upper()
    common = (
        "CONVERSATIONAL CLIP RULES\n"
        "Treat a compelling answer, response, reaction, rebuttal, or exchange as a "
        "first-class Short candidate. Include the question or the shortest necessary "
        "setup when the answer would otherwise be unclear. The final clip must still "
        "open cleanly, make sense to a new viewer, and reach the speaker's complete payoff."
    )
    if not include_clip_rules:
        common = ""  # Horizontal selectors reuse brand identity, not Shorts-specific instructions.
    if show_id == "TCB":
        return (
            common
            + "\nTCB SOURCE CONTEXT\nThis is a Chocolate Botanist appearance or "
            "livestream clip. Favor insightful, intriguing, useful, funny, or memorable "
            "moments that represent the appearance well. Preserve enough source-show "
            "context for later caption attribution."
        )
    if show_id == "TDOG":
        return (
            common
            + "\nTDOG SOURCE CONTEXT\nThis is The Dirt on Gardening. Favor complete "
            "gardening insights, host/guest exchanges, practical answers, stories, "
            "myth corrections, and memorable reactions."
        )
    if show_id == "AGAPE_CHURCH":
        return (
            common
            + "\nAGAPE SOURCE CONTEXT\nFavor complete Christian teaching, motivation, "
            "inspiration, testimony, prayer, and sermon application. Preserve theological "
            "context and never select an isolated line that changes the intended meaning."
        )
    return common


def _short_learning_prompt(video_id: str) -> str:
    """Build weighted approval/rejection learning from the durable Shorts ledger."""
    import main

    _, _, sheets = main.get_google_services()
    response = sheets.spreadsheets().values().get(
        spreadsheetId=RIPPED_LOG_SHEET_ID,
        range=f"'{RIPPED_LOG_SHEET_TAB}'!A:U",
    ).execute()
    rows = response.get("values", [])[1:]
    same_video_types = {
        str((list(values) + [""] * 21)[4]).strip().lower()
        for values in rows
        if str((list(values) + [""] * 21)[2]).strip() == video_id
        and str((list(values) + [""] * 21)[4]).strip()
    }

    examples = []
    category_scores: dict[str, float] = {}
    content_type_scores: dict[str, float] = {}
    total_rows = max(1, len(rows))
    for recency, values in enumerate(rows):
        padded = list(values) + [""] * (21 - len(values))
        decision = str(padded[15]).strip().lower()
        if decision not in {"approved", "rejected"}:
            continue
        transcript = str(padded[13]).strip()
        if not transcript:
            continue

        row_video_id = str(padded[2]).strip()
        content_type = str(padded[4]).strip().lower() or "unknown"
        category = str(padded[12]).strip().lower() or "unknown"

        # Weighted wins/losses:
        # - same video carries the most weight
        # - same content type carries extra weight
        # - newer reviews matter a little more than older ones
        base_weight = 3.0 if row_video_id == video_id else 1.0
        if content_type in same_video_types:
            base_weight += 1.0
        recency_weight = 1.0 + (recency / total_rows)
        weight = round(base_weight * recency_weight, 3)
        signed_weight = weight if decision == "approved" else -weight

        category_scores[category] = category_scores.get(category, 0.0) + signed_weight
        content_type_scores[content_type] = (
            content_type_scores.get(content_type, 0.0) + signed_weight
        )
        examples.append({
            "decision": decision,
            "weight": weight,
            "recency": recency,
            "content_type": content_type,
            "category": category,
            "transcript": transcript[:700],
            "reason": str(padded[14]).strip()[:300],
        })

    examples.sort(key=lambda item: (item["weight"], item["recency"]), reverse=True)
    approved = [item for item in examples if item["decision"] == "approved"][:12]
    rejected = [item for item in examples if item["decision"] == "rejected"][:12]

    def format_examples(label: str, selected: list[dict[str, Any]]) -> str:
        if not selected:
            return f"{label}: none recorded yet"
        lines = [label + ":"]
        for item in selected:
            lines.append(
                f"- weight={item['weight']:.2f} "
                f"type={item['content_type']} category={item['category']} | "
                f"{item['transcript']}"
                + (f" | prior reason={item['reason']}" if item["reason"] else "")
            )
        return "\n".join(lines)

    def format_scores(label: str, scores: dict[str, float]) -> str:
        if not scores:
            return f"{label}: none yet"
        ordered = sorted(scores.items(), key=lambda item: abs(item[1]), reverse=True)[:10]
        return label + ":\n" + "\n".join(
            f"- {name}: {score:+.2f}" for name, score in ordered
        )

    return (
        "LEARNING FROM DEREK'S SHORT REVIEWS\n"
        "Use weighted wins/losses, not simple counts. Positive scores represent patterns "
        "that have been approved more strongly; negative scores represent patterns that "
        "have been rejected more strongly. Same-video reviews and recent reviews carry "
        "more weight. Learn the qualities, not exact wording or timestamps.\n"
        "A candidate must be a complete standalone thought: start at a natural thought "
        "boundary, include the minimum setup needed for context, and end only after the "
        "speaker completes the sentence or payoff. Never cut in mid-sentence or stop "
        "before the thought resolves. Reject generic blurbs, incomplete setups, "
        "context-dependent fragments, and scripture-only readings without interpretation "
        "or application. Require a hook, developed point, and payoff.\n"
        + format_scores("WEIGHTED CATEGORY WINS/LOSSES", category_scores)
        + "\n"
        + format_scores("WEIGHTED CONTENT-TYPE WINS/LOSSES", content_type_scores)
        + "\n"
        + format_examples("HIGH-WEIGHT APPROVED SHORTS", approved)
        + "\n"
        + format_examples("HIGH-WEIGHT REJECTED SHORTS", rejected)
    )


def _safe_log_candidate(*args, **kwargs) -> None:
    try:
        from intelligence_workflow import observe
        observe(args[1], args[0])
    except Exception:
        logger.exception("Could not persist local candidate evidence")
    try:
        _log_candidate_decision(*args, **kwargs)
    except Exception as exc:
        logger.exception("Ripped Shorts decision log failed: %s", exc)



def _preflight_candidates(video: Path, clips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Check the stored transcript; audio is not needed to present candidates."""
    accepted = []
    for clip in clips:
        transcript = str(clip.get("transcript") or "").strip()
        if not transcript or transcript.rstrip("\"”’')]}").rstrip()[-1:] not in (".", "!", "?"):
            logger.warning("RIPPED_PREFLIGHT_REJECT candidate=%s reason=incomplete_transcript", clip.get("candidate_number"))
            continue
        accepted.append(clip)
    return accepted




def _refresh_short_review_message(
    chat_id: str, request_id: str, *, page_number: int | None = None
) -> None:
    """Compatibility entry point: website navigation only; no Telegram review state."""
    _website_navigation(request_id)




def _send_short_confirmation(chat_id: str, request_id: str) -> None:
    """Compatibility entry point: website navigation only; no Telegram review state."""
    _website_navigation(request_id)


def _website_navigation(request_id):
    """All Ripped Shorts review uses the website, including legacy request records."""
    with _LOCK, _telegram_db() as db:
        row=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()
    if not row:
        return False
    state=json.loads(row['state_json'])
    stage='final' if state.get('preview_first_version')==1 or state.get('copy_drafts') else 'shorts' if (state.get('result') or {}).get('segments') else 'highlights'
    from review_navigation import notify_safely
    notify_safely(request_id,stage,'review-ready')
    return True


def _send_candidates(
    chat_id: str, request_id: str, result: dict, *, start_index: int = 0
) -> None:
    """Compatibility entry point: website navigation only; no Telegram review state."""
    _website_navigation(request_id)


def _transcribe(video_path: Path, progress=None) -> list[dict]:
    """Rebuild missing transcripts with overlapping word-timed audio windows."""
    from clip_completion import transcribe_source
    return transcribe_source(video_path, progress)


def _topic_break_suggestions(
    transcript_segments: list[dict], *, semantic_fallback: bool = False, intelligence_context: str = ""
) -> list[dict]:
    """Select semantic 16:9 highlights from the complete timestamped transcript."""
    import time
    started=time.monotonic()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        from selection_specs import SelectorOperationalError
        raise SelectorOperationalError("CONFIGURATION_MISSING", "highlight_selector", field="OPENAI_API_KEY")
    lines = []
    for item in transcript_segments:
        start = float(item.get("start", 0))
        end = float(item.get("end", start + float(item.get("duration", 0))))
        text = str(item.get("text", "")).replace("\n", " ").strip()
        lines.append(f"[{start:.2f}-{end:.2f}] {text}")

    if semantic_fallback:
        minimum = max(180.0, float(os.getenv("TOPIC_FALLBACK_MIN_SECONDS", "180")))
        selection_rules = (
            "The normal long-highlight pass found no usable section. Recover meaningful "
            "semantic sections instead of returning nothing. Identify complete interview "
            "questions with their full answers, follow-up exchanges that stay on one subject, "
            "topic discussions, stories with setup and payoff, explanations, lessons, "
            "arguments or opinions with supporting reasoning, demonstrations, or other "
            "complete standalone conversations. A section may be shorter than a typical "
            "long highlight but should normally be at least "
            f"{minimum:.0f} seconds. This is a minimum only, never a target or maximum. "
            "If one complete subject naturally runs 5, 8, 12, or more minutes, return the "
            "whole coherent section rather than shortening or discarding it. Do not pad with "
            "unrelated material just to reach a duration. Prefer a natural complete section "
            "over an arbitrary block. Return an empty array only when the transcript genuinely "
            "contains no self-contained discussion of that minimum length."
        )
    else:
        minimum = max(
            180.0,
            float(os.getenv("TOPIC_SEGMENT_MIN_SECONDS", "180")),
        )
        selection_rules = (
            "Select the strongest substantial standalone portions for YouTube and Facebook: "
            "a complete point or lesson, meaningful discussion, compelling story, useful "
            "explanation, strong argument or opinion, memorable exchange, focused tangent, "
            "interview question with its complete answer, or connected sequence of ideas. "
            "Do NOT divide the video into arbitrary blocks and do NOT try to cover the full "
            "timeline. Gaps are allowed. Every preferred highlight should be at least "
            f"{minimum:.0f} seconds. Eight minutes is only a loose reference, never a target "
            "or maximum. Select quality over quantity."
        )

    prompt = (
        "You are the 16:9 Highlight Editor for Ripped Shorts. Review the ENTIRE "
        "timestamped transcript before selecting anything.\n\n"
        + selection_rules
        + "\n\nEach highlight must contain its central subject plus the adjoining setup, "
        "supporting explanation, examples, questions and responses, story details, "
        "conclusion, lesson, or payoff needed to understand it. Start at the natural "
        "beginning of the subject, question, or setup and end after the answer, point, "
        "or payoff is complete. Use only exact transcript boundaries. Never cut a sentence, "
        "speaker, example, prayer, declaration, answer, or conclusion. Highlights must be "
        "distinct, non-overlapping, chronological, understandable without the full source, "
        "and strong enough to publish separately.\n\n"
        "Return strict JSON only with analysis plus a segments array. Each segment must "
        "include start, end, duration, title, summary, highlight_type, reason, and score. "
        "highlight_type may be question_answer, discussion, story, explanation, lesson, "
        "argument, opinion, demonstration, tangent, or other. Do not include Markdown or "
        "commentary.\n\nTRANSCRIPT:\n"
        + "\n".join(lines)
        + (_boundary_learning_prompt() if not intelligence_context else "")
        + intelligence_context
    )
    payload = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": [
            {"role": "system", "content": "Return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    from selection_specs import selector_from_response, selector_result, CandidateList, SelectorOperationalError, provider_attempts, retained_provider_response
    timeout = max(180, int(os.getenv("OPENAI_TOPIC_TIMEOUT_SECONDS", "600")))
    provenance_binding={'model':payload['model'],'prompt_sha256':__import__('hashlib').sha256(prompt.encode()).hexdigest()}
    attempts = provider_attempts(2)
    for attempt in range(1, attempts+1):
        try:
            response = retained_provider_response('highlight_selector',provenance_binding) or requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload, timeout=(15, timeout))
        except (requests.Timeout, requests.ConnectionError):
            if attempt == attempts: raise
        else:
            if response.status_code == 200:
                result, envelope, ref = selector_from_response(response, 'highlight_selector',
                    provenance_binding)
                from production_intelligence import prompt_evidence
                provenance = prompt_evidence(payload['model'], prompt, '16:9', usage=envelope.get('usage'),
                    elapsed_seconds=time.monotonic()-started, attempt=attempt)
                provenance['response_evidence_id'] = ref
                for candidate in result['segments']:
                    candidate['selection_provenance'] = provenance
                return CandidateList(result['segments'], result['candidate_errors'])
            status=response.status_code
            error=SelectorOperationalError('AUTHENTICATION_FAILED' if status in (401,403) else
                'PROVIDER_UNAVAILABLE' if status in (408,409,429) or status>=500 else 'PROVIDER_REQUEST_REJECTED',
                'highlight_selector', http_status=status, error_type='HTTPError')
            if status not in (408,409,429) and status<500 or attempt==attempts: raise error
        time.sleep(min(4,2**attempt))
    raise AssertionError('Unreachable provider retry state')


def _build_contiguous_topic_segments(
    transcript_segments: list[dict],
    suggestions: list[dict],
    *,
    minimum_seconds: float | None = None,
) -> list[dict]:
    """Validate selected standalone highlights without forcing full-timeline coverage."""
    import math
    from production_intelligence import normalize_transcript
    from selection_specs import SelectorValidationError
    if transcript_segments:
        try:normalize_transcript(transcript_segments)
        except (ValueError,TypeError,KeyError,OverflowError) as exc:
            error=SelectorValidationError('transcript_contract',field='transcript',original_error_type=type(exc).__name__)
            error.diagnostics['category']='TRANSCRIPT_INTEGRITY_INVALID'
            raise error from None
    ordered = sorted(transcript_segments, key=lambda item: float(item.get("start", 0)))
    if not ordered:
        return []
    minimum = (
        max(180.0, float(minimum_seconds))
        if minimum_seconds is not None
        else max(
            180.0,
            float(os.getenv("TOPIC_SEGMENT_MIN_SECONDS", "180")),
        )
    )
    tolerance = 0.75
    transcript_starts = [float(item.get("start", 0)) for item in ordered]
    transcript_ends = [
        float(item.get("end", float(item.get("start", 0)) + float(item.get("duration", 0))))
        for item in ordered
    ]

    from selection_specs import selector_result, CandidateList, SELECTOR_CONTRACT
    normalized=selector_result({'segments':list(suggestions), 'selector_contract':SELECTOR_CONTRACT,
        'candidate_errors':getattr(suggestions,'candidate_errors',[])})
    candidates = CandidateList(errors=normalized['candidate_errors'])
    for proposal_rank, suggestion in enumerate(normalized['segments'],1):
        score=suggestion['score']
        proposed_start=suggestion['start'];proposed_end=suggestion['end']
        start = min(transcript_starts, key=lambda value: abs(value - proposed_start))
        end = min(transcript_ends, key=lambda value: abs(value - proposed_end))
        if end - start < minimum:
            continue
        included = []
        for item in ordered:
            seg_start = float(item.get("start", 0))
            seg_end = float(
                item.get("end", seg_start + float(item.get("duration", 0)))
            )
            if seg_start >= start - tolerance and seg_end <= end + tolerance:
                included.append(str(item.get("text", "")).strip())
        if not included:
            continue
        candidates.append(
            {
                **suggestion,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(end - start, 3),
                "title": str(suggestion.get("title") or "16:9 Highlight").strip(),
                "summary": str(suggestion.get("summary") or "").strip(),
                "highlight_type": str(
                    suggestion.get("highlight_type") or "other"
                ).strip(),
                "reason": str(suggestion.get("reason") or "").strip(),
                "transcript": " ".join(included),
                "aspect_ratio": "16:9",
                "_selection_score": score or 0,
                "score": score,
                "ai_score_available": suggestion.get("ai_score_available", score is not None),
                "original_ai_rank": suggestion.get("original_ai_rank",proposal_rank),
                "selection_provenance": suggestion.get('selection_provenance') or {},
            }
        )

    # Prefer the strongest non-overlapping candidates, then restore chronology.
    ranked = sorted(
        candidates,
        key=lambda item: (item["_selection_score"], item["duration"]),
        reverse=True,
    )
    selected = []
    for candidate in ranked:
        if any(
            candidate["start"] < existing["end"]
            and candidate["end"] > existing["start"]
            for existing in selected
        ):
            continue
        selected.append(candidate)
    selected.sort(key=lambda item: item["start"])
    for index, item in enumerate(selected, 1):
        item.pop("_selection_score", None)
        item["segment_number"] = index
    return CandidateList(selected, candidates.candidate_errors)




def _refresh_topic_review(
    chat_id: str, request_id: str, *, index: int | None = None
) -> None:
    """Compatibility entry point: website navigation only; no Telegram review state."""
    _website_navigation(request_id)


def _send_topic_candidates(
    chat_id: str, request_id: str, topic_result: dict
) -> None:
    """Compatibility entry point: website navigation only; no Telegram review state."""
    _website_navigation(request_id)


def _process_topics(
    request_id: str,
    state: dict[str, Any],
    chat_id: str,
    video_id: str,
    video: Path,
    segments: list[dict],
    reused: bool,
) -> dict[str, Any]:
    send(
        chat_id,
        "📺 The 9:16 Shorts review is confirmed. Selecting the strongest standalone "
        "16:9 highlights now. Gaps are allowed; every highlight must be at least "
        "three minutes and contain a complete point, discussion, or story.",
    )
    if not state.get("source_intelligence") and str(state.get("show_id") or "").upper() in {"TCB","TDOG"}:
        from intelligence_workflow import prepare
        mapping=prepare(state,segments)
        state['source_intelligence']={'map_id':mapping['map_id'],'version':'source-intelligence-v1'}
    if state.get("source_intelligence"):
        from intelligence_workflow import prepared_highlights
        topic_result = prepared_highlights(state, segments, video)
        topics = topic_result["segments"]
        state.update(video_path=str(video), source_reused=reused, topic_result=topic_result,
                     topic_reviews=state.get("topic_reviews") or {}, topic_stage="awaiting_review" if topics else "not_eligible")
        _save(request_id, "awaiting_review" if topics else "processing", state)
        if state.get('review_interface')=='website' and str(state.get('show_id') or '').upper() in {'TCB','TDOG'}:
            __import__('render_recovery').start_preview_pipeline(request_id,video)
        elif topics:
            _send_topic_candidates(chat_id, request_id, topic_result)
        return state
    suggestions = _topic_break_suggestions(segments)
    topics = _build_contiguous_topic_segments(segments, suggestions)
    topics = _preflight_candidates(video, topics)
    selection_mode = "preferred_3min_semantic_highlights"

    if not topics:
        fallback_minimum = max(
            180.0,
            float(os.getenv("TOPIC_FALLBACK_MIN_SECONDS", "180")),
        )
        logger.warning(
            "16:9 preferred pass returned no usable highlights; "
            "running semantic fallback request_id=%s minimum_seconds=%s",
            request_id,
            fallback_minimum,
        )
        fallback_suggestions = _topic_break_suggestions(
            segments, semantic_fallback=True
        )
        topics = _build_contiguous_topic_segments(
            segments,
            fallback_suggestions,
            minimum_seconds=fallback_minimum,
        )
        topics = _preflight_candidates(video, topics)
        selection_mode = "semantic_fallback"

    if not topics:
        send(
            chat_id,
            "ℹ️ I checked both the substantial-highlight pass and the semantic "
            "question/topic fallback, but did not find a complete standalone 16:9 "
            "section that passed the transcript-boundary checks.",
        )
    topic_result = {"segments": topics, "selection": selection_mode}
    state.update(
        {
            "video_path": str(video),
            "source_reused": reused,
            "topic_result": topic_result,
            "topic_reviews": state.get("topic_reviews") or {},
            "topic_stage": "awaiting_review" if topics else "not_eligible",
        }
    )
    _save(request_id, "awaiting_review" if topics else "processing", state)
    if topics:
        _send_topic_candidates(chat_id, request_id, topic_result)
    return state


def _start_16_9_after_confirmation(request_id: str, chat_id: str) -> None:
    try:
        with _LOCK, _telegram_db() as db:
            row = db.execute(
                "SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)
            ).fetchone()
        if not row:
            raise RuntimeError(f"Ripped Shorts request not found: {request_id}")
        state = json.loads(row["state_json"])
        transcript_segments = state.get("topic_source_segments") or []
        video_path = Path(str(state.get("video_path") or ""))
        if not transcript_segments or not video_path.is_file():
            raise RuntimeError(
                "The saved source for 16:9 highlights is unavailable. Send /retry "
                f"{request_id} to restore the source."
            )
        parsed = state.get("parsed") or {}
        video_id = str(parsed.get("video_id") or parsed.get("drive_ids", [request_id])[0])
        _process_topics(
            request_id,
            state,
            chat_id,
            video_id,
            video_path,
            transcript_segments,
            bool(state.get("source_reused")),
        )
    except Exception as exc:
        logger.exception("16:9 highlight analysis failed after Shorts confirmation")
        with _LOCK, _telegram_db() as db:
            row = db.execute(
                "SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)
            ).fetchone()
            if row:
                state = json.loads(row["state_json"])
                state["topic_stage"] = "failed"
                state["topic_error"] = str(exc)
                db.execute(
                    "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
                    (json.dumps(state), now(), request_id),
                )
        send(
            chat_id,
            f"❌ 16:9 highlight analysis failed\nJob ID: {request_id}\n"
            f"{str(exc)[:1200]}",
        )


@durable_job("process")
def _process(request_id: str) -> None:
    logger.info("Ripped Shorts job starting request_id=%s", request_id)
    snapshot = _ensure_storage_headroom()
    hard_floor = max(
        128 * 1024 * 1024,
        int(os.getenv("HARD_LOCAL_FREE_BYTES", str(256 * 1024 * 1024))),
    )
    if snapshot["free_bytes"] < hard_floor:
        logger.error(
            "RIPPED_PROCESS_PAUSED_STORAGE request_id=%s free_bytes=%s hard_floor=%s",
            request_id,
            snapshot["free_bytes"],
            hard_floor,
        )
        return
    with _LOCK, _telegram_db() as db:
        row = db.execute("SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)).fetchone()
    if not row:
        logger.error("Ripped Shorts job missing from database request_id=%s", request_id)
        return
    state, chat_id = json.loads(row["state_json"]), row["chat_id"]
    status = str(row["status"] or "").lower()
    stage = str(state.get("stage") or status).lower()
    if status in _TERMINAL_JOB_STAGES or stage in _TERMINAL_JOB_STAGES or state.get("superseded_by_request_id"):
        logger.info(
            "RIPPED_PROCESS_SKIP_TERMINAL request_id=%s status=%s stage=%s superseded_by=%s",
            request_id,
            status,
            stage,
            state.get("superseded_by_request_id") or "",
        )
        return

    if _resume_saved_copy_review(row):
        return

    if (state.get('review_interface')=='website' and str(state.get('show_id') or '').upper() in {'TCB','TDOG'}
            and not state.get('force_rerip') and (state.get('result') or state.get('topic_result'))):
        from render_recovery import start_preview_pipeline, RenderReviewRequired
        proof=state.get('source_validation') or {}
        source=Path(str(state.get('video_path') or ''))
        if proof.get('status')!='verified' or proof.get('request_id')!=request_id or not source.is_file():
            raise RenderReviewRequired('Saved candidates require their existing verified retained source; ingestion was not restarted')
        start_preview_pipeline(request_id,source)
        return

    parsed = state.get("parsed") or {}
    video_id_for_guard = str(parsed.get("video_id") or "").strip()
    if video_id_for_guard:
        with _LOCK, _telegram_db() as db:
            peers = db.execute(
                "SELECT request_id,status,state_json,updated_at FROM telegram_requests "
                "WHERE request_id<>? ORDER BY updated_at DESC",
                (request_id,),
            ).fetchall()
        for peer in peers:
            peer_state = json.loads(peer["state_json"])
            peer_status = str(peer["status"] or "").lower()
            peer_stage = str(peer_state.get("stage") or peer_status).lower()
            peer_video_id = str((peer_state.get("parsed") or {}).get("video_id") or "").strip()
            if peer_video_id != video_id_for_guard:
                continue
            if peer_status in _TERMINAL_JOB_STAGES or peer_stage in _TERMINAL_JOB_STAGES:
                continue
            if str(peer["updated_at"] or "") > str(row["updated_at"] or ""):
                logger.warning(
                    "RIPPED_PROCESS_SKIP_OLDER_DUPLICATE request_id=%s newer_request_id=%s video_id=%s",
                    request_id,
                    peer["request_id"],
                    video_id_for_guard,
                )
                return
            break
    try:
        state["rebuild_in_progress"] = True
        _save(request_id, "processing", {**state, "stage": "source_resolution", "rebuild_in_progress": True})
        send(chat_id, f"⬇️ Retrieving source\nJob ID: {request_id}")
        work = SOURCE_DIR / f"telegram-{request_id}"
        work.mkdir(parents=True, exist_ok=True)
        retained_validation = None
        if row["source_kind"] == "drive":
            ids = state["parsed"]["drive_ids"]
            video_id = ids[0]
            meta = drive_metadata(video_id)
            state["vid_title"] = _drive_vid_title(meta)
            video = download_drive(video_id, work / "source-video.mp4", meta)
            if len(ids) > 1:
                transcript_meta = drive_metadata(ids[1])
                transcript_path = download_drive(ids[1], work / "source-transcript", transcript_meta)
                from audio_master_handoff import parse_transcript
                segments = parse_transcript(transcript_path)
                for item in segments:
                    item["duration"] = item["end"] - item["start"]
            else:
                send(chat_id, "📝 No transcript link supplied; transcribing the Drive video.")
                segments = _transcribe(video, progress=lambda message: send(chat_id, message))
            reused = True
        else:
            parsed = state["parsed"]
            video_id = parsed["video_id"]
            retained_job_id = state.get('retained_audio_master_job_id') or (state.get('audio_master_ingest') or {}).get('job_id')
            local_cache=None
            local=Path(str(state.get('video_path') or ''))
            if local.is_file() and local.resolve()==(work/f'{video_id}-source.mp4').resolve():
                from source_ingestion import verify_youtube_source
                retained_validation=verify_youtube_source(local,video_id,parsed['source_value'],
                    request_id=request_id,audio_master_job_id=retained_job_id,brand_id=state.get('show_id'),
                    test_run_id=(state.get('workflow_test') or {}).get('test_run_id'))
                saved=state.get('topic_source_segments') or []
                if saved and (state.get('source_validation') or {}).get('source_sha256')!=retained_validation['source_sha256']:
                    raise ValueError('Retained transcript source revision mismatch; evidence preserved')
                local_cache={'video_path':local,'segments':saved,'sermon_boundary':state.get('sermon_boundary')}
            if retained_job_id and ((work / f'{video_id}-source.mp4').is_file() or state.get('retained_audio_master_job_id')):
                from source_ingestion import verify_youtube_source
                retained_validation = retained_validation or verify_youtube_source(work / f'{video_id}-source.mp4',
                    video_id, parsed['source_value'], request_id=request_id,
                    audio_master_job_id=retained_job_id, brand_id=state.get('show_id'),
                    test_run_id=(state.get('workflow_test') or {}).get('test_run_id'), retained_only=True)
            if not state.get('vid_title'):
                try:
                    state['vid_title']=_youtube_vid_title(parsed['source_value'])
                except (requests.RequestException,RuntimeError) as exc:
                    state['vid_title']='YouTube '+video_id
                    state['source_title_pending']=True
                    logger.warning('Optional source title unavailable error_type=%s',type(exc).__name__)
            boundary = None
            cache = {"video_path": None, "segments": [], "sermon_boundary": None}
            try:
                if local_cache:
                    cache=local_cache
                elif retained_validation:
                    cache = {'video_path':work / f'{video_id}-source.mp4', 'sermon_boundary':None,
                        'segments':__import__('source_ingestion')._segments_from_json(json.loads(Path(retained_validation['transcript_path']).read_text(encoding='utf-8')))}
                    state['audio_master_ingest'] = {'job_id':retained_job_id, 'status':'reused_verified',
                        'checkpoints':retained_validation['checkpoints']}
                    state['source_validation'] = retained_validation
                    _save(request_id, 'processing', {**state, 'stage':'retained_source_verified'})
                    send(chat_id, '✅ Reusing authenticated Audio Master source and timed transcript; no source download or transcription needed.')
                else:
                    send(chat_id, f"🔎 Checking Google Drive for existing files containing YouTube ID {video_id}.")
                    cache = reuse_from_drive(video_id, work)
            except Exception as cache_error:
                if retained_validation:
                    raise
                state.setdefault("warnings", []).append(f"Drive cache lookup failed: {cache_error}")

            reusable = _reusable_youtube_job(video_id)
            video = cache.get("video_path")
            segments = cache.get("segments") or []
            boundary = cache.get("sermon_boundary")
            reused = bool(video or segments)
            if reusable:
                video = video or reusable["video_path"]
                segments = segments or _segments(reusable["transcript_path"])
                reused = True
            # A partial transcript cache still needs the normal Audio Master
            # missing-assets path. The existing direct backup runs only if that
            # path cannot provide media; do not abort before reaching it.
            if local_cache and not segments:
                # Existing audio-hash speech receipts avoid repeated provider
                # transcription after an interrupted later stage.
                segments=_transcribe(video,progress=lambda message:send(chat_id,message))
            if not video or not segments:
                missing = []
                if not video:
                    missing.append("source video")
                if not segments:
                    missing.append("timed transcript")
                send(
                    chat_id,
                    "🎧 Drive cache is missing "
                    + " and ".join(missing)
                    + ". Preparing the reusable video and transcript now.",
                )
                try:
                    audio_master_result = ingest_with_audio_master(
                        video_id,
                        parsed["source_value"],
                        progress=lambda message: send(chat_id, message),
                        workflow_context=__import__("workflow_test_status").context(request_id,state),
                    )
                    from source_ingestion import reuse_audio_master_result
                    exact_assets = reuse_audio_master_result(audio_master_result, video_id, work)
                    video = exact_assets.get("video_path") or video
                    segments = exact_assets.get("segments") or segments
                    state["audio_master_ingest"] = {
                        "job_id": audio_master_result.get("job_id"),
                        "status": audio_master_result.get("status"),
                        "skip_metadata_podhome": audio_master_result.get("skip_metadata_podhome"),
                        "checkpoints": audio_master_result.get("checkpoints"),
                    }
                except Exception as audio_master_error:
                    partial = getattr(audio_master_error, "result", None)
                    if partial:
                        from source_ingestion import reuse_audio_master_result
                        try:
                            retained = reuse_audio_master_result(partial, video_id, work)
                            video = retained.get("video_path") or video
                            segments = retained.get("segments") or segments
                        except Exception as artifact_error:
                            state.setdefault("warnings", []).append(f"Retained artifact access failed: {type(artifact_error).__name__}")
                    # Audio Master is a cache accelerator, not a single point of
                    # failure. Its retained-video path can fail independently
                    # while Ripped Shorts can still download/transcribe directly.
                    state["audio_master_ingest"] = {
                        "status": "fallback_to_ripped_shorts",
                        "job_id": partial.get("job_id") if partial else None,
                        "error_class": partial.get("error_class") if partial else None,
                        "upstream_status": partial.get("status") if partial else None,
                        "checkpoints": partial.get('checkpoints') if partial else (state.get('audio_master_ingest') or {}).get('checkpoints'),
                        "source_video": partial.get('source_video') if partial else (state.get('audio_master_ingest') or {}).get('source_video'),
                        "error": str(audio_master_error),
                    }
                    state.setdefault("warnings", []).append(
                        f"Audio Master ingestion incomplete; preserving completed artifacts before fallback: {audio_master_error}"
                    )
                    logger.warning(
                        "Audio Master ingestion incomplete; preserving artifacts and recovering missing lanes "
                        "request_id=%s video_id=%s error=%s",
                        request_id,
                        video_id,
                        audio_master_error,
                    )
                    send(
                        chat_id,
                        "⚠️ Audio Master did not complete both reusable assets. "
                        "Ripped Shorts is keeping completed files and recovering only what is missing.",
                    )

                # Persist the acquisition result before any independent fallback can fail.
                _save(request_id, "processing", {**state, "stage": "source_resolution"})
                try:
                    cache = reuse_from_drive(video_id, work) if not video or not segments else {"video_path":video,"segments":segments}
                except Exception as cache_error:
                    cache = {"video_path": None, "segments": [], "sermon_boundary": None}
                    state.setdefault("warnings", []).append(
                        f"Post-ingest Drive cache lookup failed: {cache_error}"
                    )
                video = cache.get("video_path") or video
                segments = cache.get("segments") or segments
                boundary = cache.get("sermon_boundary") or boundary

                if not video:
                    send(chat_id, "⬇️ Downloading the YouTube video with the Ripped Shorts backup path.")
                    video = download_youtube_resilient(video_id, parsed["source_value"], work)
                    reused = False
                state['video_path']=str(video)
                _save(request_id,'processing',{**state,'stage':'source_verification'})
                from source_ingestion import verify_youtube_source
                retained_validation=retained_validation or verify_youtube_source(video,video_id,parsed['source_value'],
                    request_id=request_id,audio_master_job_id=(state.get('audio_master_ingest') or {}).get('job_id'),
                    brand_id=state.get('show_id'),test_run_id=(state.get('workflow_test') or {}).get('test_run_id'))
                state['source_validation']=retained_validation
                _save(request_id,'processing',{**state,'stage':'source_ready'})
                if not segments:
                    send(chat_id, "📝 Creating the timed transcript with the Ripped Shorts backup path.")
                    segments = _transcribe(video, progress=lambda message: send(chat_id, message))
                    reused = False
                if not video or not segments:
                    raise RuntimeError(
                        "Neither Audio Master, Drive cache, nor the direct Ripped Shorts fallback "
                        f"produced a usable video and timed transcript for YouTube ID {video_id}."
                    )
                reused = bool(reused or cache.get("video_path") or cache.get("segments"))

            if boundary:
                segments = restrict_to_boundary(segments, boundary)
                state["sermon_boundary"] = boundary
                send(
                    chat_id,
                    f"✂️ Reusing approved sermon boundary: {_timecode(boundary['start'])}–{_timecode(boundary['end'])}.",
                )

        # Validate every intake/cache route before admitting transcript evidence.
        # Keep the retained input intact on failure; recovery reuses measured words.
        from transcript_timing import normalize_transcript as validate_transcript
        transcript_contract=validate_transcript(segments,
            duration=(retained_validation or state.get('source_validation') or {}).get('duration'),
            source_id=video_id,
            source_sha256=(retained_validation or state.get('source_validation') or {}).get('source_sha256'),
            origin='request_intake')
        segments=transcript_contract['segments']
        prior_hold=state.pop('transcript_integrity_hold',None)
        if prior_hold or any(r.get('kind')=='measured_word_unit_reassembly' for r in transcript_contract['diagnostics']['repairs']):
            history=state.setdefault('transcript_recovery_history',[])
            if not any(e.get('input_revision')==transcript_contract['input_revision'] for e in history):
                history.append(dict(input_revision=transcript_contract['input_revision'],
                    transcript_revision=transcript_contract['transcript_revision'],
                    contract_version=transcript_contract['contract_version'],prior_hold=prior_hold,
                    prior_error_type=state.get('error_type'),observed_at=now(),
                    recovery='validated_retained_evidence'))
        state['transcript_contract']={key:value for key,value in transcript_contract.items() if key!='segments'}
        # Preserve source and transcript before later analysis, Drive or
        # notification work can fail. The mandatory source gate stays below.
        state.update(video_path=str(video),topic_source_segments=segments)
        if retained_validation:
            state['source_validation']=retained_validation
        _save(request_id,'processing',{**state,'stage':'source_verification'})
        if row["source_kind"] == "youtube":
            from source_ingestion import verify_youtube_source
            state["source_validation"] = retained_validation or verify_youtube_source(
                video, video_id, parsed["source_value"], request_id=request_id,
                audio_master_job_id=(state.get('audio_master_ingest') or {}).get('job_id'),
                brand_id=state.get('show_id'),
                test_run_id=(state.get('workflow_test') or {}).get('test_run_id'))
            state["youtube_channel_id"] = state["source_validation"].get("source_channel_id") or state.get("youtube_channel_id") or ""
            if state.get('source_title_pending') and state['source_validation'].get('source_title'):
                state['vid_title']=state['source_validation']['source_title']
                state.pop('source_title_pending',None)
            state["transcript_evidence"] = {'timed_segments':len(segments),
                'speech_evidence':bool(segments) and all(str(seg.get('text') or '').strip() and float(seg.get('duration') or (float(seg.get('end') or 0)-float(seg.get('start') or 0)))>0 for seg in segments),
                'word_count':sum(len(seg.get('words') or []) for seg in segments),
                'audio_master_job_id':(state.get('audio_master_ingest') or {}).get('job_id'), 'observed_at':now()}
            _save(request_id, "processing", {**state, "stage":"source_validated"})
        if state.get('review_interface')=='website':
            state.update(video_path=str(video),topic_source_segments=segments)
        if row["mode"] == "topics":
            _process_topics(
                request_id,
                state,
                chat_id,
                video_id,
                video,
                segments,
                reused,
            )
            return
        if row["mode"] == "both":
            state.update(
                {
                    "video_path": str(video),
                    "source_reused": reused,
                    "topic_source_segments": segments,
                    "topic_stage": None,
                }
            )

        force_rerip = bool(state.get("force_rerip"))
        reuse_existing = bool(state.get("reuse_existing"))
        approved_clips: list[dict[str, Any]] = []
        rendered_clips: list[dict[str, Any]] = []
        prior_shorts: list[dict[str, Any]] = []
        if row["source_kind"] == "youtube":
            approval_history = _approved_clip_history_from_sheet(video_id)
            approved_clips = approval_history["unfinished"]
            rendered_clips = approval_history["rendered"]
            if state.get('review_interface')=='website':
                approved_clips=[]  # Historical approvals are not this new request's selections.
                rendered_clips=[]
            prior_shorts = _reviewed_short_history_from_sheet(video_id)
            if force_rerip:
                # A re-rip is a fresh editorial pass; old approvals are learning
                # examples, not automatic render instructions.
                approved_clips = []

            # Ten reviewed shorts is enough history to treat this ID as already
            # discovered. Below ten, search again for additional distinct shorts.
            if reuse_existing or (len(prior_shorts) >= 10 and not force_rerip and str(state.get("show_id") or "").upper() not in {"TCB","TDOG"}):
                if approved_clips:
                    reviews = {
                        str(index): {
                            "status": "queued",
                            "reviewed_at": clip.get("_reviewed_at") or now(),
                            "user_id": clip.get("_reviewer_user_id", ""),
                            "recovered_from_sheet": True,
                        }
                        for index, clip in enumerate(approved_clips)
                    }
                    recovered_result = {
                        "analysis": {
                            "content_type": "",
                            "main_theme": "",
                            "key_ideas": [],
                            "keywords": [],
                        },
                        "segments": approved_clips,
                    }
                    recovered_state = {
                        **state,
                        "stage": "awaiting_review",
                        "rebuild_in_progress": False,
                        "video_path": str(video),
                        "source_reused": reused,
                        "result": recovered_result,
                        "candidate_reviews": reviews,
                        "recovered_approvals_from_sheet": True,
                    }
                    _save(request_id, "awaiting_review", recovered_state)
                    send(
                        chat_id,
                        f"♻️ Recovered {len(approved_clips)} approved unfinished short(s) "
                        f"for YouTube ID {video_id}. Rendering only those shorts now.",
                    )
                    for index in range(len(approved_clips)):
                        _submit_render("short", request_id, index, chat_id)
                    _send_short_confirmation(chat_id, request_id)
                    return
                if rendered_clips or reuse_existing:
                    import main

                    durable = main.list_existing_rendered_assets(
                        video_id, _state_vid_title(state)
                    )
                    sheet_by_number = {
                        int(clip.get("candidate_number") or 0): clip
                        for clip in rendered_clips
                    }
                    recovered_shorts = []
                    short_reviews = {}
                    for index, asset in enumerate(durable.get("clips") or []):
                        number = int(asset["candidate_number"])
                        learned = sheet_by_number.get(number, {})
                        recovered_shorts.append(
                            {
                                **learned,
                                "candidate_number": number,
                                "clip_url": asset["clip_url"],
                            }
                        )
                        short_reviews[str(index)] = {
                            "status": "rendered",
                            "clip_url": asset["clip_url"],
                            "folder_id": asset.get("folder_id"),
                            "recovered_from_drive": True,
                        }

                    recovered_highlights = []
                    topic_reviews = {}
                    for index, asset in enumerate(durable.get("highlights") or []):
                        recovered_highlights.append(
                            {
                                "title": asset.get("title") or f"Highlight {index + 1}",
                                "summary": "",
                                "transcript": "",
                                "duration": 0,
                            }
                        )
                        topic_reviews[str(index)] = {
                            "status": "rendered",
                            "segment_url": asset["segment_url"],
                            "folder_id": asset.get("folder_id"),
                            "recovered_from_drive": True,
                        }

                    recovered_state = {
                        **state,
                        "stage": "already_rendered",
                        "video_path": str(video),
                        "source_reused": reused,
                        "result": {
                            "analysis": {
                                "content_type": "",
                                "main_theme": "",
                                "key_ideas": [],
                                "keywords": [],
                            },
                            "segments": recovered_shorts,
                        },
                        "candidate_reviews": short_reviews,
                        "topic_result": {
                            "segments": recovered_highlights,
                            "selection": "recovered_from_drive",
                        },
                        "topic_reviews": topic_reviews,
                        "topic_stage": (
                            "already_rendered" if recovered_highlights else "not_found"
                        ),
                        "recovered_renders_from_drive": True,
                    }
                    _save(request_id, "already_rendered", recovered_state)
                    send(
                        chat_id,
                        f"✅ Recovered {len(recovered_shorts)} rendered Short(s) and "
                        f"{len(recovered_highlights)} rendered 16:9 highlight(s) from "
                        "the existing Vid Title folder. GPT selection was not run again.",
                    )
                    _send_short_confirmation(chat_id, request_id)
                    return

        prior_count = len(prior_shorts)
        needed = 20 if force_rerip else max(1, 20 - prior_count)
        _save(
            request_id,
            "selecting",
            {
                **state,
                "stage": "selection",
                "video_path": str(video),
                "source_reused": reused,
            },
        )
        if force_rerip:
            send(
                chat_id,
                f"🧠 Re-ripping YouTube ID {video_id}. Selecting a fresh set of up "
                "to 20 Shorts using your approval and rejection history.",
            )
        elif prior_count:
            send(
                chat_id,
                f"🧠 Only {prior_count} previously reviewed short(s) were found for "
                f"{video_id}. Searching again for additional distinct complete shorts.",
            )
        else:
            send(
                chat_id,
                "🧠 Reviewing the full eligible transcript and targeting approximately "
                "all distinct quality-qualified complete shorts.",
            )
        import main
        enriched = [
            {**item, "video_id": state["parsed"].get("video_id", "drive-source")}
            for item in segments
        ]
        learning_prompt = ("" if str(state.get("show_id") or "").upper() in {"TCB","TDOG"} else _short_learning_prompt(video_id if row["source_kind"] == "youtube" else ""))
        prior_summary = "\n".join(
            f"- {item['start']:.2f}-{item['end']:.2f}: {item.get('transcript', '')}"
            for item in prior_shorts
        )
        if force_rerip:
            supplemental = (
                "Perform a fresh re-rip and select up to 20 of the strongest Shorts. "
                "Previously approved Shorts may be selected again if they remain among "
                "the best. Never select a previously rejected complete Short again.\n"
                + learning_prompt
                + (f"\nSAME-VIDEO REVIEW HISTORY:\n{prior_summary[:12000]}" if prior_summary else "")
            )
        elif prior_shorts:
            supplemental = (
                f"Find up to {needed} ADDITIONAL distinct Shorts. Do not repeat any "
                "previous complete thought, lesson, payoff, or transcript. Time overlap "
                "is allowed only when the new Short is materially different.\n"
                + learning_prompt
                + f"\nPREVIOUSLY REVIEWED SHORTS:\n{prior_summary[:12000]}"
            )
        else:
            supplemental = learning_prompt
        if str(state.get("show_id") or "").upper() in {"TCB","TDOG"}:
            supplemental = ("Find all distinct, quality-qualified complete thoughts across the full source. "
                "There is no prescribed clip count. Shorts may come from any topic, independently of highlights. "
                "Previously suggested or approved clips remain eligible when they meet the current quality standards; do not force novelty. " + learning_prompt)
        framework_prompt = _configured_short_framework_prompt()
        prompt_layers = [
            text
            for text in (
                framework_prompt,
                _brand_short_prompt(state),
                supplemental,
            )
            if str(text or "").strip()
        ]
        if str(state.get("show_id") or "").upper() in {"TCB", "TDOG"}:
            from intelligence_workflow import start, shorts_for_review
            short_future, mapping = start(state, enriched, video, "\n\n".join(prompt_layers))
            _save(request_id, "selecting", {**state, "stage":"parallel_format_analysis"})
            result = shorts_for_review(state, short_future, enriched, video)
        else:
            result = main.call_openai_for_clips(enriched, "\n\n".join(prompt_layers))
        if not __import__('intelligence_workflow').sentence_first(state):
            result = validate_complete_candidates(result, enriched, maximum=None if state.get('source_intelligence') else 20)
        excluded_history = (
            [item for item in prior_shorts if item.get("decision") == "rejected"]
            if force_rerip
            else prior_shorts
        )
        prior_texts = {
            " ".join(str(item.get("transcript", "")).lower().split())
            for item in excluded_history
            if item.get("transcript")
        }
        new_segments = [
            clip
            for clip in result.get("segments", [])
            if " ".join(str(clip.get("transcript", "")).lower().split())
            not in prior_texts
        ]
        new_segments = select_non_overlapping(
            new_segments, limit=len(new_segments) if state.get("source_intelligence") else needed, allow_overlap=True
        )
        next_number = max(
            [int(item.get("candidate_number") or 0) for item in prior_shorts] or [0]
        ) + 1
        for offset, clip in enumerate(new_segments):
            clip["candidate_number"] = next_number + offset

        if not __import__('intelligence_workflow').sentence_first(state):
            new_segments = _preflight_candidates(video, new_segments)
        combined = approved_clips + new_segments
        result["segments"] = combined
        reviews = {
            str(index): {
                "status": "queued",
                "reviewed_at": clip.get("_reviewed_at") or now(),
                "user_id": clip.get("_reviewer_user_id", ""),
                "recovered_from_sheet": True,
            }
            for index, clip in enumerate(approved_clips)
        }
        final_state = {
            **state,
            "stage": "awaiting_review",
            "rebuild_in_progress": False,
            "video_path": str(video),
            "source_reused": reused,
            "result": result,
            "candidate_reviews": reviews,
        }
        _save(request_id, "awaiting_review", final_state)
        if (final_state.get('review_interface')=='website'
                and str(final_state.get('show_id') or '').upper() in {'TCB','TDOG'}
                and not approved_clips):
            __import__('render_recovery').start_preview_pipeline(request_id,video)
            return  # Existing encoded previews, then website selection; no Telegram votes.
        if (os.getenv('RIPPED_PREVIEW_FIRST_ENABLED','false').lower()=='true'
                and str(state.get('show_id') or '').upper() in {'TCB','TDOG'} and not approved_clips):
            __import__('render_recovery').start_preview_pipeline(request_id,video)
            return  # Telegram navigates to the existing website; it does not select.
        if approved_clips:
            send(
                chat_id,
                f"♻️ Resuming {len(approved_clips)} previously approved unfinished "
                "short(s) while presenting additional shorts for review.",
            )
            for index in range(len(approved_clips)):
                _submit_render("short", request_id, index, chat_id)
        _send_candidates(
            chat_id, request_id, result, start_index=len(approved_clips)
        )
    except Exception as exc:
        logger.exception("Ripped Shorts processing failed request_id=%s", request_id)
        # Never replace a durable candidate set with the older pre-result state
        # merely because Telegram could not deliver all review messages.
        with _LOCK, _telegram_db() as db:
            latest_row = db.execute(
                "SELECT state_json FROM telegram_requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
        latest_state = json.loads(latest_row["state_json"]) if latest_row else state
        if getattr(exc,'analysis_id',None):
            latest_state['source_intelligence']={'map_id':exc.analysis_id.split(':')[0],
                'analysis_id':exc.analysis_id,'version':'source-intelligence-v1'}
        from production_intelligence import hold_analysis_failure
        validation_held = hold_analysis_failure(latest_state, exc)
        candidates_exist = bool(
            (latest_state.get("result") or {}).get("segments")
        )
        from transcript_timing import TranscriptTimingError
        from clip_completion import TimingReviewRequired
        timing_held=isinstance(exc,(TranscriptTimingError,TimingReviewRequired))
        if timing_held:
            latest_state.update(stage='transcript_integrity_blocked',retryable=False,
                rebuild_in_progress=False,error_type=type(exc).__name__,
                error='Transcript integrity requires evidence-supported recovery',
                transcript_integrity_hold={**exc.diagnostics,
                    'transcript_revision':__import__('transcript_timing').transcript_revision(
                        latest_state.get('topic_source_segments') or locals().get('segments') or []),
                    'origin':(latest_state.get('transcript_contract') or {}).get('origin','request_intake')})
            _save(request_id,'transcript_integrity_blocked',latest_state)
            failure_text=(f'⏸ Transcript validation held\nJob ID: {request_id}\n'
                'Completed source media and transcript evidence are preserved. '
                'Unchanged automatic retries are disabled; retained evidence must be reconciled.')
        elif validation_held:
            _save(request_id, 'awaiting_topic_map_review', latest_state)
            failure_text = (
                f'⏸ Source-map validation held\nJob ID: {request_id}\n'
                'Sanitized diagnostics are saved. Explicit review and recovery authorization '
                'are required; automatic retries are disabled. Existing work is preserved.'
            )
        elif candidates_exist:
            latest_state["notification_error"] = str(exc)
            latest_state["notification_retryable"] = True
            latest_state["stage"] = "awaiting_review"
            _save(request_id, "awaiting_review", latest_state)
            failure_text = (
                f"⚠️ Candidate review delivery was interrupted\nJob ID: {request_id}\n"
                f"{str(exc)[:1200]}\n\nYour candidates remain saved. "
                f"Send /retry {request_id} to resend the review."
            )
        else:
            latest_state.update(
                {
                    "stage": "error",
                    "rebuild_in_progress": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "retryable": True,
                }
            )
            _save(request_id, "error", latest_state)
            failure_text = (
                f"❌ Processing failed\nJob ID: {request_id}\n{str(exc)[:1500]}"
                f"\n\nSend /retry {request_id} to try again."
            )
        try:
            send(chat_id, failure_text)
            if not validation_held and not timing_held and latest_state.get('source_intelligence') and row['mode']=='both' and latest_state.get('topic_source_segments'):
                send(chat_id,'The format analysis failure is preserved. You may retry it explicitly or continue to the independently saved 16:9 review; no clips are selected automatically.')
                _send_short_confirmation(chat_id,request_id)
        except Exception:
            logger.exception(
                "Could not deliver Ripped Shorts processing failure notice request_id=%s",
                request_id,
            )




def _latest_editable_request(chat_id: str, user_id: str) -> sqlite3.Row | None:
    """Return the newest request that currently has reviewable sections."""
    with _LOCK, _telegram_db() as db:
        rows = db.execute(
            "SELECT * FROM telegram_requests WHERE chat_id=? AND user_id=? "
            "ORDER BY updated_at DESC LIMIT 25",
            (chat_id, user_id),
        ).fetchall()
    for row in rows:
        state = json.loads(row["state_json"])
        if (
            isinstance(state.get("service_segments"), list)
            or isinstance((state.get("topic_result") or {}).get("segments"), list)
            or isinstance((state.get("result") or {}).get("segments"), list)
        ):
            return row
    return None


def _log_quick_edit(
    row: sqlite3.Row,
    result: dict[str, Any],
    instruction: str,
    user_id: str,
) -> None:
    """Append an applied Telegram edit to Podcast / Decision Log."""
    try:
        from production_intelligence import record_edits
        record_edits(row['request_id'],result['state'],result,instruction,user_id)
    except Exception:
        logger.exception('Could not persist local manual edit evidence')
    try:
        import main

        state = result["state"]
        parsed = state.get("parsed") or {}
        before = result.get("before") or []
        after = result.get("after") or []
        first_before = before[0] if before else {}
        last_before = before[-1] if before else {}
        first_after = after[0] if after else {}
        last_after = after[-1] if after else {}
        decision_time = now()
        ai_start = first_before.get("start", first_before.get("start_seconds", ""))
        ai_end = last_before.get("end", last_before.get("end_seconds", ""))
        final_start = first_after.get("start", first_after.get("start_seconds", ""))
        final_end = last_after.get("end", last_after.get("end_seconds", ""))
        values = [
            f"{row['request_id']}:{decision_time}",
            row["request_id"],
            parsed.get("video_id", ""),
            result.get("lane", "service"),
            ai_start,
            ai_end,
            final_start,
            final_end,
            (float(final_start) - float(ai_start)) if ai_start != "" and final_start != "" else "",
            (float(final_end) - float(ai_end)) if ai_end != "" and final_end != "" else "",
            "",
            "",
            instruction,
            decision_time,
            user_id,
            "yes",
            "", "", "", "",
            result.get("action", ""),
            instruction,
            json.dumps(before, separators=(",", ":"))[:20000],
            json.dumps(after, separators=(",", ":"))[:20000],
            decision_time,
            user_id,
            "telegram",
            "yes",
            "yes",
            "v1",
        ]
        _, _, sheets = main.get_google_services()
        sheets.spreadsheets().values().append(
            spreadsheetId=RIPPED_LOG_SHEET_ID,
            range="'Decision Log'!A:AD",
            valueInputOption="RAW",
            insertDataOption="INSERT_ROWS",
            body={"values": [values]},
        ).execute()
    except Exception:
        logger.exception("Could not write Telegram edit learning to Podcast / Decision Log")


def _boundary_learning_prompt(limit: int = 50) -> str:
    """Summarize recent applied boundary edits for later section selection."""
    try:
        import main

        _, _, sheets = main.get_google_services()
        response = sheets.spreadsheets().values().get(
            spreadsheetId=RIPPED_LOG_SHEET_ID,
            range="'Decision Log'!A:AD",
        ).execute()
        rows = response.get("values", [])[1:]
        examples = []
        for values in reversed(rows):
            padded = list(values) + [""] * (30 - len(values))
            if str(padded[28]).strip().lower() != "yes":
                continue
            instruction = str(padded[21]).strip()
            action = str(padded[20]).strip()
            section_type = str(padded[3]).strip()
            if instruction or action:
                examples.append(
                    f"- {section_type}: {instruction or action} (action={action})"
                )
            if len(examples) >= limit:
                break
        if not examples:
            return ""
        return (
            "\n\nDEREK'S PRIOR BOUNDARY EDITS\n"
            "Use these as preferences, not absolute timestamp rules. Favor the kinds "
            "of complete openings, endings, additions, and removals Derek previously "
            "requested:\n" + "\n".join(examples)
        )
    except Exception:
        logger.exception("Could not read boundary learning from Podcast / Decision Log")
        return ""


def _telegram_message_text(message: dict[str, Any]) -> str:
    """Return visible text plus URLs Telegram stores only in message entities."""
    text = str(message.get("text") or message.get("caption") or "").strip()
    links: list[str] = []
    entity_sets = (
        (message.get("entities") or [], str(message.get("text") or "")),
        (message.get("caption_entities") or [], str(message.get("caption") or "")),
    )
    for entities, source in entity_sets:
        for entity in entities:
            entity_type = str(entity.get("type") or "")
            if entity_type == "text_link" and entity.get("url"):
                links.append(str(entity["url"]))
            elif entity_type == "url":
                try:
                    offset = int(entity.get("offset", 0))
                    length = int(entity.get("length", 0))
                    links.append(source[offset : offset + length])
                except (TypeError, ValueError):
                    continue
    return " ".join(part for part in [text, *links] if part).strip()


def _accept_update(
    update: dict,
    background_tasks: BackgroundTasks,
    *,
    trusted_source: bool = False,
) -> dict:
    callback = update.get("callback_query") or {}
    message = (
        callback.get("message")
        or update.get("message")
        or update.get("edited_message")
        or update.get("channel_post")
        or update.get("edited_channel_post")
        or {}
    )
    chat_id = str((message.get("chat") or {}).get("id", ""))
    user_id = str((callback.get("from") or message.get("from") or {}).get("id", ""))
    callback_data = str(callback.get("data") or "")
    callback_message_id = (callback.get("message") or {}).get("message_id")
    text = _telegram_message_text(message)
    if not chat_id or not user_id:
        return {"status": "ignored"}
    if not trusted_source and not _authorized(chat_id, user_id):
        return {"status": "unauthorized"}
    if callback_data:
        # Previously issued buttons are inert for every request, not just requests
        # created after the website flag was introduced. Never execute their action.
        match=re.match(r'rs:[^:]+:([A-Za-z0-9-]+)(?::|$)',callback_data)
        request_id=match.group(1) if match else None
        with _LOCK, _telegram_db() as db:
            row=db.execute('SELECT chat_id,user_id FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone() if request_id else None
        if row and (str(row['chat_id'])!=chat_id or str(row['user_id'])!=user_id):
            return {'status':'unauthorized'}
        if row and str(row['chat_id'])==chat_id and str(row['user_id'])==user_id:
            _website_navigation(request_id)
        if callback.get('id'):
            try:
                telegram('answerCallbackQuery',{'callback_query_id':callback['id'],'text':'Review clips on the website. No decision or scheduling action was performed.'})
            except Exception:
                logger.warning('Legacy review callback acknowledgment unavailable')
        return {'status':'website_review_required' if row else 'legacy_callback_disabled','request_id':request_id}
    if text and message.get('reply_to_message'):
        with _LOCK, _telegram_db() as db:
            pending=db.execute('SELECT request_id FROM telegram_copy_inputs WHERE prompt_message_id=? AND chat_id=? AND user_id=?',
                               (str(message['reply_to_message'].get('message_id') or ''),chat_id,user_id)).fetchone()
        if pending:
            _website_navigation(pending['request_id'])
            return {'status':'website_review_required','request_id':pending['request_id']}
    resume_match = re.fullmatch(
        r"/resume(?:@rippedshortsbot)?(?:\s+latest)?", text, re.I
    )
    if resume_match:
        # The sheet ledger may lag interactive edits or point at a render
        # recovery job. Saved local copy is authoritative for caption resume.
        with _LOCK, _telegram_db() as db:
            copy_rows = db.execute(
                "SELECT * FROM telegram_requests WHERE chat_id=? AND user_id=? "
                "ORDER BY updated_at DESC",
                (chat_id, user_id),
            ).fetchall()
        for copy_row in copy_rows:
            if _resume_saved_copy_review(copy_row):
                return {
                    "status": "copy_review_resumed",
                    "request_id": copy_row["request_id"],
                }
        try:
            durable = latest_incomplete(
                RIPPED_LOG_SHEET_ID,
                chat_id=chat_id,
                user_id=user_id,
            )
        except Exception as exc:
            logger.exception("Could not read durable Workflow Jobs ledger")
            send(chat_id, f"❌ Resume lookup failed: {str(exc)[:800]}")
            return {"status": "resume_lookup_failed"}
        if not durable:
            send(chat_id, "There is no unfinished Ripped Shorts job to resume.")
            return {"status": "no_unfinished_job"}
        request_id = str(durable.get("job_id") or "")
        with _LOCK, _telegram_db() as db:
            existing = db.execute(
                "SELECT request_id FROM telegram_requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
        if not existing:
            source_url = str(durable.get("source_url") or "").strip()
            try:
                parsed = parse_request(source_url)
            except ValueError:
                send(
                    chat_id,
                    "⚠️ The latest durable job has no usable source URL. "
                    "Paste the original YouTube URL again.",
                )
                return {
                    "status": "resume_source_missing",
                    "request_id": request_id,
                }
            recorded_mode = str(durable.get("mode") or "").strip()
            if recorded_mode in {"shorts", "topics", "both"}:
                parsed["mode"] = recorded_mode
            stamp = now()
            recovered_state = {
                "stage": "accepted",
                "parsed": parsed,
                "show_id": str(durable.get("show_code") or ""),
                "attempt_count": int(durable.get("attempt_count") or 0) + 1,
                "resumed_from_workflow_jobs_at": stamp,
            }
            with _LOCK, _telegram_db() as db:
                db.execute(
                    "INSERT INTO telegram_requests VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        request_id,
                        str(update.get("update_id") or f"resume-{uuid.uuid4()}"),
                        chat_id,
                        user_id,
                        "accepted",
                        parsed["mode"],
                        parsed["source_kind"],
                        parsed["source_value"],
                        json.dumps(recovered_state),
                        stamp,
                        stamp,
                    ),
                )
            _save(request_id, "accepted", recovered_state)
        send(
            chat_id,
            f"▶️ Resuming the latest unfinished job\nJob ID: {request_id}",
        )
        background_tasks.add_task(_process, request_id)
        return {"status": "resume_accepted", "request_id": request_id}

    fresh_start_match = re.fullmatch(
        r"/fresh-start(?:@rippedshortsbot)?\s+([A-Za-z0-9-]+)", text, re.I
    )
    if fresh_start_match:
        return _fresh_start_from_request(
            fresh_start_match.group(1),
            chat_id,
            user_id,
        )

    render_missing_match = re.fullmatch(
        r"/render-missing(?:@rippedshortsbot)?\s+([A-Za-z0-9-]+)", text, re.I
    )
    if render_missing_match:
        return _queue_missing_approved_renders(
            render_missing_match.group(1),
            chat_id,
        )

    retry_match = re.fullmatch(
        r"/retry(?:@rippedshortsbot)?\s+([A-Za-z0-9-]+)", text, re.I
    )
    if retry_match:
        request_id = retry_match.group(1)
        with _LOCK, _telegram_db() as db:
            retry_row = db.execute(
                "SELECT chat_id,user_id,status,state_json FROM telegram_requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
        if not retry_row:
            send(
                chat_id,
                "⚠️ That job belonged to an earlier Railway container and its "
                "interactive record is no longer available. Paste the original "
                "YouTube URL again to create a recoverable new job. Ripped Shorts "
                "will check Drive for the existing video/transcript instead of "
                "starting the media work from scratch.",
            )
            return {
                "status": "retry_source_missing",
                "request_id": request_id,
                "next_action": "resend_original_youtube_url",
            }
        if str(retry_row["chat_id"]) != chat_id or str(retry_row["user_id"]) != user_id:
            return {"status": "unauthorized"}
        retry_state = json.loads(retry_row["state_json"])
        if (retry_row["status"] != "error" or retry_state.get("retryable") is not True
                or (retry_state.get("schedule_master") or {}).get("shorts_status") in {"sending", "accepted"}
                or retry_state.get("candidate_reviews") or retry_state.get("topic_reviews")
                or retry_state.get("copy_drafts")):
            return {"status": "retry_unavailable", "request_id": request_id}
        if retry_state.get('source_intelligence'):
            from production_intelligence import retry_failed
            retry_failed(retry_state['source_intelligence']['map_id'])
        background_tasks.add_task(_process, request_id)
        return {"status": "retry_accepted", "request_id": request_id}
    if is_quick_command(text):
        row=_latest_editable_request(chat_id,user_id)
        if row:
            _website_navigation(row['request_id'])
        return {'status':'website_review_required','request_id':row['request_id'] if row else None}
    try:
        parsed = parse_request(text)
    except ValueError:
        command = text.split(None, 1)[0][:80] if text else ""
        logger.info(
            "Ripped Shorts ignored group message command=%r has_youtube_entity=%s "
            "message_type=%s",
            command,
            bool(YOUTUBE_RE.search(text)),
            "callback" if callback_data else "text",
        )
        return {"status": "ignored_non_ripped_shorts_message"}
    request_id, update_id, stamp = str(uuid.uuid4()), str(update.get("update_id", "")), now()
    state = {"stage": "accepted", "parsed": parsed, "message_id": message.get("message_id"),"review_interface":"website"}
    try:
        with _LOCK, _telegram_db() as db:
            db.execute("INSERT INTO telegram_requests VALUES (?,?,?,?,?,?,?,?,?,?,?)", (request_id, update_id, chat_id, user_id, "accepted", parsed["mode"], parsed["source_kind"], parsed["source_value"], json.dumps(state), stamp, stamp))
    except sqlite3.IntegrityError:
        return {"status": "duplicate_update"}
    send(
        chat_id,
        f"✅ Ripped Shorts request accepted\n"
        f"Source: {parsed['source_kind'].title()}\nJob ID: {request_id}",
    )
    background_tasks.add_task(_process, request_id)
    logger.info(
        "Ripped Shorts job queued request_id=%s update_id=%s source_kind=%s mode=%s",
        request_id,
        update_id,
        parsed["source_kind"],
        parsed["mode"],
    )
    return {"status": "accepted", "request_id": request_id}


def _prepare_selected_boundary(request_id, identity, candidate, source, state, aspect, revisions):
    """Existing explicit render only; source evidence precedes expensive exports."""
    if str(state.get('show_id') or '').upper() not in {'TCB', 'TDOG'}:
        return candidate
    from boundary_specification import prepare_for_render
    return prepare_for_render(request_id, identity, candidate, source, state, aspect, revisions)


@guarded_render("highlight")
def _render_topic_approved(request_id: str, index: int, chat_id: str) -> None:
    phase = "source_access"
    try:
        with _LOCK, _telegram_db() as db:
            row = db.execute(
                "SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)
            ).fetchone()
            if not row:
                raise RuntimeError(f"Ripped Shorts request not found: {request_id}")
            state = json.loads(row["state_json"])
            index = current_index(state, "highlight", index)
            if __import__('render_recovery')._successful(state['topic_result']['segments'][index], (state.get('topic_reviews') or {}).get(str(index), {})):
                return
            reviews = dict(state.get("topic_reviews") or {})
            reviews[str(index)] = {
                **reviews.get(str(index), {}),
                "status": "rendering",
                "render_started_at": now(),
            }
            state["topic_reviews"] = reviews
            db.execute(
                "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
                (json.dumps(state), now(), request_id),
            )
        _refresh_topic_review(chat_id, request_id, index=index)
        _send_short_confirmation(chat_id, request_id)
        segment = state["topic_result"]["segments"][index]
        from clip_review_state import prepare_segment, preserve_selection
        prepared, review_revisions = prepare_segment(request_id, current_asset_id(f'{request_id}:highlight:{index+1}'), segment)
        video = _ensure_render_source(request_id, state)
        video_id = state["parsed"].get("video_id", request_id)
        vid_title = _state_vid_title(state)
        import main

        phase = "boundary_preflight"
        prepared = _prepare_selected_boundary(request_id, current_asset_id(f'{request_id}:highlight:{index+1}'),
                                              prepared, video, state, "16:9", review_revisions)
        phase = "render_export"
        rendered = main.attach_topic_segment_asset(
            prepared,
            video_id,
            video,
            index + 1,
            vid_title=vid_title,
        )
        with _LOCK, _telegram_db() as db:
            latest = db.execute(
                "SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)
            ).fetchone()
            latest_state = json.loads(latest["state_json"])
            index = current_index(latest_state, "highlight", index)
            reviews = dict(latest_state.get("topic_reviews") or {})
            latest_state["topic_result"]["segments"][index] = preserve_selection(segment, rendered) if review_revisions else rendered
            reviews[str(index)] = {
                **reviews.get(str(index), {}),
                "status": "rendered",
                "segment_url": rendered.get("segment_url"),
                "rendered_review_revisions": review_revisions,
                "folder_id": rendered.get("folder_id"),
                "rendered_at": now(),
            }
            latest_state["topic_reviews"] = reviews
            __import__("workflow_test_status").journal(request_id,latest_state)
            db.execute(
                "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
                (json.dumps(latest_state), now(), request_id),
            )
        _refresh_topic_review(chat_id, request_id, index=index)
        _send_short_confirmation(chat_id, request_id)
        __import__('review_navigation').notify_safely(request_id, 'final', str(rendered.get('segment_url') or index))
        _notify_render_queue_complete(request_id, chat_id)
    except Exception as exc:
        logger.exception(
            "16:9 render failed request_id=%s segment=%s", request_id, index + 1
        )
        try:
            with _LOCK, _telegram_db() as db:
                latest = db.execute(
                    "SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)
                ).fetchone()
                latest_state = json.loads(latest["state_json"])
                index = current_index(latest_state, "highlight", index)
                if __import__('render_recovery')._successful(latest_state['topic_result']['segments'][index], (latest_state.get('topic_reviews') or {}).get(str(index), {})):
                    return  # A notification failure cannot invalidate a committed successful export.
                reviews = dict(latest_state.get("topic_reviews") or {})
                reviews[str(index)] = {
                    **reviews.get(str(index), {}),
                    "status": "render_failed",
                    "render_error": str(exc),
                    "render_error_type": type(exc).__name__,
                    "render_failure_phase": phase,
                    "render_diagnostics": getattr(exc, "diagnostics", {}),
                    "rendered_at": now(),
                }
                latest_state["topic_reviews"] = reviews
                db.execute(
                    "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
                    (json.dumps(latest_state), now(), request_id),
                )
        except Exception:
            logger.exception("Could not persist 16:9 render failure")
        send(
            chat_id,
            f"❌ 16:9 Segment {index + 1} render failed:\n{str(exc)[:1500]}",
        )
        _notify_render_queue_complete(request_id, chat_id)



@guarded_render("short")
def _render_approved(request_id: str, index: int, chat_id: str) -> None:
    user_id = ""
    phase = "source_access"
    try:
        with _LOCK, _telegram_db() as db:
            row = db.execute(
                "SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)
            ).fetchone()
        if not row:
            raise RuntimeError(f"Ripped Shorts request not found: {request_id}")
        state = json.loads(row["state_json"])
        index = current_index(state, "short", index)
        result = state.get("result") or {}
        segments = result.get("segments") or []
        if state.get("rebuild_in_progress") or index >= len(segments):
            logger.warning(
                "RENDER_IGNORED_RESULT_NOT_READY request_id=%s candidate=%s rebuild_in_progress=%s",
                request_id,
                index + 1,
                bool(state.get("rebuild_in_progress")),
            )
            send(
                chat_id,
                "⏳ This job is still rebuilding its fresh clip list. "
                "Use the new review buttons after processing finishes.",
            )
            return
        candidate = segments[index]
        reviews = dict(state.get("candidate_reviews") or {})
        reviews[str(index)] = {
            **reviews.get(str(index), {}),
            "status": "rendering",
            "render_started_at": now(),
        }
        state["candidate_reviews"] = reviews
        with _LOCK, _telegram_db() as db:
            latest = db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?', (request_id,)).fetchone()
            state = json.loads(latest['state_json'])
            index = current_index(state, "short", index)
            candidate = state['result']['segments'][index]
            reviews = dict(state.get('candidate_reviews') or {})
            if __import__('render_recovery')._successful(candidate, reviews.get(str(index), {})):
                return
            reviews[str(index)] = {**reviews.get(str(index), {}), 'status':'rendering', 'render_started_at':now()}
            state['candidate_reviews'] = reviews
            db.execute(
                "UPDATE telegram_requests SET state_json=?, updated_at=? WHERE request_id=?",
                (json.dumps(state), now(), request_id),
            )
        _refresh_short_review_message(chat_id, request_id)
        _send_short_confirmation(chat_id, request_id)
        user_id = str(
            (state.get("candidate_reviews") or {}).get(str(index), {}).get("user_id", "")
        )
        video = _ensure_render_source(request_id, state)
        vid_title = _state_vid_title(state)
        import main

        from clip_review_state import prepare_segment, preserve_selection, verify_render_choice
        identity = current_asset_id(f'{request_id}:short:{int(candidate.get("candidate_number") or index+1)}')
        payload_candidate, review_revisions = prepare_segment(request_id, identity, candidate)
        payload_candidate["candidate_number"] = int(
            candidate.get("candidate_number") or index + 1
        )
        phase = "boundary_preflight"
        payload_candidate = _prepare_selected_boundary(request_id, identity, payload_candidate, video,
                                                       state, "9:16", review_revisions)
        payload = {"segments": [payload_candidate]}
        phase = "render_export"
        rendered = main.attach_clip_assets(
            payload,
            state["parsed"].get("video_id", request_id),
            None,
            video_path_override=video,
            vid_title=vid_title,
        )
        clip = rendered["segments"][0]
        verify_render_choice(payload_candidate, clip)
        rendered_at = now()
        with _LOCK, _telegram_db() as db:
            latest = db.execute(
                "SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)
            ).fetchone()
            latest_state = json.loads(latest["state_json"])
            index = current_index(latest_state, "short", index)
            reviews = dict(latest_state.get("candidate_reviews") or {})
            latest_state["result"]["segments"][index] = preserve_selection(candidate, clip) if review_revisions else clip
            reviews[str(index)] = {
                **reviews.get(str(index), {}),
                "status": "rendered",
                "clip_url": clip.get("clip_url"),
                "rendered_review_revisions": review_revisions,
                "folder_id": clip.get("folder_id"),
                "rendered_at": rendered_at,
            }
            latest_state["candidate_reviews"] = reviews
            __import__("workflow_test_status").journal(request_id,latest_state)
            db.execute(
                "UPDATE telegram_requests SET status=?, state_json=?, updated_at=? WHERE request_id=?",
                ("awaiting_review", json.dumps(latest_state), now(), request_id),
            )
        _safe_log_candidate(
            latest_state,
            request_id,
            index,
            "approved",
            user_id,
            render_status="rendered",
            clip_url=clip.get("clip_url", ""),
            rendered_at=rendered_at,
        )
        try:
            if hasattr(main, 'prepare_framing_review'):
                main.prepare_framing_review(request_id, identity, video, candidate, clip)
        except Exception:
            # A preview failure must not erase the successful export. The
            # framing gate still prevents it from entering scheduling.
            logger.exception('Framing preview unavailable request_id=%s asset=%s', request_id, identity)
        _refresh_short_review_message(chat_id, request_id)
        _send_short_confirmation(chat_id, request_id)
        __import__('review_navigation').notify_safely(request_id, 'final', str(clip.get('clip_url') or identity))
        _notify_render_queue_complete(request_id, chat_id)
    except Exception as exc:
        logger.exception(
            "Short render failed request_id=%s candidate=%s", request_id, index + 1
        )
        try:
            with _LOCK, _telegram_db() as db:
                latest = db.execute(
                    "SELECT * FROM telegram_requests WHERE request_id=?", (request_id,)
                ).fetchone()
                latest_state = json.loads(latest["state_json"])
                index = current_index(latest_state, "short", index)
                if __import__('render_recovery')._successful(latest_state['result']['segments'][index], (latest_state.get('candidate_reviews') or {}).get(str(index), {})):
                    return  # Preserve completed media when a later notification/projection fails.
                reviews = dict(latest_state.get("candidate_reviews") or {})
                reviews[str(index)] = {
                    **reviews.get(str(index), {}),
                    "status": "render_failed",
                    "render_error": str(exc),
                    "render_error_type": type(exc).__name__,
                    "render_failure_phase": phase,
                    "render_diagnostics": getattr(exc, "diagnostics", {}),
                    "rendered_at": now(),
                }
                latest_state["candidate_reviews"] = reviews
                failures = list(latest_state.get("render_failure_history") or [])
                failures.append({
                    "at": now(),
                    "candidate_index": index,
                    "candidate_number": index + 1,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:4000],
                    "stage": str(latest_state.get("stage") or ""),
                    "rebuild_in_progress": bool(latest_state.get("rebuild_in_progress")),
                })
                latest_state["render_failure_history"] = failures[-50:]
                latest_state["last_render_failure"] = failures[-1]
                db.execute(
                    "UPDATE telegram_requests SET status=?, state_json=?, updated_at=? WHERE request_id=?",
                    ("awaiting_review", json.dumps(latest_state), now(), request_id),
                )
            _safe_log_candidate(
                latest_state,
                request_id,
                index,
                "approved",
                user_id,
                render_status="render_failed",
                rendered_at=now(),
            )
        except Exception:
            logger.exception("Could not persist render failure")
        send(
            chat_id,
            f"❌ Short {index + 1} render failed:\n{str(exc)[:1500]}\n"
            f"{_render_progress_text(request_id)}",
        )
        _notify_render_queue_complete(request_id, chat_id)





@router.get("/api/ripped-shorts/runtime-info")
def ripped_shorts_runtime_info() -> dict:
    audio_master_url = (os.getenv("AUDIO_MASTER_INTERNAL_URL") or "").strip()
    if audio_master_url and "://" not in audio_master_url:
        audio_master_url = f"https://{audio_master_url}"
    return {
        "service_role": os.getenv("SERVICE_ROLE", "").strip(),
        "audio_master_internal_url": audio_master_url.rstrip("/"),
        "audio_master_ingest_secret_set": bool(
            os.getenv("AUDIO_MASTER_INGEST_SECRET")
            or os.getenv("AUDIO_MASTER_WEBHOOK_SECRET")
        ),
        "drive_folder_id_set": bool(
            os.getenv("DRIVE_FOLDER_ID") or os.getenv("Drive_Folder_ID")
        ),
        "google_credentials_set": bool(
            os.getenv("GOOGLE_CREDENTIALS")
            or (os.getenv("GOOGLE_CLIENT_EMAIL") and os.getenv("GOOGLE_PRIVATE_KEY"))
        ),
        "openai_key_set": bool(os.getenv("OPENAI_API_KEY")),
        "telegram_bot_token_set": bool(os.getenv("TELEGRAM_BOT_TOKEN")),
        "telegram_chat_id_set": bool(os.getenv("TELEGRAM_CHAT_ID")),
        "ingestion_mode": "drive_id_reuse_then_audio_master",
        "podhome_mode": "disabled_for_ripped_shorts_ingest",
    }


def _readiness() -> dict[str, Any]:
    return readiness_snapshot(
        DB_PATH,
        _ripped_webhook_url(),
        bool(_ripped_bot_token()),
        bool(
            os.getenv("TELEGRAM_CHAT_ID")
            or os.getenv("TELEGRAM_GROUP_CHAT_ID")
            or os.getenv("Telegram_Group_Chat_ID")
        ),
        str(
            os.getenv("SCHEDULE_MASTER_INTERNAL_URL")
            or os.getenv("SCHEDULE_MASTER_URL")
            or ""
        ).strip(),
    )


@router.get("/api/ripped-shorts/readiness")
def ripped_shorts_readiness() -> dict[str, Any]:
    return _readiness()


@router.get("/api/ripped-shorts/smoke-test")
def ripped_shorts_smoke_test() -> dict[str, Any]:
    snapshot = _readiness()
    telegram_check: dict[str, Any] = {
        "bot_identity": False,
        "webhook_owned": False,
    }
    try:
        token = _ripped_bot_token()
        me = dict(_telegram_api(token, "getMe").get("result") or {})
        info = dict(_telegram_api(token, "getWebhookInfo").get("result") or {})
        telegram_check = {
            "bot_identity": str(me.get("username") or "").lower()
            == "rippedshortsbot",
            "webhook_owned": str(info.get("url") or "")
            == _ripped_webhook_url(),
            "pending_updates": int(info.get("pending_update_count") or 0),
            "group_read_all": bool(me.get("can_read_all_group_messages")),
        }
    except Exception as exc:
        telegram_check["error_class"] = classify_error(exc)
        telegram_check["error"] = str(exc)[:800]
    snapshot["telegram"] = telegram_check
    snapshot["ready"] = bool(
        snapshot.get("ready")
        and telegram_check.get("bot_identity")
        and telegram_check.get("webhook_owned")
    )
    return snapshot


@router.post("/api/telegram/webhook")
async def telegram_gateway(request: Request, x_telegram_bot_api_secret_token: str | None = Header(None)):
    """Clip Master owns Telegram and forwards only Ripped Shorts messages."""
    if os.getenv("SERVICE_ROLE", "").strip().lower() != "clip_master":
        raise HTTPException(status_code=404, detail="Telegram webhook is owned by Clip Master")
    expected = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
    if not expected or x_telegram_bot_api_secret_token != expected:
        raise HTTPException(status_code=401, detail="Invalid Telegram webhook secret")
    update = await request.json()
    callback = update.get("callback_query") or {}
    callback_data = str(callback.get("data") or "")
    message = callback.get("message") or update.get("message") or update.get("edited_message") or {}
    chat_id = str((message.get("chat") or {}).get("id", ""))
    user_id = str((callback.get("from") or message.get("from") or {}).get("id", ""))
    text = str(message.get("text") or message.get("caption") or "").strip()

    # Explicit Clip Master buttons always remain local. For ordinary text, first
    # ask Ripped Shorts whether Write My Caption/Edit Metadata is waiting. This
    # prevents captions beginning with words such as "add" from being mistaken
    # for Clip Master boundary commands.
    if callback_data.startswith("cm:") and clipmaster_claims_update(update):
        return handle_clipmaster_update(update)
    target = os.getenv("RIPPED_SHORTS_INTERNAL_URL", "").rstrip("/")
    secret = os.getenv("RIPPED_SHORTS_SHARED_SECRET", "").strip()
    if text and not callback_data and target and secret:
        try:
            pending_response = requests.post(
                f"{target}/api/ripped-shorts/pending-copy-input",
                json={"chat_id": chat_id, "user_id": user_id},
                headers={"x-ripped-shorts-secret": secret},
                timeout=(5, 20),
            )
            pending_response.raise_for_status()
            if bool(pending_response.json().get("pending")):
                response = requests.post(
                    f"{target}/api/ripped-shorts/intake",
                    json=update,
                    headers={"x-ripped-shorts-secret": secret},
                    timeout=(10, 60),
                )
                if response.status_code >= 400:
                    raise HTTPException(
                        status_code=502,
                        detail=f"Ripped Shorts caption intake failed: {response.text[:1000]}",
                    )
                return response.json()
        except HTTPException:
            raise
        except Exception:
            logger.exception("Could not check pending Ripped Shorts copy input")

    if clipmaster_claims_update(update):
        return handle_clipmaster_update(update)
    if not chat_id or not user_id:
        raise HTTPException(status_code=422, detail="Telegram update is missing chat or user identity")
    if not _authorized(chat_id, user_id):
        raise HTTPException(status_code=403, detail="Telegram chat or user is not authorized")
    if not target or not secret:
        raise HTTPException(status_code=503, detail="Ripped Shorts forwarding is not configured")
    response = requests.post(f"{target}/api/ripped-shorts/intake", json=update, headers={"x-ripped-shorts-secret": secret}, timeout=(10, 60))
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Ripped Shorts intake failed: {response.text[:1000]}")
    return response.json()


@router.post("/api/ripped-shorts/pending-copy-input")
async def pending_copy_input(
    request: Request,
    x_ripped_shorts_secret: str | None = Header(None),
):
    """Tell the Telegram gateway whether the next plain message is copy input."""
    expected = os.getenv("RIPPED_SHORTS_SHARED_SECRET", "").strip()
    if not expected or x_ripped_shorts_secret != expected:
        raise HTTPException(status_code=401, detail="Invalid Ripped Shorts service secret")
    payload = await request.json()
    chat_id = str(payload.get("chat_id") or "")
    user_id = str(payload.get("user_id") or "")
    if not chat_id or not user_id:
        return {"pending": False}
    with _LOCK, _telegram_db() as db:
        rows = db.execute(
            "SELECT state_json FROM telegram_requests WHERE chat_id=? AND user_id=? "
            "ORDER BY updated_at DESC LIMIT 20",
            (chat_id, user_id),
        ).fetchall()
    for row in rows:
        state = json.loads(row["state_json"])
        waiting = state.get("awaiting_copy_input") or {}
        if str(waiting.get("user_id") or "") == user_id:
            return {
                "pending": True,
                "request_id": str(waiting.get("request_id") or ""),
                "field": str(waiting.get("field") or ""),
            }
    return {"pending": False}


@router.post("/api/ripped-shorts/intake")
async def internal_intake(
    request: Request,
    background_tasks: BackgroundTasks,
    response: Response,
    x_ripped_shorts_secret: str | None = Header(None),
):
    expected = os.getenv("RIPPED_SHORTS_SHARED_SECRET", "").strip()
    if not expected or x_ripped_shorts_secret != expected:
        raise HTTPException(status_code=401, detail="Invalid Ripped Shorts service secret")
    update = await request.json()
    result = _accept_update(update, background_tasks, trusted_source=True)
    status = str(result.get("status") or "unknown")
    logger.info(
        "Ripped Shorts intake result update_id=%s status=%s request_id=%s",
        update.get("update_id", ""),
        status,
        result.get("request_id", ""),
    )
    if status == "ignored":
        raise HTTPException(status_code=422, detail="Telegram update is missing chat or user identity")
    if status == "unauthorized":
        callback = update.get("callback_query") or {}
        message = (
            callback.get("message")
            or update.get("message")
            or update.get("edited_message")
            or {}
        )
        rejected_chat_id = str((message.get("chat") or {}).get("id", ""))
        rejected_user_id = str(
            (callback.get("from") or message.get("from") or {}).get("id", "")
        )
        logger.warning(
            "Ripped Telegram authorization rejected chat_id=%s user_id=%s; "
            "set Telegram_Group_Chat_ID to this chat_id or add the user_id to "
            "TELEGRAM_ALLOWED_USER_IDS",
            rejected_chat_id,
            rejected_user_id,
        )
        raise HTTPException(status_code=403, detail="Telegram chat or user is not authorized")
    if status in {"accepted", "retry_accepted"}:
        response.status_code = 202
    return result


def _ripped_webhook_secret() -> str:
    for name in (
        "RIPPED_SHORTS_TELEGRAM_WEBHOOK_SECRET",
        "TELEGRAM_RIPPED_WEBHOOK_SECRET",
        "TELEGRAM_WEBHOOK_SECRET",
    ):
        value = os.getenv(name, "").strip()
        if value and re.fullmatch(r"[A-Za-z0-9_-]{1,256}", value):
            return value
        if value:
            logger.warning("%s contains characters Telegram does not allow; webhook will be registered without a secret header", name)
    return ""


@router.get("/api/ripped-shorts/telegram/webhook")
def ripped_telegram_webhook_health() -> dict[str, Any]:
    """Allow Railway/browser health checks without pretending to be Telegram."""
    return {
        "status": "ok",
        "bot": "@rippedshortsbot",
        "delivery_method": "POST",
    }


class _ExecutorBackgroundTasks:
    """Submit follow-on work when an update is processed after webhook ACK."""

    @staticmethod
    def add_task(function: Any, *args: Any, **kwargs: Any) -> None:
        RENDER_EXECUTOR.submit(function, *args, **kwargs)


def _process_ripped_telegram_update_after_ack(update: dict[str, Any]) -> None:
    try:
        result = _accept_update(
            update,
            _ExecutorBackgroundTasks(),
            trusted_source=False,
        )
        logger.info(
            "Ripped Shorts Telegram update processed after ACK "
            "update_id=%s status=%s request_id=%s",
            update.get("update_id", ""),
            result.get("status", "unknown"),
            result.get("request_id", ""),
        )
    except sqlite3.OperationalError as exc:
        if "database or disk is full" not in str(exc).lower():
            logger.exception(
                "Ripped Shorts Telegram update failed after ACK update_id=%s",
                update.get("update_id", ""),
            )
            return
        logger.error(
            "RIPPED_STORAGE_SQLITE_FULL update_id=%s; reclaiming storage and retrying once",
            update.get("update_id", ""),
        )
        try:
            _purge_expired_local_artifacts(emergency=True)
            snapshot = _ensure_storage_headroom()
            logger.warning(
                "RIPPED_STORAGE_RETRY free_bytes=%s percent_free=%s",
                snapshot["free_bytes"],
                snapshot["percent_free"],
            )
            result = _accept_update(
                update,
                _ExecutorBackgroundTasks(),
                trusted_source=False,
            )
            logger.info(
                "RIPPED_STORAGE_RETRY_SUCCESS update_id=%s status=%s request_id=%s",
                update.get("update_id", ""),
                result.get("status", "unknown"),
                result.get("request_id", ""),
            )
        except Exception:
            logger.exception(
                "RIPPED_STORAGE_RETRY_FAILED update_id=%s",
                update.get("update_id", ""),
            )
    except Exception:
        logger.exception(
            "Ripped Shorts Telegram update failed after ACK update_id=%s",
            update.get("update_id", ""),
        )


@router.post("/api/ripped-shorts/telegram/webhook", status_code=202)
async def ripped_telegram_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_telegram_bot_api_secret_token: str | None = Header(None),
):
    """Acknowledge Telegram immediately; process conversation work afterward."""
    expected = _ripped_webhook_secret()
    if expected and x_telegram_bot_api_secret_token != expected:
        raise HTTPException(status_code=401, detail="Invalid Telegram webhook secret")
    update = await request.json()

    callback = update.get("callback_query") or {}
    message = (
        callback.get("message")
        or update.get("message")
        or update.get("edited_message")
        or update.get("channel_post")
        or update.get("edited_channel_post")
        or {}
    )
    chat_id = str((message.get("chat") or {}).get("id", ""))
    user_id = str((callback.get("from") or message.get("from") or {}).get("id", ""))
    if not chat_id or not user_id:
        raise HTTPException(
            status_code=422,
            detail="Telegram update is missing chat or user identity",
        )
    if not _authorized(chat_id, user_id):
        logger.warning(
            "Ripped Telegram authorization rejected before ACK "
            "chat_id=%s user_id=%s",
            chat_id,
            user_id,
        )
        raise HTTPException(
            status_code=403,
            detail="Telegram chat or user is not authorized",
        )

    background_tasks.add_task(_process_ripped_telegram_update_after_ack, update)
    logger.info(
        "Ripped Shorts Telegram webhook ACK update_id=%s",
        update.get("update_id", ""),
    )
    return {
        "status": "accepted_for_processing",
        "update_id": update.get("update_id", ""),
    }


_RIPPED_WEBHOOK_WATCHDOG_STARTED = False
_RIPPED_WEBHOOK_WATCHDOG_LOCK = threading.Lock()


def _ripped_bot_token() -> str:
    return next(
        (
            os.getenv(name, "").strip()
            for name in (
                "RIPPED_SHORTS_TELEGRAM_BOT_TOKEN",
                "TELEGRAM_RIPPED_BOT_TOKEN",
                "Telegram_ripped_bot_token",
            )
            if os.getenv(name, "").strip()
        ),
        "",
    )


def _ripped_webhook_url() -> str:
    domain = (
        os.getenv("RIPPED_SHORTS_PUBLIC_URL")
        or os.getenv("RAILWAY_PUBLIC_DOMAIN")
        or ""
    ).strip().rstrip("/")
    if domain and not domain.startswith(("http://", "https://")):
        domain = "https://" + domain
    return domain + "/api/ripped-shorts/telegram/webhook" if domain else ""


def _telegram_api(token: str, method: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call Telegram and reject HTTP-200 responses whose JSON says ok=false."""
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/{method}",
            json=payload or {},
            timeout=(10, 30),
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        # Request errors contain the bot token in their URL; suppress chaining.
        raise RuntimeError(f"Telegram {method} transport failure ({type(exc).__name__})") from None
    except ValueError:
        raise RuntimeError(f"Telegram {method} returned invalid JSON") from None
    if not isinstance(data, dict) or not data.get("ok"):
        code = data.get("error_code", "unknown") if isinstance(data, dict) else "unknown"
        raise RuntimeError(f"Telegram {method} rejected the request: {code}")
    return data


def _ensure_ripped_telegram_webhook() -> dict[str, Any]:
    """Verify bot identity and ensure Telegram points it at this service."""
    token = _ripped_bot_token()
    target_url = _ripped_webhook_url()
    if not token:
        raise RuntimeError("dedicated Ripped Shorts Telegram bot token is missing")
    if not target_url:
        raise RuntimeError("Ripped Shorts public URL / Railway public domain is missing")

    me = dict(_telegram_api(token, "getMe").get("result") or {})
    username = str(me.get("username") or "").strip()
    if username.lower() != "rippedshortsbot":
        raise RuntimeError(
            "The configured dedicated token belongs to "
            f"@{username or 'unknown'}, not @rippedshortsbot"
        )

    before = dict(_telegram_api(token, "getWebhookInfo").get("result") or {})
    current_url = str(before.get("url") or "")
    if current_url != target_url:
        payload: dict[str, Any] = {
            "url": target_url,
            "allowed_updates": [
                "message",
                "edited_message",
                "channel_post",
                "edited_channel_post",
                "callback_query",
            ],
            "drop_pending_updates": False,
        }
        secret = _ripped_webhook_secret()
        if secret:
            payload["secret_token"] = secret
        _telegram_api(token, "setWebhook", payload)

    info = dict(_telegram_api(token, "getWebhookInfo").get("result") or {})
    registered_url = str(info.get("url") or "")
    if registered_url != target_url:
        raise RuntimeError(
            f"Telegram reports webhook {registered_url!r}; expected {target_url!r}"
        )

    last_error = str(info.get("last_error_message") or "").strip()
    last_error_date = int(info.get("last_error_date") or 0)
    last_error_age = (
        max(0, int(datetime.now(timezone.utc).timestamp()) - last_error_date)
        if last_error_date
        else None
    )
    can_read_group_messages = bool(me.get("can_read_all_group_messages"))

    configured_chat_id = next(
        (
            os.getenv(name, "").strip()
            for name in (
                "TELEGRAM_CHAT_ID",
                "TELEGRAM_GROUP_CHAT_ID",
                "Telegram_Group_Chat_ID",
            )
            if os.getenv(name, "").strip()
        ),
        "",
    )
    membership_status = "unknown"
    if configured_chat_id:
        try:
            membership = dict(
                _telegram_api(
                    token,
                    "getChatMember",
                    {
                        "chat_id": configured_chat_id,
                        "user_id": me.get("id"),
                    },
                ).get("result")
                or {}
            )
            membership_status = str(membership.get("status") or "unknown")
        except Exception:
            logger.exception(
                "Could not verify @%s membership in configured Telegram group",
                username,
            )

    logger.info(
        "Ripped Shorts Telegram webhook verified bot=@%s url=%s "
        "pending_updates=%s group_read_all=%s group_status=%s "
        "last_error=%s last_error_age_seconds=%s",
        username,
        registered_url,
        info.get("pending_update_count", 0),
        can_read_group_messages,
        membership_status,
        last_error or "none",
        last_error_age if last_error_age is not None else "none",
    )
    if (
        not can_read_group_messages
        and membership_status != "administrator"
    ):
        logger.warning(
            "@%s cannot receive plain group messages. Disable privacy mode "
            "for this bot with BotFather or make it a group administrator; "
            "addressed commands and replies remain available.",
            username,
        )
    if last_error and last_error_age is not None and last_error_age <= 600:
        logger.warning(
            "Telegram reports a recent delivery error for @%s age=%ss: %s",
            username,
            last_error_age,
            last_error,
        )
    elif last_error:
        logger.info(
            "Telegram retains a historical delivery error for @%s age=%ss: %s",
            username,
            last_error_age,
            last_error,
        )
    return info


def _storage_snapshot() -> dict[str, Any]:
    data_dir = Path(os.getenv("DATA_DIR", str(DB_PATH.parent)))
    data_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(data_dir)
    percent_free = (usage.free / usage.total * 100.0) if usage.total else 0.0
    return {
        "path": str(data_dir),
        "total_bytes": int(usage.total),
        "used_bytes": int(usage.used),
        "free_bytes": int(usage.free),
        "percent_free": round(percent_free, 2),
    }


def _active_local_source_dirs() -> set[Path]:
    """Return local source directories that belong to currently active jobs."""
    protected: set[Path] = set()
    try:
        with _LOCK, _telegram_db() as db:
            rows = db.execute(
                "SELECT request_id,status,state_json FROM telegram_requests"
            ).fetchall()
        for row in rows:
            state = json.loads(row["state_json"])
            status = str(row["status"] or "").lower()
            stage = str(state.get("stage") or status).lower()
            if (
                status in _TERMINAL_JOB_STAGES
                or stage in _TERMINAL_JOB_STAGES
                or state.get("superseded_by_request_id")
            ):
                continue
            protected.add((SOURCE_DIR / f"telegram-{row['request_id']}").resolve())
            video_path = str(state.get("video_path") or "").strip()
            if video_path and _path_is_under(Path(video_path),{SOURCE_DIR.resolve()}):
                protected.add(Path(video_path).resolve().parent)
    except Exception:
        logger.exception("RIPPED_STORAGE_ACTIVE_DIR_DISCOVERY_FAILED")
        raise
    try:
        with _LOCK, connect() as db:
            source_rows = db.execute(
                "SELECT source_job_id,status FROM source_jobs"
            ).fetchall()
        for row in source_rows:
            if str(row["status"] or "").lower() not in _TERMINAL_JOB_STAGES:
                protected.add((SOURCE_DIR / str(row["source_job_id"])).resolve())
    except Exception:
        logger.exception("RIPPED_STORAGE_SOURCE_JOB_DISCOVERY_FAILED")
        raise
    return protected


def _path_is_under(path: Path, parents: set[Path]) -> bool:
    resolved = path.resolve()
    for parent in parents:
        try:
            resolved.relative_to(parent)
            return True
        except ValueError:
            continue
    return False




def _storage_inventory():
    """Read-only metadata for the existing sweep; never expose transcripts or copy."""
    from collections import Counter,defaultdict
    from hashlib import file_digest
    root=Path(os.getenv('DATA_DIR',str(DB_PATH.parent))).resolve()
    with _telegram_db() as db:
        rows=db.execute('SELECT request_id,status,state_json FROM telegram_requests').fetchall()
        source_rows=(db.execute('SELECT * FROM source_jobs').fetchall()
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='source_jobs'").fetchone() else [])
        leases=([dict(r) for r in db.execute('SELECT job_id,action,state,lease_until FROM durable_job_leases')]
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='durable_job_leases'").fetchone() else [])
    jobs={};parents={};source_files={}
    for row in rows:
        state=json.loads(row['state_json']);rid=row['request_id']
        jobs[rid]={'status':row['status'],'stage':state.get('stage'),'owner_review_count':len(state.get('website_clip_reviews') or {}),'schedule_requested':bool(state.get('schedule_requested_at'))}
        parents.setdefault((SOURCE_DIR/('telegram-'+rid)).resolve(),[]).append(rid)
        if state.get('video_path'):
            path=Path(state['video_path']).resolve();source_files[str(path)]=rid
            if _path_is_under(path,{SOURCE_DIR.resolve()}):parents.setdefault(path.parent,[]).append(rid)
    for row in source_rows:
        rid='source-job:'+row['source_job_id'];state=json.loads(row['state_json']) if 'state_json' in row.keys() else {}
        jobs[rid]={'status':row['status'],'stage':state.get('stage')}
        parents.setdefault((SOURCE_DIR/row['source_job_id']).resolve(),[]).append(rid)
        if state.get('video_path'):source_files[str(Path(state['video_path']).resolve())]=rid
    directories=Counter();extensions=Counter();categories=Counter();by_job=Counter();files=[];errors=[];same_size=defaultdict(list)
    for path in root.rglob('*'):
        try:
            if path.is_symlink() or not path.is_file():continue
            stat=path.stat();relative=path.relative_to(root);extension=path.suffix.lower()
            owners=sorted({rid for parent,ids in parents.items() if _path_is_under(path,{parent}) for rid in ids})
            category=('database' if extension in {'.db','.sqlite','.sqlite3'} or path.name.endswith(('-wal','-shm','-journal'))
                else 'transcript_or_diagnostics' if extension in {'.json','.jsonl','.txt','.log','.srt','.vtt'}
                else 'source_video' if str(path.resolve()) in source_files
                else 'preview_cache' if 'review-previews' in relative.parts
                else 'render_export' if 'previews' in relative.parts
                else 'temporary_audio' if extension in {'.wav','.mp3','.m4a','.aac'}
                else 'partial_media' if extension in {'.part','.partial'} else 'other')
            entry=dict(path=str(relative),bytes=stat.st_size,allocated_bytes=getattr(stat,'st_blocks',0)*512,
                mtime_ns=stat.st_mtime_ns,category=category,request_ids=owners,
                unreferenced_managed_cache=not owners and _path_is_under(path,{SOURCE_DIR.resolve(),(root/'review-previews').resolve()}))
            directories[relative.parts[0]]+=stat.st_size;extensions[extension]+=stat.st_size;categories[category]+=stat.st_size
            for rid in owners:by_job[rid]+=stat.st_size
            files.append(entry)
            if category in {'source_video','preview_cache','render_export','temporary_audio','partial_media'} and stat.st_size:
                same_size[stat.st_size].append(entry)
        except OSError:errors.append(str(path.relative_to(root)))
    duplicates=[]
    for size,group in same_size.items():
        if len(group)<2:continue
        hashes=defaultdict(list)
        for item in group:
            try:
                with (root/item['path']).open('rb') as stream:sha=file_digest(stream,'sha256').hexdigest()
                hashes[sha].append(item['path'])
            except OSError:errors.append(item['path'])
        duplicates.extend(dict(sha256=sha,bytes_each=size,paths=paths) for sha,paths in hashes.items() if len(paths)>1)
    return dict(disk=_storage_snapshot(),directories=dict(directories),extensions=dict(extensions),categories=dict(categories),
        by_request=dict(by_job),jobs=jobs,leases=leases,files=files[:2000],file_count=len(files),files_truncated=len(files)>2000,
        logical_bytes=sum(directories.values()),allocated_bytes=sum(f['allocated_bytes'] for f in files),
        shared_job_bytes_are_not_additive=True,duplicates=duplicates,inspection_errors=errors)


def _release_retained_preview_export(request_id, item, clip, path):
    """Remove only a pipeline export whose exact bytes are durably retained."""
    import hashlib
    from production_intelligence import database, record
    from render_recovery import _get, digest, preview_fence
    from google_drive import retained_media_available
    path=Path(path)
    expected_path=SOURCE_DIR/('telegram-'+request_id)/'previews'/(digest(item)+'.mp4')
    if path.is_symlink() or path.resolve()!=expected_path.resolve() or not path.is_file():return 0
    with database() as db:
        preview_fence(db,request_id)
        success=_get(db,'preview:'+item['asset_id']+':'+item['revision']+':success','preview_success')
        receipt=_get(db,clip.get('media_receipt_id'),'retained_media')
    if not success or success.get('ticket')!=item or success.get('clip')!=clip or not receipt:return 0
    expected,remote=receipt.get('expected') or {},receipt.get('remote') or {}
    if (expected.get('asset_id')!=item['asset_id'] or expected.get('specification_id')!=clip.get('boundary_specification_id')
        or remote.get('clip_url')!=(clip.get('clip_url') or clip.get('segment_url'))):return 0
    before=path.stat()
    if before.st_size!=expected.get('bytes'):return 0
    with path.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
    if sha!=expected.get('output_sha256'):return 0
    if not retained_media_available(receipt):return 0
    with database() as db:
        db.execute('BEGIN IMMEDIATE');preview_fence(db,request_id)
        current=path.stat()
        if (current.st_ino,current.st_size,current.st_mtime_ns)!=(before.st_ino,before.st_size,before.st_mtime_ns):return 0
        path.unlink()
        record('local_artifact_cleanup','retained-export-cleanup:'+digest([str(path),sha]),
            dict(request_id=request_id,path=str(path),bytes=before.st_size,sha256=sha,
                 media_receipt_id=clip['media_receipt_id'],category='retained_export_duplicate'),db=db)
    return before.st_size


def _reconcile_retained_preview_exports(paths=None):
    """Existing sweep also releases old duplicate exports, never failed/uncertain ones."""
    from production_intelligence import database
    from render_recovery import digest
    with database() as db:
        rows=db.execute("SELECT payload FROM intelligence_records WHERE kind='preview_success'").fetchall()
    removed=0;removed_bytes=0
    for row in rows:
        saved=json.loads(row['payload']);item=saved.get('ticket') or {};clip=saved.get('clip') or {}
        request_id=item.get('request_id')
        if not request_id:continue
        path=SOURCE_DIR/('telegram-'+request_id)/'previews'/(digest(item)+'.mp4')
        if paths is not None and path.resolve() not in paths:continue
        if not path.is_file():continue
        try:
            released=_release_retained_preview_export(request_id,item,clip,path)
            if released:removed+=1;removed_bytes+=released
        except Exception:
            logger.warning('RIPPED_RETAINED_EXPORT_CLEANUP_DEFERRED request_id=%s',request_id)
    return removed,removed_bytes


def _retained_source_available(state):
    """A deferred hold may release its local copy only if the exact source is retained."""
    import hashlib
    from source_ingestion import find_drive_assets
    from google_drive import drive_service
    path=Path(state.get('video_path') or '')
    if not path.is_file():return True
    if path.is_symlink() or not _path_is_under(path,{SOURCE_DIR.resolve()}):return False
    with path.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
    if sha!=(state.get('source_validation') or {}).get('source_sha256'):return False
    with path.open('rb') as stream:md5=hashlib.file_digest(stream,'md5').hexdigest()
    video_id=(state.get('parsed') or {}).get('video_id')
    if not video_id:return False
    for candidate in find_drive_assets(video_id):
        if candidate.get('name') not in {video_id+'.mp4',video_id+'-source.mp4',video_id+'_source.mp4'}:continue
        metadata=drive_service().files().get(fileId=candidate['id'],fields='id,size,mimeType,md5Checksum,trashed',supportsAllDrives=True).execute()
        if (not metadata.get('trashed') and metadata.get('mimeType')=='video/mp4'
            and str(metadata.get('size'))==str(path.stat().st_size) and metadata.get('md5Checksum')==md5):return True
    return False


def _source_cache_eligibility(active_dirs=None):
    """Durable completion clock across all requests sharing a local source."""
    from production_intelligence import record, identity
    from batch_progress import reconcile_completion, selected_assets
    stamp=datetime.now(timezone.utc).timestamp()
    with _telegram_db() as db:
        rows=db.execute('SELECT * FROM telegram_requests').fetchall()
    groups={};reasons_by_request={}
    for row in rows:
        state=json.loads(row['state_json'])
        explicit=bool(state.get('source_cache_closed_at') and state.get('source_cache_closure_actor'))
        assets=selected_assets(row['request_id'],state)
        complete=bool(assets and all(a.get('completed') for a in reconcile_completion(row['request_id'],state)['clips']))
        pending=any(v.get('choice')=='request_adjustment' for v in (state.get('website_clip_reviews') or {}).values())
        if state.get('preview_first_version')==1:
            for lane,(key,_) in __import__('render_recovery').LANES.items():
                for index,clip in enumerate((state.get(key) or {}).get('segments') or []):
                    asset=__import__('render_recovery').asset_id(row['request_id'],lane,clip,index)
                    pending |= (state.get('website_clip_reviews') or {}).get(asset,{}).get('choice') not in {'approve','reject','unused'}
        resolved=explicit or (complete and not pending)
        review_resolved=resolved
        reasons_by_request[row['request_id']]='explicit_closure_or_delivery_complete' if resolved else 'legacy_processing_or_editorial_dependency'
        if state.get('preview_first_version')==1:
            from render_recovery import source_processing_status
            with _telegram_db() as db:
                processing=source_processing_status(db,row['request_id'],state,row['mode'] if 'mode' in row.keys() else 'both')
            resolved=processing['eligible']
            reasons_by_request[row['request_id']]=processing['reason']
            if resolved and Path(state.get('video_path') or '').is_file():
                try:
                    from google_drive import retained_media_available
                    from render_recovery import preview_items,_get
                    with _telegram_db() as db:
                        receipts=[_get(db,clip.get('media_receipt_id'),'retained_media')
                            for _,_,review,clip in preview_items(row['request_id'],state,db=db) if review.get('status')=='rendered']
                    resolved=all(receipt and retained_media_available(receipt) for receipt in receipts)
                    if not resolved:reasons_by_request[row['request_id']]='retained_output_unavailable'
                except Exception:
                    resolved=False;reasons_by_request[row['request_id']]='retained_output_verification_unavailable'
            if resolved and processing['deferred_assets']:
                try:resolved=_retained_source_available(state)
                except Exception:resolved=False
                if not resolved:reasons_by_request[row['request_id']]='deferred_source_not_retained'
        # Only pipeline-managed copies are eligible, never an external original.
        if state.get('video_path') and not _path_is_under(Path(state['video_path']),{SOURCE_DIR.resolve()}):
            resolved=False
        paths={(SOURCE_DIR/f"telegram-{row['request_id']}").resolve()}
        if state.get('video_path') and _path_is_under(Path(state['video_path']),{SOURCE_DIR.resolve()}):
            paths.add(Path(state['video_path']).resolve().parent)
        for path in paths:
            groups.setdefault(path,[]).append((resolved,review_resolved,row['request_id'],__import__('hashlib').sha256(row['state_json'].encode()).hexdigest()))
    result={}
    with connect() as db:
        jobs=db.execute('SELECT source_job_id,status FROM source_jobs').fetchall()
    for job in jobs:
        if str(job['status']).lower() not in _TERMINAL_JOB_STAGES:
            groups.setdefault((SOURCE_DIR/job['source_job_id']).resolve(),[]).append((False,False,None,None))
    from production_intelligence import database
    for path,owners in groups.items():
        key='source-cache-eligibility:'+identity(str(path))
        with database() as db:
            old=db.execute('SELECT payload FROM intelligence_records WHERE record_id=?',(key,)).fetchone()
        old=json.loads(old['payload']) if old else {}
        active=active_dirs if active_dirs is not None else _active_local_source_dirs()
        in_use=any(parent not in groups and (_path_is_under(path,{parent}) or _path_is_under(parent,{path})) for parent in active)
        eligible=(old.get('eligible_since') or stamp) if all(owner[0] for owner in owners) and not in_use else None
        review_eligible=(old.get('review_eligible_since') or stamp) if all(owner[1] for owner in owners) and not in_use else None
        record('source_cache_eligibility',key,dict(path=str(path),eligible_since=eligible,review_eligible_since=review_eligible,owner_state_hashes={o[2]:o[3] for o in owners if o[2]},source_dependencies={o[2]:reasons_by_request[o[2]] for o in owners if o[2]}))
        result[path]=eligible
    return result


def _purge_expired_local_artifacts(
    *,
    retention_hours: int | None = None,
    emergency: bool = False,
    paths: set[Path] | None = None,
) -> int:
    """Reclaim local cache while preserving the database and active job sources."""
    configured = int(os.getenv("LOCAL_ARTIFACT_RETENTION_HOURS", "12"))
    retention_hours = max(
        1,
        int(retention_hours if retention_hours is not None else configured),
    )
    if emergency:
        retention_hours = min(retention_hours, 1)

    cutoff = datetime.now(timezone.utc).timestamp() - retention_hours * 3600
    data_dir = Path(os.getenv("DATA_DIR", str(DB_PATH.parent)))
    removed = 0
    removed_bytes = 0
    if not data_dir.exists():
        return 0

    from production_intelligence import database,record as persist_evidence
    inventory=_storage_inventory()
    with database() as db:
        baseline='storage-lifecycle-baseline:'+os.getenv('RAILWAY_GIT_COMMIT_SHA','local')
        if not db.execute('SELECT 1 FROM intelligence_records WHERE record_id=?',(baseline,)).fetchone():
            persist_evidence('storage_cleanup_inventory',baseline,dict(phase='before_cleanup',inventory=inventory),db=db)
    paths = {p.resolve() for p in paths} if paths is not None else None
    released_count,released_bytes = _reconcile_retained_preview_exports(paths)
    removed += released_count;removed_bytes += released_bytes
    protected_files = {DB_PATH.resolve()}
    protected_dirs = _active_local_source_dirs()
    source_clocks = _source_cache_eligibility(protected_dirs)
    protected_dirs.difference_update(path for path,eligible in source_clocks.items() if eligible is not None)
    protected_dirs.update(path for path,eligible in source_clocks.items() if eligible is None)
    protected_dirs.add((data_dir / "release-backups").resolve())
    # Drive is durable; these are only local HTTP/FFmpeg preview caches.
    # Preserve caches still needed by unresolved owner review or delivery.
    with _telegram_db() as db:
        requests=db.execute('SELECT request_id,state_json FROM telegram_requests').fetchall()
        previews=(db.execute("SELECT payload FROM intelligence_records WHERE kind='preview_success'").fetchall()
                  if db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='intelligence_records'").fetchone() else [])
    protected_requests=set()
    def protect_preview_url(url):
        match=DRIVE_RE.search(str(url or ''))
        if match:
            protected_files.add((data_dir/'review-previews'/(match.group(1)+'.mp4')).resolve())
    for row in requests:
        state=json.loads(row['state_json'])
        if state.get('video_path') and not _path_is_under(Path(state['video_path']),{SOURCE_DIR.resolve()}):
            protected_files.add(Path(state['video_path']).resolve())
        if source_clocks.get((SOURCE_DIR/f"telegram-{row['request_id']}").resolve()) is None:
            protected_requests.add(row['request_id'])
            records=list((state.get('candidate_reviews') or {}).values())+list((state.get('topic_reviews') or {}).values())
            for record in records:
                protect_preview_url(record.get('clip_url') or record.get('segment_url'))
    for row in previews:
        record=json.loads(row['payload'])
        if (record.get('ticket') or {}).get('request_id') in protected_requests:
            protect_preview_url((record.get('clip') or {}).get('clip_url') or (record.get('clip') or {}).get('segment_url'))
    from production_intelligence import database,identity
    with database() as db:
        review_clocks={parent:(json.loads(db.execute('SELECT payload FROM intelligence_records WHERE record_id=?',
            ('source-cache-eligibility:'+identity(str(parent)),)).fetchone()['payload']).get('review_eligible_since'))
            for parent in source_clocks}
    preview_cutoff=datetime.now(timezone.utc).timestamp()-48*3600
    candidates: list[Path] = []
    paths = {p.resolve() for p in paths} if paths is not None else None
    for path in data_dir.rglob("*"):
        try:
            if paths is not None and path.resolve() not in paths:
                continue
            if path.is_symlink() or not path.is_file() or path.resolve() in protected_files:
                continue
            if path.suffix.lower() in {'.db','.sqlite','.sqlite3','.json','.jsonl','.txt','.srt','.vtt','.log'} or path.name.endswith(('-wal','-shm','-journal')):
                continue
            if _path_is_under(path, protected_dirs):
                continue
            preview_file=(_path_is_under(path,{(data_dir/'review-previews').resolve()})
                          or (_path_is_under(path,{SOURCE_DIR.resolve()}) and 'previews' in path.relative_to(SOURCE_DIR).parts))
            clocks=[(review_clocks.get(parent) if preview_file else eligible) for parent,eligible in source_clocks.items() if _path_is_under(path,{parent})]
            if clocks:
                # Release eligible local sources on this sweep; all linked work
                # must already be verified complete or explicitly closed. Preview
                # caches retain their separate 48-hour completion clock.
                if any(value is None or (preview_file and value >= preview_cutoff) for value in clocks):
                    continue
                candidates.append(path)
                continue
            if not _path_is_under(path,{SOURCE_DIR.resolve(),(data_dir/'review-previews').resolve()}):
                continue  # Unowned application/user data is not a disposable media cache.
            old_enough = path.stat().st_mtime < (preview_cutoff if preview_file else cutoff)
            emergency_reclaimable = emergency and not preview_file and not _path_is_under(path, protected_dirs)
            if old_enough or emergency_reclaimable:
                candidates.append(path)
        except OSError:
            logger.warning("Could not inspect artifact path=%s", path)

    candidates.sort(key=lambda item: item.stat().st_mtime if item.exists() else 0)
    target_free_bytes = max(
        512 * 1024 * 1024,
        int(os.getenv("EMERGENCY_TARGET_FREE_BYTES", str(1024 * 1024 * 1024))),
    )
    for path in candidates:
        try:
            file_stat=path.stat();size=file_stat.st_size
            preview_file=(_path_is_under(path,{(data_dir/'review-previews').resolve()})
                or (_path_is_under(path,{SOURCE_DIR.resolve()}) and 'previews' in path.relative_to(SOURCE_DIR).parts))
            owners=[parent for parent in source_clocks if _path_is_under(path,{parent})]
            if owners:
                # Admission and unlink share the DB write lock: a changed owner
                # checkpoint or a newly claimed worker invalidates this sweep.
                with _telegram_db() as db:
                    db.execute('BEGIN IMMEDIATE')
                    current_states=[];stable=True
                    for parent in owners:
                        receipt=db.execute('SELECT payload FROM intelligence_records WHERE record_id=?',
                            ('source-cache-eligibility:'+identity(str(parent)),)).fetchone()
                        hashes=json.loads(receipt['payload']).get('owner_state_hashes') or {} if receipt else {}
                        if not hashes:stable=False;break
                        for request_id,sha in hashes.items():
                            row=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()
                            if not row or __import__('hashlib').sha256(row['state_json'].encode()).hexdigest()!=sha:
                                stable=False;break
                            current_states.append(json.loads(row['state_json']))
                            if db.execute("SELECT 1 FROM sqlite_master WHERE name='durable_job_leases'").fetchone() and db.execute(
                                "SELECT 1 FROM durable_job_leases WHERE job_id=? AND state='RUNNING' AND lease_until>?",
                                (request_id,datetime.now(timezone.utc).isoformat())).fetchone():stable=False;break
                    if not stable:continue
                    full_source=[state for state in current_states if state.get('video_path') and Path(state['video_path']).resolve()==path.resolve()]
                    if not preview_file and path.suffix.lower() in {'.mp4','.webm','.mkv','.mov'} and not full_source:
                        continue  # Unknown usable media is not disposable merely because its directory is eligible.
                    for state in full_source:
                        if state.get('preview_first_version')==1:
                            with path.open('rb') as stream:actual=__import__('hashlib').file_digest(stream,'sha256').hexdigest()
                            if actual!=(state.get('source_validation') or {}).get('source_sha256'):stable=False
                    if not stable:continue
                    path.unlink(missing_ok=True)
                    from production_intelligence import record as persist_evidence
                    persist_evidence('local_artifact_cleanup','source-cache-cleanup:'+identity([str(path),file_stat.st_mtime_ns,size]),
                        dict(path=str(path),bytes=size,category='source_processing_complete',request_ids=list(hashes)),db=db)
            else:
                path.unlink(missing_ok=True)
            removed += 1
            removed_bytes += size
            if emergency and _storage_snapshot()["free_bytes"] >= target_free_bytes:
                break
        except OSError:
            logger.warning("Could not purge expired artifact path=%s", path)

    for path in sorted((p for p in data_dir.rglob("*") if p.is_dir()), reverse=True):
        try:
            if paths is not None and not any(_path_is_under(target, {path.resolve()}) for target in paths):
                continue
            if _path_is_under(path, protected_dirs):
                continue
            if path != data_dir and not any(path.iterdir()):
                path.rmdir()
        except OSError:
            pass

    snapshot = _storage_snapshot()
    with database() as db:
        dependencies=[json.loads(r['payload']) for r in db.execute("SELECT payload FROM intelligence_records WHERE kind='source_cache_eligibility'")]
    persist_evidence('storage_cleanup_inventory','storage-lifecycle-latest',dict(phase='after_cleanup',before=inventory['disk'],
        after=snapshot,inventory=_storage_inventory(),source_dependencies=dependencies,
        removed_files=removed,removed_bytes=removed_bytes,measured_free_delta=snapshot['free_bytes']-inventory['disk']['free_bytes']))
    logger.warning(
        "RIPPED_STORAGE_CLEANUP removed_files=%s removed_bytes=%s "
        "retention_hours=%s emergency=%s free_bytes=%s percent_free=%s",
        removed,
        removed_bytes,
        retention_hours,
        emergency,
        snapshot["free_bytes"],
        snapshot["percent_free"],
    )
    return removed


def _ensure_storage_headroom() -> dict[str, Any]:
    """Proactively reclaim cache when the Railway volume is running low."""
    snapshot = _storage_snapshot()
    min_free_bytes = max(
        256 * 1024 * 1024,
        int(os.getenv("MIN_LOCAL_FREE_BYTES", str(1024 * 1024 * 1024))),
    )
    min_free_percent = max(
        2.0,
        float(os.getenv("MIN_LOCAL_FREE_PERCENT", "10")),
    )
    if (
        snapshot["free_bytes"] < min_free_bytes
        or snapshot["percent_free"] < min_free_percent
    ):
        logger.warning(
            "RIPPED_STORAGE_PRESSURE free_bytes=%s percent_free=%s",
            snapshot["free_bytes"],
            snapshot["percent_free"],
        )
        _purge_expired_local_artifacts(emergency=True)
        snapshot = _storage_snapshot()
    return snapshot


def _resume_stale_jobs() -> int:
    """Recover only the newest machine-owned job per source; never revive retired jobs."""
    snapshot = _ensure_storage_headroom()
    hard_floor = max(
        128 * 1024 * 1024,
        int(os.getenv("HARD_LOCAL_FREE_BYTES", str(256 * 1024 * 1024))),
    )
    if snapshot["free_bytes"] < hard_floor:
        logger.warning(
            "RIPPED_JOB_WATCHDOG_PAUSED_STORAGE free_bytes=%s hard_floor=%s",
            snapshot["free_bytes"],
            hard_floor,
        )
        return 0

    now_value = datetime.now(timezone.utc)
    resumed = 0
    seen_video_ids: set[str] = set()
    with _LOCK, _telegram_db() as db:
        rows = db.execute(
            "SELECT request_id,status,state_json,updated_at,chat_id FROM telegram_requests "
            "ORDER BY updated_at DESC"
        ).fetchall()

    for row in rows:
        try:
            state = json.loads(row["state_json"])
            resumed+=__import__('vertical_edits').resume_pending(row['request_id'],state)
            __import__('vertical_covers').resume_pending(row['request_id'],state)
            status = str(row["status"] or "").lower()
            stage = str(state.get("stage") or status).lower()
            parsed = state.get("parsed") or {}
            video_id = str(parsed.get("video_id") or "").strip()

            terminal = (
                status in _TERMINAL_JOB_STAGES
                or stage in _TERMINAL_JOB_STAGES
                or bool(state.get("superseded_by_request_id"))
            )
            if terminal:
                if video_id and (
                    status in {"published", "complete", "completed", "scheduled"}
                    or stage in {"published", "complete", "completed", "scheduled"}
                ):
                    seen_video_ids.add(video_id)
                logger.info(
                    "RIPPED_JOB_WATCHDOG_SKIP_TERMINAL request_id=%s status=%s stage=%s",
                    row["request_id"],
                    status,
                    stage,
                )
                continue

            from production_intelligence import analysis_recovery_blocked
            if state.get('transcript_integrity_hold') or stage=='transcript_integrity_blocked':
                if video_id:seen_video_ids.add(video_id)
                logger.info('RIPPED_JOB_WATCHDOG_SKIP_TRANSCRIPT_HOLD request_id=%s',row['request_id'])
                continue
            if analysis_recovery_blocked(state):
                if video_id:
                    seen_video_ids.add(video_id)
                logger.info('RIPPED_JOB_WATCHDOG_SKIP_VALIDATION_HOLD request_id=%s', row['request_id'])
                continue

            if video_id:
                if video_id in seen_video_ids:
                    logger.info(
                        "RIPPED_JOB_WATCHDOG_SKIP_OLDER_DUPLICATE request_id=%s video_id=%s",
                        row["request_id"],
                        video_id,
                    )
                    continue
                seen_video_ids.add(video_id)

            updated = datetime.fromisoformat(str(row["updated_at"]).replace("Z", "+00:00"))
            if not updated.tzinfo:
                updated = updated.replace(tzinfo=timezone.utc)

            reviews = dict(state.get("candidate_reviews") or {})
            has_failed_approved_render = any(
                str(review.get("status") or "") == "render_failed"
                for review in reviews.values()
            )
            render_recovery_stage = stage in {
                "render_recovery",
                "awaiting_render_completion",
            } or (stage == "awaiting_review" and has_failed_approved_render)

            if render_recovery_stage:
                stale_minutes = 5 if (stage == "awaiting_review" and has_failed_approved_render) else 30
                if now_value - updated.astimezone(timezone.utc) < timedelta(minutes=stale_minutes):
                    continue
                from render_recovery import retry_plan, RenderReviewRequired
                try:
                    eligible, _ = retry_plan(row['request_id'], str(row['chat_id'] or ''))
                except RenderReviewRequired:
                    continue
                if not eligible:
                    continue  # Held/successful assets must not consume watchdog retry budgets.
                attempts = int(state.get("watchdog_resume_count") or 0)
                if attempts >= 3:
                    continue
                state["watchdog_resume_count"] = attempts + 1
                state["watchdog_resumed_at"] = now()
                state["stage"] = "render_recovery"
                _save(row["request_id"], "render_recovery", state)
                RENDER_EXECUTOR.submit(
                    _queue_missing_approved_renders,
                    row["request_id"],
                    str(row["chat_id"] or ""),
                )
                resumed += 1
                logger.warning(
                    "RIPPED_JOB_WATCHDOG_RENDER_RECOVERY request_id=%s stage=%s attempt=%s",
                    row["request_id"], stage, attempts + 1,
                )
                continue

            # Resume only new durable machine-discovery checkpoints, using the
            # existing executor/lease. Never reopen historical holds or intake.
            if state.get('preview_first_version')==1:
                if now_value-updated.astimezone(timezone.utc)>=timedelta(minutes=30):
                    from render_recovery import resume_preview_discovery
                    if resume_preview_discovery(row['request_id'],state):
                        resumed+=1
                continue

            # Human-controlled waiting states are intentionally not auto-resumed.
            if any(word in stage for word in ("review", "awaiting")):
                continue

            stale_minutes = 30 if "render" in stage else (5 if "handoff" in stage else 15)
            if now_value - updated.astimezone(timezone.utc) < timedelta(minutes=stale_minutes):
                continue
            attempts = int(state.get("watchdog_resume_count") or 0)
            if attempts >= 3:
                continue

            state["watchdog_resume_count"] = attempts + 1
            state["watchdog_resumed_at"] = now()
            _save(row["request_id"], "retrying", state)
            if "handoff" in stage:
                RENDER_EXECUTOR.submit(
                    _handoff_shorts_to_schedule_master,
                    row["request_id"],
                    str(row["chat_id"] or ""),
                )
            else:
                RENDER_EXECUTOR.submit(_process, row["request_id"])
            resumed += 1
            logger.warning(
                "RIPPED_JOB_WATCHDOG resumed request_id=%s stage=%s attempt=%s",
                row["request_id"], stage, attempts + 1,
            )
        except Exception:
            logger.exception(
                "RIPPED_JOB_WATCHDOG could not inspect request_id=%s",
                row["request_id"],
            )
    return resumed



def _ripped_webhook_watchdog() -> None:
    interval = max(
        60, int(os.getenv("RIPPED_TELEGRAM_WEBHOOK_CHECK_SECONDS", "300"))
    )
    while True:
        threading.Event().wait(interval)
        # Telegram transport and optional projections must not prevent normal
        # recovery. Each existing operation retains its own admission/safety gates.
        for operation in (
            _ensure_ripped_telegram_webhook,
            _purge_expired_local_artifacts,
            _resume_stale_jobs,
            _queue_source_intelligence_sync,
            __import__('review_navigation').deliver_incidents,
        ):
            try:
                operation()
            except Exception:
                logger.exception("Ripped Shorts maintenance operation failed: %s", operation.__name__)


def configure_ripped_telegram_webhook() -> None:
    """Verify the dedicated bot webhook and keep its ownership from drifting."""
    global _RIPPED_WEBHOOK_WATCHDOG_STARTED
    try:
        _ensure_ripped_telegram_webhook()
    except Exception:
        # Start the existing periodic repair/recovery thread even if Telegram is
        # temporarily unavailable. No jobs are replayed during startup here.
        logger.exception("Could not configure Ripped Shorts Telegram webhook")

    try:
        _purge_expired_local_artifacts()
        snapshot = _ensure_storage_headroom()
        logger.info(
            "RIPPED_STORAGE_READY path=%s free_bytes=%s percent_free=%s",
            snapshot["path"],
            snapshot["free_bytes"],
            snapshot["percent_free"],
        )
    except Exception:
        logger.exception("Could not perform startup storage maintenance")

    readiness = _readiness()
    logger.info(
        "RIPPED_SHORTS_READINESS ready=%s checks=%s",
        readiness.get("ready"),
        json.dumps(readiness.get("checks") or {}, sort_keys=True),
    )
    if not readiness.get("ready"):
        logger.warning(
            "RIPPED_SHORTS_NOT_READY failed_checks=%s",
            [
                name
                for name, passed in (readiness.get("checks") or {}).items()
                if not passed
            ],
        )

    with _RIPPED_WEBHOOK_WATCHDOG_LOCK:
        if _RIPPED_WEBHOOK_WATCHDOG_STARTED:
            return
        thread = threading.Thread(
            target=_ripped_webhook_watchdog,
            name="ripped-telegram-webhook-watchdog",
            daemon=True,
        )
        thread.start()
        _RIPPED_WEBHOOK_WATCHDOG_STARTED = True


