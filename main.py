import json
import os
import re
import time
import uuid
import logging
import math
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import shutil
from urllib.parse import urlparse, parse_qs

import requests
from clip_completion import render_complete_clip
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# -------------------------
# LOGGING (visible in Railway logs)
# -------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("ripped-shorts")

# -------------------------
# APP
# -------------------------
app = FastAPI(title="Ripped Shorts Backend")

# -------------------------
# EXECUTOR + IN-MEM JOB STORE
# (good enough for now; later move to Redis/DB)
# -------------------------
executor = ThreadPoolExecutor(max_workers=int(os.getenv("WORKERS", "2")))
JOBS: Dict[str, Dict[str, Any]] = {}

# -------------------------
# ENV
# -------------------------
RAPIDAPI_KEY = os.environ.get("RAPIDAPI_KEY")
RAPIDAPI_HOST = "youtube-transcript3.p.rapidapi.com"
RAPIDAPI_URL = f"https://{RAPIDAPI_HOST}/api/transcript"
YOUTUBE_DL_HOST = os.environ.get("YOUTUBE_DL_HOST", "youtube-video-fast-downloader-24-7.p.rapidapi.com")
YOUTUBE_DL_PATH_TEMPLATE = os.environ.get("YOUTUBE_DL_PATH_TEMPLATE", "/download_video/{video_id}")
DRIVE_FOLDER_ID = os.getenv("DRIVE_FOLDER_ID") or os.getenv("Drive_Folder_ID")
DEFAULT_SHEET_ID = os.getenv("DEFAULT_SHEET_ID", "1xfp-sjO9Mnvwe7-bM6htT-0RKiOig21HfP_otzO9xws")
DEFAULT_SHEET_TAB = os.getenv("DEFAULT_SHEET_TAB", "Sheet1")
GOOGLE_CREDENTIALS = os.getenv("GOOGLE_CREDENTIALS")
GOOGLE_SERVICE_ACCOUNT_FILE = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE")
GOOGLE_CLIENT_EMAIL = os.getenv("GOOGLE_CLIENT_EMAIL")
GOOGLE_PRIVATE_KEY = os.getenv("GOOGLE_PRIVATE_KEY")
GOOGLE_PRIVATE_KEY_ID = os.getenv("GOOGLE_PRIVATE_KEY_ID")
GOOGLE_PROJECT_ID = os.getenv("GOOGLE_PROJECT_ID")
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_API_KEY = os.getenv("GOOGLE_API")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_CLIP_TIMEOUT_SECONDS = max(
    180, int(os.getenv("OPENAI_CLIP_TIMEOUT_SECONDS", "600"))
)
OPENAI_CLIP_ATTEMPTS = max(1, int(os.getenv("OPENAI_CLIP_ATTEMPTS", "3")))

if not RAPIDAPI_KEY:
    logger.warning("RAPIDAPI_KEY not set (discover will fail until configured).")
if not YOUTUBE_DL_HOST:
    logger.warning("YOUTUBE_DL_HOST not set (youtube downloader will fail until configured).")
if not DRIVE_FOLDER_ID:
    logger.warning("Drive folder id not set (DRIVE_FOLDER_ID).")
if not GOOGLE_CREDENTIALS and not GOOGLE_SERVICE_ACCOUNT_FILE and not (GOOGLE_CLIENT_EMAIL and GOOGLE_PRIVATE_KEY):
    logger.warning(
        "Google credentials not set (GOOGLE_CREDENTIALS, GOOGLE_SERVICE_ACCOUNT_FILE, "
        "or GOOGLE_CLIENT_EMAIL + GOOGLE_PRIVATE_KEY)."
    )
if GOOGLE_API_KEY:
    logger.info("GOOGLE_API provided but not used for Docs/Drive write access.")
if not OPENAI_API_KEY:
    logger.warning("OPENAI_API_KEY not set (clip discovery will fail until configured).")

# -------------------------
# MODELS
# -------------------------
YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")


class DiscoverRequest(BaseModel):
    video_id: Optional[str] = Field(None, min_length=6)
    youtube_url: Optional[str] = None
    sheet_id: Optional[str] = None
    sheet_tab: Optional[str] = None
    prompt: Optional[str] = None
    wait_for_result: bool = False
    wait_timeout_s: int = Field(0, ge=0, le=600)


class DiscoverResponse(BaseModel):
    status: str
    job_id: str
    video_id: str
    step: Optional[str] = None
    error: Optional[str] = None
    elapsed_s: Optional[float] = None

# -------------------------
# HEALTH
# -------------------------
@app.get("/ping")
def ping():
    return {"pong": True}


@app.get("/")
def health():
    return {"status": "ok"}

# -------------------------
# RapidAPI transcript fetch
# -------------------------

def resolve_video_id(video_id: Optional[str], youtube_url: Optional[str]) -> str:
    if not video_id and not youtube_url:
        raise ValueError("video_id or youtube_url is required")
    resolved = video_id
    if youtube_url:
        extracted = extract_video_id(youtube_url)
        if not extracted:
            raise ValueError("Unable to parse youtube_url")
        if resolved and resolved != extracted:
            raise ValueError("video_id does not match youtube_url")
        resolved = extracted
    if not resolved or not YOUTUBE_ID_RE.match(resolved):
        raise ValueError("video_id must be a valid YouTube id")
    return resolved


def extract_video_id(youtube_url: str) -> Optional[str]:
    parsed = urlparse(youtube_url)
    host = parsed.netloc.lower()
    if "youtube.com" in host:
        query = parse_qs(parsed.query)
        if "v" in query and query["v"]:
            return query["v"][0]
        for prefix in ("/shorts/", "/live/", "/embed/"):
            if parsed.path.startswith(prefix):
                return parsed.path.split(prefix, 1)[-1].split("/")[0]
    if "youtu.be" in host:
        return parsed.path.lstrip("/").split("/")[0]
    return None


def get_transcript(video_id: str) -> List[dict]:
    if not RAPIDAPI_KEY:
        raise RuntimeError("RAPIDAPI_KEY not configured")

    headers = {
        "x-rapidapi-host": RAPIDAPI_HOST,
        "x-rapidapi-key": RAPIDAPI_KEY,
    }

    resp = requests.get(
        RAPIDAPI_URL,
        headers=headers,
        params={"videoId": video_id},
        timeout=(10, 120),
    )

    try:
        data = resp.json()
    except Exception as exc:
        raise RuntimeError(f"Transcript API non-JSON ({resp.status_code}): {resp.text}") from exc

    logger.info("Transcript3 call=transcript status=%s success=%s", resp.status_code, data.get("success"))

    if resp.status_code != 200:
        raise RuntimeError(f"Transcript API HTTP error ({resp.status_code}): {data}")

    if not data.get("success"):
        raise RuntimeError(f"Transcript API reported failure: {data}")

    transcript = data.get("transcript")
    if not transcript or not isinstance(transcript, list):
        raise RuntimeError(f"Transcript empty or malformed: {data}")

    segments: List[dict] = []
    for entry in transcript:
        if not isinstance(entry, dict):
            continue
        raw_text = entry.get("text")
        if raw_text is None:
            raw_text = ""
        text = str(raw_text).strip()
        if not text:
            continue
        start = entry.get("start")
        if start is None:
            start = entry.get("offset", 0.0)
        segments.append({
            "start": float(start or 0.0),
            "duration": float(entry.get("duration", 0.0)),
            "text": text,
        })

    if not segments:
        raise RuntimeError("Transcript contained no usable segments")

    return segments


# -------------------------
# Chunking (3hr-safe)
# -------------------------

def chunk_transcript(segments: List[dict], chunk_seconds: int = 120) -> List[dict]:
    """
    Chunk by time window. 120s chunks is good for long videos.
    We do NOT return chunks to Zapier — internal use only.
    """
    chunks = []
    current = []
    current_start = segments[0]["start"]
    total = 0.0

    for segment in segments:
        if total + segment["duration"] > chunk_seconds and current:
            chunks.append({
                "start": float(current_start),
                "end": float(current_start + total),
                "segments": current,
            })
            current = []
            current_start = segment["start"]
            total = 0.0

        current.append(segment)
        total += float(segment["duration"])

    if current:
        chunks.append({
            "start": float(current_start),
            "end": float(current_start + total),
            "segments": current,
        })

    return chunks

# -------------------------
# Google Docs transcript export
# -------------------------

def format_timestamp(seconds: float) -> str:
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_transcript_text(segments: List[dict]) -> str:
    lines = []
    for segment in segments:
        timestamp = format_timestamp(segment["start"])
        start = float(segment["start"])
        duration = float(segment.get("duration", 0.0))
        lines.append(f"[{timestamp} | start={start:.2f}s | dur={duration:.2f}s] {segment['text']}")
    return "\n".join(lines)



def google_credential_identity() -> dict[str, str]:
    """Report which configured service-account identity Google clients will use."""
    source = ""
    email = ""
    if GOOGLE_CREDENTIALS:
        source = "GOOGLE_CREDENTIALS"
        try:
            info = json.loads(GOOGLE_CREDENTIALS)
            email = str(info.get("client_email") or "").strip()
        except Exception:
            email = "<invalid-json>"
    elif GOOGLE_SERVICE_ACCOUNT_FILE:
        source = "GOOGLE_SERVICE_ACCOUNT_FILE"
        try:
            info = json.loads(Path(GOOGLE_SERVICE_ACCOUNT_FILE).read_text(encoding="utf-8"))
            email = str(info.get("client_email") or "").strip()
        except Exception:
            email = "<unreadable-file>"
    elif GOOGLE_CLIENT_EMAIL and GOOGLE_PRIVATE_KEY:
        source = "GOOGLE_CLIENT_EMAIL"
        email = str(GOOGLE_CLIENT_EMAIL).strip()
    return {"source": source, "client_email": email}


def get_google_services():
    scopes = [
        "https://www.googleapis.com/auth/drive",
        "https://www.googleapis.com/auth/documents",
        "https://www.googleapis.com/auth/spreadsheets",
    ]
    if GOOGLE_CREDENTIALS:
        info = json.loads(GOOGLE_CREDENTIALS)
        creds = service_account.Credentials.from_service_account_info(info, scopes=scopes)
    elif GOOGLE_SERVICE_ACCOUNT_FILE:
        creds = service_account.Credentials.from_service_account_file(
            GOOGLE_SERVICE_ACCOUNT_FILE,
            scopes=scopes,
        )
    elif GOOGLE_CLIENT_EMAIL and GOOGLE_PRIVATE_KEY:
        private_key = GOOGLE_PRIVATE_KEY.replace("\\n", "\n")
        info = {
            "type": "service_account",
            "client_email": GOOGLE_CLIENT_EMAIL,
            "private_key": private_key,
            "token_uri": "https://oauth2.googleapis.com/token",
        }
        if GOOGLE_PRIVATE_KEY_ID:
            info["private_key_id"] = GOOGLE_PRIVATE_KEY_ID
        if GOOGLE_PROJECT_ID:
            info["project_id"] = GOOGLE_PROJECT_ID
        if GOOGLE_CLIENT_ID:
            info["client_id"] = GOOGLE_CLIENT_ID
        creds = service_account.Credentials.from_service_account_info(info, scopes=scopes)
    else:
        raise RuntimeError(
            "Google credentials not configured (GOOGLE_CREDENTIALS, "
            "GOOGLE_SERVICE_ACCOUNT_FILE, or GOOGLE_CLIENT_EMAIL + GOOGLE_PRIVATE_KEY)"
        )

    drive_service = build("drive", "v3", credentials=creds, cache_discovery=False)
    docs_service = build("docs", "v1", credentials=creds, cache_discovery=False)
    sheets_service = build("sheets", "v4", credentials=creds, cache_discovery=False)
    return drive_service, docs_service, sheets_service


def create_transcript_doc(video_id: str, segments: List[dict]) -> Dict[str, str]:
    if not DRIVE_FOLDER_ID:
        raise RuntimeError("Drive folder id not configured (Drive_Folder_ID/DRIVE_FOLDER_ID)")

    drive_service, docs_service, _ = get_google_services()
    title = f"{video_id} Full transcript"
    file_metadata = {
        "name": title,
        "mimeType": "application/vnd.google-apps.document",
        "parents": [DRIVE_FOLDER_ID],
    }
    file_obj = drive_service.files().create(
        body=file_metadata,
        fields="id, parents",
        supportsAllDrives=True,
    ).execute()
    doc_id = file_obj["id"]

    transcript_text = build_transcript_text(segments)
    docs_service.documents().batchUpdate(
        documentId=doc_id,
        body={
            "requests": [
                {"insertText": {"location": {"index": 1}, "text": transcript_text}}
            ]
        },
    ).execute()

    return {
        "document_id": doc_id,
        "document_url": f"https://docs.google.com/document/d/{doc_id}/edit",
    }


def download_youtube_video(video_id: str, youtube_url: Optional[str], workdir: Path) -> Path:
    """Use the same resilient yt-dlp source recovery pattern as Audio Master."""
    from source_ingestion import download_youtube_resilient

    source_url = youtube_url or f"https://www.youtube.com/watch?v={video_id}"
    return download_youtube_resilient(video_id, source_url, workdir)

def cleanup_old_temp_downloads(max_age_hours: int = 24) -> None:
    cutoff = time.time() - (max_age_hours * 3600)
    tmp_root = Path("/tmp")
    for path in tmp_root.glob("clips_*"):
        try:
            if not path.is_dir():
                continue
            if path.stat().st_mtime >= cutoff:
                continue
            shutil.rmtree(path, ignore_errors=True)
        except Exception as exc:
            logger.warning("Failed to cleanup temp dir %s: %s", path, exc)


def _probe_video_dimensions(video_path: Path) -> tuple[int, int]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError("Unable to read video dimensions")
    return width, height


def _load_face_cascade():
    import cv2

    candidates = [
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml",
        Path("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"),
        Path("/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml"),
    ]
    for path in candidates:
        if not path.is_file():
            continue
        cascade = cv2.CascadeClassifier(str(path))
        if not cascade.empty():
            logger.info("OpenCV speaker tracker face model=%s", path)
            return cascade
    logger.warning("OpenCV face model unavailable; motion/center tracking will be used")
    return None


def _motion_center(previous_gray, gray) -> Optional[float]:
    import cv2
    import numpy as np

    if previous_gray is None or previous_gray.shape != gray.shape:
        return None
    delta = cv2.absdiff(previous_gray, gray)
    delta = cv2.GaussianBlur(delta, (9, 9), 0)
    _, mask = cv2.threshold(delta, 24, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8)
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    meaningful = [contour for contour in contours if cv2.contourArea(contour) >= 400]
    if not meaningful:
        return None
    weighted_x = 0.0
    total_area = 0.0
    for contour in meaningful:
        area = float(cv2.contourArea(contour))
        x, _, width, _ = cv2.boundingRect(contour)
        weighted_x += (x + width / 2) * area
        total_area += area
    return (weighted_x / total_area) / gray.shape[1] if total_area else None


def _estimate_speaker_track(
    video_path: Path, start: float, duration: float
) -> list[tuple[float, float]]:
    """Track the active foreground face without chasing brief background detections."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    sample_seconds = max(0.5, float(os.getenv("SPEAKER_TRACK_SAMPLE_SECONDS", "1.0")))
    frame_step = max(1, int(round(fps * sample_seconds)))
    total_frames = max(1, int(round(duration * fps)))
    cascade = _load_face_cascade()
    samples: list[tuple[float, float]] = []
    previous_gray = None
    previous_center = 0.5
    previous_box = None
    smoothed_center = 0.5
    pending_switch_center: Optional[float] = None
    pending_switch_count = 0
    lost_samples = 0
    switch_distance = max(
        0.08, float(os.getenv("SPEAKER_SWITCH_DISTANCE", "0.18"))
    )
    switch_confirmations = max(
        2, int(os.getenv("SPEAKER_SWITCH_CONFIRMATIONS", "3"))
    )
    frame_number = 0

    while frame_number <= total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * fps)) + frame_number)
        ok, frame = cap.read()
        if not ok:
            break
        scale = min(1.0, 720.0 / max(frame.shape[:2]))
        analysis_frame = (
            cv2.resize(frame, None, fx=scale, fy=scale)
            if scale < 1.0
            else frame
        )
        gray = cv2.cvtColor(analysis_frame, cv2.COLOR_BGR2GRAY)
        faces = []
        if cascade is not None:
            faces = list(
                cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(40, 40),
                )
            )

        selected = None
        selected_score = -1.0
        frame_area = float(gray.shape[0] * gray.shape[1])
        for x, y, width, height in faces:
            center = (x + width / 2) / gray.shape[1]
            area_score = (width * height) / frame_area
            continuity = max(0.0, 1.0 - abs(center - previous_center) / 0.35)
            motion_score = 0.0
            if previous_gray is not None and previous_gray.shape == gray.shape:
                y2, x2 = min(gray.shape[0], y + height), min(gray.shape[1], x + width)
                if y2 > y and x2 > x:
                    motion_score = float(
                        np.mean(cv2.absdiff(previous_gray[y:y2, x:x2], gray[y:y2, x:x2]))
                    ) / 255.0
            foreground = min(1.0, area_score * 30.0)
            score = foreground * 2.5 + motion_score * 3.0 + continuity * 1.5
            if previous_box is not None and abs(center - previous_center) < 0.12:
                score += 0.75
            if score > selected_score:
                selected_score = score
                selected = (center, (x, y, width, height))

        if selected is None:
            lost_samples += 1
            pending_switch_center = None
            pending_switch_count = 0
            # A short detection loss must not make the crop chase motion or another face.
            if lost_samples <= 2:
                target_center = previous_center
            else:
                target_center = _motion_center(previous_gray, gray)
                if target_center is None:
                    target_center = previous_center
        else:
            lost_samples = 0
            detected_center, detected_box = selected
            if abs(detected_center - previous_center) >= switch_distance:
                if (
                    pending_switch_center is not None
                    and abs(detected_center - pending_switch_center) < 0.08
                ):
                    pending_switch_count += 1
                    pending_switch_center = (
                        pending_switch_center * (pending_switch_count - 1)
                        + detected_center
                    ) / pending_switch_count
                else:
                    pending_switch_center = detected_center
                    pending_switch_count = 1
                if pending_switch_count >= switch_confirmations:
                    target_center = pending_switch_center
                    previous_box = detected_box
                    pending_switch_center = None
                    pending_switch_count = 0
                else:
                    target_center = previous_center
            else:
                pending_switch_center = None
                pending_switch_count = 0
                target_center = detected_center
                previous_box = detected_box

        # This smooths noisy analysis samples only. The rendered crop is stationary
        # inside each framing section and never exposes this interpolation.
        if abs(target_center - smoothed_center) < 0.025:
            target_center = smoothed_center
        smoothed_center = 0.72 * smoothed_center + 0.28 * target_center
        smoothed_center = max(0.0, min(1.0, smoothed_center))
        previous_center = smoothed_center
        samples.append((frame_number / fps, smoothed_center))
        previous_gray = gray
        frame_number += frame_step

    cap.release()
    if not samples:
        return [(0.0, 0.5), (max(duration, 0.1), 0.5)]
    if samples[-1][0] < duration:
        samples.append((duration, samples[-1][1]))
    return samples


def _detect_audio_pause_boundaries(
    video_path: Path, start: float, duration: float
) -> list[float]:
    """Return clip-relative pause endpoints that can hide a deliberate reframe."""
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(video_path),
        "-af",
        "silencedetect=noise=-35dB:d=0.18",
        "-f",
        "null",
        "-",
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=max(30, int(duration) + 15)
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("Pause detection unavailable: %s", exc)
        return []
    output = completed.stderr or ""
    return [
        value
        for value in (
            float(match)
            for match in re.findall(r"silence_end:\\s*([0-9.]+)", output)
        )
        if 0.0 < value < duration
    ]


def _plan_framing_sections(
    samples: list[tuple[float, float]],
    duration: float,
    preferred_boundaries: Optional[list[float]] = None,
) -> list[tuple[float, float]]:
    """Plan stationary 3–7 second crops, preferring pauses and tracking cuts."""
    from statistics import median

    if not samples:
        return [(0.0, 0.5)]
    target_seconds = min(
        7.0, max(3.0, float(os.getenv("SPEAKER_REFRAME_SECONDS", "4.0")))
    )
    minimum_seconds = min(
        target_seconds,
        max(3.0, float(os.getenv("SPEAKER_REFRAME_MIN_SECONDS", "3.0"))),
    )
    maximum_seconds = max(
        target_seconds,
        min(7.0, float(os.getenv("SPEAKER_REFRAME_MAX_SECONDS", "7.0"))),
    )
    movement_threshold = max(
        0.02, float(os.getenv("SPEAKER_REFRAME_THRESHOLD", "0.07"))
    )

    preferred = list(preferred_boundaries or [])
    # Abrupt, persistent position changes are useful proxies for a camera cut or
    # speaker change. Slow movement is intentionally not turned into crop motion.
    for index in range(1, len(samples)):
        if abs(samples[index][1] - samples[index - 1][1]) >= movement_threshold * 1.5:
            preferred.append(samples[index][0])
    preferred = sorted(set(round(value, 3) for value in preferred if 0 < value < duration))

    boundaries = [0.0]
    cursor = 0.0
    while duration - cursor > maximum_seconds:
        low = cursor + minimum_seconds
        # Leave at least the minimum hold for the final section too.
        high = min(cursor + maximum_seconds, duration - minimum_seconds)
        ideal = min(cursor + target_seconds, high)
        choices = [value for value in preferred if low <= value <= high]
        boundary = min(choices, key=lambda value: abs(value - ideal)) if choices else ideal
        boundaries.append(boundary)
        cursor = boundary
    if boundaries[-1] < duration:
        boundaries.append(duration)

    sections: list[tuple[float, float]] = []
    previous_center: Optional[float] = None
    for index in range(len(boundaries) - 1):
        section_start = boundaries[index]
        section_end = boundaries[index + 1]
        centers = [
            center
            for timestamp, center in samples
            if section_start <= timestamp < section_end
        ]
        proposed_center = median(centers) if centers else (
            previous_center if previous_center is not None else 0.5
        )
        proposed_center = max(0.0, min(1.0, float(proposed_center)))
        if (
            previous_center is not None
            and abs(proposed_center - previous_center) < movement_threshold
        ):
            proposed_center = previous_center
        if previous_center is None or proposed_center != previous_center:
            sections.append((section_start, proposed_center))
            previous_center = proposed_center

    return sections or [(0.0, 0.5)]


def _stepped_crop_expression(
    sections: list[tuple[float, float]], width: int, target_width: int
) -> str:
    """Build an FFmpeg crop expression with hard holds and intentional snaps."""
    positions = [
        (
            timestamp,
            max(
                0,
                min(
                    width - target_width,
                    int(center * width) - target_width // 2,
                ),
            ),
        )
        for timestamp, center in sections
    ]
    expression = str(positions[-1][1])
    for index in range(len(positions) - 2, -1, -1):
        next_timestamp = positions[index + 1][0]
        expression = (
            f"if(lt(t,{next_timestamp:.3f}),{positions[index][1]},{expression})"
        )
    return expression



def _estimate_dual_participant_tracks(
    video_path: Path, start: float, duration: float
) -> Optional[tuple[float, float]]:
    """Return persistent left/right participant centers for split-screen sources."""
    import cv2
    from statistics import median

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    sample_seconds = max(0.5, float(os.getenv("DUAL_TRACK_SAMPLE_SECONDS", "1.0")))
    frame_step = max(1, int(round(fps * sample_seconds)))
    total_frames = max(1, int(round(duration * fps)))
    cascade = _load_face_cascade()
    if cascade is None:
        cap.release()
        return None

    left_centers: list[float] = []
    right_centers: list[float] = []
    sampled = 0
    frame_number = 0
    while frame_number <= total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * fps)) + frame_number)
        ok, frame = cap.read()
        if not ok:
            break
        sampled += 1
        scale = min(1.0, 720.0 / max(frame.shape[:2]))
        analysis = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        gray = cv2.cvtColor(analysis, cv2.COLOR_BGR2GRAY)
        faces = list(cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
        ))
        # Prefer prominent faces and require meaningful horizontal separation.
        faces.sort(key=lambda box: box[2] * box[3], reverse=True)
        pair = None
        for first_index, first in enumerate(faces[:4]):
            for second in faces[first_index + 1:4]:
                first_center = (first[0] + first[2] / 2) / gray.shape[1]
                second_center = (second[0] + second[2] / 2) / gray.shape[1]
                if abs(first_center - second_center) >= 0.22:
                    pair = tuple(sorted((first_center, second_center)))
                    break
            if pair:
                break
        if pair:
            left_centers.append(pair[0])
            right_centers.append(pair[1])
        frame_number += frame_step
    cap.release()

    required_fraction = min(
        0.9, max(0.25, float(os.getenv("DUAL_TRACK_MIN_FRACTION", "0.50")))
    )
    if sampled < 2 or len(left_centers) / sampled < required_fraction:
        return None
    left = float(median(left_centers))
    right = float(median(right_centers))
    if right - left < 0.22:
        return None
    return left, right


def _participant_horizontal_zones(
    width: int, centers: tuple[float, float]
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Create non-overlapping source lanes so one speaker crop never bleeds into the other."""
    left, right = sorted(centers)
    boundary = int(round(((left + right) / 2.0) * width))
    gutter_ratio = min(
        0.08, max(0.0, float(os.getenv("PARTICIPANT_BOUNDARY_GUTTER_RATIO", "0.015")))
    )
    gutter = int(round(width * gutter_ratio))
    left_end = max(2, min(width - 2, boundary - gutter))
    right_start = min(width - 2, max(2, boundary + gutter))
    if right_start <= left_end:
        midpoint = max(2, min(width - 2, boundary))
        left_end = midpoint
        right_start = midpoint
    return (0, left_end), (right_start, width)


def _bounded_crop_x(
    center: float, width: int, crop_width: int, zone: tuple[int, int]
) -> int:
    """Center a crop on a face while keeping every pixel inside its participant lane."""
    zone_start, zone_end = zone
    usable_width = max(2, zone_end - zone_start)
    crop_width = min(crop_width, usable_width)
    preferred = int(round(center * width)) - crop_width // 2
    return max(zone_start, min(zone_end - crop_width, preferred))


def _stacked_panel_geometry(
    width: int,
    height: int,
    center: float,
    zone: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Return a 9:8 panel crop that stays entirely inside one participant lane."""
    zone_start, zone_end = zone
    zone_width = max(2, zone_end - zone_start)
    ideal_width = min(zone_width, int(height * 9 / 8))
    ideal_width = max(2, ideal_width - ideal_width % 2)
    crop_width = ideal_width
    crop_height = height
    if crop_width < int(height * 9 / 8):
        # A split-screen lane can be narrower than a 9:8 panel. In that case,
        # crop vertically rather than stealing pixels from the other speaker.
        crop_height = min(height, int(crop_width * 8 / 9))
        crop_height = max(2, crop_height - crop_height % 2)
    x = _bounded_crop_x(center, width, crop_width, zone)
    # Top-anchor the reduced-height crop to protect heads/faces.
    y = 0
    return crop_width, crop_height, x, y


def _stacked_participant_filter(
    width: int, height: int, centers: tuple[float, float]
) -> str:
    """Crop each participant only inside their source lane, then stack them."""
    zones = _participant_horizontal_zones(width, centers)
    first = _stacked_panel_geometry(width, height, centers[0], zones[0])
    second = _stacked_panel_geometry(width, height, centers[1], zones[1])
    return (
        f"split=2[p0][p1];"
        f"[p0]crop={first[0]}:{first[1]}:{first[2]}:{first[3]},"
        "scale=1080:960:force_original_aspect_ratio=increase,"
        "crop=1080:960[top];"
        f"[p1]crop={second[0]}:{second[1]}:{second[2]}:{second[3]},"
        "scale=1080:960:force_original_aspect_ratio=increase,"
        "crop=1080:960[bottom];"
        "[top][bottom]vstack=inputs=2[v]"
    )


def _build_vertical_filter(
    video_path: Path, start: float, duration: float
) -> tuple[str, bool]:
    """Choose stable single-person framing or a two-person stacked composition."""
    width, height = _probe_video_dimensions(video_path)
    if os.getenv("ACTIVE_SPEAKER_LAYOUT_ENABLED", "true").lower() not in {
        "0", "false", "no", "off"
    }:
        from active_speaker import build_active_speaker_filter

        active_filter = build_active_speaker_filter(
            video_path, start, duration, width, height, _load_face_cascade
        )
        if active_filter:
            return active_filter, True
    # Face locations or a disabled tracker do not establish a safe camera-tile crop.
    from camera_layout import blurred_full_frame
    return blurred_full_frame(), True

def _build_crop_filter(video_path: Path, start: float, duration: float) -> str:
    width, height = _probe_video_dimensions(video_path)
    target_width = min(width, int(height * 9 / 16))
    target_width = max(2, target_width - (target_width % 2))
    samples = _estimate_speaker_track(video_path, start, duration)
    pause_boundaries = _detect_audio_pause_boundaries(video_path, start, duration)
    sections = _plan_framing_sections(samples, duration, pause_boundaries)
    crop_expression = _stepped_crop_expression(sections, width, target_width)
    logger.info(
        "Speaker reframing duration=%.2fs sections=%s pauses=%s",
        duration,
        len(sections),
        len(pause_boundaries),
    )
    return f"crop={target_width}:{height}:x='{crop_expression}':y=0"


def _audio_max_volume_db(
    media_path: Path, *, start: float | None = None, duration: float | None = None
) -> float | None:
    """Return max audio level in dB, or None when no audio stream is usable."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_type", "-of", "csv=p=0",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if probe.returncode != 0 or "audio" not in (probe.stdout or "").lower():
        return None

    command = ["ffmpeg", "-hide_banner", "-nostats", "-v", "info"]
    if start is not None:
        command += ["-ss", f"{max(0.0, start):.3f}"]
    if duration is not None:
        command += ["-t", f"{max(0.1, duration):.3f}"]
    command += [
        "-i", str(media_path),
        "-vn", "-af", "volumedetect",
        "-f", "null", "-",
    ]
    measured = subprocess.run(
        command, capture_output=True, text=True, timeout=180
    )
    if measured.returncode != 0:
        return None
    output = (measured.stderr or "") + "\n" + (measured.stdout or "")
    match = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", output)
    if not match:
        return None
    return float(match.group(1))


class SourceAudioReviewRequired(RuntimeError):
    def __init__(self, message, category):
        super().__init__(message)
        self.audio_failure_category = category


def _assert_source_audio(source_path: Path, *, start: float, duration: float, aspect: str) -> float:
    """Decode the actual passage and reject absent, corrupt or silent audio."""
    minimum_db = float(os.getenv("RENDER_AUDIO_MIN_MAX_DB", "-50"))
    import sys
    scope = getattr(sys.modules.get('clip_completion'), '_VALIDATED_SOURCE_AUDIO', None)
    scoped = scope.get() if scope is not None else None
    if scoped and scoped[0] == str(Path(source_path).resolve()):
        proof = scoped[3] or {}
        level = proof.get('max_volume_db')
        if (scoped[1] == start and abs(scoped[2]-(start+duration)) < 1e-9
                and proof.get('status') == 'VERIFIED' and proof.get('minimum_db') == minimum_db
                and type(level) in (int,float) and math.isfinite(level) and level >= minimum_db):
            return level
    source_level = _audio_max_volume_db(source_path, start=start, duration=duration)
    if source_level is None:
        raise SourceAudioReviewRequired(f"{aspect} source segment has no usable audio stream; refusing silent render", 'SOURCE_AUDIO_UNAVAILABLE')
    if source_level < minimum_db:
        raise SourceAudioReviewRequired(f"{aspect} source segment is effectively silent (max_volume={source_level:.1f} dB, minimum={minimum_db:.1f} dB)", 'PASSAGE_AUDIO_SILENT')
    return source_level


def _assert_render_audio(
    source_path: Path,
    output_path: Path,
    *,
    start: float,
    duration: float,
    aspect: str,
) -> None:
    """Reject missing/silent source or output audio before Drive upload."""
    minimum_db = float(os.getenv("RENDER_AUDIO_MIN_MAX_DB", "-50"))
    source_level = _assert_source_audio(source_path, start=start, duration=duration, aspect=aspect)

    output_level = _audio_max_volume_db(output_path)
    if output_level is None:
        raise RuntimeError(
            f"{aspect} rendered file has no usable audio stream; refusing upload"
        )
    if output_level < minimum_db:
        raise RuntimeError(
            f"{aspect} rendered file is effectively silent "
            f"(max_volume={output_level:.1f} dB, minimum={minimum_db:.1f} dB)"
        )
    logger.info(
        "RENDER_AUDIO_VALIDATED aspect=%s source_max_db=%.1f output_max_db=%.1f",
        aspect,
        source_level,
        output_level,
    )


def create_clip_file(video_path: Path, start: float, duration: float, output_path: Path, *, framing_mode=None) -> None:
    from active_speaker import reset_framing_plan
    reset_framing_plan()
    if framing_mode == 'blurred':
        from camera_layout import blurred_full_frame
        vertical_filter, complex_filter = blurred_full_frame(), True
    else:
        vertical_filter, complex_filter = _build_vertical_filter(video_path, start, duration)
    command = [
        "ffmpeg",
        "-y",
        "-ss",
        str(float(start)),
        "-t",
        str(float(duration)),
        "-i",
        str(video_path),
    ]
    if complex_filter:
        command.extend([
            "-filter_complex", vertical_filter,
            "-map", "[v]",
            "-map", "0:a?",
        ])
    else:
        command.extend([
            "-vf", f"{vertical_filter},scale=1080:1920",
            "-map", "0:v:0",
            "-map", "0:a:0?",
        ])
    command.extend([
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(output_path),
    ])
    completed = subprocess.run(command, capture_output=True, text=True, timeout=3600)
    if completed.returncode != 0:
        raise RuntimeError(
            f"FFmpeg render failed with code {completed.returncode}: "
            f"{(completed.stderr or completed.stdout)[-3000:]}"
        )
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg render produced no usable clip: {output_path}")
    _assert_render_audio(video_path, output_path, start=start, duration=duration, aspect="9:16")
    from active_speaker import last_framing_plan
    plan = last_framing_plan()
    if not plan:
        plan = {'layout':'blurred_full_frame','framing_method':'blurred_full_frame','framing_policy':'whole-tile-or-blurred-v2','speaker_confidence':'uncertain','requires_framing_review':True,'basis':'tracking_disabled_or_insufficient'}
    if framing_mode == 'blurred':
        plan = {'layout': 'blurred_full_frame', 'framing_method':'blurred_full_frame', 'framing_policy':'whole-tile-or-blurred-v2', 'speaker_confidence':'not_inferred_owner_chose_full_frame', 'basis': 'owner_selected_full_frame', 'requires_framing_review': False}
    if plan:
        output_path.with_suffix('.framing.json').write_text(json.dumps(plan),encoding='utf-8')


def create_topic_segment_file(
    video_path: Path, start: float, duration: float, output_path: Path
) -> None:
    """Render a horizontal topic segment without applying the Shorts crop."""
    command = [
        "ffmpeg",
        "-y",
        "-ss",
        str(float(start)),
        "-t",
        str(float(duration)),
        "-i",
        str(video_path),
        "-map", "0:v:0",
        "-map", "0:a:0?",
        "-vf",
        "scale=1920:1080:force_original_aspect_ratio=decrease,"
        "pad=1920:1080:(ow-iw)/2:(oh-ih)/2",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=7200)
    if completed.returncode != 0:
        raise RuntimeError(
            f"FFmpeg 16:9 render failed with code {completed.returncode}: "
            f"{(completed.stderr or completed.stdout)[-3000:]}"
        )
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg 16:9 render produced no usable segment: {output_path}")
    _assert_render_audio(
        video_path,
        output_path,
        start=start,
        duration=duration,
        aspect="16:9",
    )


def attach_topic_segment_asset(
    segment: dict,
    video_id: str,
    video_path: Path,
    segment_number: int,
    vid_title: Optional[str] = None,
) -> dict:
    workdir = Path("/tmp") / f"topics_{video_id}"
    workdir.mkdir(parents=True, exist_ok=True)
    segment_name = f"{video_id}_Segment_{segment_number}.mp4"
    output_path = workdir / f".render-{uuid.uuid4().hex}-{segment_name}"
    start = float(segment.get("start", 0.0))
    duration = float(segment.get("duration", 0.0))
    if duration <= 0:
        raise RuntimeError("16:9 segment duration must be positive")
    segment = render_complete_clip(
        video_path, segment, output_path, create_topic_segment_file, "16:9"
    )
    uploaded = upload_clip_to_drive(output_path, segment_name, vid_title=vid_title,
        **({'verified_clip':segment} if segment.get('boundary_specification_id') else {}))
    return {
        **segment,
        "segment_number": segment_number,
        "segment_name": segment_name,
        "segment_url": uploaded["clip_url"],
        "folder_id": uploaded["folder_id"],
        **({'media_receipt_id':uploaded['media_receipt_id']} if uploaded.get('media_receipt_id') else {}),
    }


def _youtube_vid_title(youtube_url: str) -> str:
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


def _drive_title_folder(vid_title: Optional[str]) -> str:
    """Return the reusable Vid Title folder inside the configured output folder."""
    if not DRIVE_FOLDER_ID:
        raise RuntimeError("Drive folder id not configured (Drive_Folder_ID/DRIVE_FOLDER_ID)")
    folder_name = str(vid_title or "").strip()
    if not folder_name:
        raise RuntimeError("Vid Title is required before approved Ripped Shorts can be uploaded")

    drive_service, _, _ = get_google_services()
    safe_name = folder_name.replace("\\", "\\\\").replace("'", "\\'")
    query = (
        "mimeType = 'application/vnd.google-apps.folder' "
        f"and name = '{safe_name}' and '{DRIVE_FOLDER_ID}' in parents and trashed = false"
    )
    existing = drive_service.files().list(
        q=query,
        fields="files(id,name)",
        pageSize=1,
        supportsAllDrives=True,
        includeItemsFromAllDrives=True,
    ).execute().get("files", [])
    if existing:
        return existing[0]["id"]

    created = drive_service.files().create(
        body={
            "name": folder_name,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [DRIVE_FOLDER_ID],
        },
        fields="id,name",
        supportsAllDrives=True,
    ).execute()
    return created["id"]


def list_existing_rendered_assets(video_id: str, vid_title: str) -> dict:
    """Recover durable rendered Shorts and highlights from the Vid Title folder."""
    drive_service, _, _ = get_google_services()
    folder_id = _drive_title_folder(vid_title)
    safe_video_id = str(video_id or "").strip()
    query = f"'{folder_id}' in parents and trashed = false and mimeType = 'video/mp4'"
    files = []
    page_token = None
    while True:
        response = drive_service.files().list(
            q=query,
            fields="nextPageToken,files(id,name,webViewLink,modifiedTime,size)",
            pageSize=1000,
            pageToken=page_token,
            orderBy="modifiedTime desc",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ).execute()
        files.extend(response.get("files", []))
        page_token = response.get("nextPageToken")
        if not page_token:
            break

    # Multiple renders can have the same predictable filename. Keep the newest.
    newest_by_name = {}
    for item in files:
        name = str(item.get("name") or "")
        if name not in newest_by_name:
            newest_by_name[name] = item

    clips, highlights = [], []
    clip_pattern = re.compile(rf"^{re.escape(safe_video_id)}_Clip_(\d+)\.mp4$", re.I)
    segment_pattern = re.compile(rf"^{re.escape(safe_video_id)}_Segment_(\d+)\.mp4$", re.I)
    for name, item in newest_by_name.items():
        url = item.get("webViewLink") or f"https://drive.google.com/file/d/{item['id']}/view"
        clip_match = clip_pattern.fullmatch(name)
        segment_match = segment_pattern.fullmatch(name)
        if clip_match:
            clips.append({
                "candidate_number": int(clip_match.group(1)),
                "clip_url": url,
                "folder_id": folder_id,
                "drive_file_id": item["id"],
                "name": name,
            })
        elif segment_match:
            highlights.append({
                "segment_number": int(segment_match.group(1)),
                "segment_url": url,
                "folder_id": folder_id,
                "drive_file_id": item["id"],
                "name": name,
                "title": f"Highlight {int(segment_match.group(1))}",
            })
    clips.sort(key=lambda item: item["candidate_number"])
    highlights.sort(key=lambda item: item["segment_number"])
    return {"clips": clips, "highlights": highlights, "folder_id": folder_id}


def upload_clip_to_drive(
    clip_path: Path, clip_name: str, *, vid_title: Optional[str] = None,
    verified_clip: Optional[dict] = None
) -> dict:
    drive_service, _, _ = get_google_services()
    output_folder_id = _drive_title_folder(vid_title)
    file_metadata = {
        "name": clip_name,
        "parents": [output_folder_id],
    }
    if verified_clip is not None:
        from google_drive import retain_verified_clip
        def create(metadata):
            return drive_service.files().create(body=metadata,
                media_body=MediaFileUpload(str(clip_path), mimetype="video/mp4", resumable=True),
                fields="id", supportsAllDrives=True).execute()
        return retain_verified_clip(drive_service, clip_path, file_metadata, verified_clip, create)
    media = MediaFileUpload(str(clip_path), mimetype="video/mp4", resumable=True)
    uploaded = drive_service.files().create(
        body=file_metadata,
        media_body=media,
        fields="id, webViewLink",
        supportsAllDrives=True,
    ).execute()
    return {
        "clip_id": uploaded["id"],
        "clip_url": uploaded.get("webViewLink") or f"https://drive.google.com/file/d/{uploaded['id']}/view",
        "folder_id": output_folder_id,
    }


def download_video_asset(asset_url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(asset_url, stream=True, timeout=(10, 120)) as resp:
        resp.raise_for_status()
        with output_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)


def _seconds_to_timecode(seconds: float) -> str:
    total_seconds = int(max(0, math.floor(seconds)))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def attach_clip_assets(
    clips_payload: dict,
    video_id: str,
    youtube_url: Optional[str],
    video_path_override: Optional[Path] = None,
    vid_title: Optional[str] = None,
) -> dict:
    cleanup_old_temp_downloads(max_age_hours=24)
    segments = clips_payload.get("segments", [])
    if not segments:
        return clips_payload

    workdir = Path("/tmp") / f"clips_{video_id}"
    workdir.mkdir(parents=True, exist_ok=True)
    resolved_vid_title = str(vid_title or "").strip()
    if not resolved_vid_title:
        resolved_vid_title = _youtube_vid_title(
            youtube_url or f"https://www.youtube.com/watch?v={video_id}"
        )
    video_path = video_path_override or download_youtube_video(video_id, youtube_url, workdir)
    for idx, segment in enumerate(segments, start=1):
        start = float(segment.get("start", 0.0))
        duration = float(segment.get("duration", 0.0))
        end = segment.get("end")
        if duration <= 0 and end is not None:
            duration = max(0.0, float(end) - start)
        if duration <= 0:
            continue
        candidate_number = int(segment.get("candidate_number") or idx)
        clip_name = f"{video_id}_Clip_{candidate_number}.mp4"
        # Keep the user-facing Drive filename predictable while ensuring
        # simultaneous FFmpeg processes never write to the same local path.
        output_path = workdir / f".render-{uuid.uuid4().hex}-{clip_name}"
        renderer = create_clip_file
        if segment.get('framing_mode') == 'blurred':
            from functools import partial
            renderer = partial(create_clip_file, framing_mode='blurred')
        segment.update(render_complete_clip(video_path, segment, output_path, renderer, "9:16"))
        clip_info = upload_clip_to_drive(
            output_path, clip_name, vid_title=resolved_vid_title,
            **({'verified_clip':segment} if segment.get('boundary_specification_id') else {})
        )
        segment["clip_name"] = clip_name
        segment["clip_url"] = clip_info["clip_url"]
        segment["folder_id"] = clip_info["folder_id"]
        if clip_info.get('media_receipt_id'):
            segment['media_receipt_id'] = clip_info['media_receipt_id']
    return clips_payload


def prepare_framing_review(request_id, asset_id, source, original, rendered):
    """Preview generation inside the existing explicit render action, not a worker."""
    import hashlib
    import clip_review_state as review
    if any(r['asset_id'] == asset_id and r['kind'] == 'framing' for r in review.reviews(request_id)):
        return
    from audio_master_handoff import DATA_DIR
    target = DATA_DIR / 'review-previews' / request_id
    target.mkdir(parents=True, exist_ok=True)
    start, end = float(rendered['start']), float(rendered['end'])
    path = target / (hashlib.sha256(f'{asset_id}:{start}:{end}:blur-v1'.encode()).hexdigest() + '.mp4')
    # Existing renderer validates streams, dimensions, duration and audible audio.
    if not path.is_file():
        temporary = path.with_name(path.stem + '-pending.mp4')
        try:
            create_clip_file(source, start, end-start, temporary, framing_mode='blurred')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
            temporary.with_suffix('.framing.json').unlink(missing_ok=True)
    from clip_completion import media_duration
    if _probe_video_dimensions(path) != (1080,1920) or abs(media_duration(path) - (end-start)) > .25:
        raise ValueError('Framing preview dimensions or duration invalid')
    _assert_render_audio(source, path, start=start, duration=end-start, aspect='9:16')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    media = {'blurred': {'local_path': str(path), 'size': path.stat().st_size, 'sha256': digest}}
    plan = rendered.get('framing_plan') or {}
    if plan.get('sections') and all(primary is not None for _, primary in plan['sections']) and not plan.get('requires_framing_review'):
        match = re.search(r'/file/d/([A-Za-z0-9_-]+)', rendered.get('clip_url') or '')
        if match:
            media['smart'] = {'drive_file_id': match.group(1)}
    with __import__('contextlib').closing(review.connect()) as db:
        row = db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?', (request_id,)).fetchone()
        state = json.loads(row['state_json'])
    review.register(request_id, asset_id, 'framing', [float(original['start']), float(original['end'])],
        [start,end], media, {'source_video_id': state['parsed']['video_id'], 'source_duration': media_duration(source),
        'verified_media': True, 'preview_bounds': [start,end], 'timing_provenance': 'existing_verified_render',
        'optional_reference': True,
        'explanation': 'Optional framing reference. Review the verified finished video on its main card; request a framing adjustment only if needed.'}, notify=False)


def openai_clip_prompt(transcript_segments: List[dict], prompt_override: Optional[str]) -> str:
    base_prompt = (
        "TASK\n"
        "You are a highlight editor for ANY type of content. Review the ENTIRE transcript in chronological order "
        "and select the best short-form clips.\n"
        "Return all distinct qualified 10–90 second complete thoughts. Prioritize quality and standalone clarity. "
        "Do not force a clip count or pad weak material.\n"
        "You MUST scan the full transcript before selecting any clips.\n\n"
        "TRANSCRIPT FORMAT (YOU MUST FOLLOW THIS)\n"
        "- Each transcript line is already time-aligned and looks like:\n"
        "  [MM:SS | start=###.##s | dur=##.##s] text...\n"
        "- The transcript is an ordered timeline. Do NOT reorder lines.\n"
        "- You may create a clip by selecting ONE line OR combining MULTIPLE ADJACENT lines only.\n"
        "- Never combine non-adjacent lines.\n"
        "- For a combined clip:\n"
        "  - start = start of the first included line\n"
        "  - end = (start of last included line) + (dur of last included line)\n"
        "  - duration = end - start\n"
        "  - transcript = exact concatenation of included texts, in order\n"
        "- Use timestamps EXACTLY as provided. Do not guess.\n\n"
        "HARD REQUIREMENTS\n"
        "- Each chosen clip MUST be 10–90 seconds.\n"
        "- Each clip MUST be a complete, standalone thought (no cut-off setup, mid-sentence starts, "
        "or missing payoff).\n"
        "- Every clip MUST represent a complete sentence or complete thought.\n"
        "- Finish the selected sentence/payoff where possible. End before the opening words of a new sentence, topic, or tangent.\n"
        "- Each clip MUST deliver at least one of: an impactful lesson, a strong insight, or a quotable line.\n"
        "- Do NOT paraphrase, rewrite, infer missing context, or fabricate.\n"
        "- Do NOT return duplicate or near-duplicate complete clips; each clip must be materially distinct.\n"
        "- Clips MAY overlap in time when overlap is needed to preserve two different complete thoughts.\n"
        "- Reusing a short setup is allowed, but do not return the same lesson, payoff, or complete clip twice.\n"
        "- Spread selections across the full eligible timeline instead of clustering around one section.\n"
        "- Prefer excellent complete thoughts; never pad the result to a target count.\n"
        "- Avoid repeated lessons, examples, stories, claims, setups, and payoffs; maximize topical variety.\n\n"
        "PROCESS\n"
        "1) First pass: classify content_type, determine main_theme, 3–8 key ideas, and useful topic keywords.\n"
        "2) Second pass: build a larger candidate pool across the beginning, middle, and end.\n"
        "3) Remove clips that duplicate a complete thought, lack their setup/payoff, or cut a sentence.\n"
        "4) Rank all remaining distinct, qualified candidates without a target count.\n"
        "5) Categorize each clip using the MASTER CATEGORY LIST.\n\n"
        "MASTER CATEGORY LIST (choose ONE per clip)\n"
        "- inspiration\n"
        "- education\n"
        "- humor\n"
        "- story\n"
        "- insight\n"
        "- call-to-action\n"
        "- controversy\n"
        "- behind-the-scenes\n"
        "- social-proof\n"
        "- empathy\n"
        "- mindset\n"
        "- leadership\n"
        "- business\n"
        "- science-tech\n"
        "- lifestyle\n"
        "- spirituality\n"
        "- community\n"
        "- quote\n\n"
        "SCORING (0–100)\n"
        "- Hook strength in first 2–3 seconds (0–30)\n"
        "- Standalone clarity / completeness (0–25)\n"
        "- Impact (emotion/usefulness/novelty) (0–25)\n"
        "- Shareability / quoteability (0–10)\n"
        "- Variety contribution vs other picks (0–10)\n\n"
        "OUTPUT FORMAT (STRICT JSON ONLY)\n"
        "{\n"
        "  \"analysis\": {\n"
        "    \"content_type\": \"church | podcast | livestream | interview | teaching | other\",\n"
        "    \"main_theme\": \"string\",\n"
        "    \"key_ideas\": [\"string\", \"string\"],\n"
        "    \"keywords\": [\"string\", \"string\"]\n"
        "  },\n"
        "  \"segments\": [\n"
        "    {\n"
        "      \"video_id\": \"string\",\n"
        "      \"start\": number,\n"
        "      \"end\": number,\n"
        "      \"duration\": number,\n"
        "      \"transcript\": \"string\",\n"
        "      \"score\": number,\n"
        "      \"category\": \"inspiration\" | \"education\" | \"humor\" | \"story\" | \"insight\" | "
        "\"call-to-action\" | \"controversy\" | \"behind-the-scenes\" | \"social-proof\" | \"empathy\" | "
        "\"mindset\" | \"leadership\" | \"business\" | \"science-tech\" | \"lifestyle\" | \"spirituality\" | "
        "\"community\" | \"quote\",\n"
        "      \"reason\": \"short justification\",\n"
        "      \"source_lines\": [\n"
        "        \"[MM:SS | start=###.##s | dur=##.##s] ...\",\n"
        "        \"[MM:SS | start=###.##s | dur=##.##s] ...\"\n"
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}\n\n"
        "If nothing qualifies:\n"
        "{ \"analysis\": {\"content_type\": \"other\", \"main_theme\": \"\", "
        "\"key_ideas\": [], \"keywords\": []}, \"segments\": [] }\n"
    )
    if prompt_override:
        base_prompt += (
            "\n\nADDITIONAL DISCOVERY REQUIREMENTS\n"
            + str(prompt_override).strip()
            + "\n"
        )

    def _mmss(seconds: float) -> str:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"

    video_id = ""
    lines = []
    for seg in transcript_segments:
        start = float(seg["start"])
        dur = float(seg["duration"])
        text = str(seg["text"]).replace("\n", " ").strip()
        video_id = seg.get("video_id", video_id) or video_id
        lines.append(f"[{_mmss(start)} | start={start:.2f}s | dur={dur:.2f}s] {text}")

    transcript_block = "\n".join(lines)

    return (
        f"{base_prompt}\n\n"
        f"VIDEO_ID: {video_id or 'unknown'}\n"
        "TRANSCRIPT_TIMELINE (chronological, do not reorder):\n"
        f"{transcript_block}"
    )


def call_openai_for_clips(transcript_segments: List[dict], prompt_override: Optional[str]) -> dict:
    started=time.monotonic()
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not configured")

    prompt = openai_clip_prompt(transcript_segments, prompt_override)
    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that returns strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    resp = None
    last_error = None
    for attempt in range(1, OPENAI_CLIP_ATTEMPTS + 1):
        try:
            logger.info(
                "OpenAI clip selection attempt=%s/%s model=%s transcript_segments=%s read_timeout=%ss",
                attempt,
                OPENAI_CLIP_ATTEMPTS,
                OPENAI_MODEL,
                len(transcript_segments),
                OPENAI_CLIP_TIMEOUT_SECONDS,
            )
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=(15, OPENAI_CLIP_TIMEOUT_SECONDS),
            )
            if resp.status_code == 200:
                break
            if resp.status_code not in {408, 409, 429} and resp.status_code < 500:
                raise RuntimeError(f"OpenAI API error ({resp.status_code}): {resp.text}")
            last_error = RuntimeError(
                f"OpenAI retryable API error ({resp.status_code}): {resp.text[:1000]}"
            )
        except (requests.ReadTimeout, requests.ConnectionError) as exc:
            last_error = exc
            logger.warning(
                "OpenAI clip selection attempt=%s/%s failed: %s",
                attempt,
                OPENAI_CLIP_ATTEMPTS,
                exc,
            )
        if attempt < OPENAI_CLIP_ATTEMPTS:
            time.sleep(min(10, 2 ** attempt))
    if resp is None or resp.status_code != 200:
        raise RuntimeError(
            "OpenAI clip selection failed after "
            f"{OPENAI_CLIP_ATTEMPTS} attempts with "
            f"{OPENAI_CLIP_TIMEOUT_SECONDS}s read timeout: {last_error}"
        )
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    raw_content = content.strip()
    if raw_content.startswith("```"):
        lines = raw_content.splitlines()
        if len(lines) >= 2:
            raw_content = "\n".join(lines[1:-1]).strip()
    try:
        result=json.loads(raw_content)
    except json.JSONDecodeError:
        start = raw_content.find("{")
        end = raw_content.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                result=json.loads(raw_content[start : end + 1])
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"OpenAI response was not valid JSON: {raw_content}") from exc
        else:
            raise RuntimeError(f"OpenAI response was not valid JSON: {raw_content}")
    if isinstance(result,dict):
        from production_intelligence import prompt_evidence
        result['selection_provenance']={**(result.get('selection_provenance') or {}),
            **prompt_evidence(OPENAI_MODEL,prompt,'9:16',usage=data.get('usage'),
                elapsed_seconds=time.monotonic()-started,attempt=attempt)}
    return result


def write_clips_to_sheet(
    sheet_id: str,
    sheet_tab: str,
    clips_payload: dict,
    video_id: str,
    transcript_segments: List[dict],
) -> dict:
    _, _, sheets_service = get_google_services()
    segments = clips_payload.get("segments", [])
    transcript_lookup = {seg["start"]: seg["text"] for seg in transcript_segments}
    values = []
    for segment in segments:
        start = segment.get("start", 0.0)
        duration = segment.get("duration", 0.0)
        text = segment.get("transcript") or transcript_lookup.get(start, "")
        values.append([
            video_id,
            start,
            duration,
            text,
            segment.get("score"),
            segment.get("category") or segment.get("primary_category"),
            segment.get("reason"),
            segment.get("clip_url", ""),
            segment.get("clip_name", ""),
        ])
    if not values:
        values = [[video_id, "", "", "", "", "", "No segments returned", "", ""]]

    existing = sheets_service.spreadsheets().values().get(
        spreadsheetId=sheet_id,
        range=f"{sheet_tab}!A:A",
    ).execute()
    existing_values = existing.get("values", [])
    if not existing_values:
        start_row = 2
    else:
        start_row = len(existing_values) + 1
    range_name = f"{sheet_tab}!A{start_row}"
    result = sheets_service.spreadsheets().values().update(
        spreadsheetId=sheet_id,
        range=range_name,
        valueInputOption="RAW",
        body={"values": values},
    ).execute()
    return {"updated_cells": result.get("updatedCells"), "range": result.get("updatedRange")}

# -------------------------
# Background job (DISCOVERY)
# -------------------------

def run_discovery(job_id: str, video_id: str):
    started = time.time()
    JOBS[job_id]["status"] = "running"
    JOBS[job_id]["step"] = "transcript_fetch"

    logger.info("[%s] discovery start video_id=%s", job_id, video_id)

    try:
        transcript = get_transcript(video_id)
        logger.info("[%s] transcript segments=%s", job_id, len(transcript))

        JOBS[job_id]["step"] = "create_doc"
        doc_info = create_transcript_doc(video_id, transcript)
        logger.info("[%s] transcript doc=%s", job_id, doc_info["document_id"])

        JOBS[job_id]["step"] = "chunking"
        chunks = chunk_transcript(transcript, chunk_seconds=120)
        logger.info("[%s] chunks=%s", job_id, len(chunks))

        JOBS[job_id]["step"] = "clip_discovery"
        if not OPENAI_API_KEY:
            logger.warning("[%s] OPENAI_API_KEY missing, skipping clip discovery", job_id)
            clips_payload = {"segments": [], "error": "OPENAI_API_KEY not configured"}
        else:
            try:
                transcript_with_id = [dict(seg, video_id=video_id) for seg in transcript]
                clips_payload = call_openai_for_clips(transcript_with_id, JOBS[job_id].get("prompt"))
            except Exception as exc:
                logger.exception("[%s] clip discovery failed, continuing with empty results", job_id)
                clips_payload = {"segments": [], "error": str(exc)}
        clip_segments = clips_payload.get("segments", [])
        logger.info("[%s] clips=%s", job_id, len(clip_segments))

        JOBS[job_id]["step"] = "clip_render"
        if clip_segments:
            youtube_url = JOBS[job_id].get("youtube_url")
            clips_payload = attach_clip_assets(clips_payload, video_id, youtube_url)

        JOBS[job_id]["step"] = "sheet_write"
        sheet_id = (JOBS[job_id].get("sheet_id") or DEFAULT_SHEET_ID).strip()
        sheet_tab = (JOBS[job_id].get("sheet_tab") or DEFAULT_SHEET_TAB).strip()
        logger.info("[%s] writing clips to sheet_id=%s tab=%s", job_id, sheet_id, sheet_tab)
        sheet_info = write_clips_to_sheet(
            sheet_id,
            sheet_tab,
            clips_payload,
            video_id,
            transcript,
        )
        logger.info("[%s] sheet updated range=%s", job_id, sheet_info.get("range"))

        JOBS[job_id]["status"] = "done"
        JOBS[job_id]["step"] = "completed"
        JOBS[job_id]["result"] = {
            "video_id": video_id,
            "segments": len(transcript),
            "chunks": len(chunks),
            "document_id": doc_info["document_id"],
            "document_url": doc_info["document_url"],
            "clips": clip_segments,
            "sheet_id": sheet_id,
            "sheet_tab": sheet_tab,
            "sheet_range": sheet_info.get("range"),
        }
        JOBS[job_id]["elapsed_s"] = round(time.time() - started, 2)

        logger.info("[%s] discovery done elapsed_s=%s", job_id, JOBS[job_id]["elapsed_s"])

    except Exception as exc:
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["step"] = "failed"
        JOBS[job_id]["error"] = str(exc)
        JOBS[job_id]["elapsed_s"] = round(time.time() - started, 2)

        logger.exception("[%s] discovery failed: %s", job_id, exc)

# -------------------------
# DISCOVER ENDPOINT (Zapier-safe)
# -------------------------
@app.post("/discover", response_model=DiscoverResponse, status_code=202)
def discover(req: DiscoverRequest):
    if not RAPIDAPI_KEY:
        raise HTTPException(status_code=500, detail="RAPIDAPI_KEY not configured")

    try:
        resolved_video_id = resolve_video_id(req.video_id, req.youtube_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "video_id": resolved_video_id,
        "youtube_url": req.youtube_url,
        "sheet_id": req.sheet_id,
        "sheet_tab": req.sheet_tab,
        "prompt": req.prompt,
        "status": "queued",
        "step": "queued",
        "created_at": time.time(),
    }

    executor.submit(run_discovery, job_id, resolved_video_id)
    if req.wait_for_result:
        timeout = req.wait_timeout_s if req.wait_timeout_s > 0 else 120
        deadline = time.time() + timeout
        while time.time() < deadline:
            job = JOBS.get(job_id, {})
            status = job.get("status")
            if status in {"done", "error"}:
                return {
                    "status": status,
                    "job_id": job_id,
                    "video_id": resolved_video_id,
                    "step": job.get("step"),
                    "error": job.get("error"),
                    "elapsed_s": job.get("elapsed_s"),
                }
            time.sleep(1)

    return {"status": "accepted", "job_id": job_id, "video_id": resolved_video_id, "step": "queued"}

# -------------------------
# JOB STATUS (debug endpoint)
# -------------------------
@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    return job


# Audio Master downstream ingestion routes.
from audio_master_handoff import router as audio_master_handoff_router
app.include_router(audio_master_handoff_router)

from telegram_intake import (
    configure_ripped_telegram_webhook,
    router as telegram_intake_router,
)
from schedule_route_gate import install_route_gate
install_route_gate()
app.include_router(telegram_intake_router)

from caption_review_web import router as caption_review_web_router
app.include_router(caption_review_web_router)


@app.on_event("startup")
def register_ripped_shorts_telegram_webhook():
    identity = google_credential_identity()
    logger.info(
        "GOOGLE_SERVICE_ACCOUNT source=%s client_email=%s",
        identity.get("source") or "none",
        identity.get("client_email") or "unknown",
    )
    configured_email = str(GOOGLE_CLIENT_EMAIL or "").strip()
    active_email = str(identity.get("client_email") or "").strip()
    if (
        GOOGLE_CREDENTIALS
        and configured_email
        and active_email
        and active_email != configured_email
    ):
        logger.warning(
            "GOOGLE_SERVICE_ACCOUNT_MISMATCH active=%s GOOGLE_CLIENT_EMAIL=%s "
            "because GOOGLE_CREDENTIALS takes precedence",
            active_email,
            configured_email,
        )
    configure_ripped_telegram_webhook()
