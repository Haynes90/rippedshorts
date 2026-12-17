"""Source-frame extraction from pinned AutoClip; see PROVENANCE.json and LICENSE."""
from pathlib import Path
import subprocess
class CoverError(RuntimeError):pass

def extract_frame_jpeg(video_path: Path, at_sec: float = 0.5, *, max_width: int = 1280, strict: bool = False) -> bytes:
    """从视频截一帧 JPEG。发布兜底和参考帧都用它。"""
    from .runtime import get_ffmpeg_path

    path = Path(video_path)
    if not path.exists() or path.stat().st_size <= 0:
        raise CoverError("视频是空的")
    ffmpeg_bin = get_ffmpeg_path() or "ffmpeg"
    import tempfile

    with tempfile.TemporaryDirectory(prefix="autoclip-cover-frame-") as tmp:
        out = Path(tmp) / "frame.jpg"
        cmd = [
            ffmpeg_bin, "-y",
            "-ss", f"{max(0.0, float(at_sec)):.3f}",
            "-i", str(path),
            "-frames:v", "1",
            "-vf", f"scale='min({int(max_width)},iw)':-2",
            "-q:v", "3",
            str(out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=30)
        if strict and (proc.returncode != 0 or not out.exists() or out.stat().st_size <= 0):
            error=CoverError('The selected source frame could not be extracted; no frame-zero substitution was used')
            error.diagnostics=dict(category='COVER_FRAME_UNAVAILABLE',stage='thumbnail_source_frame',retryable=False)
            raise error
        if proc.returncode != 0 or not out.exists() or out.stat().st_size <= 0:
            cmd[cmd.index("-ss") + 1] = "0"
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=30)
        if proc.returncode != 0 or not out.exists() or out.stat().st_size <= 0:
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            raise CoverError("截帧失败" + (f"：{detail[-1]}" if detail else ""))
        return out.read_bytes()
