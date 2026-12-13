"""Pinned AutoClip crop geometry subset; see PROVENANCE.json and LICENSE."""
from __future__ import annotations

import statistics

from typing import Any

from types import SimpleNamespace as Scene

MIN_HOLD = 2

MIN_JUMP = 0.12

_EDGE_TOUCH = 0.02

CUT_EDGE = 0.006

def window_fraction(source_w: int, source_h: int, out_w: int, out_h: int) -> float:
    """Width of the crop window as a fraction of the source width, for a cover-scaled crop."""
    scale = max(out_w / source_w, out_h / source_h)
    return min(1.0, out_w / (source_w * scale))

def crop_x_for_center(center_x: float, fraction: float) -> float:
    """crop filter uses x=(iw-ow)*crop_x; place the window so `center_x` (0..1) sits in its middle."""
    if fraction >= 1:
        return .5
    return max(0.0, min(1.0, (center_x - fraction / 2) / (1 - fraction)))

def crop_x_for_subject(center_x: float, width: float, fraction: float) -> float:
    """Place the window on a face box.

    A box that sits inside the frame uses the same position as `crop_x_for_center`. A box that
    touches the left or right border is a head the source already sliced. The portrait window
    then shifts inward by about one face width (capped at half the window) so the inward side
    of the head and shoulder stays inside. The sliver already on the frame border may fall
    outside. A box that touches both borders, or that is wider than the window, keeps the
    plain centre; the caller fits when the face itself cannot fit.
    """
    if fraction >= 1 or width <= 1e-6:
        return crop_x_for_center(center_x, fraction)
    left = center_x - width / 2
    right = center_x + width / 2
    touches_left = left <= _EDGE_TOUCH
    touches_right = right >= 1 - _EDGE_TOUCH
    if touches_left == touches_right:
        return crop_x_for_center(center_x, fraction)
    pad = min(width, fraction / 2)
    if touches_left:
        need_left, need_right = center_x, min(1.0, right + pad)
    else:
        need_left, need_right = max(0.0, left - pad), center_x
    if need_right - need_left > fraction + 1e-6:
        return crop_x_for_center(center_x, fraction)
    return crop_x_for_center((need_left + need_right) / 2, fraction)

def segment_track(samples: list[tuple[float, float]], min_hold: int = MIN_HOLD, min_jump: float = MIN_JUMP) -> list[dict[str, float]]:
    """Turn (time, crop_x) samples into hold segments.

    The window only moves when a clearly different position persists for `min_hold` samples,
    so a single glance to the other person does not swing the frame back and forth.
    """
    if not samples:
        return []
    track: list[dict[str, float]] = []
    current = samples[0][1]
    track.append({"start": 0.0, "crop_x": round(current, 3)})
    pending: list[tuple[float, float]] = []
    for t, x in samples[1:]:
        if abs(x - current) < min_jump:
            pending = []
            continue
        if pending and abs(x - pending[0][1]) >= min_jump:
            pending = []
        pending.append((t, x))
        if len(pending) >= min_hold:
            current = statistics.median(v for _, v in pending)
            track.append({"start": round(pending[0][0], 2), "crop_x": round(current, 3)})
            pending = []
    return track

def crop_expression(scene: Scene, fallback: float) -> str:
    """ffmpeg expression for the crop window position within one scene (t is scene-relative).

    A point with ease > 0 lerps from the previous crop_x. Ease 0 keeps the step function, including
    the exact nesting `if(lt(t,17.5),if(lt(t,10.0),0.3,0.8),0.3)`.
    """
    points = scene.crop_track or []
    static = scene.crop_x if scene.crop_x is not None else fallback
    if len(points) <= 1:
        return f"{points[0].crop_x if points else static}"
    # Nest from the first point outwards: each boundary tests the *next* point's start.
    expression = f"{points[0].crop_x}"
    prev_x = points[0].crop_x
    for point in points[1:]:
        ease = float(getattr(point, "ease", 0) or 0)
        if ease > 0 and point.crop_x != prev_x:
            delta = round(point.crop_x - prev_x, 3)
            expression = (f"if(lt(t,{point.start}),{expression},"
                          f"if(lt(t,{point.start + ease}),({prev_x}+({delta})*(t-{point.start})/{ease}),{point.crop_x}))")
        else:
            expression = f"if(lt(t,{point.start}),{expression},{point.crop_x})"
        prev_x = point.crop_x
    return expression

def merge_points(points: list[dict[str, Any]], min_jump: float = MIN_JUMP) -> list[dict[str, Any]]:
    """Drop points that do not change anything visible (same mode, near-identical position)."""
    merged: list[dict[str, Any]] = []
    for point in points:
        last = merged[-1] if merged else None
        if last and last["mode"] == point["mode"] and (point["mode"] == "fit" or abs(last["crop_x"] - point["crop_x"]) < min_jump):
            continue
        merged.append(point)
    return merged
