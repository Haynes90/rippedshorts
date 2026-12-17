"""Only the original extractor required by original local frame selection.

No upstream cover service, provider, configuration or job store is enabled.
Selected candidate times must never silently fall back to a different frame.
"""
from autoclip_components.cover_frame import CoverError,extract_frame_jpeg as _extract

def extract_frame_jpeg(video_path,at_sec=.5,*,max_width=1280):
    return _extract(video_path,at_sec,max_width=max_width,strict=True)
