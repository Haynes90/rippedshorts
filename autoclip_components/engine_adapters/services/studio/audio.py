"""Original AutoClip audio with the canonical Ripped sample-clock adapter."""
import math
from backend.services.studio import original_audio as _original
globals().update({k:v for k,v in vars(_original).items() if not k.startswith('__')})

def scene_duration(scene):
    duration=float(scene.end)-float(scene.start)
    if not math.isfinite(duration) or duration<=0:raise ValueError('Invalid canonical audio interval')
    return duration

def loudnorm_filter(measured):
    # loudnorm's PCM is complete, but its packet PTS can contain a discontinuity.
    # Number the original samples; never pad, stretch or alter the waveform.
    return _original.loudnorm_filter(measured)+',asetpts=N/SR/TB'
