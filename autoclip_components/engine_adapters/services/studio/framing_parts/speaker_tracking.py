from backend.services.studio.framing_parts import original_speaker_tracking as _original
from autoclip_components.engine_context import current
globals().update({k:v for k,v in vars(_original).items() if not k.startswith('__')})
def _dominant_talker(samples,fraction):
    return None if current().framing_mode=='active' else _original._dominant_talker(samples,fraction)
def bind_speakers(samples,cues):
    return {} if current().framing_mode=='single' else _original.bind_speakers(samples,cues)

def frame_observed(samples,shot_start,shot_length,fraction,cues,binding,dominant=None):
    # Map the host's single-speaker mode to the original observed-speaker tracker.
    # No confident scene speaker uses its existing full-frame fallback. Never
    # reinterpret an ambiguous single-speaker request as active-speaker switching.
    if current().framing_mode=='single':
        samples=[] if dominant is None else [
            {**sample,**{kind:[face for face in sample.get(kind,[])
                if abs(float(face['x'])-dominant)<=_original.CLUSTER_RADIUS]
                for kind in ('frontal','turned','wide')}} for sample in samples]
    return _original.frame_observed(samples,shot_start,shot_length,fraction,cues,binding,dominant)
