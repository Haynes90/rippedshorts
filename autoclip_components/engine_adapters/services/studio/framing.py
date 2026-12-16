"""Existing installed YuNet/OpenCV binding; original shot/speaker algorithms."""
import threading
from backend.services.studio.framing_parts.geometry import *
from backend.services.studio.framing_parts.detection import *
from backend.services.studio.framing_parts.pipeline import auto_frame,export_framing_track,_scan_speakers_in_process
from backend.services.studio.framing_parts import detection as _d
from autoclip_components import detection as _existing
_detector_lock=_existing._detector_lock
MODEL=_existing.MODEL
load_cv2=lambda:__import__('cv2')
is_installed=lambda:MODEL.is_file()
def scan_speakers(video,scenes):return _scan_speakers_in_process(video,scenes)
_grab_shot=_d._grab_shot
_observe_pair=_d._observe_pair
_detector=_d._detector

# Original detection helpers call the original facade for private pure helpers.
globals().update({k:v for k,v in vars(_d).items() if not k.startswith("__")})

_detectors={}
_model_bytes_cache=None


# The original scanner consumes the same verified camera-region input as export.
# Decoder/shot/face/mouth algorithms remain the original pinned implementation.
import subprocess as _subprocess
from autoclip_components.engine_context import current as _context
class _SourceCommands:
    def __getattr__(self,name):return getattr(_subprocess,name)
    def run(self,command,**kwargs):
        ctx=_context();ctx.checkpoint();command=list(command)
        if ctx.source_region:
            if '-vf' not in command:raise ValueError('Verified source region requires the original frame filter')
            x,y,w,h=ctx.source_region;at=command.index('-vf')+1
            command[at]=f'crop={w}:{h}:{x}:{y},'+command[at]
        result=_subprocess.run(command,**kwargs);ctx.checkpoint();return result
subprocess=_SourceCommands()
