"""Host execution binding; not another job store or processing queue."""
from contextvars import ContextVar
from dataclasses import dataclass,field
from pathlib import Path
from typing import Callable
CURRENT=ContextVar('ripped_autoclip_engine',default=None)
@dataclass(frozen=True)
class Context:
 directory:Path
 ffmpeg:str
 ffprobe:str
 checkpoint:Callable[[],None]
 words:tuple=()
 entries:tuple=()
 framing_mode:str='auto'
 source_region:tuple|None=None
 diagnostics:dict=field(default_factory=dict)
def current():
 value=CURRENT.get()
 if value is None:raise RuntimeError('AutoClip requires an authorized Ripped render context')
 return value
