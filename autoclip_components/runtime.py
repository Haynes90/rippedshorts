"""Host adapters: reuse installed OpenCV/FFmpeg; never install a runtime."""
import os
from contextvars import ContextVar
_CONTEXT=ContextVar("vertical_render_context",default=None)

def get_ffmpeg_path():return os.environ.get('FFMPEG_BINARY','ffmpeg')
def input_args():return ['-threads','2']
def output_args():return ['-threads','2']
def low_priority(command):return command,{}
def blurred_backdrop(w,h):
    return f'split=2[bg][fg];[bg]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=20:10[b];[fg]scale={w}:{h}:force_original_aspect_ratio=decrease[f];[b][f]overlay=(W-w)/2:(H-h)/2'
