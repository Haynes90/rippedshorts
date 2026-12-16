"""Versioned, source-bound reference for the original AutoClip audio profile.

This adapter declares permitted processing; it is not another rendering engine.
All normalization and cuts use the pinned original audio functions. Verification
reconstructs its reference independently from the canonical source, never export.
"""
from contextlib import contextmanager
from pathlib import Path
from decimal import Decimal,ROUND_HALF_EVEN
import hashlib,importlib,json,math,os,subprocess,tempfile,wave
from autoclip_components.engine_imports import install,PREFIX
from autoclip_components.engine_context import CURRENT,Context
PROFILE='autoclip-normalized-source-v1'
PIN='45eea05a804e602d0da72098438de5039577762a'

def contract(source,start,end):
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in (start,end)) or start<0 or end<=start:raise ValueError('Invalid canonical audio interval')
    from boundary_specification import _hash_file
    return dict(profile=PROFILE,upstream_pin=PIN,source_sha256=_hash_file(Path(source)),start=float(start),end=float(end),sample_rate=48000,clock='canonical_sample_counter')

def _checkpoint():
    from render_recovery import _PREVIEW_LEASE,preview_authority
    if _PREVIEW_LEASE.get():
        from production_intelligence import database
        with database() as db:preview_authority(db,_PREVIEW_LEASE.get()['request_id'])

@contextmanager
def reference(source,start,end,declared,expected_source_sha256,parent):
    from boundary_specification import BoundaryReviewRequired,_hash_file
    expected=contract(source,start,end)
    if (not isinstance(declared,dict) or declared!=expected or not expected_source_sha256
            or expected['source_sha256']!=expected_source_sha256):
        raise BoundaryReviewRequired('AUDIO_CONTRACT_IDENTITY_INVALID')
    duration=float(end)-float(start)
    if not math.isfinite(duration) or duration<=0:raise BoundaryReviewRequired('AUDIO_CONTRACT_INTERVAL_INVALID')
    from workflow_reliability import storage_admission
    samples=int((Decimal(str(duration))*48000).to_integral_value(rounding=ROUND_HALF_EVEN))
    required=2*samples*2*2+8192  # Two temporary48k/stereo/s16 reference files.
    if not storage_admission(parent,required)['admitted']:raise OSError(28,'Insufficient headroom for independent audio reference; existing storage floor preserved')
    install();audio=importlib.import_module(PREFIX+'.services.studio.audio')
    ffmpeg=os.getenv('FFMPEG_BINARY','ffmpeg')
    with tempfile.TemporaryDirectory(prefix='audio-reference-',dir=parent) as directory:
        folder=Path(directory);cut=folder/'canonical.wav';normalized=folder/'normalized.wav'
        token=CURRENT.set(Context(folder,ffmpeg,os.getenv('FFPROBE_BINARY','ffprobe'),_checkpoint))
        try:
            def run(args,**kwargs):
                _checkpoint();result=subprocess.run(args,**kwargs);_checkpoint();return result
            run([ffmpeg,'-v','error','-ss',str(start),'-i',str(source),'-f','lavfi','-i','anullsrc=channel_layout=stereo:sample_rate=48000',
                '-t',str(duration),'-filter_complex',audio.cut_filters(1,duration),'-map','[audioout]','-c:a','pcm_s16le','-ar','48000','-ac','2',str(cut)],
                check=True,capture_output=True,timeout=max(120,duration*3))
            with wave.open(str(cut),'rb') as wav:cut_samples=wav.getnframes()
            if abs(cut_samples-samples)>1:raise BoundaryReviewRequired('CANONICAL_AUDIO_INTERVAL_MISMATCH',expected_samples=samples,actual_samples=cut_samples,sample_rate=48000)
            measured=audio.measure_loudnorm(['-i',str(cut)],run,max(120,duration*3))
            run([ffmpeg,'-v','error','-i',str(cut),'-map','0:a:0','-af',audio.loudnorm_filter(measured),'-c:a','pcm_s16le','-ar','48000','-ac','2',
                '-t',str(duration),str(normalized)],check=True,capture_output=True,timeout=max(120,duration*3))
            with wave.open(str(normalized),'rb') as wav:normalized_samples=wav.getnframes()
            if normalized_samples!=cut_samples:raise BoundaryReviewRequired('NORMALIZED_AUDIO_INTERVAL_MISMATCH',expected_samples=cut_samples,actual_samples=normalized_samples,sample_rate=48000)
            with normalized.open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
            yield normalized,dict(**expected,reference_samples=normalized_samples,normalization_measured=measured is not None,reference_sha256=checksum)
        finally:CURRENT.reset(token)
