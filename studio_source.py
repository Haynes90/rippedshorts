"""Retained-footage preparation through existing owner auth, leases and Drive cache."""
import json,uuid


def status(request_id,asset_id,data):
    if data.get('source_url'):return dict(status='completed',version='retained')
    import production_intelligence as evidence
    from durable_jobs import _utc_now
    with evidence.database() as db:
        exists=db.execute("SELECT 1 FROM sqlite_master WHERE name='durable_job_leases'").fetchone()
        row=db.execute('SELECT state,lease_until FROM durable_job_leases WHERE job_id=? AND action=?',(request_id,'studio-source:'+asset_id)).fetchone() if exists else None
    if row and row['state']=='RUNNING' and row['lease_until']>_utc_now().isoformat():return dict(status='running')
    return dict(status='idle',recommended=True)


def prepare(request_id,asset_id,state,*,purpose="interactive"):
    import telegram_intake as tg,durable_jobs as leases,production_intelligence as evidence
    from audio_master_handoff import DB_PATH,DATA_DIR
    from workflow_reliability import storage_admission
    from pathlib import Path
    from render_recovery import preview_source_binding,_state
    source_binding=preview_source_binding(state)
    proof=state.get('source_validation') or {}
    if proof.get('status')!='verified' or proof.get('request_id')!=request_id or not proof.get('source_sha256') or type(proof.get('size')) is not int or proof['size']<=0:raise ValueError('Verified source identity is required')
    if purpose not in {'interactive','cover'}:raise ValueError('Unknown retained-source purpose')
    owner=uuid.uuid4().hex;action='studio-source:'+('cover:' if purpose=='cover' else '')+asset_id
    if not leases.claim(DB_PATH,request_id,action,1800,owner=owner):return dict(status='running')
    try:
        current=Path(state.get('video_path') or '/nonexistent')
        if state.get('video_path') and not current.resolve().is_relative_to(Path(DATA_DIR).resolve()):raise ValueError('Source is not pipeline-managed; no file was changed')
        needed=0 if current.is_file() else int(proof['size'])
        if not storage_admission(DATA_DIR,needed)['admitted']:raise ValueError('Storage safety floor protects active work; retained footage preparation is paused')
        path=tg._ensure_render_source(request_id,state,retained_only=True,source_lease=dict(action=action,owner=owner))
        from boundary_specification import _hash_file
        if not path.resolve().is_relative_to(Path(DATA_DIR).resolve()) or path.stat().st_size!=proof['size'] or _hash_file(path)!=proof['source_sha256']:raise ValueError('Retained footage does not match the verified source')
        with evidence.database() as db:
            if not leases.renew_owned(db,request_id,action,owner,1800):raise ValueError('Source preparation ownership expired')
            _,latest=_state(db,request_id)
            if preview_source_binding(latest)!=source_binding:raise ValueError('Source binding changed during preparation; reconcile before continuing')
        # The bounded existing RUNNING lease protects an actual interactive use,
        # not indefinite editorial retention. Normal cleanup resumes after expiry.
        return dict(status='completed',version='retained',**({'source_lease':{'action':action,'owner':owner}} if purpose=='cover' else {}))
    except Exception:
        leases.finish(DB_PATH,request_id,action,'Source preparation failed',owner=owner)
        raise



def frame_context(request_id,state,clip,relative_time):
    """Bind an export-relative cover request to the verified original source."""
    import math,re
    from pathlib import Path
    from audio_master_handoff import DATA_DIR
    from caption_review_web import _candidate_source_fingerprint
    proof=state.get('source_validation') or {}
    if (proof.get('status')!='verified' or proof.get('request_id')!=request_id
        or proof.get('source_id')!=(state.get('parsed') or {}).get('video_id')
        or not re.fullmatch('[0-9a-f]{64}',str(proof.get('source_sha256') or ''))):
        raise ValueError('Verified original source identity is unavailable; existing media and artwork are preserved')
    start,end=map(float,clip['bounds'])
    if type(relative_time) not in (int,float) or not math.isfinite(relative_time) or not 0<=relative_time<end-start:
        raise ValueError('Choose a frame inside the current verified clip')
    path=Path(state.get('video_path') or '/nonexistent').resolve()
    if not path.is_relative_to(Path(DATA_DIR).resolve()) or not path.is_file():raise ValueError('Prepare retained original footage before selecting its frame')
    stat=path.stat();signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    if stat.st_size!=proof.get('size') or _candidate_source_fingerprint(str(path),signature)!=proof['source_sha256']:
        raise ValueError('Retained original source identity changed; no frame was substituted')
    current=path.stat()
    if signature!=(current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns,current.st_ctime_ns):raise ValueError('Original source changed during verification')
    return path,dict(kind='video_frame',source_video_id=proof['source_id'],source_sha256=proof['source_sha256'],
        clip_range=[start,end],media_revision=clip['media_revision'],output_timestamp_sec=relative_time,
        source_timestamp_sec=start+relative_time,seek_precision_seconds=.001,
        timestamp_basis='requested_source_seek_not_measured_frame_pts')
