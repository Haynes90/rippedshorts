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


def prepare(request_id,asset_id,state):
    import telegram_intake as tg,durable_jobs as leases,production_intelligence as evidence
    from audio_master_handoff import DB_PATH,DATA_DIR
    from workflow_reliability import storage_admission
    from pathlib import Path
    from render_recovery import preview_source_binding,_state
    source_binding=preview_source_binding(state)
    proof=state.get('source_validation') or {}
    if proof.get('status')!='verified' or proof.get('request_id')!=request_id or not proof.get('source_sha256') or type(proof.get('size')) is not int or proof['size']<=0:raise ValueError('Verified source identity is required')
    owner=uuid.uuid4().hex;action='studio-source:'+asset_id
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
        return dict(status='completed',version='retained')
    except Exception:
        leases.finish(DB_PATH,request_id,action,'Source preparation failed',owner=owner)
        raise
