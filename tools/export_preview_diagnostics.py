"""Existing volume-attached read-only export; execution needs operator approval.

No application import, write connection, provider call or processing hook.
Arguments: expected commit, request ID, source video ID, expected service ID.
The existing operator consumes checksummed VCX_DIAGNOSTICS receipts from stderr.
"""
import base64
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

PREFIX='VCX_DIAGNOSTICS'
SECRET_KEYS={'token','access_token','refresh_token','id_token','secret','client_secret',
    'api_key','password','authorization','cookie','set_cookie','credentials','private_key',
    'private_key_id','credential_fingerprint','token_fingerprint'}


def sanitized(value):
    if isinstance(value,dict):
        return {k:sanitized(v) for k,v in value.items() if str(k).lower().replace('-','_') not in SECRET_KEYS
                and not str(k).lower().endswith(('_secret','_token','_password','_api_key'))}
    if isinstance(value,list):return [sanitized(v) for v in value]
    if isinstance(value,str):
        for key,secret in os.environ.items():
            if len(secret)>=8 and any(term in key.lower() for term in SECRET_KEYS):value=value.replace(secret,'[REDACTED]')
        value=re.sub(r'(?i)Bearer\s+[\w.\-]+','Bearer [REDACTED]',value)
        return re.sub(r'(?i)((?:access_token|refresh_token|api[_-]?key|client_secret|password|[?&]token)\s*[:=]\s*)[^&\s,;]+',r'\1[REDACTED]',value)
    return value


def export(database,request_id,video_id):
    """Read a consistent SQLite snapshot; never initialize a missing database."""
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True)) as db:
        try:
            db.row_factory=sqlite3.Row
            db.execute('PRAGMA query_only=ON');db.execute('BEGIN')
            if db.execute('PRAGMA query_only').fetchone()[0]!=1:raise RuntimeError('QUERY_ONLY_REQUIRED')
            row=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()
            if not row:raise ValueError('REQUEST_NOT_FOUND')
            state=json.loads(row['state_json'])
            if (state.get('parsed') or {}).get('video_id')!=video_id:raise ValueError('SOURCE_IDENTITY_MISMATCH')
            candidates=(state.get('result') or {}).get('segments') or []
            assets={request_id+':short:'+str(n) for n in range(14,21)}
            candidate_ids={c['candidate_id'] for i,c in enumerate(candidates,1) if c.get('candidate_id') and c.get('candidate_number',i) in range(14,21)}
            records=[]
            for row in db.execute("SELECT record_id,kind,payload,updated_at FROM intelligence_records WHERE kind IN ('boundary_assessment','boundary_semantic_response','candidate_construction_intent','candidate_construction_step','candidate_construction_result','preview_hold')"):
                payload=json.loads(row['payload'])
                if any(asset+':' in row['record_id']+':' for asset in assets) or (payload.get('binding') or {}).get('asset_id') in assets:
                    records.append({**dict(row),'payload':payload})
            keys={r['record_id'] for r in records if r['kind']=='boundary_assessment'}
            keys.update(r['payload']['diagnostics']['assessment_id'] for r in records
                if (r['payload'].get('diagnostics') or {}).get('assessment_id'))
            analyses=[]
            for row in db.execute("SELECT analysis_id,status,result,error FROM source_analyses WHERE analysis_id LIKE 'boundary-assessment:%' OR analysis_id LIKE 'sentence-discovery-%'"):
                result=json.loads(row['result']) if row['result'] else {}
                if row['analysis_id'] in keys or (result.get('binding') or {}).get('asset_id') in assets or any(c.get('candidate_id') in candidate_ids for c in result.get('segments') or []):
                    analyses.append({**dict(row),'result':result})
            return sanitized(dict(phase='complete',request_id=request_id,video_id=video_id,read_only=True,
                source_sha256=(state.get('source_validation') or {}).get('source_sha256'),
                map_id=(state.get('source_intelligence') or {}).get('map_id'),
                state_sha256=hashlib.sha256(row_body(state).encode()).hexdigest(),
                transcript_sha256=hashlib.sha256(row_body(state.get('topic_source_segments')).encode()).hexdigest(),
                candidates=[c for i,c in enumerate(candidates,1) if c.get('candidate_number',i) in range(14,21)],
                records=records,analyses=analyses,sanitized=True))
        finally:
            db.rollback()


def row_body(value):return json.dumps(value,sort_keys=True,separators=(',',':'))


def emit(payload,stream):
    raw=row_body(payload).encode();encoded=base64.b64encode(raw).decode()
    parts=[encoded[i:i+7000] for i in range(0,len(encoded),7000)]
    if len(parts)>350:raise ValueError('EXPORT_TOO_LARGE')
    for number,part in enumerate(parts):
        print(PREFIX+'_PART '+json.dumps({'part':number,'total':len(parts),'chunk':part}),file=stream,flush=True)
    print(PREFIX+' '+json.dumps({'phase':payload['phase'],'receipt_parts':len(parts),
        'receipt_sha256':hashlib.sha256(raw).hexdigest()}),file=stream,flush=True)


def main(argv=None,*,data_root=Path('/data'),stream=None):
    stream=sys.stderr if stream is None else stream
    print(PREFIX+'_MARKER '+json.dumps({'stage':'initializing'}),file=stream,flush=True)
    stage='identity';exit_code=1
    try:
        args=list(sys.argv[1:] if argv is None else argv)
        if len(args)!=4:raise ValueError('ARGUMENTS_REQUIRED')
        sha,request_id,video_id,service_id=args
        if (os.getenv('RAILWAY_GIT_COMMIT_SHA')!=sha or os.getenv('RAILWAY_SERVICE_ID')!=service_id):
            raise ValueError('EXECUTION_IDENTITY_MISMATCH')
        stage='volume'
        if not data_root.is_mount():raise ValueError('VOLUME_NOT_MOUNTED')
        stage='database_read'
        payload=export(data_root/'ripped_shorts.db',request_id,video_id)
        stage='receipt'
        emit(payload,stream);exit_code=0
    except Exception as exc:
        # Exception bodies/arguments can contain source text or credentials.
        # Stable codes plus the last stage are actionable without disclosing them.
        safe_codes={'REQUEST_NOT_FOUND','SOURCE_IDENTITY_MISMATCH','ARGUMENTS_REQUIRED',
            'EXECUTION_IDENTITY_MISMATCH','VOLUME_NOT_MOUNTED','EXPORT_TOO_LARGE'}
        code=str(exc) if isinstance(exc,ValueError) and str(exc) in safe_codes else type(exc).__name__
        emit({'phase':'stopped','stage':stage,'error_type':type(exc).__name__,'category':code,'read_only':True},stream)
    return exit_code


if __name__=='__main__':raise SystemExit(main())
