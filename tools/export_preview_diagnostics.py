"""Existing volume-attached read-only export; execution needs operator approval.

No application import, write connection, provider call or processing hook.
Arguments: expected deployed commit, request ID, source video ID, expected service ID,
optional single Short number (14–20). The operator can embed this read-only script
without deploying application code; retain the deployed-commit identity guard.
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


RECORD_KINDS = ('boundary_assessment', 'boundary_semantic_response',
    'candidate_construction_intent', 'candidate_construction_step',
    'candidate_construction_result', 'preview_hold')
LINK_KEYS = {'assessment_id', 'result_id', 'specification_id', 'discovery_id',
    'construction_id', 'operation_id'}
CHUNK_CHARACTERS = 7000
MAX_PARTS = 350


def links(value):
    """Only explicit retained identity fields create graph edges."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key in LINK_KEYS and isinstance(child, str):
                yield child
            yield from links(child)
    elif isinstance(value, list):
        for child in value:
            yield from links(child)


def bound_to(payload, assets, candidate_ids, request_id):
    for binding in (payload.get('binding') or {}, payload.get('ticket') or {}):
        if binding.get('request_id') not in (None, request_id):
            continue
        if binding.get('asset_id') in assets:
            return True
        if binding.get('request_id') == request_id and binding.get('candidate_id') in candidate_ids:
            return True
    return False


def construction_record(record_id, assets):
    # Match complete identities; short:14 must never match short:140 or another request.
    return any(record_id.startswith('candidate-construction:v1:'+asset+':') or
               record_id.startswith('preview:'+asset+':') for asset in assets)


def selector_projection(result, candidate_ids):
    """Keep matching entries, not the complete cached selector batch."""
    projected = {k:v for k,v in result.items() if k not in ('segments', 'context_holds')}
    projected['segments'] = [c for c in result.get('segments') or []
                             if c.get('candidate_id') in candidate_ids]
    if 'context_holds' in result:
        projected['context_holds'] = [h for h in result['context_holds']
            if (h.get('candidate') or {}).get('candidate_id') in candidate_ids]
    return projected


def compact(payload):
    """Losslessly share repeated evidence/text, with content-addressed references.

    No diagnostic reason, semantic response, construction step or transcript
    reference is shortened. Consumers resolve $evidence_ref using evidence_pool.
    """
    counts = {}
    def count(value):
        if isinstance(value, dict):
            for child in value.values(): count(child)
        elif isinstance(value, list):
            for child in value: count(child)
        if isinstance(value, (dict, list, str)):
            encoded = row_body(value)
            if len(encoded) >= 512:
                counts[encoded] = counts.get(encoded, 0) + 1
    count(payload)
    pool = {}
    def pack(value):
        if isinstance(value, (dict, list, str)):
            encoded = row_body(value)
            if counts.get(encoded, 0) > 1:
                key = hashlib.sha256(encoded.encode()).hexdigest()
                if key not in pool: pool[key] = children(value)
                return {'$evidence_ref': key}
        return children(value)
    def children(value):
        if isinstance(value, dict): return {k:pack(v) for k,v in value.items()}
        if isinstance(value, list): return [pack(v) for v in value]
        return value
    packed = pack(payload)
    # Root is never repeated, so remains an object compatible with existing operator.
    packed['evidence_pool'] = pool
    packed['projection_version'] = 2
    return packed


def export(database, request_id, video_id, candidate_number=None):
    """Read a consistent SQLite snapshot; never initialize a missing database."""
    numbers = [candidate_number] if candidate_number is not None else list(range(14,21))
    if any(type(n) is not int or n not in range(14,21) for n in numbers):
        raise ValueError('CANDIDATE_SCOPE_INVALID')
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True)) as db:
        try:
            db.row_factory=sqlite3.Row
            db.execute('PRAGMA query_only=ON');db.execute('BEGIN')
            if db.execute('PRAGMA query_only').fetchone()[0]!=1:raise RuntimeError('QUERY_ONLY_REQUIRED')
            row=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()
            if not row:raise ValueError('REQUEST_NOT_FOUND')
            state=json.loads(row['state_json'])
            if (state.get('parsed') or {}).get('video_id')!=video_id:raise ValueError('SOURCE_IDENTITY_MISMATCH')
            saved=(state.get('result') or {}).get('segments') or []
            candidates=[c for i,c in enumerate(saved,1) if c.get('candidate_number',i) in numbers]
            assets={request_id+':short:'+str(n) for n in numbers}
            candidate_ids={c['candidate_id'] for c in candidates if c.get('candidate_id')}
            keys=set(links(candidates))
            rows=[]
            for row in db.execute("SELECT record_id,kind,payload,updated_at FROM intelligence_records WHERE kind IN ("+','.join('?' for _ in RECORD_KINDS)+")", RECORD_KINDS):
                rows.append({**dict(row),'payload':json.loads(row['payload'])})
            selected={}
            # Explicit assessment/result links can point to records without asset bindings.
            while True:
                additions=[r for r in rows if r['record_id'] not in selected and
                    (r['record_id'] in keys or r['record_id'].removesuffix(':semantic-response') in keys or
                     construction_record(r['record_id'],assets) or bound_to(r['payload'],assets,candidate_ids,request_id))]
                if not additions: break
                for record in additions:
                    selected[record['record_id']]=record
                    keys.update(links(record['payload']))
                    if record['kind']=='boundary_assessment': keys.add(record['record_id'])
            records=list(selected.values())
            analyses=[]
            for row in db.execute("SELECT analysis_id,status,result,error FROM source_analyses WHERE analysis_id LIKE 'boundary-assessment:%' OR analysis_id LIKE 'sentence-discovery-%'"):
                result=json.loads(row['result']) if row['result'] else {}
                matching=any(c.get('candidate_id') in candidate_ids for c in result.get('segments') or [])
                if row['analysis_id'] in keys or bound_to(result,assets,candidate_ids,request_id) or matching:
                    if row['analysis_id'].startswith('sentence-discovery-'):
                        result=selector_projection(result,candidate_ids)
                    analyses.append({**dict(row),'result':result})
            missing=[]
            for n in numbers:
                asset=request_id+':short:'+str(n)
                candidate=next((c for i,c in enumerate(saved,1) if c.get('candidate_number',i)==n),None)
                own_ids=set()
                own_links=set(links(candidate or {}))
                while True:
                    related=[r for r in records if r['record_id'] not in own_ids and
                        (construction_record(r['record_id'],{asset}) or
                         bound_to(r['payload'],{asset},{candidate.get('candidate_id')} if candidate else set(),request_id) or
                         r['record_id'] in own_links or
                         r['record_id'].removesuffix(':semantic-response') in own_links)]
                    if not related: break
                    for record in related:
                        own_ids.add(record['record_id'])
                        own_links.update(links(record['payload']))
                        if record['kind']=='boundary_assessment':own_links.add(record['record_id'])
                own=[r for r in records if r['record_id'] in own_ids]
                kinds={r['kind'] for r in own}
                missing.append({'candidate_number':n,'asset_id':asset,
                    'candidate_id':candidate.get('candidate_id') if candidate else None,
                    'candidate_present':candidate is not None,
                    'missing_record_types':[k for k in RECORD_KINDS if k not in kinds],
                    'record_ids':[r['record_id'] for r in own],
                    'note':'Missing means not retained or not explicitly linked; never reconstructed.'})
            for key in sorted(keys):
                if key not in selected and not any(a['analysis_id']==key for a in analyses):
                    missing.append({'referenced_id':key,'status':'NOT_RETAINED_OR_NOT_SUPPORTED'})
            payload=sanitized(dict(phase='complete',request_id=request_id,video_id=video_id,read_only=True,
                source_sha256=(state.get('source_validation') or {}).get('source_sha256'),
                map_id=(state.get('source_intelligence') or {}).get('map_id'),
                state_sha256=hashlib.sha256(row_body(state).encode()).hexdigest(),
                transcript_sha256=hashlib.sha256(row_body(state.get('topic_source_segments')).encode()).hexdigest(),
                requested_candidates=numbers,candidates=candidates,records=records,analyses=analyses,
                evidence_availability=missing,sanitized=True))
            return compact(payload)
        finally:
            db.rollback()


def row_body(value):return json.dumps(value,sort_keys=True,separators=(',',':'))


def receipt_size(payload):
    size=len(row_body(payload).encode())
    return {'payload_bytes':size,'encoded_characters':4*((size+2)//3),
        'max_encoded_characters':CHUNK_CHARACTERS*MAX_PARTS}


def emit(payload,stream):
    raw=row_body(payload).encode();encoded=base64.b64encode(raw).decode()
    parts=[encoded[i:i+CHUNK_CHARACTERS] for i in range(0,len(encoded),CHUNK_CHARACTERS)]
    if len(parts)>MAX_PARTS:raise ValueError('EXPORT_TOO_LARGE')
    for number,part in enumerate(parts):
        print(PREFIX+'_PART '+json.dumps({'part':number,'total':len(parts),'chunk':part}),file=stream,flush=True)
    print(PREFIX+' '+json.dumps({'phase':payload['phase'],'receipt_parts':len(parts),
        'receipt_sha256':hashlib.sha256(raw).hexdigest(),'payload_bytes':len(raw),
        'encoded_characters':len(encoded)}),file=stream,flush=True)


def main(argv=None,*,data_root=Path('/data'),stream=None):
    stream=sys.stderr if stream is None else stream
    print(PREFIX+'_MARKER '+json.dumps({'stage':'initializing'}),file=stream,flush=True)
    stage='identity';exit_code=1
    try:
        args=list(sys.argv[1:] if argv is None else argv)
        if len(args) not in (4,5):raise ValueError('ARGUMENTS_REQUIRED')
        sha,request_id,video_id,service_id=args[:4]
        try:
            number=int(args[4]) if len(args)==5 else None
        except ValueError:
            raise ValueError('CANDIDATE_SCOPE_INVALID') from None
        if number is not None and number not in range(14,21):raise ValueError('CANDIDATE_SCOPE_INVALID')
        if (os.getenv('RAILWAY_GIT_COMMIT_SHA')!=sha or os.getenv('RAILWAY_SERVICE_ID')!=service_id):
            raise ValueError('EXECUTION_IDENTITY_MISMATCH')
        stage='volume'
        if not data_root.is_mount():raise ValueError('VOLUME_NOT_MOUNTED')
        stage='database_read'
        payload=export(data_root/'ripped_shorts.db',request_id,video_id,number)
        stage='receipt'
        emit(payload,stream);exit_code=0
    except Exception as exc:
        # Exception bodies/arguments can contain source text or credentials.
        # Stable codes plus the last stage are actionable without disclosing them.
        safe_codes={'REQUEST_NOT_FOUND','SOURCE_IDENTITY_MISMATCH','ARGUMENTS_REQUIRED',
            'EXECUTION_IDENTITY_MISMATCH','VOLUME_NOT_MOUNTED','EXPORT_TOO_LARGE','CANDIDATE_SCOPE_INVALID'}
        code=str(exc) if isinstance(exc,ValueError) and str(exc) in safe_codes else type(exc).__name__
        emit({'phase':'stopped','stage':stage,'error_type':type(exc).__name__,'category':code,'read_only':True,
            'candidate_scope':locals().get('number'),
            'size':receipt_size(payload) if code=='EXPORT_TOO_LARGE' else None,
            'capture_hint':'Use one optional candidate number (14–20) for a separately authorized bounded capture.' if code=='EXPORT_TOO_LARGE' else None},stream)
    return exit_code


if __name__=='__main__':raise SystemExit(main())
