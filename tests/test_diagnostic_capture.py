"""Local read-only operator capture; no Railway execution or provider calls."""
import base64,hashlib,io,json,sqlite3
from contextlib import closing
from pathlib import Path
import pytest
from tools import export_preview_diagnostics as capture


def decode(stream):
    rows=stream.getvalue().splitlines()
    assert rows[0].startswith('VCX_DIAGNOSTICS_MARKER ')
    parts=[json.loads(s.split(' ',1)[1]) for s in rows if s.startswith('VCX_DIAGNOSTICS_PART ')]
    receipt=json.loads(next(s.split(' ',1)[1] for s in rows if s.startswith('VCX_DIAGNOSTICS ')))
    raw=base64.b64decode(''.join(p['chunk'] for p in sorted(parts,key=lambda p:p['part'])))
    assert len(parts)==receipt['receipt_parts'] and hashlib.sha256(raw).hexdigest()==receipt['receipt_sha256']
    return json.loads(raw)


@pytest.fixture
def database(tmp_path,monkeypatch):
    path=tmp_path/'ripped_shorts.db'
    state={'parsed':{'video_id':'source'},'show_id':'TCB','source_validation':{'source_sha256':'verified-media'},
        'source_intelligence':{'map_id':'retained-map'},'topic_source_segments':[{'start':1,'text':'Retained speech'}],
        'result':{'segments':[{'candidate_id':'c-'+str(i),'candidate_number':i,'transcript':'Exact passage'} for i in range(1,21)]}}
    with closing(sqlite3.connect(path)) as db:
        db.execute('CREATE TABLE telegram_requests(request_id TEXT,state_json TEXT)')
        db.execute('CREATE TABLE intelligence_records(record_id TEXT,kind TEXT,payload TEXT,updated_at TEXT)')
        db.execute('CREATE TABLE source_analyses(analysis_id TEXT,status TEXT,result TEXT,error TEXT)')
        db.execute('INSERT INTO telegram_requests VALUES(?,?)',('request',json.dumps(state)))
        payload={'binding':{'request_id':'request','asset_id':'request:short:14'},
            'response':{'setup_units':['invalid-index'],'authorization':'do-not-export','reason':'Bearer sensitive-value'}}
        db.execute('INSERT INTO intelligence_records VALUES(?,?,?,?)',('assessment','boundary_semantic_response',json.dumps(payload),'retained'))
        db.commit()
    monkeypatch.setenv('RAILWAY_GIT_COMMIT_SHA','approved-sha');monkeypatch.setenv('RAILWAY_SERVICE_ID','service')
    monkeypatch.setattr(Path,'is_mount',lambda p:True)
    return path,state


def test_success_is_checksummed_stderr_readonly_and_sanitized(database,capsys):
    path,state=database;before=path.read_bytes()
    assert capture.main(['approved-sha','request','source','service'],data_root=path.parent)==0
    output=capsys.readouterr();assert not output.out
    payload=decode(io.StringIO(output.err))
    assert payload['phase']=='complete' and payload['read_only'] and payload['source_sha256']=='verified-media'
    assert len(payload['candidates'])==7 and payload['map_id']=='retained-map'
    assert payload['state_sha256']==hashlib.sha256(capture.row_body(state).encode()).hexdigest()
    assert 'do-not-export' not in json.dumps(payload) and 'sensitive-value' not in json.dumps(payload)
    assert payload['records'][0]['payload']['response']['setup_units']==['invalid-index']
    assert path.read_bytes()==before


@pytest.mark.parametrize('failure,stage,category',[
    ('identity','identity','EXECUTION_IDENTITY_MISMATCH'),('volume','volume','VOLUME_NOT_MOUNTED'),
    ('source','database_read','SOURCE_IDENTITY_MISMATCH'),('request','database_read','REQUEST_NOT_FOUND'),
    ('database','database_read','OperationalError')])
def test_failure_always_has_initial_marker_and_sanitized_error_receipt(database,monkeypatch,failure,stage,category):
    path,_=database;args=['approved-sha','request','source','service']
    if failure=='identity':monkeypatch.delenv('RAILWAY_GIT_COMMIT_SHA')
    elif failure=='volume':monkeypatch.setattr(Path,'is_mount',lambda p:False)
    elif failure=='source':args[2]='different-source'
    elif failure=='request':args[1]='different-request'
    elif failure=='database':path.unlink()
    stream=io.StringIO();assert capture.main(args,data_root=path.parent,stream=stream)==1
    result=decode(stream)
    assert result['phase']=='stopped' and result['stage']==stage and result['category']==category
    if failure=='database':assert not path.exists()


def test_exception_body_and_environment_credentials_never_enter_receipt(database,monkeypatch):
    path,_=database;secret='super-secret-provider-credential'
    monkeypatch.setenv('OPENAI_API_KEY',secret)
    def fail(*a):raise RuntimeError('Provider rejected Bearer '+secret)
    monkeypatch.setattr(capture,'export',fail)
    stream=io.StringIO();capture.main(['approved-sha','request','source','service'],data_root=path.parent,stream=stream)
    result=decode(stream)
    assert result['category']=='RuntimeError' and secret not in json.dumps(result)


def test_capture_size_limit_returns_error_instead_of_missing_fragments(database,monkeypatch):
    path,_=database;monkeypatch.setattr(capture,'export',lambda *a:{'phase':'complete','data':'x'*2500000})
    stream=io.StringIO();assert capture.main(['approved-sha','request','source','service'],data_root=path.parent,stream=stream)==1
    assert decode(stream)['category']=='EXPORT_TOO_LARGE'
