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

def expand(value,pool):
    if isinstance(value,dict):
        if set(value)=={'$evidence_ref'}:return expand(pool[value['$evidence_ref']],pool)
        return {k:expand(v,pool) for k,v in value.items() if k!='evidence_pool'}
    if isinstance(value,list):return [expand(v,pool) for v in value]
    return value


def test_scoped_oversized_selector_and_complete_construction_evidence(database):
    path,state=database
    common='Exact retained setup and payoff. '*100
    with closing(sqlite3.connect(path)) as db:
        # More than the supported transport budget, almost entirely unrelated candidates.
        selector={'segments':[{'candidate_id':'unrelated-'+str(i),'transcript':str(i)+'z'*200000} for i in range(20)],
                  'execution_evidence':{'elapsed_seconds':861.499}}
        selector['segments'] += state['result']['segments'][13:20]
        db.execute('INSERT INTO source_analyses VALUES(?,?,?,?)',('sentence-discovery-v3:exact','COMPLETE',json.dumps(selector),None))
        for n in range(14,21):
            asset='request:short:'+str(n);assessment='boundary-assessment:exact-'+str(n)
            candidate={**state['result']['segments'][n-1],'transcript':common,
                'selection_provenance':{'discovery_id':'sentence-discovery-v3:exact'}}
            rows=[('candidate-construction:v1:'+asset+':intent','candidate_construction_intent',{'candidate':candidate}),
                ('candidate-construction:v1:'+asset+':0','candidate_construction_step',{'before':candidate,'after':{**candidate,'start':n,'end':n+10}}),
                ('candidate-construction:v1:'+asset+':result','candidate_construction_result',{'status':'HELD','diagnostics':{'assessment_id':assessment}}),
                (assessment,'boundary_assessment',{'binding':{'asset_id':asset},'reasons':['CONTEXT_REQUIRES_EXPLICIT_EDIT'],
                    'context_references':[{'segment_index':n,'word_index':2}],'intended_transcript':common}),
                (assessment+':semantic-response','boundary_semantic_response',{'binding':{'asset_id':asset},
                    'response':{'setup_units':[0],'payoff_units':[3],'complete_thought':False,'reason':common}})]
            for key,kind,payload in rows:db.execute('INSERT INTO intelligence_records VALUES(?,?,?,?)',(key,kind,json.dumps(payload),'retained'))
        # Prefix collisions and another request must never enter the scope.
        for asset in ['request:short:140','other-request:short:14']:
            db.execute('INSERT INTO intelligence_records VALUES(?,?,?,?)',('candidate-construction:v1:'+asset+':intent','candidate_construction_intent',json.dumps({'candidate':{'candidate_id':'unrelated'}}),'retained'))
        db.commit()
    before=path.read_bytes();payload=capture.export(path,'request','source');restored=expand(payload,payload['evidence_pool'])
    assert payload['requested_candidates']==list(range(14,21))
    assert len(restored['candidates'])==7
    assert len(restored['analyses'][0]['result']['segments'])==7
    assert 'unrelated' not in json.dumps(restored)
    assert len([r for r in restored['records'] if r['kind']=='candidate_construction_step'])==7
    assessment=next(r['payload'] for r in restored['records'] if r['record_id']=='boundary-assessment:exact-14')
    assert assessment['reasons']==['CONTEXT_REQUIRES_EXPLICIT_EDIT']
    assert assessment['context_references']==[{'segment_index':14,'word_index':2}]
    assert assessment['intended_transcript']==common
    semantic=next(r['payload']['response'] for r in restored['records'] if r['record_id']=='boundary-assessment:exact-14:semantic-response')
    assert semantic['reason']==common and semantic['setup_units']==[0]
    size=capture.receipt_size(payload)
    print('Representative scoped receipt:',json.dumps(size),'original selector bytes:',len(json.dumps(selector).encode()))
    assert size['encoded_characters']<size['max_encoded_characters']
    assert size['payload_bytes']<50000
    assert path.read_bytes()==before
    stream=io.StringIO();capture.emit(payload,stream)
    # The same existing fragment/checksum decoder still works.
    assert decode(io.StringIO('VCX_DIAGNOSTICS_MARKER {}\n'+stream.getvalue()))==payload


def test_missing_candidates_and_records_explicit_not_reconstructed(database):
    path,state=database
    state['result']['segments']=state['result']['segments'][:14]
    with closing(sqlite3.connect(path)) as db:
        db.execute('UPDATE telegram_requests SET state_json=?',(json.dumps(state),));db.commit()
    result=capture.export(path,'request','source')
    assert len(result['evidence_availability'])==7
    missing=result['evidence_availability'][-1]
    assert missing['candidate_number']==20 and not missing['candidate_present']
    assert 'boundary_semantic_response' in missing['missing_record_types']
    assert all(c['candidate_number']!=20 for c in result['candidates'])


def test_candidate_receipt_preserves_limit_and_reports_oversize(database,monkeypatch):
    path,_=database
    assert capture.main(['approved-sha','request','source','service','14'],data_root=path.parent,stream=io.StringIO())==0
    single=capture.export(path,'request','source',14)
    assert single['requested_candidates']==[14] and len(single['candidates'])==1
    assert all(r['candidate_number']==14 for r in single['evidence_availability'])
    assert capture.MAX_PARTS==350 and capture.CHUNK_CHARACTERS==7000
    monkeypatch.setattr(capture,'export',lambda *a:{'phase':'complete','data':'x'*2500000})
    stream=io.StringIO()
    assert capture.main(['approved-sha','request','source','service','14'],data_root=path.parent,stream=stream)==1
    result=decode(stream)
    assert result['category']=='EXPORT_TOO_LARGE' and result['candidate_scope']==14
    assert result['size']['encoded_characters']>result['size']['max_encoded_characters']
    assert len([s for s in stream.getvalue().splitlines() if s.startswith('VCX_DIAGNOSTICS_PART ')])==1


def test_repeated_payloads_losslessly_shared():
    reason={'reason':'Meaningful evidence. '*1000,'references':[{'segment_index':10,'word_index':2}]}
    original={'phase':'complete','records':[reason,reason],'candidate':{'transcript':'retained speech '*500},
              'step':{'before':{'transcript':'retained speech '*500},'after':{'transcript':'retained speech '*500}}}
    packed=capture.compact(original)
    assert expand(packed,packed['evidence_pool'])=={**original,'projection_version':2}
    assert len(capture.row_body(packed))<len(capture.row_body(original))


def test_explicit_assessment_links_without_bindings_and_partial_selector_failure(database):
    path,state=database
    with closing(sqlite3.connect(path)) as db:
        records=[('candidate-construction:v1:request:short:14:result','candidate_construction_result',
                  {'status':'HELD','diagnostics':{'assessment_id':'boundary-assessment:unbound'}}),
                 ('boundary-assessment:unbound','boundary_assessment',{'reasons':['ACTUAL_RETAINED_REASON']}),
                 ('boundary-assessment:unbound:semantic-response','boundary_semantic_response',{'response':{'complete_thought':False}})]
        for key,kind,payload in records:db.execute('INSERT INTO intelligence_records VALUES(?,?,?,?)',(key,kind,json.dumps(payload),'retained'))
        db.execute('INSERT INTO source_analyses VALUES(?,?,?,?)',('boundary-assessment:unbound','FAILED',None,'Retained technical failure'))
        db.commit()
    result=capture.export(path,'request','source',14)
    available=result['evidence_availability'][0]
    assert 'boundary_assessment' not in available['missing_record_types']
    assert 'boundary_semantic_response' not in available['missing_record_types']
    assert result['analyses'][0]['status']=='FAILED'
    assert result['analyses'][0]['error']=='Retained technical failure'


@pytest.mark.parametrize('number',['13','21','bad'])
def test_invalid_candidate_scope_cannot_expand_capture(database,number):
    path,_=database;stream=io.StringIO()
    assert capture.main(['approved-sha','request','source','service',number],data_root=path.parent,stream=stream)==1
    assert decode(stream)['stage']=='identity'
