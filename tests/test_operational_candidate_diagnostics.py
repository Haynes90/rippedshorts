"""Operator diagnostics preserve technical causes without exporting private speech."""
import json
import sqlite3

import pytest
from test_boundary_specification import passage


@pytest.mark.parametrize('lane', ['short', 'highlight'])
@pytest.mark.parametrize('error_type', ['BoundaryReviewRequired', 'ReadTimeout', 'ConnectTimeout', 'Timeout'])
def test_retained_hold_causes_survive_operator_projection(monkeypatch, lane, error_type):
    import render_recovery
    from workflow_test_status import operational_snapshot
    asset = 'request:' + lane + ':12'
    state = {'source_validation': {'source_sha256': 'source'}, 'topic_source_segments': []}
    diagnostic = {'category': 'NO_EVIDENCE_SUPPORTED_PROGRESS',
        'reasons': ['ACOUSTIC_EDGE_UNRESOLVED', 'TIMED_SPEECH_EXTENDS_OUTSIDE_CUT'],
        'assessment_id': 'boundary-assessment:retained',
        'reason': 'Private speech must not be exported', 'token': 'private-token'}
    monkeypatch.setattr(render_recovery, 'preview_items', lambda *a, **k: [
        (asset, lane, {'status': 'preview_held', 'render_error': error_type,
                      'render_diagnostics': diagnostic}, {'candidate_id': 'candidate'})])
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE intelligence_records(record_id TEXT,kind TEXT,payload TEXT,digest TEXT,updated_at TEXT)')
        before = db.total_changes
        result = operational_snapshot(db, 'request', state)['candidates'][0]
        assert db.total_changes == before
    assert result['diagnostics']['category'] == diagnostic['category']
    assert result['diagnostics']['reasons'] == diagnostic['reasons']
    assert result['diagnostics']['assessment_id'] == diagnostic['assessment_id']
    assert result['error_type'] == error_type
    assert 'Private speech' not in json.dumps(result)
    assert 'private-token' not in json.dumps(result)


def test_diagnostic_projection_rejects_arbitrary_text_and_bounds_output():
    from workflow_test_status import _candidate_diagnostics
    result = _candidate_diagnostics({'category': 'private sentence',
        'reasons': ['ACOUSTIC_EDGE_UNRESOLVED'] * 1000 + ['private words'],
        'assessment_id': 'https://private.example/?token=secret', 'text': 'private words'})
    assert result['category'] is None
    assert result['reasons'] == ['ACOUSTIC_EDGE_UNRESOLVED']
    assert result['assessment_id'] is None
    assert 'private' not in json.dumps(result)


@pytest.mark.parametrize('changed',[None,'candidate','source','transcript'])
def test_retained_assessment_join_requires_current_identity(changed):
    from workflow_test_status import _construction_diagnostics
    from render_recovery import digest
    from production_intelligence import identity as fingerprint
    asset='request:short:12';clip={'candidate_id':'candidate'}
    state={'source_validation':{'source_sha256':'source'},'topic_source_segments':[]}
    assessment={'binding':{'request_id':'request','asset_id':asset,'candidate_id':'candidate',
        'source_sha256':'source','transcript_revision':digest([])},
        'reasons':['ACOUSTIC_EDGE_UNRESOLVED'],'semantic':{'complete_thought':True,'reason':'Private words'},
        'acoustic':{'end':{'measured_clear':False,'captured_margin_seconds':.019977,'private_key':'secret'}}}
    if changed=='candidate':assessment['binding']['candidate_id']='other'
    if changed=='source':assessment['binding']['source_sha256']='other'
    if changed=='transcript':assessment['binding']['transcript_revision']='other'
    with sqlite3.connect(':memory:') as db:
        db.row_factory=sqlite3.Row
        db.execute('CREATE TABLE intelligence_records(record_id TEXT,kind TEXT,payload TEXT,digest TEXT)')
        for identity,kind,payload in [
            ('candidate-construction:v1:'+asset+':intent','candidate_construction_intent',{'candidate':clip}),
            ('candidate-construction:v1:'+asset+':result','candidate_construction_result',
             {'status':'HELD','diagnostics':{'assessment_id':'boundary-assessment:fixture'}}),
            ('boundary-assessment:fixture','boundary_assessment',assessment)]:
            db.execute('INSERT INTO intelligence_records VALUES(?,?,?,?)',
                       (identity,kind,json.dumps(payload),fingerprint(payload)))
        before=db.total_changes
        result=_construction_diagnostics(db,'request',asset,clip,state)
        assert db.total_changes==before
    assert result['assessment_available'] is (changed is None)
    assert 'Private words' not in json.dumps(result) and 'secret' not in json.dumps(result)
    if changed is None:
        assert result['diagnostics']['reasons']==['ACOUSTIC_EDGE_UNRESOLVED']
        assert result['acoustic']['end']['captured_margin_seconds']==.019977


@pytest.mark.parametrize('lane,length',[('short',28.),('highlight',200.)])
@pytest.mark.parametrize('changed',[False,True])
def test_actual_validated_construction_schema_is_joined(passage,monkeypatch,lane,length,changed):
    import boundary_specification as boundary
    import production_intelligence as evidence
    from test_construction_timing import draft_fixture
    from workflow_test_status import _construction_diagnostics
    p=passage
    draft_fixture(p,monkeypatch,lane=lane,start=10.,end=10.+length,speech_end=9.8+length)
    boundary.construct_preview_candidate('request',lane,0,p['source'])
    state=p['read']();key='result' if lane=='short' else 'topic_result'
    clip=state[key]['segments'][0]
    if changed:state['source_validation']['source_sha256']='different-source'
    with evidence.database() as db:
        result=_construction_diagnostics(db,'request','request:'+lane+':1',clip,state)
    assert result['assessment_available'] is (not changed)
    if not changed:
        assert result['status']=='VALIDATED'
        assert result['semantic']['complete_thought'] is True



@pytest.mark.parametrize('changed',[None,'start','end','candidate_id','source','transcript'])
def test_exact_rendered_spec_diagnostics_are_bounded_read_only(passage,monkeypatch,changed):
    import boundary_specification as boundary,production_intelligence as evidence
    from test_construction_timing import draft_fixture
    from workflow_test_status import _construction_diagnostics
    p=passage;draft_fixture(p,monkeypatch,start=10.,end=38.,speech_end=37.8)
    boundary.construct_preview_candidate('request','short',0,p['source'])
    state=p['read']();clip=state['result']['segments'][0]
    if changed in {'start','end'}:clip[changed]+=.001
    elif changed=='candidate_id':clip[changed]='different'
    elif changed=='source':state['source_validation']['source_sha256']='other'
    elif changed=='transcript':state['topic_source_segments'][0]['text']+=' changed'
    with evidence.database() as db:
        before=db.total_changes
        result=_construction_diagnostics(db,'request','request:short:1',clip,state,detail=True)
        assert db.total_changes==before
    assert result['assessment_available'] is (changed is None)
    if changed is None:
        assert result['canonical']['specification_id']==clip['boundary_specification_id']
        assert result['canonical']['start']==10. and result['canonical']['end']==38.
        assert result['context_references'] and not result['context_references_truncated']
        assert result['speech_edges']
        assert result['acoustic']['end']['quiet_intervals']
        assert len(json.dumps(result).encode())<16384
        assert 'text' not in {k for item in result['speech_edges'] for k in item}


def test_operator_construction_scope_rejects_foreign_or_unbounded_identity():
    from workflow_test_status import operational_snapshot
    with sqlite3.connect(':memory:') as db:
        for asset in ('other:short:1','request:short:0','request:short:9999999','request:short:1?token=private'):
            with pytest.raises(ValueError,match='exact candidate'):
                operational_snapshot(db,'request',{},construction_asset=asset)
