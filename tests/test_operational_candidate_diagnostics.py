"""Operator diagnostics preserve technical causes without exporting private speech."""
import json
import sqlite3

import pytest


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
