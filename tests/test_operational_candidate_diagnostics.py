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
        db.execute('CREATE TABLE intelligence_records(record_id TEXT,kind TEXT,payload TEXT,updated_at TEXT)')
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
