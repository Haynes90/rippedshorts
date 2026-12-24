"""Existing report ledger -> durable sanitized alert, never editorial actions."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from unittest.mock import Mock

import pytest
from test_editorial_framing_review import review
from test_finished_clip_review import read_state

AT = datetime(2026, 12, 24, 18, tzinfo=timezone.utc)


def report(r, message='Private transcript text https://example.test/?token=private-secret'):
    return r['client'].post('/api/ripped-shorts/review/' + r['token'] + '/problem', json={'message': message})


def events(r):
    with r['storage'].connect() as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='durable_outbox'").fetchone():
            return []
        return [dict(row) for row in db.execute("SELECT * FROM durable_outbox WHERE destination='telegram_operational_incident'")]


def test_report_is_atomic_deduplicated_and_alert_excludes_private_content(review):
    r = review
    before = read_state(r)
    response = report(r)
    assert response.status_code == 200 and response.json()['alert_status'] == 'PENDING'
    assert report(r).status_code == 200
    assert len(events(r)) == 1 and events(r)[0]['state'] == 'PENDING'
    r['telegram'].assert_not_called()
    assert r['navigation'].deliver_incidents(at=AT)['status'] == 'acknowledged'
    assert events(r)[0]['state'] == 'COMPLETE'
    payload = r['telegram'].call_args.args[1]
    assert payload['chat_id'] == 'saved-chat'
    assert 'private-secret' not in json.dumps(payload) and 'Private transcript' not in json.dumps(payload)
    assert r['token'] not in json.dumps(payload) and '/review/' not in json.dumps(payload)
    assert read_state(r) == before
    assert report(r).json()['alert_status'] == 'COMPLETE'
    assert r['navigation'].deliver_incidents(at=AT + timedelta(hours=1))['status'] == 'empty'
    assert r['telegram'].call_count == 1


@pytest.mark.parametrize('interrupted', [False, True])
def test_unknown_send_and_process_interruption_never_replay(review, interrupted):
    r = review
    assert report(r).status_code == 200
    r['telegram'].side_effect = KeyboardInterrupt if interrupted else TimeoutError
    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            r['navigation'].deliver_incidents(at=AT)
    else:
        assert r['navigation'].deliver_incidents(at=AT)['status'] == 'verification_required'
    assert events(r)[0]['state'] == ('SENDING' if interrupted else 'UNCERTAIN')
    r['telegram'].reset_mock(side_effect=True)
    assert r['navigation'].deliver_incidents(at=AT + timedelta(hours=1))['status'] == 'empty'
    r['telegram'].assert_not_called()


def test_rate_is_durable_and_destination_is_rechecked(review, monkeypatch):
    r = review
    assert report(r, 'One problem').status_code == 200
    assert report(r, 'A different problem').status_code == 200
    assert r['navigation'].deliver_incidents(at=AT)['status'] == 'acknowledged'
    assert r['navigation'].deliver_incidents(at=AT + timedelta(seconds=299))['status'] == 'rate_limited'
    monkeypatch.setattr(r['tg'], '_authorized', lambda *args: False)
    assert r['navigation'].deliver_incidents(at=AT + timedelta(seconds=301))['status'] == 'destination_blocked'
    assert {event['state'] for event in events(r)} == {'COMPLETE', 'BLOCKED'}
    assert r['telegram'].call_count == 1


def test_concurrent_watchdog_claims_send_once(review):
    r = review
    assert report(r).status_code == 200
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: r['navigation'].deliver_incidents(at=AT), range(2)))
    assert r['telegram'].call_count == 1 and events(r)[0]['state'] == 'COMPLETE'


def test_existing_historical_problem_is_not_backfilled(review):
    r = review
    from production_intelligence import record
    record('portal_problem', 'historical', {'request_id': 'existing', 'message': 'Private old report'})
    assert r['navigation'].deliver_incidents(at=AT)['status'] == 'empty'
    r['telegram'].assert_not_called()


@pytest.mark.parametrize('status,expected', [('previews_not_ready', 0), ('verification_required', 1), ('unavailable', 1)])
def test_observed_notification_failure_queues_only_actual_failure(review, monkeypatch, status, expected):
    r = review
    monkeypatch.setattr(r['navigation'], 'notify', lambda *a, **k: {'status': status})
    assert r['navigation'].notify_safely('existing', 'unsafe private text')['status'] == status
    assert len(events(r)) == expected
    if expected:
        assert 'unsafe private text' not in events(r)[0]['payload_json']
    r['telegram'].assert_not_called()


def test_operational_snapshot_exposes_alert_state_without_content(review):
    r = review
    report(r)
    from workflow_test_status import operational_snapshot
    with r['storage'].connect() as db:
        before = db.total_changes
        snapshot = operational_snapshot(db, 'existing', read_state(r))
        assert db.total_changes == before
    assert snapshot['operational_incidents'][0]['state'] == 'PENDING'
    assert snapshot['operational_incidents'][0]['issue_resolved'] is False
    assert 'Private transcript' not in json.dumps(snapshot['operational_incidents'])


def test_report_and_intent_roll_back_together(review, monkeypatch):
    r = review
    from production_intelligence import database
    with database() as db:
        before = db.execute("SELECT count(*) FROM intelligence_records WHERE kind='portal_problem'").fetchone()[0]
    monkeypatch.setattr(r['navigation'], 'queue_incident', Mock(side_effect=ValueError('Injected intent failure')))
    with pytest.raises(ValueError, match='Injected intent failure'):
        report(r)
    with database() as db:
        assert db.execute("SELECT count(*) FROM intelligence_records WHERE kind='portal_problem'").fetchone()[0] == before
