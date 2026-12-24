"""Receipt-backed navigation through the existing bot, database and review portal."""
from contextlib import closing
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from audio_master_handoff import connect


def notify(request_id, stage, revision='ready'):
    import telegram_intake as tg
    from caption_review_web import review_url_for_request, _public_base_url
    from durable_jobs import ensure_schema
    if not _public_base_url():
        return {'status': 'not_configured'}
    with closing(connect()) as db:
        row = db.execute('SELECT chat_id,user_id FROM telegram_requests WHERE request_id=?', (request_id,)).fetchone()
        if not row or not tg._authorized(str(row['chat_id']), str(row['user_id'])):
            raise ValueError('Review destination does not match an authorized existing request')
    url = review_url_for_request(request_id, stage)
    if not url:
        return {'status': 'not_configured'}
    event = 'clip-review:' + hashlib.sha256(request_id.encode()).hexdigest()
    with closing(connect()) as db, db:
        ensure_schema(db)
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT * FROM telegram_requests WHERE request_id=?', (request_id,)).fetchone()
        if not row or not tg._authorized(str(row['chat_id']), str(row['user_id'])):
            raise ValueError('Review destination does not match an authorized existing request')
        previous = db.execute('SELECT * FROM durable_outbox WHERE event_id=?', (event,)).fetchone()
        if not previous:
            # Reuse the prior job-specific navigation message instead of sending
            # another card when upgrading from stage-specific notification keys.
            previous = db.execute("SELECT * FROM durable_outbox WHERE job_id=? AND destination='telegram_review_navigation' ORDER BY updated_at DESC LIMIT 1", (request_id,)).fetchone()
        receipt = json.loads(previous['receipt'] or '{}') if previous else {}
        if previous and previous['state'] != 'COMPLETE':
            return {'status': 'verification_required'}  # never resend an uncertain send
        state = json.loads(row['state_json'])
        preview_first = state.get('preview_first_version') == 1
        if preview_first:
            # The portal's current-revision proof and outbox admission share this
            # transaction. An uninitialized evidence ledger has no ready media.
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='intelligence_records'").fetchone():
                return {'status': 'previews_not_ready'}
            if not any(clip['finished'] for clip in __import__('finished_clip_review').clips(
                    request_id, state, db=db)):
                return {'status': 'previews_not_ready'}
        if (previous and receipt.get('url') == url and receipt.get('navigation_version') == 2
                and (not preview_first or receipt.get('verified_previews_ready') is True)):
            return {'status': 'already_delivered', 'message_id': receipt.get('message_id')}
        timestamp = tg.now()
        db.execute("INSERT INTO durable_outbox(event_id,job_id,destination,state,created_at,updated_at) VALUES (?,?,?,'SENDING',?,?) ON CONFLICT(event_id) DO UPDATE SET state='SENDING',updated_at=excluded.updated_at",
                   (event, request_id, 'telegram_review_navigation', timestamp, timestamp))
        chat_id = str(row['chat_id'])
    payload = {'chat_id': chat_id, 'text': ('Verified previews are available. Open the website to watch, edit and approve them.' if preview_first else 'Your clips are ready for review. Open the website to watch, edit and approve them.'),
               'reply_markup': {'inline_keyboard': [[{'text': 'Review Clips', 'url': url}]]}}
    method = 'sendMessage'
    if receipt.get('message_id'):
        method = 'editMessageText'
        payload['message_id'] = receipt['message_id']
    try:
        response = tg.telegram(method, payload)
        message_id = (response.get('result') or {}).get('message_id') or receipt.get('message_id')
        if not response.get('ok') or not message_id:
            raise ValueError('Telegram acknowledgment missing')
    except Exception:
        with closing(connect()) as db, db:
            db.execute("UPDATE durable_outbox SET state='UNCERTAIN',last_error='Telegram outcome requires verification',updated_at=? WHERE event_id=?", (tg.now(), event))
        return {'status': 'verification_required'}
    with closing(connect()) as db, db:
        db.execute("UPDATE durable_outbox SET state='COMPLETE',receipt=?,updated_at=? WHERE event_id=?",
                   (json.dumps({'message_id': message_id, 'url': url, 'stage': stage, 'navigation_version':2, 'verified_previews_ready':preview_first}), tg.now(), event))
    return {'status': 'delivered', 'message_id': message_id}


def notify_safely(request_id, stage, revision='ready'):
    try:
        result = notify(request_id, stage, revision)
    except Exception:
        import logging
        logging.getLogger(__name__).exception('Review navigation unavailable request=%s stage=%s', request_id, stage)
        result = {'status': 'unavailable'}
    if result.get('status') in {'unavailable','verification_required'}:
        code = 'NOTIFICATION_UNAVAILABLE' if result['status']=='unavailable' else 'DELIVERY_UNCERTAIN'
        evidence = hashlib.sha256(json.dumps([request_id,stage,revision,result['status']]).encode()).hexdigest()
        try:
            queue_incident(request_id,'review_notification',code,evidence)
        except Exception:
            import logging
            logging.getLogger(__name__).exception('Operational incident persistence failed request=%s',request_id)
    return result


def queue_incident(request_id, stage, code, evidence_ref, *, db=None):
    """New bounded alert intent only; never backfill historical problem records."""
    import re
    from durable_jobs import ensure_schema
    if (stage,code) not in {('portal_review','OWNER_REPORTED'),
            ('review_notification','NOTIFICATION_UNAVAILABLE'),('review_notification','DELIVERY_UNCERTAIN')}:
        raise ValueError('Unsupported operational incident classification')
    if not isinstance(evidence_ref,str) or not re.fullmatch('[a-f0-9]{32,64}',evidence_ref):
        raise ValueError('Operational evidence requires an opaque internal reference')
    if db is None:
        with closing(connect()) as db, db:
            return queue_incident(request_id,stage,code,evidence_ref,db=db)
    ensure_schema(db)
    if not db.in_transaction:db.execute('BEGIN IMMEDIATE')
    if not db.execute('SELECT 1 FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone():
        raise ValueError('Operational incident request not found')
    event=hashlib.sha256(json.dumps(['operational-incident-v1',request_id,stage,code,evidence_ref]).encode()).hexdigest()
    payload=json.dumps(dict(version=1,stage=stage,code=code,evidence_ref=evidence_ref),sort_keys=True)
    timestamp=datetime.now(timezone.utc).isoformat()
    db.execute("INSERT INTO durable_outbox(event_id,job_id,destination,payload_json,state,created_at,updated_at) VALUES (?,?,?,?,'PENDING',?,?) ON CONFLICT(event_id) DO NOTHING",
               (event,request_id,'telegram_operational_incident',payload,timestamp,timestamp))
    state=db.execute('SELECT state FROM durable_outbox WHERE event_id=?',(event,)).fetchone()[0]
    return dict(event_id=event,alert_status=state)


def deliver_incidents(*, at=None):
    """One authorized, rate-bound outbox admission. Unknown sends never replay."""
    import telegram_intake as tg
    from durable_jobs import ensure_schema
    now=at or datetime.now(timezone.utc)
    interval=max(300,int(os.getenv('RIPPED_TELEGRAM_WEBHOOK_CHECK_SECONDS','300')))
    with closing(connect()) as db, db:
        ensure_schema(db)
        db.execute('BEGIN IMMEDIATE')
        pending=db.execute("SELECT event_id,job_id FROM durable_outbox WHERE destination='telegram_operational_incident' AND state='PENDING' ORDER BY created_at,event_id LIMIT 1").fetchone()
        if not pending:return dict(status='empty')
        if db.execute("SELECT 1 FROM durable_outbox WHERE destination='telegram_operational_incident' AND state IN ('SENDING','UNCERTAIN','COMPLETE') AND updated_at>? LIMIT 1",
                      ((now-timedelta(seconds=interval)).isoformat(),)).fetchone():
            return dict(status='rate_limited')
        event,request_id=pending['event_id'],pending['job_id']
        row=db.execute('SELECT chat_id,user_id FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()
        if not row or not tg._authorized(str(row['chat_id']),str(row['user_id'])):
            db.execute("UPDATE durable_outbox SET state='BLOCKED',last_error='DESTINATION_AUTHORIZATION_REQUIRED',updated_at=? WHERE event_id=?",(now.isoformat(),event))
            return dict(status='destination_blocked')
        chat_id=str(row['chat_id'])
        db.execute("UPDATE durable_outbox SET state='SENDING',attempt_count=attempt_count+1,updated_at=? WHERE event_id=?",(now.isoformat(),event))
    # The durable claim is committed before external I/O, never over a DB lock.
    text=('Ripped Shorts recorded a problem that needs attention. '
          f'Request {str(request_id)[:8]}; incident {event[:12]}. '
          'Existing media and owner work are preserved. This is not an approval or scheduling action.')
    try:
        response=tg.telegram('sendMessage',dict(chat_id=chat_id,text=text))
        message_id=(response.get('result') or {}).get('message_id')
        if not response.get('ok') or type(message_id) is not int or message_id<=0:
            raise ValueError('Telegram acknowledgment missing')
    except Exception:
        with closing(connect()) as db, db:
            db.execute("UPDATE durable_outbox SET state='UNCERTAIN',last_error='ALERT_OUTCOME_REQUIRES_VERIFICATION',updated_at=? WHERE event_id=?",(now.isoformat(),event))
        return dict(status='verification_required')
    with closing(connect()) as db, db:
        db.execute("UPDATE durable_outbox SET state='COMPLETE',receipt=?,updated_at=? WHERE event_id=?",
                   (json.dumps(dict(message_id=message_id)),now.isoformat(),event))
    return dict(status='acknowledged',message_id=message_id)
