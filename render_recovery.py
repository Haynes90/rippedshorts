"""Request-scoped render receipts in the existing SQLite evidence/lease tables.

No Sheets reconstruction, intake, provider analysis, scheduling or publishing.
An uncertain or deterministic attempt requires review, not another identical run.
"""
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
import hashlib
import json
from datetime import datetime, timezone

import production_intelligence as evidence

LANES = {'short': ('result', 'candidate_reviews'), 'highlight': ('topic_result', 'topic_reviews')}
SELECTED = {'approved', 'approve', 'queued', 'rendering', 'rendered', 'render_failed'}
PROOF = ('media_duration', 'video_stream', 'audio_stream', 'format_valid', 'export_edges')
_CURRENT = ContextVar('render_asset_ticket', default=None)
_PREVIEW_LEASE = ContextVar('preview_discovery_lease', default=None)


class RenderReviewRequired(ValueError):
    pass


class PreviewStopped(RenderReviewRequired):
    processing_paused=True
    def __init__(self, reason):
        super().__init__(reason)
        self.reason=reason


class PreviewConflict(RenderReviewRequired):
    def __init__(self, message, **details):
        super().__init__(message)
        self.diagnostics={'category':'RECONCILIATION_REQUIRED',**details}


def preview_fence(db, request_id):
    """Called in the same transaction as protected writes, never after a write."""
    lease=_PREVIEW_LEASE.get()
    if lease is None:return
    from durable_jobs import renew_owned
    if lease['request_id']!=request_id or not renew_owned(db,request_id,lease['action'],lease['owner'],7200):
        raise PreviewStopped('lease_lost')


def preview_authority(db, request_id, *, admission=False):
    if not db.in_transaction:db.execute('BEGIN IMMEDIATE')
    preview_fence(db,request_id)
    _,state=_state(db,request_id)
    lease=_PREVIEW_LEASE.get()
    if lease and lease.get('source_binding') and lease['source_binding']!=preview_source_binding(state):
        raise PreviewConflict('Discovery source/transcript changed; checkpoint requires reconciliation',
            expected_fingerprint=lease['source_binding'],observed_fingerprint=preview_source_binding(state))
    if any(state.get(k) for k in ('copy_review_completed_at','schedule_master','schedule_requested_at')):
        raise PreviewStopped('batch_finalized')
    if admission and lease and __import__('time').monotonic()>=lease.get('deadline',float('inf')):
        raise PreviewStopped('discovery_time_budget')
    return state


def preview_source_binding(state):
    return digest([state.get('source_validation'),state.get('source_intelligence'),state.get('topic_source_segments')])


def digest(value):
    return hashlib.sha256(evidence.encoded(value).encode()).hexdigest()


def _put(db, kind, key, payload):
    body = evidence.encoded(payload)
    prior = db.execute('SELECT kind,payload FROM intelligence_records WHERE record_id=?', (key,)).fetchone()
    if prior:
        if prior['kind'] != kind or prior['payload'] != body:
            raise RenderReviewRequired('Immutable render evidence differs; verification required')
        return key
    db.execute('INSERT INTO intelligence_records(record_id,kind,payload,digest,updated_at) VALUES(?,?,?,?,?)',
               (key, kind, body, evidence.identity(payload), datetime.now(timezone.utc).isoformat()))
    return key


def _get(db, key, kind):
    row = db.execute('SELECT kind,payload,digest FROM intelligence_records WHERE record_id=?', (key,)).fetchone()
    if not row:
        return None
    payload = json.loads(row['payload'])
    if row['kind'] != kind or evidence.identity(payload) != row['digest']:
        raise RenderReviewRequired('Render evidence fingerprint failed')
    return payload


def _state(db, request_id):
    row = db.execute('SELECT * FROM telegram_requests WHERE request_id=?', (request_id,)).fetchone()
    if not row:
        raise RenderReviewRequired('Existing request is required')
    return row, json.loads(row['state_json'])


def asset_id(request_id, lane, clip, index):
    number = clip.get('candidate_number') or index + 1 if lane == 'short' else index + 1
    return f'{request_id}:{lane}:{number}'


def ticket(request_id, state, lane, index):
    key, reviews = LANES[lane]
    clips = (state.get(key) or {}).get('segments') or []
    if type(index) is not int or not 0 <= index < len(clips):
        raise RenderReviewRequired('Selected asset is unavailable')
    clip = clips[index]
    review = (state.get(reviews) or {}).get(str(index)) or {}
    if review.get('status') not in SELECTED:
        raise RenderReviewRequired('Explicit candidate selection is required')
    identity = asset_id(request_id, lane, clip, index)
    from clip_review_state import prepare_segment
    prepared, revisions = prepare_segment(request_id, identity, clip)
    inputs = {k: prepared.get(k) for k in ('start', 'end', 'duration', 'framing_mode')}
    inputs['transcript'] = prepared.get('transcript')
    if lane=='short' and prepared.get('vertical_settings') is not None:inputs['vertical_settings']=prepared['vertical_settings']
    if lane=='short' and prepared.get('vertical_draft_revision') is not None:inputs['vertical_draft_revision']=prepared['vertical_draft_revision']
    inputs.update(candidate_id=clip.get('candidate_id') or identity, review_revisions=revisions,
                  source_sha256=(state.get('source_validation') or {}).get('source_sha256'))
    revision = digest(inputs)
    return dict(request_id=request_id, lane=lane, index=index, asset_id=identity,
                candidate_id=inputs['candidate_id'], revision=revision,
                approval_revisions=revisions, source_sha256=inputs['source_sha256'],
                action='asset-render:' + identity + ':' + revision)


def _successful(clip, review):
    return (review.get('status') == 'rendered' and (review.get('clip_url') or review.get('segment_url'))
            and all((clip.get('completion_check') or {}).get(k) is True for k in PROOF))


def failure_kind(review):
    text = str(review.get('render_error') or '').lower()
    diagnostic = review.get('render_diagnostics') or {}
    if (review.get('render_error_type') == 'CompletionReviewRequired' or diagnostic.get('stage')
            or any(v in text for v in ('boundary', 'boundaries', 'speech', 'sentence', 'complete thought',
                                       'approved excerpt', 'framing', 'source identity', 'integrity'))):
        return 'HELD_VALIDATION'
    if (review.get('render_failure_phase') == 'source_access'
            and review.get('render_error_type') in {'Timeout', 'ReadTimeout', 'ConnectTimeout', 'ConnectionError'}):
        return 'FAILED_TRANSIENT_SOURCE_ACCESS'
    return 'HELD_VERIFICATION'  # upload/commit/unknown outcomes must never be blindly replayed


def _assert_local_selection(state):
    if state.get('recovered_approvals_from_sheet') and not state.get('selection_restored_from_receipt'):
        raise RenderReviewRequired('Video-wide retry overwrote this selection; verified request receipt restoration required')


def _reviewed_correction(db, item):
    """A new explicit editorial/framing approval can authorize a new revision.

    A code version, changed source checksum, clock or repeated approval click is
    not evidence of a corrected boundary and cannot release a deterministic hold.
    """
    for row in db.execute('SELECT payload FROM intelligence_records WHERE kind=? AND record_id LIKE ?',
                          ('render_hold', 'asset-render:' + item['request_id'] + ':%')):
        hold = json.loads(row['payload'])
        old = hold.get('ticket') or {}
        if old.get('asset_id') != item['asset_id'] or old.get('candidate_id') != item['candidate_id']:
            continue
        if old.get('source_sha256') != item['source_sha256']:
            continue
        if hold.get('category', hold.get('outcome')) != 'HELD_VALIDATION':
            continue  # uncertain upload/commit outcomes require receipt reconciliation
        kind = 'framing' if 'framing' in str((hold.get('review') or {}).get('render_error')).lower() else 'editorial'
        value = item['approval_revisions'].get(kind)
        if value and value != (old.get('approval_revisions') or {}).get(kind):
            return True
    return False


def _snapshot(db, request_id, state):
    _assert_local_selection(state)
    payload = dict(request_id=request_id, source_video_id=(state.get('parsed') or {}).get('video_id'),
                   source_sha256=(state.get('source_validation') or {}).get('source_sha256'),
                   collections={key: deepcopy(state.get(key) or {}) for key in
                                ('result', 'candidate_reviews', 'topic_result', 'topic_reviews')})
    key = 'selected-batch:' + request_id + ':' + digest(payload)
    _put(db, 'selected_batch', key, payload)
    return key


def prepare_queue(request_id, lane, index):
    """Freeze a ticket before submitting work, never resolve an old index later."""
    with evidence.database() as db:
        _, state = _state(db, request_id)
        result = ticket(request_id, state, lane, index)
        db.execute('BEGIN IMMEDIATE')
        if digest(_state(db, request_id)[1]) != digest(state):
            raise RenderReviewRequired('Selection changed while preparing render ticket')
        _snapshot(db, request_id, state)
        key, reviews = LANES[lane]
        clip = state[key]['segments'][index]
        review = state[reviews][str(index)]
        if _successful(clip, review):
            if not _get(db, result['action'] + ':success', 'render_success'):
                _put(db, 'render_success', result['action'] + ':success',
                     dict(ticket=result, clip=deepcopy(clip), review=deepcopy(review)))
            return None, 'already_rendered'
        if _get(db, result['action'] + ':success', 'render_success'):
            return None, 'successful_receipt_requires_reconciliation'
        if review.get('status') == 'rendered' or review.get('clip_url') or review.get('segment_url'):
            return None, 'existing_media_requires_verification'
        if _get(db, result['action'] + ':hold', 'render_hold'):
            return None, 'held_requires_review'
        if (review.get('status') == 'render_failed' and failure_kind(review) != 'FAILED_TRANSIENT_SOURCE_ACCESS'
                and not _reviewed_correction(db, result)):
            _put(db, 'render_hold', result['action'] + ':hold',
                 dict(ticket=result, category=failure_kind(review), review=deepcopy(review)))
            return None, 'held_requires_review'
        return result, 'eligible'


def retry_plan(request_id, chat_id):
    """Only the owning request's approved assets; Sheets is never queried."""
    with evidence.database() as db:
        row, state = _state(db, request_id)
        if str(row['chat_id']) != str(chat_id):
            raise RenderReviewRequired('Retry destination differs from the existing request')
        _assert_local_selection(state)
        positions = [(lane, int(index)) for lane, (_, reviews) in LANES.items()
                     for index, review in (state.get(reviews) or {}).items()
                     if review.get('status') in SELECTED]
    planned, held = [], []
    for lane, index in positions:
        item, reason = prepare_queue(request_id, lane, index)
        if item:
            planned.append(item)
        else:
            held.append(dict(lane=lane, index=index, reason=reason))
    return planned, held


def current_index(state, lane, fallback):
    """Recheck stable asset/revision at every commit; never update a sibling index."""
    expected = _CURRENT.get()
    if expected is None:
        return fallback
    key, _ = LANES[lane]
    for index, clip in enumerate((state.get(key) or {}).get('segments') or []):
        if asset_id(expected['request_id'], lane, clip, index) != expected['asset_id']:
            continue
        candidate = ticket(expected['request_id'], state, lane, index)
        if candidate['candidate_id'] == expected['candidate_id'] and candidate['revision'] == expected['revision']:
            return index
    raise RenderReviewRequired('Selected asset or approval revision changed during rendering')


def current_asset_id(default):
    return (_CURRENT.get() or {}).get('asset_id', default)


def preview_ticket(request_id, state, identity):
    """Validated candidate authority is separate from any owner selection."""
    if state.get('preview_first_version') != 1 or str(state.get('show_id') or '').upper() not in {'TCB','TDOG'}:
        raise RenderReviewRequired('Preview-first processing is not enabled for this request')
    for lane,(key,_) in LANES.items():
        for index,clip in enumerate((state.get(key) or {}).get('segments') or []):
            if asset_id(request_id,lane,clip,index) != identity:
                continue
            revisions={}
            from clip_review_state import reviews, prepare_segment
            if any(r['asset_id']==identity for r in reviews(request_id)):
                clip,revisions=prepare_segment(request_id,identity,clip)
            inputs={k:clip.get(k) for k in ('start','end','framing_mode','transcript')}
            # Duration is derived, never a second identity for the same bounds.
            # Real exports recalculate it (e.g. 4.1-.9 != literal 3.2).
            if lane=='short' and clip.get('vertical_settings') is not None:inputs['vertical_settings']=clip['vertical_settings']
            if lane=='short' and clip.get('vertical_draft_revision') is not None:inputs['vertical_draft_revision']=clip['vertical_draft_revision']
            inputs['duration']=float(clip['end'])-float(clip['start'])
            inputs.update(candidate_id=clip.get('candidate_id') or identity,review_revisions=revisions,
                source_sha256=(state.get('source_validation') or {}).get('source_sha256'))
            return dict(request_id=request_id,lane=lane,index=index,asset_id=identity,
                candidate_id=inputs['candidate_id'],revision=digest(inputs),approval_revisions=revisions)
    raise RenderReviewRequired('Candidate no longer matches the discovery record')


def audited_preview_outcome(db,request_id,state,item,candidate,intents,*,active=False):
    """Project only source/revision-bound existing operator evidence; never retry."""
    asset=item['asset_id'];lane=item['lane']
    for record in intents:
        try:intent=json.loads(record['payload'])
        except (ValueError,TypeError):continue
        if not isinstance(intent,dict) or not isinstance(intent.get('targets'),list):continue
        if intent.get('request_id')!=request_id or not record['record_id'].endswith(':'+lane):continue
        target=next((t for t in intent.get('targets',[]) if isinstance(t,dict) and t.get('asset_id')==asset),None)
        if not target or target.get('candidate_id')!=item['candidate_id'] or target.get('expected_revision')!=item['revision']:continue
        authorization=record['record_id'][:-len(lane)-1]
        namespace='candidate-construction:'+authorization+':'+asset
        checkpoint=_get(db,namespace+':resume','candidate_construction_checkpoint')
        if isinstance(checkpoint,dict) and checkpoint.get('binding')==digest([candidate,state.get('source_validation'),state.get('topic_source_segments')]):
            return dict(status='preview_running' if active else 'preview_paused',
                render_error='Bounded recovery paused',render_diagnostics={'category':'RECOVERY_BUDGET_PAUSED'})
        held=_get(db,authorization+':'+asset+':hold','operator_candidate_hold')
        constructed=_get(db,namespace+':result','candidate_construction_result')
        if not isinstance(held,dict) or held.get('asset_id')!=asset or held.get('status')!='held' or not isinstance(constructed,dict) or constructed.get('status')!='HELD':continue
        diagnostics={**(constructed.get('diagnostics') or {}),**(held.get('diagnostics') or {})}
        assessment=_get(db,diagnostics.get('assessment_id'),'boundary_assessment') if diagnostics.get('assessment_id') else None
        binding=(assessment or {}).get('binding') or {}
        if (binding.get('request_id')!=request_id or binding.get('asset_id')!=asset
                or binding.get('candidate_id')!=item['candidate_id']
                or not binding.get('source_sha256') or binding['source_sha256']!=(state.get('source_validation') or {}).get('source_sha256')
                or binding.get('transcript_revision')!=digest(state.get('topic_source_segments') or [])):continue
        diagnostics['reasons']=list((assessment or {}).get('reasons') or diagnostics.get('reasons') or [])
        return dict(status='preview_held',render_error=held.get('error_type') or 'Recovery requires review',render_diagnostics=diagnostics,retry_requires_review=True)
    return None


def preview_items(request_id,state,*,db=None):
    """Read immutable results; never replace the candidate pool or decisions."""
    result=[]
    if state.get('preview_first_version') != 1:
        return result
    from contextlib import nullcontext
    with (nullcontext(db) if db is not None else evidence.database()) as db:
        intents=db.execute("SELECT record_id,payload FROM intelligence_records WHERE kind='operator_continuation_intent' ORDER BY updated_at DESC,record_id DESC").fetchall()
        from durable_jobs import _utc_now
        active_lanes=set()
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='durable_job_leases'").fetchone():
            active_lanes={lane for lane in LANES if db.execute(
                "SELECT 1 FROM durable_job_leases WHERE job_id=? AND action=? AND state='RUNNING' AND lease_until>?",
                (request_id,'preview-discovery:'+lane,_utc_now().isoformat())).fetchone()}
        for lane,(key,review_key) in LANES.items():
            for index,candidate in enumerate((state.get(key) or {}).get('segments') or []):
                identity=asset_id(request_id,lane,candidate,index)
                try:
                    item=preview_ticket(request_id,state,identity)
                except (RenderReviewRequired,ValueError):
                    result.append((identity,lane,{'status':'preview_held','render_error':'Pending revision review'},candidate))
                    continue
                prefix='preview:'+identity+':'+item['revision']
                saved=_get(db,prefix+':success','preview_success')
                held=_get(db,prefix+':hold','preview_hold')
                edit=(state.get('vertical_edits') or {}).get(identity) or {}
                if not saved and edit.get('status') in {'pending','running'}:
                    audit=_get(db,'vertical-edit:'+str(edit.get('id')),'vertical_edit')
                    retained_clip=(audit or {}).get('verified_clip')
                    if retained_clip:saved={'clip':retained_clip}
                clip=saved['clip'] if saved else candidate
                review=(state.get(review_key) or {}).get(str(index)) or {}
                outcome=(audited_preview_outcome(db,request_id,state,item,candidate,intents,active=lane in active_lanes)
                         if not saved else None)
                if saved:
                    retained=_get(db,clip.get('media_receipt_id'),'retained_media')
                    expected=(retained or {}).get('expected') or {}
                    remote=(retained or {}).get('remote') or {}
                    if (expected.get('asset_id')!=identity or expected.get('specification_id')!=clip.get('boundary_specification_id')
                            or remote.get('clip_url')!=(clip.get('clip_url') or clip.get('segment_url'))):
                        review={**review,'status':'preview_held','render_error':'Verified media receipt unavailable; reconcile existing media without rerendering'}
                    else:
                        review={**review,'status':'rendered','clip_url':clip.get('clip_url') or clip.get('segment_url'),
                                'rendered_review_revisions':clip.get('rendered_review_revisions') or {}}
                elif outcome:
                    review={**review,**outcome}
                elif held:
                    review={**review,'status':'preview_held','render_error':held['category'],
                            'render_diagnostics':held.get('diagnostics') or {},'retry_requires_review':bool(held.get('retry_requires_review'))}
                else:
                    review={**review,'status':'preview_running' if lane in active_lanes else 'preview_pending'}
                result.append((identity,lane,review,clip))
    return result



def source_processing_status(db, request_id, state, mode):
    """Source dependency, not editorial/delivery completion. Never mutates a candidate."""
    result={'eligible':False,'reason':'processing_evidence_incomplete','deferred_assets':[]}
    if state.get('preview_first_version')!=1:
        return result
    if not (state.get('source_validation') or {}).get('source_sha256') or not state.get('topic_source_segments'):
        return result
    if any(v.get('choice')=='request_adjustment' for v in (state.get('website_clip_reviews') or {}).values()):
        return {**result,'reason':'owner_adjustment_pending'}
    tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if 'durable_job_leases' in tables and db.execute(
        "SELECT 1 FROM durable_job_leases WHERE job_id=? AND state='RUNNING' AND lease_until>?",
        (request_id,datetime.now(timezone.utc).isoformat())).fetchone():
        return {**result,'reason':'active_worker'}
    lanes={'both':('short','highlight'),'shorts':('short',),'topics':('highlight',)}.get(mode)
    if not lanes:return result
    finalized=any(state.get(k) for k in ('copy_review_completed_at','schedule_requested_at','schedule_master'))
    # The same existing finalization contract prevents further discovery. Older
    # finalized batches need exact media/recovery reconciliation below, not a
    # newly invented modern discovery checkpoint or renewed provider analysis.
    for lane in (() if finalized else lanes):
        cp=_get(db,'preview-discovery-checkpoint:'+request_id+':'+lane,'preview_discovery_checkpoint') or {}
        status=_get(db,'preview-discovery-status:'+request_id+':'+lane,'preview_discovery_status') or {}
        stop=cp.get('stop_reason')
        if cp.get('binding')!=preview_source_binding(state):
            return {**result,'reason':'checkpoint_binding_changed:'+lane}
        key,_=LANES[lane]
        count=int(cp.get('cursor') or 0)
        expected_pool=digest([{k:clip.get(k) for k in ('candidate_id','start','end','transcript','boundary_specification_id')}
            for clip in ((state.get(key) or {}).get('segments') or [])[:count]])
        if cp.get('pool_revision')!=expected_pool:
            return {**result,'reason':'candidate_revision_changed:'+lane}
        if stop not in {'output_ceiling','selector_empty','no_novel_candidates'}:
            return {**result,'reason':'discovery_incomplete:'+lane}
        if stop!='output_ceiling' and ('full-source' not in (cp.get('coverage') or []) or
            len(set(cp.get('coverage') or [])-{'full-source'}) < int(status.get('source_scope_count') or 1)):
            return {**result,'reason':'coverage_incomplete:'+lane}
        key,_=LANES[lane]
        if int(cp.get('cursor') or 0)<len((state.get(key) or {}).get('segments') or []):
            return {**result,'reason':'candidate_reconciliation_incomplete:'+lane}
    items=preview_items(request_id,state,db=db)
    if not items:return {**result,'eligible':True,'reason':'discovery_complete_no_media'}
    for asset,lane,review,clip in items:
        if lane not in lanes:continue
        if _successful(clip,review):continue  # Includes exact immutable retention binding in preview_items.
        if review.get('status')!='preview_held':
            return {**result,'reason':'candidate_work_pending:'+asset}
        # A bounded hold requiring new authorization is deferred technical work,
        # never an owner rejection. Its evidence and retained source remain durable.
        item=preview_ticket(request_id,state,asset)
        prefix='preview:'+asset+':'+item['revision']
        hold=_get(db,prefix+':hold','preview_hold')
        if not ((hold or {}).get('retry_requires_review') or review.get('retry_requires_review')):
            return {**result,'reason':'recovery_obligation:'+asset}
        if review.get('render_diagnostics',{}).get('category')=='RECOVERY_BUDGET_PAUSED':
            return {**result,'reason':'recovery_checkpoint_pending:'+asset}
        result['deferred_assets'].append(asset)
    return {**result,'eligible':True,'reason':'source_processing_complete'}


def editorial_peers(request_id,state,lane,exclude=None):
    """Actual same-format retained passages, not proposed timestamps or approvals.

    Cross-format companions are deliberately not classified as duplicates.
    No similarity threshold or replacement editorial rubric is introduced.
    """
    return [dict(asset_id=asset,start=clip['start'],end=clip['end'],
                 transcript=clip.get('transcript'),reason=clip.get('reason'),title=clip.get('title'))
            for asset,kind,review,clip in preview_items(request_id,state)
            if kind==lane and asset!=exclude and review.get('status')=='rendered']


def generate_preview(request_id,lane,index,source):
    """One bounded existing-renderer operation; no selection or scheduling."""
    from pathlib import Path
    import main
    from audio_master_handoff import DATA_DIR
    from boundary_specification import prepare_for_render, consume
    from clip_completion import render_complete_clip
    with evidence.database() as db:
        _,state=_state(db,request_id)
    key,_=LANES[lane];candidate=deepcopy(state[key]['segments'][index])
    identity=asset_id(request_id,lane,candidate,index);item=preview_ticket(request_id,state,identity)
    prefix='preview:'+identity+':'+item['revision'];aspect='9:16' if lane=='short' else '16:9'
    with evidence.database() as db:
        done=_get(db,prefix+':success','preview_success')
        if done:
            return done['clip']  # no provider, FFmpeg or upload repeated after restart
        if sum(other_id!=identity and kind==lane and review.get('status')=='rendered' for other_id,kind,review,_ in preview_items(request_id,state))>=MAX_PREVIEW_CANDIDATES:
            raise RenderReviewRequired('Qualified preview output limit reached; historical records are preserved')
        held=_get(db,prefix+':hold','preview_hold')
        exported=_get(db,prefix+':export','preview_export')
        if held and not (exported and held['category'] in {'Timeout','ReadTimeout','ConnectTimeout',
                'ConnectionError','TimeoutError','OSError','OperationalError','HttpError'}):
            failure=RenderReviewRequired('Preview is held; an explicit corrected revision is required')
            failure.diagnostics=deepcopy(held.get('diagnostics') or {})
            raise failure
        preview_authority(db,request_id,admission=True)
    if item['approval_revisions']:
        candidate,_=__import__('clip_review_state').prepare_segment(request_id,identity,candidate)
    try:
        if state.get('sentence_first_version')==1 and not candidate.get('boundary_specification_id'):
            from boundary_specification import construct_preview_candidate
            candidate=construct_preview_candidate(request_id,lane,index,source)
            with evidence.database() as db:
                _,state=_state(db,request_id)
            item=preview_ticket(request_id,state,identity)
            prefix='preview:'+identity+':'+item['revision']
        prepared=(candidate if candidate.get('boundary_specification_id') else
            prepare_for_render(request_id,identity,candidate,source,state,aspect,item['approval_revisions'],purpose='preview'))
        if not item['approval_revisions'] and any(kind==lane and identity!=other_id and review.get('status')=='rendered'
               and prepared['start']<other['end'] and prepared['end']>other['start']
               for other_id,kind,review,other in preview_items(request_id,state)):
            raise RenderReviewRequired('Validated preview overlaps existing qualified media; preserve it and discover another passage')
        consume(source,prepared,aspect)
    except (PreviewStopped,PreviewConflict):
        raise  # Pause/fencing is not an editorial or technical candidate hold.
    except Exception as exc:
        with evidence.database() as db:
            preview_authority(db,request_id)
            _,current=_state(db,request_id)
            item=preview_ticket(request_id,current,identity)
            prefix='preview:'+identity+':'+item['revision']
            _put(db,'preview_hold',prefix+':hold',dict(ticket=item,category=type(exc).__name__,
                diagnostics=getattr(exc,'diagnostics',{}),retry_requires_review=True))
        raise
    output=Path(DATA_DIR)/'sources'/('telegram-'+request_id)/'previews'/(digest(item)+'.mp4')
    output.parent.mkdir(parents=True,exist_ok=True)
    with evidence.database() as db:
        db.execute('BEGIN IMMEDIATE')
        preview_authority(db,request_id)
        exported=_get(db,prefix+':export','preview_export')
        intent=_get(db,prefix+':intent','preview_intent')
        if not exported:
            if intent:
                raise RenderReviewRequired('Prior preview render is running or uncertain; reconcile before retry')
            _put(db,'preview_intent',prefix+':intent',item)
    try:
        if exported:
            if not output.is_file() or hashlib.sha256(output.read_bytes()).hexdigest()!=exported['sha256']:
                raise RenderReviewRequired('Verified local export unavailable; reconcile retained media before rendering again')
            rendered=exported['clip']
        else:
            from functools import partial
            renderer=(partial(main.create_clip_file,framing_mode=prepared.get('framing_mode'))
                      if lane=='short' else main.create_topic_segment_file)
            if lane=='short' and not prepared.get('words'):
                prepared['caption_units']=[u for u in state.get('topic_source_segments') or [] if u['end']>prepared['start'] and u['start']<prepared['end']]
            rendered=render_complete_clip(source,prepared,output,renderer,aspect)
            with evidence.database() as db:
                preview_authority(db,request_id)
                _put(db,'preview_export',prefix+':export',dict(clip=rendered,
                    sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
        with evidence.database() as db:preview_authority(db,request_id)
        retained=main.upload_clip_to_drive(output,digest(item)+'.mp4',
            vid_title=state.get('vid_title'),verified_clip=rendered)
        url=retained['clip_url']
        rendered={**rendered,'clip_url':url,'segment_url':url,'folder_id':retained['folder_id'],
                  'media_receipt_id':retained['media_receipt_id'], 'rendered_review_revisions':item['approval_revisions']}
        with evidence.database() as db:
            preview_authority(db,request_id)
            _,current=_state(db,request_id)
            if preview_ticket(request_id,current,identity)!=item:
                raise RenderReviewRequired('Candidate changed during preview; retained media requires reconciliation')
            _put(db,'preview_success',prefix+':success',dict(ticket=item,clip=rendered))
        try:
            __import__('telegram_intake')._release_retained_preview_export(request_id,item,rendered,output)
        except Exception:
            __import__('logging').getLogger(__name__).warning('Retained preview export cleanup deferred asset=%s',identity)
        if lane=='short' and (rendered.get('framing_plan') or {}).get('render_engine')=='autoclip-original-45eea05':
            try:__import__('vertical_covers').queue(request_id,identity)
            except Exception:__import__('logging').getLogger(__name__).exception('Verified preview preserved; title cover preparation pending asset=%s',identity)
        return rendered
    except (PreviewStopped,PreviewConflict):
        raise
    except Exception as exc:
        with evidence.database() as db:
            preview_authority(db,request_id)
            if not _get(db,prefix+':hold','preview_hold'):
                _put(db,'preview_hold',prefix+':hold',dict(ticket=item,category=type(exc).__name__,
                    diagnostics=getattr(exc,'diagnostics',{}),retry_requires_review=True))
        raise


MAX_PREVIEW_CANDIDATES = 20  # Existing public name; ceiling counts qualified outputs, not assessed proposals.
TECHNICAL_PROPOSAL_FAILURES = frozenset({'SEMANTIC_RESPONSE_INVALID','SEMANTIC_REFERENCE_INVALID',
    'SEMANTIC_EVIDENCE_REFERENCE_INVALID','EDITORIAL_EVIDENCE_MISSING','EDITORIAL_EVIDENCE_INVALID'})


def _same_passage(a,b,x,y):
    return (all(isinstance(v,(int,float)) for v in (a,b,x,y)) and b>a and y>x and
            max(0,min(b,y)-max(a,x))/min(b-a,y-x)>=.8)


def preview_cached_analysis(request_id,key,analyze):
    """Opt in only normal leased processing; historical/operator work stays bounded."""
    lease=_PREVIEW_LEASE.get() or {}
    if lease.get('request_id')!=request_id or not lease.get('automatic_provider_recovery'):
        return evidence.cached_analysis(key,analyze)
    def admit():
        with evidence.database() as db:preview_authority(db,request_id,admission=True)
    with evidence.database() as db:
        _,state=_state(db,request_id)
    if (state.get('analysis_recovery') or {}).get('mode')=='owner_bounded':
        return evidence.cached_analysis(key,analyze)
    return evidence.cached_analysis(key,analyze,transient_attempts=3,admission=admit)


def selector_score_recovery(db,request_id,lane,saved,*,apply=False):
    """One evidenced legacy null-score repair, not a generic failure retry.

    The retained response must demonstrate the old sorter's float(None) failure.
    Reuse it locally, retaining the failed analysis and checkpoint in the ledger.
    """
    diagnostic=(saved.get('reconciliation') or {}).get('diagnostics') or {}
    key=diagnostic.get('analysis_id')
    if saved.get('stop_reason')!='discovery_failure' or diagnostic.get('error_type')!='TypeError' or not key or lane!='highlight':return False
    response=_get(db,key+':response','selector_response')
    if not response or any(response.get(k)!=v for k,v in dict(request_id=request_id,lane=lane,pass_number=saved.get('discovery_pass',0)+1).items()):return False
    suggestions=response.get('suggestions')
    if not isinstance(suggestions,list) or not suggestions or not all(isinstance(c,dict) for c in suggestions):return False
    if not any(c.get('score') is None for c in suggestions):return False
    row=db.execute('SELECT * FROM source_analyses WHERE analysis_id=?',(key,)).fetchone()
    audit='selector-score-recovery:'+key
    if not row or row['status']!='FAILED' or row['error']!='TypeError' or _get(db,audit,'selector_score_recovery'):return False
    if not apply:return True
    preview_authority(db,request_id)
    evidence.record('selector_score_recovery',audit,dict(request_id=request_id,lane=lane,
        analysis_id=key,correction='optional-score-contract-v2',prior_analysis=dict(row),prior_checkpoint=saved),db=db)
    db.execute("UPDATE source_analyses SET status='PENDING',lease_until=0 WHERE analysis_id=? AND status='FAILED'",(key,))
    evidence.record('preview_discovery_checkpoint','preview-discovery-checkpoint:'+request_id+':'+lane,
        {**saved,'stop_reason':'running','reconciliation':None},db=db)
    return True



def selector_contract_recovery(db,request_id,lane,saved,*,apply=False):
    """One versioned migration of the retired highlight schema-error wrapper.

    Only the retained old wrapper location is eligible, not arbitrary RuntimeError,
    HTTP/configuration errors, semantic rejection or finalized/owner-bounded work.
    The old raw response was not retained: record that limitation, never invent it.
    """
    if apply and not db.in_transaction:db.execute('BEGIN IMMEDIATE')
    diagnostic=(saved.get('reconciliation') or {}).get('diagnostics') or {}
    key=diagnostic.get('analysis_id')
    if lane!='highlight' or saved.get('stop_reason')!='discovery_failure' or diagnostic.get('error_type')!='RuntimeError' or not key:return False
    _,state=_state(db,request_id)
    if (state.get('analysis_recovery') or {}).get('mode')=='owner_bounded' or any(state.get(k) for k in ('copy_review_completed_at','schedule_requested_at','schedule_master')):return False
    if saved.get('binding')!=preview_source_binding(state):return False
    row=db.execute('SELECT * FROM source_analyses WHERE analysis_id=?',(key,)).fetchone()
    audit='selector-contract-recovery-v3:'+key
    if not row or row['status']!='FAILED' or row['error']!='RuntimeError' or _get(db,audit,'selector_contract_recovery'):return False
    prior=json.loads(row['result'] or '{}');frames=(prior.get('application_failure') or {}).get('frames') or []
    # Migration fingerprint of deployed d7d5cd3's exact generic schema wrapper,
    # verified against its source and retained production trace (not a source ID).
    if not frames or frames[-1]!={'file':'telegram_intake.py','function':'_topic_break_suggestions','line':2592}:return False
    if not apply:return True
    preview_authority(db,request_id,admission=True)
    evidence.record('selector_contract_recovery',audit,dict(request_id=request_id,lane=lane,
        analysis_id=key,correction=__import__('selection_specs').SELECTOR_CONTRACT,
        prior_analysis=dict(row),prior_checkpoint=saved,prior_response_available=False,
        recovery='one_corrected_checkpoint_operation'),db=db)
    db.execute("UPDATE source_analyses SET status='PENDING',lease_until=0 WHERE analysis_id=? AND status='FAILED'",(key,))
    evidence.record('preview_discovery_checkpoint','preview-discovery-checkpoint:'+request_id+':'+lane,
        {**saved,'stop_reason':'running','reconciliation':None},db=db)
    return True

def resume_preview_discovery(request_id,state):
    """Existing watchdog/executor resumes only checkpoints created by this recipe.

    Historical holds and owner-bounded recoveries remain explicit operations.
    Cumulative pass/assessment limits survive every subsequent worker run.
    """
    from pathlib import Path
    import telegram_intake as tg
    if state.get('preview_first_version')!=1 or any(state.get(k) for k in
            ('copy_review_completed_at','schedule_requested_at','schedule_master')):
        return 0
    if (state.get('analysis_recovery') or {}).get('mode')=='owner_bounded':
        return 0
    source=Path(state.get('video_path') or '')
    if not source.is_file():
        return 0  # No acquisition fallback from a discovery continuation.
    ready=[]
    with evidence.database() as db:
        from durable_jobs import ensure_schema,_utc_now
        ensure_schema(db)
        for lane in LANES:
            saved=_get(db,'preview-discovery-checkpoint:'+request_id+':'+lane,'preview_discovery_checkpoint')
            active=db.execute("SELECT 1 FROM durable_job_leases WHERE job_id=? AND action=? AND state='RUNNING' AND lease_until>?",
                (request_id,'preview-discovery:'+lane,_utc_now().isoformat())).fetchone()
            if saved and not active and (saved.get('stop_reason') in {'running','discovery_time_budget'} or
                    selector_score_recovery(db,request_id,lane,saved) or selector_contract_recovery(db,request_id,lane,saved)):
                ready.append(lane)
    for lane in ready:
        tg.RENDER_EXECUTOR.submit(preview_lane,request_id,lane,source)
    return len(ready)


def preview_lane(request_id,lane,source):
    """Reuse the existing SQLite lease to serialize continuation of each lane."""
    from audio_master_handoff import DB_PATH
    from durable_jobs import claim,finish
    action='preview-discovery:'+lane
    owner=__import__('uuid').uuid4().hex
    if not claim(DB_PATH,request_id,action,lease_seconds=7200,owner=owner):
        return []  # Another invocation owns this lane; never duplicate its work.
    token=_PREVIEW_LEASE.set(dict(request_id=request_id,action=action,owner=owner,automatic_provider_recovery=True))
    try:
        return _preview_lane(request_id,lane,source)
    except PreviewConflict as exc:
        with evidence.database() as db:
            preview_fence(db,request_id)
            key='preview-discovery-checkpoint:'+request_id+':'+lane
            prior=_get(db,key,'preview_discovery_checkpoint') or {}
            evidence.record('preview_discovery_checkpoint',key,{**prior,'stop_reason':'reconciliation_required',
                'reconciliation':{'reason':str(exc),'diagnostics':exc.diagnostics}},db=db)
        raise
    finally:
        _PREVIEW_LEASE.reset(token)
        finish(DB_PATH,request_id,action,owner=owner)
        try:
            with evidence.database() as db:
                row,state=_state(db,request_id)
                eligible=source_processing_status(db,request_id,state,row['mode'])['eligible']
            if eligible:__import__('telegram_intake')._purge_expired_local_artifacts(paths={__import__('pathlib').Path(source)})
        except Exception:
            __import__('logging').getLogger(__name__).warning('Source cleanup deferred request_id=%s',request_id)


def _preview_lane(request_id,lane,source):
    """Fill qualified output capacity with saved selectors; assessment has its own budget."""
    import os,time,math
    from intelligence_workflow import replacement_candidates,discovery_scopes
    key,_=LANES[lane]
    budget_end=time.monotonic()+min(1800,max(60,int(os.getenv('RIPPED_DISCOVERY_PASS_SECONDS','900'))))
    if _PREVIEW_LEASE.get() is None:
        raise PreviewStopped('lease_required')
    _PREVIEW_LEASE.get()['deadline']=budget_end
    attempt_limit=min(1000,max(1,int(os.getenv('RIPPED_DISCOVERY_MAX_ATTEMPTS','200'))))
    checkpoint_key='preview-discovery-checkpoint:'+request_id+':'+lane
    with evidence.database() as db:
        preview_fence(db,request_id)
        _,initial=_state(db,request_id)
        saved=_get(db,checkpoint_key,'preview_discovery_checkpoint') or {}
        previous_status=_get(db,'preview-discovery-status:'+request_id+':'+lane,'preview_discovery_status') or {}
    if not saved and previous_status.get('stop_reason')=='discovery_time_budget':
        # Older releases retained the completed pass/coverage without a cursor.
        # Reconcile media/hold receipts once, then continue the next saved scope.
        saved=dict(discovery_pass=previous_status.get('discovery_calls',0),
                   coverage=previous_status.get('covered_scopes') or [])
    binding=preview_source_binding(initial)
    _PREVIEW_LEASE.get()['source_binding']=binding
    def conflict(message,**details):
        raise PreviewConflict(message,expected_fingerprint=saved.get('binding'),
            observed_fingerprint=binding,**details)
    if saved.get('binding') and saved['binding']!=binding:
        conflict('Discovery source/transcript changed; checkpoint requires reconciliation')
    outcomes=list(saved.get('outcomes') or []);attempted=list(saved.get('attempted') or [])
    seen=[tuple(interval) for interval in saved.get('seen') or []]
    cursor=saved.get('cursor',0);discovery_pass=saved.get('discovery_pass',0);scopes=None
    initial_progress=(cursor,discovery_pass)
    budget_stalls=saved.get('budget_stalls',0)
    coverage=list(saved.get('coverage') or []);stop_reason=''
    contract_hold=saved.get('candidate_contract_hold') or (initial.get(key) or {}).get('candidate_errors') or []
    def pool_revision(state,count):
        return digest([{k:clip.get(k) for k in ('candidate_id','start','end','transcript','boundary_specification_id')}
            for clip in ((state.get(key) or {}).get('segments') or [])[:count]])
    if saved.get('pool_revision') and saved['pool_revision']!=pool_revision(initial,cursor):
        conflict('Assessed candidate media changed; reconcile the discovery checkpoint',
            expected_pool_revision=saved['pool_revision'],observed_pool_revision=pool_revision(initial,cursor))
    terminal=saved.get('stop_reason')
    if terminal=='discovery_failure':
        with evidence.database() as db:
            db.execute('BEGIN IMMEDIATE')
            if (selector_score_recovery(db,request_id,lane,saved,apply=True) or
                selector_contract_recovery(db,request_id,lane,saved,apply=True)):
                terminal='running';saved={**saved,'stop_reason':'running','reconciliation':None}
    if terminal and terminal not in {'discovery_time_budget','running'}:
        return outcomes
    reconciliation=saved.get('reconciliation')
    def checkpoint(reason='running'):
        with evidence.database() as db:
            preview_fence(db,request_id)
            _,latest=_state(db,request_id)
            if reason!='reconciliation_required' and preview_source_binding(latest)!=binding:
                raise PreviewConflict('Discovery source/transcript changed; checkpoint requires reconciliation',
                    expected_fingerprint=binding,observed_fingerprint=preview_source_binding(latest))
            evidence.record('preview_discovery_checkpoint',checkpoint_key,
              dict(binding=binding,cursor=cursor,discovery_pass=discovery_pass,
                 outcomes=outcomes,attempted=attempted,seen=seen,coverage=coverage,stop_reason=reason,
                 budget_stalls=budget_stalls,reconciliation=reconciliation,candidate_contract_hold=contract_hold,pool_revision=pool_revision(latest,cursor)),db=db)
    while not stop_reason:
        with evidence.database() as db:
            _,state=_state(db,request_id)
        if any(state.get(k) for k in ('copy_review_completed_at','schedule_master','schedule_requested_at')):
            stop_reason='batch_finalized';break
        pool=(state.get(key) or {}).get('segments') or []
        for index in range(cursor,len(pool)):
            try:
                with evidence.database() as db:preview_authority(db,request_id,admission=True)
            except PreviewStopped as exc:
                if exc.reason=='lease_lost':raise
                stop_reason=exc.reason;break
            except PreviewConflict:
                raise
            if outcomes.count('verified')>=MAX_PREVIEW_CANDIDATES:
                stop_reason='output_ceiling';break
            if len(outcomes)>=attempt_limit:
                stop_reason='candidate_budget';break
            proposal=pool[index]
            try:
                generate_preview(request_id,lane,index,source);outcomes.append('verified')
                reason='verified'
            except PreviewConflict:
                raise
            except PreviewStopped as exc:
                if exc.reason=='lease_lost':raise
                stop_reason=exc.reason;break
            except Exception as exc:
                outcomes.append('held');reason=(getattr(exc,'diagnostics',{}) or {}).get('category') or type(exc).__name__
                status=getattr(getattr(exc,'response',None),'status_code',None)
                if status in {401,403} or getattr(exc,'errno',None) in {2,13,28} or reason.startswith('SOURCE_'):
                    stop_reason='shared_essential_failure'
            attempted.append(dict(start=proposal.get('start'),end=proposal.get('end'),reason=reason))
            seen=[(item.get('start'),item.get('end')) for item in attempted
                  if item.get('reason') not in TECHNICAL_PROPOSAL_FAILURES]
            cursor=index+1
            checkpoint()
            if stop_reason:break
        if stop_reason:break
        if contract_hold:
            stop_reason='candidate_contract_hold';break
        if outcomes.count('verified')>=MAX_PREVIEW_CANDIDATES:
            stop_reason='output_ceiling';break
        if state.get('sentence_first_version')!=1:
            stop_reason='legacy_lane';break
        if len(outcomes)>=attempt_limit:
            stop_reason='candidate_budget';break
        if time.monotonic()>budget_end:
            stop_reason='discovery_time_budget';break
        if any(state.get(k) for k in ('copy_review_completed_at','schedule_master','schedule_requested_at')):
            stop_reason='batch_finalized';break
        try:
            if scopes is None:scopes=discovery_scopes(state)
            # Finite source coverage plus bounded full-source searches. This is
            # an operational budget, never evidence that source content ran out.
            if discovery_pass>=len(scopes)+MAX_PREVIEW_CANDIDATES:
                stop_reason='discovery_call_budget';break
            # Advance only after the cached analysis and append commit. A crash
            # reuses the same immutable analysis key, never skips a topic batch.
            next_pass=discovery_pass+1
            state['discovery_operation_id']=request_id
            with evidence.database() as db:preview_authority(db,request_id,admission=True)
            checkpoint()
            discovered=replacement_candidates(state,state['topic_source_segments'],source,lane,attempted,next_pass)
        except PreviewStopped as exc:
            if exc.reason=='lease_lost':raise
            stop_reason=exc.reason;break
        except PreviewConflict as exc:
            reconciliation={'reason':str(exc),'diagnostics':exc.diagnostics}
            stop_reason='reconciliation_required';break
        except Exception as exc:
            reconciliation={'reason':'Selector operation failed; inspect retained evidence before retry',
                'diagnostics':{'error_type':type(exc).__name__,'analysis_id':getattr(exc,'analysis_id',None),
                    **(getattr(exc,'diagnostics',{}) or {}),
                    'operational_failure':getattr(exc,'operational_failure',None),
                    'lane':lane,'pass_number':discovery_pass+1,'retry_requires_review':True}}
            with evidence.database() as db:
                _put(db,'preview_discovery_hold','preview-discovery-v2:'+request_id+':'+lane+':'+str(discovery_pass),
                     dict(category=type(exc).__name__,diagnostics=reconciliation['diagnostics']))
            stop_reason='discovery_failure';break
        scope=scopes[next_pass-1] if next_pass<=len(scopes) else {'id':'full-source'}
        additions=[];existing_ids={c.get('candidate_id') for c in pool}
        qualified=[(clip['start'],clip['end']) for _,kind,review,clip in preview_items(request_id,state)
                   if kind==lane and review.get('status')=='rendered']
        for clip in discovered.get('segments') or []:
            if len(pool)+len(additions)>=attempt_limit:break
            if clip.get('candidate_id') and clip['candidate_id'] in existing_ids:continue
            try:
                a,b=float(clip['start']),float(clip['end'])
                if not math.isfinite(a+b) or b<=a:raise ValueError()
            except (ValueError,TypeError,KeyError):continue
            if any(a<y and b>x for x,y in qualified):continue
            if any(_same_passage(a,b,x,y) for x,y in seen):continue
            # At most one independently validated corrected proposal for a
            # malformed technical response. Never retry cached held assets or
            # reinterpret genuine editorial rejection as a technical failure.
            if sum(_same_passage(a,b,t.get('start'),t.get('end')) for t in attempted
                   if t.get('reason') in TECHNICAL_PROPOSAL_FAILURES)>=2:continue
            seen.append((a,b));existing_ids.add(clip.get('candidate_id'));additions.append(clip)
        partial=discovered.get('candidate_errors') or []
        if not additions and partial:
            contract_hold=partial;stop_reason='candidate_contract_hold';break
        if not additions:
            discovery_pass=next_pass
            coverage.extend(member['id'] for member in scope.get('members',[scope]) if member['id'] not in coverage)
            checkpoint()
            if discovery_pass>len(scopes):
                stop_reason='selector_empty' if not discovered.get('segments') else 'no_novel_candidates'
            continue  # an empty topic must not skip later topics or cross-topic search
        with evidence.database() as db:
            db.execute('BEGIN IMMEDIATE')
            preview_fence(db,request_id)
            _,latest=_state(db,request_id)
            if any(latest.get(k) for k in ('copy_review_completed_at','schedule_master','schedule_requested_at')):
                stop_reason='batch_finalized';break
            preview_authority(db,request_id)
            # Append only: stable positions/identities and all historical evidence survive.
            for clip in additions:
                clip['candidate_number']=1+max((c.get('candidate_number',i+1) for i,c in enumerate(latest[key]['segments'])),default=0)
                latest[key]['segments'].append(clip)
            _put(db,'preview_discovery_append','preview-discovery-append-v2:'+request_id+':'+lane+':'+str(next_pass)+':'+digest([c['candidate_id'] for c in additions]),
                 dict(candidate_ids=[c['candidate_id'] for c in additions],attempted=attempted))
            db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(latest),request_id))
        discovery_pass=next_pass
        if partial:
            contract_hold=partial
        else:
            coverage.extend(member['id'] for member in scope.get('members',[scope]) if member['id'] not in coverage)
        checkpoint()
    if stop_reason=='discovery_time_budget':
        budget_stalls=budget_stalls+1 if (cursor,discovery_pass)==initial_progress else 0
        if budget_stalls>=3:
            stop_reason='reconciliation_required'
            reconciliation={'reason':'Repeated execution budgets expired without checkpoint progress',
                'diagnostics':{'category':'BUDGET_NO_PROGRESS','consecutive_windows':budget_stalls}}
    checkpoint(stop_reason)
    with evidence.database() as db:
      preview_fence(db,request_id)
      evidence.record('preview_discovery_status','preview-discovery-status:'+request_id+':'+lane,
        dict(request_id=request_id,lane=lane,stop_reason=stop_reason,content_exhausted=False,
             assessed=len(outcomes),qualified=outcomes.count('verified'),output_ceiling=MAX_PREVIEW_CANDIDATES,
             candidate_budget=attempt_limit,discovery_calls=discovery_pass,covered_scopes=coverage,
             source_scope_count=(sum(len(scope.get('members',[scope])) for scope in scopes)
                 if scopes is not None else previous_status.get('source_scope_count',0))),db=db)
    __import__('review_navigation').notify_safely(request_id,'final','previews-'+lane)
    return outcomes


def start_preview_pipeline(request_id,source):
    """Discovery hook for new requests only, on the existing bounded executor."""
    import telegram_intake as tg
    with evidence.database() as db:
        db.execute('BEGIN IMMEDIATE')
        row,state=_state(db,request_id)
        key='preview-dispatch:'+request_id
        if _get(db,key,'preview_dispatch'):
            return {}  # Owner decisions after dispatch never cause another worker.
        if str(state.get('show_id') or '').upper() not in {'TCB','TDOG'} or any(state.get(k) for k in
                ('candidate_reviews','topic_reviews','website_clip_reviews','schedule_master','schedule_requested_at')):
            raise RenderReviewRequired('Existing owner decisions cannot be migrated to preview-first automatically')
        mode=row['mode']
        state['preview_first_version']=1
        state['sentence_first_version']=1
        _put(db,'preview_dispatch',key,dict(request_id=request_id,source_sha256=state.get('source_validation',{}).get('source_sha256')))
        db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',
                   (json.dumps(state),request_id))
    def highlights():
        try:
            result=__import__('intelligence_workflow').prepared_highlights(state,state['topic_source_segments'],source)
            with evidence.database() as db:
                db.execute('BEGIN IMMEDIATE')
                _,latest=_state(db,request_id)
                if latest.get('topic_result') and latest['topic_result']!=result:
                    raise RenderReviewRequired('Persisted highlight candidates changed; review required')
                latest['topic_result']=result
                db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(latest),request_id))
            return preview_lane(request_id,'highlight',source)
        except Exception as exc:
            with evidence.database() as db:
                _put(db,'preview_format_hold','preview-format:'+request_id+':highlight',
                     dict(category=type(exc).__name__,diagnostics=getattr(exc,'diagnostics',{})))
            __import__('review_navigation').notify_safely(request_id,'final','highlight-preview-held')
            return ['held']
    results={}
    if mode in {'both','shorts'}:
        results['9:16']=tg.RENDER_EXECUTOR.submit(preview_lane,request_id,'short',source)
    if mode in {'both','topics'}:
        results['16:9']=tg.RENDER_EXECUTOR.submit(highlights)
    __import__('review_navigation').notify_safely(request_id,'final','previews-preparing')
    return results


def guarded_render(lane):
    def decorate(function):
        @wraps(function)
        def render(request_id, index, chat_id, *, render_ticket=None):
            from audio_master_handoff import DB_PATH
            from durable_jobs import claim, finish, ensure_schema
            item, reason = prepare_queue(request_id, lane, index)
            if item is None:
                return {'status': reason}
            if render_ticket and any(item[k] != render_ticket[k] for k in ('asset_id', 'candidate_id', 'revision')):
                return {'status': 'held_revision_changed'}
            action = item['action']
            with evidence.database() as db:
                ensure_schema(db)
                lease = db.execute('SELECT state FROM durable_job_leases WHERE job_id=? AND action=?', (request_id, action)).fetchone()
                if lease and lease['state'] == 'RUNNING':
                    return {'status': 'running_or_uncertain_requires_verification'}
            if not claim(DB_PATH, request_id, action, lease_seconds=3600):
                return {'status': 'already_claimed'}
            with evidence.database() as db:
                attempt = db.execute('SELECT attempt_count FROM durable_job_leases WHERE job_id=? AND action=?', (request_id, action)).fetchone()[0]
                attempt_id = action + ':' + str(attempt)
                _put(db, 'render_attempt', attempt_id + ':started', dict(ticket=item, attempt=attempt))
            context = _CURRENT.set(item)
            outcome = 'HELD_VERIFICATION'
            try:
                result = function(request_id, index, chat_id)
                with evidence.database() as db:
                    _, state = _state(db, request_id)
                    position = current_index(state, lane, index)
                    key, reviews = LANES[lane]
                    clip, review = state[key]['segments'][position], state[reviews][str(position)]
                    outcome = 'SUCCEEDED' if _successful(clip, review) else failure_kind(review)
                    payload = dict(ticket=item, attempt=attempt, outcome=outcome,
                                   clip=deepcopy(clip), review=deepcopy(review))
                    _put(db, 'render_attempt', attempt_id + ':finished', payload)
                    if outcome == 'SUCCEEDED':
                        _put(db, 'render_success', action + ':success', dict(ticket=item, clip=deepcopy(clip), review=deepcopy(review)))
                    elif outcome != 'FAILED_TRANSIENT_SOURCE_ACCESS':
                        _put(db, 'render_hold', action + ':hold', payload)
                return result
            except Exception as exc:
                with evidence.database() as db:
                    payload = dict(ticket=item, attempt=attempt, outcome='HELD_VERIFICATION', error_type=type(exc).__name__)
                    _put(db, 'render_attempt', attempt_id + ':exception', payload)
                    if not _get(db, action + ':hold', 'render_hold'):
                        _put(db, 'render_hold', action + ':hold', payload)
                raise
            finally:
                _CURRENT.reset(context)
                finish(DB_PATH, request_id, action, '' if outcome == 'SUCCEEDED' else outcome,
                       complete=outcome == 'SUCCEEDED')
        return render
    return decorate


def legacy_selection_receipt(request_id, ordered_evidence):
    """Prepare, but do not apply, an explicitly reviewed legacy recovery manifest.

    Each ordered asset needs its exact request-scoped approval/attempt record and
    a matching immutable PASSED candidate cache. Source-wide Sheets never qualify.
    Ambiguous or incomplete evidence stops reconstruction rather than guessing.
    """
    if not ordered_evidence:
        raise RenderReviewRequired('An explicit ordered selection manifest is required')
    with evidence.database() as db:
        _, state = _state(db, request_id)
        if not (state.get('source_validation') or {}).get('source_sha256'):
            raise RenderReviewRequired('Verified source fingerprint is required')
        rebuilt = deepcopy(state)
        rebuilt.pop('recovered_approvals_from_sheet', None)
        for key, reviews in LANES.values():
            rebuilt[key] = {**(state.get(key) or {}), 'segments': []}
            rebuilt[reviews] = {}
        seen = set()
        for entry in ordered_evidence:
            identity = entry['asset_id']
            if identity in seen:
                raise RenderReviewRequired('Duplicate asset in selection manifest')
            seen.add(identity)
            feedback = _get(db, entry['feedback_id'], 'feedback')
            if not feedback or feedback.get('request_id') != request_id or feedback.get('asset_id') != identity:
                raise RenderReviewRequired('Approval evidence belongs to a different request or asset')
            if feedback.get('source_video_id') != (state.get('parsed') or {}).get('video_id'):
                raise RenderReviewRequired('Approval source differs')
            review = feedback.get('review') or {}
            if review.get('status') not in {'rendered', 'render_failed'} or not review.get('user_id') or not review.get('reviewed_at'):
                raise RenderReviewRequired('Original owner selection receipt is incomplete')
            row = db.execute('SELECT status,result FROM source_analyses WHERE analysis_id=?', (entry['analysis_id'],)).fetchone()
            if not row or row['status'] != 'PASSED':
                raise RenderReviewRequired('Verified candidate cache is required')
            candidates = (json.loads(row['result']) or {}).get('segments') or []
            matches = [c for c in candidates if c.get('candidate_id') == feedback.get('candidate_id')]
            if len(matches) != 1 or {k:matches[0].get(k) for k in ('start','end')} != feedback.get('bounds'):
                raise RenderReviewRequired('Candidate identity or approved bounds differ')
            lane = {'9:16':'short','16:9':'highlight'}.get(feedback.get('format'))
            if lane is None:
                raise RenderReviewRequired('Approval format is invalid')
            key, reviews = LANES[lane]
            clip = deepcopy(matches[0]); index = len(rebuilt[key]['segments'])
            if lane == 'short':
                # Display numbers are assigned after selector caching. Recover only
                # the number explicitly bound to this verified owner asset receipt.
                prefix = request_id + ':short:'
                number = identity.removeprefix(prefix)
                if not identity.startswith(prefix) or not number.isdecimal() or int(number) < 1 or str(int(number)) != number:
                    raise RenderReviewRequired('Approved asset identity is invalid')
                if clip.get('candidate_number') not in (None, int(number)):
                    raise RenderReviewRequired('Candidate number contradicts the original asset receipt')
                clip['candidate_number'] = int(number)
            if asset_id(request_id, lane, clip, index) != identity:
                raise RenderReviewRequired('Manifest order changes original asset identities')
            if review.get('status') == 'rendered':
                clip['completion_check'] = deepcopy(feedback.get('render'))
                clip['clip_url' if lane == 'short' else 'segment_url'] = feedback.get('media_url')
                if not _successful(clip, review):
                    raise RenderReviewRequired('Successful-media receipt is incomplete')
            rebuilt[key]['segments'].append(clip)
            rebuilt[reviews][str(index)] = deepcopy(review)
        db.execute('BEGIN IMMEDIATE')
        receipt = _snapshot(db, request_id, rebuilt)
        _put(db, 'selection_manifest', 'manifest:' + receipt,
             dict(request_id=request_id, ordered_evidence=ordered_evidence, receipt_id=receipt))
        return receipt


def restore_from_receipt(request_id, receipt_id, verify_media):
    """Explicit operator operation only. No inference from source-wide history.

    Requires an existing fingerprinted request-scoped selection receipt and an
    independently verified media callback. Never called by a retry or watchdog.
    """
    with evidence.database() as db:
        receipt = _get(db, receipt_id, 'selected_batch')
        _, current = _state(db, request_id)
    if not receipt or receipt.get('request_id') != request_id:
        raise RenderReviewRequired('Verified selection receipt for this request is required')
    if receipt.get('source_video_id') != (current.get('parsed') or {}).get('video_id'):
        raise RenderReviewRequired('Selection source identity differs')
    if receipt.get('source_sha256') != (current.get('source_validation') or {}).get('source_sha256'):
        raise RenderReviewRequired('Selection source fingerprint differs')
    if set(receipt.get('collections') or {}) != {key for pair in LANES.values() for key in pair}:
        raise RenderReviewRequired('Selection receipt must contain exactly the original selection collections')
    restored = {**deepcopy(current), **deepcopy(receipt['collections'])}
    from batch_progress import copy_frozen
    for lane, (key, reviews) in LANES.items():
        for index, clip in enumerate((restored.get(key) or {}).get('segments') or []):
            review = (restored.get(reviews) or {}).get(str(index)) or {}
            if review.get('status') not in SELECTED:
                continue
            item = ticket(request_id, restored, lane, index)
            if copy_frozen(current, item['asset_id']):
                raise RenderReviewRequired('Submitted selection is protected from restoration')
            with evidence.database() as db:
                success = _get(db, item['action'] + ':success', 'render_success')
            if success:
                clip, review = success['clip'], success['review']
            if _successful(clip, review):
                if not verify_media(item, clip, review):
                    raise RenderReviewRequired('Retained successful media needs independent verification')
                restored[key]['segments'][index] = deepcopy(clip)
                restored[reviews][str(index)] = deepcopy(review)
    with evidence.database() as db:
        db.execute('BEGIN IMMEDIATE')
        _, latest = _state(db, request_id)
        if digest(latest) != digest(current):
            raise RenderReviewRequired('Request changed during restoration verification')
        # Restore selection/media only; current copy, creators, schedules and receipts remain authoritative.
        for key in receipt['collections']:
            latest[key] = restored[key]
        latest['selection_restored_from_receipt'] = receipt_id
        _put(db, 'selection_restoration', 'restored:' + request_id + ':' + digest(receipt),
             dict(request_id=request_id, receipt_id=receipt_id, previous_collections={k:current.get(k) for k in receipt['collections']}))
        db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?', (json.dumps(latest), request_id))
    return latest
