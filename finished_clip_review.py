"""Finished-clip decisions in the existing request and intelligence ledger."""
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json

from audio_master_handoff import connect
from batch_progress import selected_assets, copy_frozen

REASONS = {
    'video_failure':'Video will not play', 'missing_audio':'Missing audio', 'bad_audio':'Poor audio',
    'unsuitable_framing':'Incorrect framing', 'incorrect_captions':'Incorrect burned-in captions',
    'inaccurate_transcript':'Inaccurate transcript', 'incomplete_thought':'Incomplete sentence or thought',
    'missing_context':'Missing context', 'poor_topic':'Poor content selection', 'weak_hook':'Weak hook',
    'unnecessary_length':'Unnecessary length', 'repetitive':'Repetitive content', 'other':'Other'}
TECHNICAL = {'video_failure':'playback','missing_audio':'audio','bad_audio':'audio',
             'unsuitable_framing':'framing','incorrect_captions':'caption','inaccurate_transcript':'transcript'}
EDIT_FIELDS = {'boundaries', 'topic_context', 'caption', 'framing', 'audio'}
PROOF = ('media_duration', 'video_stream', 'audio_stream', 'format_valid', 'export_edges')


def owner_decision_verified(decision):
    """An explicit owner-link attestation, never a render or inherited actor ID.

    Capability-link authentication is recorded honestly: it cannot independently
    establish a physical person's identity or distinguish malicious automation.
    """
    proof=decision.get('provenance') or {}
    return (decision.get('verification_status')=='owner_attested'
            and proof.get('source')=='owner_website'
            and proof.get('authentication')=='bearer_review_link'
            and bool(proof.get('session_sha256')))


def reconcile_disputed(request_id, expected, *, actor, reason):
    """Explicit authorized operator action only; no HTTP route or auto-repair.

    Exact decision hashes fence the transition; original decisions, playback and
    selection evidence live in the existing immutable audit ledger/history.
    """
    if not actor or not reason or not expected:raise ValueError('Audited reconciliation identity/reason required')
    from production_intelligence import identity,record
    with closing(connect()) as db,db:
        db.execute('BEGIN IMMEDIATE')
        row=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(request_id,)).fetchone()
        if not row:raise ValueError('Request not found')
        state=json.loads(row[0])
        if any(state.get(k) for k in ('schedule_master','schedule_requested_at','copy_review_completed_at')):
            raise ValueError('Reconcile downstream handoff before changing approval state')
        decisions=state.get('website_clip_reviews') or {}
        if any(asset not in decisions or identity(decisions[asset])!=fingerprint for asset,fingerprint in expected.items()):
            raise ValueError('Decision changed; reread authoritative records')
        audit=dict(request_id=request_id,actor=actor,reason=reason,at=datetime.now(timezone.utc).isoformat(),
                   decisions={a:decisions[a] for a in expected},playback={a:(state.get('website_playback_checks') or {}).get(a) for a in expected})
        audit_id='owner-review-reconciliation:'+identity(audit)
        record('owner_review_reconciliation',audit_id,audit,db=db)
        for asset in expected:
            old=decisions[asset]
            decisions[asset]=dict(choice='pending_owner_review',verification_status='disputed',
                version=old.get('version',0)+1,media_revision=old.get('media_revision'),
                actor=actor,decided_at=audit['at'],reconciliation_id=audit_id,
                prior_versions=list(old.get('prior_versions') or [])+[{k:v for k,v in old.items() if k!='prior_versions'}])
            check=(state.get('website_playback_checks') or {}).get(asset)
            if check:state['website_playback_checks'][asset]={**check,'verified':False,'verification_status':'disputed','reconciliation_id':audit_id}
        state['website_clip_reviews']=decisions
        db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(state),request_id))
    return dict(receipt_id=audit_id,request_id=request_id,assets=list(expected),scheduling_started=False,publishing_started=False)


def clips(request_id, state, comparisons=(), *, db=None):
    result = []
    legacy_units = None
    entries = (__import__('render_recovery').preview_items(request_id,state,db=db)
               if state.get('preview_first_version')==1 else selected_assets(request_id,state))
    for asset, lane, review, candidate in entries:
        check = candidate.get('completion_check') or {}
        url = review.get('clip_url') or review.get('segment_url') or ''
        finished = bool(review.get('status') == 'rendered' and url and all(check.get(k) is True for k in PROOF))
        bounds = candidate.get('rendered_bounds') or [candidate.get('start'), candidate.get('end')]
        fingerprint = hashlib.sha256(json.dumps([url, bounds, check, review.get('rendered_review_revisions')], sort_keys=True).encode()).hexdigest()
        decision = (state.get('website_clip_reviews') or {}).get(asset) or {}
        editorial = next((r for r in comparisons if r['asset_id'] == asset and r['kind'] == 'editorial'), None)
        transcript = str(candidate.get('transcript') or '')
        if not finished and editorial and editorial.get('decision') == 'proposed':
            transcript = str(editorial['provenance'].get('proposed_transcript') or transcript)
            bounds = editorial['proposed']
        provenance = candidate.get('selection_provenance') or {}
        reason = candidate.get('reason') or candidate.get('why_it_will_work')
        construction = candidate.get('construction_provenance') or {}
        original = construction.get('original_proposal')
        if original and not candidate.get('editorial_revision') and original != bounds:
            # Old verified files remain intact and playable. Never present their
            # earlier ranking as an assessment of materially different speech.
            try:
                if legacy_units is None:
                    from boundary_specification import transcript_units
                    source_transcript = state.get('topic_source_segments') or []
                    legacy_units = transcript_units(source_transcript, max(s['end'] for s in source_transcript))
                included = lambda span: [i for i,u in enumerate(legacy_units) if u['end']>span[0] and u['start']<span[1]]
                if included(original) != included(bounds):
                    reason = 'This excerpt changed after discovery. The original recommendation and score are not verified for this passage.'
            except (ValueError, TypeError, KeyError, RuntimeError):
                reason = 'Editorial evidence for the changed excerpt needs review; the retained video is unchanged.'
        result.append(dict(vertical_settings=candidate.get('vertical_settings') or {},vertical_edit=(state.get('vertical_edits') or {}).get(asset) or {},asset_id=asset, format='9:16' if lane == 'short' else '16:9',
            number=asset.rsplit(':', 1)[-1], title=next((str(t).strip() for t in (
                candidate.get('title'),candidate.get('topic'),next(iter(candidate.get('topic_titles') or []),None),
                ' '.join(transcript.split()[:12]),candidate.get('main_theme'))
                if t and str(t).strip().casefold() not in {'','untitled','untitled import'}),'Clip '+asset.rsplit(':',1)[-1]),
            transcript=transcript, reason=reason,
            category=candidate.get('category') or candidate.get('highlight_type') or 'Not recorded',
            topic_ids=candidate.get('topic_ids') or [], provenance=provenance,
            learning_influence=candidate.get('learning_influence'), framing=candidate.get('framing_plan'),
            render_status=review.get('status'), error=review.get('render_error'),
            diagnostics=review.get('render_diagnostics') or {}, finished=finished,
            media_url=url if finished else '', bounds=bounds, media_revision=fingerprint,
            media_receipt_id=candidate.get('media_receipt_id'),
            decision=decision, decision_verified=owner_decision_verified(decision),
            approval_current=bool(decision.get('choice') == 'approve' and finished and decision.get('media_revision') == fingerprint
                                  and (owner_decision_verified(decision) or copy_frozen(state,asset))
                                  and (state.get('vertical_edits') or {}).get(asset,{}).get('status') not in {'pending','running'}),
            frozen=copy_frozen(state, asset), preview=state.get('preview_first_version')==1))
    return result


def review_basis(value):
    """Audit disclosure, never an authentication or approval shortcut."""
    import re
    if value is None:return None  # Existing direct owner attestation remains unchanged.
    keys={'version','actor_role','authorization_ref','method','audio_basis','evidence_refs','statement'}
    if not isinstance(value,dict) or set(value)!=keys:raise ValueError('Invalid review provenance fields')
    if type(value['version']) is not int or value['version']!=1 or value['actor_role']!='owner_authorized_delegate' or value['method']!='evidence_assisted_editorial' or value['audio_basis']!='decoded_source_correlated':raise ValueError('Unsupported delegated review basis')
    identifier=lambda v:isinstance(v,str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}',v) is not None
    refs=value['evidence_refs']
    if not identifier(value['authorization_ref']) or not isinstance(refs,list) or not 1<=len(refs)<=16 or any(not identifier(v) for v in refs) or len(set(refs))!=len(refs):raise ValueError('Bounded authorization and evidence references are required')
    if not isinstance(value['statement'],str) or not value['statement'].strip() or len(value['statement'])>1000:raise ValueError('Record the delegated editorial eligibility conclusion')
    return {**value,'statement':value['statement'].strip()}


def save(request_id, asset_id, body, *, authorization=None):
    if authorization and authorization.get('source')=='technical_validation':
        raise ValueError('Technical validation cannot submit owner decisions')
    basis=review_basis(body.get('review_basis'))
    if basis and (authorization or {}).get('source')!='owner_website':raise ValueError('Delegated review requires the existing owner review session')
    choice = body.get('choice')
    reason = body.get('reason') or ''
    feedback = str(body.get('feedback') or '')[:2000]
    fields = body.get('changed_fields') or []
    if choice not in {'approve', 'reject', 'request_adjustment', 'unused'}:
        raise ValueError('Choose Approve, Reject or Request Adjustment')
    if choice == 'reject' and reason not in REASONS:
        raise ValueError('Choose the actual rejection reason')
    if choice == 'request_adjustment' and (not feedback.strip() or not fields or any(f not in EDIT_FIELDS for f in fields)):
        raise ValueError('Describe the adjustment and select what needs changing')
    from clip_review_state import delivery_blockers
    with closing(connect()) as db, db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT * FROM telegram_requests WHERE request_id=?', (request_id,)).fetchone()
        if not row:
            raise ValueError('Request not found')
        state = json.loads(row['state_json'])
        if choice=='unused' and state.get('preview_first_version')!=1:
            raise ValueError('Unused applies only to preview-first candidates')
        item = next((c for c in clips(request_id, state) if c['asset_id'] == asset_id), None)
        if not item or item['frozen']:
            raise ValueError('Asset is missing or already submitted; existing approvals are frozen')
        if (state.get('vertical_edits') or {}).get(asset_id,{}).get('status') in {'pending','running'}:
            raise ValueError('A revised preview is processing. Your previous review is preserved; review the new media when ready')
        if (state.get('preview_first_version')==1 and choice=='approve'
                and (not isinstance(body.get('media_revision'),str) or not body['media_revision'].strip())):
            raise ValueError('The current media revision is required. Refresh and review this preview before approving')
        if body.get('media_revision') is not None and body['media_revision'] != item['media_revision']:
            raise ValueError('This preview changed. Refresh and review its current media before saving')
        current = (state.get('website_clip_reviews') or {}).get(asset_id) or {}
        if type(body.get('version', 0)) is not int or body.get('version', 0) != current.get('version', 0):
            raise ValueError('Stale review version; refresh before saving')
        if choice == 'approve':
            if not item['finished'] or body.get('playback_verified') is not True:
                raise ValueError('Play the verified finished clip with audio before approving')
            if state.get('preview_first_version')==1 and body.get('framing_verified') is not True:
                raise ValueError('Explicitly confirm the framing of this exact preview')
            if any(b.startswith(asset_id+': ') for b in delivery_blockers(request_id, state) if 'clip approval' not in b):
                raise ValueError('The finished render does not match the editorial/framing approval')
        if (current and owner_decision_verified(current) and current.get('choice')==choice and current.get('media_revision')==item['media_revision']
                and current.get('reason','')==(reason if choice=='reject' else '')
                and current.get('feedback','')==feedback and current.get('changed_fields',[])==fields and current.get('review_basis')==basis
                and (state.get('preview_first_version')!=1 or current.get('framing_reviewed')==(body.get('framing_verified') is True and choice=='approve'))):
            return dict(status='saved',decision=current,unchanged=True,scheduling_started=False,
                rendering_started=False,copy_review_ready=False,collaborator_invitation_authorized=False)
        decision = dict(choice=choice, reason=reason, feedback=feedback, changed_fields=fields,
            media_revision=item['media_revision'], version=current.get('version', 0)+1,
            actor=str(row['user_id']), decided_at=datetime.now(timezone.utc).isoformat(),
            approval_scope='clip_editorial_only', native_invitation_authorized=False)
        if choice=='reject':
            decision.update(flagged=True,feedback_area=TECHNICAL.get(reason,'boundaries' if reason in
                {'missing_context','incomplete_thought','unnecessary_length'} else 'other' if reason=='other' else 'selection'))
        decision['provenance']=dict(authorization or {'source':'internal_unverified'})
        if basis:
            decision['review_basis']=basis
            decision['provenance']['review_context']=dict(request_id=request_id,asset_id=asset_id,media_revision=item['media_revision'],**basis)
        decision['verification_status']='owner_attested' if (authorization or {}).get('source')=='owner_website' and (authorization or {}).get('session_sha256') else 'unverified'
        if state.get('preview_first_version')==1:
            decision['framing_reviewed']=body.get('framing_verified') is True and choice=='approve'
        if choice != 'reject':
            decision['reason'] = ''
        decision['prior_versions'] = list(current.get('prior_versions') or []) + ([{k:v for k,v in current.items() if k != 'prior_versions'}] if current else [])
        state.setdefault('website_clip_reviews', {})[asset_id] = decision
        if choice == 'approve' and owner_decision_verified(decision):
            state.setdefault('website_playback_checks', {})[asset_id] = dict(
                verified=True, media_url=item['media_url'], media_revision=item['media_revision'],
                verified_by=str(row['user_id']), verified_at=decision['decided_at'],
                **({'review_basis':basis,'provenance':decision['provenance']} if basis else {}))
        copy_added=False
        if state.get('preview_first_version')==1 and owner_decision_verified(decision):
            from render_recovery import LANES, asset_id as identity
            for lane,(key,review_key) in LANES.items():
                for index,candidate in enumerate(state.get(key,{}).get('segments') or []):
                    if identity(request_id,lane,candidate,index)!=asset_id:
                        continue
                    review=dict((state.get(review_key) or {}).get(str(index)) or {})
                    if choice=='approve':
                        # Select only the explicitly chosen verified preview; reuse
                        # its immutable media without requesting another render.
                        pair=next(v for v in __import__('render_recovery').preview_items(request_id,state) if v[0]==asset_id)
                        state[key]['segments'][index]={**candidate,**pair[3]}
                        review.update(status='rendered',clip_url=item['media_url'],segment_url=item['media_url'],
                            user_id=str(row['user_id']),reviewed_at=decision['decided_at'],
                            rendered_review_revisions=pair[3].get('rendered_review_revisions') or {})
                    else:
                        review.update(status='rejected' if choice=='reject' else 'preview_unused' if choice=='unused' else 'preview_edit_requested')
                    state.setdefault(review_key,{})[str(index)]=review
            if choice=='approve' and not any(d.get('asset_id')==asset_id for d in state.get('copy_drafts') or []):
                selected=next(a for a in __import__('telegram_intake')._copy_review_assets(state,request_id) if a['asset_id']==asset_id)
                state.setdefault('copy_drafts',[]).append({**selected,'social_caption':'',
                    'video_title':selected.get('title') or '', 'video_description':'',
                    'hashtags':'','copy_status':'pending','user_edited':False})
                copy_added=True  # Separate copy approval; no automatic AI or scheduling.
        if state.get('review_interface')=='website' and choice=='approve' and owner_decision_verified(decision) and not any(d.get('asset_id')==asset_id for d in state.get('copy_drafts') or []):
            selected=next(a for a in __import__('telegram_intake')._copy_review_assets(state,request_id) if a['asset_id']==asset_id)
            state.setdefault('copy_drafts',[]).append({**selected,'social_caption':'',
                'video_title':selected.get('title') or '', 'video_description':'',
                'hashtags':'','copy_status':'pending','user_edited':False})
            copy_added=True
        if copy_added:
            __import__('caption_checkpoints').assign_reel_modes(state)
        state['clip_review_ui_version'] = 2
        db.execute('UPDATE telegram_requests SET state_json=?,updated_at=? WHERE request_id=?',
                   (json.dumps(state), decision['decided_at'], request_id))
    # Same existing learning ledger/Sheets projection, no second learning system.
    try:
        from intelligence_workflow import observe
        observe(request_id, state)
    except Exception:
        import logging
        logging.getLogger(__name__).exception('Saved clip feedback projection pending request=%s', request_id)
    return dict(status='saved', decision=decision, scheduling_started=False, rendering_started=False,
                copy_review_ready=copy_added,
                collaborator_invitation_authorized=False)


def blocked_assets(request_id, state):
    if state.get('clip_review_ui_version') != 2:
        return set()  # preserve prior approved/submitted workflows
    return {c['asset_id'] for c in clips(request_id, state) if not c['approval_current']}
