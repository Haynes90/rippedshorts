"""Evidence projection and durable journal in existing telegram_requests.state_json.

No worker, database or publishing side effect. Unknown legacy evidence stays unknown.
"""
import hashlib
import json
import os
import re
import math
from datetime import datetime, timezone

STAGES = ('SOURCE_ACCEPTED', 'MEDIA_READY', 'TRANSCRIPT_READY', 'CLIPS_SELECTED',
          'CLIPS_APPROVED', 'RENDERS_VERIFIED', 'CREATORS_APPROVED', 'COPY_APPROVED',
          'SCHEDULER_ACCEPTED', 'DELIVERY_VALIDATED', 'READY_FOR_LIVE_CANARY')
HUMAN = {'CLIPS_APPROVED', 'CREATORS_APPROVED', 'COPY_APPROVED'}


def _candidate_diagnostics(value):
    """Expose retained machine codes/assessment identity, never free-form speech.

    Keep the existing two-secret operator boundary. The complete private evidence
    stays in the ledger; an absent code is unknown, not an editorial rejection.
    """
    from tools.export_preview_diagnostics import sanitized
    value = sanitized(value) if isinstance(value, dict) else {}
    def code(v):
        return v if isinstance(v, str) and re.fullmatch(r'[A-Z][A-Z0-9_]{1,80}', v) else None
    reasons = value.get('reasons')
    reasons = reasons if isinstance(reasons, list) else []
    reference = value.get('assessment_id')
    return dict(category=code(value.get('category')),
        reasons=list(dict.fromkeys(v for v in reasons[:100] if code(v)))[:30],
        assessment_id=reference if isinstance(reference, str) and
            re.fullmatch(r'boundary-assessment:[A-Za-z0-9:_-]{1,220}', reference) else None)


def _construction_diagnostics(db, request_id, asset, clip, state, *, detail=False):
    """Join exact retained construction evidence, with current identity guards."""
    from render_recovery import _get, digest, preview_ticket, RenderReviewRequired
    prefix='candidate-construction:v1:'+asset
    result=_get(db,prefix+':result','candidate_construction_result') or {}
    intent=_get(db,prefix+':intent','candidate_construction_intent') or {}
    status=result.get('status')
    unavailable={'status':'UNAVAILABLE_OR_CHANGED','assessment_available':False}
    current_spec=_get(db,clip['boundary_specification_id'],'boundary_specification') if detail and clip.get('boundary_specification_id') else None
    if detail and clip.get('boundary_specification_id'):
        if not current_spec or current_spec.get('status')!='VALIDATED':return unavailable
        status='VALIDATED'
    elif status=='VALIDATED':
        try:revision=preview_ticket(request_id,state,asset)['revision']
        except RenderReviewRequired:return unavailable
        if result.get('revision')!=revision or result.get('specification_id')!=clip.get('boundary_specification_id'):
            return unavailable
    elif status!='HELD' or intent.get('candidate')!=clip:
        return unavailable
    out={'status':status,'assessment_available':False}
    diagnostics=result.get('diagnostics') or {}
    if status=='VALIDATED':
        assessment=current_spec or _get(db,result['specification_id'],'boundary_specification')
        diagnostics={**diagnostics,'assessment_id':(assessment or {}).get('assessment_id')}
    else:
        assessment_id=diagnostics.get('assessment_id')
        assessment=_get(db,assessment_id,'boundary_assessment') if assessment_id else None
    binding=(assessment or {}).get('binding') or {}
    if (not assessment or binding.get('request_id')!=request_id or binding.get('asset_id')!=asset
        or binding.get('candidate_id')!=clip.get('candidate_id')
        or not binding.get('source_sha256') or binding['source_sha256']!=(state.get('source_validation') or {}).get('source_sha256')
        or binding.get('transcript_revision')!=digest(state.get('topic_source_segments') or [])):
        return out
    if detail and any(type(binding.get(k)) not in (int,float) or not math.isfinite(binding[k]) or binding[k]!=clip.get(k) for k in ('start','end')):
        return unavailable
    out.update(assessment_available=True,diagnostics=_candidate_diagnostics(
        {**diagnostics,'reasons':assessment.get('reasons') or diagnostics.get('reasons') or []}))
    semantic=assessment.get('semantic') or {}
    out['semantic']={k:semantic[k] for k in ('complete_start','complete_end','complete_thought','context_sufficient')
                     if type(semantic.get(k)) is bool}
    out['acoustic']={}
    for edge in ('start','end'):
        measured=(assessment.get('acoustic') or {}).get(edge) or {}
        out['acoustic'][edge]={k:v for k in ('measured_clear','timed_capture_supported',
            'neighboring_timing_crosses_cut','captured_margin_seconds','source_sample_rate')
            if type(v:=measured.get(k)) is bool or type(v) in (int,float) and math.isfinite(v)}
    if detail:
        def integer_refs(value,limit=64):
            if not isinstance(value,list) or any(type(i) is not int or i<0 for i in value):return None
            if limit==2 and (len(value)!=2 or value[0]>value[1]):return None
            return value[:limit]
        construction=clip.get('construction_provenance') or {}
        out['canonical']={k:binding.get(k) for k in ('start','end','source_sha256','transcript_revision')}
        out['canonical'].update(specification_id=clip.get('boundary_specification_id'),
            intended_unit_range=integer_refs(binding.get('intended_unit_range'),2),
            construction_intended_unit_range=integer_refs(construction.get('intended_unit_range'),2),
            suggested_unit_range=integer_refs(assessment.get('suggested_unit_range'),2))
        out['semantic_references']={k:semantic[k] for k in ('first_word','last_word','first_complete_unit','last_complete_unit') if type(semantic.get(k)) is int and semantic[k]>=0}
        for key in ('setup_units','payoff_units'):out['semantic_references'][key]=integer_refs(semantic.get(key))
        ranges={'intended_unit_range':binding.get('intended_unit_range'),
            'construction_intended_unit_range':construction.get('intended_unit_range'),
            'suggested_unit_range':assessment.get('suggested_unit_range')}
        out['canonical']['missing_evidence']=[k for k,v in ranges.items() if v is None]
        out['canonical']['invalid_evidence']=[k for k,v in ranges.items() if v is not None and integer_refs(v,2) is None]
        out['semantic_references_truncated']=[k for k in ('setup_units','payoff_units') if isinstance(semantic.get(k),list) and len(semantic[k])>64]
        refs=assessment.get('context_references') or []
        if not isinstance(refs,list):refs=[];out['context_references_invalid']=True
        out['context_references']=[{k:v for k in ('segment_index','word_index') if (v:=u.get(k)) is None or type(v) is int and v>=0} for u in refs[:512] if isinstance(u,dict)]
        out['context_references_truncated']=len(refs)>512
        units=assessment.get('speech_units') or []
        if not isinstance(units,list):units=[];out['speech_edges_invalid']=True
        out['speech_edges']=[{k:v for k in ('segment_index','word_index','start','end') if (v:=u.get(k)) is None or type(v) in (int,float) and math.isfinite(v)} for u in units[:2]+units[-2:] if isinstance(u,dict)]
        for edge in ('start','end'):
            measured=(assessment.get('acoustic') or {}).get(edge) or {}
            for key in ('cut','scan','quiet_intervals'):
                value=measured.get(key)
                if key=='cut':
                    if type(value) in (int,float) and math.isfinite(value):out['acoustic'][edge][key]=value
                elif isinstance(value,list):
                    rows=value[:32] if key=='quiet_intervals' else [value]
                    clean=[row for row in rows if isinstance(row,list) and len(row)==2 and all(type(n) in (int,float) and math.isfinite(n) for n in row)]
                    out['acoustic'][edge][key]=clean if key=='quiet_intervals' else (clean[0] if clean else None)
    return out


def _render_edit_failures(db,request_id,state):
    """Bounded identity-joined projection; historical missing evidence stays missing."""
    from render_recovery import _get
    out=[]
    for asset,edit in list((state.get('vertical_edits') or {}).items())[:100]:
        if edit.get('status')!='held':continue
        key=edit.get('failure_evidence_id');record=_get(db,key,'vertical_failure') if key else None
        valid=bool(record and record.get('request_id')==request_id and record.get('asset_id')==asset and record.get('edit_id')==edit.get('id'))
        entry=dict(asset_id=asset,edit_id=edit.get('id'),stage=edit.get('failure_stage'),error_type=edit.get('error_type'),evidence_available=valid)
        if valid:
            raw=record.get('diagnostics') or {};diagnostics=_candidate_diagnostics(raw)
            if raw.get('edge') in {'start','end'}:diagnostics['edge']=raw['edge']
            for field in ('correlation','expected_samples','actual_samples','sample_rate','position'):
                value=raw.get(field)
                if type(value) in (int,float) and math.isfinite(value):diagnostics[field]=value
            entry.update(evidence_id=key,diagnostics=diagnostics,frames=record.get('frames',[])[:8])
        out.append(entry)
    return out


def operational_snapshot(db, request_id, state, *, construction_asset=None):
    """Bounded projection for the doubly authenticated operator GET only.

    Caller supplies a read-only snapshot. Never create a review capability,
    expose transcript/copy content, or perform provider/storage operations.
    """
    if construction_asset and (not isinstance(construction_asset,str) or not re.fullmatch(re.escape(request_id)+r':(?:short|highlight):[1-9][0-9]{0,5}',construction_asset)):
        raise ValueError('Choose one exact candidate from this request')
    tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    out={'stage':state.get('stage'),'candidates':[],'discovery':{},'failures':[],
         'recovery_history':[],'provider_usage':[],'usage_complete':False,'review_url':None}
    # Existing operator authentication protects this bounded, content-free view.
    contract=state.get('transcript_contract') or {}
    hold=state.get('transcript_integrity_hold') or {}
    if contract or hold:
        out['transcript_integrity']={key:contract.get(key) for key in
            ('contract_version','transcript_revision','input_revision','origin','timestamp_unit','offset_seconds')}
        out['transcript_integrity']['hold']={key:hold.get(key) for key in
            ('category','condition','segment_position','transcript_revision','origin','retryable','recovery_eligible')}
        out['transcript_integrity']['recovery_history']=[{key:event.get(key) for key in
            ('input_revision','transcript_revision','contract_version','observed_at','recovery')}
            for event in (state.get('transcript_recovery_history') or [])[-10:]]
    if 'intelligence_records' in tables:
        from render_recovery import preview_items,PROOF
        from clip_review_ui import preview_status_items
        items=[]
        constructions={}
        for asset,lane,review,clip in preview_items(request_id,state,db=db):
            url=review.get('clip_url') or review.get('segment_url')
            items.append(dict(asset_id=asset,format='9:16' if lane=='short' else '16:9',
                number=asset.rsplit(':',1)[-1],render_status=review.get('status'),
                error=review.get('render_error'),diagnostics=review.get('render_diagnostics') or {},
                finished=bool(review.get('status')=='rendered' and url and
                    all((clip.get('completion_check') or {}).get(k) is True for k in PROOF))))
            if review.get('status')=='preview_held' or asset==construction_asset:
                constructions[asset]=_construction_diagnostics(db,request_id,asset,clip,state,detail=asset==construction_asset)
        out['render_edits']=_render_edit_failures(db,request_id,state)
        out['candidate_total']=len(items);out['candidates_truncated']=len(items)>1000
        out['candidates']=[{k:s[k] for k in ('asset_id','format','number','finished','disposition','label')}
                           for s in preview_status_items(items[:1000])]
        for projected, item in zip(out['candidates'], items):
            projected['diagnostics'] = _candidate_diagnostics(item['diagnostics'])
            if item['asset_id'] in constructions:
                projected['construction'] = constructions[item['asset_id']]
            # Exception classes are machine identifiers, never raw exception text.
            error = item.get('error')
            from tools.export_preview_diagnostics import sanitized
            error = sanitized(error)
            projected['error_type'] = error if isinstance(error, str) and re.fullmatch(
                r'[A-Za-z]{0,64}(?:Error|Required|Conflict|Stopped|Timeout)', error) else None
        out['verified_previews']={fmt:sum(s['finished'] and s['format']==fmt for s in items) for fmt in ('9:16','16:9')}
        for lane in ('short','highlight'):
            def payload(kind):
                row=db.execute('SELECT payload FROM intelligence_records WHERE kind=? AND record_id=?',
                    ('preview_discovery_'+kind,'preview-discovery-'+kind+':'+request_id+':'+lane)).fetchone()
                return json.loads(row[0]) if row else {}
            cp=payload('checkpoint');status=payload('status')
            diagnostic=(cp.get('reconciliation') or {}).get('diagnostics') or {}
            out['discovery'][lane]={k:cp.get(k) for k in ('cursor','discovery_pass','stop_reason','budget_stalls')}
            out['discovery'][lane].update(covered_scope_count=len(set(cp.get('coverage') or [])-{'full-source'}),
                source_scope_count=status.get('source_scope_count'),whole_source_completed='full-source' in (cp.get('coverage') or []))
            contract_holds=cp.get('candidate_contract_hold') or []
            out['discovery'][lane]['candidate_contract_hold_count']=len(contract_holds)
            out['discovery'][lane]['candidate_contract_holds']=[{k:e.get(k) for k in ('category','stage','field','position','response_evidence_id')} for e in contract_holds[:20]]
            analysis_id=diagnostic.get('analysis_id')
            if analysis_id and 'source_analyses' in tables:
                row=db.execute('SELECT error,result FROM source_analyses WHERE analysis_id=?',(analysis_id,)).fetchone()
                if row:
                    saved=json.loads(row[1] or '{}');failure={'analysis_id':analysis_id,'error_type':row[0]}
                    app=saved.get('application_failure') or {}
                    failure['frames']=[{k:f.get(k) for k in ('file','function','line')} for f in (app.get('frames') or [])[-8:]]
                    failure['historical_trace_available']=bool(failure['frames'])
                    failure['classification']=saved.get('validation_failure') or saved.get('operational_failure')
                    out['failures'].append(failure)
        seen=set()
        def usage(value, identity):
            if isinstance(value,dict):
                u=value.get('provider_usage')
                if isinstance(u,dict):
                    key=(value.get('prompt_sha256') or identity,value.get('provider_attempt',1))
                    if key not in seen and len(out['provider_usage'])<100:
                        seen.add(key);out['provider_usage'].append({'evidence_id':identity,
                            **{k:u[k] for k in ('prompt_tokens','completion_tokens','total_tokens','cached_tokens') if isinstance(u.get(k),(int,float))}})
                for child in value.values():usage(child,identity)
            elif isinstance(value,list):
                for child in value:usage(child,identity)
        for lane,key in (('short','result'),('highlight','topic_result')):
            for clip in (state.get(key) or {}).get('segments') or []:
                provenance=clip.get('selection_provenance') or {}
                usage(provenance,provenance.get('discovery_id') or clip.get('candidate_id') or lane)
        for row in db.execute("SELECT record_id,kind,payload,updated_at FROM intelligence_records WHERE kind IN ('analysis_transient_retry','selector_score_recovery','selector_contract_recovery') AND payload LIKE ? ORDER BY updated_at DESC LIMIT 100",('%'+request_id+'%',)):
            out['recovery_history'].append({'evidence_id':row[0],'kind':row[1],'at':row[3]})
    if 'copy_review_sessions' in tables:
        row=db.execute("SELECT token,expires_at FROM copy_review_sessions WHERE request_id=? AND purpose='owner_review' AND (completed_at IS NULL OR completed_at='') AND expires_at>? ORDER BY created_at DESC LIMIT 1",(request_id,stamp())).fetchone()
        base=(os.getenv('RIPPED_SHORTS_PUBLIC_URL') or os.getenv('RAILWAY_PUBLIC_DOMAIN') or '').strip().rstrip('/')
        if base and not base.startswith(('https://','http://')):base='https://'+base
        if row and base:out['review_url']=base+'/review/'+row[0]+'?stage=final#final'
    if 'durable_outbox' in tables:
        out['operational_incidents']=[]
        for event in db.execute("SELECT event_id,state,updated_at FROM durable_outbox WHERE job_id=? AND destination='telegram_operational_incident' ORDER BY updated_at DESC LIMIT 10",(request_id,)):
            out['operational_incidents'].append(dict(evidence_ref=event[0],state=event[1],
                updated_at=event[2],alert_acknowledged=event[1]=='COMPLETE',issue_resolved=False))
        row=db.execute("SELECT state,receipt FROM durable_outbox WHERE job_id=? AND destination='telegram_review_navigation' ORDER BY updated_at DESC LIMIT 1",(request_id,)).fetchone()
        if row:
            receipt=json.loads(row[1] or '{}');out['review_notification']={'state':row[0],'message_id':receipt.get('message_id'),
                'url_matches_session':bool(out['review_url'] and receipt.get('url')==out['review_url'])}
    return out


def stamp():
    return datetime.now(timezone.utc).isoformat()


def copy_revision(drafts):
    from caption_checkpoints import transport_copy
    drafts = [transport_copy(d) for d in drafts]
    fields = ('asset_id','asset_type','social_caption','video_title','video_description','hashtags','copy_status')
    frozen = sorted(({**{k:(d.get(k) or '') for k in fields},**({'thumbnail':d['thumbnail'],'media_revision':d.get('media_revision')} if d.get('thumbnail') else {}),**({'instagram_reel_mode':'TRIAL'} if d.get('instagram_reel_mode') == 'TRIAL' else {})} for d in drafts), key=lambda d:d['asset_id'])
    return hashlib.sha256(json.dumps(frozen,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def context(request_id, state):
    old = state.get('workflow_test') or {}
    parsed = state.get('parsed') or {}
    return dict(test_run_id=old.get('test_run_id') or 'TW-'+request_id, request_id=request_id,
        ripped_shorts_job_id=request_id, brand_id=state.get('show_id'),
        source_video_id=parsed.get('video_id'), source_channel_id=state.get('youtube_channel_id'),
        audio_master_job_id=(state.get('audio_master_ingest') or {}).get('job_id'),
        evidence_mode='SIMULATED' if os.getenv('WORKFLOW_EVIDENCE_MODE')=='SIMULATED' else old.get('evidence_mode','REAL'))


def project(request_id, state, creators=None, scheduler=None):
    creators=creators or state.get('creator_approval')
    identity = context(request_id,state)
    prior = (state.get('workflow_test') or {}).get('checkpoints') or {}
    stages = {}
    def stage(name,status,evidence=None,reason=None,service='rippedshorts'):
        previous = prior.get(name) or {}
        stages[name] = dict(status=status, service=service, evidence=evidence or {},
            reason=reason, failure_category=(reason.split(':')[0] if reason and status in {'FAILED','BLOCKED'} else None), requires_human=name in HUMAN,
            evidence_mode=identity['evidence_mode'],
            observed_at=previous.get('observed_at') if previous.get('status')==status else stamp())
    source_ok = bool(identity['source_video_id'] and identity['brand_id'])
    stage('SOURCE_ACCEPTED','PASSED' if source_ok else 'WAITING_FOR_HUMAN',
          {'source_video_id':identity['source_video_id'],'brand_id':identity['brand_id']})
    media = state.get('source_validation') or state.get('source_video_validation') or {}
    upstream_media = ((state.get('audio_master_ingest') or {}).get('checkpoints') or {}).get('MEDIA_READY') or {}
    if not media and upstream_media.get('status') == 'PASSED':
        media = {**(upstream_media.get('evidence') or {}), 'status': 'verified', 'verified_by': 'audiomaster'}
    stage('MEDIA_READY','PASSED' if media.get('status')=='verified' else 'NOT_STARTED',media)
    transcript = state.get('transcript_evidence') or {}
    stage('TRANSCRIPT_READY','PASSED' if transcript.get('timed_segments',0)>0 and transcript.get('speech_evidence') else 'NOT_STARTED',transcript)
    upstream = state.get('audio_master_ingest') or {}
    if stages['TRANSCRIPT_READY']['status']!='PASSED' and upstream.get('error_class')=='TRANSCRIPTION_AUTHENTICATION_BLOCKED':
        stage('TRANSCRIPT_READY','BLOCKED',{'audio_master_job_id':upstream.get('job_id')},
              'TRANSCRIPTION_AUTHENTICATION_BLOCKED: owner must correct configured provider access','audiomaster')
    raw_error=str(state.get('error') or '')
    if raw_error and stages['TRANSCRIPT_READY']['status']!='PASSED':
        auth=any(word in raw_error for word in ('TRANSCRIPTION_AUTHENTICATION_BLOCKED','invalid_api_key'))
        failed_stage='TRANSCRIPT_READY' if auth or stages['MEDIA_READY']['status']=='PASSED' else 'MEDIA_READY'
        stage(failed_stage,'BLOCKED' if auth else 'FAILED',{},
              'TRANSCRIPTION_AUTHENTICATION_BLOCKED: owner action required' if auth else 'PROCESSING_FAILED: inspect sanitized service diagnostics')
    hold=state.get('transcript_integrity_hold') or {}
    if hold:
        stage('TRANSCRIPT_READY','BLOCKED',{key:hold.get(key) for key in
            ('segment_position','transcript_revision','retryable','recovery_eligible')},
            'TRANSCRIPT_INTEGRITY_BLOCKED: retained evidence requires reconciliation')
    candidates = list((state.get('result') or {}).get('segments') or []) + list((state.get('topic_result') or {}).get('segments') or [])
    stage('CLIPS_SELECTED','PASSED' if candidates else 'NOT_STARTED',{'candidate_count':len(candidates)})
    accepted=[]
    for lane,result_key,review_key in [('short','result','candidate_reviews'),('highlight','topic_result','topic_reviews')]:
        clips=(state.get(result_key) or {}).get('segments') or []
        for index,review in (state.get(review_key) or {}).items():
            if review.get('status') in {'queued','rendering','rendered','render_failed'}:
                i=int(index);clip=clips[i] if i<len(clips) else {}
                number=clip.get('candidate_number') or i+1
                accepted.append((f'{request_id}:{lane}:{number}',review,clip))
    ids=[a[0] for a in accepted]
    approval_ok=bool(accepted) and all(r.get('user_id') and (r.get('approved_at') or r.get('reviewed_at')) for _,r,_ in accepted)
    stage('CLIPS_APPROVED','PASSED' if approval_ok else 'WAITING_FOR_HUMAN',{'asset_group_ids':ids})
    renders=[]
    for asset,r,c in accepted:
        proof=c.get('completion_check') or {}
        renders.append(dict(asset_id=asset,status=r.get('status'),
            media_url=r.get('clip_url') or r.get('segment_url'),proof=proof))
    valid=bool(renders) and all(r['status']=='rendered' and r['media_url'] and
        all(r['proof'].get(k) is True for k in ('media_duration','video_stream','audio_stream','format_valid','export_edges')) for r in renders)
    failed=any(r['status']=='render_failed' for r in renders)
    stage('RENDERS_VERIFIED','PASSED' if valid else 'FAILED' if failed else 'RUNNING' if renders else 'NOT_STARTED',{'assets':renders},
          'Render failed; retain prior source/transcript and review affected asset' if failed else None)
    required=identity['brand_id'] in {'TCB','TDOG'}
    creator_ok=bool(creators and creators.get('request_id')==request_id and creators.get('approved_at'))
    stage('CREATORS_APPROVED','PASSED' if creator_ok else 'WAITING_FOR_HUMAN' if required else 'SKIPPED_NOT_APPLICABLE',
          {'approval_revision':(creators or {}).get('approval_revision'),
           'instagram_collaborators':[c['instagram_handle'] for c in (creators or {}).get('creators',[]) if c.get('intent')=='invite']})
    drafts=state.get('copy_drafts') or []
    copied={d.get('asset_id') for d in drafts if d.get('copy_status') in {'approved','edited'} and
        d.get('video_title') and (d.get('social_caption') if d.get('asset_type')=='9:16_SHORT' else d.get('video_description'))}
    copy_ok=bool(ids) and set(ids)<=copied and bool(state.get('copy_review_completed_at'))
    revision=copy_revision([d for d in drafts if d.get('asset_id') in set(ids)])
    stage('COPY_APPROVED','PASSED' if copy_ok else 'WAITING_FOR_HUMAN',{'approval_revision':revision,'asset_group_ids':sorted(copied)})
    response=scheduler if scheduler is not None else (state.get('schedule_master') or {}).get('shorts_response') or {}
    expected=set(ids)
    response_groups=set(response.get('asset_group_ids') or [])
    ack=bool(expected and expected==response_groups and response.get('request_id')==request_id and
        response.get('test_run_id')==identity['test_run_id'] and response.get('approved_caption_revision')==revision and
        response.get('approved_collaborator_revision')==(creators or {}).get('approval_revision'))
    stage('SCHEDULER_ACCEPTED','PASSED' if ack else 'BLOCKED' if response else 'NOT_STARTED',
          {'delivery_ids':response.get('delivery_ids',[]),'asset_group_ids':sorted(response_groups),
           'acknowledged_at':response.get('acknowledged_at')},None if ack else 'Exact approved batch acknowledgment is not available','schedulemaster')
    validation=response.get('delivery_validation') or {}
    validated=ack and validation.get('status')=='PASSED' and validation.get('asset_group_ids')==sorted(expected)
    stage('DELIVERY_VALIDATED','PASSED' if validated else 'BLOCKED' if response else 'NOT_STARTED',validation,
          None if validated else 'Run authenticated Schedule Master validation; permissions, mapping, media or schedule evidence incomplete','schedulemaster')
    complete=all(v['status'] in {'PASSED','SKIPPED_NOT_APPLICABLE'} for v in stages.values())
    simulated=identity['evidence_mode']!='REAL' or response.get('evidence_mode','REAL')!='REAL' or validation.get('evidence_mode','REAL')!='REAL'
    paused=response.get('publishing_globally_paused')
    ready=complete and not simulated and paused is True
    stage('READY_FOR_LIVE_CANARY','PASSED' if ready else 'BLOCKED' if complete or response else 'NOT_STARTED',{'internal_checks_complete':complete,
          'real_evidence':not simulated,'publishing_globally_paused':paused},
          None if ready else 'Complete real checkpoints with publishing paused; simulated completion cannot authorize live publication')
    blockers=[(n,v) for n,v in stages.items() if v['status'] not in {'PASSED','SKIPPED_NOT_APPLICABLE'}]
    block=blockers[0] if blockers else None
    result={**identity,'checkpoints':stages,'asset_group_ids':ids,'approved_caption_revision':revision,
        'approved_collaborator_revision':(creators or {}).get('approval_revision'),
        'delivery_ids':response.get('delivery_ids',[]),'publishing_globally_paused':paused,
        'instagram_collaborators_in_approved_payload':bool(stages['CREATORS_APPROVED']['evidence'].get('instagram_collaborators')),
        'real_platform_acknowledgment':response.get('real_platform_acknowledgment',False),
        'overall_status':'READY_FOR_LIVE_CANARY' if ready else 'INTERNAL_SIMULATION_PASSED' if complete and simulated else 'BLOCKED' if any(v['status'] in {'BLOCKED','FAILED'} for _,v in blockers) else 'WAITING_FOR_HUMAN' if any(v['status']=='WAITING_FOR_HUMAN' for _,v in blockers) else 'RUNNING',
        'last_successful_stage':next((n for n in reversed(STAGES) if stages[n]['status']=='PASSED'),None),
        'blocking_stage':block[0] if block else None,
        'next_required_action':(block[1].get('reason') or 'Complete '+block[0]) if block else 'Owner approval for the named asset, destinations and publication window is required',
        'human_approvals_required':[n for n in HUMAN if stages[n]['status']!='PASSED'],
        'internal_validation_completed_at':response.get('internal_validation_completed_at'),
        'internal_test_completed_at':response.get('internal_test_completed_at'),
        'public_publication_complete':False}
    from batch_progress import summarize
    result['batch_summary']=summarize(request_id,state,response)
    return result


def journal(request_id,state,creators=None):
    result=project(request_id,state,creators)
    previous=state.get('workflow_test') or {}
    history=list(previous.get('history') or [])
    for name,stage in result['checkpoints'].items():
        old=(previous.get('checkpoints') or {}).get(name) or {}
        if stage['status']!=old.get('status'):
            history.append({'stage':name,'status':stage['status'],'at':stamp(),'service':stage['service']})
    result['history']=history
    state['workflow_test']=result
    return state
