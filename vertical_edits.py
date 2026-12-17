"""Per-asset edits using existing SQLite ledger, leases, renderer and executor."""
from copy import deepcopy
import json,time,uuid
import vertical_engine as engine


def _failure_diagnostics(exc):
    """Keep one bounded private diagnostic; never retain arbitrary response archives."""
    from tools.export_preview_diagnostics import sanitized
    value=sanitized(getattr(exc,'diagnostics',{}))
    if not isinstance(value,dict):return {'unavailable':True}
    size=len(json.dumps(value,ensure_ascii=False).encode('utf-8'))
    if size<=16384:return value
    return {**{k:v for k,v in value.items() if k in {'category','assessment_id'} and isinstance(v,str) and len(v)<=256},'truncated':True,'original_bytes':size}


def _contract_recovery(db,old,*,automatic=False,request_id=None,asset_id=None):
    from autoclip_audio import PROFILE
    if (old.get('status')!='held' or old.get('engine_contract')==PROFILE
        or old.get('error_type')!='BoundaryReviewRequired' or old.get('failure_stage')!='render_export'
        or old.get('contract_recovery_count',0)>=3):return False
    if not automatic:return True  # Explicit authenticated request revalidates once after the corrected contract.
    from render_recovery import _get
    failure=_get(db,old.get('failure_evidence_id'),'vertical_failure') if old.get('failure_evidence_id') else None
    return bool(failure and failure.get('edit_id')==old.get('id') and failure.get('request_id')==request_id and failure.get('asset_id')==asset_id and (failure.get('diagnostics') or {}).get('category') in {
        'EXPORTED_AUDIO_DIFFERS_FROM_SOURCE','EXPORTED_AUDIO_INTERVAL_MISMATCH','NORMALIZED_AUDIO_INTERVAL_MISMATCH'})


def request(request_id,asset_id,body,*,automatic_recovery=False):
    from production_intelligence import database,identity,record
    from render_recovery import _state,asset_id as identify
    from finished_clip_review import clips
    from batch_progress import copy_frozen
    options=engine.settings(body.get('settings'))
    with database() as db:
        db.execute('BEGIN IMMEDIATE');row,state=_state(db,request_id)
        if copy_frozen(state,asset_id) or state.get('schedule_requested_at'):raise ValueError('Submitted media is frozen')
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='durable_job_leases'").fetchone():
            from durable_jobs import _utc_now
            if db.execute("SELECT 1 FROM durable_job_leases WHERE job_id=? AND action LIKE 'preview-discovery:%' AND state='RUNNING' AND lease_until>?",(request_id,_utc_now().isoformat())).fetchone():raise ValueError('Source processing is active; wait before regenerating this preview')
        actual=next((c for c in clips(request_id,state) if c['asset_id']==asset_id),None)
        if not actual or actual['format']!='9:16' or not actual['finished']:raise ValueError('Choose a verified playable Short')
        if actual['media_revision']!=body.get('media_revision'):raise ValueError('Preview changed; refresh before editing')
        snapshot=body.get('engine_draft')
        if snapshot is not None:
            from autoclip_project import view
            from autoclip_draft import validate
            data,workspace=view(request_id,state,asset_id,'internal')
            snapshot=validate(snapshot,data)
            if snapshot['subtitles'] and snapshot['packaging']['captions_enabled'] and snapshot.get('ripped_caption_projection')!=engine.CAPTION_PROJECTION_VERSION:raise ValueError('Save the measured caption draft before rendering; historical exports remain preserved')
            saved=(state.get('autoclip_drafts') or {}).get(asset_id)
            if not saved or saved['draft']!=body['engine_draft']:raise ValueError('The saved editor draft changed; reconcile before rendering')
        edits=state.setdefault('vertical_edits',{});old=edits.get(asset_id,{})
        same_snapshot=old.get('engine_draft')==snapshot
        contract_recovery=False
        if same_snapshot and old.get('settings')==options and old.get('media_revision')==actual['media_revision'] and old.get('status') in {'pending','running','complete'}:return deepcopy(old)
        if same_snapshot and old.get('settings')==options and old.get('media_revision')==actual['media_revision'] and old.get('status')=='held':
            from render_recovery import _get,preview_source_binding
            retained=_get(db,'vertical-edit:'+old['id']+':success','vertical_success')
            if retained and retained.get('source_binding')==preview_source_binding(state):
                old.update(status='pending',action='Reconciling verified retained media; no duplicate render or upload')
                db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(state),request_id))
                return deepcopy(old)
            contract_recovery=_contract_recovery(db,old,automatic=automatic_recovery,request_id=request_id,asset_id=asset_id)
            if not contract_recovery:raise ValueError('This unchanged revision is held. Resolve its reported condition or change the settings before another attempt')
        if automatic_recovery and not contract_recovery:raise ValueError('No evidence-supported corrected-contract recovery is eligible')
        if snapshot is not None:
            import autoclip_draft
            from autoclip_project import verified_draft
            current=verified_draft(request_id,state,asset_id,data,workspace,db)
            if autoclip_draft.render_identity(snapshot)==autoclip_draft.render_identity(current):
                raise ValueError('No video changes to render. Your saved draft and current verified video are preserved; edit publishing metadata in clip review.')
        if snapshot is None and (actual.get('framing') or {}).get('settings')==options:return dict(status='already_current',version=old.get('version',0),id=old.get('id'))
        if old.get('version',0)!=body.get('version',0):raise ValueError('Video settings changed; refresh before saving')
        if old.get('status') in {'pending','running'}:raise ValueError('This clip already has a pending video revision')
        index=next(i for i,c in enumerate(state['result']['segments']) if identify(request_id,'short',c,i)==asset_id)
        if options.get('caption_overrides'):
            from render_recovery import preview_items
            retained=next((entry[3] for entry in preview_items(request_id,state,db=db) if entry[0]==asset_id),state['result']['segments'][index])
            units=retained.get('words') or state.get('topic_source_segments') or []
            if snapshot is not None:
                if set(options['caption_overrides'])-{p['id'] for p in data['cues']}:raise ValueError('Caption corrections refer to changed canonical cues')
            else:
                canonical=__import__('boundary_specification').caption_selection(retained,request_id=request_id,asset_id=asset_id) if retained.get('boundary_specification_id') else None
                if canonical:units=canonical['speech_units']
                engine.projected_caption_pages(units,retained['start'],retained['end'],engine.CAPTION_PROJECTION_VERSION,options['caption_overrides'],canonical_spec=canonical)
        from autoclip_audio import PROFILE
        edit=dict(settings=options,media_revision=actual['media_revision'],version=old.get('version',0)+1,status='pending',index=index)
        edit['engine_contract']=PROFILE
        if contract_recovery:edit.update(recovery_from=old['id'],contract_recovery_count=old.get('contract_recovery_count',0)+1)
        if snapshot is not None:edit['engine_draft']=snapshot
        edit['created_at']=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()
        edit['id']=identity(request_id,asset_id,edit)
        if contract_recovery:
            record('vertical_contract_recovery','vertical-contract-recovery:'+edit['id'],dict(request_id=request_id,asset_id=asset_id,previous_edit=old['id'],new_edit=edit['id'],previous_contract=old.get('engine_contract'),contract=PROFILE,mode='automatic_evidence' if automatic_recovery else 'explicit_review_request',previous_error=old.get('error_type'),previous_stage=old.get('failure_stage')),db=db)
        record('vertical_edit','vertical-edit:'+edit['id'],dict(request_id=request_id,asset_id=asset_id,edit=edit,previous_clip=state['result']['segments'][index],verified_clip=next((entry[3] for entry in __import__('render_recovery').preview_items(request_id,state,db=db) if entry[0]==asset_id),state['result']['segments'][index]),previous_review=(state.get('candidate_reviews') or {}).get(str(index))),db=db)
        edits[asset_id]=edit
        db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(state),request_id))
        return deepcopy(edit)


def run(request_id,asset_id,edit_id):
    """One versioned asset operation on the existing render executor and ledger."""
    import durable_jobs as leases
    from audio_master_handoff import DB_PATH,DATA_DIR
    import production_intelligence as evidence
    import render_recovery as recovery
    import telegram_intake as tg
    from pathlib import Path
    import hashlib
    owner=uuid.uuid4().hex;action='vertical-edit:'+asset_id+':'+edit_id
    if not leases.claim(DB_PATH,request_id,action,7200,owner=owner):return
    token=None;original=None;old_review=None;error='';success=False;admitted=False;output=None;source=None;item=None;phase='admission';attempts=0;failure_id=None
    try:
        with evidence.database() as db:
            recovery.preview_authority(db,request_id)
            if not leases.renew_owned(db,request_id,action,owner,7200):raise ValueError('Video revision lease lost')
            row,state=recovery._state(db,request_id);edit=state['vertical_edits'][asset_id]
            if edit['id']!=edit_id or edit['status'] not in {'pending','running'}:return
            audit=recovery._get(db,'vertical-edit:'+edit_id,'vertical_edit')
            if not audit:raise ValueError('Original video revision receipt missing')
            index=edit['index'];original=deepcopy(audit.get('verified_clip') or audit['previous_clip']);rollback=deepcopy(audit['previous_clip']);old_review=deepcopy(audit['previous_review'])
            prior_status=edit['status']
            attempts=db.execute('SELECT attempt_count FROM durable_job_leases WHERE job_id=? AND action=?',(request_id,action)).fetchone()[0]
            if attempts>3:
                edit.update(status='held',error_type='RECOVERY_BUDGET_EXHAUSTED')
                db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(state),request_id));return
            if prior_status=='running':
                current=state['result']['segments'][index]
                if any(current.get(k)!=original.get(k) for k in ('start','end','transcript','candidate_id')):raise ValueError('Interrupted revision speech changed; reconcile first')
                state['result']['segments'][index]=deepcopy(rollback)
            edit['status']='running';admitted=True
            db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(state),request_id))
            exported=recovery._get(db,'vertical-edit:'+edit_id+':export','vertical_export')
            done=recovery._get(db,'vertical-edit:'+edit_id+':success','vertical_success')
        token=recovery._PREVIEW_LEASE.set(dict(request_id=request_id,action=action,owner=owner,deadline=time.monotonic()+900,source_binding=recovery.preview_source_binding(state)))
        if done:
            if done.get('source_binding')!=recovery.preview_source_binding(state):raise ValueError('Retained revision source changed; reconciliation required')
            rendered=done['clip']
        else:
            import main
            output=None
            if exported:
                output=Path(exported['path']);item=exported['ticket']
                if not output.is_file() or hashlib.file_digest(output.open('rb'),'sha256').hexdigest()!=exported['sha256']:raise ValueError('Verified export unavailable; retained receipt reconciliation required')
                if exported['source_binding']!=recovery.preview_source_binding(state):raise ValueError('Source changed; reconciliation required')
                rendered=exported['clip']
            else:
                phase='source_access'
                source=tg._ensure_render_source(request_id,state)
                candidate={**original,'vertical_settings':edit['settings']}
                if edit.get('engine_draft'):candidate['vertical_draft_revision']=evidence.identity(edit['engine_draft'])
                changed=deepcopy(state);changed['result']['segments'][index]=candidate
                phase='boundary_validation'
                from boundary_specification import rebind_vertical_settings,prepare_for_render
                if original.get('boundary_specification_id'):
                    candidate=rebind_vertical_settings(source,original,candidate,changed)
                else:
                    # Historical media without a reusable spec must pass normal validation.
                    with evidence.database() as db:
                        recovery.preview_authority(db,request_id)
                        _,latest=recovery._state(db,request_id);latest['result']['segments'][index]=candidate
                        db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(latest),request_id))
                    candidate=prepare_for_render(request_id,asset_id,candidate,source,changed,'9:16',{},purpose='selected')
                with evidence.database() as db:
                    recovery.preview_authority(db,request_id)
                    _,latest=recovery._state(db,request_id)
                    if latest['vertical_edits'][asset_id]['id']!=edit_id:raise ValueError('Video revision superseded')
                    latest['result']['segments'][index]=candidate
                    db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(latest),request_id))
                candidate['caption_units']=candidate.get('words') or [u for u in state.get('topic_source_segments') or [] if u['end']>candidate['start'] and u['start']<candidate['end']]
                item=(recovery.preview_ticket(request_id,changed,asset_id) if changed.get('preview_first_version')==1 else recovery.ticket(request_id,changed,'short',index))
                output=tg.SOURCE_DIR/('telegram-'+request_id)/'previews'/(recovery.digest(item)+'.mp4');output.parent.mkdir(parents=True,exist_ok=True)
                from clip_completion import render_complete_clip
                with evidence.database() as db:
                    recovery.preview_authority(db,request_id,admission=True)
                    intent=recovery._get(db,'vertical-edit:'+edit_id+':render-intent','vertical_render_intent')
                    if not intent:recovery._put(db,'vertical_render_intent','vertical-edit:'+edit_id+':render-intent',dict(asset_id=asset_id,settings=edit['settings']))
                renderer=main.create_clip_file
                if edit.get('engine_draft'):
                    import autoclip_engine
                    def original_progress(percent):
                        with evidence.database() as db:
                            recovery.preview_authority(db,request_id)
                            _,latest=recovery._state(db,request_id)
                            if latest['vertical_edits'][asset_id]['id']!=edit_id:raise ValueError('Video revision superseded')
                            latest['vertical_edits'][asset_id]['percent']=max(0,min(99,int(percent)))
                            db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(latest),request_id))
                    def original_renderer(video,start,duration,destination):
                        return autoclip_engine.render_revision(video,candidate,destination,edit['engine_draft'],checkpoint=lambda: autoclip_engine.check_authority(request_id),progress=original_progress)
                    renderer=original_renderer
                if intent:
                    proof=output.with_suffix('.framing.json')
                    if not output.is_file() or not proof.is_file() or json.loads(proof.read_text(encoding='utf-8')).get('settings')!=edit['settings']:
                        raise ValueError('Interrupted render outcome uncertain; no duplicate render started')
                    renderer=lambda *args:None  # Independent verification of the existing export.
                phase='render_export'
                rendered=render_complete_clip(source,candidate,output,renderer,'9:16')
                with evidence.database() as db:
                    recovery.preview_authority(db,request_id)
                    recovery._put(db,'vertical_export','vertical-edit:'+edit_id+':export',dict(clip=rendered,path=str(output),ticket=item,sha256=hashlib.file_digest(output.open('rb'),'sha256').hexdigest(),source_binding=recovery.preview_source_binding(state)))
            with evidence.database() as db:recovery.preview_authority(db,request_id)
            phase='media_retention'
            retained=main.upload_clip_to_drive(output,'vertical-'+edit_id+'.mp4',vid_title=tg._state_vid_title(state),verified_clip=rendered)
            rendered={**rendered,'clip_url':retained['clip_url'],'segment_url':retained['clip_url'],'folder_id':retained['folder_id'],'media_receipt_id':retained['media_receipt_id']}
            with evidence.database() as db:
                recovery.preview_authority(db,request_id)
                recovery._put(db,'vertical_success','vertical-edit:'+edit_id+':success',dict(clip=rendered,source_binding=recovery.preview_source_binding(state)))
        phase='state_commit'
        with evidence.database() as db:
            recovery.preview_authority(db,request_id)
            _,latest=recovery._state(db,request_id)
            if latest['vertical_edits'][asset_id]['id']!=edit_id:raise ValueError('Video revision superseded')
            before_pool=deepcopy(latest['result']['segments']);before_pool[index]=rollback
            latest['result']['segments'][index]=rendered
            latest['candidate_reviews'][str(index)]={**(old_review or {}),'status':'rendered','clip_url':rendered['clip_url'],'segment_url':rendered['clip_url']}
            item=(recovery.preview_ticket(request_id,latest,asset_id) if latest.get('preview_first_version')==1 else recovery.ticket(request_id,latest,'short',index))
            recovery._put(db,'preview_success','preview:'+asset_id+':'+item['revision']+':success',dict(ticket=item,clip=rendered))
            checkpoint_key='preview-discovery-checkpoint:'+request_id+':short'
            checkpoint=recovery._get(db,checkpoint_key,'preview_discovery_checkpoint')
            if checkpoint and checkpoint.get('binding')==recovery.preview_source_binding(latest):
                cursor=int(checkpoint.get('cursor') or 0)
                pool=lambda clips:recovery.digest([{k:c.get(k) for k in ('candidate_id','start','end','transcript','boundary_specification_id')} for c in clips[:cursor]])
                if checkpoint.get('pool_revision')==pool(before_pool):
                    revised={**checkpoint,'pool_revision':pool(latest['result']['segments'])}
                    recovery._put(db,'vertical_checkpoint_rebind','vertical-checkpoint:'+edit_id,dict(previous=checkpoint,revised=revised))
                    evidence.record('preview_discovery_checkpoint',checkpoint_key,revised,db=db)
            latest['vertical_edits'][asset_id].update(status='complete',error_type='')
            db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(latest),request_id))
            success=True
        try:__import__('vertical_covers').queue(request_id,asset_id)
        except Exception:__import__('logging').getLogger(__name__).exception('New preview preserved; cover request pending request=%s',request_id)
        if output is not None and output.is_file():
            tg._release_retained_preview_export(request_id,item,rendered,output)
    except Exception as exc:
        error=type(exc).__name__
        if admitted:
            try:
                import traceback
                with evidence.database() as db:
                    if leases.renew_owned(db,request_id,action,owner,7200):
                        failure_id='vertical-edit:'+edit_id+':failure:'+str(attempts)
                        recovery._put(db,'vertical_failure',failure_id,dict(request_id=request_id,asset_id=asset_id,
                            edit_id=edit_id,attempt=attempts,stage=phase,error_type=error,
                            diagnostics=_failure_diagnostics(exc),
                            frames=[dict(file=Path(f.filename).name,function=f.name,line=f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-8:]]))
            except Exception:
                __import__('logging').getLogger(__name__).exception('Vertical failure evidence capture failed request=%s asset=%s',request_id,asset_id)
        __import__('logging').getLogger(__name__).error('Vertical revision held request=%s asset=%s stage=%s error_type=%s',request_id,asset_id,phase,error)
    finally:
        with evidence.database() as db:
            db.execute('BEGIN IMMEDIATE')
            if leases.renew_owned(db,request_id,action,owner,7200) and admitted:
                _,latest=recovery._state(db,request_id);edit=(latest.get('vertical_edits') or {}).get(asset_id,{})
                if edit.get('id')==edit_id and not success:
                    transient=error in {'Timeout','ReadTimeout','ConnectTimeout','ConnectionError','TimeoutError'} and phase in {'source_access','media_retention'} and attempts<3
                    edit.update(status='pending' if transient else 'held',error_type=error,failure_stage=phase,action='Automatic receipt-based recovery pending' if transient else 'Previous media is preserved. Resolve the reported stage before another revision request')
                    if failure_id:edit['failure_evidence_id']=failure_id
                    latest['result']['segments'][edit['index']]=rollback
                    if old_review is None:latest.setdefault('candidate_reviews',{}).pop(str(edit['index']),None)
                    else:latest.setdefault('candidate_reviews',{})[str(edit['index'])]=old_review
                    db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(latest),request_id))
        if token is not None:recovery._PREVIEW_LEASE.reset(token)
        leases.finish(DB_PATH,request_id,action,error,complete=False,owner=owner)
        if source is not None:
            try:tg._purge_expired_local_artifacts(paths={source})
            except Exception:__import__('logging').getLogger(__name__).exception('Existing source cleanup pending request=%s',request_id)


def resume_pending(request_id,state):
    """Resume explicit edits; upgrade held contracts only with linked technical evidence."""
    import telegram_intake as tg
    import production_intelligence as evidence
    from render_recovery import _state
    from durable_jobs import _utc_now
    if any(state.get(k) for k in ('schedule_requested_at','schedule_master','copy_review_completed_at')):return 0
    if not state.get('vertical_edits'):return 0  # Ordinary intake/discovery has no editor work to reconcile.
    resumed=0;recover=[]
    with evidence.database() as db:
        _,latest=_state(db,request_id)
        if any(latest.get(k) for k in ('schedule_requested_at','schedule_master','copy_review_completed_at')):return 0
        for asset,edit in (latest.get('vertical_edits') or {}).items():
            if edit.get('status')=='held':
                saved=(latest.get('autoclip_drafts') or {}).get(asset)
                # Never export unsent edits or revive unknown historical failures.
                if (edit.get('engine_draft') is not None and (not saved or saved.get('draft')!=edit['engine_draft'])):continue
                if _contract_recovery(db,edit,automatic=True,request_id=request_id,asset_id=asset):
                    recover.append((asset,dict(settings=edit['settings'],media_revision=edit['media_revision'],version=edit['version'],**({'engine_draft':edit['engine_draft']} if edit.get('engine_draft') is not None else {}))))
                continue
            if edit.get('status') not in {'pending','running'}:continue
            action='vertical-edit:'+asset+':'+edit['id']
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='durable_job_leases'").fetchone():
                lease=db.execute('SELECT state,lease_until FROM durable_job_leases WHERE job_id=? AND action=?',(request_id,action)).fetchone()
                if lease and lease['state']=='RUNNING' and lease['lease_until']>_utc_now().isoformat():continue
            tg.RENDER_EXECUTOR.submit(run,request_id,asset,edit['id']);resumed+=1
    for asset,body in recover:
        try:admitted=request(request_id,asset,body,automatic_recovery=True)
        except ValueError:
            # Concurrent owner work, frozen media or active discovery wins admission.
            continue
        if admitted.get('status')=='pending':
            tg.RENDER_EXECUTOR.submit(run,request_id,asset,admitted['id']);resumed+=1
    return resumed
