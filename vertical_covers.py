"""Title covers on existing retained media and evidence ledger; no publishing."""
from pathlib import Path
import hashlib,json,tempfile,uuid


def preview_title(state,asset_id,clip):
    """Prefer saved publishing copy, otherwise the selected clip's own title.

    This prepares unselected artwork before editorial approval. Final selection
    still requires the existing exact approved-copy/media/receipt contract.
    """
    draft=next((d for d in state.get('copy_drafts') or [] if d.get('asset_id')==asset_id),{})
    title=draft.get('video_title') or clip.get('title')
    if not isinstance(title,str) or not title.strip():raise ValueError('A transcript-derived Short title is required before preparing its cover')
    return title


def generate(request_id,asset_id):
    import production_intelligence as evidence
    import render_recovery as recovery
    import durable_jobs as leases
    import caption_review_web as web
    from audio_master_handoff import DB_PATH,DATA_DIR
    from batch_progress import copy_frozen
    from caption_checkpoints import editor_revision
    from finished_clip_review import clips
    from google_drive import drive_service
    from googleapiclient.http import MediaFileUpload
    import vertical_engine as engine
    with evidence.database() as db:
        _,state=recovery._state(db,request_id)
    clip=next((c for c in clips(request_id,state) if c['asset_id']==asset_id),None)
    if not clip or clip['format']!='9:16' or not clip['finished']:return
    title=preview_title(state,asset_id,clip)
    if copy_frozen(state,asset_id):return
    binding=dict(request_id=request_id,asset_id=asset_id,media_revision=clip['media_revision'],title=title,title_revision=evidence.identity(title),engine=engine.VERSION)
    options=((state.get('cover_requests') or {}).get(asset_id) or {}).get('cover_options')
    if options is not None:binding['cover_options']=options
    request=(state.get('cover_requests') or {}).get(asset_id) or {}
    source_contract=request.get('source_frame_contract')
    if source_contract:
        from autoclip_cover import SOURCE_FRAME_CONTRACT
        binding.update(source_frame_contract=source_contract,source_sha256=request.get('source_sha256'),clip_range=request.get('clip_range'))
    token=evidence.identity(binding);key='vertical-cover:'+token;owner=uuid.uuid4().hex
    if not leases.claim(DB_PATH,request_id,key,7200,owner=owner):return
    source_lease=None;phase='thumbnail_source_contract'
    try:
        if source_contract and source_contract!=SOURCE_FRAME_CONTRACT:raise ValueError('Unknown cover source contract; reconcile this request before retrying')
        service=drive_service();fields='id,size,md5Checksum,mimeType,trashed,parents,appProperties'
        def fence(db):
            if not leases.renew_owned(db,request_id,key,owner,7200):raise ValueError('Cover lease expired')
            _,current=recovery._state(db,request_id)
            current_clip=next(c for c in clips(request_id,current) if c['asset_id']==asset_id)
            current_title=preview_title(current,asset_id,current_clip)
            if copy_frozen(current,asset_id) or current.get('schedule_requested_at') or ((current.get('cover_requests') or {}).get(asset_id) or {}).get('cover_options')!=binding.get('cover_options') or current_clip['media_revision']!=binding['media_revision'] or evidence.identity(current_title)!=binding['title_revision']:raise ValueError('Cover title/media changed')
            if source_contract:
                request=(current.get('cover_requests') or {}).get(asset_id) or {}
                source=current.get('source_validation') or {}
                if (any(request.get(k)!=binding.get(k) for k in ('source_frame_contract','source_sha256','clip_range'))
                    or source.get('status')!='verified' or source.get('request_id')!=request_id
                    or source.get('source_sha256')!=binding['source_sha256'] or current_clip['bounds']!=binding['clip_range']):
                    raise ValueError('Cover source contract changed; previous artwork and media are preserved')
            return current
        with evidence.database() as db:
            fence(db);receipt=recovery._get(db,key+':success','retained_cover');intent=recovery._get(db,key+':intent','cover_upload_intent')
        if receipt:remote=service.files().get(fileId=receipt['file_id'],fields=fields,supportsAllDrives=True).execute();expected=receipt
        else:
            found=service.files().list(q="trashed=false and appProperties has { key='ripped_cover_receipt' and value='"+token+"' }",fields='files('+fields+'),nextPageToken',pageSize=2,includeItemsFromAllDrives=True,supportsAllDrives=True).execute()
            matches=found.get('files') or []
            if len(matches)>1 or found.get('nextPageToken'):raise ValueError('Conflicting cover receipts')
            if matches:
                if not intent:raise ValueError('Cover intent identity missing')
                expected=intent;remote=matches[0]
            elif intent:raise ValueError('Cover upload outcome uncertain; no duplicate upload started')
            else:
                file_id=__import__('re').search(r'/d/([^/]+)',clip['media_url']).group(1)
                artifact={'drive_file_id':file_id}
                with evidence.database() as db:
                    retained=recovery._get(db,clip.get('media_receipt_id'),'retained_media') if clip.get('media_receipt_id') else None
                if not retained:raise ValueError('Exact media receipt required for cover')
                artifact.update(size=retained['expected']['bytes'],sha256=retained['expected']['output_sha256'])
                output=Path(DATA_DIR)/'review-covers'/(token+'.jpg');output.parent.mkdir(parents=True,exist_ok=True)
                if source_contract:
                    import studio_source
                    phase='thumbnail_source_preparation'
                    prepared=studio_source.prepare(request_id,asset_id,state,purpose='cover')
                    if prepared.get('status')!='completed':raise ValueError('Original footage preparation is active; no alternate frame was used')
                    source_lease=prepared.get('source_lease')
                    with evidence.database() as db:state=fence(db)
                    path,origin=studio_source.frame_context(request_id,state,clip,(options or {}).get('frame_time',.5))
                    if origin['source_sha256']!=binding['source_sha256'] or origin['clip_range']!=binding['clip_range']:raise ValueError('Cover source binding changed')
                    rows=[u for u in state.get('topic_source_segments') or [] if u['end']>clip['bounds'][0] and u['start']<clip['bounds'][1]]
                    def checkpoint():
                        with evidence.database() as db:fence(db)
                    phase='thumbnail_original_render'
                    proof=engine.cover(path,binding['title'],output,options=options,origin=origin,rows=rows,
                        automatic=options is None,approved_media_sha256=artifact['sha256'],checkpoint=checkpoint)
                    if proof.get('source_sha256')!=binding['source_sha256']:raise ValueError('Original source changed during thumbnail generation')
                else:
                    response=web._preview_response(artifact)
                    proof=engine.cover(Path(response.path),binding['title'],output,options=options) if options is not None else engine.cover(Path(response.path),binding['title'],output)
                expected={**binding,'file_id':None,'size':output.stat().st_size,'md5':hashlib.md5(output.read_bytes()).hexdigest(),'sha256':proof['sha256'],'folder_id':retained['expected']['folder_id'],**({'source_frame':proof['source_frame']} if source_contract else {})}
                expected['render_proof']={k:proof[k] for k in ('engine','recipe','requested_recipe','layout','painter','thumbnail_text_sha256','title_sha256','media_sha256','source_sha256','sha256','focus_centre','focus_basis','font_basis','applied_palette') if k in proof}
                with evidence.database() as db:
                    fence(db)
                    if recovery._get(db,key+':intent','cover_upload_intent'):raise ValueError('Cover upload already admitted')
                    recovery._put(db,'cover_upload_intent',key+':intent',expected)
                phase='thumbnail_retention_upload'
                uploaded=service.files().create(body={'name':'cover-'+token+'.jpg','parents':[expected['folder_id']],'appProperties':{'ripped_cover_receipt':token}},media_body=MediaFileUpload(str(output),mimetype='image/jpeg',resumable=True),fields='id',supportsAllDrives=True).execute()
                remote=service.files().get(fileId=uploaded['id'],fields=fields,supportsAllDrives=True).execute()
        if remote.get('trashed') or remote.get('mimeType')!='image/jpeg' or str(remote.get('size'))!=str(expected['size']) or remote.get('md5Checksum')!=expected['md5'] or expected['folder_id'] not in remote.get('parents',[]) or remote.get('appProperties',{}).get('ripped_cover_receipt')!=token:raise ValueError('Cover retention identity changed')
        result={**expected,'file_id':remote['id'],'receipt_id':key+':success'}
        with evidence.database() as db:
            current=fence(db);recovery._put(db,'retained_cover',key+':success',result)
            current.setdefault('vertical_covers',{})[asset_id]=result
            current.setdefault('cover_requests',{})[asset_id]=dict(status='complete',title_revision=binding['title_revision'],media_revision=binding['media_revision'])
            db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(current),request_id))
        leases.finish(DB_PATH,request_id,key,complete=True,owner=owner)
    except Exception as exc:
        with evidence.database() as db:
            db.execute('BEGIN IMMEDIATE')
            if leases.renew_owned(db,request_id,key,owner,7200):
                _,current=recovery._state(db,request_id)
                pending=(current.get('cover_requests') or {}).get(asset_id,{})
                if pending.get('title_revision')==binding['title_revision'] and pending.get('media_revision')==binding['media_revision'] and pending.get('cover_options')==binding.get('cover_options'):
                    from vertical_edits import _failure_diagnostics
                    diagnostics=_failure_diagnostics(exc) or dict(category='COVER_PREPARATION_HELD',stage=phase,retryable=False)
                    failure_id=key+':failure:'+owner
                    recovery._put(db,'vertical_cover_failure',failure_id,dict(request_id=request_id,asset_id=asset_id,
                        media_revision=binding['media_revision'],title_revision=binding['title_revision'],
                        source_frame_contract=source_contract,error_type=type(exc).__name__,stage=phase,diagnostics=diagnostics))
                    pending.update(status='held',error_type=type(exc).__name__,failure_stage=phase,
                        failure_evidence_id=failure_id,diagnostics=diagnostics,
                        action='Thumbnail preparation needs reconciliation. Your existing video, artwork and saved changes are preserved.')
                db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(current),request_id))
        leases.finish(DB_PATH,request_id,key,type(exc).__name__,owner=owner)
        __import__('logging').getLogger(__name__).error('Cover generation held request=%s asset=%s error_type=%s',request_id,asset_id,type(exc).__name__)
    finally:
        if source_lease:leases.finish(DB_PATH,request_id,source_lease['action'],owner=source_lease['owner'])  # Reusable source resource, not a completed cover job.


def queue(request_id,asset_id,body=None):
    import production_intelligence as evidence
    import render_recovery as recovery
    import telegram_intake as tg
    from batch_progress import copy_frozen
    with evidence.database() as db:
        db.execute('BEGIN IMMEDIATE');_,state=recovery._state(db,request_id)
        if copy_frozen(state,asset_id) or state.get('schedule_requested_at'):raise ValueError('Submitted metadata is frozen; the retained current cover remains available')
        from finished_clip_review import clips
        actual=next((c for c in clips(request_id,state) if c['asset_id']==asset_id and c['finished']),None)
        if not actual or actual['format']!='9:16':raise ValueError('A verified playable Short is required')
        title=preview_title(state,asset_id,actual)
        options=None
        if body:
            if not isinstance(body,dict) or set(body)-{'options','media_revision','video_title'}:raise ValueError('Unsupported thumbnail request')
            if body.get('media_revision')!=actual['media_revision'] or body.get('video_title')!=title:raise ValueError('Saved title or media changed; refresh before generating')
            from vertical_engine import cover_options
            options=cover_options(body.get('options'),title,float(actual['bounds'][1])-float(actual['bounds'][0]))
        pending=(state.get('cover_requests') or {}).get(asset_id) or {}
        if pending.get('status') in {'pending','running'}:
            if pending.get('cover_options')==options and pending.get('media_revision')==actual['media_revision'] and pending.get('title_revision')==evidence.identity(title) and (not pending.get('source_frame_contract') or pending.get('source_sha256')==(state.get('source_validation') or {}).get('source_sha256') and pending.get('clip_range')==actual['bounds']):return 'cover_requested'
            raise ValueError('A thumbnail request is pending; reconcile it before another request')
        cover=(state.get('vertical_covers') or {}).get(asset_id) or {}
        from autoclip_cover import SOURCE_FRAME_CONTRACT
        if cover.get('source_frame_contract')==SOURCE_FRAME_CONTRACT and cover.get('title_revision')==evidence.identity(title) and cover.get('media_revision')==actual['media_revision'] and cover.get('cover_options')==options:return 'already_available'
        state.setdefault('cover_requests',{})[asset_id]=dict(status='pending',title_revision=evidence.identity(title),media_revision=actual['media_revision'])
        proof=state.get('source_validation') or {}
        if not __import__('re').fullmatch('[0-9a-f]{64}',str(proof.get('source_sha256') or '')):raise ValueError('Verified original source identity is required for a new thumbnail; existing artwork is preserved')
        state['cover_requests'][asset_id].update(source_frame_contract=SOURCE_FRAME_CONTRACT,source_sha256=proof['source_sha256'],clip_range=actual['bounds'])
        if options is not None:state['cover_requests'][asset_id]['cover_options']=options
        db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(state),request_id))
    tg.RENDER_EXECUTOR.submit(generate,request_id,asset_id)
    return 'cover_requested'


def resume_pending(request_id,state):
    import telegram_intake as tg
    for asset,request in (state.get('cover_requests') or {}).items():
        if request.get('status')=='pending':tg.RENDER_EXECUTOR.submit(generate,request_id,asset)


def selected_cover(request_id,state,draft,receipt_id,*,db=None):
    """Validate an explicit owner selection against existing immutable receipts."""
    if not receipt_id:return None
    from contextlib import nullcontext
    import production_intelligence as evidence
    import render_recovery as recovery
    from finished_clip_review import clips
    asset=draft.get('asset_id')
    clip=next((c for c in clips(request_id,state) if c['asset_id']==asset and c['finished']),None)
    with (nullcontext(db) if db is not None else evidence.database()) as connection:
        cover=recovery._get(connection,receipt_id,'retained_cover')
    if (not cover or not clip or draft.get('asset_type')!='9:16_SHORT' or cover.get('request_id')!=request_id
            or cover.get('asset_id')!=asset or cover.get('media_revision')!=clip['media_revision']
            or cover.get('title_revision')!=evidence.identity(draft.get('video_title'))):
        raise ValueError('This cover does not match the saved title and current video. Save the title, generate/view its cover, then select it.')
    return dict(version=1,receipt_id=receipt_id,file_url='https://drive.google.com/file/d/'+cover['file_id']+'/view',
                sha256=cover['sha256'],size=cover['size'],title=draft['video_title'],media_revision=clip['media_revision'])
