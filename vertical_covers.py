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
    token=evidence.identity(binding);key='vertical-cover:'+token;owner=uuid.uuid4().hex
    if not leases.claim(DB_PATH,request_id,key,7200,owner=owner):return
    try:
        service=drive_service();fields='id,size,md5Checksum,mimeType,trashed,parents,appProperties'
        def fence(db):
            if not leases.renew_owned(db,request_id,key,owner,7200):raise ValueError('Cover lease expired')
            _,current=recovery._state(db,request_id)
            current_clip=next(c for c in clips(request_id,current) if c['asset_id']==asset_id)
            current_title=preview_title(current,asset_id,current_clip)
            if copy_frozen(current,asset_id) or current.get('schedule_requested_at') or ((current.get('cover_requests') or {}).get(asset_id) or {}).get('cover_options')!=binding.get('cover_options') or current_clip['media_revision']!=binding['media_revision'] or evidence.identity(current_title)!=binding['title_revision']:raise ValueError('Cover title/media changed')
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
                response=web._preview_response(artifact)
                output=Path(DATA_DIR)/'review-covers'/(token+'.jpg');output.parent.mkdir(parents=True,exist_ok=True)
                proof=engine.cover(Path(response.path),binding['title'],output,options=options) if options is not None else engine.cover(Path(response.path),binding['title'],output)
                expected={**binding,'file_id':None,'size':output.stat().st_size,'md5':hashlib.md5(output.read_bytes()).hexdigest(),'sha256':proof['sha256'],'folder_id':retained['expected']['folder_id']}
                with evidence.database() as db:
                    fence(db)
                    if recovery._get(db,key+':intent','cover_upload_intent'):raise ValueError('Cover upload already admitted')
                    recovery._put(db,'cover_upload_intent',key+':intent',expected)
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
                    pending.update(status='held',error_type=type(exc).__name__)
                db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(current),request_id))
        leases.finish(DB_PATH,request_id,key,type(exc).__name__,owner=owner)
        __import__('logging').getLogger(__name__).error('Cover generation held request=%s asset=%s error_type=%s',request_id,asset_id,type(exc).__name__)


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
            if pending.get('cover_options')==options and pending.get('media_revision')==actual['media_revision'] and pending.get('title_revision')==evidence.identity(title):return 'cover_requested'
            raise ValueError('A thumbnail request is pending; reconcile it before another request')
        cover=(state.get('vertical_covers') or {}).get(asset_id) or {}
        if cover.get('title_revision')==evidence.identity(title) and cover.get('media_revision')==actual['media_revision'] and cover.get('cover_options')==options:return 'already_available'
        state.setdefault('cover_requests',{})[asset_id]=dict(status='pending',title_revision=evidence.identity(title),media_revision=actual['media_revision'])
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
