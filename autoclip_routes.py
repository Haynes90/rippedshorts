"""Existing authenticated review gateway for the directly embedded AutoClip editor."""
import json,math,re,subprocess,hashlib
from pathlib import Path
from urllib.parse import urlparse,parse_qs
from fastapi import APIRouter,Request,HTTPException,BackgroundTasks
from fastapi.responses import HTMLResponse,Response,FileResponse,JSONResponse
import autoclip_project as project
from clip_completion import CompletionReviewRequired
router=APIRouter()
PREFIX='/api/ripped-shorts/review/{token}/clip/{asset_id}/engine'

def context(token,asset,write=False):
    import caption_review_web as web
    session=web._session(token);rid=str(session['request_id']);state=json.loads(web._request_row(rid)['state_json'])
    if write and session['purpose']=='technical_validation':raise HTTPException(403,'Technical validation cannot submit owner edits')
    try:data,workspace=project.view(rid,state,asset,token,session['purpose']=='technical_validation')
    except CompletionReviewRequired:raise HTTPException(409,'Caption timing evidence needs reconciliation. Your existing video and saved changes are preserved.')
    except (ValueError,StopIteration) as exc:raise HTTPException(409,str(exc) or 'Verified Short unavailable')
    if write and data['frozen']:raise HTTPException(409,'Submitted media is frozen')
    return rid,state,data,workspace,session

@router.get(PREFIX)
def editor(token:str,asset_id:str):
    rid,state,data,workspace,session=context(token,asset_id)
    config=json.dumps(project.config(rid,state,asset_id,token,session['purpose']=='technical_validation')).replace('<','\\u003c')
    return HTMLResponse('<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="stylesheet" href="/api/ripped-shorts/studio/engine.css"><div id="engine-root"></div><script type="application/json" id="engine-config">'+config+'</script><script src="/api/ripped-shorts/studio/engine.js"></script>',headers={'Cache-Control':'private, no-store','Referrer-Policy':'no-referrer','Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'self'"})

@router.get(PREFIX+'/{operation:path}')
def read(token:str,asset_id:str,operation:str,request:Request):
    import caption_review_web as web
    rid,state,data,workspace,session=context(token,asset_id)
    scope=hashlib.sha256((rid+':'+asset_id).encode()).hexdigest()[:32]
    if operation.startswith('publish/covers/'+scope+'/'):operation='publish/covers/asset/'+operation[len('publish/covers/'+scope+'/'):]
    cover_match=re.fullmatch(r'publish/covers/asset/clips/studio-([A-Za-z0-9_-]+)(?:/file)?',operation)
    if cover_match and cover_match[1] not in {job['job_id'] for job in workspace['jobs'] if job['status']=='completed' and job['job_id']==workspace['jobs'][-1]['job_id']}:
        raise HTTPException(409,'Thumbnail media revision changed; select the current completed export')
    if operation=='studio/asset':return workspace
    if operation=='studio/asset/subtitle-evidence':
        try:return JSONResponse(__import__('studio_editor').caption_evidence(rid,state,asset_id),headers={'Cache-Control':'private, no-store','Referrer-Policy':'no-referrer'})
        except ValueError as exc:raise HTTPException(409,str(exc))
    if operation=='studio/asset/subtitles':return dict(cues=[dict(start=data['start']+c['start'],end=data['start']+c['end'],text=c['text'],source_page_id=c['id']) for c in data['cues']],line_limit=24)
    if operation=='studio/framing/status':return dict(status='installed',progress=100,message='Existing configured framing runtime',size_mb=0)
    if operation=='studio/asset/source-preview':return __import__('studio_source').status(rid,asset_id,data)
    if operation=='studio/asset/source':
        if not data['source_url']:raise HTTPException(409,'Retained full source unavailable; no download started')
        revision=parse_qs(urlparse(data['source_url']).query)['revision'][0]
        return web.candidate_source_media(token,asset_id,revision)
    match=re.fullmatch(r'studio/asset/exports/([A-Za-z0-9_-]{1,96})/video',operation)
    if match:
        try:return web._preview_response(project.retained_export(rid,state,asset_id,match[1]))
        except ValueError as exc:raise HTTPException(409,str(exc))
    if operation=='studio/asset/frame':
        try:at=float(request.query_params.get('at','0'))
        except ValueError:raise HTTPException(409,'Choose a finite frame time inside the verified export')
        if not math.isfinite(at) or not 0<=at<=data['duration']:raise HTTPException(409,'Choose a frame inside the verified export')
        from autoclip_components.cover_frame import extract_frame_jpeg,CoverError
        from finished_clip_review import clips
        from studio_source import frame_context
        try:
            clip=next(c for c in clips(rid,state) if c['asset_id']==asset_id and c['finished'])
            path,origin=frame_context(rid,state,clip,at)
            return Response(extract_frame_jpeg(path,at_sec=origin['source_timestamp_sec'],max_width=480,strict=True),media_type='image/jpeg',headers={'Cache-Control':'private, no-store'})
        except (ValueError,CoverError) as exc:raise HTTPException(409,str(exc))
    if operation=='publish/covers/config':return dict(enabled=False,configured=False,allow_send_frame=False,design_mode='crop_grade_text_only')
    if operation=='publish/covers/confirmation':return dict(ready=data['cover_ready'],cover_url=data['cover_url'])
    if re.fullmatch(r'publish/covers/asset/clips/studio-[A-Za-z0-9_-]+/file',operation):return web.retained_title_cover(token,asset_id)
    if re.fullmatch(r'publish/covers/asset/clips/studio-[A-Za-z0-9_-]+',operation):
        return dict(ok=data['cover_ready'],headline=data['cover']['title_text'],candidate_times=[min(data['duration']-.05,data['duration']*x) for x in (.1,.3,.5,.7,.9)],frame_locked=False,options=dict(mode='crop_grade_text_only',recipe=data['cover'].get('recipe','auto'),frame_time=data['cover']['frame_time'],layout=data['cover'].get('layout','overlay')))
    if operation.startswith('publish/covers/jobs/'):
        pending=data.get('cover_request') or {};return dict(status={'pending':'queued','running':'running','complete':'completed','held':'failed'}.get(pending.get('status'),'completed' if data['cover_ready'] else 'failed'),error=pending.get('action') or pending.get('error_type',''))
    raise HTTPException(404,'This editor operation is not enabled')

@router.api_route(PREFIX+'/{operation:path}',methods=['POST','PUT'])
async def write(token:str,asset_id:str,operation:str,request:Request,background_tasks:BackgroundTasks):
    rid,state,data,workspace,session=context(token,asset_id,True)
    raw=await request.body()
    if len(raw)>512*1024:raise HTTPException(413,'Editor draft exceeds the bounded contract')
    try:body=json.loads(raw or '{}')
    except (ValueError,UnicodeDecodeError):raise HTTPException(409,'Editor request must contain a JSON object')
    if not isinstance(body,dict):raise HTTPException(409,'Editor request must contain a JSON object')
    scope=hashlib.sha256((rid+':'+asset_id).encode()).hexdigest()[:32]
    if operation.startswith('publish/covers/'+scope+'/'):operation='publish/covers/asset/'+operation[len('publish/covers/'+scope+'/'):]
    cover_match=re.fullmatch(r'publish/covers/asset/clips/studio-([A-Za-z0-9_-]+)',operation)
    if cover_match and cover_match[1]!=workspace['jobs'][-1]['job_id']:raise HTTPException(409,'Thumbnail media revision changed; select the current completed export')
    try:
        if operation=='studio/asset/source-preview' and request.method=='POST':
            from starlette.concurrency import run_in_threadpool
            return await run_in_threadpool(__import__('studio_source').prepare,rid,asset_id,state)
        if operation=='studio/asset/draft' and request.method=='PUT':
            key=body.get('request_key') if isinstance(body,dict) else None
            if key is not None and (not isinstance(key,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,96}',key)):raise ValueError('Invalid save correlation identity')
            return project.save(rid,asset_id,body.get('draft',body),token,request_key=key)
        if operation=='studio/asset/export' and request.method=='POST':
            result=project.submit(rid,asset_id,body,token)
            if result['status']=='queued' and result.pop('admitted',False):
                import telegram_intake,vertical_edits
                background_tasks.add_task(telegram_intake.RENDER_EXECUTOR.submit,vertical_edits.run,rid,asset_id,result['job_id'])
            return result
        if operation=='studio/asset/auto-frame':
            import autoclip_draft,autoclip_engine
            draft=autoclip_draft.validate(body,data)
            if not data['source_url']:raise ValueError('Retained source is unavailable; no download started')
            import caption_review_web as web
            revision=parse_qs(urlparse(data['source_url']).query)['revision'][0];source=web.candidate_source_media(token,asset_id,revision)
            from starlette.concurrency import run_in_threadpool
            return await run_in_threadpool(autoclip_engine.auto_frame,Path(source.path),draft)
        if operation=='studio/asset/title-preview':raise ValueError('On-screen title effects remain deferred; independent Shorts publishing titles are preserved')
        if operation=='publish/covers/confirm':return dict(confirm_in_review=True)
        if re.fullmatch(r'publish/covers/asset/clips/studio-[A-Za-z0-9_-]+',operation):
            design=body.get('design') or {}
            if design.get('mode','crop_grade_text_only')!='crop_grade_text_only' or body.get('allow_reference_once'):raise ValueError('External image providers are disabled. Use local frame layout.')
            import vertical_covers
            options=dict(frame_time=design.get('frame_time',data['cover']['frame_time']),title_text=body.get('title') or data['title'],style='card',recipe=design.get('recipe','auto'),layout=design.get('layout','overlay'))
            result=vertical_covers.queue(rid,asset_id,dict(media_revision=data['media_revision'],video_title=data['title'],options=options))
            return dict(job_id='current',status='queued',ok=result=='already_available')
        raise HTTPException(404,'This editor operation is not enabled')
    except CompletionReviewRequired:raise HTTPException(409,'Caption timing evidence needs reconciliation. Your existing video and saved changes are preserved.')
    except (ValueError,TypeError,KeyError) as exc:raise HTTPException(409,str(exc))
