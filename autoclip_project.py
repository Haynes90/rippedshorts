"""AutoClip workspace projection over Ripped's existing SQLite revision ledger."""
import copy,json,hashlib
from datetime import datetime,timezone
from urllib.parse import quote
import autoclip_draft

def view(rid,state,asset,token,readonly=False):
    import studio_editor
    data=studio_editor.data(rid,state,asset,token,readonly=readonly)
    saved=(state.get('autoclip_drafts') or {}).get(asset)
    draft=copy.deepcopy(saved['draft']) if saved else autoclip_draft.initial(data)
    jobs=[];edit=(state.get('vertical_edits') or {}).get(asset) or {}
    original_id='media-'+data['media_revision'];original_revision=1
    if edit.get('status')=='complete' and edit.get('engine_draft'):
        original_id=edit['id'];original_revision=edit['engine_draft']['revision']
    elif edit.get('engine_draft') and data.get('media_receipt_id'):
        # A newer pending/failed edit must not relabel the current completed
        # original-engine export V1. Resolve its immutable success/audit pair.
        import production_intelligence as evidence
        from render_recovery import _get
        with evidence.database() as db:
            rows=db.execute("SELECT record_id,payload FROM intelligence_records WHERE kind='vertical_success' AND json_extract(payload,'$.clip.media_receipt_id')=? LIMIT 2",(data['media_receipt_id'],)).fetchall()
            for row in rows:
                audit=_get(db,row['record_id'].removesuffix(':success'),'vertical_edit')
                prior=(audit or {}).get('edit') or {}
                if audit and audit.get('request_id')==rid and audit.get('asset_id')==asset and prior.get('engine_draft'):
                    original_id=prior['id'];original_revision=prior['engine_draft']['revision'];break
    jobs.append(dict(job_id=original_id,draft_id='draft',title=data['title'],revision=original_revision,status='completed',percent=100,created_at='',result=dict(width=(data.get('media_geometry') or {}).get('width',1080),height=(data.get('media_geometry') or {}).get('height',1920),duration=(data.get('media_geometry') or {}).get('duration',data['duration']),canonical_duration=data['duration'],geometry_basis='verified_export' if data.get('media_geometry') else 'legacy_nominal_canvas',**{k:v for k,v in (data.get('media_geometry') or {}).items() if k in {'sample_aspect_ratio','display_aspect_ratio'}},warnings=[]),preview_timeline=[[data['start'],data['end'],0.]]))
    if edit.get('engine_draft') and edit.get('id')!=original_id:
        jobs.insert(0,dict(job_id=edit['id'],draft_id='draft',title=edit['engine_draft']['title'],revision=edit['engine_draft']['revision'],status={'pending':'queued','running':'running','held':'failed','complete':'completed'}.get(edit['status'],'failed'),percent=100 if edit['status'] in {'complete','held'} else int(edit.get('percent',0)),created_at=edit.get('created_at',''),error=edit.get('action') if edit.get('status')=='held' else None))
    if saved and saved['media_revision']!=data['media_revision']:
        if not (edit.get('status')=='complete' and edit.get('engine_draft') and saved['draft']['revision']>=edit['engine_draft']['revision']):
            raise ValueError('Media changed outside this draft. Reconcile the saved draft before editing.')
    return data,dict(drafts=[draft],events=[],jobs=jobs,analysis=None,ripped_source_available=bool(data['source_url']),ripped_caption_contract=caption_contract(draft),ripped_save_receipt=(saved or {}).get('request_key'))

def save(rid,asset,body,token,request_key=None):
    import production_intelligence as evidence
    from render_recovery import _state
    with evidence.database() as db:
        db.execute('BEGIN IMMEDIATE');_,state=_state(db,rid)
        data,workspace=view(rid,state,asset,token)
        if data['frozen']:raise ValueError('Submitted media is frozen')
        current=workspace['drafts'][0];submitted_digest=evidence.identity(body)
        receipt_key='autoclip-save:'+rid+':'+asset+':'+request_key if request_key else None
        from render_recovery import _get
        receipt=_get(db,receipt_key,'autoclip_save_receipt') if receipt_key else None
        if receipt:
            if (receipt.get('request_id')!=rid or receipt.get('asset_id')!=asset
                or receipt.get('submitted_digest')!=submitted_digest):raise ValueError('Save correlation identity was reused or lacks retained evidence; saved work is preserved')
            if receipt.get('media_revision')!=data['media_revision'] or receipt.get('caption_binding')!=data.get('caption_binding'):
                raise ValueError('The save receipt belongs to changed media or source evidence; reconcile the current draft')
            return current  # A superseded acknowledgement never restores older content.
        def retain_receipt(draft):
            if receipt_key:
                evidence.record('autoclip_save_receipt',receipt_key,dict(request_id=rid,asset_id=asset,
                    draft_revision=draft['revision'],media_revision=data['media_revision'],
                    submitted_digest=submitted_digest,caption_binding=data.get('caption_binding')),db=db)
        incoming=data
        if body.get('ripped_caption_projection','legacy-segments-v1')!=data.get('caption_projection','legacy-segments-v1'):
            if body.get('ripped_caption_projection','legacy-segments-v1')!='legacy-segments-v1':raise ValueError('Unknown caption projection transition')
            import studio_editor
            incoming=studio_editor.data(rid,state,asset,token,caption_projection='legacy-segments-v1')
        proposed=autoclip_draft.validate(body,incoming)
        if incoming is not data:proposed=autoclip_draft.validate(autoclip_draft.reproject_captions(proposed,incoming,data),data)
        if data.get('caption_projection','legacy-segments-v1')!='measured-words-v2' and proposed['subtitles'] and proposed['packaging']['captions_enabled']:
            import studio_editor
            canonical=studio_editor.data(rid,state,asset,token,caption_projection='measured-words-v2')
            proposed=autoclip_draft.validate(autoclip_draft.reproject_captions(proposed,data,canonical),canonical)
        content=lambda value:{k:v for k,v in value.items() if k not in {'revision','updated_at'}}
        # Validate/canonicalize both sides before checking a lost save acknowledgement.
        existing=autoclip_draft.validate(current,data)
        if content(proposed)==content(existing):
            if request_key:
                retain_receipt(current)
                state.setdefault('autoclip_drafts',{})[asset]=dict(media_revision=data['media_revision'],draft=current,request_key=request_key,submitted_digest=submitted_digest)
                db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(state),rid))
            return current
        if body.get('revision')!=current['revision']:raise ValueError('Draft changed in another editor. Your local edits are retained; reconcile before saving.')
        proposed.update(revision=current['revision']+1,updated_at=datetime.now(timezone.utc).isoformat())
        retain_receipt(proposed)
        evidence.record('autoclip_draft','autoclip-draft:'+rid+':'+asset+':'+str(proposed['revision']),dict(request_id=rid,asset_id=asset,media_revision=data['media_revision'],draft=proposed),db=db)
        state.setdefault('autoclip_drafts',{})[asset]=dict(media_revision=data['media_revision'],draft=proposed,request_key=request_key,submitted_digest=submitted_digest)
        db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(state),rid))
        return proposed

def submit(rid,asset,body,token):
    import production_intelligence as evidence,vertical_edits
    from render_recovery import _state
    with evidence.database() as db:_,state=_state(db,rid)
    data,workspace=view(rid,state,asset,token);draft=workspace['drafts'][0]
    if draft['subtitles'] and draft['packaging']['captions_enabled'] and draft.get('ripped_caption_projection')!='measured-words-v2':raise ValueError('Save the editing draft to reconcile measured captions before rendering; your current video is preserved')
    if body.get('clean_source') or body.get('draft_id')!='draft' or body.get('revision')!=draft['revision'] or body.get('snapshot')!=draft:raise ValueError('Save and reconcile the exact edited draft before rendering')
    result=vertical_edits.request(rid,asset,dict(media_revision=data['media_revision'],version=data['edit_version'],settings=autoclip_draft.settings(draft,data),engine_draft=draft))
    prior=(state.get('vertical_edits') or {}).get(asset) or {}
    admitted=result.get('id')!=prior.get('id') or (prior.get('status')=='held' and result.get('status')=='pending')
    return dict(admitted=admitted,job_id=result['id'],draft_id='draft',title=draft['title'],revision=draft['revision'],status={'pending':'queued','running':'running','complete':'completed','already_current':'completed'}.get(result['status'],'failed'),percent=0,created_at=result.get('created_at',''))

def verified_draft(rid,state,asset,data,workspace,db):
    """Compare rendering with the actual completed export, never a held draft."""
    from render_recovery import _get
    job=workspace['jobs'][-1]['job_id']
    if not job.startswith('media-'):
        audit=_get(db,'vertical-edit:'+job,'vertical_edit')
        done=_get(db,'vertical-edit:'+job+':success','vertical_success')
        if (not audit or audit.get('request_id')!=rid or audit.get('asset_id')!=asset
                or not done or done['clip'].get('media_receipt_id')!=data['media_receipt_id']):
            raise ValueError('The completed export identity requires reconciliation before another render')
        import studio_editor
        snapshot=audit['edit']['engine_draft']
        verified=studio_editor.data(rid,state,asset,'internal',verified_media=True,caption_projection=snapshot.get('ripped_caption_projection','legacy-segments-v1'))
        return autoclip_draft.validate(snapshot,verified)
    import studio_editor
    verified=studio_editor.data(rid,state,asset,'internal',verified_media=True)
    return autoclip_draft.validate(autoclip_draft.initial(verified),verified)


def retained_export(rid,state,asset,job_id):
    """Resolve only this asset's current or exact historical immutable receipt."""
    import production_intelligence as evidence
    from render_recovery import _get
    from finished_clip_review import clips
    current=next((c for c in clips(rid,state) if c['asset_id']==asset and c['finished'] and c['format']=='9:16'),None)
    if not current:raise ValueError('Verified vertical media unavailable')
    clip=current
    if job_id!='media-'+current['media_revision']:
        with evidence.database() as db:
            if job_id.startswith('media-'):
                rows=db.execute("SELECT payload FROM intelligence_records WHERE kind='vertical_edit' AND json_extract(payload,'$.request_id')=? AND json_extract(payload,'$.asset_id')=?",(rid,asset)).fetchall()
                prior=next((json.loads(row['payload']) for row in rows if json.loads(row['payload']).get('edit',{}).get('media_revision')==job_id[6:]),None)
                if not prior:raise ValueError('Historical revision identity is unavailable')
                previous=prior.get('verified_clip') or prior['previous_clip'];receipt=_get(db,previous.get('media_receipt_id'),'retained_media')
                if not receipt:raise ValueError('Historical media retention receipt unavailable')
                return dict(drive_file_id=receipt['remote']['clip_id'],size=receipt['expected']['bytes'],sha256=receipt['expected']['output_sha256'],vertical_playback=True)
            audit=_get(db,'vertical-edit:'+job_id,'vertical_edit')
            done=_get(db,'vertical-edit:'+job_id+':success','vertical_success')
        if not audit or audit.get('request_id')!=rid or audit.get('asset_id')!=asset or not done:raise ValueError('This exact completed revision is unavailable')
        clip=done['clip']
    receipt_id=clip.get('media_receipt_id')
    with evidence.database() as db:receipt=_get(db,receipt_id,'retained_media') if receipt_id else None
    if not receipt:raise ValueError('Immutable retained media receipt is required')
    return dict(drive_file_id=receipt['remote']['clip_id'],size=receipt['expected']['bytes'],sha256=receipt['expected']['output_sha256'],vertical_playback=True)

def config(rid,state,asset,token,readonly=False):
    data,workspace=view(rid,state,asset,token,readonly)
    return dict(sourceAvailable=bool(data['source_url']),captionContract=workspace['ripped_caption_contract'],base='/api/ripped-shorts/review/'+quote(token,safe='')+'/clip/'+quote(asset,safe=':')+'/engine',scope=hashlib.sha256((rid+':'+asset).encode()).hexdigest()[:32],exportId=workspace['jobs'][0]['job_id'],readonly=readonly,frozen=data['frozen'])


def caption_contract(draft):
    import importlib,re
    from autoclip_components.engine_imports import install,PREFIX
    install();models=importlib.import_module(PREFIX+'.services.studio.models');painter=importlib.import_module(PREFIX+'.services.studio.packaging_render')
    model=models.Draft.model_validate({k:v for k,v in draft.items() if not k.startswith('ripped_')});positions={};sizes={}
    for preset in ('upper','bottom','lower'):
        app={**(draft.get('caption_appearance') or {}),'position_preset':preset}
        ass=painter.scene_ass(model.packaging.model_copy(update={'captions_enabled':True}),model.scenes,0,layout=model.layout,caption_appearance=app)
        match=re.search(r'Dialogue: .*?,Caption,.*?\\pos\(\d+,(\d+)\)',ass)
        if match:positions[preset]=round((1920-int(match[1]))/1920*100,5)
    for preset in ('small','medium','large'):
        header=painter._header(caption_appearance={**(draft.get('caption_appearance') or {}),'size_preset':preset})
        sizes[preset]=float(re.search(r'Style: Caption,[^,]*,([\d.]+),',header)[1])
    return dict(positions=positions,sizes=sizes)
