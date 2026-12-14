"""Editorial and framing sections of the existing review portal."""
import html
import json
from urllib.parse import quote


FINISHED_REVIEW_SCRIPT = r'''<script>
const clipSaves=new Map();
async function saveVideoSettings(button){
 const editor=button.closest('[data-video-editor]'),card=button.closest('[data-asset]'),status=editor.querySelector('[data-video-status]');
 if(button.disabled)return;button.disabled=true;
 const settings={mode:editor.querySelector('[data-video-mode]').value,speaker:editor.querySelector('[data-video-speaker]').value,captions:editor.querySelector('[data-video-captions]').checked,style:{...JSON.parse(editor.dataset.videoStyleSettings||'{}'),color_preset:editor.querySelector('[data-video-style]').value}};
 const body={settings,media_revision:card.dataset.mediaRevision,version:Number(editor.dataset.editVersion)};
 const key='ripped-video:'+TOKEN+':'+card.dataset.asset+':'+card.dataset.mediaRevision;
 try{localStorage.setItem(key,JSON.stringify(body));}catch(_){}
 try{
  status.textContent='Saving video revision request…';
  const response=await fetch('/api/ripped-shorts/review/'+TOKEN+'/clip/'+encodeURIComponent(card.dataset.asset)+'/video-settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const result=await response.json();if(!response.ok)throw new Error(result.detail||'HTTP '+response.status);
  editor.dataset.editVersion=result.video_edit.version;
  status.textContent='Saved revision request: '+result.video_edit.status+'. Your existing preview and review history are preserved. Refresh after processing to review the new media.';
  try{localStorage.removeItem(key);}catch(_){}
 }catch(error){
  try{
   const data=await readClipReview(),saved=data.clips.find(c=>c.asset_id===card.dataset.asset)?.vertical_edit;
   if(saved&&saved.media_revision===body.media_revision&&saved.settings.mode===settings.mode&&saved.settings.speaker===settings.speaker&&saved.settings.captions===settings.captions&&saved.settings.style.color_preset===settings.style.color_preset){editor.dataset.editVersion=saved.version;status.textContent='Saved request reconciled: '+saved.status+'. No duplicate revision submitted.';return;}
  }catch(_){}
  status.textContent='Save not confirmed: '+error.message+'. Your settings remain here. Check current processing status before retrying.';
 }finally{button.disabled=false;}
}

function clipParts(asset){
 const key=asset.replaceAll(':','-'),card=document.getElementById('clip-'+key);
 if(!card)return {card:null};
 return {card,status:document.getElementById('clip-status-'+key),video:card.querySelector('video'),
  playback:document.getElementById('clip-playback-'+key),framing:document.getElementById('clip-framing-'+key),
  reason:document.getElementById('clip-reason-'+key),feedback:document.getElementById('clip-feedback-'+key),edit:document.getElementById('clip-edit-'+key)};
}
function clipDraftKey(card){return 'ripped-clip:'+TOKEN+':'+card.dataset.asset+':'+card.dataset.mediaRevision;}
function clipStored(card){
 let draft={};try{draft=JSON.parse(localStorage.getItem(clipDraftKey(card))||'{}');}catch(_){}
 if(Object.prototype.hasOwnProperty.call(card,'clipPending'))draft.pending=card.clipPending;
 return draft;
}
function rememberClip(p,pending=clipStored(p.card).pending){
 p.card.clipPending=pending; // Reconciliation still works when browser storage is unavailable.
 try{localStorage.setItem(clipDraftKey(p.card),JSON.stringify({reason:p.reason.value,feedback:p.feedback.value,
  edit:p.edit.value,playback:p.playback.checked,framing:p.framing?.checked===true,pending,
  attempt:p.card.clipAttempt||null,error:p.card.clipSaveError||''}));}catch(_){}
}
function clipRequirements(p,choice){
 if(p.card.dataset.mediaChanged==='1')return 'This preview changed. Refresh and review its current media before saving.';
 if(p.card.dataset.frozen==='1')return 'This clip is already submitted; its approval is frozen.';
 if(choice==='approve'){
  if(!p.video||p.video.error||p.video.readyState<2)return 'Wait for this verified video to load before approving.';
  if(!p.playback.checked)return 'Confirm that you watched this finished video and heard its audio.';
  if(p.framing&&!p.framing.checked)return 'Confirm the framing of this exact preview.';
 }
 if(choice==='reject'&&!p.reason.value)return 'Choose a reason above before rejecting this clip.';
 if(choice==='request_adjustment'&&!p.feedback.value.trim())return 'Describe the requested adjustment above.';
 return '';
}
function updateClipControls(p){
 const busy=clipSaves.has(p.card.dataset.asset)||(typeof navigationSaves!=='undefined'&&navigationSaves.has(p.card.dataset.asset));
 p.card.querySelectorAll('input,select,textarea').forEach(e=>{if(!e.closest('.asset,#creatorReview'))e.disabled=busy||p.card.dataset.frozen==='1'||p.card.dataset.mediaChanged==='1';});
 const approved=(state.clips||[]).some(c=>c.asset_id===p.card.dataset.asset&&c.approval_current);
 p.card.querySelectorAll('[data-clip-action]').forEach(b=>{
  const savedNext=b.hasAttribute('data-approve-next')&&approved;
  const disabled=busy||(savedNext?(p.card.dataset.frozen==='1'||p.card.dataset.mediaChanged==='1'):!!clipRequirements(p,b.dataset.clipAction));
  if(b.disabled!==disabled)b.disabled=disabled;
 });
 const next=p.card.querySelector('[data-approve-next]');if(next){const label=approved?'Save & Next':'Approve & Next';if(next.textContent!==label)next.textContent=label;}

 const ready=p.video&&!p.video.error&&p.video.readyState>=2,player=p.card.querySelector('[data-player-status]');
 if(player){
  const errors={1:'Playback was interrupted.',2:'A network error interrupted the preview.',3:'The browser could not decode this preview.',4:'The browser could not load this media format or source.'};
  player.textContent=p.card.dataset.playerMessage||(p.video.error?
   'Media error '+p.video.error.code+': '+(errors[p.video.error.code]||'Preview could not load.')+' Use Reload preview from start or report the failure; your work is preserved.':
   p.card.dataset.playerState==='waiting'||p.card.dataset.playerState==='stalled'?'Preview is buffering. If it stays here, use Reload preview from start.':
   ready?(p.video.paused?'Preview loaded. Tap Play to watch and hear it.':'Playing preview — this does not approve it.'):
   'Loading preview. On iPhone, tap the video Play control; if it does not start, use Reload preview from start.');
 }
 p.card.querySelector('[data-clip-requirements]').textContent=[clipRequirements(p,'approve'),clipRequirements(p,'reject'),clipRequirements(p,'request_adjustment')].filter(Boolean).join(' ')||'Your review inputs are ready. Choose an action to save.';
}
function sameClipDecision(saved,intent,unchanged=false){
 return saved&&saved.version===intent.version+(unchanged?0:1)&&saved.media_revision===intent.media_revision&&
  saved.choice===intent.choice&&saved.reason===(intent.choice==='reject'?intent.reason:'')&&
  saved.feedback===intent.feedback&&JSON.stringify(saved.changed_fields||[])===JSON.stringify(intent.changed_fields);
}
async function readClipReview(){
 const r=await fetch('/api/ripped-shorts/review/'+TOKEN,{cache:'no-store'});
 if(!r.ok)throw new Error('Could not check saved review (HTTP '+r.status+').');
 const d=await r.json();if(d.request_id!==INITIAL.request_id)throw new Error('Review request mismatch.');
 refreshClipReview(d);return d;
}
function refreshClipReview(d){
 state=d;updateProgress(d);
 for(const item of d.clips||[]){
  const p=clipParts(item.asset_id);if(!p.card||clipSaves.has(item.asset_id)||clipStored(p.card).pending)continue;
  if(item.media_revision!==p.card.dataset.mediaRevision){p.card.dataset.mediaChanged='1';updateClipControls(p);continue;}
  p.card.dataset.frozen=item.frozen?'1':'0';
  p.card.dataset.version=item.decision.version||0;
  if(p.card.dataset.saveError!=='1')p.status.textContent=item.decision_verified===false&&item.decision.choice?
   'Pending owner review — historical decision is unverified.':'Saved clip decision: '+(item.decision.choice||'Undecided');
  const next=p.card.querySelector('[data-approve-next]');if(next)next.textContent=item.approval_current?'Save & Next':'Approve & Next';
  updateClipControls(p); // Reconcile restored/cached media without changing owner inputs.
 }
}
function confirmClipSave(p,decision,message){
 p.card.dataset.version=decision.version;p.card.dataset.saveError='';p.card.clipSaveError='';p.card.clipAttempt=null;rememberClip(p,null);
 p.status.setAttribute('role','status');p.status.textContent=message+' '+decision.choice+'. No rendering, scheduling or invitations started.';
}
async function reconcileClip(p,intent){
 const d=await readClipReview(),item=(d.clips||[]).find(c=>c.asset_id===p.card.dataset.asset);
 if(!item||item.media_revision!==intent.media_revision)throw new Error('Preview revision changed. Your inputs are retained; review the current media before saving.');
 if(item.decision_verified!==false&&(sameClipDecision(item.decision,intent)||sameClipDecision(item.decision,intent,true))){confirmClipSave(p,item.decision,'Saved and verified:');return true;}
 p.card.dataset.version=item.decision.version||0;rememberClip(p,null);
 throw new Error(item.decision.version!==undefined&&item.decision.version!==intent.version?
  'A different review version is saved. Your inputs are retained; inspect the saved decision before choosing again.':
  'No matching saved decision is confirmed. Your inputs are retained; choose the action again when ready.');
}
async function performClipDecision(asset,choice){
 const p=clipParts(asset);let intent,knownRejection=false;
 p.card.dataset.saveError='';p.card.clipSaveError='';rememberClip(p);
 try{
  const previous=clipStored(p.card).pending;
  if(previous){await reconcileClip(p,previous);return true;}
  p.card.clipAttempt=choice;
  const missing=clipRequirements(p,choice);if(missing){knownRejection=true;throw new Error(missing);}
  intent={choice,version:Number(p.card.dataset.version),media_revision:p.card.dataset.mediaRevision,
   reason:choice==='reject'?p.reason.value:'',feedback:Array.from(p.feedback.value).slice(0,2000).join(''),
   changed_fields:choice==='request_adjustment'?[p.edit.value]:[],playback_verified:p.playback.checked,framing_verified:p.framing?.checked===true};
  rememberClip(p,intent);p.status.textContent='Saving review…';
  const response=await fetch('/api/ripped-shorts/review/'+TOKEN+'/clip/'+encodeURIComponent(asset),
   {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(intent)});
  knownRejection=response.status>=400&&response.status<500&&response.status!==408;
  let result;try{result=await response.json();}catch(error){if(knownRejection)rememberClip(p,null);throw error;}
  if(!response.ok){if(knownRejection)rememberClip(p,null);
   if(knownRejection)try{await readClipReview();}catch(_){}
   throw new Error(result.detail||'Save rejected (HTTP '+response.status+').');}
  if(result.status!=='saved'||!sameClipDecision(result.decision,intent,result.unchanged===true))throw new Error('Save acknowledgment requires verification.');
  confirmClipSave(p,result.decision,'Saved:');
  try{await readClipReview();}catch(_){p.status.textContent='Saved: '+result.decision.choice+'. Review count refresh is pending.';}
  if(result.copy_review_ready)try{await refreshReviewState();}catch(_){p.status.textContent='Saved: '+result.decision.choice+'. Copy editor refresh is pending; no need to repeat the decision.';}
  return true;
 }catch(error){
  if(intent&&!knownRejection&&clipStored(p.card).pending){
   try{await reconcileClip(p,intent);return true;}catch(check){error=check;}
  }
  p.card.dataset.saveError='1';p.card.clipSaveError=(knownRejection?'Not saved: ':'Save not confirmed: ')+error.message;
  rememberClip(p);p.status.setAttribute('role','alert');p.status.textContent=p.card.clipSaveError;
 }finally{updateClipControls(p);}
}
function clipDecision(asset,choice){
 if(clipSaves.has(asset))return clipSaves.get(asset);
 // Schedule the operation after registering its lock, including reconciliation.
 const operation=Promise.resolve().then(()=>performClipDecision(asset,choice)).finally(()=>{clipSaves.delete(asset);updateClipControls(clipParts(asset));});
 clipSaves.set(asset,operation);updateClipControls(clipParts(asset));return operation;
}
function initializeClipReviews(){
 document.querySelectorAll('.clip-card').forEach(card=>{
  if(card.dataset.clipInitialized)return;card.dataset.clipInitialized='1';
  const p=clipParts(card.dataset.asset),draft=clipStored(card);
  const videoEditor=card.querySelector('[data-video-editor]');
  if(videoEditor){
   videoEditor.querySelector('[data-video-speaker]').value=videoEditor.dataset.videoSpeakerValue||'left';
   const videoKey='ripped-video:'+TOKEN+':'+card.dataset.asset+':'+card.dataset.mediaRevision;
   try{const saved=JSON.parse(localStorage.getItem(videoKey)||'null');if(saved?.settings){const v=saved.settings;videoEditor.querySelector('[data-video-mode]').value=v.mode;videoEditor.querySelector('[data-video-speaker]').value=v.speaker;videoEditor.querySelector('[data-video-captions]').checked=v.captions;videoEditor.querySelector('[data-video-style]').value=v.style.color_preset;videoEditor.querySelector('[data-video-status]').textContent='Unsaved video settings restored. No processing was started.';}}catch(_){}
   videoEditor.addEventListener('change',()=>{try{localStorage.setItem(videoKey,JSON.stringify({settings:{mode:videoEditor.querySelector('[data-video-mode]').value,speaker:videoEditor.querySelector('[data-video-speaker]').value,captions:videoEditor.querySelector('[data-video-captions]').checked,style:{...JSON.parse(videoEditor.dataset.videoStyleSettings||'{}'),color_preset:videoEditor.querySelector('[data-video-style]').value}}}));}catch(_){}});
  }

  if('feedback' in draft){p.feedback.value=draft.feedback;p.reason.value=draft.reason;p.edit.value=draft.edit;p.playback.checked=draft.playback;if(p.framing)p.framing.checked=draft.framing;}
  p.card.clipAttempt=draft.attempt;p.card.clipSaveError=draft.error||'';
  if(draft.error){p.card.dataset.saveError='1';p.status.setAttribute('role','alert');p.status.textContent=draft.error+' Your inputs are retained; no review action will be resubmitted automatically.';}
  card.addEventListener('input',()=>{rememberClip(p);updateClipControls(p);});
  card.addEventListener('change',()=>{rememberClip(p);updateClipControls(p);});
  if(p.video)['loadeddata','canplay','seeked','playing','pause','ended','waiting','stalled','error','emptied'].forEach(event=>p.video.addEventListener(event,()=>{
   p.card.dataset.playerState=event;if(event==='playing'||event==='error')p.card.dataset.playerMessage='';updateClipControls(p);
  }));
  updateClipControls(p);
  if(draft.pending)p.status.textContent='Previous save needs verification. Your inputs are retained; choose an action to check saved state before another submission.';
 });
}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',initializeClipReviews);else initializeClipReviews();
</script>'''


def candidate_cards(items, token):
    """Use the existing portal for proposals; no finished-video claims here."""
    sections=[]
    for lane,title in [('short','9:16 Shorts candidates'),('highlight','16:9 highlight candidates')]:
        cards=[]
        for item in [c for c in items if c['lane']==lane]:
            disabled='disabled' if item['frozen'] else ''
            framing=(f'<label>Framing<select data-framing {disabled}><option value="auto">Automatic safe framing</option><option value="blurred" '+('selected' if item['framing']=='blurred' else '')+'>Full frame on blurred background</option></select></label>') if lane=='short' else ''
            cards.append(f'''<article class="candidate-card asset" data-asset="{html.escape(item['asset_id'])}" data-revision="{item['revision']}" data-version="{item['version']}">
<span class="pill">{item['format']}</span><h2>{html.escape(item['title'])}</h2>
<p>Proposed passage: {item['start']:.2f}–{item['end']:.2f} seconds ({item['end']-item['start']:.1f}s)</p>
<p>Editorial candidate — rendering starts only after you confirm your selections. Final speech and media checks still apply.</p>
<p><strong>Source excerpt — not a finished render.</strong> Final framing and exported media are reviewed after rendering.</p>
<video data-source-excerpt data-start="{item['start']}" data-end="{item['end']}" controls playsinline preload="none" style="width:100%;max-height:65vh" src="/api/ripped-shorts/review/{quote(token,safe='')}/candidate/{quote(item['asset_id'],safe='')}/source?revision={item['revision']}#t={item['start']},{item['end']}"></video>
<label>Seek within this excerpt<input data-excerpt-seek type="range" min="0" max="{item['end']-item['start']}" step="0.05" value="0" style="width:100%"></label>
<p data-excerpt-status role="status">Play to hear the proposed source passage ({item['start']:.2f}–{item['end']:.2f}s).</p>
<details><summary>Intended transcript and boundaries</summary><p style="white-space:pre-wrap">{html.escape(item['transcript'])}</p></details>
<p><strong>Why this clip?</strong> {html.escape(item['reason'])}</p>{framing}
<label>Adjustment request or feedback<textarea data-feedback {disabled}>{html.escape(item['feedback'])}</textarea></label>
<div class="actions">{''.join(f'<button type="button" data-candidate-choice="{choice}" {disabled}>{label}</button>' for choice,label in [('select','Select'),('reject','Reject'),('request_adjustment','Request Adjustment'),('unused','Leave Unused')])}</div>
<p data-candidate-status role="status">Saved choice: {html.escape(item['choice'] or 'Undecided')}{' — confirmed for this rendering batch' if item['frozen'] else ''}</p></article>''')
        sections.append(f'<section id="{"shorts" if lane=="short" else "highlights"}"><h2>{title}</h2>'+(''.join(cards) if cards else '<p>No candidates available for this format yet. Processing status appears above; this is not a completed review.</p>')+(f'<button type="button" data-confirm-candidates="{lane}">Confirm selected {"Shorts" if lane=="short" else "highlights"} and render</button>' if cards and any(not c['frozen'] for c in items if c['lane']==lane) else '')+'</section>')
    return ''.join(sections)+'''<script>
document.querySelectorAll('[data-source-excerpt]').forEach(video=>{
 const card=video.closest('.candidate-card'),seek=card.querySelector('[data-excerpt-seek]'),status=card.querySelector('[data-excerpt-status]');
 const start=Number(video.dataset.start),end=Number(video.dataset.end);let timer;
 const clear=()=>clearTimeout(timer);
 const stop=()=>{clear();video.pause();video.currentTime=end;seek.value=end-start;status.textContent='End of source excerpt. Play to replay.';};
 const arm=()=>{clear();if(!video.paused&&video.currentTime<end)timer=setTimeout(()=>{if(video.currentTime>=end-.01)stop();else arm();},Math.max(10,(end-video.currentTime)/video.playbackRate*1000));};
 video.addEventListener('loadedmetadata',()=>{video.currentTime=start;status.textContent='Source excerpt ready; audio and volume use the player controls.';});
 video.addEventListener('play',()=>{
  document.querySelectorAll('video').forEach(other=>{if(other!==video)other.pause();});
  if(video.currentTime<start||video.currentTime>=end)video.currentTime=start;
  arm();
 });
 video.addEventListener('pause',clear);
 video.addEventListener('waiting',clear);video.addEventListener('stalled',clear);video.addEventListener('playing',arm);
 video.addEventListener('seeking',()=>{clear();if(video.currentTime<start)video.currentTime=start;if(video.currentTime>end)stop();});
 video.addEventListener('seeked',arm);video.addEventListener('ratechange',arm);
 video.addEventListener('timeupdate',()=>{if(video.currentTime>=end&&!video.paused)stop();seek.value=Math.max(0,Math.min(end-start,video.currentTime-start));});
 video.addEventListener('error',()=>{clear();status.textContent='Source excerpt unavailable. Your decisions are preserved; no render or download was started.';});
 seek.addEventListener('input',()=>{video.currentTime=start+Math.max(0,Math.min(end-start,Number(seek.value)));});
});
document.querySelectorAll('[data-candidate-choice]').forEach(button=>button.onclick=async()=>{
 const card=button.closest('[data-asset]'),status=card.querySelector('[data-candidate-status]');
 const buttons=card.querySelectorAll('button');buttons.forEach(b=>b.disabled=true);
 try{
  const response=await fetch('/api/ripped-shorts/review/'+TOKEN+'/candidate/'+encodeURIComponent(card.dataset.asset),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({choice:button.dataset.candidateChoice,version:Number(card.dataset.version),revision:card.dataset.revision,feedback:card.querySelector('[data-feedback]').value,framing:card.querySelector('[data-framing]')?.value||'auto'})});
  const data=await response.json();if(!response.ok)throw new Error(data.detail||'Save failed');
  card.dataset.version=data.candidate.version;card.dataset.revision=data.candidate.revision;
  status.textContent='Saved: '+data.candidate.choice+'. Rendering and scheduling have not started.';
  await refreshReviewState();
 }catch(e){status.textContent='Save not confirmed: '+e.message+'. Your entered text is still here; refresh the saved state before repeating an uncertain save.';}
 finally{buttons.forEach(b=>b.disabled=false);}
});
document.querySelectorAll('[data-confirm-candidates]').forEach(button=>button.onclick=async()=>{
 button.disabled=true;
 try{
  const r=await fetch('/api/ripped-shorts/review/'+TOKEN+'/candidates/'+button.dataset.confirmCandidates+'/confirm',{method:'POST'});
  const d=await r.json();if(!r.ok)throw new Error(d.detail||'Confirmation failed');location.reload();
 }catch(e){button.textContent=e.message;button.disabled=false;}
});
</script>'''


def preview_status_items(items):
    """Creator-safe projection; detailed diagnostic records remain unchanged."""
    statuses=[]
    for item in items:
        category=(item.get('diagnostics') or {}).get('category') or item.get('error') or ''
        reasons=set((item.get('diagnostics') or {}).get('reasons') or [])|{category}
        disposition='UNRESOLVED_TECHNICAL_FAILURE'
        if item['finished']:
            disposition='VERIFIED_PLAYABLE'
            label='Ready to watch';reason='The verified rendered preview is available above.'
        elif item['render_status']=='preview_running':
            disposition='RECOVERY_IN_PROGRESS'
            label='Preview processing';reason='The owning processing lane has a current execution lease.'
        elif item['render_status']=='preview_paused':
            disposition='INTERVENTION_REQUIRED'
            label='Recovery paused — bounded budget reached'
            reason='Completed work and its source-bound checkpoint are retained. Further processing requires an authorized continuation.'
        elif item['render_status']=='preview_pending':
            disposition='INTERVENTION_REQUIRED'
            label='Preview pending';reason='This candidate has not completed preview preparation.'
        else:
            label='Preview unavailable — awaiting boundary resolution'
            reason={
                'SEMANTIC_EVIDENCE_REFERENCE_INVALID':'The validator could not establish valid setup or payoff references.',
                'NO_EVIDENCE_SUPPORTED_PROGRESS':'Construction could not resolve a complete passage and supported cut points.',
                'EDITORIAL_VALUE_NOT_PRESERVED':'The adjusted passage did not retain the recommended explanation or payoff.',
                'CONSTRUCTION_UNRESOLVED':'The bounded validation attempt could not establish complete speech and safe boundaries.',
            }.get(category,'This candidate remains held until its speech, boundaries or media can be verified.')
            if reasons=={'NO_EVIDENCE_SUPPORTED_PROGRESS','ACOUSTIC_EDGE_UNRESOLVED'}:
                reason='The complete passage is retained, but no supported acoustic cut combination was established.'
            if category in {'ReadTimeout','TimeoutError','ConnectionError'}:
                disposition='RECOVERABLE_TECHNICAL_FAILURE'
                label='Preview unavailable — provider operation interrupted'
                reason='A retained provider timeout or connection failure requires bounded checkpoint recovery, not a new source submission.'
            elif category=='HTTPError':
                disposition='INTERVENTION_REQUIRED'
                label='Preview unavailable — provider response needs reconciliation'
                reason='The retained provider error lacks a complete response; its status and authorization must be reconciled before retry.'
            elif 'DUPLICATE_EDITORIAL_VALUE' in reasons:
                disposition='REDUNDANT';reason='The retained assessment identified repeated same-format editorial value.'
            elif 'EDITORIAL_VALUE_NOT_PRESERVED' in reasons:
                disposition='EDITORIALLY_UNSUITABLE';reason='The retained assessment did not establish the recommended hook, context and payoff.'
            elif category in __import__('render_recovery').TECHNICAL_PROPOSAL_FAILURES:
                disposition='RECOVERABLE_TECHNICAL_FAILURE'
        statuses.append({**{k:item.get(k) for k in ('asset_id','format','number','title','transcript','bounds','finished')},
                         'label':label,'explanation':reason,'disposition':disposition})
    return statuses


def preview_completion(items):
    """Pure authoritative projection: discovery exhaustion is not media success."""
    statuses=preview_status_items(items)
    counts={kind:sum(s['disposition']==kind for s in statuses) for kind in
        ('VERIFIED_PLAYABLE','EDITORIALLY_UNSUITABLE','REDUNDANT','RECOVERABLE_TECHNICAL_FAILURE',
         'RECOVERY_IN_PROGRESS','UNRESOLVED_TECHNICAL_FAILURE','INTERVENTION_REQUIRED')}
    unresolved=sum(counts[k] for k in ('RECOVERABLE_TECHNICAL_FAILURE','RECOVERY_IN_PROGRESS',
        'UNRESOLVED_TECHNICAL_FAILURE','INTERVENTION_REQUIRED'))
    return dict(status='PARTIAL' if unresolved and counts['VERIFIED_PLAYABLE'] else
        'INTERVENTION_REQUIRED' if unresolved or not statuses else 'CANDIDATES_RESOLVED',
        total=len(statuses),unresolved=unresolved,counts=counts,
        technical_completion=bool(statuses) and not unresolved)


def preview_status_sections(items):
    """Account for every discovered candidate; only the existing gallery selects media."""
    result=[]
    for aspect,anchor in [('9:16','shorts'),('16:9','highlights')]:
        lane=[c for c in items if c['format']==aspect]
        ready=sum(bool(c['finished']) for c in lane)
        result.append(f'<section id="{anchor}"><h2>{aspect} candidate progress</h2><p>{ready}/{len(lane)} rendered previews available.</p>')
        for item in lane:
            asset=item['asset_id']; title=html.escape(str(item['title']))
            if item['finished']:
                result.append(f'<p><a href="#clip-{html.escape(asset.replace(":","-"),quote=True)}">Clip {item["number"]}: {title}</a> — Ready to watch above.</p>')
                continue
            label=html.escape(item['label']);reason=html.escape(item['explanation'])
            start,end=item.get('bounds') or [None,None]
            result.append(f'<article class="preview-status" id="preview-status-{html.escape(asset.replace(":","-"),quote=True)}" data-preview-status="{html.escape(asset,quote=True)}"><h3>Clip {item["number"]}: {title}</h3><p role="status">{label}. {reason}</p><p>Proposed source boundaries: {html.escape(str(start))}–{html.escape(str(end))} seconds.</p><details><summary>Intended transcript</summary><p style="white-space:pre-wrap">{html.escape(item.get("transcript") or "Transcript not available.")}</p></details></article>')
        result.append('</section>')
    return ''.join(result)


def finished_cards(items, token, *, statuses=()):
    from urllib.parse import quote
    cards = []
    card_keys = []
    reasons = [('poor_topic','Poor topic choice'),('weak_hook','Weak hook'),('incomplete_thought','Incomplete thought'),('unnecessary_length','Unnecessary length'),('inaccurate_transcript','Inaccurate transcript'),('unsuitable_framing','Unsuitable framing'),('bad_audio','Bad audio')]
    for item in items:
        if item.get('preview') and not item['finished']:
            continue  # Optional failures remain in backend evidence, never selectable cards.
        card_keys.append((item['format'],int(item['number'])))
        asset = item['asset_id']; key = asset.replace(':','-'); decision = item['decision']
        video = '<p role="status">Finished video unavailable — '+html.escape(str(item.get('error') or item['render_status']))+'. No source preview is presented as a final export.</p>'
        if item['finished']:
            video = f'<video controls playsinline preload="metadata" style="width:100%;max-height:70vh" src="/api/ripped-shorts/review/{token}/clip/{quote(asset,safe="")}/media"></video>'
        disabled = 'disabled' if item['frozen'] else ''
        unused = f'<button type="button" data-clip-action="unused" {disabled} onclick="clipDecision(\'{asset}\',\'unused\')">Leave unused</button>' if item.get('preview') else ''
        framing = f'<label><input type="checkbox" id="clip-framing-{key}" style="width:auto"> I approve this preview framing</label>' if item.get('preview') else ''
        approve_disabled = 'disabled'  # enable only after this exact player decodes media
        player_status = (f'<p data-player-status role="status">Loading preview. Tap Play to watch and hear it.</p>'
            f'<button type="button" data-restart-preview onclick="restartReviewPreview(\'{asset}\')">Reload preview from start</button>'
            f'<button type="button" data-resume-preview hidden onclick="resumeReviewPreview(\'{asset}\')">Resume saved position</button>') if item['finished'] else ''
        why = item.get('reason') or 'No selection explanation was saved for this legacy candidate.'
        try:
            seconds = max(0., float(item['bounds'][1])-float(item['bounds'][0]))
            duration_text = f'{int(seconds//60)}:{seconds%60:04.1f}'
        except (ValueError,TypeError,KeyError,IndexError):
            duration_text = 'Duration pending'
        saved_status = 'Previous approval needs renewed review for this render' if decision.get('choice')=='approve' and not item['approval_current'] else str(decision.get('choice') or 'Undecided')
        if decision.get('choice') and item.get('decision_verified') is False:
            saved_status='Pending owner review — historical decision is unverified'
        options = ''.join(f'<option value="{code}" {"selected" if decision.get("reason")==code else ""}>{label}</option>' for code,label in reasons)
        framing_note=''
        plan=item.get('framing') or {}
        if item['format']=='9:16' and plan.get('engine'):
            points=plan.get('points') or []
            actual='Full frame preserved' if points and all(p.get('mode')=='fit' for p in points) else 'Selected whole camera' if any(p.get('mode')=='tile' for p in points) else 'Speaker tracking'
            if plan.get('fallback'):actual+='; uncertain sections use the full frame'
            framing_note='<p>'+html.escape(actual)+'. Review the framing of this exact preview.</p>'
        video_controls=''
        if item['format']=='9:16' and item['finished']:
            cfg=item.get('vertical_settings') or {};edit=item.get('vertical_edit') or {};cfg=edit.get('settings') or cfg
            option=lambda value,label: '<option value="'+value+'"'+(' selected' if cfg.get('mode','auto')==value else '')+'>'+label+'</option>'
            modes=''.join(option(v,label) for v,label in [('auto','Automatic'),('single','Selected speaker'),('active','Active-speaker switching'),('blurred','Blurred full frame')])
            colors=''.join('<option value="'+v+'"'+(' selected' if (cfg.get('style') or {}).get('color_preset','classic_white')==v else '')+'>'+label+'</option>' for v,label in [('classic_white','Classic white'),('cinema_yellow','Cinema yellow'),('high_contrast','High contrast'),('warm_gold','Warm gold')])
            video_controls=f'<details data-video-editor data-video-speaker-value="{html.escape(str(cfg.get("speaker","left")),quote=True)}" data-video-style-settings="{html.escape(json.dumps(cfg.get("style") or {}),quote=True)}" data-edit-version="{edit.get("version",0)}"><summary>Video framing and captions</summary><label>Framing</label><select data-video-mode>{modes}</select><label>Selected speaker position</label><select data-video-speaker><option value="left">Left</option><option value="right"'+(' selected' if cfg.get('speaker')=='right' else '')+f'>Right</option><option value="top_left">Top left camera</option><option value="top_right">Top right camera</option><option value="bottom_left">Bottom left camera</option><option value="bottom_right">Bottom right camera</option></select><label><input type="checkbox" data-video-captions'+(' checked' if cfg.get('captions',True) else '')+f'> Burned-in captions</label><label>Caption style</label><select data-video-style>{colors}</select><button type="button" data-video-generate onclick="saveVideoSettings(this)"'+(' disabled' if item['frozen'] else '')+'>Generate revised preview</button><p data-video-status role="status">'+html.escape(str(edit.get('status') or 'Changes create a new preview requiring your review.'))+'</p></details>'
        cards.append(f'''<article class="clip-card" id="clip-{key}" data-asset="{html.escape(asset)}" data-version="{decision.get('version',0)}" data-media-revision="{item['media_revision']}" data-preview="{int(bool(item.get('preview')))}" data-frozen="{int(bool(item['frozen']))}" style="border:1px solid #315163;border-radius:16px;padding:14px;margin:16px 0">
<span class="pill">{item['format']}</span><h2>{html.escape(str(item['title']))}</h2>
<p>{duration_text} · Clip {item['number']}</p>
<details><summary>Complete excerpt transcript{' — awaiting final render' if not item['finished'] else ''}</summary><p style="white-space:pre-wrap">{html.escape(item['transcript'])}</p></details>
{video}{player_status}{framing_note}{video_controls}<details><summary>Selection context</summary><p><strong>Why this clip?</strong> {html.escape(str(why))}</p></details>
<label><input type="checkbox" id="clip-playback-{key}" style="width:auto"> I watched this finished clip and heard its audio</label>
{framing}
<details data-review-problem><summary>Problem reporting, rejection or adjustment</summary><label for="clip-reason-{key}">Reason if rejecting</label><select id="clip-reason-{key}"><option value="">Choose a reason</option>{options}</select>
<label for="clip-feedback-{key}">Optional feedback / adjustment request</label><textarea maxlength="2000" id="clip-feedback-{key}">{html.escape(str(decision.get('feedback') or ''))}</textarea>
<label for="clip-edit-{key}">If requesting an adjustment</label><select id="clip-edit-{key}"><option value="boundaries">Boundaries</option><option value="topic_context">Topic/context</option><option value="caption">Caption</option><option value="framing">Framing</option><option value="audio">Audio</option></select>
</details><p data-clip-requirements role="status">To approve, confirm playback and framing above. To reject, choose a reason.</p>
<div class="actions"><button type="button" data-approve-clip data-clip-action="approve" {approve_disabled} onclick="clipDecision('{asset}','approve')">Approve Clip</button><button type="button" data-clip-action="reject" {disabled} onclick="clipDecision('{asset}','reject')">Reject Clip</button><button type="button" data-clip-action="request_adjustment" {disabled} onclick="clipDecision('{asset}','request_adjustment')">Request Adjustment</button></div>
<button type="button" data-approve-next data-clip-action="approve" disabled onclick="approveAndNext('{asset}')">Approve &amp; Next</button><p data-navigation-status role="status"></p>
{unused}<button type="button" class="secondary" onclick="document.getElementById('editing-workflow').open=true;document.getElementById('editing-workflow').scrollIntoView()">Edit / compare alternatives</button>
<p id="clip-status-{key}" role="status">Saved clip decision: {html.escape(saved_status)}</p>
<p class="meta">Clip approval does not approve copy, invite collaborators or start scheduling.</p></article>''')
    if statuses:
        ordered=dict(zip(card_keys,cards))
        held_cards=[]
        for item in statuses:
            if item['finished']:continue
            asset=item['asset_id'];key=html.escape(asset.replace(':','-'),quote=True)
            label='Short' if item['format']=='9:16' else 'Highlight'
            held_cards.append(f'<article class="gallery-held" id="held-{key}">'
                f'<span class="pill">{html.escape(item["format"])}</span><h3>{label} {html.escape(str(item["number"]))}: {html.escape(str(item.get("title") or "Untitled candidate"))}</h3>'
                f'<p role="status">{html.escape(item["label"])} — not a rendered preview. {html.escape(item["explanation"])}</p>'
                f'<a href="#preview-status-{key}">View proposed transcript and hold details</a></article>')
        cards=[ordered[k] for k in sorted(ordered,key=lambda k:(k[0]!='9:16',k[1]))]
        if held_cards:
            cards.append('<details id="candidate-processing"><summary>Processing status — '+str(len(held_cards))+
                ' candidates without playable previews</summary>'+''.join(held_cards)+'</details>')
    return ''.join(cards) + FINISHED_REVIEW_SCRIPT


def sections(reviews, token):
    groups = {'editorial': [], 'framing': []}
    for review in sorted(reviews, key=lambda r: (r['format'] != '9:16', int(r['asset_id'].rsplit(':', 1)[-1]))):
        revision = review['revision_id']
        heading = html.escape(review['asset_id'].rsplit(':', 2)[-2] + ' ' + review['asset_id'].rsplit(':', 1)[-1])
        videos = []
        for variant in ('original', 'proposed', 'opening', 'ending', 'smart', 'reference', 'blurred'):
            if variant not in review['media']:
                continue
            src = f'/api/ripped-shorts/review/{token}/comparison/{revision}/media/{variant}'
            label = 'Previous framing — diagnostic only, not an approval option' if variant == 'reference' else variant.title()
            videos.append(f'<div><h3>{html.escape(label)}</h3><video controls playsinline preload="metadata" style="width:100%;max-height:70vh" src="{src}"></video></div>')
        actions = [('proposed', 'Approve Proposed'), ('original', 'Keep Original'), ('request_edit', 'Request Another Edit')] if review['kind'] == 'editorial' else [('smart', 'Approve Smart Framing'), ('blurred', 'Choose Blurred Full Frame'), ('request_adjustment', 'Request Framing Adjustment')]
        buttons = ''.join(f'<button type="button" onclick="saveComparison(\'{revision}\',\'{choice}\')">{label}</button>' for choice, label in actions if choice.startswith('request_') or choice in review['media'])
        explanation = review['provenance'].get('explanation') or ''
        context = '<details><summary>Nearby transcript context</summary><pre style="white-space:pre-wrap">' + html.escape(json.dumps(review['provenance'].get('transcript_context') or [], indent=2)) + '</pre></details>'
        groups[review['kind']].append(f'''<article class="comparison" data-revision="{revision}" data-version="{review['version']}" style="padding:14px;border:1px solid #315163;border-radius:12px;margin:16px 0">
<h3>{heading} — {html.escape(review['format'])}</h3>
<p>{html.escape(explanation)}</p><p>Original: {html.escape(str(review['original']))}; proposed: {html.escape(str(review['proposed']))}</p>
<p>Timing evidence: {html.escape(str(review['provenance'].get('timing_provenance', 'Review required')))}. Listen to the context; ASR differences alone do not prove an unsafe cut.</p>
{context}<div class="comparison-videos">{''.join(videos)}</div>
<label for="comparison-feedback-{revision}">Feedback</label><textarea id="comparison-feedback-{revision}">{html.escape(review['feedback'])}</textarea>
<div class="actions">{buttons}</div><p id="comparison-status-{revision}" role="status">Saved decision: {html.escape(review['decision'] or 'Awaiting owner')}</p></article>''')
    result = '<style>.comparison-videos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}@media(max-width:600px){.comparison-videos{grid-template-columns:1fr}}</style>'
    for kind, title in [('editorial', 'Editorial boundary review'), ('framing', '9:16 framing review')]:
        result += f'<section id="{kind}"><h2>{title}</h2><p>These choices save review decisions only. They do not start rendering, schedule content, publish, or send collaborator invitations.</p>{"".join(groups[kind]) or "<p>No comparisons available at this stage.</p>"}</section>'
    return result + '''<script>
async function saveComparison(revision,choice){
 const card=document.querySelector('[data-revision="'+revision+'"]');
 const status=document.getElementById('comparison-status-'+revision);
 const token=TOKEN;
 try{
  const response=await fetch('/api/ripped-shorts/review/'+token+'/comparison/'+revision,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({choice,feedback:document.getElementById('comparison-feedback-'+revision).value,version:Number(card.dataset.version)})});
  const result=await response.json();if(!response.ok)throw new Error(result.detail||'Save failed');
  card.dataset.version=result.version;status.textContent='Saved: '+result.choice+' — rendering and scheduling have not started.';
 }catch(error){status.textContent='Not saved: '+error.message;}
}
</script>'''
