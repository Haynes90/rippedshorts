"""Batch creator confirmation, separate from per-clip caption editing."""
def section():
    return '''<style>
      #creatorReview .creator-choice {border:1px solid #34505e;border-radius:12px;padding:12px;margin:12px 0;}
      #creatorReview input[type=checkbox] {width:auto;display:inline-block;margin-right:8px;}
      #creatorReview label {display:flex;align-items:center;gap:6px;margin:10px 0;}
      #creatorReview select {width:100%;background:#071b27;color:#eef4f8;border:1px solid #34505e;border-radius:8px;padding:10px;margin:8px 0;white-space:normal;}
      #creatorReview input:read-only {opacity:.85;}
    </style><section class="source" id="creatorReview"><div class="source-copy">
      <h2>Who's featured?</h2><p>Confirm once for all accepted clips in this batch. Source-channel suggestions do not prove someone appears.</p>
      <p id="creatorGuestNotice" role="note"></p><div id="creatorChoices"></div><button type="button" class="secondary" onclick="addCreator()">Add Collaborator</button>
      <p><label><input type="checkbox" id="creatorConfirmed"> I confirm the selected people, handles and choices (or no featured people).</label></p>
      <button type="button" class="primary" onclick="saveCreators()">Confirm batch creators</button><p id="creatorStatus"></p>
      <p>Choose up to 3 native Instagram collaborators. An invitation request is separate from the person accepting it. If Instagram rejects the collaborators, the delivery is held for review; it will not publish without them. Captions remain unchanged.</p>
    </div></section>'''


SCRIPT = '''
function normalizeCreatorHandle(value){return String(value||'').trim().replace(/^@+/,'').toLowerCase();}
function addCreator(person={}) {
 const manual=Object.keys(person).length===0;
 const row=document.createElement('div'); row.className='creator-choice';
 const selected=document.createElement('input'); selected.type='checkbox'; selected.className='creator-selected'; selected.checked=manual||!!person.selected;selected.disabled=!!person.standing_invite_authorized;selected.setAttribute('aria-label','Include '+(person.display_name||'this person'));
 const name=document.createElement('input'); name.placeholder='Name'; name.className='creator-name'; name.value=person.display_name||'';
 const handle=document.createElement('input'); handle.placeholder='Instagram handle (with or without @)'; handle.className='creator-handle'; handle.value=normalizeCreatorHandle(person.instagram_handle);handle.addEventListener('blur',()=>{handle.value=normalizeCreatorHandle(handle.value);handle.dispatchEvent(new Event('input',{bubbles:true}));});
 const intent=document.createElement('select'); intent.className='creator-intent';
 [['none','Credit only'],['mention','Mention requested — keep approved caption'],['invite','Send native Instagram Collab invitation']].forEach(([value,text])=>{const o=document.createElement('option');o.value=value;o.textContent=text;intent.append(o);});intent.value=person.standing_invite_authorized?'invite':(person.intent||(manual?'invite':'none'));intent.disabled=!!person.standing_invite_authorized;
 const host=document.createElement('input');host.type='checkbox';host.className='creator-host';host.checked=!!person.recurring_host;host.disabled=!!person.standing_invite_authorized;
 const hostLabel=document.createElement('label');hostLabel.append(host,document.createTextNode(' Remember as a recurring TDOG host'));hostLabel.hidden=state.creator_brand!=='TDOG';
 const association=document.createElement('input');association.type='checkbox';association.className='creator-source';
 const sourceLabel=document.createElement('label');sourceLabel.append(association,document.createTextNode(' I verify an association with this YouTube channel'));
 if(person.standing_invite_authorized){name.readOnly=true;handle.readOnly=true;const rule=document.createElement('p');rule.textContent='Confirmed recurring host — Instagram collaboration requested for every accepted clip.';row.append(rule);}
 if(person.source_title_suggestion){const note=document.createElement('p');note.textContent='Handle from this episode title — verify the person and choose whether to invite them. This is not an approval.';row.append(note);}
 row.append(selected,name,handle,intent,hostLabel,sourceLabel);document.getElementById('creatorChoices').append(row);
}
async function saveCreators() {
 if(!document.getElementById('creatorConfirmed').checked){document.getElementById('creatorStatus').textContent='Confirm the batch before saving.';return;}
 const entries=[...document.querySelectorAll('.creator-choice')].filter(r=>r.querySelector('.creator-selected').checked).map(r=>({display_name:r.querySelector('.creator-name').value,instagram_handle:normalizeCreatorHandle(r.querySelector('.creator-handle').value),intent:r.querySelector('.creator-intent').value,recurring_host:r.querySelector('.creator-host').checked,confirm_source_association:r.querySelector('.creator-source').checked}));
 if(entries.filter(p=>p.intent==='invite').length>3){document.getElementById('creatorStatus').textContent='Choose at most 3 native Instagram collaborators.';return;}
 const response=await fetch(`/api/ripped-shorts/review/${TOKEN}/creators`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({confirmed:true,entries})});
 const result=await response.json();document.getElementById('creatorStatus').textContent=response.ok?'Batch creators confirmed.':(result.detail||'Could not save creator approval.');
 if(response.ok){try{localStorage.removeItem('ripped-creators:'+TOKEN);}catch(_){}if(typeof refreshReviewState==='function')await refreshReviewState();}
}
if(state.creator_required){
 document.getElementById('creatorGuestNotice').textContent='Review episode guests as well as recurring hosts. Names without a verified handle must be added explicitly; they are never guessed. Episode: '+(state.title||'Untitled import');
 const saved=state.creator_approval;
 const savedHandles=new Set((saved?.creators||[]).map(p=>normalizeCreatorHandle(p.instagram_handle)));
 const pendingGuests=saved&&!state.schedule_requested&&!state.review_read_only?(state.creator_suggestions||[]).filter(p=>p.source_title_suggestion&&!savedHandles.has(normalizeCreatorHandle(p.instagram_handle))):[];
 (saved?[...saved.creators.map(p=>({...p,selected:true})),...pendingGuests.map(p=>({...p,selected:false}))]:(state.creator_suggestions||[]).map(p=>({...p,selected:state.creator_brand==='TDOG'&&!!p.recurring_host}))).forEach(addCreator);
 if(saved){document.getElementById('creatorConfirmed').checked=pendingGuests.length===0;document.getElementById('creatorStatus').textContent=pendingGuests.length?'Review the episode guest choices before scheduling. Your saved host choices are preserved.':'Batch creators confirmed.';}
}else{document.getElementById('creatorReview').textContent='Collaborators are unavailable for this brand.';}
if(state.schedule_requested||state.review_read_only)document.querySelectorAll('#creatorReview input,#creatorReview select,#creatorReview button').forEach(control=>control.disabled=true);
// UI drafts are not creator approval. Only the existing explicit save can confirm them.
if(state.creator_required&&!state.schedule_requested&&!state.review_read_only){
 const key='ripped-creators:'+TOKEN,revision=state.creator_approval?.approval_revision||0;
 const classes=['creator-selected','creator-name','creator-handle','creator-intent','creator-host','creator-source'];
 const panel=document.getElementById('creatorReview');
 const retain=()=>{try{localStorage.setItem(key,JSON.stringify({revision,confirmed:document.getElementById('creatorConfirmed').checked,
  rows:[...panel.querySelectorAll('.creator-choice')].map(row=>classes.map(name=>{const input=row.querySelector('.'+name);return input.type==='checkbox'?input.checked:input.value;}))}));}catch(_){} };
 try{
  const draft=JSON.parse(localStorage.getItem(key)||'null');
  if(draft&&draft.revision===revision&&Array.isArray(draft.rows)){
   while(panel.querySelectorAll('.creator-choice').length<draft.rows.length)addCreator();
   const rows=panel.querySelectorAll('.creator-choice');
   draft.rows.forEach((values,i)=>{if(!Array.isArray(values))return;classes.forEach((name,j)=>{
    const input=rows[i].querySelector('.'+name);if(input.disabled||input.readOnly)return;
    if(input.type==='checkbox')input.checked=values[j]===true;else if(typeof values[j]==='string')input.value=name==='creator-handle'?normalizeCreatorHandle(values[j]):values[j];
   });});
   document.getElementById('creatorConfirmed').checked=draft.confirmed===true;
   document.getElementById('creatorStatus').textContent='Unsaved collaborator choices restored. Confirm batch creators to save.';
  }else if(draft)document.getElementById('creatorStatus').textContent+=' Saved creator choices changed; the older unsaved draft is retained separately.';
 }catch(_){}
 panel.addEventListener('input',retain);panel.addEventListener('change',retain);
}

'''
