"""Small progressive enhancement of existing review cards; no approval or delivery logic."""


def toolbar():
    return '''<style>
    .review-controls{position:sticky;top:0;z-index:10;background:#07131d}.review-controls .progress{position:static}.review-navigation{background:#0b202c;display:flex;gap:.5rem;padding:.5rem;flex-wrap:wrap}
    .review-navigation button{min-height:44px;flex:1}.review-navigation{position:static}.clip-card{scroll-margin-top:9rem}
    .clip-card[hidden]{display:none!important}.clip-card h2{font-size:1.15rem;margin:.4rem 0}
    .clip-card details{margin:.6rem 0;border:1px solid #315163;border-radius:10px;padding:.6rem}
    .clip-card summary{cursor:pointer;font-weight:600}.clip-card .copy-editor{margin:.5rem 0;padding:.5rem}
    .clip-card .copy-editor>.asset-head,.clip-card .copy-editor>label:first-of-type{display:none}
    .review-navigation [data-review-position]{flex-basis:100%;font-size:.9rem}
    @media(max-width:600px){main{padding:8px 8px 110px}.clip-card video{max-height:48svh}.clip-card{padding:10px!important;margin:8px 0!important}.review-navigation{gap:.25rem}.review-navigation button{font-size:.85rem}}
    .clip-card video{width:100%;max-height:65svh;object-fit:contain;background:#000}
    .gallery-held{border:1px dashed #315163;border-radius:16px;padding:14px;margin:16px 0}
    .copy-editor video{display:none}@media(max-width:600px){.clip-card video{max-height:48svh}input,select,textarea{font-size:16px}.review-navigation button{padding:.5rem}}
    </style><nav class="review-navigation" aria-label="Clip navigation">
    <span data-review-position role="status"></span><button type="button" data-review-previous onclick="navigateReview(-1)">Previous</button>
    <button type="button" data-review-next onclick="navigateReview(1)">Next</button></nav>'''


SCRIPT = r'''<script>
let activeReviewAsset='',portalInitialized=false;const navigationSaves=new Map();
function previewPositionKey(card){return 'ripped-position:'+TOKEN+':'+card.dataset.asset+':'+card.dataset.mediaRevision;}
function savedPreviewPosition(card){try{return Number(localStorage.getItem(previewPositionKey(card)));}catch(_){return 0;}}
async function playReviewPreview(p){
 try{await p.video.play();}
 catch(error){p.card.dataset.playerMessage=error.name==='NotAllowedError'?
  'Your browser requires a direct tap on the video Play control to allow playback and audio.':
  'Playback did not start. Try Reload preview from start; your review and caption are preserved.';
  updateClipControls(p);}
}
async function restartReviewPreview(asset){
 const p=clipParts(asset);if(!p.video)return;
 p.video.pause();p.card.dataset.playerMessage='';
 try{localStorage.setItem(previewPositionKey(p.card),'0');}catch(_){}
 if(!p.video.error&&p.card.dataset.playerState!=='stalled'&&p.video.readyState>=1){try{p.video.currentTime=0;await playReviewPreview(p);return;}catch(_){}}
 p.video.load(); // Recovery fallback only; never a page reload or render.
 await playReviewPreview(p);
}
async function resumeReviewPreview(asset){
 const p=clipParts(asset);if(!p.video)return;const t=savedPreviewPosition(p.card);
 let available=false;const ranges=p.video.seekable;
 if(ranges)for(let i=0;i<ranges.length;i++)if(t>=ranges.start(i)&&t<ranges.end(i))available=true;
 if(!Number.isFinite(t)||t<=0||!available){
  p.card.dataset.playerMessage='Tap Play to load the preview, then use Resume saved position. Your saved position is retained.';
  updateClipControls(p);return;
 }
 try{p.video.currentTime=t;p.card.dataset.playerMessage='';await playReviewPreview(p);}
 catch(_){p.card.dataset.playerMessage='The saved position is not seekable yet. Play from the beginning or try Resume after loading.';updateClipControls(p);}
}
function reviewCard(asset){return document.getElementById('clip-'+asset.replaceAll(':','-'));}
function rememberReview(card){if(card.hidden)return;activeReviewAsset=card.dataset.asset;try{localStorage.setItem('ripped-last:'+TOKEN,activeReviewAsset);}catch(_){} }
function navigateReview(delta){
 const cards=[...document.querySelectorAll('.clip-card')],index=cards.findIndex(c=>c.dataset.asset===activeReviewAsset);
 const card=cards[Math.max(0,Math.min(cards.length-1,(index<0?0:index)+delta))];
 if(card)showReviewCard(card,true);
}
function retainReviewPosition(card,video){
 if(!video||video.readyState<1||video.dataset?.positionRevision!==card.dataset.mediaRevision)return;
 const t=video.currentTime;if(!Number.isFinite(t)||t<0)return;
 try{localStorage.setItem(previewPositionKey(card),String(t));}catch(_){}
}
function admitReviewMedia(card){
 const video=card?.querySelector(':scope > video');
 if(!video?.dataset?.previewSrc||video.getAttribute('src')===video.dataset.previewSrc)return;
 // URLs stay inert until navigation selects this verified owner-session asset.
 // Visited paused players retain their position; unchanged refresh never reloads.
 delete video.dataset.positionRevision;video.preload='metadata';video.src=video.dataset.previewSrc;video.load();
}
function showReviewCard(card,scroll=false){
 if(!card)return;
 document.querySelectorAll('.clip-card').forEach(other=>{other.hidden=other!==card;if(other!==card)other.querySelectorAll('video').forEach(v=>v.pause());});
 rememberReview(card);admitReviewMedia(card);
 const cards=[...document.querySelectorAll('.clip-card')],index=cards.indexOf(card);
 const position=document.querySelector('[data-review-position]');if(position)position.textContent='Clip '+(index+1)+' of '+cards.length+' · '+(card.querySelector('.pill')?.textContent||'');
 const previous=document.querySelector('[data-review-previous]'),next=document.querySelector('[data-review-next]');
 if(previous)previous.disabled=index===0;if(next)next.disabled=index===cards.length-1;
 const nav=document.querySelector('.review-navigation'),player=card.querySelector('video');if(nav&&(player||card.querySelector('h2')))(player||card.querySelector('h2')).after(nav);
 if(typeof history!=='undefined')history.replaceState(history.state,'',location.pathname+location.search+'#'+card.id);
 if(scroll)card.scrollIntoView({block:'start'});
}
function installReviewSwipe(card){
 let start=null;
 const interactive='video,button,a,input,select,textarea,summary,[contenteditable]';
 card.addEventListener('touchstart',event=>{
  start=null;if(event.touches.length!==1||event.target.closest(interactive))return;
  const t=event.touches[0];start={x:t.clientX,y:t.clientY};
 },{passive:true});
 card.addEventListener('touchend',event=>{
  if(!start||event.changedTouches.length!==1){start=null;return;}
  const t=event.changedTouches[0],dx=t.clientX-start.x,dy=t.clientY-start.y;start=null;
  if(Math.abs(dx)>=Math.max(48,card.clientWidth*.15)&&Math.abs(dx)>Math.abs(dy)*1.5)navigateReview(dx<0?1:-1);
 },{passive:true});
 card.addEventListener('touchcancel',()=>{start=null;},{passive:true});
}
async function approveAndNext(asset){
 if(navigationSaves.has(asset))return navigationSaves.get(asset);
 const operation=(async()=>{
  const card=reviewCard(asset),status=card.querySelector('[data-navigation-status]');rememberReview(card);
  try{
   const currentEditor=card.querySelector('.asset[data-index]');const editor=currentEditor&&!currentEditor.closest?.('[data-publishing-details]')?.hidden?currentEditor:null;if(editor)await saveAsset(Number(editor.dataset.index));
   const alreadyApproved=(state.clips||[]).some(c=>c.asset_id===asset&&c.approval_current);
   if(!alreadyApproved&&await clipDecision(asset,'approve')!==true)return;
   const data=await refreshReviewState();
   if(!(data.clips||[]).some(c=>c.asset_id===asset&&c.approval_current))throw new Error('Approval is not confirmed. Your inputs are retained.');
   if(!editor&&card.querySelector('.asset[data-index]')){card.querySelector('[data-publishing-details]').open=true;status.textContent='Clip approved. Review and save publishing details before continuing.';return;}
   navigateReview(1);
  }catch(error){status.textContent=error.message;status.setAttribute('role','alert');}
 })().finally(()=>{navigationSaves.delete(asset);if(typeof updateClipControls==='function')updateClipControls(clipParts(asset));});navigationSaves.set(asset,operation);if(typeof updateClipControls==='function')updateClipControls(clipParts(asset));return operation;
}
async function synchronizeReviewCards(data){
 for(const clip of data.clips||[]){
  const item=(data.items||[]).find(i=>i.asset_id===clip.asset_id);
  if(reviewCard(clip.asset_id)&&(!item||document.getElementById('asset-'+item.index)))continue;
  const response=await fetch('/api/ripped-shorts/review/'+TOKEN+'?asset_id='+encodeURIComponent(clip.asset_id),{cache:'no-store'});
  if(!response.ok)throw new Error('Card refresh failed (HTTP '+response.status+'). Saved decisions remain intact.');
  const fragment=await response.json();
  if(fragment.request_id!==INITIAL.request_id||fragment.asset_id!==clip.asset_id)throw new Error('Review card identity mismatch.');
  if(!reviewCard(clip.asset_id))document.getElementById('finished-clips').insertAdjacentHTML('beforeend',fragment.clip_html);
  if(item&&!document.getElementById('asset-'+item.index))document.getElementById('assets').insertAdjacentHTML('beforeend',fragment.copy_html);
 }
 initializeClipReviews();initializeCopyCards();initializeMobileReview();
}
function initializeMobileReview(){
 if(!activeReviewAsset){try{activeReviewAsset=localStorage.getItem('ripped-last:'+TOKEN)||'';}catch(_){} }
 document.querySelectorAll('.asset[data-index]').forEach(editor=>{
  const card=reviewCard(editor.dataset.asset);
  if(card&&!editor.closest('.clip-card')){editor.classList.add('copy-editor');editor.querySelector('video')?.remove();const details=document.createElement('details');details.dataset.publishingDetails='';details.open=true;const summary=document.createElement('summary');summary.textContent='Publishing details';details.append(summary,editor);card.append(details);}
 });
 document.querySelectorAll('.clip-card').forEach(card=>{
  document.getElementById('held-'+card.dataset.asset.replaceAll(':','-'))?.remove();
  if(card.dataset.mobileInitialized)return;card.dataset.mobileInitialized='1';
  const native=card.querySelector('[data-native-edit]');
  if(native){
   const matches=[...document.querySelectorAll('.comparison')].filter(e=>e.dataset.comparisonAsset===card.dataset.asset);
   if(!matches.length||card.dataset.frozen==='1'||state.review_read_only){
    native.disabled=true;
    native.previousElementSibling.textContent=matches.length?'This review is read-only.':'Native 16:9 keeps the original frame. There are no proposed edits to compare for this clip.';
   }else native.onclick=()=>{document.getElementById('editing-workflow').open=true;matches[0].scrollIntoView();};
  }
  installReviewSwipe(card);card.addEventListener('focusin',()=>rememberReview(card));card.addEventListener('pointerdown',()=>rememberReview(card));
  card.querySelectorAll('video').forEach(video=>{
   let lastSaved=0;
   video.addEventListener('play',()=>{rememberReview(card);document.querySelectorAll('video').forEach(other=>{if(other!==video)other.pause();});});
   const retain=()=>retainReviewPosition(card,video);
   video.addEventListener('pause',retain);video.addEventListener('timeupdate',()=>{if(Date.now()-lastSaved>5000){lastSaved=Date.now();retain();}});
   // Metadata is not proof of a seekable range, especially on iOS. Retain the
   // old position but seek only through an explicit owner gesture after loading.
   const restore=()=>{
    if(video.dataset&&video.readyState>=1&&video.getAttribute('src')===video.dataset.previewSrc)video.dataset.positionRevision=card.dataset.mediaRevision;
    const t=savedPreviewPosition(card),button=card.querySelector('[data-resume-preview]');
    if(button){button.hidden=!(Number.isFinite(t)&&t>0&&t<video.duration);if(!button.hidden)button.textContent='Resume saved position ('+Math.floor(t)+'s)';}};
   if(video.readyState>=1)restore();video.addEventListener('loadedmetadata',restore);
  });
 });
 document.querySelectorAll('.clip-card').forEach(card=>{
  if(card.dataset.frozen==='1'||state.review_read_only){
   card.querySelectorAll('.asset input,.asset textarea,.asset button').forEach(control=>control.disabled=true);
  }
  const details=card.querySelector('[data-publishing-details]');if(!details)return;
  const approved=(state.clips||[]).some(c=>c.asset_id===card.dataset.asset&&c.approval_current);
  const newlyApproved=details.hidden&&approved;details.hidden=!approved;if(newlyApproved)details.open=true;
 });
 const finalSection=document.getElementById('final');if(finalSection)finalSection.hidden=!finalSection.querySelector('.asset');
 const card=reviewCard(activeReviewAsset)||document.querySelector('.clip-card');
 if(!portalInitialized){portalInitialized=true;showReviewCard(card);requestAnimationFrame(()=>showReviewCard(card,true));window.addEventListener('load',()=>showReviewCard(reviewCard(activeReviewAsset),true),{once:true});}
 else showReviewCard(card);

}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',initializeMobileReview);else initializeMobileReview();
</script>'''
