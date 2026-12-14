"""Studio frontend bridge; existing review APIs remain authoritative."""
SCRIPT=r'''<link rel="stylesheet" href="/api/ripped-shorts/studio/studio.css"><script>
let studioLoading=null;
async function studioLibrary(){
 if(window.RippedStudio)return;
 if(!studioLoading)studioLoading=new Promise((resolve,reject)=>{const script=document.createElement('script');script.src='/api/ripped-shorts/studio/studio.js';script.onload=resolve;script.onerror=()=>{studioLoading=null;reject(new Error('Editor could not load. Your video and drafts are preserved.'));};document.head.append(script);});
 await studioLoading;
}
async function editorData(asset){const response=await fetch('/api/ripped-shorts/review/'+TOKEN+'/clip/'+encodeURIComponent(asset)+'/editor',{cache:'no-store'});const data=await reviewJson(response);if(data.version!==1||data.asset_id!==asset)throw new Error('Editor identity changed. Refresh the saved review before editing.');return data;}
async function openStudio(editor){
 if(!editor.open){editor.closest('.clip-card').dataset.studioOpen='0';editor.querySelectorAll('video').forEach(v=>v.pause());return;}
 const parent=editor.closest('.clip-card');parent.dataset.studioOpen='1';parent.querySelector(':scope > video')?.pause();
 if(editor.dataset.studioMounted==='1')return;
 const card=editor.closest('.clip-card'),asset=card.dataset.asset,host=editor.querySelector('[data-studio-root]');
 try{const data=await editorData(asset);await studioLibrary();if(data.media_revision!==card.dataset.mediaRevision)throw new Error('Video revision changed. Refresh before editing.');
  card.querySelector('video')?.pause();editor.dataset.editVersion=data.edit_version;
  window.RippedStudio.mount(host,data,{
   key:'ripped-video:'+TOKEN+':'+asset+':'+data.media_revision,
   save:(button,settings)=>saveVideoSettings(button,settings),
   close:()=>{editor.querySelectorAll('video').forEach(v=>v.pause());editor.open=false;card.scrollIntoView({block:'start'});},
   generateCover:async options=>{
    const index=(state.items||[]).find(i=>i.asset_id===asset)?.index;
    if(index!==undefined&&document.getElementById('title-'+index)?.value!==data.title)throw new Error('Save the publishing title first, then reopen the editor before generating its thumbnail.');
    const body={options,media_revision:data.media_revision,video_title:data.title};
    const response=await fetch('/api/ripped-shorts/review/'+TOKEN+'/clip/'+encodeURIComponent(asset)+'/cover',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    try{await reviewJson(response);}catch(error){const latest=await editorData(asset);if(JSON.stringify(latest.cover_request?.cover_options)!==JSON.stringify(options)&&!(latest.cover_ready&&JSON.stringify(latest.cover)===JSON.stringify(options)))throw error;}
    for(let attempt=0;attempt<15;attempt++){const latest=await editorData(asset);if(latest.cover_request?.status==='held')throw new Error('Thumbnail preparation is held. Your current video and previous thumbnail are preserved.');if(latest.cover_ready&&JSON.stringify(latest.cover)===JSON.stringify(options)){await refreshReviewState();return latest;}await new Promise(resolve=>setTimeout(resolve,2000));}
    return editorData(asset);
   },
   selectCover:async()=>{
    await refreshReviewState();const item=(state.items||[]).find(i=>i.asset_id===asset);
    if(!item||!item.cover_ready)throw new Error('Approve this clip and prepare a current thumbnail before confirming it.');
    if(document.getElementById('title-'+item.index)?.value!==item.video_title)throw new Error('Save the publishing title before selecting its thumbnail.');
    const control=document.getElementById('thumbnail-'+item.index);if(!control)throw new Error('Publishing fields are unavailable.');control.checked=true;rememberDraft(item.index);
    const saved=await saveAsset(item.index);const confirmed=(saved.review?.items||[]).find(i=>i.asset_id===asset);
    if(!confirmed?.thumbnail_receipt_id)throw new Error('Thumbnail selection is not confirmed. Your publishing draft is preserved.');
   }
  });editor.dataset.studioMounted='1';
 }catch(error){host.textContent=error.message;editor.dataset.studioMounted='';}
}
function beginRejection(asset){const card=reviewCard(asset),details=card.querySelector('[data-review-problem]');details.open=true;details.querySelector('select')?.focus({preventScroll:true});details.scrollIntoView({block:'nearest'});}
async function rejectAndNext(asset){
 if(navigationSaves.has(asset))return navigationSaves.get(asset);
 const operation=(async()=>{if(await clipDecision(asset,'reject')===true)navigateReview(1);})().finally(()=>{navigationSaves.delete(asset);updateClipControls(clipParts(asset));});navigationSaves.set(asset,operation);updateClipControls(clipParts(asset));return operation;
}
</script>'''
