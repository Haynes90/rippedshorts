"""Embedded original AutoClip engine in the established owner review shell."""
SCRIPT=r'''<style>
body[data-editor-active="1"]{overflow:hidden}
body[data-editor-active="1"] .finish{display:none!important}
.clip-card details[data-video-editor][open]{position:fixed!important;inset:0;z-index:1000;display:flex;flex-direction:column;margin:0!important;border:0!important;border-radius:0!important;padding:0!important;background:#07131d;overflow:hidden}
.clip-card details[data-video-editor][open]>summary{display:none}
.clip-card details[data-video-editor][open] [data-studio-root]{flex:1;min-height:0;height:100vh;height:100dvh;overflow:hidden}
.ripped-editor-frame{display:block;width:100%;height:100%;border:0}
</style><script>
async function editorData(asset){const response=await fetch('/api/ripped-shorts/review/'+TOKEN+'/clip/'+encodeURIComponent(asset)+'/editor',{cache:'no-store'});return reviewJson(response);}
async function openStudio(editor){
 const card=editor.closest('.clip-card'),asset=card.dataset.asset,host=editor.querySelector('[data-studio-root]');
 let frame=host.querySelector('iframe');
 if(!editor.open){delete document.body.dataset.editorActive;card.dataset.studioOpen='0';frame?.contentWindow?.postMessage({type:'ripped:pause'},location.origin);return;}
 document.body.dataset.editorActive='1';card.dataset.studioOpen='1';card.querySelector(':scope > video')?.pause();
 if(frame){frame.contentWindow.postMessage({type:'ripped:resume'},location.origin);return;}
 frame=document.createElement('iframe');frame.title='Ripped Shorts video editor';frame.dataset.engineFrame='1';frame.className='ripped-editor-frame';frame.src='/api/ripped-shorts/review/'+TOKEN+'/clip/'+encodeURIComponent(asset)+'/engine';host.replaceChildren(frame);
 const receive=async event=>{
  if(event.origin!==location.origin||event.source!==frame.contentWindow)return;
  if(event.data?.type==='ripped:editor-close'){
   frame.contentWindow?.postMessage({type:'ripped:pause'},location.origin);editor.open=false;delete document.body.dataset.editorActive;card.dataset.studioOpen='0';
   try{await readClipReview()}catch(_){};card.scrollIntoView({block:'start'});
  }
  if(event.data?.type==='ripped:confirm-cover'){
   let message='';try{
    await refreshReviewState();const item=(state.items||[]).find(i=>i.asset_id===asset);
    if(!item||!item.cover_ready)throw new Error('Approve this clip and prepare a current thumbnail before confirming it.');
    if(document.getElementById('title-'+item.index)?.value!==item.video_title)throw new Error('Save the publishing title before confirming the thumbnail.');
    const control=document.getElementById('thumbnail-'+item.index);if(!control)throw new Error('Publishing fields are unavailable.');
    control.value=item.cover_receipt_id;control.dataset.title=item.video_title;control.disabled=false;control.checked=true;rememberDraft(item.index);
    const saved=await saveAsset(item.index);const confirmed=(saved.review?.items||[]).find(i=>i.asset_id===asset);
    if(!confirmed?.thumbnail_receipt_id)throw new Error('Thumbnail confirmation is uncertain. Reconcile saved copy before retrying.');
    message='Thumbnail selection saved with this exact media and publishing title.';
   }catch(error){message=error.message}
   frame.contentWindow?.postMessage({type:'ripped:cover-result',message},location.origin);
  }
 };
 window.addEventListener('message',receive);
}
async function rejectAndNext(asset){
 if(navigationSaves.has(asset))return navigationSaves.get(asset);
 const operation=(async()=>{if(await clipDecision(asset,'reject')===true)navigateReview(1);})().finally(()=>{navigationSaves.delete(asset);updateClipControls(clipParts(asset));});navigationSaves.set(asset,operation);updateClipControls(clipParts(asset));return operation;
}
</script>'''
