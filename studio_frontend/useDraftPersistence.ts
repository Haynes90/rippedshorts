// Adapted from pinned AutoClip useDraftPersistence: identity/revision-bound local backup.
// Ripped remains the server authority; no upstream project save/autosave API is imported.
import {useEffect} from 'react'
import type {Draft} from './types'
export function useDraftPersistence(key:string,draft:Draft|null,restore:(draft:Draft)=>void,initial:Draft,readonly:boolean){
 useEffect(()=>{if(readonly)return;try{const old=JSON.parse(localStorage.getItem(key)||'null');
  if(old?.id===initial.id&&old?.revision===initial.revision&&Array.isArray(old?.scenes)&&old?.settings)restore(old);
  else if(old?.version===initial.revision&&old?.settings&&old?.media_revision)restore({...initial,settings:{...initial.settings,...old.settings,style:{...initial.settings.style,...old.settings.style}}});
 }catch(_){}},[key])
 useEffect(()=>{if(!draft||readonly)return;const timer=window.setTimeout(()=>{try{localStorage.setItem(key,JSON.stringify(draft))}catch(_){}},400);
  const flush=()=>{try{localStorage.setItem(key,JSON.stringify(draft))}catch(_){}};
  window.addEventListener('pagehide',flush);return()=>{clearTimeout(timer);flush();window.removeEventListener('pagehide',flush)};
 },[key,draft,readonly])
}
