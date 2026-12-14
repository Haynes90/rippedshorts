// Host integration of pinned AutoClip's stage/inspector/reducer patterns.
// Ripped supplies all auth, asset identities, revisions, rendering and retention.
import React,{useEffect,useMemo,useReducer,useState} from 'react'
import {createRoot,Root} from 'react-dom/client'
import {editorReducer,initialEditorState} from './upstream/editorReducer'
import {EditorStage} from './EditorStage'
import {EditorInspector} from './EditorInspector'
import {useDraftPersistence} from './useDraftPersistence'
import type {EditorData,Draft,Settings,Cover} from './types'
import './studio.css'
interface Host {key:string;save:(button:HTMLButtonElement,settings:Settings)=>Promise<any>;generateCover:(cover:Cover)=>Promise<EditorData>;selectCover:()=>Promise<void>;close:()=>void}
function StudioEditor({data,host}:{data:EditorData;host:Host}){
 const [state,dispatch]=useReducer(editorReducer,initialEditorState),[current,setCurrent]=useState(data),[message,setMessage]=useState(''),[busy,setBusy]=useState(false);
 const initial=useMemo<Draft>(()=>({id:data.asset_id,revision:data.edit_version,updated_at:'',scenes:[{id:data.asset_id,start:data.start,end:data.end}],settings:data.settings,cover:data.cover}),[data.asset_id,data.media_revision]);
 useEffect(()=>{dispatch({type:'INIT',draft:initial,serverSnapshot:JSON.stringify(initial)})},[initial]);
 useDraftPersistence(host.key,state.draft,draft=>dispatch({type:'INIT',draft,serverSnapshot:JSON.stringify(initial)}),initial,data.readonly||data.frozen);
 const draft=state.draft;if(!draft)return <p role="status">Loading editor…</p>;
 const blocked=data.frozen||data.readonly||busy;
 const patch=(changes:Partial<Settings>,key?:string)=>dispatch({type:'PATCH',changes:{settings:{...draft.settings,...changes}},coalesceKey:key});
 const render=async(button:HTMLButtonElement)=>{
  setBusy(true);setMessage('Saving one combined video revision…');
  try{const result=await host.save(button,draft.settings);if(!result)throw new Error('Revision save is not confirmed. Check processing before retrying.');
   dispatch({type:'COMMIT_SAVED',serverDraft:{...draft,revision:result.video_edit?.version??draft.revision},preserveLocalIfChanged:true,sentSnapshot:JSON.stringify(draft)});
   setMessage(result.video_edit?.status==='already_current'?'These settings already match this preview.':'Revised preview requested. Review the new video before approving it.');
  }catch(error){setMessage((error as Error).message)}finally{setBusy(false)}
 };
 const generateCover=async()=>{setBusy(true);setMessage('Generating from the selected frame of the current verified video…');try{const next=await host.generateCover(draft.cover);setCurrent(next);setMessage(next.cover_ready?'Thumbnail ready. Review it, then confirm the selection.':'Thumbnail request saved; check its current status before retrying.')}catch(error){setMessage((error as Error).message)}finally{setBusy(false)}};
 return <div className="ripped-studio" data-studio-ready="1" onTouchStart={e=>e.stopPropagation()}>
  <header><h3>Edit Video · {data.title}</h3><button type="button" onClick={host.close}>Return to clip</button></header>
  {(data.frozen||data.readonly)&&<p role="status">{data.message||'This asset is frozen or this session is read-only. Its saved media and approval remain protected.'}</p>}
  <div className="studio-history"><button type="button" disabled={blocked||!state.past.length} onClick={()=>dispatch({type:'UNDO'})}>Undo</button><button type="button" disabled={blocked||!state.future.length} onClick={()=>dispatch({type:'REDO'})}>Redo</button></div>
  <EditorStage data={current} settings={draft.settings} onCrop={(x,key)=>patch({mode:'single',manual_crop:x},key)}/>
  <EditorInspector data={{...current,frozen:blocked}} settings={draft.settings} cover={draft.cover} patch={patch} patchCover={changes=>dispatch({type:'PATCH',changes:{cover:{...draft.cover,...changes}}})} generateCover={generateCover} selectCover={async()=>{try{await host.selectCover();setMessage('Thumbnail selection saved with the existing publishing copy.')}catch(error){setMessage((error as Error).message)}}}/>
  <button type="button" data-studio-render disabled={blocked} onClick={e=>render(e.currentTarget)}>Generate Revised Preview</button>
  <p role="status" data-studio-status>{message||'Draft controls are previews. Only a verified rendered revision can be approved.'}</p>
 </div>
}
const roots=new WeakMap<Element,Root>();
(window as any).RippedStudio={mount(element:Element,data:EditorData,host:Host){let root=roots.get(element);if(!root){root=createRoot(element);roots.set(element,root)}root.render(<StudioEditor key={[data.asset_id,data.media_revision,data.edit_version,data.title,data.cover_allowed,data.frozen,data.readonly].join(':')} data={data} host={host}/>)}};
