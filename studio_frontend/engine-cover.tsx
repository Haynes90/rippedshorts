import '../autoclip_components/upstream_studio/frontend/src/features/studio/styles/quick-output-cover.css'
import React,{useState} from 'react'
import OriginalCover from '../autoclip_components/upstream_studio/frontend/src/features/studio/ExportCover'
import {request} from '../autoclip_components/upstream_studio/frontend/src/services/api'
import {studioApi,type SourcePreview} from '../autoclip_components/upstream_studio/frontend/src/features/studio/api'
const CoverWithSourceGate=OriginalCover as React.ComponentType<React.ComponentProps<typeof OriginalCover>&{rippedSourceReady?:boolean}>
export default function EngineCover(props:React.ComponentProps<typeof OriginalCover>&{sourcePreview?:SourcePreview;onPrepareSource?:(automatic?:boolean)=>Promise<void>}){
 const [status,setStatus]=useState('')
 const [sourceReady,setSourceReady]=useState(false),[checked,setChecked]=useState(false),[sourceError,setSourceError]=useState(false),[checkEpoch,setCheckEpoch]=useState(0)
 const sourceAvailable=window.RippedEngineConfig.sourceAvailable===true
 const blocked=window.RippedEngineConfig.readonly||window.RippedEngineConfig.frozen
 React.useEffect(()=>{const controller=new AbortController();setChecked(false);setSourceError(false);void studioApi.previewStatus(props.projectId,controller.signal).then(next=>{if(controller.signal.aborted)return;setChecked(true);setSourceReady(next.status==='completed');if(next.status!=='completed'&&!blocked)void props.onPrepareSource?.(checkEpoch===0)}).catch(()=>{if(!controller.signal.aborted){setChecked(true);setSourceError(true)}});return()=>controller.abort()},[props.projectId,props.job.job_id,props.onPrepareSource,blocked,sourceAvailable,checkEpoch])
 const ready=sourceAvailable&&(sourceReady||props.sourcePreview?.status==='completed')
 const at=props.currentTime,span=props.job.preview_timeline?.find(s=>at!==undefined&&at>=s[0]&&at<=s[1])
 const relative=span&&at!==undefined?span[2]+at-span[0]:undefined
 React.useEffect(()=>{const receive=(event:MessageEvent)=>{if(event.origin===location.origin&&event.source===window.parent&&event.data?.type==='ripped:cover-result')setStatus(event.data.message)};window.addEventListener('message',receive);return()=>window.removeEventListener('message',receive)},[])
 const sourceStatus=!ready?<section aria-label="Thumbnail footage"><p role="status">{blocked?'Original footage is unavailable in this protected preview. Existing video and artwork are preserved.':sourceError||props.sourcePreview?.status==='failed'?'Original footage is unavailable right now. Your current video and artwork are preserved.':'Preparing thumbnail frames…'}</p>{checked&&!blocked&&(sourceError||props.sourcePreview?.status==='failed')&&<button type="button" onClick={()=>setCheckEpoch(value=>value+1)}>Try footage preparation again</button>}</section> : null
 return <>{sourceStatus}<CoverWithSourceGate {...props} currentTime={relative} rippedSourceReady={ready}/><button type="button" onClick={async()=>{try{const value=await request<{ready:boolean}>('/publish/covers/confirmation');if(!value.ready)throw Error('Generate and review the current thumbnail first.');setStatus('Confirming in the existing review workflow…');window.parent.postMessage({type:'ripped:confirm-cover'},location.origin)}catch(e){setStatus((e as Error).message)}}}>Use this thumbnail</button><p role="status">{status}</p></>
}
