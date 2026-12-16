import '../autoclip_components/upstream_studio/frontend/src/features/studio/styles/quick-output-cover.css'
import React,{useState} from 'react'
import OriginalCover from '../autoclip_components/upstream_studio/frontend/src/features/studio/ExportCover'
import {request} from '../autoclip_components/upstream_studio/frontend/src/services/api'
export default function EngineCover(props:React.ComponentProps<typeof OriginalCover>){
 const [status,setStatus]=useState('')
 const at=props.currentTime,span=props.job.preview_timeline?.find(s=>at!==undefined&&at>=s[0]&&at<=s[1])
 const relative=span&&at!==undefined?span[2]+at-span[0]:undefined
 React.useEffect(()=>{const receive=(event:MessageEvent)=>{if(event.origin===location.origin&&event.source===window.parent&&event.data?.type==='ripped:cover-result')setStatus(event.data.message)};window.addEventListener('message',receive);return()=>window.removeEventListener('message',receive)},[])
 return <><OriginalCover {...props} currentTime={relative}/><button type="button" onClick={async()=>{try{const value=await request<{ready:boolean}>('/publish/covers/confirmation');if(!value.ready)throw Error('Generate and review the current thumbnail first.');setStatus('Confirming in the existing review workflow…');window.parent.postMessage({type:'ripped:confirm-cover'},location.origin)}catch(e){setStatus((e as Error).message)}}}>Use this thumbnail</button><p role="status">{status}</p></>
}
