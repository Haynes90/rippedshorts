// Input-only compatibility for existing verified whole-camera source regions.
// The original Stage, crop controls, playback and overlays remain authoritative.
import React,{useLayoutEffect}from'react'
import Original from '../autoclip_components/upstream_studio/frontend/src/features/studio/editor/EditorStage'
import {cropAt,frameModeAt}from '../autoclip_components/upstream_studio/frontend/src/features/studio/types'
export default function EngineStage(props:React.ComponentProps<typeof Original>){
 const region=props.draft.ripped_source_region
 useLayoutEffect(()=>{
  const video=props.video.current;if(props.showingExport||!video||!region)return
  const holder=video.parentElement;if(!holder)return
  const previous=video.style.cssText
  const apply=()=>{if(!video.videoWidth||!holder.clientWidth||!holder.clientHeight)return
   const [x,y,w,h]=region,sw=holder.clientWidth,sh=holder.clientHeight
   const fit=props.draft.layout!=='crop'||frameModeAt(props.scene,props.currentTime)==='fit'
   const scale=fit?Math.min(sw/w,sh/h):Math.max(sw/w,sh/h)
   const cx=cropAt(props.scene,props.currentTime,props.draft.crop_x??.5)
   Object.assign(video.style,{position:'absolute',objectFit:'fill',width:video.videoWidth*scale+'px',height:video.videoHeight*scale+'px',left:((fit?(sw-w*scale)/2:-(w*scale-sw)*cx)-x*scale)+'px',top:((sh-h*scale)/2-y*scale)+'px'})}
  const observer=new ResizeObserver(apply);observer.observe(holder);video.addEventListener('loadedmetadata',apply);apply()
  return()=>{observer.disconnect();video.removeEventListener('loadedmetadata',apply);video.style.cssText=previous}
 },[region,props.showingExport,props.draft,props.scene,props.currentTime,props.video])
 return <Original {...props}/>
}
