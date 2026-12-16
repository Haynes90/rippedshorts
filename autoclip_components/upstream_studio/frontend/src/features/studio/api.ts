import {engineBase,request} from '../../services/api'
import type {Draft,Workspace,RenderJob,SubtitleCue,FramingStatus,AutoFrameResult} from './types'
export {errorText} from './errorText'
export type SourcePreview={status:'idle'|'queued'|'running'|'completed'|'failed'|'cancelled';version?:string;error?:string;recommended?:boolean}
const project=(id:string)=>{if(id!==window.RippedEngineConfig.scope)throw Error('Editor source identity changed');return '/studio/asset'}
const id=(value:string)=>{if(!/^[A-Za-z0-9:_-]{1,180}$/.test(value))throw Error('Invalid revision identity');return encodeURIComponent(value)}
export const exportCoverSlot=(_job:RenderJob)=>'youtube'
export const exportPoster=(_pid:string,job:RenderJob,stamp=0)=>job.cover_revision?engineBase()+'/publish/covers/asset/clips/studio-'+id(job.job_id)+'/file?t='+stamp:undefined
export const studioApi={
 get:async(pid:string,signal?:AbortSignal)=>{const data=await request<Workspace&{ripped_source_available?:boolean;ripped_caption_contract?:Window['RippedEngineConfig']['captionContract']}>(project(pid),'GET',undefined,signal);if(typeof data.ripped_source_available==='boolean')window.RippedEngineConfig.sourceAvailable=data.ripped_source_available;if(data.ripped_caption_contract)window.RippedEngineConfig.captionContract=data.ripped_caption_contract;return data},
 save:async(pid:string,draft:Draft)=>{const key=crypto.randomUUID();try{return await request<Draft>(project(pid)+'/draft','PUT',{draft,request_key:key})}catch(error){const observed=await request<Workspace&{ripped_save_receipt?:string}>(project(pid)).catch(()=>null);if(observed?.ripped_save_receipt===key){const saved=observed.drafts.find(d=>d.id===draft.id);if(saved)return saved}throw error}},
 export:async(pid:string,draftId:string,revision:number,snapshot:Draft,_variant?:string,options?:{cleanSource?:boolean})=>{try{return await request<RenderJob>(project(pid)+'/export','POST',{draft_id:draftId,revision,snapshot,clean_source:!!options?.cleanSource})}catch(error){const status=(error as {response?:{status?:number}})?.response?.status;if(status&&status>=400&&status<500&&status!==408)throw error;const observed=await request<Workspace>(project(pid)).catch(()=>null);const job=observed?.jobs.find(j=>!j.job_id.startsWith('media-')&&j.draft_id===draftId&&j.revision===revision);if(job)return job;throw error}},
 video:(pid:string,jobId:string,download=false)=>engineBase()+project(pid)+'/exports/'+id(jobId)+'/video'+(download?'?download=1':''),
 source:(pid:string)=>engineBase()+project(pid)+'/source',
 // Both modes serve the same identity-validated retained source. A synthetic
 // version query reloads a playing video without creating different media.
 compatibleSource:(pid:string,_version:string)=>engineBase()+project(pid)+'/source',
 previewStatus:async(pid:string,signal?:AbortSignal)=>{const result=await request<SourcePreview>(project(pid)+'/source-preview','GET',undefined,signal);if(result.status==='completed')window.RippedEngineConfig.sourceAvailable=true;return result},
 preparePreview:async(pid:string,_automatic:boolean,signal?:AbortSignal)=>{const result=await request<SourcePreview>(project(pid)+'/source-preview','POST',{},signal);if(result.status==='completed')window.RippedEngineConfig.sourceAvailable=true;return result},
 subtitles:(pid:string,_draftId:string|undefined,_width:number,_height:number,_style:Draft['subtitle_style'],signal?:AbortSignal,_limit?:number|null)=>request<{cues:SubtitleCue[];line_limit:number}>(project(pid)+'/subtitles','GET',undefined,signal),
 framingStatus:()=>request<FramingStatus>('/studio/framing/status'),
 framingInstall:async():Promise<never>=>{throw Error('Native installation is disabled; use the configured existing framing runtime')},
 autoFrame:(pid:string,draft:Draft,_trigger?:string)=>request<AutoFrameResult>(project(pid)+'/auto-frame','POST',draft),
 frame:(pid:string,at:number)=>engineBase()+project(pid)+'/frame?at='+encodeURIComponent(at),
 titlePreview:async(pid:string,draft:Draft,signal?:AbortSignal,_kind?:string)=>{const response=await fetch(engineBase()+project(pid)+'/title-preview',{method:'POST',credentials:'same-origin',signal,headers:{'Content-Type':'application/json'},body:JSON.stringify(draft)});if(!response.ok)throw Error('Title preview unavailable');return response.blob()},
 applyCaptionStyle:async(..._args:unknown[]):Promise<{updated_count:number}>=>{throw Error('Apply styles to each selected clip; batch changes are not enabled')},
 variantCover:(_pid:string,_variant:string,_stamp=0)=>'',
 variantCoverDesign:async(..._args:unknown[]):Promise<any>=>{throw Error('Use this asset revision-bound cover')},
 variantCoverJob:async(..._args:unknown[]):Promise<any>=>{throw Error('Use this asset revision-bound cover')},
 redesignVariantCover:async(..._args:unknown[]):Promise<any>=>{throw Error('Use this asset revision-bound cover')},
 kitUrl:(path:string)=>{if(!path.startsWith('/publish/covers/')||path.includes('..')||path.includes('\\'))throw Error('Invalid cover route');return engineBase()+path}
}
