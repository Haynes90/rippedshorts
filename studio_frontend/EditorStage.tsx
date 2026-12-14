// Adapted from AutoClip EditorStage@45eea05: crop drag/snap, timed caption overlay,
// source/export distinction. Ripped owns media URLs and immutable approved intervals.
import {useEffect,useRef,useState} from 'react'
import {captionAppearancePreviewStyle} from './upstream/captionAppearance'
import type {EditorData,Settings} from './types'
export function EditorStage({data,settings,onCrop}:{data:EditorData;settings:Settings;onCrop:(x:number,key:string)=>void}){
 const video=useRef<HTMLVideoElement>(null),cleanup=useRef<()=>void>(()=>{});
 const [source,setSource]=useState(false),[time,setTime]=useState(0),[error,setError]=useState('');
 const background=useRef<HTMLCanvasElement>(null),previous=useRef(data.settings);
 const point=data.points.filter(p=>p.start<=time).slice(-1)[0];
 const single=settings.mode==='single',fit=settings.mode==='blurred'||(!single&&point?.mode!=='crop');
 const crop=settings.manual_crop??(single?(settings.speaker.endsWith('left')?.14:.86):point?.crop_x??.5);
 const paint=()=>{const v=video.current,b=background.current;if(v&&b&&v.readyState>=2)b.getContext('2d')?.drawImage(v,0,0,b.width,b.height)};
 useEffect(()=>{
  const old=previous.current;previous.current=settings;
  if(!data.source_url||old===settings)return;
  setSource(true);
  const changed=data.cues.find(c=>old.caption_overrides?.[c.id]!==settings.caption_overrides?.[c.id]);
  const target=changed??(settings.captions&&!cue?data.cues[0]:undefined);
  if(target){if(source)seek(target.start+.01);else setTime(target.start+.01)}
 },[settings]);
 useEffect(()=>{if(source&&fit)paint()},[source,fit,time]);
 useEffect(()=>()=>{cleanup.current();video.current?.pause()},[]);
 const cue=data.cues.find(c=>c.start<=time&&time<c.end);
 const text=cue?(settings.caption_overrides?.[cue.id]??cue.text):source?'':data.cues[0]?.text;
 const seek=(seconds:number)=>{const v=video.current;if(!v)return;try{v.currentTime=(source?data.start:0)+seconds;setTime(seconds)}catch(_){setError('Preview is not seekable yet. Load it, then try seeking.')}};
 const toggle=async()=>{const v=video.current;if(!v)return;try{if(v.paused){if(source&&(v.currentTime<data.start||v.currentTime>=data.end))seek(0);await v.play()}else v.pause();setError('')}catch(_){setError('Tap the video Play control to allow playback.')}};
 const drag=(event:React.PointerEvent<HTMLDivElement>)=>{
  if(!source||data.frozen||data.readonly||settings.mode==='blurred')return;
  if((event.target as Element).closest('button,input'))return;
  cleanup.current();const startX=event.clientX,startCrop=crop,frameW=event.currentTarget.getBoundingClientRect().width||300;
  const key=`drag-crop:${data.asset_id}:${Date.now()}`;
  const move=(ev:PointerEvent)=>{const dx=ev.clientX-startX;if(Math.abs(dx)<4)return;
   let next=Math.max(0,Math.min(1,startCrop-dx/(frameW*Math.max(.1,(video.current?.videoWidth||16)/(video.current?.videoHeight||9)*16/9-1))));if(Math.abs(next-.5)<.025)next=.5;onCrop(Math.round(next*100)/100,key)};
  cleanup.current=()=>{window.removeEventListener('pointermove',move);window.removeEventListener('pointerup',end);window.removeEventListener('pointercancel',end)};
  const end=()=>cleanup.current();window.addEventListener('pointermove',move);window.addEventListener('pointerup',end);window.addEventListener('pointercancel',end);
 };
 return <section className="studio-stage" aria-label="Video editing preview">
  <div className="studio-preview-modes"><button type="button" aria-pressed={!source} onClick={()=>{video.current?.pause();setSource(false);setTime(0)}}>Verified render</button>
   <button type="button" disabled={!data.source_url} aria-pressed={source} onClick={()=>{video.current?.pause();setSource(true);setTime(0)}}>Interactive source draft</button></div>
  <p>{source?'Interactive draft only — not a verified render. Manual framing and caption appearance are previews.':'Current verified video. Draft changes do not alter it.'}</p>
  {!data.source_url&&<p>Interactive source framing is unavailable after local source cleanup. Existing retained-source recovery is used only for an explicit revised render.</p>}
  <div className={'studio-canvas '+(source?'draft':'')} onPointerDown={drag}>
   {source&&fit&&<canvas ref={background} width={180} height={320} aria-hidden="true"/>}
   <video onLoadedData={paint} onSeeked={paint} key={source?'source':'export'} ref={video} controls={!source} playsInline preload="metadata" src={source?data.source_url!:data.media_url}
    style={source?{objectFit:fit?'contain':'cover',objectPosition:`${crop*100}% 50%`}:undefined}
    onPlay={()=>{document.querySelectorAll('video').forEach(other=>{if(other!==video.current)other.pause()})}} onLoadedMetadata={()=>{setError("");if(source)seek(time)}}
    onTimeUpdate={()=>{const v=video.current;if(!v)return;const t=v.currentTime-(source?data.start:0);if(source&&v.currentTime>data.end){v.pause();seek(data.duration)}setTime(Math.max(0,t))}}
    onError={()=>setError('Preview could not load. Your editing draft is retained.')} />
   {source&&settings.captions&&text&&<div className="studio-caption" style={{...captionAppearancePreviewStyle(settings.style),bottom:`${data.caption_positions[settings.style.position_preset]}%`}}>{text}</div>}
   {source&&settings.mode!=='blurred'&&<div className="studio-crop-handle" aria-label="Drag framing horizontally">↔ Drag framing</div>}
  </div>
  <div className="studio-playback"><button type="button" onClick={toggle}>Play / Pause</button><button type="button" onClick={()=>seek(0)}>Restart Video</button>
   <input aria-label="Editor playback position" type="range" min="0" max={data.duration} step=".05" value={Math.min(time,data.duration)} onChange={e=>seek(Number(e.target.value))}/></div>
  {!source&&settings.captions&&<div className="studio-caption-sample"><small>Draft caption appearance sample</small><span style={captionAppearancePreviewStyle(settings.style)}>{text}</span></div>}
  {error&&<p role="alert">{error}</p>}
 </section>
}
