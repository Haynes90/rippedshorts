// Adapted from pinned AutoClip ExportCover: actual-frame selection, preview and title styles.
// Its external image/provider/project services are excluded; Ripped retains the media receipt.
import {useRef,useEffect} from 'react'
import type {EditorData,Cover} from './types'
export function ExportCover({data,cover,patchCover,generateCover,selectCover,blocked}:{data:EditorData;cover:Cover;patchCover:(c:Partial<Cover>)=>void;generateCover:()=>void;selectCover:()=>void;blocked:boolean}){
 const frame=useRef<HTMLVideoElement>(null);
 const seek=()=>{if(frame.current?.readyState)frame.current.currentTime=cover.frame_time};
 useEffect(seek,[cover.frame_time]);
 return (<fieldset disabled={blocked}><legend>Thumbnail</legend>{data.cover_url&&<img className="studio-cover" src={data.cover_url} alt="Current retained thumbnail"/>}
   <div className="studio-art" data-style={cover.style}>
    <video muted playsInline ref={frame} src={data.media_url} preload="metadata" onLoadedMetadata={seek}/>
    <strong>{cover.title_text}</strong>
   </div>
   <label>Frame time within this clip<input aria-label="Thumbnail frame time" type="range" min="0" max={Math.max(0,data.duration-.05)} step=".1" value={cover.frame_time} onChange={e=>patchCover({frame_time:Number(e.target.value)})}/></label>
   <label>Thumbnail title text<input aria-label="Thumbnail title text" maxLength={150} value={cover.title_text} onChange={e=>patchCover({title_text:e.target.value})}/></label>
   <p>Thumbnail text does not change the independently approved YouTube Shorts title.</p>
   <label>Thumbnail style<select aria-label="Thumbnail style" value={cover.style} onChange={e=>patchCover({style:e.target.value as Cover['style']})}>{['plain','impact','card'].map(v=><option key={v}>{v}</option>)}</select></label>
   <button type="button" disabled={!data.cover_allowed} onClick={generateCover}>Generate thumbnail</button><button type="button" disabled={!data.cover_ready||data.cover.frame_time!==cover.frame_time||data.cover.title_text!==cover.title_text||data.cover.style!==cover.style} onClick={selectCover}>Confirm this thumbnail</button>
   <p>{!data.cover_allowed&&"Approve the clip and save its publishing title before preparing a thumbnail. "}Generating a thumbnail never approves it. Confirmation uses the existing publishing-copy save.</p>
  </fieldset>);}
