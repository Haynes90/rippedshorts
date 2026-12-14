// Adapted from pinned AutoClip EditorInspector: frame/captions/cover tabs and
// supported CaptionAppearance presets. No template installer or transcript editor.
import {useState} from 'react'
import {ExportCover} from './ExportCover'
import {Segmented} from './upstream/ui'
import {CAPTION_FONT_OPTIONS,CAPTION_SIZE_OPTIONS,CAPTION_COLOR_OPTIONS,CAPTION_POSITION_OPTIONS} from './upstream/captionAppearance'
import type {EditorData,Settings,Cover} from './types'
export function EditorInspector({data,settings,cover,patch,patchCover,generateCover,selectCover}:{data:EditorData;settings:Settings;cover:Cover;patch:(s:Partial<Settings>)=>void;patchCover:(s:Partial<Cover>)=>void;generateCover:()=>void;selectCover:()=>void}){
 const [tab,setTab]=useState('frame'),blocked=data.frozen||data.readonly;
 const presets=(name:string,values:readonly {value:string}[],value:string,change:(v:string)=>void)=><label>{name}<select aria-label={name} disabled={blocked} value={value} onChange={e=>change(e.target.value)}>{values.map(v=><option key={v.value} value={v.value}>{v.value.replaceAll('_',' ')}</option>)}</select></label>;
 return <section className="studio-inspector"><Segmented value={tab} onChange={setTab} ariaLabel="Video editor section" options={[{value:'frame',label:'Framing'},{value:'captions',label:'Burned-in captions'},{value:'cover',label:'Thumbnail'}]}/>
  {tab==='frame'&&<fieldset disabled={blocked}><legend>Framing</legend>
   <label>Framing mode<select aria-label="Framing mode" value={settings.mode} onChange={e=>patch({mode:e.target.value as Settings['mode'],manual_crop:undefined})}>
    <option value="auto">Automatic framing</option><option value="single">Single speaker</option><option value="active">Active-speaker switching</option><option value="blurred">Original full frame with blurred background</option></select></label>
   <label>Speaker position<select aria-label="Speaker position" value={settings.speaker} onChange={e=>patch({mode:'single',manual_crop:undefined,speaker:e.target.value})}>{['left','right','top_left','top_right','bottom_left','bottom_right'].map(v=><option key={v}>{v}</option>)}</select></label>
   <label>Manual horizontal crop<input aria-label="Manual horizontal crop" type="range" min="0" max="1" step=".01" disabled={settings.mode==='blurred'} value={settings.manual_crop??.5} onChange={e=>patch({mode:'single',manual_crop:Number(e.target.value)})}/></label>
   <button type="button" onClick={()=>patch({mode:'auto',manual_crop:undefined})}>Reset to automatic</button>
   <p>Draft tracking uses the last available camera positions. Speaker positions are approximate. The revised preview detects speakers again and keeps the full frame when uncertain.</p>
  </fieldset>}
  {tab==='captions'&&<fieldset disabled={blocked}><legend>Burned-in video captions</legend><label><input type="checkbox" aria-label="Enable burned-in captions" checked={settings.captions} onChange={e=>patch({captions:e.target.checked})}/> Enable captions</label>
   {presets('Caption font',CAPTION_FONT_OPTIONS,settings.style.font_preset,v=>patch({style:{...settings.style,font_preset:v as any}}))}
   {presets('Caption size',CAPTION_SIZE_OPTIONS,settings.style.size_preset,v=>patch({style:{...settings.style,size_preset:v as any}}))}
   {presets('Caption color',CAPTION_COLOR_OPTIONS,settings.style.color_preset,v=>patch({style:{...settings.style,color_preset:v as any}}))}
   {presets('Caption position',CAPTION_POSITION_OPTIONS,settings.style.position_preset,v=>patch({style:{...settings.style,position_preset:v as any}}))}
   <p>These are visual caption corrections only. Source transcripts, speech timing and validated cut points remain unchanged.</p>
   <details><summary>Correct an individual caption</summary>{data.cues.map((cue,i)=><label key={cue.id}>Caption {i+1} · {cue.start.toFixed(1)}s<textarea aria-label={'Caption text '+(i+1)} maxLength={500} value={settings.caption_overrides?.[cue.id]??cue.original} onChange={e=>patch({caption_overrides:{...settings.caption_overrides,[cue.id]:e.target.value}})}/></label>)}</details>
  </fieldset>}
  {tab==='cover'&&<ExportCover data={data} cover={cover} patchCover={patchCover} generateCover={generateCover} selectCover={selectCover} blocked={blocked}/>}
 </section>
}
