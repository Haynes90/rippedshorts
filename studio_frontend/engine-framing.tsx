import React from 'react'
import {Segmented} from '../autoclip_components/upstream_studio/frontend/src/ui'
import type{Draft}from'../autoclip_components/upstream_studio/frontend/src/features/studio/types'
declare module '../autoclip_components/upstream_studio/frontend/src/features/studio/types'{interface Draft{ripped_source_region?:number[]|null;ripped_framing_mode?:'auto'|'single'|'active'|'blurred'}}
export default function FramingMode({draft,patch}:{draft:Draft;patch:(value:Partial<Draft>)=>void}){
 return <section className="engine-mode"><p>Framing mode</p><Segmented value={draft.ripped_framing_mode||'auto'} options={[{value:'auto',label:'Automatic'},{value:'single',label:'Single speaker'},{value:'active',label:'Active speaker'},{value:'blurred',label:'Blurred full frame'}]} onChange={mode=>patch({ripped_source_region:mode==='single'?draft.ripped_source_region:null,ripped_framing_mode:mode,layout:mode==='blurred'?'blur':'crop'})}/><small>Use Auto-frame to refresh speaker tracking. Manual crop edits remain editable.</small></section>
}
