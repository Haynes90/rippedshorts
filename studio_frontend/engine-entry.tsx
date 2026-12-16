// Same-origin embedded editor. Fixed in-memory paths are never populated from URLs.
import React from 'react'
import {createRoot} from 'react-dom/client'
import {MemoryRouter,Routes,Route} from 'react-router-dom'
import StudioEditor from '../autoclip_components/upstream_studio/frontend/src/features/studio/StudioEditor'
import {ThemeProvider} from '../autoclip_components/upstream_studio/frontend/src/context/ThemeContext'
import {ToastHost} from '../autoclip_components/upstream_studio/frontend/src/ui/ToastHost'
import {engineBase} from '../autoclip_components/upstream_studio/frontend/src/services/api'
import './engine-tokens.css'
import './engine-host.css'
function Back(){React.useEffect(()=>{window.parent.postMessage({type:'ripped:editor-close'},location.origin)},[]);return <p>Return to clip review.</p>}
const embedded=document.getElementById('engine-config');if(embedded)window.RippedEngineConfig=JSON.parse(embedded.textContent||'{}')
try{if(!localStorage.getItem('autoclip-theme'))localStorage.setItem('autoclip-theme','dark')}catch{}
window.addEventListener('message',event=>{if(event.origin!==location.origin||event.source!==window.parent)return;if(event.data?.type==='ripped:pause')document.querySelectorAll('video').forEach(video=>video.pause());if(event.data?.type==='ripped:resume')window.dispatchEvent(new Event('focus'))})
function Engine(){
 engineBase()
 const blocked=window.RippedEngineConfig.readonly||window.RippedEngineConfig.frozen
 return <ThemeProvider><MemoryRouter initialEntries={['/project/'+window.RippedEngineConfig.scope+'/studio/draft'+(window.RippedEngineConfig.exportId?'?export='+encodeURIComponent(window.RippedEngineConfig.exportId):'')]}><header className="ripped-engine-brand"><strong>Ripped Shorts</strong><span>Video editor</span>{blocked&&<button onClick={()=>window.parent.postMessage({type:'ripped:editor-close'},location.origin)}>Return to clip</button>}</header>{blocked&&<p role="status">{window.RippedEngineConfig.frozen?'This submitted clip is protected from changes.':'Preview only. Changes cannot be saved in this session.'}</p>}<fieldset disabled={blocked} className="engine-authorization"><Routes><Route path="/project/:id/studio/:draftId" element={<StudioEditor/>}/><Route path="/project/:id" element={<Back/>}/></Routes></fieldset><ToastHost/></MemoryRouter></ThemeProvider>
}
createRoot(document.getElementById('engine-root')!).render(<Engine/>)
