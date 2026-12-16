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
window.addEventListener('message',event=>{if(event.origin!==location.origin||event.source!==window.parent)return;if(event.data?.type==='ripped:pause')document.querySelectorAll('video').forEach(video=>video.pause());if(event.data?.type==='ripped:resume')window.dispatchEvent(new Event('focus'))})
function Engine(){
 engineBase()
 const blocked=window.RippedEngineConfig.readonly||window.RippedEngineConfig.frozen
 return <ThemeProvider><MemoryRouter initialEntries={['/project/'+window.RippedEngineConfig.scope+'/studio/draft'+(window.RippedEngineConfig.exportId?'?export='+encodeURIComponent(window.RippedEngineConfig.exportId):'')]}><button className="engine-return" onClick={()=>window.parent.postMessage({type:'ripped:editor-close'},location.origin)}>Return to clip</button>{blocked&&<p role="status">{window.RippedEngineConfig.frozen?'This media is frozen. Existing approvals remain protected.':'Technical validation session: no owner edits or approvals.'}</p>}<p className="engine-font-note">Fonts use the bundled AutoClip assets. Rounded uses the bundled sans fallback because the upstream rounded family is platform-specific.</p><p className="engine-boundary-note">Speech boundaries stay validated in Ripped Shorts. Use Request Adjustment in clip review for passage changes.</p><fieldset disabled={blocked} className="engine-authorization"><Routes><Route path="/project/:id/studio/:draftId" element={<StudioEditor/>}/><Route path="/project/:id" element={<Back/>}/></Routes></fieldset><ToastHost/></MemoryRouter></ThemeProvider>
}
createRoot(document.getElementById('engine-root')!).render(<Engine/>)
