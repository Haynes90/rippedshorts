// Host export policy adapter: render the edited draft, never a clean-source bypass.
import React from 'react'
import OriginalTopbar from '../autoclip_components/upstream_studio/frontend/src/features/studio/editor/EditorTopbar'
import i18n from '../autoclip_components/upstream_studio/frontend/src/i18n'
i18n.addResource('en','translation','项目','Return to clip')
export default function EngineTopbar(props:React.ComponentProps<typeof OriginalTopbar>){
 const {onExportCleanSource,...rest}=props
 return <OriginalTopbar {...rest} onBackOverview={()=>window.parent.postMessage({type:'ripped:editor-close'},location.origin)}/>
}
