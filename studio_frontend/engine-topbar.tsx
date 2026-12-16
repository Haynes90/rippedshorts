// Host export policy adapter: render the edited draft, never a clean-source bypass.
import React from 'react'
import OriginalTopbar from '../autoclip_components/upstream_studio/frontend/src/features/studio/editor/EditorTopbar'
export default function EngineTopbar(props:React.ComponentProps<typeof OriginalTopbar>){
 const {onExportCleanSource,...rest}=props
 return <OriginalTopbar {...rest}/>
}
