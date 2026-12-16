import React from 'react'
import Original,{ExportTimelineStrip}from'../autoclip_components/upstream_studio/frontend/src/features/studio/editor/TimelineStrip'
export{ExportTimelineStrip}
export default function SourceTimeline(props:React.ComponentProps<typeof Original>){return <ExportTimelineStrip time={props.clipTime} duration={props.timeline.totalDuration} playing={props.playing} muted={props.muted} onTogglePlay={props.onTogglePlay} onToggleMute={props.onToggleMute} onSeek={props.onSeekClipTime}/>}
