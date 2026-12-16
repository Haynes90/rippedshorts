"""Source-region input adapter; all output layout/captions remain original AutoClip."""
from backend.services.studio import original_packaging_render as _original
from autoclip_components.engine_context import current
globals().update({k:v for k,v in vars(_original).items() if not k.startswith('__')})
def scene_video_graph(draft,scene,index,ass_path,w,h):
    graph,last=_original.scene_video_graph(draft,scene,index,ass_path,w,h)
    region=current().source_region
    if not region:return graph,last
    x,y,rw,rh=region;uses=graph.count('[0:v]')
    if not uses:raise ValueError('Original graph has no source input for verified camera region')
    labels=[f'ripped_roi_{i}' for i in range(uses)];parts=graph.split('[0:v]')
    prefix=f'[0:v]crop={rw}:{rh}:{x}:{y}'
    prefix+=(',split='+str(uses)+''.join('['+label+']' for label in labels)) if uses>1 else '['+labels[0]+']'
    return prefix+';'+parts[0]+''.join('['+labels[i]+']'+tail for i,tail in enumerate(parts[1:])),last
