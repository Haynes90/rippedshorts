import type {CaptionAppearance} from '../autoclip_components/upstream_studio/frontend/src/features/studio/captionAppearance'
import {captionAppearancePreviewStyle as original} from '../autoclip_components/upstream_studio/frontend/src/features/studio/captionAppearance'
export * from '../autoclip_components/upstream_studio/frontend/src/features/studio/captionAppearance'
export function captionAppearancePreviewStyle(value?:CaptionAppearance|null){
 const css=original(value),contract=window.RippedEngineConfig.captionContract
 if(contract){css.bottom=contract.positions[value?.position_preset||'bottom']+'%';css.fontSize=(contract.sizes[value?.size_preset||'medium']/1080*100)+'cqw'}
 css.fontFamily=value?.font_preset==='serif'?'RippedAutoClipSerif,serif':'RippedAutoClipSans,sans-serif'
 return css
}
