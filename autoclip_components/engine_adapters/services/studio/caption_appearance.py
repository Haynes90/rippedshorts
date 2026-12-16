"""Font-family binding to the bundled pinned fonts; original appearance resolver."""
from backend.services.studio import original_caption_appearance as _original
globals().update({k:v for k,v in vars(_original).items() if not k.startswith('__')})
_FONT_ASS_MAP.update(sans='Noto Sans SC Medium',serif='Noto Serif SC ExtraLight Black',rounded='Noto Sans SC Medium')
