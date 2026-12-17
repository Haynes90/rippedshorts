"""Canonical vertical canvas pixels around unchanged original AutoClip layouts."""
from backend.services import original_publish_export as _original

globals().update({k:v for k,v in vars(_original).items() if not k.startswith('__')})


def _layout_filters(layout,w,h):
    filters=_original._layout_filters(layout,w,h)
    if not filters or not w or not h or h<=w:return filters
    if not filters[-1].endswith('[base]'):raise ValueError('Original canvas boundary changed')
    # Rounded scale/pad/blur dimensions carry a compensating SAR. The finished
    # portrait canvas owns square output pixels, before captions and export.
    return [*filters[:-1],filters[-1][:-6]+'[ripped_canvas]',
        '[ripped_canvas]setsar=1[base]']
