"""Local-only facade over original AutoClip cover planning/typesetting."""
from backend.services.studio import cover_design as cd
from backend.services.cover_brief_parts.planning import *
from backend.services.cover_brief_parts.typesetting import *

from backend.services.cover_brief_parts.typesetting import _font,_measure,_resolve_cover_font_path
