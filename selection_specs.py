"""Reuse the owner's editable 16:9 specification with a reviewed packaged fallback."""
import os
import math
from pathlib import Path
import threading
import time
import hashlib

REFERENCE='1QyDKGKJscc107U38QsWtLP6fhqv8VPZhdoSwIC-bQdM'
_lock=threading.Lock()
_cache=None
_at=0.
_disabled=False
_provenance={}


class SelectorValidationError(ValueError):
    """Structured, non-secret evidence for the existing failed-analysis ledger."""
    validation_held = True

    def __init__(self, stage, *, field=None, position=None, value=None, **evidence):
        super().__init__('Selector response requires review: '+stage)
        self.diagnostics = {'category':'SELECTOR_RESPONSE_INVALID','stage':stage,
            'field':field,'position':position,'observed_type':type(value).__name__,**evidence}


def source_map_context(mapping):
    """Preserve the complete semantic map; omit operational/receipt duplication."""
    result={k:v for k,v in mapping.items() if k not in {'provenance','stage_evidence','metadata_failures'}}
    result['topics']=[{k:v for k,v in t.items() if k not in {'candidate_ids','provenance'}}
                      for t in mapping.get('topics',[])]
    return result


def highlight_framework():
    global _cache,_at,_disabled,_provenance
    with _lock:
        if _cache is not None and (time.monotonic()-_at<600 or _disabled):
            return _cache
        reference=os.getenv('RIPPED_16X9_SELECTION_DOC',REFERENCE).strip()
        origin='google_doc'
        try:
            if not reference:
                raise ValueError('No editable highlight reference configured')
            from google_drive import read_google_doc_text
            text=read_google_doc_text(reference).strip()
            if not text:
                raise ValueError('Blank highlight specification')
        except Exception as exc:
            # Do not repeatedly request a document that this service cannot read.
            _disabled=any(t in str(exc).lower() for t in ('403','404','permission','forbidden','not found'))
            text=(Path(__file__).parent/'ripped_shorts_16x9_framework.txt').read_text(encoding='utf-8')
            origin='packaged_approved_fallback'
        _provenance={'source':origin,'document_id':reference if origin=='google_doc' else None,
                     'content_sha256':hashlib.sha256(text.encode()).hexdigest()}
        _cache,_at=text,time.monotonic()
        return text


def framework_provenance():
    return dict(_provenance)  # evidence only; never performs a new network read


def selector_result(response):
    """Accept the approved Doc's clips/score_total names without losing its fields."""
    if not isinstance(response,dict):
        raise ValueError('Selector must return a JSON object')
    segments=response.get('segments',response.get('clips'))
    if not isinstance(segments,list):
        raise ValueError('Selector response omitted its candidate list')
    result={**response,'segments':[]}
    for rank,candidate in enumerate(segments,1):
        if not isinstance(candidate,dict):
            raise ValueError('Selector candidate must be an object')
        score=candidate.get('score',candidate.get('score_total'))
        if score is not None and (not math.isfinite(float(score)) or not 0<=float(score)<=100):
            raise ValueError('Candidate score must be finite and between zero and 100')
        result['segments'].append({**candidate,
            'score':float(score) if score is not None else 0,
            'ai_score_available':score is not None,'original_ai_rank':rank,
            'reason':candidate.get('reason',candidate.get('why_it_will_work',''))})
    return result


def short_framework_provenance(prompt):
    """Describe the existing resolved Doc/fallback without another provider read."""
    import telegram_intake as tg
    live=getattr(tg,'_SHORT_FRAMEWORK_LIVE_CACHE','')
    used=bool(live and live in prompt)
    return {'source':'google_doc' if used else 'packaged_or_supplied_approved_rules',
        'document_id':getattr(tg,'_SHORT_FRAMEWORK_LIVE_REFERENCE',None) if used else None,
        'content_sha256':hashlib.sha256((live if used else prompt).encode()).hexdigest()}
