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


SELECTOR_CONTRACT = 'selector-candidate-v3'
from contextvars import ContextVar
from contextlib import contextmanager
_PROVIDER_BINDING=ContextVar('selector_provider_binding',default=None)


@contextmanager
def provider_context(analysis_id):
    token=_PROVIDER_BINDING.set(analysis_id)
    try:yield
    finally:_PROVIDER_BINDING.reset(token)



class SelectorOperationalError(RuntimeError):
    """Existing cache classifies operational failures without provider error bodies."""
    def __init__(self, category, stage, **details):
        super().__init__(category + ': ' + stage)
        self.operational_failure = dict(category=category, stage=stage, **details)
        self.diagnostics = self.operational_failure


class CandidateList(list):
    """Compatibility adapter: list consumers retain explicit partial-result evidence."""
    def __init__(self, values=(), errors=()):
        super().__init__(values)
        self.candidate_errors = list(errors)


def _invalid(stage, field, value=None, position=None, category='CANDIDATE_CONTRACT_INVALID', **details):
    error = SelectorValidationError(stage, field=field, position=position, value=value,
        contract_version=SELECTOR_CONTRACT, **details)
    error.diagnostics['category'] = category
    error.diagnostics['recovery'] = 'reconcile_retained_response'
    return error


def _number(value, field, position=None):
    import re
    if (type(value) not in (int, float, str) or
        (isinstance(value, str) and not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', value.strip()))):
        raise _invalid('numeric', field, value, position, category='INVALID_NUMERIC_VALUE')
    try:
        number = float(value)
    except (ValueError, OverflowError):
        raise _invalid('numeric', field, value, position, category='INVALID_NUMERIC_VALUE') from None
    if not math.isfinite(number):
        raise _invalid('finite_numeric_required', field, value, position, category='INVALID_NUMERIC_VALUE')
    return number


def selector_result(response, *, expected_identity=None, known_references=None):
    """Versioned trust boundary, preserving Doc fields and independent valid siblings.

    Seconds are preserved at supplied precision; no rounding, clamping, score or
    semantic evidence invention. Only explicit duration may derive an absent end.
    Missing/null scores remain unavailable, distinct from genuine zero.
    """
    if not isinstance(response, dict):
        raise _invalid('response_object', 'response', response, category='SELECTOR_RESPONSE_INVALID')
    for field, expected in (expected_identity or {}).items():
        if field in response and response[field] != expected:
            raise _invalid('source_identity', field, response[field], category='SOURCE_IDENTITY_MISMATCH')
    segments = response.get('segments', response.get('clips'))
    if not isinstance(segments, list):
        raise _invalid('omitted_candidate_list', 'segments', segments, category='SELECTOR_RESPONSE_INVALID')
    if 'segments' in response and 'clips' in response and response['segments'] != response['clips'] and response.get('selector_contract') != SELECTOR_CONTRACT:
        raise _invalid('conflicting_aliases', 'segments', category='SELECTOR_RESPONSE_INVALID')
    if len(segments)>1000:
        raise _invalid('response_resource_budget','segments',category='RECOVERY_BUDGET_EXHAUSTED',candidate_count=len(segments))
    result = {**response, 'segments': [], 'selector_contract': SELECTOR_CONTRACT}
    errors = list(response.get('candidate_errors') or []) if response.get('selector_contract') == SELECTOR_CONTRACT else []
    for position, candidate in enumerate(segments):
        try:
            if not isinstance(candidate, dict):
                raise _invalid('candidate_object', 'candidate', candidate, position)
            value = dict(candidate)
            for field, expected in (expected_identity or {}).items():
                if field in value and value[field] != expected:
                    # An explicit conflicting source invalidates the operation, not just a clip.
                    raise _invalid('source_identity', field, value[field], position, category='SOURCE_IDENTITY_MISMATCH')
            for field in ('candidate_id','source_video_id','source_job_id','brand_id'):
                if field in value and (not isinstance(value[field],str) or not value[field].strip()):
                    raise _invalid('identity_type',field,value[field],position)
            if value.get('timestamp_unit','seconds') not in ('seconds','s'):
                raise _invalid('timestamp_unit','timestamp_unit',value.get('timestamp_unit'),position,category='INVALID_TIMESTAMP')
            start = _number(value.get('start'), 'start', position)
            if 'end' in value:
                end = _number(value['end'], 'end', position)
            else:
                end = start + _number(value.get('duration'), 'duration', position)
            if start < 0 or not math.isfinite(end) or end <= start:
                raise _invalid('timestamp_interval', 'start/end', position=position, category='INVALID_TIMESTAMP')
            if 'duration' in value:
                duration = _number(value['duration'], 'duration', position)
                if duration <= 0:
                    raise _invalid('positive_duration', 'duration', value['duration'], position, category='INVALID_TIMESTAMP')
                if duration != end-start and 'supplied_duration' not in value:
                    value['supplied_duration']=value['duration']
                # Explicit endpoints remain the timing authority; never infer speech.
            if 'score' in value and 'score_total' in value and value['score'] != value['score_total'] and value.get('selector_contract') != SELECTOR_CONTRACT:
                raise _invalid('conflicting_score_aliases','score',position=position)
            for field in ('selection_provenance','editorial','diversity'):
                if field in value and value[field] is not None and not isinstance(value[field],dict):
                    raise _invalid('object_field',field,value[field],position)
            field = 'score' if 'score' in value else 'score_total'
            supplied = field in value
            score = value.get(field)
            score_state = 'missing' if not supplied else 'null' if score is None else 'available'
            if score is not None:
                score = _number(score, 'score', position)
                if not 0 <= score <= 100:
                    raise _invalid('score_range', 'score', position=position)
            for field in ('title', 'summary', 'reason', 'why_it_will_work', 'transcript', 'hook', 'highlight_type'):
                if field in value and value[field] is not None and not isinstance(value[field], str):
                    raise _invalid('text_field', field, value[field], position)
            for field in ('setup_units', 'payoff_units'):
                if field in value:
                    refs = value[field]
                    if not isinstance(refs, list) or any(type(r) is not int or r < 0 for r in refs):
                        raise _invalid('semantic_references', field, refs, position, category='SEMANTIC_EVIDENCE_REFERENCE_INVALID')
                    if known_references is not None and any(r not in known_references for r in refs):
                        raise _invalid('unknown_semantic_reference', field, refs, position, category='SEMANTIC_EVIDENCE_REFERENCE_INVALID')
            prior_contract = value.get('selector_contract') == SELECTOR_CONTRACT
            value.update(start=start, end=end, duration=end-start, timestamp_unit='seconds', score=score, ai_score_available=score is not None,
                original_ai_rank=value.get('original_ai_rank', position+1) if prior_contract else position+1,
                reason=value.get('reason', value.get('why_it_will_work', '')),
                selector_contract=SELECTOR_CONTRACT,
                score_state=value.get('score_state', score_state) if prior_contract else score_state)
            result['segments'].append(value)
        except SelectorValidationError as exc:
            if exc.diagnostics['category'] == 'SOURCE_IDENTITY_MISMATCH':
                raise
            errors.append(exc.diagnostics)
    result['candidate_errors'] = errors
    result['discovery_complete'] = not errors
    if errors and not result['segments']:
        first=errors[0]
        raise _invalid(first['stage'],first.get('field'),position=first.get('position'),
            category=first['category'],candidate_errors=errors,all_candidates_invalid=True)

    return result


def provider_evidence(envelope, stage, provenance=None):
    """Bounded private existing-ledger evidence, retained BEFORE parsing/validation.

    No prompts/transcript copies; redact credential-shaped fields and strings.
    Oversized payloads retain their digest/size and explicit truncation marker.
    """
    import json, re
    changed={'redacted':False,'truncated':False}
    def clean(value, depth=0):
        if depth > 12:
            changed['truncated']=True
            return {'omitted':'depth_limit'}
        if isinstance(value, dict):
            if len(value)>100:changed['truncated']=True
            output={}
            for k,v in list(value.items())[:100]:
                if re.search(r'(?i)(secret|authorization|api.?key|access.?token|refresh.?token|password)',str(k)):
                    output[str(k)]='[REDACTED]';changed['redacted']=True
                else:output[str(k)]=clean(v,depth+1)
            return output
        if isinstance(value, list):
            if len(value)>200:changed['truncated']=True
            return [clean(v,depth+1) for v in value[:200]]
        if isinstance(value, str):
            if value.lstrip().startswith(('{','[')):
                try:
                    parsed=json.loads(value)
                except ValueError:
                    pass
                else:
                    return json.dumps(clean(parsed,depth+1),ensure_ascii=False,sort_keys=True)
            safe=re.sub(r'(?i)(?:bearer\s+[a-z0-9._-]+|sk-[a-z0-9_-]+)', '[REDACTED]', value)
            if safe!=value:changed['redacted']=True
            return safe
        if value is None or type(value) in (bool, int): return value
        if type(value) is float: return value if math.isfinite(value) else str(value)
        return {'observed_type': type(value).__name__}
    safe = clean(envelope)
    body = json.dumps(safe, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(body.encode()).hexdigest()
    payload = dict(stage=stage, analysis_id=_PROVIDER_BINDING.get(), contract_version=SELECTOR_CONTRACT, provenance=provenance or {},
        bytes=len(body.encode()), sha256=digest, redacted=changed['redacted'], truncated=changed['truncated'] or len(body.encode())>65536)
    if payload['truncated']:
        payload['bounded_prefix'] = body.encode()[:60000].decode('utf-8', 'ignore')
    else:
        payload['response'] = safe
    from production_intelligence import record
    key = 'provider-response:' + hashlib.sha256((str(_PROVIDER_BINDING.get())+'|'+stage+'|'+digest).encode()).hexdigest()
    record('provider_response', key, payload)
    binding=_PROVIDER_BINDING.get()
    if binding:
        link=_provider_link(stage,provenance)
        record('provider_response_binding',link,dict(analysis_id=binding,stage=stage,
            provenance=provenance or {},response_evidence_id=key))
    return key


def provider_payload(response, stage, provenance=None):
    """Validate transport/envelope/content independently of provider-side schemas."""
    import json
    try:
        envelope = response.json()
    except ValueError as exc:
        ref = provider_evidence({'invalid_json': getattr(response, 'text', '')[:65536]}, stage, provenance)
        raise _invalid('provider_json', 'response', category='INVALID_STRUCTURED_RESPONSE', response_evidence_id=ref, original_error_type=type(exc).__name__) from None
    ref = provider_evidence(envelope, stage, provenance)
    def fail(reason, field, value=None, category='INVALID_PROVIDER_ENVELOPE'):
        raise _invalid(reason, field, value, category=category, response_evidence_id=ref)
    if not isinstance(envelope, dict): fail('envelope_object', 'response', envelope)
    choices = envelope.get('choices')
    if not isinstance(choices, list) or not choices: fail('choices_missing', 'choices', choices)
    choice = choices[0]
    if not isinstance(choice, dict): fail('choice_object', 'choices[0]', choice)
    message = choice.get('message')
    if not isinstance(message, dict): fail('message_object', 'message', message)
    if message.get('refusal'): fail('provider_refusal', 'refusal', category='PROVIDER_REFUSAL')
    if choice.get('finish_reason') not in (None, 'stop'):
        fail('incomplete_response', 'finish_reason', category='INCOMPLETE_PROVIDER_RESPONSE')
    content = message.get('content')
    if not isinstance(content, str) or not content.strip(): fail('content_text', 'content', content)
    if len(content.encode())>2*1024*1024:
        fail('structured_content_resource_budget','content',category='RECOVERY_BUDGET_EXHAUSTED')
    text = content.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1]).strip()
    try:
        result = json.loads(text)
    except ValueError as exc:
        raise _invalid('structured_json', 'content', category='INVALID_STRUCTURED_RESPONSE', response_evidence_id=ref, original_error_type=type(exc).__name__) from None
    if not isinstance(result, dict): fail('content_object', 'content', category='INVALID_STRUCTURED_RESPONSE')
    return result, envelope, ref


def short_framework_provenance(prompt):
    """Describe the existing resolved Doc/fallback without another provider read."""
    import telegram_intake as tg
    live=getattr(tg,'_SHORT_FRAMEWORK_LIVE_CACHE','')
    used=bool(live and live in prompt)
    return {'source':'google_doc' if used else 'packaged_or_supplied_approved_rules',
        'document_id':getattr(tg,'_SHORT_FRAMEWORK_LIVE_REFERENCE',None) if used else None,
        'content_sha256':hashlib.sha256((live if used else prompt).encode()).hexdigest()}


def provider_attempts(standalone):
    """Normal leased operations use the existing cumulative cache retry budget."""
    import sys
    module=sys.modules.get('render_recovery')
    lease=getattr(module,'_PREVIEW_LEASE',None)
    return 1 if lease is not None and (lease.get() or {}).get('automatic_provider_recovery') else standalone


def selector_from_response(response,stage,provenance=None):
    """External flags never establish validation, review or media authority."""
    parsed,envelope,ref=provider_payload(response,stage,provenance)
    parsed=dict(parsed)
    for field in ('selector_contract','candidate_errors','discovery_complete'):
        parsed.pop(field,None)
    for key in ('segments','clips'):
        if isinstance(parsed.get(key),list):
            parsed[key]=[{k:v for k,v in candidate.items() if k not in
                {'selector_contract','score_state','ai_score_available','original_ai_rank'}}
                if isinstance(candidate,dict) else candidate for candidate in parsed[key]]
    try:
        result=selector_result(parsed)
    except SelectorValidationError as exc:
        exc.diagnostics['response_evidence_id']=ref
        raise
    for error in result['candidate_errors']:
        error['response_evidence_id']=ref
    result['response_evidence_id']=ref
    return result,envelope,ref


def _provider_link(stage,provenance):
    import json
    return 'provider-response-binding:'+hashlib.sha256(json.dumps(
        [_PROVIDER_BINDING.get(),stage,provenance or {}],sort_keys=True).encode()).hexdigest()


def retained_provider_response(stage,provenance):
    """Replay only exact immutable analysis/prompt bindings, complete and unredacted.

    FAILED analyses still require their existing explicit/versioned admission;
    this read does not reopen them or make another provider request.
    """
    if not _PROVIDER_BINDING.get():return None
    import json
    from production_intelligence import database,identity
    with database() as db:
        link=db.execute('SELECT payload,digest FROM intelligence_records WHERE kind=? AND record_id=?',
            ('provider_response_binding',_provider_link(stage,provenance))).fetchone()
        if not link:return None
        value=json.loads(link['payload'])
        if identity(value)!=link['digest'] or value.get('analysis_id')!=_PROVIDER_BINDING.get() or value.get('stage')!=stage or value.get('provenance')!=(provenance or {}):
            raise _invalid('retained_response_binding','response',category='SOURCE_IDENTITY_MISMATCH')
        row=db.execute('SELECT payload,digest FROM intelligence_records WHERE kind=? AND record_id=?',
            ('provider_response',value['response_evidence_id'])).fetchone()
        if not row:return None
        payload=json.loads(row['payload'])
        if identity(payload)!=row['digest']:raise _invalid('retained_response_checksum','response',category='SOURCE_IDENTITY_MISMATCH')
        if payload.get('truncated') or payload.get('redacted') or payload.get('contract_version')!=SELECTOR_CONTRACT:return None
        if payload.get('analysis_id')!=_PROVIDER_BINDING.get() or payload.get('provenance')!=(provenance or {}):
            raise _invalid('retained_response_identity','response',category='SOURCE_IDENTITY_MISMATCH')
        envelope=payload.get('response')
        raw=json.dumps(envelope,ensure_ascii=False,sort_keys=True)
        if hashlib.sha256(raw.encode()).hexdigest()!=payload.get('sha256'):
            raise _invalid('retained_response_content','response',category='SOURCE_IDENTITY_MISMATCH')
    from types import SimpleNamespace
    return SimpleNamespace(status_code=200,json=lambda:envelope,raise_for_status=lambda:None)


def source_selector_segments(segments,source):
    """Supply authoritative identity to the existing prompt without mutating speech."""
    source_id=source.get('source_video_id')
    if not source_id:return [dict(s) for s in segments]
    for position,item in enumerate(segments):
        if item.get('video_id') not in (None,'',source_id):
            raise _invalid('transcript_source_identity','video_id',position=position,category='SOURCE_IDENTITY_MISMATCH')
    return [{**item,'video_id':source_id} for item in segments]
