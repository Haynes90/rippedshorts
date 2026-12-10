"""Provider timing validation. Segment timing never becomes invented word timing."""
import math
import re
import hashlib
import json

TRANSCRIPT_CONTRACT_VERSION = 'timed-transcript-v1'


def transcript_revision(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def attach_timed_words(segments, words):
    """Assign each measured word once; never infer its time from a segment."""
    from bisect import bisect_right
    result=[{**s,'words':[]} for s in segments]
    if not result:
        return result
    starts=[float(s['start']) for s in result]
    if starts!=sorted(starts):
        raise TranscriptTimingError('unordered_provider_segments')
    duration=max([float(s['end']) for s in result]+[float(w['end']) for w in words])
    measured,_=normalize_words(words,duration)
    orphaned=[]
    for word in measured:
        middle=(word['start']+word['end'])/2
        index=bisect_right(starts,middle)-1
        if index>=0 and middle<=float(segments[index]['end']):
            result[index]['words'].append(word)
        else:
            orphaned.append({'start':word['start'],'end':word['end'],
                'duration':word['end']-word['start'],'text':word['word'],'words':[word],
                'timing_basis':'provider_word_timing'})
    for segment in result:
        if segment['words']:
            original=[segment['start'],segment['end']]
            segment['start']=min(segment['start'],min(w['start'] for w in segment['words']))
            segment['end']=max(segment['end'],max(w['end'] for w in segment['words']))
            segment['duration']=segment['end']-segment['start']
            if original!=[segment['start'],segment['end']]:
                segment['provider_segment_bounds']=original
    return sorted(result+orphaned,key=lambda s:s['start'])


def cached_response(audio_path, model, fetch, cache_dir=None):
    """Keep successful provider JSON private, including deterministic bad timing."""
    from pathlib import Path
    import hashlib
    import json
    import os
    import uuid
    path = Path(audio_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    folder = Path(cache_dir) if cache_dir else path.parent / '.speech-evidence'
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / (hashlib.sha256((digest + model + ':word-segment-v1').encode()).hexdigest()[:24] + '.json')
    if receipt.is_file():
        data = json.loads(receipt.read_text(encoding='utf-8'))
        if data.get('audio_sha256') != digest or data.get('model') != model:
            raise TranscriptTimingError('cached_transcript_identity_mismatch')
        return data['response']
    data = fetch()
    temporary = receipt.with_suffix('.' + uuid.uuid4().hex[:8] + '.tmp')
    temporary.write_text(json.dumps({'audio_sha256': digest, 'model': model, 'response': data}), encoding='utf-8')
    os.replace(temporary, receipt)
    return data


class TranscriptTimingError(ValueError):
    """Deterministic response-shape failure; retrying the same data cannot fix it."""
    def __init__(self, message, **details):
        super().__init__(message)
        self.diagnostics = dict(contract_version=TRANSCRIPT_CONTRACT_VERSION,
            category='TRANSCRIPT_INTEGRITY_BLOCKED', stage='transcript_validation',
            condition=message, retryable=False, recovery_eligible=False)
        self.diagnostics.update(details)
        self.operational_failure = self.diagnostics


def _rows(items, field, duration=None, offset=0):
    if not isinstance(items, list) or not items:
        raise TranscriptTimingError('missing_' + field)
    result, empty = [], 0
    previous = -1.0
    for index, raw in enumerate(items):
        try:
            if not isinstance(raw,dict) or any(type(raw.get(k)) is bool for k in ('start','end')):
                raise ValueError('invalid numeric representation')
            start, end = float(raw['start']), float(raw['end'])
            value=raw.get(field)
            if value is not None and not isinstance(value,str):
                raise ValueError('invalid text representation')
            text = str(value or '').strip()
        except (KeyError, TypeError, ValueError, OverflowError):
            raise TranscriptTimingError(f'{field}[{index}]: malformed_timestamp',segment_position=index) from None
        if not all(map(math.isfinite, (start, end))) or start < 0 or end < start:
            raise TranscriptTimingError(f'{field}[{index}]: invalid_interval',segment_position=index)
        # Whisper can emit a blank zero-duration token. It contains no speech or
        # lexical evidence; omitting it does not change any spoken word or time.
        if not text and start == end:
            empty += 1
            continue
        if not text or (field == 'text' and end <= start):
            raise TranscriptTimingError(f'{field}[{index}]: empty_evidence',segment_position=index)
        if start < previous or (duration is not None and end > duration + .1):
            raise TranscriptTimingError(f'{field}[{index}]: outside_timeline',segment_position=index)
        previous = start
        result.append({**raw, field: text, 'start': start + offset, 'end': end + offset})
    if not result:
        raise TranscriptTimingError('missing_' + field)
    return result, empty


def normalize_words(words, duration=None, offset=0):
    return _rows(words, 'word', duration, offset)


def segments_from_units(units):
    """Compose mixed provider segments/words without inventing word intervals."""
    result=[];pending=[]
    def flush():
        nonlocal pending
        if not pending:return
        start,end=pending[0]['start'],max(w['end'] for w in pending)
        if end<=start:
            if result and result[-1].get('words') and result[-1]['end']<=end:
                previous=result[-1]
                previous['words'].extend(pending);previous['text']+=' '+' '.join(w['word'] for w in pending)
                previous['end']=end;previous['duration']=end-previous['start']
                pending=[]
            return
        result.append(dict(start=start,end=end,duration=end-start,
            text=' '.join(w['word'] for w in pending),words=list(pending),
            timing_basis='provider_word_timing',requires_acoustic_boundary_validation=True))
        for key in ('speaker','speaker_verified'):
            if key in pending[0] and all(w.get(key)==pending[0][key] for w in pending):
                result[-1][key]=pending[0][key]
        pending=[]
    for unit in units:
        if 'word' in unit:
            pending.append(dict(unit))
            if unit.get('provider_segment_end') or re.search(r'[.!?][\"\u201d\u2019\')\]]*$',unit['word'].strip()):flush()
        else:
            flush()
            if pending:
                raise TranscriptTimingError('unresolved_point_word_before_provider_segment')
            result.append(dict(unit))
    flush()
    if pending:raise TranscriptTimingError('unresolved_zero_duration_word_run')
    return result


def normalize_transcript(payload, *, duration=None, offset=0, source_id=None,
                         source_sha256=None, origin='retained', expected_revision=None):
    """One versioned timing contract for ingress, cached reuse and transformations.

    Preserve content and all provider/speaker metadata. Recovery is limited to
    explicit aliases and measured atomic-word wrappers; never sort or pad input.
    """
    if expected_revision and transcript_revision(payload)!=expected_revision:
        raise TranscriptTimingError('transcript_revision_mismatch',origin=origin)
    document=payload if isinstance(payload,dict) else {}
    if document.get('timestamp_unit','seconds') not in ('seconds','s'):
        raise TranscriptTimingError('unsupported_timestamp_unit',origin=origin)
    supplied_source=document.get('source_video_id') or document.get('video_id')
    if source_id and supplied_source and supplied_source!=source_id:
        raise TranscriptTimingError('transcript_source_mismatch',origin=origin)
    if document.get('source_sha256') and source_sha256 and document['source_sha256']!=source_sha256:
        raise TranscriptTimingError('transcript_media_mismatch',origin=origin)
    units=document.get('segments') if isinstance(payload,dict) else payload
    if not isinstance(units,list) or not units:raise TranscriptTimingError('missing_text',origin=origin)
    prepared=[];repairs=[];blank_units=0
    try:
        offset=float(offset)
        if not math.isfinite(offset) or offset<0:raise ValueError()
        if duration is not None:
            duration=float(duration)
            if not math.isfinite(duration) or duration<=0:raise ValueError()
    except (ValueError,TypeError,OverflowError):raise TranscriptTimingError('invalid_timeline_contract',origin=origin) from None
    for index,item in enumerate(units):
        if not isinstance(item,dict):raise TranscriptTimingError('segment_not_object',segment_position=index,origin=origin)
        row=dict(item)
        for target,alias in [('start','start_seconds'),('end','end_seconds')]:
            if target not in row and alias in row:row[target]=row[alias];repairs.append(dict(index=index,kind=alias))
        if 'end' not in row and 'duration' in row and 'start' in row:
            if type(row['duration']) is bool:raise TranscriptTimingError('invalid_duration',segment_position=index,origin=origin)
            try:row['end']=float(row['start'])+float(row['duration'])
            except (TypeError,ValueError,OverflowError):raise TranscriptTimingError('malformed_duration',segment_position=index,origin=origin) from None
        try:
            if any(type(row.get(k)) is bool for k in ('start','end')):raise ValueError()
            row['start'],row['end']=float(row['start']),float(row['end'])
        except (KeyError,TypeError,ValueError,OverflowError):
            raise TranscriptTimingError('malformed_timestamp',segment_position=index,origin=origin) from None
        if row.get('text') is None or (isinstance(row.get('text'),str) and not row['text'].strip()):
            if row.get('words') or row.get('word'):
                raise TranscriptTimingError('empty_text_with_word_evidence',segment_position=index,origin=origin)
            if math.isfinite(row['start']) and row['start']>=0 and row['start']==row['end']:
                blank_units+=1
                continue
        prepared.append(row)
    # Only an explicitly measured word wrapper can be reassembled. An arbitrary
    # zero-length sentence remains an integrity failure, regardless of its text.
    atomic=any(r.get('timing_basis')=='provider_word_timing' and r.get('word')
               and r.get('words') and r.get('start')==r.get('end') for r in prepared)
    if atomic:
        for index,row in enumerate(prepared):
            if 'word' in row:
                measured,_=normalize_words(row.get('words'))
                if len(measured)!=1 or measured[0]['word']!=row.get('text') or float(row['start'])!=measured[0]['start'] or float(row['end'])!=measured[0]['end']:
                    raise TranscriptTimingError('atomic_word_binding_mismatch',segment_position=index,origin=origin)
                for key in ('speaker','speaker_verified'):
                    if key in row and key not in measured[0]:measured[0][key]=row[key]
                row.clear();row.update(measured[0])
        # Validate the complete mixed order before grouping; grouping is not an
        # ordering or offset repair and cannot discard meaningful source text.
        previous=-1
        for index,row in enumerate(prepared):
            field='word' if 'word' in row else 'text';valid,_=_rows([row],field,duration)
            if valid[0]['start']<previous:raise TranscriptTimingError('unordered_transcript',segment_position=index,origin=origin)
            previous=valid[0]['start'];row.update(valid[0])
        prepared=segments_from_units(prepared);repairs.append(dict(kind='measured_word_unit_reassembly'))
    segments,blank=_rows(prepared,'text',duration,offset)
    for index,row in enumerate(segments):
        if 'duration' in row:row['duration']=row['end']-row['start']
        if row.get('words'):
            words,_=normalize_words(row['words'],duration,offset)
            if any(w['start']<row['start'] or w['end']>row['end'] for w in words):
                raise TranscriptTimingError('word_outside_segment',segment_position=index,origin=origin)
            row['words']=words
    if document.get('words'):
        words,_=normalize_words(document['words'],duration,offset)
        segments=attach_timed_words(segments,words)
        segments,_=_rows(segments,'text',None)
    revision=transcript_revision(segments)
    return dict(contract_version=TRANSCRIPT_CONTRACT_VERSION,segments=segments,
        transcript_revision=revision,source_video_id=source_id or supplied_source,
        source_sha256=source_sha256 or document.get('source_sha256'),timestamp_unit='seconds',
        offset_seconds=offset,origin=origin,input_revision=transcript_revision(payload),
        diagnostics=dict(repairs=repairs,discarded_blank_zero_duration_segments=blank+blank_units))


def normalize_response(data, duration=None, offset=0):
    offset = float(offset)
    if not math.isfinite(offset) or offset < 0:
        raise TranscriptTimingError('invalid_chunk_offset')
    if duration is None and data.get('duration') is not None:
        duration = float(data['duration'])
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise TranscriptTimingError('invalid_chunk_duration')
    diagnostics = {}
    try:
        words, empty = normalize_words(data.get('words'), duration, offset)
        diagnostics['discarded_blank_zero_duration_tokens'] = empty
    except TranscriptTimingError as exc:
        words = []
        diagnostics['word_timing_rejection'] = str(exc)
    try:
        segments, empty = _rows(data.get('segments'), 'text', duration, offset)
        diagnostics['discarded_blank_zero_duration_segments'] = empty
    except TranscriptTimingError as exc:
        segments = []
        diagnostics['segment_timing_rejection'] = str(exc)
    if not words and not segments:
        raise TranscriptTimingError('No reliable timing: ' + str(diagnostics))
    if words and not segments:
        # Provider segment records can be absent while word timing is complete.
        # Group only measured words; do not estimate times from text length.
        pending = []
        for word in words:
            pending.append(word)
            if re.search(r'[.!?]["\u201d\u2019\)\]]*$', word['word']):
                segments.append({'text': ' '.join(w['word'] for w in pending),
                                 'start': pending[0]['start'], 'end': max(w['end'] for w in pending),
                                 'words': pending, 'timing_basis': 'provider_word_timing'})
                pending = []
        if pending:
            segments.append({'text': ' '.join(w['word'] for w in pending),
                             'start': pending[0]['start'], 'end': max(w['end'] for w in pending),
                             'words': pending, 'timing_basis': 'provider_word_timing', 'needs_review': True})
    basis = 'provider_word_timing' if words else 'provider_segment_timing'
    return {'words': words, 'segments': segments, 'timing_basis': basis,
            'timing_diagnostics': diagnostics,
            'requires_acoustic_boundary_validation': not bool(words)}


def saved_segments(text, video_id, duration):
    """Read the complete timed TXT emitted only after every chunk has returned."""
    if f'YouTube ID: {video_id}' not in text.splitlines():
        raise TranscriptTimingError('saved_transcript_source_mismatch')
    result = []
    pattern = r'^\[(\d+:\d+:\d+(?:\.\d+)?) - (\d+:\d+:\d+(?:\.\d+)?)\] (.*)$'
    def seconds(clock):
        h, m, s = map(float, clock.split(':'))
        return h * 3600 + m * 60 + s
    for line in text.splitlines():
        match = re.match(pattern, line)
        if match:
            result.append({'start': seconds(match[1]), 'end': seconds(match[2]), 'text': match[3]})
        elif line.startswith('['):
            raise TranscriptTimingError('malformed_saved_segment')
    return normalize_response({'segments': result}, duration=duration)
