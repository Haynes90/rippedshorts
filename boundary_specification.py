"""Persist source-bound speech evidence before the existing selected-asset renderer.

No selection, boundary-edit approval, retry, upload or scheduling operations here.
Unresolved evidence produces an immutable assessment/hold, never repaired references.
"""
from copy import deepcopy
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_FLOOR, ROUND_CEILING
import hashlib
import math
import os
from pathlib import Path
import re
import threading
import time
from collections import OrderedDict

import clip_completion as speech
import production_intelligence as evidence
from render_recovery import LANES, asset_id, digest, ticket, _get, _put

VERSION = "pre-render-boundaries-v1"


class BoundaryReviewRequired(speech.CompletionReviewRequired):
    validation_held = True

    def __init__(self, reason, **details):
        super().__init__("Pre-render boundary review required: " + reason,
                         dict(stage="pre_render_boundaries", category=reason, version=VERSION,
                              response_contract='complete-passage-evidence-v1', **details))


def _hash_file(path):
    try:
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        raise BoundaryReviewRequired("SOURCE_UNAVAILABLE") from None


def construct_preview_candidate(request_id,lane,index,source):
    """Resolve only new, unapproved passages; freeze only the validated result.

    Each distinct draft gets the existing cached semantic/acoustic assessment.
    A claimed/interrupted construction never silently repeats provider work.
    """
    import json
    from render_recovery import _state, preview_ticket, preview_authority, PreviewStopped, PreviewConflict
    from clip_review_state import reviews
    current_reviews=reviews(request_id)  # read existing owner-review protection
    key,review_key=LANES[lane]
    with evidence.database() as db:
        db.execute('BEGIN IMMEDIATE')
        preview_authority(db,request_id)
        _,state=_state(db,request_id)
        candidate=deepcopy(state[key]['segments'][index])
        identity=asset_id(request_id,lane,candidate,index)
        if (state.get('sentence_first_version')!=1 or state.get('preview_first_version')!=1
                or str(state.get('show_id') or '').upper() not in {'TCB','TDOG'}
                or (state.get(review_key) or {}).get(str(index))
                or (state.get('website_clip_reviews') or {}).get(identity)
                or state.get('schedule_master') or state.get('schedule_requested_at')
                or any(r['asset_id']==identity for r in current_reviews)):
            raise BoundaryReviewRequired('DRAFT_AUTHORITY_REQUIRED')
        operation='candidate-construction:v1:'+identity
        prior=_get(db,operation+':result','candidate_construction_result')
        if prior:
            if prior['status']=='VALIDATED' and prior['revision']==preview_ticket(request_id,state,identity)['revision']:
                return candidate
            raise BoundaryReviewRequired('CONSTRUCTION_HELD_OR_CHANGED',result_id=operation+':result')
        intent=_get(db,operation+':intent','candidate_construction_intent')
        resume=_get(db,operation+':resume','candidate_construction_checkpoint')
        construction_binding=digest([candidate,state.get('source_validation'),state.get('topic_source_segments')])
        if intent and (not resume or resume.get('binding')!=construction_binding):
            raise BoundaryReviewRequired('CONSTRUCTION_RUNNING_OR_UNCERTAIN')
        if not intent:
            _put(db,'candidate_construction_intent',operation+':intent',dict(candidate=deepcopy(candidate)))
    original_candidate=deepcopy(candidate)
    aspect='9:16' if lane=='short' else '16:9'
    duration=speech.media_duration(source)
    units=transcript_units(state.get('topic_source_segments'),duration)
    original_units=[i for i,u in enumerate(units) if u['end']>candidate['start'] and u['start']<candidate['end']]
    original_editorial={k:deepcopy(candidate.get(k)) for k in
        ('title','subject_description','reason','why_it_will_work','hook','summary','payoff','score','score_total')}
    original_editorial.update(bounds=[candidate['start'],candidate['end']],
        transcript=' '.join(units[i]['word'] for i in original_units))
    seen=set(); assessment=None; sample_rate=None

    def resolve(bounds, intended_units=None):
        nonlocal sample_rate
        start,end=map(float,bounds)
        if not math.isfinite(start+end) or not 0<=start<end<=duration:
            raise BoundaryReviewRequired('DRAFT_REFERENCE_INVALID')
        indices=(list(range(intended_units[0],intended_units[1]+1)) if intended_units is not None else
                 [i for i,u in enumerate(units) if u['end']>start and u['start']<end])
        included=[units[i] for i in indices]
        if not included:
            raise BoundaryReviewRequired('PASSAGE_EVIDENCE_MISSING')
        # Explicit draft construction from actual units, never invented words or
        # a silent repair of an approved cut. Segment units stay whole segments.
        first,last=min(u['start'] for u in included),max(u['end'] for u in included)
        start,end=min(start,first),max(end,last)
        for edge,anchor in [('start',start),('end',end)]:
            measured=acoustic_edge(source,anchor,edge,duration)
            sample_rate=measured.get('source_sample_rate') or sample_rate
            choices=[]
            for left,right in measured['quiet_intervals']:
                # Resolve a measured acoustic margin around the intended speech.
                # Adjacent ASR segments often share a timestamp; that is not
                # evidence that the real silence between them has zero length.
                low=max(Decimal(str(left))+ACOUSTIC_UNCERTAINTY,
                        Decimal(str(0. if edge=='start' else last)))
                high=min(Decimal(str(right))-ACOUSTIC_UNCERTAINTY,
                         Decimal(str(first if edge=='start' else duration)))
                if edge=='end':
                    # Select inside the existing format contract as well as
                    # measured quiet; a wide silence must not create an
                    # otherwise avoidable duration hold.
                    if aspect=='9:16':high=min(high,Decimal(str(start))+90)
                    else:low=max(low,Decimal(str(start))+180)
                if low<=high:
                    # An already safe interior anchor stays unchanged. When an
                    # edge must move, use the measured feasible interval's
                    # midpoint, not exactly the validator's uncertainty limit.
                    at=Decimal(str(anchor))
                    quiet_low=Decimal(str(left))+ACOUSTIC_UNCERTAINTY
                    quiet_high=Decimal(str(right))-ACOUSTIC_UNCERTAINTY
                    resolved=feasible_cut(low,high,at if low<=at<=high and quiet_low<at<quiet_high else (low+high)/2)
                    if resolved is not None:choices.append(resolved)
            if not choices and all(u['timing_basis']=='provider_word_timing' for u in included):
                # Reuse the validator's existing alternative to measured quiet.
                # This is evidence-based speech capture, never invented silence.
                if edge=='start':
                    low=Decimal('0')
                    high=Decimal(str(first))-TIMED_CAPTURE_MARGIN
                else:
                    low=Decimal(str(last))+TIMED_CAPTURE_MARGIN
                    high=Decimal(str(duration))
                    if aspect=='9:16':high=min(high,Decimal(str(start))+90)
                    else:low=max(low,Decimal(str(start))+180)
                resolved=feasible_cut(low,high,anchor)
                if resolved is not None and not any(u['start']<resolved<u['end'] for u in units):
                    choices.append(resolved)
            if choices:
                cut=min(choices,key=lambda t:abs(t-anchor))
                if edge=='start': start=cut
                else: end=cut
        length=end-start
        if length<=0 or (aspect=='9:16' and length>90) or (aspect=='16:9' and length<180):
            raise BoundaryReviewRequired('CONSTRUCTED_FORMAT_INELIGIBLE')
        return {**candidate,'start':start,'end':end,'duration':length,
            'transcript':' '.join(u['word'] for u in included),
            'construction_provenance':dict(version='sentence-first-v2',
                source_segments=sorted({u['segment_index'] for u in included}),
                timing_precision=sorted({u['timing_basis'] for u in included}),
                construction_timing=dict(source_sample_rate=sample_rate,seek_time_base=FFMPEG_TIME_BASE),
                original_proposal=[original_candidate['start'],original_candidate['end']],
                editorial_origin=original_editorial,
                editorial_validation_required=True,
                intended_unit_range=[indices[0],indices[-1]],
                acoustic_margin_basis='measured_quiet_outside_complete_intended_speech',
                editorial_content_changed=[i for i,u in enumerate(units) if u in included]!=original_units)}

    bounds=[candidate['start'],candidate['end']]; intended_units=None;assessment_id=None
    next_step=0
    if resume:
        candidate=resume['candidate'];bounds=resume['bounds'];intended_units=resume['intended_units']
        seen=set(resume['seen']);next_step=resume['step'];assessment=resume['assessment'];assessment_id=resume['assessment_id']
    try:
        for step in range(next_step,3):
            checkpoint=dict(binding=construction_binding,step=step,candidate=deepcopy(candidate),bounds=bounds,
                intended_units=intended_units,seen=sorted(seen),assessment=assessment,assessment_id=assessment_id)
            # Each construction step may admit fresh acoustic/provider work.
            # Preserve the durable intent when the owning execution budget ends.
            with evidence.database() as db:preview_authority(db,request_id,admission=True)
            with evidence.database() as db:
                preview_authority(db,request_id)
                evidence.record('candidate_construction_checkpoint',operation+':resume',checkpoint,db=db)
            draft=resolve(bounds,intended_units)
            signature=construction_signature(draft,sample_rate)
            if signature in seen:
                raise BoundaryReviewRequired('NO_EVIDENCE_SUPPORTED_PROGRESS')
            seen.add(signature)
            with evidence.database() as db:
                db.execute('BEGIN IMMEDIATE')
                preview_authority(db,request_id)
                _,latest=_state(db,request_id)
                if (latest[key]['segments'][index]!=original_candidate or (latest.get(review_key) or {}).get(str(index)) or (latest.get('website_clip_reviews') or {}).get(identity)
                        or latest.get('schedule_master') or (db.execute("SELECT 1 FROM sqlite_master WHERE name='clip_review_revisions'").fetchone() and db.execute('SELECT 1 FROM clip_review_revisions WHERE request_id=? AND asset_id=?',(request_id,identity)).fetchone())):
                    raise BoundaryReviewRequired('DRAFT_CHANGED_DURING_CONSTRUCTION')
                _put(db,'candidate_construction_step',operation+':'+str(step),dict(before=candidate,after=draft))
            candidate=draft; state=deepcopy(latest)
            state[key]['segments'][index]=draft  # provisional state never becomes render eligible
            try:
                prepared=prepare_for_render(request_id,identity,candidate,source,state,aspect,{},purpose='preview')
            except BoundaryReviewRequired as exc:
                assessment_id=exc.diagnostics.get('assessment_id')
                with evidence.database() as db:
                    assessment=_get(db,assessment_id,'boundary_assessment') if assessment_id else None
                if not assessment:
                    raise
                if any(r in assessment.get('reasons',[]) for r in ('EDITORIAL_VALUE_NOT_PRESERVED','DUPLICATE_EDITORIAL_VALUE')):
                    raise  # A lost recommendation is not another timestamp retry.
                bounds=assessment['suggested_semantic_bounds']
                intended_units=assessment.get('suggested_unit_range')
                continue
            with evidence.database() as db:
                db.execute('BEGIN IMMEDIATE')
                preview_authority(db,request_id)
                _,latest=_state(db,request_id)
                if (latest[key]['segments'][index]!=original_candidate or (latest.get(review_key) or {}).get(str(index)) or (latest.get('website_clip_reviews') or {}).get(identity)
                        or latest.get('schedule_master') or (db.execute("SELECT 1 FROM sqlite_master WHERE name='clip_review_revisions'").fetchone() and db.execute('SELECT 1 FROM clip_review_revisions WHERE request_id=? AND asset_id=?',(request_id,identity)).fetchone())):
                    raise BoundaryReviewRequired('DRAFT_CHANGED_DURING_CONSTRUCTION')
                latest[key]['segments'][index]=prepared
                db.execute('UPDATE telegram_requests SET state_json=? WHERE request_id=?',(json.dumps(latest),request_id))
                _put(db,'candidate_construction_result',operation+':result',dict(status='VALIDATED',
                    revision=preview_ticket(request_id,latest,identity)['revision'],specification_id=prepared['boundary_specification_id']))
            return prepared
        raise BoundaryReviewRequired('CONSTRUCTION_UNRESOLVED',reasons=assessment['reasons'] if assessment else [])
    except PreviewStopped as exc:
        if exc.reason=='discovery_time_budget':
            with evidence.database() as db:
                preview_authority(db,request_id)
                _put(db,'candidate_construction_pause',operation+':pause:'+str(step),checkpoint)
                evidence.record('candidate_construction_checkpoint',operation+':resume',checkpoint,db=db)
        raise
    except PreviewConflict:
        raise
    except Exception as exc:
        with evidence.database() as db:
            preview_authority(db,request_id)
            diagnostics={**getattr(exc,'diagnostics',{})}
            if assessment:
                diagnostics.setdefault('reasons',assessment.get('reasons',[]))
                diagnostics.setdefault('assessment_id',assessment_id)
            _put(db,'candidate_construction_result',operation+':result',dict(status='HELD',category=type(exc).__name__,diagnostics=diagnostics))
        raise


def configuration(candidate, aspect):
    prefixes = ("SPEAKER_", "VERTICAL_", "FFMPEG_", "VIDEO_")
    return dict(aspect=aspect, framing_mode=candidate.get("framing_mode"),
                **({"vertical_settings":candidate["vertical_settings"]} if aspect=="9:16" and candidate.get("vertical_settings") is not None else {}),
                settings={k:v for k,v in os.environ.items() if k.startswith(prefixes)})


def _selected_ticket(request_id, state, identity):
    for lane, (key, _) in LANES.items():
        for index, clip in enumerate((state.get(key) or {}).get("segments") or []):
            if asset_id(request_id, lane, clip, index) == identity:
                return ticket(request_id, state, lane, index)
    raise BoundaryReviewRequired("SELECTED_IDENTITY_MISSING")


def transcript_units(transcript, duration):
    """Keep original segment/word indices and overlapping speaker evidence intact."""
    if not isinstance(transcript, list) or not transcript:
        raise BoundaryReviewRequired("TRANSCRIPT_MISSING")
    units, previous = [], -1.
    from transcript_timing import normalize_words, TranscriptTimingError
    for index, segment in enumerate(transcript):
        try:
            if any(type(segment[k]) not in (int,float) for k in ("start","end")):
                raise ValueError("Invalid timing type")
            start, end = float(segment["start"]), float(segment["end"])
            text = str(segment["text"]).strip()
        except (KeyError, TypeError, ValueError):
            raise BoundaryReviewRequired("TRANSCRIPT_REFERENCE_INVALID", segment_index=index) from None
        if not text or not math.isfinite(start+end) or not 0 <= start < end <= duration or start < previous:
            raise BoundaryReviewRequired("TRANSCRIPT_REFERENCE_INVALID", segment_index=index)
        previous = start
        if segment.get("words"):
            try:
                if any(type(w.get(k)) not in (int,float) for w in segment["words"] for k in ("start","end")):
                    raise TranscriptTimingError("Invalid timing type")
                words, _ = normalize_words(segment["words"], duration)
            except TranscriptTimingError:
                raise BoundaryReviewRequired("WORD_TIMING_INVALID", segment_index=index) from None
            if any(w["start"] < start or w["end"] > end for w in words):
                raise BoundaryReviewRequired("WORD_PARENT_MISMATCH", segment_index=index)
            for word_index, word in enumerate(words):
                units.append({**word, "segment_index":index, "word_index":word_index,
                              "timing_basis":"provider_word_timing", "speaker":word.get("speaker", segment.get("speaker"))})
        else:
            units.append(dict(word=text, start=start, end=end, segment_index=index,
                              word_index=None, speaker=segment.get("speaker"),
                              timing_basis="provider_segment_timing"))
    return units


# FFmpeg duration/seek arguments use AV_TIME_BASE (microseconds). Source audio
# samples, when reported by the existing acoustic decode, are the source-media
# authority for construction progress; never snap approved cuts to video frames.
FFMPEG_TIME_BASE = 1_000_000
ACOUSTIC_UNCERTAINTY = Decimal('0.02')
TIMED_CAPTURE_MARGIN = Decimal('0.1')  # Existing validator contract, not a new padding policy.


def feasible_cut(low, high, anchor):
    """Select only representable FFmpeg seek ticks inside the proven interval."""
    low,high,anchor=map(lambda v:Decimal(str(v)),(low,high,anchor))
    first=int((low*FFMPEG_TIME_BASE).to_integral_value(rounding=ROUND_CEILING))
    last=int((high*FFMPEG_TIME_BASE).to_integral_value(rounding=ROUND_FLOOR))
    if first>last:return None
    tick=int((anchor*FFMPEG_TIME_BASE).to_integral_value(rounding=ROUND_HALF_EVEN))
    return float(Decimal(min(last,max(first,tick)))/FFMPEG_TIME_BASE)


def construction_signature(candidate, sample_rate=None):
    """Internal progress identity only; frozen revisions/bounds are untouched.

    Same decoded-sample positions and intended speech are not new evidence.
    Missing sample metadata uses the strict FFmpeg seek time base, not an
    invented frame rate or a relaxed acoustic tolerance.
    """
    rate=sample_rate or FFMPEG_TIME_BASE
    ticks=[int((Decimal(str(candidate[k]))*rate).to_integral_value(rounding=ROUND_HALF_EVEN))
           for k in ('start','end')]
    return digest([rate,ticks,candidate.get('transcript'),
        (candidate.get('construction_provenance') or {}).get('intended_unit_range')])


def _quiet_spans(left, right, cut):
    return (Decimal(str(left))+ACOUSTIC_UNCERTAINTY <= Decimal(str(cut)) <=
            Decimal(str(right))-ACOUSTIC_UNCERTAINTY)


def acoustic_edge(source, cut, edge, duration):
    """Measure nearby quiet and propose its nearest midpoint, never fixed padding.

    The bounded scan window is evidence context, not a crop/padding instruction.
    Quiet must span the actual chosen cut; a proposal never alters approved bounds.
    """
    # Rebase from the exact seek value sent to FFmpeg, not an unrepresentable
    # binary float that its microsecond time parser must round independently.
    origin=float(f'{max(0.,cut-1.5):.6f}')
    span=(Decimal(str(min(duration,cut+1.5)))-Decimal(str(origin))).quantize(
        Decimal('0.000001'),rounding=ROUND_FLOOR)
    ceiling=float(Decimal(str(origin))+span)
    result = speech._run([os.getenv("FFMPEG_BINARY", "ffmpeg"), "-hide_banner", "-nostats",
        "-ss", f"{origin:.6f}", "-i", str(source), "-t", str(span), "-vn", "-af",
        "silencedetect=noise=-35dB:d=0.08", "-f", "null", "-"])
    opened, intervals = None, []
    for kind, value in re.findall(r"silence_(start|end): ([0-9.]+)", result.stderr):
        value = float(Decimal(str(origin))+Decimal(value))
        if kind == "start":
            opened = value
        elif opened is not None:
            intervals.append([opened, min(value, ceiling)])
            opened = None
    if opened is not None:
        intervals.append([opened, ceiling])
    # 20ms is measurement uncertainty at the cut, not automatic silence padding.
    clean = [r for r in intervals if Decimal(str(r[1]))-Decimal(str(r[0])) >= Decimal('0.08')]
    spanning = [r for r in clean if _quiet_spans(r[0],r[1],cut)]
    options = [r for r in clean if (r[1] <= cut if edge == "start" else r[0] >= cut)]
    proposed = min(options, key=lambda r:abs(sum(r)/2-cut)) if options else None
    rates=re.findall(r'Audio: [^\n]*?([0-9]+) Hz',result.stderr)
    sample_rate=int(rates[-1]) if rates else None  # selected decoded output stream
    return dict(edge=edge, cut=cut, scan=[origin, ceiling], quiet_intervals=clean,
                source_sample_rate=sample_rate,seek_time_base=FFMPEG_TIME_BASE,
                measured_clear=bool(spanning), resolution_uncertainty_seconds=float(ACOUSTIC_UNCERTAINTY),
                suggested_cut=cut if spanning else sum(proposed)/2 if proposed else None,
                automatic_adjustment=False)


def prepare_for_render(request_id, identity, candidate, source, state, aspect, approved_revisions, *, purpose='selected'):
    """Existing explicit render action only; persist specification before FFmpeg."""
    source = Path(source)
    from render_recovery import preview_ticket
    selected = preview_ticket(request_id, state, identity) if purpose == 'preview' else _selected_ticket(request_id, state, identity)
    validation = state.get("source_validation") or {}
    source_sha = validation.get("source_sha256")
    source_id = (state.get("parsed") or {}).get("video_id")
    if not source_sha or not source_id or _hash_file(source) != source_sha:
        raise BoundaryReviewRequired("SOURCE_IDENTITY_INVALID")
    if validation.get("source_id", source_id) != source_id:
        raise BoundaryReviewRequired("SOURCE_IDENTITY_INVALID")
    inputs = {k:candidate.get(k) for k in ("start","end","duration","framing_mode","transcript")}
    if purpose == 'preview':
        inputs['duration'] = float(candidate['end'])-float(candidate['start'])
    if aspect=="9:16" and candidate.get("vertical_settings") is not None:inputs["vertical_settings"]=candidate["vertical_settings"]
    inputs.update(candidate_id=candidate.get("candidate_id") or identity, review_revisions=approved_revisions, source_sha256=source_sha)
    if digest(inputs) != selected["revision"] or selected["approval_revisions"] != approved_revisions:
        raise BoundaryReviewRequired("APPROVED_INPUT_DIFFERS")
    duration = speech.media_duration(source)
    try:
        start, end = float(candidate["start"]), float(candidate["end"])
    except (KeyError, TypeError, ValueError):
        raise BoundaryReviewRequired("CANDIDATE_INTERVAL_INVALID") from None
    if not math.isfinite(start+end) or not 0 <= start < end <= duration:
        raise BoundaryReviewRequired("CANDIDATE_INTERVAL_INVALID")
    if aspect not in {"9:16", "16:9"} or (aspect == "9:16" and end-start > 90) or (aspect == "16:9" and end-start < 180):
        raise BoundaryReviewRequired("FORMAT_DURATION_INVALID")
    transcript = state.get("topic_source_segments") or []
    units = transcript_units(transcript, duration)
    included = [i for i,u in enumerate(units) if u["end"] > start and u["start"] < end]
    construction=candidate.get('construction_provenance') or {}
    intended=construction.get('intended_unit_range')
    if intended is not None:
        if (construction.get('version')!='sentence-first-v2' or not isinstance(intended,list) or len(intended)!=2
                or any(type(i) is not int for i in intended) or not 0<=intended[0]<=intended[1]<len(units)):
            raise BoundaryReviewRequired('INTENDED_SPEECH_REFERENCE_INVALID')
        included=list(range(intended[0],intended[1]+1))
        passage=units[included[0]:included[-1]+1]
        if (candidate.get('transcript')!=' '.join(u['word'] for u in passage)
                or min(u['start'] for u in passage)<start or max(u['end'] for u in passage)>end):
            raise BoundaryReviewRequired('INTENDED_SPEECH_NOT_CAPTURED')
    if not included:
        raise BoundaryReviewRequired("PASSAGE_EVIDENCE_MISSING")
    first, last = min(included), max(included)
    # Four words are not four transcript segments. With word-timed sources the
    # old window commonly omitted the question or sentence preceding the cut.
    first_segment, last_segment = units[first]['segment_index'], units[last]['segment_index']
    left = next(i for i,u in enumerate(units) if u['segment_index'] >= max(0,first_segment-4))
    right = next((i for i,u in enumerate(units) if u['segment_index'] > last_segment+4),len(units))
    context_units = units[left:right]
    binding = dict(request_id=request_id, asset_id=identity, candidate_id=selected["candidate_id"],
        approved_input_revision=selected["revision"], approved_revisions=approved_revisions,
        source_video_id=source_id, source_sha256=source_sha, transcript_revision=digest(transcript),
        aspect=aspect, purpose=purpose, start=start, end=end, transcript=candidate.get("transcript"),
        words_digest=digest(candidate.get("words")), configuration=configuration(candidate, aspect),
        semantic_context_revision=digest(context_units))
    if intended is not None:
        binding['intended_unit_range']=intended
    editorial_contract=None
    peers=[]
    if purpose=='preview' and not approved_revisions:
        from render_recovery import editorial_peers
        peers=editorial_peers(request_id,state,'short' if aspect=='9:16' else 'highlight',identity)
        if peers:binding['diversity_reference_revision']=digest(peers)
    if purpose=='preview' and (construction.get('editorial_content_changed') or construction.get('editorial_validation_required')):
        if not isinstance(construction.get('editorial_origin'),dict):
            raise BoundaryReviewRequired('EDITORIAL_ORIGIN_MISSING')
        # Reuse the existing approved playbook and review call. Do not fetch a
        # fresh remote prompt, rescan the episode, or score by duration alone.
        import telegram_intake as tg
        if aspect=='9:16':
            rubric=getattr(tg,'_SHORT_FRAMEWORK_LIVE_CACHE','') or tg._packaged_short_framework_prompt()
        else:
            import selection_specs
            rubric=selection_specs._cache or (Path(__file__).parent/'ripped_shorts_16x9_framework.txt').read_text(encoding='utf-8')
        editorial_contract=dict(version='constructed-passage-editorial-v2',
            original=construction['editorial_origin'],playbook=rubric,
            playbook_sha256=hashlib.sha256(rubric.encode()).hexdigest())
        binding['editorial_revision']=digest(editorial_contract)
    key = "boundary-assessment:" + VERSION + ":" + digest(binding)
    # A corrected response contract gets one versioned cache identity for an
    # explicitly retried malformed response. Successful semantic work is reused;
    # a failure of this version remains held rather than generating retry keys.
    with evidence.database() as db:
        failed=db.execute("SELECT status,result FROM source_analyses WHERE analysis_id=?",(key,)).fetchone()
    if failed and failed['status']=='FAILED':
        import json
        failure=(json.loads(failed['result'] or '{}').get('validation_failure') or {})
        from render_recovery import TECHNICAL_PROPOSAL_FAILURES
        if failure.get('category') in TECHNICAL_PROPOSAL_FAILURES and failure.get('response_contract')!='complete-passage-evidence-v1':
            key+=':structured-evidence-v1'

    # Technical source evidence is cached independently of the semantic verdict.
    # A changed threshold must not repeat an unchanged editorial model request.
    minimum_db = float(os.getenv('RENDER_AUDIO_MIN_MAX_DB', '-50'))
    audio_key = 'source-passage-audio:v1:' + digest([source_sha,start,end,minimum_db])
    def verify_source_audio():
        from main import _assert_source_audio
        started=time.monotonic()
        try:
            level = _assert_source_audio(source,start=start,duration=end-start,aspect=aspect)
        except RuntimeError as exc:
            raise BoundaryReviewRequired(getattr(exc,'audio_failure_category','PASSAGE_AUDIO_UNUSABLE'), error_type=type(exc).__name__) from None
        return dict(status='VERIFIED',source_sha256=source_sha,start=start,end=end,
                    max_volume_db=level,minimum_db=minimum_db,basis='decoded_source_passage_and_validated_timed_speech',
                    elapsed_seconds=round(time.monotonic()-started,3))
    source_audio = evidence.cached_analysis(audio_key, verify_source_audio)

    def analyze():
        started=time.monotonic()
        context = dict(subject=candidate.get("title") or candidate.get("subject_description"),
            selection_reason=candidate.get("reason") or candidate.get("why_it_will_work"),
            intended_excerpt=candidate.get("transcript"), included_unit_indices=[first-left,last-left],
            note="Surrounding units are context, not automatically included speech. Whole segments are not word-precise.")
        if editorial_contract:
            context['editorial_contract']=editorial_contract
        if peers:
            context['qualified_same_format_passages']=peers
        semantic = speech.review_thought(context_units, start, end, aspect, context=context)
        semantic_seconds=time.monotonic()-started
        # Retain the actual response before schema/reference validation. Invalid
        # responses remain untrusted, but no longer disappear behind a hold code.
        with evidence.database() as db:
            _put(db,'boundary_semantic_response',key+':semantic-response',
                 dict(binding=binding,response=semantic))
        if not isinstance(semantic, dict):
            raise BoundaryReviewRequired("SEMANTIC_RESPONSE_INVALID")
        a,b = semantic.get("first_word"), semantic.get("last_word")
        if type(a) is not int or type(b) is not int or not 0 <= a <= b < len(context_units):
            raise BoundaryReviewRequired("SEMANTIC_REFERENCE_INVALID", first_type=type(a).__name__, last_type=type(b).__name__, valid_units=len(context_units))
        reasons = []
        if peers:
            diversity=semantic.get('diversity') or {}
            duplicates=diversity.get('duplicate_asset_ids')
            if (type(diversity.get('distinct')) is not bool or not isinstance(duplicates,list)
                    or any(a not in {p['asset_id'] for p in peers} for a in duplicates)
                    or not isinstance(diversity.get('reason'),str) or not diversity['reason'].strip()):
                raise BoundaryReviewRequired('DIVERSITY_EVIDENCE_INVALID')
            if diversity['distinct'] is not True or duplicates:
                reasons.append('DUPLICATE_EDITORIAL_VALUE')
        if editorial_contract:
            editorial=semantic.get('editorial')
            if not isinstance(editorial,dict):
                raise BoundaryReviewRequired('EDITORIAL_EVIDENCE_MISSING')
            if (any(editorial.get(k) is not True for k in
                    ('eligible','original_message_preserved','hook_fulfilled','payoff_preserved'))):
                reasons.append('EDITORIAL_VALUE_NOT_PRESERVED')
            score=editorial.get('score')
            if (type(score) not in (int,float) or not math.isfinite(score) or not 0<=score<=100
                    or not isinstance(editorial.get('reason'),str) or not editorial['reason'].strip()):
                raise BoundaryReviewRequired('EDITORIAL_EVIDENCE_INVALID')
        if any(semantic.get(k) is not True for k in ("complete_start","complete_end","complete_thought")):
            reasons.append("SEMANTIC_INCOMPLETE")
        if semantic.get("context_sufficient") is not True:
            reasons.append("CONTEXT_NOT_ESTABLISHED")
        required_units = {a,b}
        for name in ("setup_units", "payoff_units"):
            references = semantic.get(name)
            if (not isinstance(references, list) or not references or
                    any(type(i) is not int or not 0 <= i < len(context_units) for i in references) or len(set(references)) != len(references)):
                raise BoundaryReviewRequired("SEMANTIC_EVIDENCE_REFERENCE_INVALID", field=name)
            required_units.update(references)
        # A cited question/payoff outside the suggested range is a request to
        # include context, not an invalid reference. Never discard that evidence.
        a,b = min(required_units),max(required_units)
        if a != first-left or b != last-left:
            reasons.append("CONTEXT_REQUIRES_EXPLICIT_EDIT")
        chosen = context_units[a:b+1]
        if any(u["start"] < start or u["end"] > end for u in chosen):
            reasons.append("TIMED_SPEECH_EXTENDS_OUTSIDE_CUT")
        acoustic_started=time.monotonic()
        edges = {edge:acoustic_edge(source, t, edge, duration) for edge,t in [("start",start),("end",end)]}
        acoustic_seconds=time.monotonic()-acoustic_started
        # Silence is one form of evidence, not a compulsory edit requirement.
        # Reliable word-timed speech wholly inside the cut can support a natural
        # transition with background sound. Segment timestamps cannot do this.
        word_timed = all(u['timing_basis']=='provider_word_timing' for u in chosen)
        for edge,cut in [('start',start),('end',end)]:
            margin = (Decimal(str(chosen[0]['start']))-Decimal(str(cut)) if edge=='start'
                      else Decimal(str(cut))-Decimal(str(chosen[-1]['end'])))
            crossing = any(u['start'] < cut < u['end'] for u in units)
            edges[edge]['neighboring_timing_crosses_cut'] = crossing
            edges[edge]['timed_capture_supported'] = word_timed and margin >= TIMED_CAPTURE_MARGIN and not crossing
            edges[edge]['timing_allowance_seconds'] = float(TIMED_CAPTURE_MARGIN) if word_timed else None
            edges[edge]['captured_margin_seconds'] = float(margin)
        if not all(v["measured_clear"] or v['timed_capture_supported'] for v in edges.values()):
            reasons.append("ACOUSTIC_EDGE_UNRESOLVED")
        return dict(version=VERSION, binding=binding, status="HELD" if reasons else "VALIDATED",
            execution_timing={'semantic_seconds':round(semantic_seconds,3),'acoustic_seconds':round(acoustic_seconds,3)},
            reasons=reasons, semantic=semantic, acoustic=edges,
            included_segments=sorted({u["segment_index"] for u in units[first:last+1]}),
            speech_units=deepcopy(units[first:last+1]), context_references=[dict(segment_index=u["segment_index"],word_index=u["word_index"]) for u in context_units],
            intended_transcript=candidate.get("transcript"), timing_precision=sorted({u["timing_basis"] for u in units[first:last+1]}),
            selection_provenance=deepcopy(candidate.get("selection_provenance") or {}),
            suggested_semantic_bounds=[chosen[0]["start"],chosen[-1]["end"]],
            suggested_unit_range=[left+a,left+b],
            boundary_changes_applied=False, approval_scope="existing_selected_asset_only")

    # Admission is outside cached_analysis: a paused execution must not poison
    # the immutable semantic cache with a persisted provider-failure verdict.
    if purpose=='preview':
        from render_recovery import preview_authority
        with evidence.database() as db:preview_authority(db,request_id,admission=True)
    if purpose=='preview':
        from render_recovery import preview_cached_analysis
        assessment=preview_cached_analysis(request_id,key,analyze)
    else:
        assessment=evidence.cached_analysis(key,analyze)
    with evidence.database() as db:
        _put(db, "boundary_assessment", key, assessment)
    if assessment["status"] != "VALIDATED":
        raise BoundaryReviewRequired("EVIDENCE_UNRESOLVED", assessment_id=key, reasons=assessment["reasons"])
    spec = {**assessment, "assessment_id":key, "source_audio":source_audio}
    spec_id = "boundary-specification:" + digest(spec)
    with evidence.database() as db:
        _put(db, "boundary_specification", spec_id, spec)
    if editorial_contract:
        editorial=assessment['semantic']['editorial']
        candidate={**candidate,'score':editorial['score'],'reason':editorial['reason'],
            'editorial_revision':binding['editorial_revision']}
        # Keep obsolete recommendation fields in immutable construction history,
        # not on the newly validated passage or its creator-facing card.
        for field in ('score_total','why_it_will_work','hook','summary','payoff','shareability_reason',
                      'score_hook','score_completeness','score_impact','score_shareability','score_variety'):
            candidate.pop(field,None)
    return {**candidate, "boundary_specification_id":spec_id,
            "boundary_request_id":request_id, "boundary_asset_id":identity,
            "boundary_specification_fingerprint":digest(spec), "requires_boundary_specification":True}


def retained_specification(candidate, aspect, *, request_id=None, asset_id=None):
    """Read exact immutable presentation evidence; never grants render admission."""
    spec_id=candidate.get('boundary_specification_id')
    with evidence.database() as db:
        spec=_get(db,spec_id,'boundary_specification') if spec_id else None
        if not spec or spec.get('status')!='VALIDATED' or digest(spec)!=candidate.get('boundary_specification_fingerprint'):
            raise BoundaryReviewRequired('VALIDATED_SPECIFICATION_REQUIRED')
        binding=spec['binding']
        row=db.execute('SELECT state_json FROM telegram_requests WHERE request_id=?',(binding['request_id'],)).fetchone()
    if not row:raise BoundaryReviewRequired('REQUEST_IDENTITY_MISSING')
    import json
    state=json.loads(row['state_json'])
    if (candidate.get('boundary_request_id')!=binding['request_id'] or candidate.get('boundary_asset_id')!=binding['asset_id']
        or (candidate.get('candidate_id') or binding['asset_id'])!=binding['candidate_id']
        or request_id is not None and request_id!=binding['request_id'] or asset_id is not None and asset_id!=binding['asset_id']
        or digest(state.get('topic_source_segments') or [])!=binding['transcript_revision']
        or (state.get('parsed') or {}).get('video_id')!=binding['source_video_id']
        or (state.get('source_validation') or {}).get('source_sha256')!=binding['source_sha256']):
        raise BoundaryReviewRequired('SPECIFICATION_REVISION_CHANGED')
    if (aspect!=binding['aspect'] or candidate.get('start')!=binding['start'] or candidate.get('end')!=binding['end']
        or candidate.get('transcript')!=binding['transcript'] or digest(candidate.get('words'))!=binding['words_digest']
        or configuration(candidate,aspect)!=binding['configuration']):
        raise BoundaryReviewRequired('RENDER_INPUT_DIFFERS_FROM_SPECIFICATION')
    if binding.get('intended_unit_range')!=(candidate.get('construction_provenance') or {}).get('intended_unit_range'):
        raise BoundaryReviewRequired('INTENDED_SPEECH_REVISION_CHANGED')
    if binding.get('editorial_revision'):
        editorial=spec['semantic']['editorial']
        if candidate.get('editorial_revision')!=binding['editorial_revision'] or candidate.get('score')!=editorial['score'] or candidate.get('reason')!=editorial['reason']:
            raise BoundaryReviewRequired('EDITORIAL_REVISION_CHANGED')
    return spec,state


def caption_selection(candidate, *, request_id, asset_id):
    """Verify selected units against the unchanged authoritative source table."""
    spec,state=retained_specification(candidate,'9:16',request_id=request_id,asset_id=asset_id)
    source=state.get('topic_source_segments') or []
    units=transcript_units(source,max(float(s['end']) for s in source))
    table={(u['segment_index'],u['word_index']):(i,u) for i,u in enumerate(units)}
    selected=spec.get('speech_units');previous=-1
    if not isinstance(selected,list) or not selected:raise BoundaryReviewRequired('CAPTION_CANONICAL_SELECTION_MISSING')
    for unit in selected:
        if not isinstance(unit,dict) or type(unit.get('segment_index')) is not int or unit.get('word_index') is not None and type(unit.get('word_index')) is not int:
            raise BoundaryReviewRequired('CAPTION_CANONICAL_REFERENCE_INVALID')
        index,current=table.get((unit['segment_index'],unit.get('word_index')),(-1,{}))
        if index<=previous or any(unit.get(k)!=current.get(k) for k in ('start','end','word','speaker')):
            raise BoundaryReviewRequired('CAPTION_CANONICAL_REFERENCE_INVALID')
        previous=index
    return spec


def consume(source, candidate, aspect):
    """Render authority additionally requires CURRENT admission and physical hash."""
    spec,state=retained_specification(candidate,aspect)
    binding=spec['binding']
    from render_recovery import preview_ticket
    current=(preview_ticket(binding['request_id'],state,binding['asset_id']) if binding.get('purpose')=='preview'
             else _selected_ticket(binding['request_id'],state,binding['asset_id']))
    if (current['candidate_id']!=binding['candidate_id'] or current['revision']!=binding['approved_input_revision']
        or current['approval_revisions']!=binding['approved_revisions']):raise BoundaryReviewRequired('SPECIFICATION_REVISION_CHANGED')
    if _hash_file(source)!=binding['source_sha256']:raise BoundaryReviewRequired('SOURCE_IDENTITY_CHANGED')
    return spec


def verify_export(source,output,start,end,*,audio_contract=None,canonical_source_sha256=None):
    if audio_contract is None:return _verify_export_audio(source,output,start,end)
    from autoclip_audio import reference
    with reference(source,start,end,audio_contract,canonical_source_sha256,Path(output).parent) as (normalized,proof):
        result=_verify_export_audio(normalized,output,0.,end-start,whole_passage=True)
        return {**result,'audio_reference':proof,'canonical_source_bounds':[start,end]}


def _verify_export_audio(source, output, start, end,*,whole_passage=False):
    """Independent exported-audio/source comparison, not a second ASR spelling vote.

    Same exact source passage, no lag search that could conceal a shifted cut.
    AAC/sample uncertainty can still hold a render; never claim phoneme precision
    from a segment timestamp or a model's punctuation.
    """
    from array import array
    import subprocess
    def pcm(path, position, duration, *, sample_offset=None, sample_count=None):
        filters = 'aresample=8000:first_pts=0'
        if sample_offset is not None:
            # Decode from the approved passage origin before selecting samples.
            # A new tail seek can reset stateful codec/resampler history and
            # disagree with the exact audio used by the existing renderer.
            # atrim bounds stdout; even long highlights retain only this edge.
            filters += f',atrim=start_sample={sample_offset}:end_sample={sample_offset+sample_count}'
        result = subprocess.run([os.getenv("FFMPEG_BINARY", "ffmpeg"), "-v", "error",
            "-ss", str(position), "-i", str(path), "-t", str(duration), "-vn",
            # Respect the requested media timeline, including encoded start PTS.
            # Raw PCM otherwise drops a leading timestamp gap on some builds.
            # No lag search or time stretching: changed speech still fails correlation.
            "-ac", "1", "-af", filters, "-ar", "8000",
            "-f", "s16le", "pipe:1"], capture_output=True, timeout=60)
        if result.returncode:
            raise BoundaryReviewRequired("EXPORTED_AUDIO_UNREADABLE")
        samples = array("h"); samples.frombytes(result.stdout)
        if __import__("sys").byteorder != "little": samples.byteswap()
        return samples
    measurements = []
    length = min(2., end-start)
    if whole_passage:
        count=int((Decimal(str(end-start))*8000).to_integral_value(rounding=ROUND_HALF_EVEN))
        reference=pcm(source,start,end-start,sample_offset=0,sample_count=count)
        exported=pcm(output,0.,end-start,sample_offset=0,sample_count=count)
        if abs(len(reference)-len(exported))>16 or min(len(reference),len(exported))<400:
            raise BoundaryReviewRequired('EXPORTED_AUDIO_INTERVAL_MISMATCH',expected_samples=len(reference),actual_samples=len(exported),sample_rate=8000)
        size=min(len(reference),len(exported));window=min(16000,size)
        starts=sorted(set(range(0,max(1,size-window+1),window))|{max(0,size-window)})
        minimum=1.;voiced=0
        for at in starts:
            x,y=reference[at:at+window],exported[at:at+window];n=len(x)
            mx,my=sum(x)/n,sum(y)/n;xx=sum((v-mx)**2 for v in x);yy=sum((v-my)**2 for v in y)
            if xx/n<4:
                if yy/n>=4 or max(map(abs,y),default=0)>164:
                    raise BoundaryReviewRequired('EXPORTED_AUDIO_DIFFERS_FROM_SOURCE',position=at/8000,sample_rate=8000)
                continue
            if yy/n<4:raise BoundaryReviewRequired('EXPORTED_SPEECH_MISSING',position=at/8000,sample_rate=8000)
            correlation=sum((a-mx)*(b-my) for a,b in zip(x,y))/math.sqrt(xx*yy)
            if correlation<.985:raise BoundaryReviewRequired('EXPORTED_AUDIO_DIFFERS_FROM_SOURCE',position=at/8000,correlation=round(correlation,5))
            minimum=min(minimum,correlation);voiced+=1
        full=dict(windows=len(starts),voiced_windows=voiced,minimum_correlation=minimum,sample_rate=8000)

    for edge, position in [("start",0.), ("end",end-start-length)]:
        offset = int((Decimal(str(position))*8000).to_integral_value(rounding=ROUND_HALF_EVEN))
        window = int((Decimal(str(length))*8000).to_integral_value(rounding=ROUND_HALF_EVEN))
        expected = pcm(source, start, position+length, sample_offset=offset, sample_count=window)
        actual = pcm(output, 0., position+length, sample_offset=offset, sample_count=window)
        count = min(len(expected), len(actual))
        if count < 400 or abs(len(expected)-len(actual)) > 16:
            raise BoundaryReviewRequired("EXPORTED_AUDIO_INTERVAL_MISMATCH", edge=edge,
                expected_samples=len(expected), actual_samples=len(actual), position=position,
                sample_rate=8000)
        x,y = expected[:count],actual[:count]
        mx,my = sum(x)/count,sum(y)/count
        xx,yy = sum((v-mx)**2 for v in x),sum((v-my)**2 for v in y)
        if min(xx,yy)/count < 4:
            raise BoundaryReviewRequired("EXPORTED_EDGE_SPEECH_UNVERIFIABLE", edge=edge)
        correlation = sum((a-mx)*(b-my) for a,b in zip(x,y))/math.sqrt(xx*yy)
        if correlation < .985:
            raise BoundaryReviewRequired("EXPORTED_AUDIO_DIFFERS_FROM_SOURCE", edge=edge, correlation=round(correlation,5))
        measurements.append(dict(edge=edge, correlation=correlation, samples=count, sample_rate=8000))
    extra = pcm(output, end-start, .3)
    if extra and max(map(abs,extra)) > 164:
        raise BoundaryReviewRequired("AUDIO_OUTSIDE_APPROVED_INTERVAL")
    decoded = speech._run([os.getenv("FFMPEG_BINARY", "ffmpeg"), "-hide_banner",
        "-xerror", "-err_detect", "explode", "-i", str(output), "-af", "volumedetect", "-f", "null", "-"])
    volume = re.search(r"max_volume: ([-0-9.]+) dB", decoded.stderr)
    if not volume or float(volume.group(1)) <= -60:
        raise BoundaryReviewRequired("EXPORTED_AUDIO_INAUDIBLE")
    return dict(source_audio_edges=measurements, full_decode=True, max_volume_db=float(volume.group(1)),**({'whole_passage_audio':full} if whole_passage else {}))


def rebind_vertical_settings(source,original,candidate,state):
    """Reuse validated speech only for an exact visual-settings-only revision."""
    if {k:v for k,v in original.items() if k not in {'vertical_settings','vertical_draft_revision'}}!={k:v for k,v in candidate.items() if k not in {'vertical_settings','vertical_draft_revision'}}:
        raise BoundaryReviewRequired('VISUAL_REVISION_CHANGED_SPEECH')
    spec=consume(source,original,'9:16')
    binding=deepcopy(spec['binding']);rid=binding['request_id'];asset=binding['asset_id']
    from render_recovery import preview_ticket
    current=(preview_ticket(rid,state,asset) if binding.get('purpose')=='preview' else _selected_ticket(rid,state,asset))
    binding.update(approved_input_revision=current['revision'],approved_revisions=current['approval_revisions'],configuration=configuration(candidate,'9:16'))
    revised={**deepcopy(spec),'binding':binding,'visual_rebind_from':original['boundary_specification_id']}
    key='boundary-specification:'+digest(revised)
    with evidence.database() as db:
        from render_recovery import preview_authority
        preview_authority(db,rid)
        _put(db,'boundary_specification',key,revised)
    return {**candidate,'boundary_specification_id':key,'boundary_specification_fingerprint':digest(revised)}
