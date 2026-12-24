"""Recorded mixed-window failure and external timed-transcript invariants."""
from copy import deepcopy
import pytest
from transcript_timing import normalize_transcript, TranscriptTimingError


def test_shared_transcript_ingress_changes_trigger_contract_ci():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    triggers=(root/'.github/workflows/stored-transcript-render.yml').read_text().split('permissions:',1)[0]
    for path in ('transcript_timing.py','audio_master_handoff.py','tests/test_transcript_contract.py'):
        assert "      - '"+path+"'" in triggers,path


def test_notification_and_future_python_edits_trigger_the_full_contract_suite():
    import ast
    import fnmatch
    from pathlib import Path

    workflow = (Path(__file__).resolve().parents[1] /
                '.github/workflows/stored-transcript-render.yml').read_text()
    trigger = workflow.split('permissions:', 1)[0]
    paths = [ast.literal_eval(line.split('- ', 1)[1])
             for line in trigger.splitlines() if line.strip().startswith('- ')]
    for changed in ('review_navigation.py', 'future_notification.py',
                    'tests/test_future_notification.py'):
        assert any(fnmatch.fnmatchcase(changed, pattern) for pattern in paths), changed
    # Broad admission must reach the full suite independently of the media gate.
    contract_job = workflow.split('  topic-contract:', 1)[1]
    assert '    if:' not in contract_job
    assert 'python -m pytest tests ' in contract_job


def retained_word(word,start,end,edge=False):
    measured=dict(word=word,start=start,end=end,provider_segment_end=edge)
    return dict(**measured,text=word,words=[measured],timing_basis='provider_word_timing')


def recorded_units():
    # Sanitized adjacent measurements from the checksummed 97dab588 capture.
    return [retained_word('to',604.460000038147,604.7600002288818,True),
            retained_word('church',604.7600002288818,604.7600002288818),
            retained_word('and',604.7600002288818,605.0200004577637),
            dict(text='Coarse provider passage.',start=606,end=608,
                 timing_basis='provider_segment_timing')]


def test_actual_mixed_window_composes_measured_words_before_persistence(monkeypatch):
    import clip_completion as clip
    units=recorded_units()
    # transcribe_window returns measured words rather than persisted wrappers.
    incoming=[dict(w['words'][0]) if w.get('words') else w for w in units]
    monkeypatch.setattr(clip,'media_duration',lambda _:610)
    monkeypatch.setattr(clip,'transcribe_window',lambda *a:incoming)
    monkeypatch.setenv('RIPPED_TRANSCRIPTION_CHUNK_SECONDS','900')
    result=clip.transcribe_source('retained.mp4')
    assert all(s['end']>s['start'] for s in result)
    assert [w for s in result for w in s.get('words',[])]==incoming[:3]
    assert result[1]['text']=='church and'


def test_retained_atomic_words_recover_without_changing_measured_evidence():
    original=recorded_units();before=deepcopy(original)
    result=normalize_transcript(original,duration=610)
    assert original==before
    assert [w for s in result['segments'] for w in s.get('words',[])]==[r['words'][0] for r in original[:3]]
    assert result['segments'][1]['start']==604.7600002288818
    assert result['segments'][1]['end']==605.0200004577637
    assert normalize_transcript(result['segments'])['segments']==result['segments']


@pytest.mark.parametrize('row',[
    dict(text='Speech',start=1,end=1),dict(text='Speech',start=True,end=2),
    dict(text='Speech',start=0,end=float('nan')),dict(text='Speech',start=2,end=1),
    dict(text=None,start=0,end=1),dict(text='Speech',start=0),
])
def test_substantive_bad_evidence_is_typed_and_never_retried_unchanged(row):
    with pytest.raises(TranscriptTimingError) as failed:normalize_transcript([row])
    assert failed.value.diagnostics['retryable'] is False
    assert failed.value.diagnostics['segment_position']==0


def test_unordered_transcript_is_not_sorted():
    with pytest.raises(TranscriptTimingError):
        normalize_transcript([dict(text='Later',start=2,end=3),dict(text='Earlier',start=0,end=1)])


def test_aliases_and_chunk_offset_preserve_speaker_and_word_precision():
    row=dict(text='Measured speech.',start_seconds='0',end_seconds='2',speaker='A',
             speaker_verified=True,words=[dict(word='speech',start=.123456,end=1.987654,speaker='A')])
    segment=normalize_transcript([row],offset=600,duration=2)['segments'][0]
    assert segment['words'][0]['start']==600.123456
    assert segment['speaker']=='A' and segment['speaker_verified']
    assert segment['end']==602


def test_identity_mismatch_blocks_cached_reuse():
    with pytest.raises(TranscriptTimingError,match='source_mismatch'):
        normalize_transcript(dict(video_id='other',segments=recorded_units()),source_id='expected')


def test_blank_zero_duration_unit_is_only_safe_omission():
    rows=[dict(text='',start=0,end=0),dict(text='Complete.',start=1,end=2)]
    result=normalize_transcript(rows)
    assert [s['text'] for s in result['segments']]==['Complete.']
    assert result['diagnostics']['discarded_blank_zero_duration_segments']==1


def test_blank_point_in_retained_mixed_windows_does_not_destroy_measured_siblings():
    rows=recorded_units();rows.insert(1,dict(text='',start=604.7600002288818,end=604.7600002288818))
    result=normalize_transcript(rows)
    assert sum(len(s.get('words',[])) for s in result['segments'])==3
    assert result['diagnostics']['discarded_blank_zero_duration_segments']==1


def test_blank_segment_cannot_discard_nonblank_nested_word_evidence():
    with pytest.raises(TranscriptTimingError):
        normalize_transcript([dict(text='',start=1,end=1,words=[dict(word='Speech',start=1,end=1)]),
                              dict(text='Next.',start=2,end=3)])


def test_handoff_and_drive_cache_reject_same_unordered_data(tmp_path):
    import json
    from audio_master_handoff import parse_transcript
    from source_ingestion import _segments_from_json
    data=dict(segments=[dict(start=4,end=5,text='Later'),dict(start=1,end=2,text='Earlier')])
    path=tmp_path/'retained.json';path.write_text(json.dumps(data),encoding='utf-8')
    with pytest.raises(TranscriptTimingError):parse_transcript(path)
    with pytest.raises(TranscriptTimingError):_segments_from_json(data)


def test_drive_cache_does_not_invent_missing_duration():
    from source_ingestion import _segments_from_json,parse_timed_transcript
    with pytest.raises(TranscriptTimingError):_segments_from_json([dict(start=1,text='Real speech')])
    with pytest.raises(TranscriptTimingError):parse_timed_transcript('[00:01] Real speech')


def test_word_evidence_survives_sermon_rebasing_without_millisecond_rounding():
    from audio_master_handoff import normalize_sermon
    source=dict(start=100.123456,end=102.987654,text='Measured speech.',
                words=[dict(word='Measured',start=100.123456,end=102.987654)])
    rows=normalize_sermon([source],dict(sermon_start_seconds=100,sermon_end_seconds=110,transcript_timeline='original_service'))
    assert normalize_transcript(rows)['segments'][0]['words'][0]['end']==source['end']-100
    assert rows[0]['start']==source['start']-100


def test_deterministic_transcript_hold_cannot_auto_retry_or_revive_older_job():
    from test_semantic_boundary_recovery import watchdog,job
    held=job(dict(stage='transcript_integrity_blocked',transcript_integrity_hold={'condition':'invalid_interval'},
                  parsed={'video_id':'same'}))
    older=job(dict(stage='processing',parsed={'video_id':'same'}));older['request_id']='older'
    run,save,executor=watchdog([held,older])
    assert run()==0
    save.assert_not_called();executor.submit.assert_not_called()


def test_operator_diagnostics_are_read_only_and_exclude_private_text():
    import sqlite3,json
    from workflow_test_status import operational_snapshot
    state=dict(topic_source_segments=[dict(text='Private speech',start=1,end=2)],
        transcript_contract={'origin':'retained','transcript_revision':'revision'},
        transcript_integrity_hold={'category':'TRANSCRIPT_INTEGRITY_BLOCKED','condition':'invalid_interval',
                                   'segment_position':247,'retryable':False})
    with sqlite3.connect(':memory:') as db:
        snapshot=operational_snapshot(db,'request',state)
        assert snapshot['transcript_integrity']['hold']['segment_position']==247
        assert db.execute('SELECT name FROM sqlite_master').fetchall()==[]
    assert 'Private speech' not in json.dumps(snapshot)


def test_integrity_hold_overrides_generic_failure_and_never_confers_approval():
    from workflow_test_status import project
    state=dict(show_id='TDOG',source_validation={'status':'verified'},error='prior failure',
        transcript_integrity_hold={'condition':'invalid_interval','segment_position':247,'retryable':False})
    report=project('request',state)
    assert report['checkpoints']['TRANSCRIPT_READY']['status']=='BLOCKED'
    assert report['checkpoints']['TRANSCRIPT_READY']['failure_category']=='TRANSCRIPT_INTEGRITY_BLOCKED'
    assert report['checkpoints']['CLIPS_APPROVED']['status']=='WAITING_FOR_HUMAN'


@pytest.mark.parametrize('duration',['missing',None,1])
def test_measured_end_cannot_escape_approved_scope_when_duration_missing_or_stale(duration):
    from source_ingestion import _segments_from_json,restrict_to_boundary
    rows=[dict(text='Inside.',start=0,end=2),dict(text='Crossing.',start=5,end=15)]
    if duration!='missing':rows[1]['duration']=duration
    before=deepcopy(rows)
    retained=_segments_from_json(dict(segments=rows))
    assert [r['text'] for r in restrict_to_boundary(retained,dict(start=0,end=10))]==['Inside.']
    assert [r['text'] for r in restrict_to_boundary(rows,dict(start=0,end=10))]==['Inside.']
    assert rows==before


@pytest.mark.parametrize('path',['mixed','word_response','sentence'])
def test_all_word_composition_paths_enclose_every_measured_end(path):
    from transcript_timing import segments_from_units,normalize_response
    from clip_completion import _sentence
    words=[dict(word='Overlapping',start=0,end=2),
           dict(word='speech.',start=1,end=1.5,provider_segment_end=True)]
    before=deepcopy(words)
    if path=='mixed':result=segments_from_units(words)
    elif path=='word_response':result=normalize_response(dict(words=words))['segments']
    else:result=[_sentence(words)]
    assert result[0]['start']==0 and result[0]['end']==2
    assert normalize_transcript(result)['segments'][0]['words']==words
    assert words==before
