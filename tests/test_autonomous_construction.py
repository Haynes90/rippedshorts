"""Shared constructor/validator contracts; no production or provider operations."""
import pytest
from test_boundary_specification import passage
from test_construction_timing import draft_fixture
import boundary_specification as boundary


@pytest.mark.parametrize('brand',['TCB','TDOG'])
@pytest.mark.parametrize('lane,length',[('short',6.),('highlight',200.)])
@pytest.mark.parametrize('rate',[16000,44100,48000])
def test_constructor_uses_existing_word_timing_contract_without_inventing_quiet(passage,monkeypatch,brand,lane,length,rate):
    p=passage
    draft_fixture(p,monkeypatch,brand=brand,lane=lane,start=10.,end=10.+length,speech_end=10.+length)
    monkeypatch.setattr(boundary,'acoustic_edge',lambda *a:dict(quiet_intervals=[],measured_clear=False,source_sample_rate=rate))
    clip=boundary.construct_preview_candidate('request',lane,0,p['source'])
    assert clip['start']<=9.9 and clip['end']>=10.+length+.1
    spec=boundary.consume(p['source'],clip,'9:16' if lane=='short' else '16:9')
    assert all(e['timed_capture_supported'] for e in spec['acoustic'].values())
    assert p['reviewer'].call_count==1


def test_word_transition_cannot_cross_adjacent_speech(passage,monkeypatch):
    p=passage;draft_fixture(p,monkeypatch,start=10.,end=16.,speech_end=16.)
    s=p['read']();s['topic_source_segments'].insert(0,dict(start=9.,end=10.,text='Neighbor',words=[dict(start=9.,end=10.,word='Neighbor')]))
    p['write'](s)
    monkeypatch.setattr(boundary,'acoustic_edge',lambda *a:dict(quiet_intervals=[],measured_clear=False,source_sample_rate=44100))
    with pytest.raises(boundary.BoundaryReviewRequired):
        boundary.construct_preview_candidate('request','short',0,p['source'])
    assert not p['read']()['result']['segments'][0].get('boundary_specification_id')


def test_segment_timing_is_not_promoted_to_word_precision(passage,monkeypatch):
    p=passage;draft_fixture(p,monkeypatch)
    s=p['read']();s['topic_source_segments'][0].pop('words');p['write'](s)
    monkeypatch.setattr(boundary,'acoustic_edge',lambda *a:dict(quiet_intervals=[],measured_clear=False,source_sample_rate=48000))
    with pytest.raises(boundary.BoundaryReviewRequired):boundary.construct_preview_candidate('request','short',0,p['source'])


def test_seek_resolution_cannot_put_constructed_cut_outside_valid_interval():
    cut=boundary.feasible_cut('10.0000001','10.0000009','10.0000005')
    assert cut is None  # no FFmpeg microsecond tick satisfies the evidence
    cut=boundary.feasible_cut('10.0000001','10.0000029','10.0000005')
    assert cut in (10.000001,10.000002)


def test_some_playable_media_does_not_hide_unresolved_construction():
    from clip_review_state import processing_label
    assert 'Partial' in processing_label('awaiting_review',{'preview_first_version':1},[{},{}],[{}])


def test_budget_pause_resumes_exact_construction_without_repeating_completed_step(passage,monkeypatch):
    import render_recovery as rr
    p=passage;draft_fixture(p,monkeypatch)
    original=rr.preview_authority;admissions=[0]
    def authority(db,rid,*,admission=False):
        if admission:
            admissions[0]+=1
            if admissions[0]==2:raise rr.PreviewStopped('discovery_time_budget')
        return original(db,rid,admission=admission)
    monkeypatch.setattr(rr,'preview_authority',authority)
    with pytest.raises(rr.PreviewStopped):boundary.construct_preview_candidate('request','short',0,p['source'])
    assert p['reviewer'].call_count==0
    with boundary.evidence.database() as db:
        assert not db.execute("SELECT 1 FROM source_analyses WHERE status='FAILED'").fetchone()
        assert db.execute("SELECT 1 FROM intelligence_records WHERE kind='candidate_construction_pause'").fetchone()
    result=boundary.construct_preview_candidate('request','short',0,p['source'])
    assert result['boundary_specification_id'] and p['reviewer'].call_count==1


def test_paused_construction_cannot_resume_with_changed_transcript(passage,monkeypatch):
    import render_recovery as rr
    p=passage;draft_fixture(p,monkeypatch)
    original=rr.preview_authority
    def stop(db,rid,*,admission=False):
        if admission:raise rr.PreviewStopped('discovery_time_budget')
        return original(db,rid,admission=admission)
    monkeypatch.setattr(rr,'preview_authority',stop)
    with pytest.raises(rr.PreviewStopped):boundary.construct_preview_candidate('request','short',0,p['source'])
    monkeypatch.setattr(rr,'preview_authority',original)
    state=p['read']();state['topic_source_segments'][0]['text']='Changed evidence';p['write'](state)
    with pytest.raises(boundary.BoundaryReviewRequired,match='CONSTRUCTION_RUNNING_OR_UNCERTAIN'):
        boundary.construct_preview_candidate('request','short',0,p['source'])
    assert p['reviewer'].call_count==0


def test_provider_schema_requires_existing_evidence_and_only_supplied_references():
    from clip_completion import thought_response_schema
    response=thought_response_schema(12,{'editorial_contract':{'playbook':'Existing rubric'},
        'qualified_same_format_passages':[{'asset_id':'verified-peer'}]})
    root=response['json_schema']['schema'];fields=root['properties']
    assert response['json_schema']['strict'] and not root['additionalProperties']
    assert {'setup_units','payoff_units','editorial','diversity'}<=set(root['required'])
    assert fields['payoff_units']['items']=={'type':'integer','minimum':0,'maximum':11}
    assert fields['editorial']['required']==list(fields['editorial']['properties'])
    assert fields['diversity']['properties']['duplicate_asset_ids']['items']['enum']==['verified-peer']


def test_corrected_response_contract_reuses_success_and_bounds_failed_cache_recovery(passage):
    import json
    p=passage
    original=p['prepare']();assert p['prepare']()==original and p['reviewer'].call_count==1
    with boundary.evidence.database() as db:
        row=db.execute("SELECT analysis_id FROM source_analyses WHERE analysis_id LIKE 'boundary-assessment:%'").fetchone()
        db.execute("UPDATE source_analyses SET status='FAILED',result=?,error='retained invalid response' WHERE analysis_id=?",
            (json.dumps({'validation_failure':{'category':'SEMANTIC_EVIDENCE_REFERENCE_INVALID'}}),row[0]))
    corrected=p['prepare']();assert corrected['boundary_specification_id']!=original['boundary_specification_id']
    assert p['reviewer'].call_count==2 and p['prepare']()==corrected and p['reviewer'].call_count==2
    with boundary.evidence.database() as db:
        db.execute("UPDATE source_analyses SET status='FAILED',result=?,error='still malformed' WHERE analysis_id=?",
            (json.dumps({'validation_failure':{'category':'SEMANTIC_EVIDENCE_REFERENCE_INVALID'}}),row[0]+':structured-evidence-v1'))
    with pytest.raises(ValueError,match='Saved analysis failed'):p['prepare']()
    assert p['reviewer'].call_count==2


def test_reconciliation_distinguishes_active_pending_and_genuine_editorial_dispositions():
    from clip_review_ui import preview_completion,preview_status_items
    def item(i,**fields):return dict(asset_id='request:short:'+str(i),format='9:16',number=i,
        finished=False,render_status='preview_held',diagnostics={},**fields)
    rows=[item(1),item(2),item(3),item(4)]
    rows[0].update(finished=True,render_status='rendered')
    rows[1]['render_status']='preview_running'
    rows[2]['diagnostics']={'category':'EVIDENCE_UNRESOLVED','reasons':['DUPLICATE_EDITORIAL_VALUE']}
    rows[3]['diagnostics']={'category':'EVIDENCE_UNRESOLVED','reasons':['EDITORIAL_VALUE_NOT_PRESERVED']}
    summary=preview_completion(rows)
    assert summary['status']=='PARTIAL' and summary['unresolved']==1
    assert summary['counts']['RECOVERY_IN_PROGRESS']==1 and summary['counts']['REDUNDANT']==1
    assert summary['counts']['EDITORIALLY_UNSUITABLE']==1
    assert all('hold_category' not in r for r in preview_status_items(rows))


@pytest.mark.parametrize('aspect',['9:16','16:9'])
def test_retained_provider_failure_is_not_misrepresented_as_boundary_or_editorial_failure(aspect):
    from clip_review_ui import preview_status_items
    common=dict(asset_id='request:short:5',format=aspect,number=5,finished=False,render_status='preview_held',diagnostics={})
    timeout=preview_status_items([{**common,'error':'ReadTimeout'}])[0]
    assert timeout['disposition']=='RECOVERABLE_TECHNICAL_FAILURE' and 'provider operation' in timeout['label']
    unknown=preview_status_items([{**common,'error':'HTTPError'}])[0]
    assert unknown['disposition']=='INTERVENTION_REQUIRED' and 'provider response' in unknown['label']
