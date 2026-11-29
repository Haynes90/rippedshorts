"""Durable, bounded discovery without repeating media or provider work."""
from unittest.mock import Mock
import pytest
import render_recovery as recovery
import intelligence_workflow as workflow
from test_preview_vertical_slice import previews
from test_boundary_specification import passage
from test_discovery_capacity import setup_lane
from test_intelligence_orchestration import integrated


def test_budget_restart_resumes_next_scope_without_reassessing_saved_candidates(previews,monkeypatch):
    p=previews;template,key=setup_lane(p,'short',1)
    renders=[];calls=[];clock=[0]
    monkeypatch.setattr(__import__('time'),'monotonic',lambda:clock[0])
    monkeypatch.setenv('RIPPED_DISCOVERY_PASS_SECONDS','60')
    monkeypatch.setattr(recovery,'generate_preview',lambda *args:renders.append(args[2]))
    monkeypatch.setattr(workflow,'discovery_scopes',lambda state:[{'id':'a'},{'id':'b'}])
    def discover(state,segments,source,lane,attempted,n):
        calls.append(n);clock[0]+=61
        return {'segments':[]}
    monkeypatch.setattr(workflow,'replacement_candidates',discover)
    recovery.preview_lane('request','short',p['source'])
    recovery.preview_lane('request','short',p['source'])
    assert calls==[1,2] and renders==[0]
    with recovery.evidence.database() as db:
        status=recovery._get(db,'preview-discovery-status:request:short','preview_discovery_status')
    assert status['covered_scopes']==['a','b'] and status['discovery_calls']==2
    assert status['stop_reason']=='discovery_time_budget'


def test_terminal_stop_does_not_repeat_global_model_call(previews,monkeypatch):
    p=previews;setup_lane(p,'short',1)
    monkeypatch.setattr(recovery,'generate_preview',Mock())
    monkeypatch.setattr(workflow,'discovery_scopes',lambda state:[])
    discover=Mock(return_value={'segments':[]})
    monkeypatch.setattr(workflow,'replacement_candidates',discover)
    recovery.preview_lane('request','short',p['source'])
    recovery.preview_lane('request','short',p['source'])
    assert discover.call_count==1


def test_focused_context_uses_original_timed_segments_with_surrounding_context():
    timeline=[{'start':i*10,'duration':10,'text':str(i),'speaker':'owner','words':[{'word':str(i),'start':i*10,'end':i*10+1}]} for i in range(100)]
    scope={'kind':'coverage-batch','members':[{'id':'a','start':400,'end':430}]}
    selected,proof=workflow.discovery_context(timeline,scope)
    assert len(selected)<len(timeline)
    assert timeline[40] in selected and timeline[42] in selected
    assert selected[0]['start']<400 and selected[-1]['start']>=430
    assert all(segment in timeline for segment in selected)
    assert proof['source_segment_indices']==list(range(proof['source_segment_indices'][0],proof['source_segment_indices'][-1]+1))
    assert workflow.discovery_context(timeline,{'kind':'cross-topic'})[0]==timeline


def test_focus_without_verified_boundaries_preserves_full_source():
    timeline=[{'start':0,'duration':10,'text':'Actual speech'}]
    assert workflow.discovery_context(timeline,{'kind':'coverage-batch','members':[{'id':'unknown'}]})[0]==timeline


@pytest.mark.parametrize('category,expected',[
    ('SEMANTIC_EVIDENCE_REFERENCE_INVALID',2),('EDITORIAL_EVIDENCE_MISSING',2),
    ('EDITORIAL_VALUE_NOT_PRESERVED',1),('NO_EVIDENCE_SUPPORTED_PROGRESS',1)])
def test_only_explicit_technical_holds_allow_one_corrected_proposal(previews,monkeypatch,category,expected):
    p=previews;template,key=setup_lane(p,'short',1)
    seen=[]
    def render(*args):
        seen.append(args[2])
        exc=recovery.RenderReviewRequired('Retained evidence hold');exc.diagnostics={'category':category}
        raise exc
    monkeypatch.setattr(recovery,'generate_preview',render)
    monkeypatch.setattr(workflow,'discovery_scopes',lambda state:[{'id':'a'},{'id':'b'}])
    monkeypatch.setattr(workflow,'replacement_candidates',lambda s,t,v,l,a,n:
        {'segments':[dict(template,candidate_id='corrected-'+str(n))]})
    recovery.preview_lane('request','short',p['source'])
    assert len(seen)==expected and len(p['read']()[key]['segments'])==expected


def test_changed_source_checkpoint_cannot_silently_resume(previews,monkeypatch):
    p=previews;setup_lane(p,'short',1)
    monkeypatch.setattr(recovery,'generate_preview',Mock())
    monkeypatch.setattr(workflow,'discovery_scopes',lambda state:[])
    monkeypatch.setattr(workflow,'replacement_candidates',Mock(return_value={'segments':[]}))
    recovery.preview_lane('request','short',p['source'])
    state=p['read']();state['source_validation']['source_sha256']='changed';p['write'](state)
    with pytest.raises(recovery.RenderReviewRequired,match='checkpoint requires reconciliation'):
        recovery.preview_lane('request','short',p['source'])


def test_watchdog_uses_existing_executor_only_for_new_unfinished_checkpoints(previews,monkeypatch):
    p=previews;state=p['read']();state['video_path']=str(p['source'])
    submit=Mock();monkeypatch.setattr(p['tg'].RENDER_EXECUTOR,'submit',submit)
    assert recovery.resume_preview_discovery('request',state)==0
    recovery.evidence.record('preview_discovery_checkpoint','preview-discovery-checkpoint:request:short',
        {'stop_reason':'discovery_time_budget'})
    assert recovery.resume_preview_discovery('request',state)==1
    submit.assert_called_once_with(recovery.preview_lane,'request','short',p['source'])
    state['analysis_recovery']={'mode':'owner_bounded'}
    assert recovery.resume_preview_discovery('request',state)==0
    state.pop('analysis_recovery');state['schedule_requested_at']='owner finalized'
    assert recovery.resume_preview_discovery('request',state)==0
    assert submit.call_count==1


def test_invalid_semantic_response_is_retained_without_becoming_verified(previews):
    import boundary_specification as boundary
    p=previews;before=p['read']()
    original=p['reviewer'].side_effect
    def invalid(*args,**kwargs):
        return {**original(*args,**kwargs),'setup_units':['not-a-transcript-index']}
    p['reviewer'].side_effect=invalid
    with pytest.raises(boundary.BoundaryReviewRequired,match='SEMANTIC_EVIDENCE_REFERENCE_INVALID'):
        recovery.generate_preview('request','short',0,p['source'])
    with recovery.evidence.database() as db:
        import json
        retained=[json.loads(r['payload']) for r in db.execute("SELECT payload FROM intelligence_records WHERE kind='boundary_semantic_response'")]
        assert db.execute("SELECT count(*) FROM intelligence_records WHERE kind='boundary_specification'").fetchone()[0]==0
    assert retained[0]['response']['setup_units']==['not-a-transcript-index']
    assert p['read']()==before and not p['calls'] and not p['files'].create.called


def test_completed_pass_freezes_learning_and_reuses_cached_provider_result(integrated,monkeypatch):
    import production_intelligence as pi
    main,tg,state,timeline=integrated
    mapping=workflow.prepare(state,timeline)
    state.update(source_intelligence={'map_id':mapping['map_id']},discovery_operation_id='request')
    monkeypatch.setattr(tg,'_configured_short_framework_prompt',lambda:'Approved rubric')
    provider=Mock(return_value={'segments':[{'start':0,'end':30,'score':80}]})
    monkeypatch.setattr(main,'call_openai_for_clips',provider)
    first=workflow.replacement_candidates(state,timeline,'retained','short',[],5)
    pi.record('feedback','new-owner-feedback',{'candidate_id':'other','brand_id':'TCB','show_id':'TCB',
        'format':'9:16','decision':'approved','category':'education'})
    assert workflow.replacement_candidates(state,timeline,'retained','short',[],5)==first
    provider.assert_called_once()
    monkeypatch.setattr(tg,'_configured_short_framework_prompt',lambda:'Changed approved rubric')
    with pytest.raises(ValueError,match='configuration changed'):
        workflow.replacement_candidates(state,timeline,'retained','short',[],5)


def test_token_evidence_records_only_provider_reported_numeric_counts():
    proof=recovery.evidence.prompt_evidence('model','prompt','9:16',
        usage={'prompt_tokens':123,'completion_tokens':45,'total_tokens':168,'secret':'never retained'},
        elapsed_seconds=12.3456,attempt=2)
    assert proof['provider_usage']=={'prompt_tokens':123,'completion_tokens':45,'total_tokens':168}
    assert proof['elapsed_seconds']==12.346 and proof['provider_attempt']==2


def test_existing_lane_lease_prevents_a_second_worker(previews,monkeypatch):
    from durable_jobs import claim,finish
    import audio_master_handoff as storage
    p=previews;setup_lane(p,'short',1)
    generate=Mock();monkeypatch.setattr(recovery,'generate_preview',generate)
    assert claim(storage.DB_PATH,'request','preview-discovery:short')
    try:
        assert recovery.preview_lane('request','short',p['source'])==[]
        generate.assert_not_called()
    finally:finish(storage.DB_PATH,'request','preview-discovery:short')


def test_checkpoint_detects_changed_assessed_media_without_touching_owner_state(previews,monkeypatch):
    p=previews;setup_lane(p,'short',1)
    monkeypatch.setattr(recovery,'generate_preview',Mock())
    monkeypatch.setattr(workflow,'discovery_scopes',lambda state:[])
    monkeypatch.setattr(workflow,'replacement_candidates',Mock(return_value={'segments':[]}))
    recovery.preview_lane('request','short',p['source'])
    state=p['read']();state['result']['segments'][0]['end']+=1;p['write'](state)
    with pytest.raises(recovery.RenderReviewRequired,match='Assessed candidate media changed'):
        recovery.preview_lane('request','short',p['source'])
    assert p['read']()==state
