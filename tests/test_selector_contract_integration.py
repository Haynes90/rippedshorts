"""Shared boundary integration, durable evidence and checkpoint recovery fixtures."""
import copy,json
from pathlib import Path
from unittest.mock import Mock
import pytest
import selection_specs as specs
import production_intelligence as pi
import render_recovery as rr
import intelligence_workflow as wf
from test_preview_vertical_slice import previews
from test_boundary_specification import passage
from test_discovery_capacity import setup_lane


def test_mixed_highlight_candidates_preserve_siblings_and_precise_holds():
    import telegram_intake as tg
    proposals=specs.CandidateList([{'start':'0','end':'200','score':None},{'start':250,'end':450,'score':{'bad':'private'}},False])
    result=tg._build_contiguous_topic_segments([{'start':0,'end':200,'text':'Complete passage'},{'start':250,'end':450,'text':'Other passage'}],proposals)
    assert len(result)==1 and result[0]['score'] is None
    assert len(result.candidate_errors)==2 and 'private' not in json.dumps(result.candidate_errors)


@pytest.mark.parametrize('lane',['short','highlight'])
@pytest.mark.parametrize('brand',['TCB','TDOG','AGAPE_CHURCH'])
def test_partial_response_renders_valid_sibling_without_claiming_coverage(previews,monkeypatch,lane,brand):
    p=previews;template,key=setup_lane(p,lane,1);state=p['read']();state['show_id']=brand;p['write'](state)
    seen=[];monkeypatch.setattr(rr,'generate_preview',lambda rid,kind,index,source:seen.append(index))
    monkeypatch.setattr(wf,'discovery_scopes',lambda state:[{'id':'scope'}])
    error={'category':'INVALID_NUMERIC_VALUE','field':'score','position':1,'stage':'numeric'}
    discover=Mock(return_value={'segments':[dict(template,candidate_id='valid-sibling',start=300,end=500)],'candidate_errors':[error]})
    monkeypatch.setattr(wf,'replacement_candidates',discover)
    assert rr.preview_lane('request',lane,p['source'])==['verified','verified']
    with pi.database() as db:cp=rr._get(db,'preview-discovery-checkpoint:request:'+lane,'preview_discovery_checkpoint')
    assert cp['coverage']==[] and cp['stop_reason']=='candidate_contract_hold' and cp['candidate_contract_hold']==[error]
    assert seen==[0,1] and not p['read']().get('website_clip_reviews') and not p['read']().get('schedule_requested_at')
    rr.preview_lane('request',lane,p['source']);assert discover.call_count==1 and seen==[0,1]


def test_configuration_failure_cannot_be_valid_empty_result(previews,monkeypatch):
    import telegram_intake as tg
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    network=Mock(side_effect=AssertionError('No network on missing credential'));monkeypatch.setattr(tg.requests,'post',network)
    with pytest.raises(specs.SelectorOperationalError) as error:pi.cached_analysis('config-missing',lambda:tg._topic_break_suggestions([]))
    with pi.database() as db:row=db.execute('SELECT * FROM source_analyses WHERE analysis_id=?',('config-missing',)).fetchone()
    assert row['status']=='FAILED' and json.loads(row['result'])['operational_failure']['category']=='CONFIGURATION_MISSING'
    with pytest.raises(ValueError):pi.cached_analysis('config-missing',network,transient_attempts=3)
    network.assert_not_called()


def test_provider_response_persisted_before_candidate_failure_and_reopen(previews,monkeypatch):
    import telegram_intake as tg
    monkeypatch.setenv('OPENAI_API_KEY','fixture')
    body={'choices':[{'message':{'content':json.dumps({'segments':[{'start':0,'end':200,'score':'not-a-number'}]})}}]}
    response=Mock(status_code=200);response.json.return_value=body
    network=Mock(return_value=response);monkeypatch.setattr(tg.requests,'post',network)
    with pytest.raises(specs.SelectorValidationError):pi.cached_analysis('saved-malformed',lambda:tg._topic_break_suggestions([]))
    with pi.database() as db:
        rows=db.execute("SELECT payload FROM intelligence_records WHERE kind='provider_response'").fetchall()
        failure=json.loads(db.execute('SELECT result FROM source_analyses WHERE analysis_id=?',('saved-malformed',)).fetchone()[0])
    assert any(json.loads(row[0])['analysis_id']=='saved-malformed' for row in rows)
    assert failure['validation_failure']['candidate_errors'][0]['field']=='score'
    with pytest.raises(ValueError):pi.cached_analysis('saved-malformed',network,transient_attempts=3)
    assert network.call_count==1


def seed_legacy(previews,frame_line=2592):
    setup_lane(previews,'highlight',1);state=previews['read']();key='legacy-wrapper'
    cp=dict(binding=rr.preview_source_binding(state),cursor=1,discovery_pass=3,coverage=['a','b','c'],
        outcomes=['verified'],attempted=[],seen=[],stop_reason='discovery_failure',
        reconciliation={'diagnostics':{'analysis_id':key,'error_type':'RuntimeError'}})
    receipt=json.loads((Path(__file__).parent/'fixtures/selector_legacy_wrapper_receipt.json').read_text())
    frames=copy.deepcopy(receipt['retained_failure']['frames']);frames[-1]['line']=frame_line
    failure={'application_failure':{'error_type':'RuntimeError','frames':frames}}
    with pi.database() as db:
        db.execute('INSERT INTO source_analyses VALUES(?,?,?,?,?,?)',(key,'FAILED','old',None,json.dumps(failure),'RuntimeError'))
        rr._put(db,'preview_discovery_checkpoint','preview-discovery-checkpoint:request:highlight',cp)
    return key,cp,state


def test_exact_legacy_wrapper_migrates_once_preserving_history_and_completed_work(previews,monkeypatch):
    key,cp,state=seed_legacy(previews)
    monkeypatch.setattr(wf,'discovery_scopes',lambda state:[{'id':x} for x in 'abc'])
    provider=Mock(return_value={'segments':[]});monkeypatch.setattr(wf,'replacement_candidates',provider)
    render=Mock(side_effect=AssertionError('Completed candidate must not repeat'));monkeypatch.setattr(rr,'generate_preview',render)
    rr.preview_lane('request','highlight',previews['source'])
    assert provider.call_count==1 and provider.call_args.args[-1]==4 and previews['read']()==state
    render.assert_not_called()
    with pi.database() as db:
        audit=rr._get(db,'selector-contract-recovery-v3:'+key,'selector_contract_recovery')
        assert audit['prior_analysis']['error']=='RuntimeError' and audit['prior_checkpoint']==cp
        assert not audit['prior_response_available'] and not rr.selector_contract_recovery(db,'request','highlight',cp)


@pytest.mark.parametrize('guard',['other_exception_location','finalized','owner_bounded','binding_changed'])
def test_legacy_migration_cannot_reopen_unrelated_or_protected_work(previews,guard):
    key,cp,state=seed_legacy(previews,2590 if guard=='other_exception_location' else 2592)
    if guard=='finalized':state['copy_review_completed_at']='owner'
    if guard=='owner_bounded':state['analysis_recovery']={'mode':'owner_bounded'}
    if guard=='binding_changed':cp['binding']='different'
    previews['write'](state)
    with pi.database() as db:assert not rr.selector_contract_recovery(db,'request','highlight',cp,apply=True)

def test_saved_provider_success_replays_after_local_failure_without_new_request(previews,monkeypatch):
    import telegram_intake as tg
    monkeypatch.setenv('OPENAI_API_KEY','fixture')
    body={'choices':[{'message':{'content':json.dumps({'segments':[{'start':0,'end':200,'score':80}]})}}]}
    response=Mock(status_code=200);response.json.return_value=body
    send=Mock(return_value=response);monkeypatch.setattr(tg.requests,'post',send)
    def old():
        tg._topic_break_suggestions([],intelligence_context='Existing frozen context')
        raise TypeError('Simulated downstream implementation defect')
    with pytest.raises(TypeError):pi.cached_analysis('replay-bound',old)
    pi.retry_failed('replay-bound')  # Explicit isolated correction admission, not automatic unchanged retry.
    result=pi.cached_analysis('replay-bound',lambda:tg._topic_break_suggestions([],intelligence_context='Existing frozen context'))
    assert len(result)==1 and result[0]['score']==80 and send.call_count==1
    with pi.database() as db:assert db.execute('SELECT count(*) FROM analysis_failures WHERE analysis_id=?',('replay-bound',)).fetchone()[0]==1


def test_replay_requires_exact_prompt_identity_and_untampered_retention(previews):
    provenance={'model':'existing','prompt_sha256':'same'}
    body={'choices':[{'message':{'content':'{"segments":[]}'}}]}
    with specs.provider_context('bound-analysis'):
        ref=specs.provider_evidence(body,'short_selector',provenance)
        assert json.loads(specs.retained_provider_response('short_selector',provenance).json()['choices'][0]['message']['content'])=={'segments':[]}
        assert specs.retained_provider_response('short_selector',{**provenance,'prompt_sha256':'changed'}) is None
        with pi.database() as db:db.execute('UPDATE intelligence_records SET digest=? WHERE record_id=?',('tampered',ref))
        with pytest.raises(specs.SelectorValidationError):specs.retained_provider_response('short_selector',provenance)
    with specs.provider_context('different-analysis'):
        assert specs.retained_provider_response('short_selector',provenance) is None


def test_malformed_provider_shape_is_not_editorial_learning_or_approval(previews,monkeypatch):
    import telegram_intake as tg
    before=copy.deepcopy(previews['read']());monkeypatch.setenv('OPENAI_API_KEY','fixture')
    response=Mock(status_code=200);response.json.return_value={'choices':[{'message':{'content':json.dumps({'segments':[False,{'start':0,'end':200,'score':90}]})}}]}
    monkeypatch.setattr(tg.requests,'post',Mock(return_value=response))
    result=pi.cached_analysis('mixed-only',lambda:tg._topic_break_suggestions([],intelligence_context='Existing'))
    assert len(result)==1 and len(result.candidate_errors)==1
    assert previews['read']()==before
