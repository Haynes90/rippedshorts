"""Normal processing may recover transient analysis failures, never editorial decisions."""
from unittest.mock import Mock
import pytest
import requests
import production_intelligence as pi
import render_recovery as rr
from test_preview_vertical_slice import previews
from test_boundary_specification import passage
from test_production_intelligence import db


def provider_error(status):
    if status is None:return requests.ReadTimeout('test timeout')
    response=requests.Response();response.status_code=status
    return requests.HTTPError('test provider response',response=response)


@pytest.mark.parametrize('status',[None,429,500,502,503,504])
def test_transient_analysis_recovers_same_key_and_retains_failure(db,monkeypatch,status):
    monkeypatch.setattr(pi.time,'sleep',Mock())
    operation=Mock(side_effect=[provider_error(status),{'complete':'retained'}])
    admit=Mock()
    assert pi.cached_analysis('immutable',operation,transient_attempts=3,admission=admit)=={'complete':'retained'}
    assert pi.cached_analysis('immutable',operation,transient_attempts=3,admission=admit)=={'complete':'retained'}
    assert operation.call_count==admit.call_count==2
    with pi.database() as c:
        assert c.execute('SELECT count(*) FROM source_analyses').fetchone()[0]==1
        assert c.execute('SELECT count(*) FROM analysis_failures').fetchone()[0]==1
        assert c.execute("SELECT count(*) FROM intelligence_records WHERE kind='analysis_transient_retry'").fetchone()[0]==1


@pytest.mark.parametrize('error',[provider_error(401),provider_error(403),provider_error(400),ValueError('invalid'),pi.TopicValidationError('invalid references')])
def test_authentication_and_deterministic_failures_never_retry(db,error):
    operation=Mock(side_effect=error)
    with pytest.raises(type(error)):pi.cached_analysis('held',operation,transient_attempts=3)
    with pytest.raises(ValueError):pi.cached_analysis('held',operation,transient_attempts=3)
    assert operation.call_count==1


def test_cumulative_failure_budget_survives_reentry(db,monkeypatch):
    monkeypatch.setattr(pi.time,'sleep',Mock())
    operation=Mock(side_effect=provider_error(None))
    with pytest.raises(requests.ReadTimeout):pi.cached_analysis('bounded',operation,transient_attempts=3)
    for _ in range(2):
        with pytest.raises(ValueError):pi.cached_analysis('bounded',operation,transient_attempts=3)
    assert operation.call_count==3
    with pi.database() as c:assert c.execute('SELECT count(*) FROM analysis_failures').fetchone()[0]==3


def test_budget_pause_does_not_consume_provider_attempt_and_resumes(db,monkeypatch):
    monkeypatch.setattr(pi.time,'sleep',Mock())
    operation=Mock(side_effect=[provider_error(None),{'ok':True}])
    admit=Mock(side_effect=[None,rr.PreviewStopped('discovery_time_budget')])
    with pytest.raises(rr.PreviewStopped):pi.cached_analysis('pause',operation,transient_attempts=3,admission=admit)
    assert operation.call_count==1
    with pi.database() as c:assert c.execute('SELECT status FROM source_analyses').fetchone()[0]=='PENDING'
    assert pi.cached_analysis('pause',operation,transient_attempts=3,admission=Mock())=={'ok':True}
    assert operation.call_count==2


def test_historical_default_does_not_reopen_failed_analysis(db):
    operation=Mock(side_effect=provider_error(None))
    with pytest.raises(requests.ReadTimeout):pi.cached_analysis('historical',operation)
    with pytest.raises(ValueError):pi.cached_analysis('historical',operation)
    assert operation.call_count==1


@pytest.mark.parametrize('mode',['normal','owner_bounded','operator'])
def test_only_normal_owned_processing_opts_in(previews,monkeypatch,mode):
    p=previews;state=p['read']()
    if mode=='owner_bounded':state['analysis_recovery']={'mode':'owner_bounded'};p['write'](state)
    cache=Mock(return_value={'cached':True});monkeypatch.setattr(pi,'cached_analysis',cache)
    authority=Mock();monkeypatch.setattr(rr,'preview_authority',authority)
    token=rr._PREVIEW_LEASE.set({'request_id':'request','automatic_provider_recovery':mode!='operator'})
    try:assert rr.preview_cached_analysis('request','key',lambda:None)=={'cached':True}
    finally:rr._PREVIEW_LEASE.reset(token)
    kwargs=cache.call_args.kwargs
    assert ('transient_attempts' in kwargs)==(mode=='normal')
    if mode=='normal':kwargs['admission']();authority.assert_called_once()


def test_constructor_restart_reuses_completed_assessment(passage,monkeypatch):
    import boundary_specification as boundary
    from test_construction_timing import draft_fixture
    p=passage;draft_fixture(p,monkeypatch)
    render=Mock(side_effect=AssertionError('Construction must not render'))
    monkeypatch.setattr(__import__('clip_completion'),'render_complete_clip',render)
    prepare=boundary.prepare_for_render;calls=[0]
    def interrupted(*args,**kwargs):
        value=prepare(*args,**kwargs);calls[0]+=1
        if calls[0]==1:raise KeyboardInterrupt('worker stopped after cached assessment')
        return value
    monkeypatch.setattr(boundary,'prepare_for_render',interrupted)
    with pytest.raises(KeyboardInterrupt):boundary.construct_preview_candidate('request','short',0,p['source'])
    count=p['reviewer'].call_count
    result=boundary.construct_preview_candidate('request','short',0,p['source'])
    assert result['boundary_specification_id'] and p['reviewer'].call_count==count
    render.assert_not_called()
    assert not p['read']().get('website_clip_reviews') and not p['read']().get('schedule_master')
