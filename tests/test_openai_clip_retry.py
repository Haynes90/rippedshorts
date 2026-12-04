"""Behavioral protection for configured timeouts and bounded transient retries."""
import json
from unittest.mock import Mock
import pytest
import requests
from test_preview_vertical_slice import previews
from test_boundary_specification import passage


def configured(monkeypatch):
    import main
    monkeypatch.setattr(main,'OPENAI_API_KEY','fixture')
    monkeypatch.setattr(main,'OPENAI_CLIP_ATTEMPTS',3)
    monkeypatch.setattr(main.time,'sleep',Mock())
    response=Mock(status_code=200);response.json.return_value={'choices':[{'message':{'content':json.dumps({'segments':[{'start':0,'end':20,'score':80}]})}}]}
    return main,response


def test_full_transcript_selection_has_long_configurable_timeout(previews,monkeypatch):
    main,response=configured(monkeypatch);send=Mock(return_value=response);monkeypatch.setattr(main.requests,'post',send)
    result=main.call_openai_for_clips([{'start':0,'end':20,'duration':20,'text':'Complete thought.'}],None)
    assert result['segments'][0]['start']==0
    assert send.call_args.kwargs['timeout']==(15,main.OPENAI_CLIP_TIMEOUT_SECONDS)
    assert main.OPENAI_CLIP_TIMEOUT_SECONDS>=180
    assert 'Complete thought.' in send.call_args.kwargs['json']['messages'][1]['content']


@pytest.mark.parametrize('failure',[408,409,429,500,503,requests.ReadTimeout,requests.ConnectTimeout,requests.ConnectionError,requests.Timeout])
def test_full_transcript_selection_retries_transient_failures(previews,monkeypatch,failure):
    main,response=configured(monkeypatch)
    first=Mock(status_code=failure) if isinstance(failure,int) else failure('private provider body')
    send=Mock(side_effect=[first,response]);monkeypatch.setattr(main.requests,'post',send)
    assert len(main.call_openai_for_clips([{'start':0,'duration':20,'text':'Complete.'}],None)['segments'])==1
    assert send.call_count==2 and main.time.sleep.call_count==1


def test_authentication_stops_without_body_disclosure_or_retry(previews,monkeypatch):
    import selection_specs
    main,_=configured(monkeypatch);send=Mock(return_value=Mock(status_code=401,text='private credential'))
    monkeypatch.setattr(main.requests,'post',send)
    with pytest.raises(selection_specs.SelectorOperationalError) as caught:main.call_openai_for_clips([],None)
    assert caught.value.operational_failure['category']=='AUTHENTICATION_FAILED'
    assert 'private credential' not in str(caught.value) and send.call_count==1


@pytest.mark.parametrize('failure',[408,409,429,500,requests.ReadTimeout])
def test_leased_provider_uses_one_cumulative_budget_not_nested_retries(previews,monkeypatch,failure):
    import render_recovery as rr,production_intelligence as pi
    main,response=configured(monkeypatch)
    first=lambda:Mock(status_code=failure) if isinstance(failure,int) else failure('private')
    send=Mock(side_effect=[first(),first(),response])
    monkeypatch.setattr(main.requests,'post',send)
    token=rr._PREVIEW_LEASE.set({'automatic_provider_recovery':True})
    try:
        result=pi.cached_analysis('cumulative-budget',lambda:main.call_openai_for_clips([],None),transient_attempts=3)
    finally:rr._PREVIEW_LEASE.reset(token)
    assert len(result['segments'])==1 and send.call_count==3
    with pi.database() as db:
        assert db.execute('SELECT count(*) FROM analysis_failures WHERE analysis_id=?',('cumulative-budget',)).fetchone()[0]==2
