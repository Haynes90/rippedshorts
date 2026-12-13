"""Null-score production shape and read-only, capability-scoped diagnostics."""
import copy
import json
import sqlite3
from unittest.mock import Mock
import pytest
from fastapi.testclient import TestClient
from source_ingestion import select_non_overlapping
from test_preview_vertical_slice import previews
from test_boundary_specification import passage
from test_discovery_capacity import setup_lane


@pytest.mark.parametrize('brand',['TCB','TDOG','AGAPE_CHURCH'])
@pytest.mark.parametrize('aspect',['9:16','16:9'])
def test_optional_scores_retain_identity_missingness_and_stable_ranking(brand,aspect):
    # Actual retained response score structure: missing, missing, 92.
    candidates=[dict(candidate_id=str(i),start=i*250,end=i*250+200,score=s,
                     brand_id=brand,aspect_ratio=aspect) for i,s in enumerate([None,None,92])]
    original=copy.deepcopy(candidates)
    result=select_non_overlapping(candidates)
    # Existing contract returns selected clips in source chronology.
    assert [c['candidate_id'] for c in result]==['0','1','2']
    assert result[0]['score'] is None and result[1]['score'] is None
    assert select_non_overlapping(copy.deepcopy(candidates),limit=1)[0]['candidate_id']=='2'
    assert all(c['brand_id']==brand and c['aspect_ratio']==aspect for c in result)
    assert [(c['start'],c['end']) for c in candidates]==[(c['start'],c['end']) for c in original]


def test_missing_scores_do_not_weaken_overlap_or_invalid_value_checks():
    assert len(select_non_overlapping([dict(start=0,end=200,score=None),dict(start=10,end=210,score=90)]))==1
    with pytest.raises(ValueError):select_non_overlapping([dict(start=0,end=200,score='invalid')])


def test_highlight_missing_score_provenance_is_not_fabricated():
    import telegram_intake as tg
    clips=tg._build_contiguous_topic_segments([dict(start=0,end=200,text='Complete discussion')],
        [dict(start=0,end=200,score=None)])
    assert clips[0]['score'] is None and clips[0]['ai_score_available'] is False
    assert select_non_overlapping(clips)==clips


def test_evidenced_failure_resumes_only_affected_checkpoint_once(previews,monkeypatch):
    import render_recovery as rr,intelligence_workflow as wf
    p=previews;setup_lane(p,'highlight',1);state=p['read']()
    key='saved-selector';checkpoint=dict(binding=rr.preview_source_binding(state),cursor=1,
        discovery_pass=3,coverage=['a','b','c'],outcomes=['verified'],attempted=[],seen=[],
        stop_reason='discovery_failure',reconciliation={'diagnostics':{'error_type':'TypeError','analysis_id':key}})
    with rr.evidence.database() as db:
        db.execute('INSERT INTO source_analyses VALUES(?,?,?,?,?,?)',(key,'FAILED','prior',None,None,'TypeError'))
        rr._put(db,'selector_response',key+':response',dict(request_id='request',lane='highlight',pass_number=4,scope_id='full-source',suggestions=[dict(start=0,end=200)]))
        rr._put(db,'preview_discovery_checkpoint','preview-discovery-checkpoint:request:highlight',checkpoint)
        assert rr.selector_score_recovery(db,'request','highlight',checkpoint)
        assert not rr.selector_score_recovery(db,'other','highlight',checkpoint)
    monkeypatch.setattr(wf,'discovery_scopes',lambda s:[{'id':x} for x in 'abc'])
    discover=Mock(return_value={'segments':[]});monkeypatch.setattr(wf,'replacement_candidates',discover)
    render=Mock(side_effect=AssertionError('Existing assessed media must not render again'));monkeypatch.setattr(rr,'generate_preview',render)
    rr.preview_lane('request','highlight',p['source'])
    assert discover.call_count==1 and discover.call_args.args[-1]==4
    assert p['read']()==state;render.assert_not_called()
    with rr.evidence.database() as db:
        audit=rr._get(db,'selector-score-recovery:'+key,'selector_score_recovery')
        assert audit['prior_analysis']['error']=='TypeError'
        assert audit['prior_checkpoint']['coverage']==['a','b','c']
        assert not rr.selector_score_recovery(db,'request','highlight',checkpoint)


def test_operational_details_require_both_existing_secrets_and_are_read_only(previews,monkeypatch):
    import audio_master_handoff as storage
    client=TestClient(previews['app']);monkeypatch.setenv('SCHEDULE_MASTER_SHARED_SECRET','status-fixture')
    monkeypatch.setenv('RIPPED_SHORTS_SHARED_SECRET','operator-fixture')
    monkeypatch.setenv('RIPPED_SHORTS_PUBLIC_URL','https://fixture.invalid')
    endpoint='/api/ripped-shorts/test-runs/request';headers={'x-schedule-master-secret':'status-fixture'}
    assert 'operations' not in client.get(endpoint,headers=headers).json()
    assert client.get(endpoint+'?include_operations=true',headers=headers).status_code==401
    headers['x-ripped-shorts-secret']='operator-fixture'
    # Settle fixture writes in WAL before comparing the main file. A read-only
    # connection can otherwise coincide with a prior connection's checkpoint.
    with sqlite3.connect(storage.DB_PATH) as db:db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    before=storage.DB_PATH.read_bytes()
    result=client.get(endpoint+'?include_operations=true',headers=headers)
    assert result.status_code==200,result.text
    ops=result.json()['operations'];assert ops['review_url'].startswith('https://fixture.invalid/review/')
    assert 'transcript' not in json.dumps(ops) and 'social_caption' not in json.dumps(ops)
    assert storage.DB_PATH.read_bytes()==before
    assert 'operations' not in client.get('/api/ripped-shorts/review/'+previews['token']+'/test-status').json()


def test_application_failure_retains_safe_location_without_message_or_locals(previews):
    import production_intelligence as pi
    def failure():raise TypeError('secret raw transcript never retain')
    with pytest.raises(TypeError):pi.cached_analysis('sanitized-test',failure)
    with pi.database() as db:
        saved=json.loads(db.execute('SELECT result FROM source_analyses WHERE analysis_id=?',('sanitized-test',)).fetchone()[0])
    assert saved['application_failure']['error_type']=='TypeError'
    assert saved['application_failure']['frames'][-1]['function']=='failure'
    assert 'secret raw transcript' not in json.dumps(saved)


def test_completed_highlight_response_replays_locally_after_score_failure(previews,monkeypatch):
    import intelligence_workflow as wf,production_intelligence as pi,telegram_intake as tg
    import selection_specs,source_ingestion
    mapping=dict(map_id='map',source={'brand_id':'TDOG','show_id':'TDOG'},topics=[],transcript_revision='retained')
    monkeypatch.setattr(wf,'saved_mapping',lambda state:mapping)
    monkeypatch.setattr(wf,'discovery_scopes',lambda state:[])
    monkeypatch.setattr(pi,'learning_context',lambda *a:{'examples':[],'confidence':0})
    monkeypatch.setattr(selection_specs,'highlight_framework',lambda:'Existing approved framework')
    monkeypatch.setattr(tg,'_brand_short_prompt',lambda *a:'Existing TDOG context')
    monkeypatch.setattr(__import__('render_recovery'),'editorial_peers',lambda *a:[])
    provider=Mock(return_value=[dict(start=0,end=200,score=None),dict(start=250,end=450,score=92)])
    monkeypatch.setattr(tg,'_topic_break_suggestions',provider)
    original=source_ingestion.select_non_overlapping
    monkeypatch.setattr(source_ingestion,'select_non_overlapping',Mock(side_effect=TypeError('legacy float(None)')))
    state={'show_id':'TDOG','discovery_operation_id':'request'}
    segments=[dict(start=0,end=200,text='First complete passage'),dict(start=250,end=450,text='Second complete passage')]
    with pytest.raises(TypeError) as caught:wf.replacement_candidates(state,segments,previews['source'],'highlight',[],1)
    key=caught.value.analysis_id;pi.retry_failed(key)
    monkeypatch.setattr(source_ingestion,'select_non_overlapping',original)
    result=wf.replacement_candidates(state,segments,previews['source'],'highlight',[],1)
    assert len(result['segments'])==2 and provider.call_count==1
    assert result['segments'][0]['original_ai_score']==92
