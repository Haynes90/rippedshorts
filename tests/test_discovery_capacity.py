"""Output capacity is independent of assessed candidates; no live providers/media."""
from unittest.mock import Mock
import pytest
import render_recovery as recovery
import intelligence_workflow as workflow
from test_preview_vertical_slice import previews
from test_boundary_specification import passage


def setup_lane(p, lane, count):
    state=p['read'](); key,_=recovery.LANES[lane]
    template=state[key]['segments'][0]
    state[key]['segments']=[{**template,'candidate_id':f'old-{i}','candidate_number':i+1,
        'start':i*250,'end':i*250+200} for i in range(count)]
    state['sentence_first_version']=1;p['write'](state)
    return template,key


@pytest.mark.parametrize('lane',['short','highlight'])
def test_failed_candidates_do_not_consume_output_capacity(previews,monkeypatch,lane):
    p=previews;template,key=setup_lane(p,lane,25);seen=[]
    def render(rid,kind,index,source):
        seen.append(index)
        if index<5:raise recovery.RenderReviewRequired('held evidence')
    monkeypatch.setattr(recovery,'generate_preview',render)
    discover=Mock(side_effect=AssertionError('Twenty successes already fill capacity'))
    monkeypatch.setattr(workflow,'replacement_candidates',discover)
    outcomes=recovery.preview_lane('request',lane,p['source'])
    assert outcomes.count('verified')==20 and outcomes.count('held')==5
    assert seen==list(range(25)) and len(p['read']()[key]['segments'])==25
    discover.assert_not_called()


def test_success_only_pool_still_discovers_beyond_two_passes(previews,monkeypatch):
    p=previews;template,key=setup_lane(p,'short',1);seen=[]
    monkeypatch.setattr(recovery,'generate_preview',lambda rid,lane,index,source:seen.append(index))
    monkeypatch.setattr(workflow,'discovery_scopes',lambda state:[{'id':str(i)} for i in range(4)])
    calls=[]
    def discover(state,segments,source,lane,attempted,n):
        calls.append(n)
        return {'segments':[{**template,'candidate_id':f'new-{n}',
            'start':n*300,'end':n*300+100}]} if n<=4 else {'segments':[]}
    monkeypatch.setattr(workflow,'replacement_candidates',discover)
    outcomes=recovery.preview_lane('request','short',p['source'])
    assert calls==[1,2,3,4,5] and outcomes==['verified']*5
    assert seen==list(range(5)) and len(p['read']()[key]['segments'])==5


def test_empty_topic_does_not_skip_later_topics_or_global_search(previews,monkeypatch):
    p=previews;template,key=setup_lane(p,'short',1)
    monkeypatch.setattr(recovery,'generate_preview',lambda *args:None)
    monkeypatch.setattr(workflow,'discovery_scopes',lambda state:[{'id':'topic-a'},{'id':'topic-b'}])
    calls=[]
    def discover(state,segments,source,lane,attempted,n):
        calls.append(n)
        return {'segments':[dict(template,candidate_id='later-topic',start=400,end=450)]} if n==2 else {'segments':[]}
    monkeypatch.setattr(workflow,'replacement_candidates',discover)
    assert recovery.preview_lane('request','short',p['source'])==['verified','verified']
    assert calls==[1,2,3]


def test_candidate_budget_is_explicit_resource_stop_not_content_exhaustion(previews,monkeypatch):
    p=previews;setup_lane(p,'short',3)
    monkeypatch.setenv('RIPPED_DISCOVERY_MAX_ATTEMPTS','2')
    monkeypatch.setattr(recovery,'generate_preview',Mock(side_effect=recovery.RenderReviewRequired('held')))
    assert recovery.preview_lane('request','short',p['source'])==['held','held']
    with recovery.evidence.database() as db:
        row=db.execute("SELECT payload FROM intelligence_records WHERE kind='preview_discovery_status'").fetchone()
    import json
    status=json.loads(row['payload'])
    assert status['stop_reason']=='candidate_budget' and not status['content_exhausted']


def test_all_topics_are_considered_independently_of_highlight_eligibility(monkeypatch):
    mapping={'map_id':'map','topics':[{'topic_id':'a','start':0,'end':30,'short_potential':True,'highlight_potential':False},
        {'topic_id':'b','start':30,'end':80,'short_potential':False,'highlight_potential':True}],
        'episode_moments':[{'first_segment':3,'last_segment':4,'title':'Cross-topic'}]}
    monkeypatch.setattr(workflow,'saved_mapping',lambda state:mapping)
    scopes=workflow.discovery_scopes({})
    members=[m for scope in scopes for m in scope['members']]
    assert [s['id'] for s in members[:2]]==['a','b']
    assert any(s['kind']=='moment' for s in members)


def test_existing_render_after_candidate_twenty_can_be_created_and_reused(previews):
    p=previews;state=p['read']();template=state['result']['segments'][0]
    state['result']['segments']=[dict(template,candidate_id=f'c-{i}',candidate_number=i+1) for i in range(21)]
    p['write'](state)
    first=recovery.generate_preview('request','short',20,p['source'])
    assert recovery.generate_preview('request','short',20,p['source'])==first
    assert len(p['calls'])==1 and p['files'].create.call_count==1


def test_finalized_batch_prevents_new_discovery(previews,monkeypatch):
    p=previews;setup_lane(p,'short',1);state=p['read']()
    state['copy_review_completed_at']='owner-finalized'
    p['write'](state)
    monkeypatch.setattr(recovery,'generate_preview',lambda *args:None)
    discover=Mock(side_effect=AssertionError('Owner pool must remain frozen'))
    monkeypatch.setattr(workflow,'replacement_candidates',discover)
    recovery.preview_lane('request','short',p['source'])
    assert p['read']()==state and not discover.called


def test_append_preserves_existing_owner_decisions_copy_and_media(previews,monkeypatch):
    p=previews;template,key=setup_lane(p,'short',1)
    state=p['read']();state[key]['segments'][0].update(start=10.,end=16.,duration=6.);p['write'](state)
    recovery.generate_preview('request','short',0,p['source'])
    state=p['read']();state['website_clip_reviews']={'request:short:1':{'choice':'approve','version':1,'media_revision':'saved'}}
    state['copy_drafts']=[{'asset_id':'request:short:1','social_caption':'Exact owner text ÃƒÂ°Ã…Â¸Ã…â€™Ã‚Â¿\n#Plants'}]
    p['write'](state);before=p['read']();media=recovery.preview_items('request',before)[0]
    original_generate=recovery.generate_preview
    monkeypatch.setattr(recovery,'generate_preview',lambda rid,lane,index,source:original_generate(rid,lane,index,source) if index==0 else None)
    monkeypatch.setattr(workflow,'discovery_scopes',lambda state:[])
    monkeypatch.setattr(workflow,'replacement_candidates',lambda s,segments,source,lane,attempted,n:
        {'segments':[dict(template,candidate_id='additional',start=100,end=150)]} if n==1 else {'segments':[]})
    recovery.preview_lane('request','short',p['source'])
    after=p['read']()
    assert after['website_clip_reviews']==before['website_clip_reviews']
    assert after['copy_drafts']==before['copy_drafts'] and after['creator_approval']==before['creator_approval']
    assert after[key]['segments'][0]==before[key]['segments'][0]
    assert recovery.preview_items('request',after)[0]==media
    assert len(after[key]['segments'])==2 and len(p['calls'])==1 and p['files'].create.call_count==1
    # Cached suggestions and saved exports survive another lane invocation.
    recovery.preview_lane('request','short',p['source'])
    assert p['read']()==after and p['files'].create.call_count==1


def test_final_constructed_overlap_is_held_before_second_render(previews):
    p=previews;state=p['read']();template=state['result']['segments'][0]
    state['result']['segments']=[dict(template,candidate_id=f'c-{i}',candidate_number=i+1) for i in range(2)]
    p['write'](state)
    first=recovery.generate_preview('request','short',0,p['source'])
    with pytest.raises(recovery.RenderReviewRequired,match='overlaps existing qualified media'):
        recovery.generate_preview('request','short',1,p['source'])
    assert recovery.generate_preview('request','short',0,p['source'])==first
    assert len(p['calls'])==1 and p['files'].create.call_count==1


def test_large_saved_map_batches_context_without_dropping_topics(monkeypatch):
    topics=[{'topic_id':str(i),'title':f'Topic {i}','start':i*10,'end':i*10+10} for i in range(101)]
    monkeypatch.setattr(workflow,'saved_mapping',lambda state:{'topics':topics})
    scopes=workflow.discovery_scopes({})
    assert len(scopes)==6
    assert [m['id'] for scope in scopes for m in scope['members']]==[str(i) for i in range(101)]
