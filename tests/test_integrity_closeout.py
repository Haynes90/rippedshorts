"""Shared incident regressions; isolated SQLite, no production/model/media work."""
import copy,json
from unittest.mock import Mock
import pytest
import production_intelligence as pi
from test_editorial_framing_review import review
from test_finished_clip_review import render_fixture,read_state,save_state,post
from test_production_intelligence import db
from test_preview_vertical_slice import previews
from test_boundary_specification import passage


@pytest.mark.parametrize('brand',['TCB','TDOG','AGAPE_CHURCH'])
@pytest.mark.parametrize('aspect',['9:16','16:9'])
def test_machine_render_status_is_not_owner_learning(db,brand,aspect):
    pi.record('feedback','machine',dict(candidate_id='machine',request_id='r',brand_id=brand,format=aspect,decision='rendered',review={'status':'rendered'}))
    assert pi.learning_context({'brand_id':brand},aspect)['examples']==[]


def test_disputed_review_cannot_approve_or_select_or_train(review):
    r=review;state=render_fixture(r);state['preview_first_version']=1
    state['website_clip_reviews']={'existing:short:1':{'choice':'approve','actor':'owner','media_revision':'old','verification_status':'disputed'}}
    save_state(r,state)
    from batch_progress import selected_assets
    assert selected_assets('existing',read_state(r))==[]
    pi.record('feedback','disputed',dict(candidate_id='candidate',request_id='existing',asset_id='existing:short:1',brand_id='TDOG',format='9:16',decision='approved',website_clip_decision=state['website_clip_reviews']['existing:short:1']))
    assert pi.learning_context({'brand_id':'TDOG'},'9:16')['examples']==[]


def test_technical_acceptance_cannot_submit_an_owner_decision(review):
    r=review;render_fixture(r);before=read_state(r)
    response=r['client'].post('/api/ripped-shorts/review/'+r['token']+'/clip/existing:short:1',headers={'X-Ripped-Review-Purpose':'technical_validation'},json={'choice':'approve','version':0,'playback_verified':True})
    assert response.status_code==403 and read_state(r)==before


def test_technical_link_is_server_enforced_read_only_without_client_headers(review):
    r=review;render_fixture(r);before=read_state(r)
    token=r['web'].ensure_review_session('existing',purpose='technical_validation')['token']
    assert token!=r['token']
    response=r['client'].post('/api/ripped-shorts/review/'+token+'/clip/existing:short:1',json={'choice':'approve','version':0,'playback_verified':True})
    assert response.status_code==403 and read_state(r)==before
    assert r['client'].get('/api/ripped-shorts/review/'+token).json()['review_read_only'] is True


def test_unverified_historical_approval_is_pending_in_ui_and_finish_gate(review):
    r=review;render_fixture(r)
    from finished_clip_review import clips
    state=read_state(r);item=clips('existing',state)[0]
    state['website_clip_reviews']={'existing:short:1':{'choice':'approve','version':1,'actor':'owner','media_revision':item['media_revision']}}
    state['clip_review_ui_version']=2;save_state(r,state)
    data=r['client'].get('/api/ripped-shorts/review/'+r['token']).json()
    assert data['preview_review_completed']==0 and data['clips'][0]['approval_current'] is False
    assert r['client'].post('/api/ripped-shorts/review/'+r['token']+'/finish').status_code==409


def test_later_dispute_blocks_old_positive_feedback_without_deleting_it(review):
    r=review;render_fixture(r);post(r,choice='approve',version=0,playback_verified=True)
    from finished_clip_review import reconcile_disputed
    state=read_state(r);asset='existing:short:1';d=state['website_clip_reviews'][asset]
    pi.feedback_snapshot('existing',state)
    assert any(x['sign']==1 for x in pi.learning_context({'brand_id':'TDOG'},'9:16')['examples'])
    with pi.database() as db:before=db.execute("SELECT count(*) FROM intelligence_records WHERE kind='feedback'").fetchone()[0]
    reconcile_disputed('existing',{asset:pi.identity(d)},actor='operator',reason='Owner disputes action')
    assert pi.learning_context({'brand_id':'TDOG'},'9:16')['examples']==[]
    with pi.database() as db:assert db.execute("SELECT count(*) FROM intelligence_records WHERE kind='feedback'").fetchone()[0]==before


def test_owner_link_action_records_its_real_authentication_basis(review):
    r=review;render_fixture(r)
    result=post(r,choice='approve',version=0,playback_verified=True)
    assert result.status_code==200
    d=result.json()['decision']
    assert d['verification_status']=='owner_attested'
    assert d['provenance']['authentication']=='bearer_review_link'
    assert d['provenance']['actor_basis']=='request_recipient_not_independent_identity'
    assert 'session_sha256' in d['provenance'] and r['token'] not in json.dumps(d)


def test_reconciliation_is_version_guarded_append_only_and_nonpublishing(review):
    r=review;render_fixture(r);post(r,choice='approve',version=0,playback_verified=True)
    import finished_clip_review as finished
    old=copy.deepcopy(read_state(r));asset='existing:short:1';decision=old['website_clip_reviews'][asset]
    with pytest.raises(ValueError):finished.reconcile_disputed('existing',{asset:'wrong'},actor='authorized-operator',reason='Owner denies approval')
    assert read_state(r)==old
    receipt=finished.reconcile_disputed('existing',{asset:pi.identity(decision)},actor='authorized-operator',reason='Owner denies approval')
    after=read_state(r);new=after['website_clip_reviews'][asset]
    assert new['choice']=='pending_owner_review' and new['verification_status']=='disputed'
    assert new['prior_versions'][-1]=={k:v for k,v in decision.items() if k!='prior_versions'} and after['copy_drafts']==old['copy_drafts']
    with pi.database() as c:
        audit=json.loads(c.execute('SELECT payload FROM intelligence_records WHERE record_id=?',(new['reconciliation_id'],)).fetchone()[0])
    assert audit['decisions'][asset]==decision
    assert receipt['scheduling_started'] is False and not after.get('schedule_requested_at')
    assert finished.clips('existing',after)[0]['approval_current'] is False


def test_failed_selector_keeps_sanitized_structured_diagnostics(db):
    from selection_specs import SelectorValidationError
    error=SelectorValidationError('highlight_construction',field='score',position=2,value={'bad':'private source text'})
    with pytest.raises(SelectorValidationError):pi.cached_analysis('failed-selector',Mock(side_effect=error))
    with pi.database() as c:row=c.execute('SELECT * FROM source_analyses WHERE analysis_id=?',('failed-selector',)).fetchone()
    payload=json.loads(row['result'])
    assert payload['validation_failure']['stage']=='highlight_construction'
    assert 'private source text' not in row['result']
    again=Mock()
    with pytest.raises(ValueError):pi.cached_analysis('failed-selector',again)
    again.assert_not_called()


def test_invalid_highlight_score_has_a_diagnosable_field_without_source_text():
    import telegram_intake as tg
    from selection_specs import SelectorValidationError
    with pytest.raises(SelectorValidationError) as e:
        tg._build_contiguous_topic_segments([{'start':0,'end':200,'text':'Complete retained speech.'}],[{'start':0,'end':200,'score':{'secret':'private'}}])
    assert e.value.diagnostics['field']=='score' and e.value.diagnostics['position']==0


def test_semantic_request_does_not_serialize_unused_provider_metadata(monkeypatch):
    import clip_completion as speech
    response=Mock();response.json.return_value={'choices':[{'message':{'content':json.dumps({'complete_thought':True})}}]}
    send=Mock(return_value=response);monkeypatch.setattr(speech.requests,'post',send)
    speech.review_thought([{'word':'Complete.','start':1.,'end':2.,'speaker':'A','provider_segment_end':True,'timing_basis':'provider_word_timing','unrelated_metadata':'UNUSED'*10000}],1,2,'9:16')
    prompt=send.call_args.kwargs['json']['messages'][1]['content']
    assert 'UNUSED' not in prompt and 'provider_segment_end' in prompt and 'speaker' in prompt


def test_prompt_usage_preserves_cached_tokens_without_inventing_a_bill():
    p=pi.prompt_evidence('model','prompt','9:16',usage={'prompt_tokens':100,'completion_tokens':20,'total_tokens':120,'prompt_tokens_details':{'cached_tokens':80}})
    assert p['provider_usage']['cached_tokens']==80
    assert 'cost' not in p


def test_compact_semantic_units_preserve_exact_timing_speakers_and_indices(monkeypatch):
    import clip_completion as speech
    words=[{'word':f'word{i}.','start':i/44100,'end':(i+1)/44100,
            'speaker':'A' if i%2 else 'B','provider_segment_end':i%3==0,
            'timing_basis':'provider_word_timing'} for i in range(200)]
    response=Mock();response.json.return_value={'choices':[{'message':{'content':'{}'}}]}
    send=Mock(return_value=response);monkeypatch.setattr(speech.requests,'post',send)
    speech.review_thought(words,0,200/44100,'16:9')
    prompt=send.call_args.kwargs['json']['messages'][1]['content']
    packed=json.loads(prompt[prompt.index('{"aspect_ratio"'):])
    restored=[dict(zip(packed['word_fields'],row)) for row in packed['words']]
    assert restored==[{'i':i,**w} for i,w in enumerate(words)]
    assert len(json.dumps(packed['words']))<len(json.dumps(words))


def test_retained_nineteen_previews_have_only_cross_format_time_overlap():
    from pathlib import Path
    evidence=json.loads((Path(__file__).parent/'fixtures/vcx_final_preview_diversity.json').read_text(encoding='utf-8'))
    clips=evidence['clips']
    assert len(clips)==19 and sum(c['format']=='9:16' for c in clips)==15
    overlaps=[]
    for i,a in enumerate(clips):
        for b in clips[i+1:]:
            if min(a['bounds'][1],b['bounds'][1])>max(a['bounds'][0],b['bounds'][0]):
                assert a['format']!=b['format']
                overlaps.append((a['asset'],b['asset']))
    assert len(overlaps)==6
    assert all(set(c)=={'asset','format','bounds'} for c in clips)
    # Actual transcripts remain local; synthetic semantic fixtures above prove
    # why timestamp-only deduplication cannot exclude repeated lessons.


def test_legacy_review_session_migration_preserves_token_and_request(review):
    r=review
    with r['web']._db() as db:
        row=db.execute('SELECT * FROM copy_review_sessions WHERE token=?',(r['token'],)).fetchone()
    assert row['request_id']=='existing' and row['purpose']=='owner_review'


@pytest.mark.parametrize('distinct,expected',[(False,'DUPLICATE_EDITORIAL_VALUE'),(True,None)])
def test_same_topic_with_distinct_payoff_vs_repeated_lesson(previews,monkeypatch,distinct,expected):
    p=previews;s=p['read']();s['sentence_first_version']=1;p['write'](s)
    import render_recovery as rr,boundary_specification as boundary
    peers=[{'asset_id':'request:short:earlier','start':100,'end':120,'transcript':'Vote for people who support science.','reason':'A complete voting recommendation.'}]
    monkeypatch.setattr(rr,'editorial_peers',lambda *a,**kw:peers)
    original=p['reviewer'].side_effect
    def semantic(*a,**kw):
        result=original(*a,**kw)
        assert kw['context']['qualified_same_format_passages']==peers
        result['diversity']={'distinct':distinct,'duplicate_asset_ids':[] if distinct else ['request:short:earlier'],
            'reason':'Different concrete payoff' if distinct else 'Same voting lesson despite different timestamps'}
        return result
    p['reviewer'].side_effect=semantic
    if expected:
        with pytest.raises(boundary.BoundaryReviewRequired):rr.generate_preview('request','short',0,p['source'])
        with pi.database() as c:
            saved=[json.loads(r['payload']) for r in c.execute("SELECT payload FROM intelligence_records WHERE kind='boundary_assessment'")]
        assert expected in saved[-1]['reasons'] and not p['files'].create.called
    else:
        result=rr.generate_preview('request','short',0,p['source'])
        assert result['media_receipt_id']
        n=p['reviewer'].call_count;assert rr.generate_preview('request','short',0,p['source'])==result
        assert p['reviewer'].call_count==n


def test_diversity_peers_preserve_cross_format_companions(previews,monkeypatch):
    import render_recovery as rr
    state=previews['read']()
    rows=[('short-a','short',{'status':'rendered'},{'start':10,'end':20,'transcript':'A complete point.'}),
          ('highlight-a','highlight',{'status':'rendered'},{'start':0,'end':220,'transcript':'A complete point and its larger context.'})]
    monkeypatch.setattr(rr,'preview_items',lambda *a:rows)
    assert [p['asset_id'] for p in rr.editorial_peers('request',state,'short')]==['short-a']
    assert rr.editorial_peers('request',state,'short','short-a')==[]


def test_complete_map_projection_removes_receipts_not_semantic_context():
    from selection_specs import source_map_context
    mapping={'map_id':'m','episode':{'summary':'Whole-source meaning'},'topics':[{'topic_id':'a','summary':'Topic','related_topic_ids':['b'],'candidate_ids':['old']},{'topic_id':'b','summary':'Returning topic'}],
        'episode_moments':[{'first_segment':3,'last_segment':5}],'stage_evidence':[{'large_raw_response':'unused'*10000}],'provenance':{'billing':'operational'}}
    before=copy.deepcopy(mapping);result=source_map_context(mapping)
    assert mapping==before and result['episode']==mapping['episode'] and len(result['topics'])==2
    assert result['topics'][0]['related_topic_ids']==['b'] and result['episode_moments']==mapping['episode_moments']
    assert len(json.dumps(result))<len(json.dumps(mapping)) and 'stage_evidence' not in result
