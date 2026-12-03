"""Read existing versioned recovery evidence without replacing historical holds."""
import copy,json
import pytest
from test_preview_vertical_slice import previews
from test_boundary_specification import passage
import render_recovery as rr


def audited(p,lane='short',brand='TCB',pause=False):
    s=p['read']();s['show_id']=brand;p['write'](s)
    key,_=rr.LANES[lane];candidate=s[key]['segments'][0]
    asset=rr.asset_id('request',lane,candidate,0);ticket=rr.preview_ticket('request',s,asset)
    auth='audited-existing-operation';namespace='candidate-construction:'+auth+':'+asset
    with rr.evidence.database() as db:
        rr._put(db,'preview_hold','preview:'+asset+':'+ticket['revision']+':hold',
            dict(ticket=ticket,category='BoundaryReviewRequired',diagnostics={'category':'NO_EVIDENCE_SUPPORTED_PROGRESS'}))
        rr._put(db,'operator_continuation_intent',auth+':'+lane,dict(request_id='request',targets=[dict(asset_id=asset,
            candidate_id=ticket['candidate_id'],expected_revision=ticket['revision'])]))
        if pause:
            rr._put(db,'candidate_construction_checkpoint',namespace+':resume',
                dict(binding=rr.digest([candidate,s.get('source_validation'),s.get('topic_source_segments')]),step=1))
        else:
            rr._put(db,'boundary_assessment','linked-assessment',dict(status='HELD',reasons=['DUPLICATE_EDITORIAL_VALUE'],
                binding=dict(request_id='request',asset_id=asset,candidate_id=ticket['candidate_id'],
                    source_sha256=s['source_validation']['source_sha256'],transcript_revision=rr.digest(s['topic_source_segments']))))
            rr._put(db,'candidate_construction_result',namespace+':result',dict(status='HELD',
                diagnostics=dict(category='EVIDENCE_UNRESOLVED',assessment_id='linked-assessment',reasons=['DUPLICATE_EDITORIAL_VALUE'])))
            rr._put(db,'operator_candidate_hold',auth+':'+asset+':hold',dict(asset_id=asset,status='held',error_type='BoundaryReviewRequired',
                diagnostics=dict(category='EVIDENCE_UNRESOLVED',assessment_id='linked-assessment',reasons=['DUPLICATE_EDITORIAL_VALUE'])))
    return asset


@pytest.mark.parametrize('lane',['short','highlight'])
@pytest.mark.parametrize('brand',['TCB','TDOG'])
def test_current_audited_hold_replaces_only_projection_not_history(previews,lane,brand):
    p=previews;asset=audited(p,lane,brand);state=copy.deepcopy(p['read']())
    with rr.evidence.database() as db:before=[tuple(r) for r in db.execute('SELECT * FROM intelligence_records ORDER BY record_id')]
    import finished_clip_review as finished,clip_review_ui as ui
    statuses=ui.preview_status_items(finished.clips('request',state))
    item=next(i for i in statuses if i['asset_id']==asset)
    assert item['disposition']=='REDUNDANT' and not item['finished']
    with rr.evidence.database() as db:assert before==[tuple(r) for r in db.execute('SELECT * FROM intelligence_records ORDER BY record_id')]
    assert p['read']()==state and p['calls']==[]


@pytest.mark.parametrize('change',['candidate','source','transcript','assessment'])
def test_stale_or_unbound_recovery_evidence_cannot_change_current_disposition(previews,change):
    p=previews;asset=audited(p);state=p['read']()
    if change=='candidate':state['result']['segments'][0]['candidate_id']='different'
    elif change=='source':state['source_validation']['source_sha256']='different'
    elif change=='transcript':state['topic_source_segments'][0]['text']='Changed transcript'
    else:
        with rr.evidence.database() as db:db.execute("DELETE FROM intelligence_records WHERE record_id='linked-assessment'")
    p['write'](state)
    current=next(r for a,lane,r,c in rr.preview_items('request',state) if a==asset)
    assert current.get('render_diagnostics',{}).get('category')!='EVIDENCE_UNRESOLVED'
    assert not p['calls']


def test_safe_budget_pause_is_visible_without_becoming_an_approval(previews):
    p=previews;asset=audited(p,pause=True)
    import finished_clip_review as finished,clip_review_ui as ui
    statuses=ui.preview_status_items(finished.clips('request',p['read']()))
    row=next(s for s in statuses if s['asset_id']==asset)
    assert row['disposition']=='INTERVENTION_REQUIRED' and 'budget' in row['label']
    assert not any(c['approval_current'] for c in finished.clips('request',p['read']()))


def test_verified_media_takes_precedence_over_historical_recovery_hold(previews):
    p=previews
    rr.generate_preview('request','short',0,p['source'])
    asset=audited(p)
    current=next(r for a,lane,r,c in rr.preview_items('request',p['read']()) if a==asset)
    assert current['status']=='rendered' and current['clip_url']
    assert len(p['calls'])==1


def test_malformed_intent_cannot_break_other_candidates(previews):
    p=previews;asset=audited(p)
    with rr.evidence.database() as db:
        rr._put(db,'operator_continuation_intent','malformed:short',{'request_id':'request','targets':None})
    current=next(r for a,lane,r,c in rr.preview_items('request',p['read']()) if a==asset)
    assert current['render_diagnostics']['category']=='EVIDENCE_UNRESOLVED'
