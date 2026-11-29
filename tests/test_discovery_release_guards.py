"""Release regressions from the exact-head PR118 review; no live processing."""
import copy,json,sys
from datetime import datetime,timedelta,timezone
from pathlib import Path
from unittest.mock import Mock
import pytest
import render_recovery as rr
import intelligence_workflow as wf
from test_preview_vertical_slice import previews
from test_boundary_specification import passage
from test_discovery_capacity import setup_lane


def test_retained_twenty_six_candidates_and_ten_receipts_migrate_without_reprocessing(previews,monkeypatch):
    p=previews
    receipt=json.loads((Path(__file__).parent/'fixtures/pr117_discovery_legacy.json').read_text())
    state=p['read']();state['sentence_first_version']=1
    state['website_clip_reviews']={'request:short:'+str(i):{'choice':'approve','version':1,'media_revision':'saved-'+str(i)} for i in (1,2,4)}
    state['copy_drafts']=[{'asset_id':'request:short:1','social_caption':'Owner wording\n#Exact'}]
    for lane,(key,_) in rr.LANES.items():
        template=state[key]['segments'][0];state[key]['segments']=[]
        rows=[r for r in receipt['results'] if r['format']==lane]
        for r in rows:
            number=int(r['asset_id'].split(':')[-1]);c={'candidate_id':'retained-'+lane+'-'+str(number),'transcript':'Retained passage '+str(number),'selection_provenance':{'map_id':'saved-map','transcript_revision':'saved-transcript'}}
            state[key]['segments'].append(dict(template,candidate_number=number,candidate_id=c['candidate_id'],
                start=r['bounds'][0],end=r['bounds'][1],transcript=c['transcript'],selection_provenance=c['selection_provenance']))
    p['write'](state)
    with rr.evidence.database() as db:
        for r in receipt['results']:
            lane=r['format'];key,_=rr.LANES[lane];index=int(r['asset_id'].split(':')[-1])-1
            candidate=state[key]['segments'][index];identity=rr.asset_id('request',lane,candidate,index)
            ticket=rr.preview_ticket('request',state,identity);prefix='preview:'+identity+':'+ticket['revision']
            if r['status']=='rendered':
                clip=dict(candidate,media_receipt_id='retained:'+identity,boundary_specification_id='spec:'+identity,clip_url='https://example.test/'+identity)
                rr._put(db,'preview_success',prefix+':success',dict(ticket=ticket,clip=clip))
                rr._put(db,'retained_media',clip['media_receipt_id'],dict(expected={'asset_id':identity,'specification_id':clip['boundary_specification_id']},remote={'clip_url':clip['clip_url']}))
            else:
                rr._put(db,'preview_hold',prefix+':hold',dict(ticket=ticket,category=r['error'],diagnostics={'category':r['category']} if r['category'] else {}))
    for lane,status in receipt['discovery_status'].items():
        rr.evidence.record('preview_discovery_status','preview-discovery-status:request:'+lane,status)
    before=copy.deepcopy(p['read']());before_media=rr.preview_items('request',before)
    forbidden=Mock(side_effect=AssertionError('Completed construction/render/upload cannot repeat'))
    monkeypatch.setattr(__import__('boundary_specification'),'construct_preview_candidate',forbidden)
    monkeypatch.setattr(p['main'],'upload_clip_to_drive',forbidden)
    monkeypatch.setattr(__import__('clip_completion'),'render_complete_clip',forbidden)
    scopes=[{'id':'batch-'+str(n),'members':[{'id':'scope-'+str(i)} for i in range(n*20,min(116,(n+1)*20))]} for n in range(6)]
    monkeypatch.setattr(wf,'discovery_scopes',lambda state:scopes)
    calls=[]
    def discover(s,t,v,l,a,n):calls.append((l,n));return {'segments':[]}
    monkeypatch.setattr(wf,'replacement_candidates',discover)
    results={lane:rr.preview_lane('request',lane,p['source']) for lane in rr.LANES}
    assert [results[l].count('verified') for l in rr.LANES]==[8,2]
    assert [len(results[l]) for l in rr.LANES]==[20,6]
    assert calls==[('short',5),('short',6),('short',7),('highlight',3),('highlight',4),('highlight',5),('highlight',6),('highlight',7)]
    assert p['read']()==before and rr.preview_items('request',p['read']())==before_media
    forbidden.assert_not_called()


def test_budget_is_checked_before_admitting_next_candidate(previews,monkeypatch):
    p=previews;setup_lane(p,'short',3);clock=[0];calls=[]
    monkeypatch.setenv('RIPPED_DISCOVERY_PASS_SECONDS','60')
    monkeypatch.setattr(__import__('time'),'monotonic',lambda:clock[0])
    def generate(*args):calls.append(args[2]);clock[0]+=61
    monkeypatch.setattr(rr,'generate_preview',generate)
    rr.preview_lane('request','short',p['source'])
    assert calls==[0], 'Time budget must stop admission, preserving the remaining cursor'


def test_finalization_during_lane_stops_next_asset(previews,monkeypatch):
    p=previews;setup_lane(p,'short',2);calls=[]
    def generate(*args):
        calls.append(args[2]);s=p['read']();s['schedule_requested_at']='owner finalized';p['write'](s)
    monkeypatch.setattr(rr,'generate_preview',generate)
    rr.preview_lane('request','short',p['source'])
    assert calls==[0], 'Fresh authoritative finalization must be checked before each asset'


def test_checkpoint_binding_failure_does_not_remain_auto_retriable(previews,monkeypatch):
    p=previews;setup_lane(p,'short',1)
    rr.evidence.record('preview_discovery_checkpoint','preview-discovery-checkpoint:request:short',
        {'binding':'old-source-revision','stop_reason':'running'})
    with pytest.raises(rr.RenderReviewRequired):rr.preview_lane('request','short',p['source'])
    with rr.evidence.database() as db:
        saved=rr._get(db,'preview-discovery-checkpoint:request:short','preview_discovery_checkpoint')
    assert saved['stop_reason']!='running','Deterministic mismatch must pause the checkpoint, not be resubmitted forever'


def test_cross_topic_setup_requires_global_pass_or_full_transcript_constructor():
    timeline=[{'start':i*10,'end':i*10+10,'text':'Question/setup' if i==5 else 'Response' if i>=10 else 'Context'} for i in range(30)]
    selected,proof=wf.discovery_context(timeline,{'kind':'coverage-batch','members':[{'id':'answer-topic','first_segment':10,'last_segment':12}]})
    assert timeline[5] not in selected and not proof['full_source']
    full,proof=wf.discovery_context(timeline,{'kind':'cross-topic'})
    assert timeline[5] in full and proof['full_source']


def test_expired_lane_lease_is_fenced_before_old_worker_can_continue(previews,monkeypatch):
    import durable_jobs as jobs,audio_master_handoff as storage
    p=previews;setup_lane(p,'short',1);clock=[datetime(2026,11,28,tzinfo=timezone.utc)]
    monkeypatch.setattr(jobs,'_utc_now',lambda:clock[0]);monkeypatch.setattr(jobs,'OWNER','worker-a')
    assert jobs.claim(storage.DB_PATH,'request','preview-discovery:short',lease_seconds=7200)
    clock[0]+=timedelta(seconds=7201);monkeypatch.setattr(jobs,'OWNER','worker-b')
    assert jobs.claim(storage.DB_PATH,'request','preview-discovery:short',lease_seconds=7200)
    monkeypatch.setattr(jobs,'OWNER','worker-a')
    generate=Mock();monkeypatch.setattr(rr,'generate_preview',generate)
    monkeypatch.setattr(wf,'discovery_scopes',lambda s:[])
    monkeypatch.setattr(wf,'replacement_candidates',lambda *args:{'segments':[]})
    with pytest.raises(rr.RenderReviewRequired,match='lease'):
        rr._preview_lane('request','short',p['source'])
    generate.assert_not_called()


def test_fenced_renewal_expiry_transfer_and_stale_finish(previews,monkeypatch):
    import durable_jobs as jobs,audio_master_handoff as storage
    clock=[datetime(2026,11,28,tzinfo=timezone.utc)]
    monkeypatch.setattr(jobs,'_utc_now',lambda:clock[0])
    assert jobs.claim(storage.DB_PATH,'request','preview-discovery:short',60,owner='claim-one')
    clock[0]+=timedelta(seconds=40)
    with rr.evidence.database() as db:assert jobs.renew_owned(db,'request','preview-discovery:short','claim-one',60)
    clock[0]+=timedelta(seconds=30)
    assert not jobs.claim(storage.DB_PATH,'request','preview-discovery:short',60,owner='claim-two')
    clock[0]+=timedelta(seconds=31)
    with rr.evidence.database() as db:assert not jobs.renew_owned(db,'request','preview-discovery:short','claim-one',60)
    assert jobs.claim(storage.DB_PATH,'request','preview-discovery:short',60,owner='claim-two')
    jobs.finish(storage.DB_PATH,'request','preview-discovery:short',complete=True,owner='claim-one')
    with rr.evidence.database() as db:
        lease=dict(db.execute("SELECT * FROM durable_job_leases WHERE job_id='request' AND action='preview-discovery:short'").fetchone())
    assert lease['owner']=='claim-two' and lease['state']=='RUNNING' and lease['attempt_count']==2


@pytest.mark.parametrize('event',['finalize','lease_transfer'])
def test_changed_authority_during_render_cannot_upload_or_commit_media(previews,monkeypatch,event):
    import clip_completion as speech,durable_jobs as jobs,audio_master_handoff as storage
    p=previews;s=p['read']();s['result']['segments']=s['result']['segments'][:1];p['write'](s)
    clock=[datetime(2026,11,28,tzinfo=timezone.utc)];monkeypatch.setattr(jobs,'_utc_now',lambda:clock[0])
    original=speech.render_complete_clip
    def render(*args,**kwargs):
        result=original(*args,**kwargs)
        if event=='finalize':
            s=p['read']();s['copy_review_completed_at']='owner-final';p['write'](s)
        else:
            clock[0]+=timedelta(seconds=7201)
            assert jobs.claim(storage.DB_PATH,'request','preview-discovery:short',7200,owner='successor')
        return result
    monkeypatch.setattr(speech,'render_complete_clip',render)
    if event=='lease_transfer':
        with pytest.raises(rr.PreviewStopped,match='lease_lost'):rr.preview_lane('request','short',p['source'])
    else:assert rr.preview_lane('request','short',p['source'])==[]
    assert not p['files'].create.called
    with rr.evidence.database() as db:
        assert db.execute("SELECT count(*) FROM intelligence_records WHERE kind IN ('preview_export','preview_success','retained_media')").fetchone()[0]==0
        if event=='lease_transfer':
            assert db.execute("SELECT owner FROM durable_job_leases WHERE action='preview-discovery:short'").fetchone()[0]=='successor'


def test_finalization_during_selector_cannot_append_candidates(previews,monkeypatch):
    p=previews;template,key=setup_lane(p,'short',1);before=copy.deepcopy(p['read']()[key])
    monkeypatch.setattr(rr,'generate_preview',lambda *a:None)
    monkeypatch.setattr(wf,'discovery_scopes',lambda s:[])
    def discover(*args):
        s=p['read']();s['copy_review_completed_at']='owner-final';p['write'](s)
        return {'segments':[dict(template,candidate_id='new',start=500,end=550)]}
    monkeypatch.setattr(wf,'replacement_candidates',discover)
    rr.preview_lane('request','short',p['source'])
    assert p['read']()[key]==before and p['read']()['copy_review_completed_at']=='owner-final'


def test_finalization_during_construction_cannot_replace_candidate(previews,monkeypatch):
    p=previews;s=p['read']();s['sentence_first_version']=1;s['result']['segments']=s['result']['segments'][:1];p['write'](s)
    before=copy.deepcopy(s['result']);original=p['reviewer'].side_effect
    def review(*args,**kwargs):
        s=p['read']();s['copy_review_completed_at']='owner-final';p['write'](s)
        return original(*args,**kwargs)
    p['reviewer'].side_effect=review
    assert rr.preview_lane('request','short',p['source'])==[]
    assert p['read']()['result']==before and not p['calls'] and not p['files'].create.called


def test_watchdog_does_not_enqueue_a_live_or_reconciliation_required_lane(previews,monkeypatch):
    import durable_jobs as jobs,audio_master_handoff as storage
    p=previews;state=p['read']();state['video_path']=str(p['source'])
    submit=Mock();monkeypatch.setattr(p['tg'].RENDER_EXECUTOR,'submit',submit)
    key='preview-discovery-checkpoint:request:short'
    rr.evidence.record('preview_discovery_checkpoint',key,{'stop_reason':'running'})
    assert jobs.claim(storage.DB_PATH,'request','preview-discovery:short',owner='active')
    assert rr.resume_preview_discovery('request',state)==0
    jobs.finish(storage.DB_PATH,'request','preview-discovery:short',owner='active')
    rr.evidence.record('preview_discovery_checkpoint',key,{'stop_reason':'reconciliation_required'})
    assert rr.resume_preview_discovery('request',state)==0
    submit.assert_not_called()


def test_stale_upload_result_cannot_commit_but_existing_receipts_reconcile_without_duplicate(previews,monkeypatch):
    import durable_jobs as jobs,audio_master_handoff as storage
    p=previews;state=p['read']();state['result']['segments']=state['result']['segments'][:1];p['write'](state)
    clock=[datetime(2026,11,28,tzinfo=timezone.utc)];monkeypatch.setattr(jobs,'_utc_now',lambda:clock[0])
    create=p['files'].create.side_effect
    def transfer(**kwargs):
        result=create(**kwargs);clock[0]+=timedelta(seconds=7201)
        assert jobs.claim(storage.DB_PATH,'request','preview-discovery:short',7200,owner='successor')
        return result
    p['files'].create.side_effect=transfer
    with pytest.raises(rr.PreviewStopped,match='lease_lost'):rr.preview_lane('request','short',p['source'])
    assert p['files'].create.call_count==1
    with rr.evidence.database() as db:
        assert db.execute("SELECT count(*) FROM intelligence_records WHERE kind IN ('preview_success','retained_media')").fetchone()[0]==0
    jobs.finish(storage.DB_PATH,'request','preview-discovery:short',owner='successor')
    p['files'].create.side_effect=AssertionError('Never repeat an uncertain provider create')
    result=rr.generate_preview('request','short',0,p['source'])
    assert result['media_receipt_id'] and len(p['calls'])==1 and p['files'].create.call_count==1


def test_source_revision_change_during_render_requires_reconciliation_without_upload(previews,monkeypatch):
    import clip_completion as speech
    p=previews;s=p['read']();s['result']['segments']=s['result']['segments'][:1];p['write'](s)
    original=speech.render_complete_clip
    def render(*args,**kwargs):
        result=original(*args,**kwargs);s=p['read']();s['source_validation']['source_sha256']='changed';p['write'](s)
        return result
    monkeypatch.setattr(speech,'render_complete_clip',render)
    with pytest.raises(rr.PreviewConflict):rr.preview_lane('request','short',p['source'])
    assert not p['files'].create.called
    with rr.evidence.database() as db:
        checkpoint=rr._get(db,'preview-discovery-checkpoint:request:short','preview_discovery_checkpoint')
        assert checkpoint['stop_reason']=='reconciliation_required' and checkpoint['reconciliation']['diagnostics']
        assert db.execute("SELECT count(*) FROM intelligence_records WHERE kind='preview_success'").fetchone()[0]==0


def test_expired_budget_before_provider_leaves_cache_pending_not_failed(previews,monkeypatch):
    import durable_jobs as jobs,audio_master_handoff as storage
    import production_intelligence as evidence
    p=previews;state=p['read']();state['discovery_operation_id']='request'
    clock=[0];monkeypatch.setattr(__import__('time'),'monotonic',lambda:clock[0])
    monkeypatch.setattr(wf,'saved_mapping',lambda s:{'map_id':'saved','source':{'brand_id':'TCB','show_id':'TCB'},'topics':[]})
    monkeypatch.setattr(p['tg'],'_configured_short_framework_prompt',lambda:'Existing approved framework')
    monkeypatch.setattr(p['tg'],'_brand_short_prompt',lambda *a:'Configured brand')
    provider=Mock(side_effect=AssertionError('No provider call after execution budget'))
    monkeypatch.setattr(p['main'],'call_openai_for_clips',provider)
    cached=evidence.cached_analysis
    def delay(key,analyze):clock[0]=61;return cached(key,analyze)
    monkeypatch.setattr(evidence,'cached_analysis',delay)
    assert jobs.claim(storage.DB_PATH,'request','preview-discovery:short',owner='execution')
    token=rr._PREVIEW_LEASE.set({'request_id':'request','action':'preview-discovery:short','owner':'execution','deadline':60})
    try:
        with pytest.raises(rr.PreviewStopped,match='discovery_time_budget'):
            wf.replacement_candidates(state,state['topic_source_segments'],p['source'],'short',[],1)
    finally:
        rr._PREVIEW_LEASE.reset(token);jobs.finish(storage.DB_PATH,'request','preview-discovery:short',owner='execution')
    provider.assert_not_called()
    with evidence.database() as db:
        assert db.execute('SELECT status FROM source_analyses').fetchone()[0]=='PENDING'
        assert db.execute('SELECT count(*) FROM analysis_failures').fetchone()[0]==0


def test_repeated_zero_progress_budget_windows_pause_instead_of_looping(previews,monkeypatch):
    p=previews;setup_lane(p,'short',1);clock=[0]
    monkeypatch.setenv('RIPPED_DISCOVERY_PASS_SECONDS','60')
    monkeypatch.setattr(__import__('time'),'monotonic',lambda:clock[0])
    authority=rr.preview_authority
    def slow_setup(db,rid,**kwargs):
        if kwargs.get('admission'):clock[0]+=61
        return authority(db,rid,**kwargs)
    monkeypatch.setattr(rr,'preview_authority',slow_setup)
    generate=Mock();monkeypatch.setattr(rr,'generate_preview',generate)
    for i in range(3):assert rr.preview_lane('request','short',p['source'])==[]
    with rr.evidence.database() as db:
        saved=rr._get(db,'preview-discovery-checkpoint:request:short','preview_discovery_checkpoint')
    assert saved['budget_stalls']==3 and saved['stop_reason']=='reconciliation_required'
    generate.assert_not_called()
