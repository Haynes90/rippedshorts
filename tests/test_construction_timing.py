"""Shared construction timing regressions; no provider, production or media calls."""
import copy,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import boundary_specification as boundary
import clip_completion as speech
from test_boundary_specification import passage

RETAINED=json.loads((Path(__file__).parent/'fixtures/construction_timing_retained.json').read_text())


def draft_fixture(p,monkeypatch,*,lane='short',brand='TCB',start=10.,end=16.,speech_end=15.8):
    s=p['read']();s.update(sentence_first_version=1,preview_first_version=1,show_id=brand,candidate_reviews={},topic_reviews={})
    s.pop('website_clip_reviews',None)
    s['topic_source_segments']=[dict(start=start,end=speech_end,text='Complete retained explanation.',
        words=[dict(start=start,end=speech_end,word='Complete retained explanation.')])]
    key='result' if lane=='short' else 'topic_result'
    s[key]={'segments':[dict(candidate_id='distinct-source-proposal',candidate_number=1,start=start,end=end,
        transcript='Complete retained explanation.',reason='Useful complete explanation.')]}
    p['write'](s);monkeypatch.setattr(speech,'media_duration',lambda _:5000.)
    return s


def test_retained_19977_microsecond_edges_do_not_reject_constructor_cut(passage,monkeypatch):
    p=passage;case=RETAINED['candidates'][0];edge=case['assessments'][0]['acoustic']['end'];left,right=edge['quiet_intervals'][0]
    draft_fixture(p,monkeypatch,start=1175.12,end=1245.36,speech_end=1245.36)
    calls=[]
    def measured(source,t,side,duration):
        calls.append(side)
        intervals=[[1174.9,1175.2]] if side=='start' else [[left-(.000023 if calls.count('end')==1 else 0),right]]
        return dict(edge=side,cut=t,quiet_intervals=intervals,source_sample_rate=44100,
            measured_clear=any(a+.02<=t<=b-.02 for a,b in intervals))
    monkeypatch.setattr(boundary,'acoustic_edge',measured)
    clip=boundary.construct_preview_candidate('request','short',0,p['source'])
    assert left+.02<clip['end']<right-.02
    assert clip['end']>=1245.36 and clip['boundary_specification_id']
    assert p['reviewer'].call_count==1


@pytest.mark.parametrize('brand',['TCB','TDOG'])
@pytest.mark.parametrize('lane,length',[('short',28.),('highlight',200.)])
def test_sub_sample_drafts_do_not_trigger_another_assessment(passage,monkeypatch,brand,lane,length):
    p=passage;start=3209.3399963378906;last=3237.6199951171875 if lane=='short' else start+length
    initial=last+0.0000048828125
    draft_fixture(p,monkeypatch,lane=lane,brand=brand,start=start,end=initial,speech_end=last)
    monkeypatch.setattr(boundary,'acoustic_edge',lambda *a:dict(quiet_intervals=[],measured_clear=False,source_sample_rate=44100))
    # Retained Short20 case: the same intended speech, with a 4.883us-only next bound.
    with boundary.evidence.database() as db:
        boundary._put(db,'boundary_assessment','retained-next',dict(suggested_semantic_bounds=[start,last],suggested_unit_range=[0,0],reasons=['ACOUSTIC_EDGE_UNRESOLVED']))
    def assess(*args,**kwargs):raise boundary.BoundaryReviewRequired('EVIDENCE_UNRESOLVED',assessment_id='retained-next')
    spy=Mock(side_effect=assess);monkeypatch.setattr(boundary,'prepare_for_render',spy)
    before=p['read']()
    with pytest.raises(boundary.BoundaryReviewRequired,match='NO_EVIDENCE_SUPPORTED_PROGRESS'):
        boundary.construct_preview_candidate('request',lane,0,p['source'])
    assert spy.call_count==1
    assert p['read']()==before


@pytest.mark.parametrize('rate',[16000,44100,48000])
@pytest.mark.parametrize('delta,clear',[(.019977,False),(.02,True),(.020023,True)])
def test_quiet_threshold_is_never_relaxed(monkeypatch,rate,delta,clear):
    cut=2.+delta
    def run(args):
        origin=float(args[args.index('-ss')+1])
        return SimpleNamespace(stderr=f'Audio: pcm_s16le, {rate} Hz, mono\nsilence_start: {2-origin:.9f}\nsilence_end: {2.5-origin:.9f}')
    monkeypatch.setattr(speech,'_run',run)
    result=boundary.acoustic_edge(Path('isolated'),cut,'end',8.)
    assert result['measured_clear'] is clear
    assert result['resolution_uncertainty_seconds']==.02


@pytest.mark.parametrize('number',[14,17,18])
def test_retained_edge_disagreement_is_preserved_as_fixture(number):
    c=next(c for c in RETAINED['candidates'] if c['number']==number)
    last=c['assessments'][-1]['acoustic']['end'];left=next(q[0] for q in last['quiet_intervals'] if q[0]<=last['cut']<=q[1])
    assert last['cut']-left==pytest.approx(.019977,abs=1e-10)
    assert not last['measured_clear'] and last['resolution_uncertainty_seconds']==.02


@pytest.mark.parametrize('rate',[16000,44100,48000])
def test_progress_uses_source_samples_not_video_frames_or_arbitrary_tolerance(rate):
    a={'start':2.,'end':3.,'transcript':'Same speech.',
       'construction_provenance':{'intended_unit_range':[1,5]}}
    below=copy.deepcopy(a);below['end']-=.1/rate
    sample=copy.deepcopy(a);sample['end']+=1/rate
    assert boundary.construction_signature(a,rate)==boundary.construction_signature(below,rate)
    # A single audio sample still counts even inside one 25/30fps video frame.
    assert boundary.construction_signature(a,rate)!=boundary.construction_signature(sample,rate)
    for changed in [dict(a,transcript='Different speech.'),dict(a,construction_provenance={'intended_unit_range':[0,5]})]:
        assert boundary.construction_signature(a,rate)!=boundary.construction_signature(changed,rate)


def test_seek_rebase_and_source_sample_rate_are_reported(monkeypatch):
    calls=[]
    def run(args):
        calls.append(args)
        return SimpleNamespace(stderr='Audio: aac, 44100 Hz, stereo\nsilence_start: 1.0\nsilence_end: 2.5')
    monkeypatch.setattr(speech,'_run',run)
    result=boundary.acoustic_edge(Path('different-source'),11.123456789,'end',100.)
    sent=calls[0][calls[0].index('-ss')+1]
    assert sent=='9.623457' and result['scan'][0]==float(sent)
    assert result['quiet_intervals'][0][0]==10.623457
    assert result['source_sample_rate']==44100 and result['seek_time_base']==1_000_000


@pytest.mark.parametrize('brand',['TCB','TDOG','AGAPE_CHURCH'])
@pytest.mark.parametrize('lane',['short','highlight'])
def test_shared_acoustic_validation_preserves_other_brand_and_format_routes(passage,monkeypatch,brand,lane):
    p=passage;s=p['read']();s['show_id']=brand;p['write'](s);before=p['read']()
    prepared=p['prepare'](lane)
    assert prepared['boundary_specification_id'] and p['read']()==before
    assert boundary.consume(p['source'],prepared,'9:16' if lane=='short' else '16:9')['status']=='VALIDATED'


@pytest.mark.parametrize('payoff',[None,['invalid'],[99999],[0,0]])
def test_invalid_payoff_remains_technical_and_does_not_become_learning_rejection(passage,monkeypatch,payoff):
    p=passage;draft_fixture(p,monkeypatch);original=p['reviewer'].side_effect
    def invalid(*a,**kw):
        value=original(*a,**kw);value['payoff_units']=payoff;return value
    p['reviewer'].side_effect=invalid;before=p['read']()
    with pytest.raises(boundary.BoundaryReviewRequired,match='SEMANTIC_EVIDENCE_REFERENCE_INVALID'):
        boundary.construct_preview_candidate('request','short',0,p['source'])
    assert p['read']()==before and p['reviewer'].call_count==1
    with boundary.evidence.database() as db:
        assert not db.execute("SELECT 1 FROM intelligence_records WHERE kind='feedback'").fetchone()
        assert db.execute("SELECT 1 FROM intelligence_records WHERE kind='boundary_semantic_response'").fetchone()


@pytest.mark.parametrize('missing',[True,False])
def test_missing_editorial_evidence_is_distinct_from_genuine_rejection(passage,monkeypatch,missing):
    p=passage;draft_fixture(p,monkeypatch);original=p['reviewer'].side_effect
    def response(*a,**kw):
        value=original(*a,**kw)
        if missing:value.pop('editorial',None)
        else:value['editorial']['eligible']=False
        return value
    p['reviewer'].side_effect=response
    reason='EDITORIAL_EVIDENCE_MISSING' if missing else 'EVIDENCE_UNRESOLVED'
    with pytest.raises(boundary.BoundaryReviewRequired,match=reason):
        boundary.construct_preview_candidate('request','short',0,p['source'])
    assert p['reviewer'].call_count==1
    with boundary.evidence.database() as db:
        assert not db.execute("SELECT 1 FROM intelligence_records WHERE kind='feedback'").fetchone()
        if not missing:
            row=db.execute("SELECT payload FROM intelligence_records WHERE kind='boundary_assessment'").fetchone()
            assert 'EDITORIAL_VALUE_NOT_PRESERVED' in json.loads(row[0])['reasons']


def test_retained_nonconvergence_and_unsupported_edges_remain_holds(passage,monkeypatch):
    p=passage;draft_fixture(p,monkeypatch);before=p['read']()
    # Segment-only timing has no word-margin alternative. Word-precise viable
    # transitions are independently covered by the constructor/validator tests.
    before['topic_source_segments'][0].pop('words');p['write'](before)
    monkeypatch.setattr(boundary,'acoustic_edge',lambda *a:dict(quiet_intervals=[],measured_clear=False,source_sample_rate=48000))
    with pytest.raises(boundary.BoundaryReviewRequired,match='NO_EVIDENCE_SUPPORTED_PROGRESS'):
        boundary.construct_preview_candidate('request','short',0,p['source'])
    # A real 0.2s semantic-boundary change is still assessed once, then stops.
    assert p['reviewer'].call_count==2 and p['read']()==before
    c16=next(c for c in RETAINED['candidates'] if c['number']==16)
    assert [a['suggested_units'][0] for a in c16['assessments']]==[3655,3652,3657]
    for number in [18,19]:
        case=next(c for c in RETAINED['candidates'] if c['number']==number)
        start=case['assessments'][-1]['acoustic']['start']
        assert not start['measured_clear'] and not start['timed_capture_supported']


def test_repeated_and_nonconvergent_meaningful_drafts_still_stop(passage,monkeypatch):
    p=passage;draft_fixture(p,monkeypatch)
    monkeypatch.setattr(boundary,'acoustic_edge',lambda *a:dict(quiet_intervals=[],measured_clear=False,source_sample_rate=48000))
    pending=[9.8,9.6,9.4]
    def assess(*args,**kwargs):
        i=3-len(pending);next_start=pending.pop(0);key='nonconvergent:'+str(i)
        with boundary.evidence.database() as db:
            boundary._put(db,'boundary_assessment',key,dict(suggested_semantic_bounds=[next_start,16.],
                suggested_unit_range=[0,0],reasons=['CONTEXT_REQUIRES_EXPLICIT_EDIT']))
        raise boundary.BoundaryReviewRequired('EVIDENCE_UNRESOLVED',assessment_id=key)
    spy=Mock(side_effect=assess);monkeypatch.setattr(boundary,'prepare_for_render',spy);before=p['read']()
    with pytest.raises(boundary.BoundaryReviewRequired,match='CONSTRUCTION_UNRESOLVED'):
        boundary.construct_preview_candidate('request','short',0,p['source'])
    assert spy.call_count==3 and p['read']()==before


@pytest.mark.parametrize('lane,length,quiet',[('short',89.8,[99.8,101.0]),('highlight',180.1,[189.7,190.1])])
def test_interior_quiet_selection_preserves_existing_format_duration_contract(passage,monkeypatch,lane,length,quiet):
    p=passage;start=10.;end=start+length;last=end if lane=='short' else start+179.8
    draft_fixture(p,monkeypatch,lane=lane,start=start,end=end,speech_end=last)
    def edge(source,t,side,duration):
        intervals=[[9.8,10.2]] if side=='start' else [quiet]
        return dict(quiet_intervals=intervals,source_sample_rate=48000,
            measured_clear=any(a+.02<=t<=b-.02 for a,b in intervals))
    monkeypatch.setattr(boundary,'acoustic_edge',edge)
    # Force construction to move the end, rather than retain an already safe anchor.
    if lane=='highlight':
        s=p['read']();s['topic_result']['segments'][0]['end']=190.19;p['write'](s)
    clip=boundary.construct_preview_candidate('request',lane,0,p['source'])
    assert clip['end']>=last
    assert clip['duration']<=90 if lane=='short' else clip['duration']>=180
