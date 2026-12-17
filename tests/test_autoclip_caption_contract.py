"""Deterministic host timing adapter tests; no media, provider or production IO."""
from copy import deepcopy
import pytest
import vertical_engine as engine
import autoclip_draft as drafts


def fixture():
    words=[dict(word=w,start=float(i),end=float(i)+.8) for i,w in enumerate('Previous context Epping has healthy citrus trees with complete advice'.split())]
    source=[dict(start=0.,end=10.,text=' '.join(w['word'] for w in words),words=words)]
    common=dict(start=2.,end=10.,media_revision='same-exact-media',caption_binding={'source_sha256':'a'*64,'transcript_revision':'b'*64,'caption_units_revision':'c'*64})
    old={**common,'cues':engine.projected_caption_pages(source,2.,10.,'legacy-segments-v1')}
    new={**common,'cues':engine.projected_caption_pages(source,2.,10.,engine.CAPTION_PROJECTION_VERSION)}
    value=dict(revision=4,caption_appearance={'color_preset':'yellow','size_preset':'large'},
        packaging={'cues':[dict(start=2.+p['start'],end=2.+p['end'],text=p['text'],original=p['original'],source_page_id=p['id']) for p in old['cues']]})
    return source,old,new,value


def test_nested_source_projection_excludes_context_and_uses_source_occurrences():
    source,old,new,value=fixture()
    assert old['cues'][0]['text'].startswith('Previous context Epping')
    assert new['cues'][0]['text'].startswith('Epping')
    assert old['cues'][0]['token_refs'][2]==new['cues'][0]['token_refs'][0]
    assert source[0]['text'].startswith('Previous context')


def test_legacy_owner_correction_moves_by_occurrence_and_preserves_history():
    source,old,new,value=fixture()
    value['packaging']['cues'][0]['text']=value['packaging']['cues'][0]['text'].replace('Epping','Epic')
    before=deepcopy((source,old,new,value))
    migrated=drafts.reproject_captions(value,old,new)
    assert 'Epic' in ' '.join(p['text'] for p in migrated['packaging']['cues'])
    assert 'Previous' not in ' '.join(p['text'] for p in migrated['packaging']['cues'])
    assert migrated['revision']==4 and migrated['caption_appearance']==value['caption_appearance']
    assert migrated['ripped_caption_projection']==engine.CAPTION_PROJECTION_VERSION
    assert (source,old,new,value)==before
    assert migrated==drafts.reproject_captions(value,old,new)


def test_removed_owner_edit_is_held_without_discarding_work():
    _,old,new,value=fixture();value['packaging']['cues'][0]['text']=value['packaging']['cues'][0]['text'].replace('Previous','Changed')
    before=deepcopy(value)
    with pytest.raises(ValueError,match='removed or ambiguous'):drafts.reproject_captions(value,old,new)
    assert value==before


def test_duplicated_source_occurrence_is_not_guessed():
    _,old,new,value=fixture();value['packaging']['cues'][0]['text']=value['packaging']['cues'][0]['text'].replace('Epping','Epic')
    new['cues'].append(deepcopy(new['cues'][0]))
    with pytest.raises(ValueError,match='ambiguous'):drafts.reproject_captions(value,old,new)


@pytest.mark.parametrize('field',['caption_binding','media_revision','start','end'])
def test_migration_rejects_changed_authority(field):
    _,old,new,value=fixture()
    new[field]={'source_sha256':'changed'} if field=='caption_binding' else 'changed' if field=='media_revision' else new[field]+.1
    with pytest.raises(ValueError,match='changed'):drafts.reproject_captions(value,old,new)



def test_trailing_point_word_cannot_be_shown_before_its_measured_time():
    from boundary_specification import BoundaryReviewRequired
    with pytest.raises(BoundaryReviewRequired,match='CAPTION_POSITIVE_TIMING_REQUIRED'):
        engine.measured_caption_cues([dict(word='Hello',start=0.,end=1.),dict(word='name',start=2.,end=2.)],0.,3.)


def test_legacy_read_remains_available_when_nested_word_provenance_is_invalid():
    source=[dict(start=0.,end=3.,text='Retained whole caption.',words=[dict(start=None,end=2.,word='invalid')])]
    pages=engine.projected_caption_pages(source,0.,3.,'legacy-segments-v1')
    assert pages[0]['text']=='Retained whole caption.' and pages[0]['token_refs'] is None
    from boundary_specification import BoundaryReviewRequired
    with pytest.raises(BoundaryReviewRequired,match='WORD_TIMING_INVALID'):engine.projected_caption_pages(source,0.,3.,engine.CAPTION_PROJECTION_VERSION)



@pytest.mark.parametrize('nested',[False,True])
def test_pending_point_cannot_hide_globally_unordered_source_words(nested):
    from transcript_timing import TranscriptTimingError
    rows=[dict(word='LaterPoint',start=2.,end=2.),dict(word='EarlierWord',start=0.,end=1.)]
    source=[dict(start=0.,end=3.,text='LaterPoint EarlierWord',words=rows)] if nested else rows
    with pytest.raises((TranscriptTimingError, __import__('boundary_specification').BoundaryReviewRequired)):
        engine.measured_caption_cues(source,0.,3.)
    assert rows[0]['start']==2. and rows[1]['start']==0.



def test_one_to_one_legacy_case_corrections_survive_word_page_regrouping():
    source,old,new,value=fixture()
    common={**old,'start':0.,'end':10.}
    old={**common,'cues':engine.projected_caption_pages(source,0.,10.,'legacy-segments-v1')}
    new={**common,'cues':engine.projected_caption_pages(source,0.,10.,engine.CAPTION_PROJECTION_VERSION)}
    value['packaging']['cues']=[dict(source_page_id=p['id'],start=p['start'],end=p['end'],text=p['text'].upper(),original=p['original']) for p in old['cues']]
    result=drafts.reproject_captions(value,old,new)
    assert ' '.join(p['text'] for p in result['packaging']['cues'])==source[0]['text'].upper()
    assert value['revision']==4 and value['caption_appearance']==result['caption_appearance']



def test_validated_selection_excludes_neighboring_partial_words_and_preserves_global_refs():
    from boundary_specification import transcript_units,BoundaryReviewRequired
    source=[dict(start=0.,end=6.,text='Previous Complete thought Next',words=[
        dict(word='Previous',start=.5,end=1.5),dict(word='Complete',start=2.,end=3.),
        dict(word='thought',start=3.,end=4.),dict(word='Next',start=4.5,end=5.5)])]
    units=transcript_units(source,6.)[1:3]
    specification=dict(status='VALIDATED',binding={'start':1.,'end':5.},speech_units=units)
    with pytest.raises(BoundaryReviewRequired):engine.measured_caption_cues(source,1.,5.)
    selected=engine.projected_caption_pages(units,1.,5.,engine.CAPTION_PROJECTION_VERSION,canonical_spec=specification)
    assert ' '.join(p['text'] for p in selected)=='Complete thought'
    assert selected[0]['token_refs']==[[0,1,0],[0,2,0]]
    legacy=engine.projected_caption_pages(source,1.,5.,'legacy-segments-v1')
    assert legacy[0]['token_refs'][1:3]==selected[0]['token_refs']


def test_validated_selection_display_clip_does_not_rewrite_measured_word_or_speech_cut():
    from boundary_specification import BoundaryReviewRequired
    units=[dict(word='Complete',start=.99,end=2.,segment_index=4,word_index=3)]
    specification=dict(status='VALIDATED',binding={'start':1.,'end':3.},speech_units=deepcopy(units))
    before=deepcopy((units,specification))
    assert engine.measured_caption_cues(units,1.,3.,canonical_spec=specification)==[(0.,1.,'Complete')]
    assert (units,specification)==before
    with pytest.raises(BoundaryReviewRequired):engine.measured_caption_cues(units,1.,3.)


@pytest.mark.parametrize('offset',[0.,413.617022,1700.])
def test_canonical_terminal_point_has_separate_display_interval_and_original_packaging(offset):
    # Retained Short34 values, translated to prove no source/candidate exception.
    units=[dict(word='you',start=offset+39.882978,end=offset+40.1629767792969,segment_index=164,word_index=1),
        dict(word='learn',start=offset+40.1629767792969,end=offset+40.68296579296875,segment_index=164,word_index=2),
        dict(word='right?',start=offset+41.2629828828125,end=offset+41.2629828828125,segment_index=164,word_index=3)]
    end=offset+41.452768
    spec=dict(status='VALIDATED',binding={'start':offset,'end':end},speech_units=deepcopy(units))
    before=deepcopy((units,spec))
    pages=engine.projected_caption_pages(units,offset,end,engine.CAPTION_PROJECTION_VERSION,canonical_spec=spec)
    assert [p['text'] for p in pages]==['you learn','right?']  # Original grouper would merge these.
    point=pages[-1]
    assert offset+point['start']==units[-1]['start'] and offset+point['end']==end
    assert point['display_basis']=='canonical_point_display_until_cut'
    assert point['token_refs']==[[164,3,0]]
    assert 'display_basis' not in pages[0]
    data=dict(start=offset,end=end,title='Measured',settings=dict(mode='single',captions=True,style={},manual_crop=.2),cues=pages)
    draft=drafts.initial(data)
    assert draft['packaging']['cues'][-1]['start']==units[-1]['start']
    assert draft['packaging']['cues'][-1]['end']==end
    assert draft['crop_x']==.2 and draft['scenes'][0]['crop_x']==.2
    assert (units,spec)==before
    assert pages==engine.projected_caption_pages(units,offset,end,engine.CAPTION_PROJECTION_VERSION,canonical_spec=spec)


@pytest.mark.parametrize('case',['absent','unvalidated','changed_units','changed_cut','multiple','all_point'])
def test_unsupported_terminal_point_stays_held(case):
    from boundary_specification import BoundaryReviewRequired
    units=[dict(word='Complete',start=0.,end=1.),dict(word='right?',start=2.,end=2.)]
    if case=='multiple':units.append(dict(word='yes?',start=2.2,end=2.2))
    if case=='all_point':units=units[1:]
    spec=dict(status='VALIDATED',binding={'start':0.,'end':3.},speech_units=deepcopy(units))
    if case=='absent':spec=None
    elif case=='unvalidated':spec['status']='PENDING'
    elif case=='changed_units':spec['speech_units'][0]['word']='Changed'
    elif case=='changed_cut':spec['binding']['end']=3.1
    with pytest.raises(BoundaryReviewRequired,match='CAPTION_POSITIVE_TIMING_REQUIRED'):
        engine.measured_caption_cues(units,0.,3.,canonical_spec=spec)


@pytest.mark.parametrize('point',[3.,3.1])
def test_terminal_point_at_or_after_exclusive_cut_is_not_displayed(point):
    units=[dict(word='Complete',start=0.,end=1.),dict(word='Next',start=point,end=point)]
    spec=dict(status='VALIDATED',binding={'start':0.,'end':3.},speech_units=deepcopy(units))
    assert engine.measured_caption_cues(units,0.,3.,canonical_spec=spec)==[(0.,1.,'Complete')]


@pytest.mark.parametrize('entry',['initial','revision'])
def test_point_display_proof_reaches_existing_render_receipt(tmp_path,monkeypatch,entry):
    import json,autoclip_engine
    from autoclip_components.runtime import _CONTEXT
    from render_recovery import digest
    units=[dict(word='Complete',start=0.,end=1.),dict(word='right?',start=2.,end=2.)]
    spec=dict(status='VALIDATED',binding={'start':0.,'end':3.},speech_units=deepcopy(units))
    pages=engine.projected_caption_pages(units,0.,3.,engine.CAPTION_PROJECTION_VERSION,canonical_spec=spec)
    opts=engine.settings(dict(mode='single',captions=True))
    value=drafts.initial(dict(start=0.,end=3.,title='Verified',settings=opts,cues=pages))
    value['ripped_caption_selection_revision']=digest(units)
    output=tmp_path/'out.mp4';calls=[]
    def render(source,draft,target,**kwargs):
        calls.append(deepcopy(draft));return dict(source_size=[640,360])
    monkeypatch.setattr(autoclip_engine,'render',render)
    token=_CONTEXT.set(dict(caption_boundary_specification=spec))
    try:
        if entry=='initial':
            engine.render(tmp_path/'source.mp4',0.,3.,output,options=opts,units=units,
                framing_plan=dict(engine=engine.VERSION,points=[dict(start=0.,crop_x=.2,mode='crop')]))
        else:
            autoclip_engine.render_revision(tmp_path/'source.mp4',dict(start=0.,end=3.,vertical_settings=opts,caption_units=units),output,value,checkpoint=lambda:None)
    finally:_CONTEXT.reset(token)
    proof=json.loads(output.with_suffix('.framing.json').read_text(encoding='utf-8'))
    assert proof['caption_display']==[dict(page_id=pages[-1]['id'],basis='canonical_point_display_until_cut',source_start=2.,source_end=3.)]
    assert calls[0]['packaging']['cues'][-1]['start']==2.
    assert calls[0]['packaging']['cues'][-1]['end']==3.
    assert spec['speech_units'][-1]['start']==spec['speech_units'][-1]['end']==2.
