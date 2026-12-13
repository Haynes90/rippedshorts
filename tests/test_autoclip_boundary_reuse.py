from copy import deepcopy
import pytest
import boundary_specification as boundary
from test_boundary_specification import passage


@pytest.mark.parametrize('brand',['TCB','TDOG','AGAPE'])
def test_visual_revision_reuses_validated_speech_without_provider_calls(passage,brand):
    p=passage;state=p['read']();state['show_id']=brand;p['write'](state)
    original=p['prepare']();calls=p['reviewer'].call_count
    state=p['read']();candidate={**original,'vertical_settings':{'mode':'blurred','captions':False}}
    state['result']['segments'][0]=candidate
    revised=boundary.rebind_vertical_settings(p['source'],original,candidate,state)
    assert p['reviewer'].call_count==calls
    assert revised['start']==original['start'] and revised['end']==original['end']
    assert revised['transcript']==original['transcript'] and revised.get('words')==original.get('words')
    assert revised['boundary_specification_id']!=original['boundary_specification_id']
    state['result']['segments'][0]=revised;p['write'](state)
    assert boundary.consume(p['source'],revised,'9:16')['visual_rebind_from']==original['boundary_specification_id']


def test_visual_rebind_cannot_change_speech_or_source(passage):
    p=passage;original=p['prepare']();candidate={**original,'start':original['start']+.1,'vertical_settings':{'captions':False}}
    with pytest.raises(boundary.BoundaryReviewRequired,match='CHANGED_SPEECH'):
        boundary.rebind_vertical_settings(p['source'],original,candidate,p['read']())
    with pytest.raises(boundary.BoundaryReviewRequired):boundary.consume(p['source'],original,'16:9')
