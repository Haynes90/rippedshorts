import json
from unittest.mock import Mock
from test_review_copy_save import editor
from test_editorial_framing_review import review
from test_finished_clip_review import read_state,save_state
from caption_checkpoints import transport_copy,missing_copy_fields

def test_short_title_survives_single_post_transport():
    asset={'asset_type':'9:16_SHORT','video_title':'Old generated title','social_caption':'caption'}
    draft={**asset,'video_title':'Exact owner title','post_editor_version':1,'post_text':'Exact caption'}
    assert transport_copy(asset,draft)['video_title']=='Exact owner title'

def test_short_missing_title_is_visible_requirement():
    assert missing_copy_fields({'asset_type':'9:16_SHORT','social_caption':'Complete caption'})==['video title']

def test_short_title_editor_roundtrip_does_not_change_approval(editor):
    r=editor;state=read_state(r);before=state['website_clip_reviews'];state['copy_drafts'][0].update(video_title='A transcript-specific title',asset_type='9:16_SHORT');save_state(r,state)
    page=r['client'].get('/review/'+r['token']).text
    assert 'id="title-0"' in page
    base='/api/ripped-shorts/review/'+r['token'];item=r['client'].get(base).json()['items'][0]
    saved=r['client'].post(base+'/asset/0',json={'complete_post':'Owner caption','video_title':'Owner title','copy_revision':item['copy_revision']})
    assert saved.status_code==200
    assert r['client'].get(base).json()['items'][0]['video_title']=='Owner title'
    assert read_state(r)['website_clip_reviews']==before

def test_short_fallback_never_uses_full_episode_title(editor,monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    tg=editor['tg'];monkeypatch.setattr(tg,'read_google_doc_text',lambda *a:'');monkeypatch.setattr(tg,'get_rows',lambda *a:[])
    asset={'asset_id':'s1','asset_type':'9:16_SHORT','title':'Full episode title','transcript':'Take a cutting below a node. Put it in water.'}
    result=tg._generate_schedule_copy([asset],'TDOG','Full episode title','')[0]
    assert result['video_title']=='Take a cutting below a node.'
