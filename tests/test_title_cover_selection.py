import hashlib,json
from pathlib import Path
from copy import deepcopy
import pytest
from test_review_copy_save import editor
from test_editorial_framing_review import review
from test_finished_clip_review import read_state,save_state

@pytest.fixture
def selectable(editor):
 r=editor
 from finished_clip_review import clips
 import production_intelligence as evidence
 state=read_state(r);clip=clips('existing',state)[0];draft=state['copy_drafts'][0]
 cover=dict(request_id='existing',asset_id=draft['asset_id'],media_revision=clip['media_revision'],title=draft['video_title'],title_revision=evidence.identity(draft['video_title']),file_id='retained_cover_identity_1234567890',sha256=hashlib.sha256(b'cover').hexdigest(),size=5)
 rid='vertical-cover:fixture:success';state['vertical_covers']={draft['asset_id']:{**cover,'receipt_id':rid}};save_state(r,state)
 evidence.record('retained_cover',rid,cover)
 return r,rid

def test_explicit_thumbnail_selection_saves_and_survives_refresh_without_media_or_review_changes(selectable):
 from caption_checkpoints import transport_copy
 r,rid=selectable;before=deepcopy(read_state(r));base='/api/ripped-shorts/review/'+r['token']
 item=r['client'].get(base).json()['items'][0]
 assert item['cover_ready'] and item['thumbnail_receipt_id']==''
 response=r['client'].post(base+'/asset/0',json=dict(complete_post=item['complete_post'],video_title=item['video_title'],copy_revision=item['copy_revision'],thumbnail_receipt_id=rid))
 assert response.status_code==200,response.text
 saved=read_state(r);draft=saved['copy_drafts'][0]
 assert draft['thumbnail_enabled'] and draft['thumbnail']['receipt_id']==rid
 assert r['client'].get(base).json()['items'][0]['thumbnail_receipt_id']==rid
 for k in ['website_clip_reviews','result','candidate_reviews']:assert saved[k]==before[k]
 assert draft['social_caption']==before['copy_drafts'][0]['social_caption'] and not saved.get('schedule_requested_at')
 wire=transport_copy(draft);assert wire['thumbnail']['title']==draft['video_title']
 assert wire['media_revision']==draft['thumbnail']['media_revision']
 with r['storage'].connect() as db:
  audit=db.execute("SELECT payload FROM intelligence_records WHERE kind='thumbnail_selection'").fetchone()
  assert json.loads(audit[0])['source']=='owner_website'

@pytest.mark.parametrize('change',[{'thumbnail_receipt_id':'missing'},{'video_title':'Changed title'},{'copy_revision':'stale'}])
def test_stale_or_mismatched_cover_cannot_be_selected(selectable,change):
 r,rid=selectable;before=read_state(r);base='/api/ripped-shorts/review/'+r['token'];item=r['client'].get(base).json()['items'][0]
 body=dict(video_title=item['video_title'],copy_revision=item['copy_revision'],thumbnail_receipt_id=rid);body.update(change)
 response=r['client'].post(base+'/asset/0',json=body)
 assert response.status_code==409 and response.json()['detail']
 assert read_state(r)==before

def test_thumbnail_is_optional_and_cannot_reach_transport_when_deselected(selectable):
 from caption_checkpoints import transport_copy
 r,rid=selectable;draft=read_state(r)['copy_drafts'][0]
 draft.update(thumbnail={'receipt_id':rid},thumbnail_enabled=False)
 assert 'thumbnail' not in transport_copy(draft)

def test_cross_repository_thumbnail_contract(selectable):
 import importlib.util,os
 root=os.getenv('SCHEDULE_MASTER_CONTRACT_ROOT')
 fixture=json.loads((Path(__file__).parent/'fixtures/approved_thumbnail_contract_v1.json').read_text(encoding='utf-8'))
 from workflow_test_status import copy_revision
 from caption_checkpoints import transport_copy
 wire=fixture['asset'];draft={**wire,'post_editor_version':1,'post_text':wire['social_caption'],'thumbnail_enabled':True}
 assert transport_copy(draft)['thumbnail']==wire['thumbnail']
 assert copy_revision([draft])==fixture['approved_copy_revision']
 if not root:return  # CI verifies the shared wire fixture; direct model replay is recorded locally.
 spec=importlib.util.spec_from_file_location('schedule_models',Path(root)/'app/models.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 from vertical_covers import selected_cover
 from workflow_test_status import copy_revision
 from caption_checkpoints import transport_copy
 r,rid=selectable;state=read_state(r);draft=state['copy_drafts'][0]
 draft.update(thumbnail=selected_cover('existing',state,draft,rid),thumbnail_enabled=True,drive_url='https://drive.google.com/file/d/retained_video_identity_123456789/view')
 wire=transport_copy(draft);canonical=module.IntakeAsset.model_validate(wire).model_dump(mode='json')
 assert module.approved_copy_revision([canonical])==copy_revision([draft])
 assert canonical['video_title']==draft['video_title'] and canonical['thumbnail']==wire['thumbnail']


def test_technical_session_cannot_select_owner_cover(selectable):
 r,rid=selectable;before=read_state(r)
 token=r['web'].ensure_review_session('existing',purpose='technical_validation')['token']
 result=r['client'].post('/api/ripped-shorts/review/'+token+'/asset/0',json={'thumbnail_receipt_id':rid})
 assert result.status_code==403 and read_state(r)==before

def test_submitted_thumbnail_approval_remains_frozen(selectable):
 r,rid=selectable;s=read_state(r);s['schedule_master']={'shorts_status':'accepted','shorts_response':{'asset_group_ids':['existing:short:1']}};save_state(r,s)
 base='/api/ripped-shorts/review/'+r['token'];item=r['client'].get(base).json()['items'][0]
 result=r['client'].post(base+'/asset/0',json={'thumbnail_receipt_id':rid,'copy_revision':item['copy_revision']})
 assert result.status_code==409 and read_state(r)==s

def test_untitled_import_reuses_clip_text_for_independent_short_title(monkeypatch):
 import telegram_intake as tg
 monkeypatch.delenv('OPENAI_API_KEY',raising=False)
 transcript='Compost supports healthy soil. Keep the living roots covered.'
 assets=[dict(asset_id='new:short:1',asset_type='9:16_SHORT',transcript=transcript)]
 result=tg._generate_schedule_copy(assets,'TCB','', '')
 assert result[0]['video_title']=='Compost supports healthy soil.'
 assert result[0]['social_caption'].startswith('Compost supports healthy soil.')
 assert result[0]['copy_source']=='fallback'


def test_cold_cover_delivery_uses_authoritative_requested_checksum(selectable,monkeypatch,tmp_path):
 from types import SimpleNamespace
 from unittest.mock import Mock
 import audio_master_handoff as storage
 r,rid=selectable;state=read_state(r);asset=state['copy_drafts'][0]['asset_id'];cover=state['vertical_covers'][asset]
 raw=b'cover';cover['md5']=hashlib.md5(raw).hexdigest();save_state(r,state);before=deepcopy(state)
 actual=dict(id=cover['file_id'],name='cover.jpg',size='5',mimeType='image/jpeg',trashed=False,md5Checksum=cover['md5'])
 calls=[]
 def metadata(**kw):
  calls.append(kw);return SimpleNamespace(execute=lambda:{key:actual[key] for key in kw['fields'].split(',')})
 service=Mock();service.files.return_value.get.side_effect=metadata
 monkeypatch.setattr(storage,'drive_service',lambda:service);monkeypatch.setattr(storage,'DATA_DIR',tmp_path)
 download=Mock(side_effect=lambda fid,path,meta:path.write_bytes(raw));monkeypatch.setattr(storage,'download_drive',download)
 url='/api/ripped-shorts/review/'+r['token']+'/clip/'+asset+'/cover'
 response=r['client'].get(url);assert response.status_code==200,response.text
 assert response.content==raw and 'md5Checksum' in calls[0]['fields']
 assert response.headers['cache-control']=='private, no-store' and read_state(r)==before
 assert r['client'].get(url).status_code==200 and len(calls)==1 and download.call_count==1
