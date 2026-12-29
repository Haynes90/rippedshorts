"""Rendered portal tests: isolated SQLite, real browser, synthetic media, no providers."""
import json
import hashlib
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_editorial_framing_review import review
from test_review_copy_save import editor
from test_title_cover_selection import selectable
from test_finished_clip_review import read_state, save_state

pytestmark = pytest.mark.skipif(os.getenv('PORTAL_BROWSER_TESTS') != '1', reason='Dedicated Chromium/WebKit CI gate')


@pytest.fixture(scope='session')
def tone_media(tmp_path_factory):
    import imageio_ffmpeg
    from contextlib import closing
    path=tmp_path_factory.mktemp('portal-media')/'preview.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','lavfi','-i','color=c=green:s=160x284:r=24','-f','lavfi','-i','sine=frequency=440:sample_rate=48000','-t','3','-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(path)],check=True,capture_output=True)
    with closing(imageio_ffmpeg.read_frames(str(path))) as frames:
        assert next(frames)['source_size']==(160,284)
    print(json.dumps({'fixture':'portrait','encoded_size':[160,284],'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}))
    return path


@pytest.fixture(scope='session')
def landscape_media(tone_media,tmp_path_factory):
    import imageio_ffmpeg
    from contextlib import closing
    path=tmp_path_factory.mktemp('portal-landscape')/'preview.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-i',str(tone_media),'-vf','scale=320:180,setsar=1','-c:v','libx264','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(path)],check=True,capture_output=True)
    with closing(imageio_ffmpeg.read_frames(str(path))) as frames:
        assert next(frames)['source_size']==(320,180)
    print(json.dumps({'fixture':'landscape','encoded_size':[320,180],'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}))
    return path


@pytest.fixture
def portal_server(editor,monkeypatch,tone_media):
    import uvicorn
    from fastapi.responses import FileResponse
    r=editor
    r['creator_batch_reader']=__import__('creator_approval').approved_batch
    monkeypatch.setattr(r['web'],'_preview_response',lambda artifact:FileResponse(tone_media,media_type='video/mp4'))
    monkeypatch.setattr(__import__('creator_approval'),'approved_batch',lambda _:dict(request_id='existing',approved_at='fixture',approval_revision=1,creators=[]))
    monkeypatch.setattr(r['tg'],'_log_copy_learning',Mock())
    monkeypatch.setattr(r['tg'],'send',Mock())
    calls=[]
    def handoff(rid,chat):
        calls.append(rid);state=read_state(r)
        state['schedule_master']={'shorts_status':'accepted','shorts_response':{'asset_group_ids':['existing:short:1'],'delivery_ids':['existing:short:1:FACEBOOK']}}
        save_state(r,state)
    monkeypatch.setattr(r['tg'],'_notify_render_queue_complete',handoff)
    listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(16)
    port=listener.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(r['client'].app,log_level='error',lifespan='off'))
    thread=threading.Thread(target=server.run,kwargs={'sockets':[listener]},daemon=True);thread.start()
    deadline=time.monotonic()+10
    while not server.started and thread.is_alive() and time.monotonic()<deadline:time.sleep(.02)
    assert server.started
    yield r,f'http://127.0.0.1:{port}/review/{r["token"]}',calls
    server.should_exit=True;thread.join(10);listener.close()


@pytest.mark.parametrize('width',[1365,390])
def test_instagram_reel_mode_save_refresh_and_unsaved_recovery(portal_server,width):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server
    original=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        page=browser.new_page(viewport={'width':width,'height':900})
        page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('http://127.0.0.1:') else route.abort())
        page.goto(url,wait_until='domcontentloaded')
        selector=page.locator('#reel-mode-0')
        expect(selector).to_have_value('REGULAR')
        selector.select_option('TRIAL')
        # Existing Save handler must carry the audience choice, not just caption text.
        page.locator('#asset-0').get_by_role('button',name='Save',exact=True).click()
        expect(page.locator('#saved-0')).to_contain_text('Saved')
        page.reload(wait_until='domcontentloaded')
        expect(selector).to_have_value('TRIAL')
        selector.select_option('REGULAR')
        page.reload(wait_until='domcontentloaded')
        expect(selector).to_have_value('REGULAR')
        assert read_state(r)['copy_drafts'][0]['instagram_reel_mode']=='TRIAL'
        assert read_state(r)['website_clip_reviews']==original['website_clip_reviews']
        assert not calls and not read_state(r).get('schedule_requested_at')
        browser.close()


@pytest.mark.parametrize('policy_mode,automatic,override,width',[
    ('ALTERNATE','TRIAL','REGULAR',1365),('ALTERNATE','TRIAL','REGULAR',390),
    ('RANDOM','REGULAR','TRIAL',1365),('RANDOM','REGULAR','TRIAL',360),
    ('RANDOM','REGULAR','TRIAL',390),('RANDOM','REGULAR','TRIAL',430)])
def test_project_reel_alternation_and_individual_override(portal_server,width,monkeypatch,policy_mode,automatic,override):
    from playwright.sync_api import sync_playwright,expect
    monkeypatch.setattr('secrets.choice',lambda _:'REGULAR')
    r,url,calls=portal_server
    original=read_state(r)
    original['copy_drafts'][0]['copy_status']='pending'
    original['copy_drafts'][0].pop('web_review_saved_at',None)
    original['copy_drafts'][0].pop('user_edited',None)
    save_state(r,original)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        page=browser.new_page(viewport={'width':width,'height':900})
        page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('http://127.0.0.1:') else route.abort())
        page.goto(url,wait_until='domcontentloaded')
        page.locator('#reel-project-settings summary').click()
        page.locator('#reel-project-policy').select_option(policy_mode)
        page.evaluate('window.reelPolicyNavigationCheckpoint="same-document"')
        page.get_by_role('button',name='Save project choices',exact=True).click()
        selector=page.locator('#reel-mode-0')
        expect(selector).to_have_value('AUTO')
        expect(page.locator('#reel-policy-status')).to_have_text('Project choices saved.')
        assert page.evaluate('window.reelPolicyNavigationCheckpoint')=='same-document'
        assert read_state(r)['copy_drafts'][0].get('instagram_reel_mode','REGULAR')==automatic
        # Saving automatic copy must not turn it into a manual override.
        with page.expect_response(lambda response:response.request.method=='POST' and response.url.endswith('/asset/0')) as saved:
            page.locator('#asset-0').get_by_role('button',name='Save',exact=True).click()
        assert saved.value.status==200
        expect(page.locator('#saved-0')).to_contain_text('Saved')
        assert read_state(r)['instagram_reel_policy']['overrides']=={}
        selector.select_option(override)
        with page.expect_response(lambda response:response.request.method=='POST' and response.url.endswith('/asset/0')) as saved:
            page.locator('#asset-0').get_by_role('button',name='Save',exact=True).click()
        assert saved.value.status==200
        expect(page.locator('#saved-0')).to_contain_text('Saved')
        page.reload(wait_until='domcontentloaded')
        expect(selector).to_have_value(override)
        assert read_state(r)['instagram_reel_policy']['overrides']=={'existing:short:1':override}
        page.locator('#caption-0').fill('Preserve this unsaved owner edit')
        page.locator('#reel-project-settings summary').click()
        page.locator('#reel-project-policy').select_option('MANUAL')
        page.get_by_role('button',name='Save project choices',exact=True).click()
        expect(page.locator('#reel-policy-status')).to_have_text('Save your clip edits before changing project choices.')
        expect(page.locator('#caption-0')).to_have_value('Preserve this unsaved owner edit')
        assert read_state(r)['instagram_reel_policy']['mode']==policy_mode
        assert read_state(r)['website_clip_reviews']==original['website_clip_reviews']
        assert not calls and not read_state(r).get('schedule_requested_at')
        browser.close()


@pytest.mark.parametrize('width',[1365,390])
def test_rendered_copy_save_refresh_fault_reconciliation_and_finish(portal_server,width,tmp_path):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server
    engine=os.getenv('PORTAL_BROWSER','chromium')
    with sync_playwright() as pw:
        browser=getattr(pw,engine).launch()
        page=browser.new_page(viewport={'width':width,'height':900})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('http://127.0.0.1:') else route.abort());page.goto(url,wait_until='domcontentloaded'); assert errors==[], errors
        expect(page.locator('#caption-0')).to_have_value('Exact approved words')
        video=page.locator('.clip-card video').first
        page.locator('.clip-card').first.scroll_into_view_if_needed()
        video.evaluate('(v)=>{v.muted=false;v.volume=1;return v.play();}')
        page.wait_for_function('document.querySelector(".clip-card video").currentTime>.1')
        video.evaluate('(v)=>{v.pause();v.currentTime=.5;}')
        page.wait_for_function('Math.abs(document.querySelector(".clip-card video").currentTime-.5)<.2')
        video.evaluate('(v)=>v.play()');video.evaluate('(v)=>v.pause()')
        page.locator('#caption-0').fill('Exact owner browser wording 🌱\n#Garden')
        page.locator('#title-0').fill('Exact owner Short title')
        page.locator('#favorite-0').check()
        page.locator('#feedback-0').fill('Keep the complete explanation')
        # The server commits; the browser receives an ambiguous 502. Existing
        # readback must reconcile persistence, not issue a second save.
        writes=[]
        def interrupted(route):
            if route.request.method=='POST':
                writes.append(route.request.post_data_json)
                route.fetch();route.fulfill(status=502,content_type='text/plain',body='Interrupted after commit')
            else:route.continue_()
        page.route('**/asset/0',interrupted)
        page.evaluate('saveAsset(0)')
        assert len(writes)==1
        assert read_state(r)['copy_drafts'][0]['post_text']=='Exact owner browser wording 🌱\n#Garden'
        page.unroute('**/asset/0',interrupted)
        page.reload();expect(page.locator('#caption-0')).to_have_value('Exact owner browser wording 🌱\n#Garden')
        expect(page.locator('#title-0')).to_have_value('Exact owner Short title')
        assert read_state(r)['copy_drafts'][0]['video_title']=='Exact owner Short title'
        expect(page.locator('#favorite-0')).to_be_checked()
        assert read_state(r)['copy_drafts'][0]['selection_feedback']=='Keep the complete explanation'
        # A precommit 404 is actionable and retains unsaved input after reload.
        page.locator('#caption-0').fill('Unsaved owner draft after 404')
        page.route('**/asset/0',lambda route:route.fulfill(status=404,content_type='application/json',body='{"detail":"Review asset not found"}'))
        page.evaluate('saveAsset(0).catch(()=>null)')
        expect(page.locator('#saved-0')).to_contain_text('Save not confirmed')
        page.reload();expect(page.locator('#caption-0')).to_have_value('Unsaved owner draft after 404')
        page.unroute('**/asset/0')
        page.evaluate('saveAsset(0)')
        expect(page.locator('#finishButton')).to_be_enabled()
        page.locator('#finishButton').click()
        expect(page.locator('#globalStatus')).to_contain_text('Receipt confirmed')
        assert calls==['existing']
        assert read_state(r)['copy_drafts'][0]['post_text']=='Unsaved owner draft after 404'
        assert read_state(r)['schedule_requested_at']
        page.reload();expect(page.locator('#finishButton')).to_have_text('Schedule Master acknowledged ✓')
        expect(page.locator('#finishButton')).to_be_disabled()
        assert calls==['existing'] and errors==[]
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        browser.close()




def test_rendered_review_actions_persist_without_scheduling(portal_server):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server
    state=read_state(r);state['website_clip_reviews']={};save_state(r,state)
    key='existing-short-1'
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        page=browser.new_page(viewport={'width':390,'height':900});page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('http://127.0.0.1:') else route.abort());page.goto(url,wait_until='domcontentloaded')
        page.locator('[data-review-problem] summary').first.click()
        page.locator('#clip-reason-'+key).select_option('missing_audio')
        page.locator('[data-clip-action="reject"]').click()
        expect(page.locator('#clip-status-'+key)).to_contain_text('Saved')
        flag=read_state(r)['website_clip_reviews']['existing:short:1']
        assert flag['choice']=='reject' and flag['flagged'] and flag['feedback_area']=='audio'
        page.locator('#clip-reason-'+key).select_option('incomplete_thought')
        page.locator('#clip-feedback-'+key).fill('Preserve the complete answer')
        page.locator('[data-clip-action="reject"]').click()
        expect(page.locator('#clip-status-'+key)).to_contain_text('Saved')
        assert read_state(r)['website_clip_reviews']['existing:short:1']['feedback_area']=='boundaries'
        page.reload();expect(page.locator('#clip-feedback-'+key)).to_have_value('Preserve the complete answer')
        page.locator('#clip-playback-'+key).check()
        page.wait_for_function('document.querySelector(".clip-card video").readyState>=2')
        before=read_state(r)['website_clip_reviews']['existing:short:1']['version']
        page.evaluate("Promise.all([clipDecision('existing:short:1','approve'),clipDecision('existing:short:1','approve')])")
        saved=read_state(r)['website_clip_reviews']['existing:short:1']
        assert saved['choice']=='approve' and saved['version']==before+1
        page.reload();expect(page.locator('#progressText')).to_contain_text('1 of 1')
        assert calls==[] and not read_state(r).get('schedule_requested_at')
        browser.close()


def test_rendered_maximum_mixed_capacity_preserves_navigation(portal_server):
    import copy
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server;state=read_state(r);template=copy.deepcopy(state['result']['segments'][0]);review=copy.deepcopy(state['candidate_reviews']['0'])
    state['result']['segments']=[dict(template,candidate_number=n+1) for n in range(20)]
    state['candidate_reviews']={str(n):copy.deepcopy(review) for n in range(20)}
    state['topic_result']={'segments':[dict(template,title='Distinct highlight '+str(n+1)) for n in range(20)]}
    state['topic_reviews']={str(n):dict(status='rendered',segment_url=review['clip_url']) for n in range(20)}
    state['website_clip_reviews']={};save_state(r,state)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        page=browser.new_page(viewport={'width':390,'height':900});page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('http://127.0.0.1:') else route.abort());page.goto(url,wait_until='domcontentloaded')
        expect(page.locator('.clip-card')).to_have_count(40)
        payload=page.request.get(url.replace('/review/','/api/ripped-shorts/review/')).json()
        assert payload['preview_review_total']==40 and payload['preview_review_completed']==0
        page.evaluate('navigateReview(1)');assert page.evaluate('activeReviewAsset')=='existing:short:2'
        page.evaluate('navigateReview(-1)');assert page.evaluate('activeReviewAsset')=='existing:short:1'
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        assert len(read_state(r)['result']['segments'])==20 and len(read_state(r)['topic_result']['segments'])==20
        assert calls==[] and not read_state(r).get('schedule_requested_at')
        browser.close()


def test_rendered_audio_has_nonzero_decoded_samples(portal_server):
    import platform
    from playwright.sync_api import sync_playwright
    r,url,calls=portal_server;engine=os.getenv('PORTAL_BROWSER','chromium')
    if engine=='webkit' and platform.system()=='Windows':
        pytest.skip('Windows Playwright WebKit has no Web Audio; Linux CI must verify decoded audio. Physical iOS remains separate.')
    with sync_playwright() as pw:
        browser=getattr(pw,engine).launch();page=browser.new_page();page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('http://127.0.0.1:') else route.abort());page.goto(url,wait_until='domcontentloaded')
        video=page.locator('.clip-card video').first
        video.evaluate('(v)=>{v.muted=false;v.volume=1;return v.play();}')
        assert video.evaluate("""async v=>{
            const context=new (window.AudioContext||window.webkitAudioContext)();
            const source=context.createMediaElementSource(v),analyser=context.createAnalyser();
            source.connect(analyser);analyser.connect(context.destination);await context.resume();
            const samples=new Float32Array(analyser.fftSize);let peak=0;
            for(let i=0;i<40&&peak<.01;i++){
                await new Promise(resolve=>setTimeout(resolve,25));analyser.getFloatTimeDomainData(samples);
                peak=Math.max(...samples.map(Math.abs));
            }
            window.portalAudioContext=context;return peak>.01;
        }""")
        assert calls==[]
        browser.close()


def test_rendered_collaborators_and_scheduling_hold_survive_reload(portal_server,monkeypatch,tmp_path):
    """Exercise real creator persistence; no live approval or scheduling request."""
    from playwright.sync_api import sync_playwright,expect
    import creator_approval as creators
    r,url,calls=portal_server
    monkeypatch.setattr(creators,'connect',r['storage'].connect)
    monkeypatch.setattr(creators,'DEFAULTS_PATH',tmp_path/'no-defaults.json')
    monkeypatch.setattr(creators,'approved_batch',r['creator_batch_reader'])
    state=read_state(r);state['show_id']='TCB';save_state(r,state)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        page=browser.new_page(viewport={'width':390,'height':900})
        page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('http://127.0.0.1:') else route.abort())
        page.goto(url,wait_until='domcontentloaded')
        if not page.locator('#batch-publishing').evaluate('(e)=>e.open'):page.locator('#batch-publishing > summary').click()
        page.evaluate('addCreator()')
        person=page.locator('.creator-choice').last
        person.locator('.creator-selected').check()
        person.locator('.creator-name').fill('Fixture Guest')
        person.locator('.creator-handle').fill('fixture_guest')
        person.locator('.creator-intent').select_option('invite')
        page.reload()
        if not page.locator('#batch-publishing').evaluate('(e)=>e.open'):page.locator('#batch-publishing > summary').click()
        expect(page.locator('.creator-handle').last).to_have_value('fixture_guest')
        expect(page.locator('#creatorStatus')).to_contain_text('Unsaved collaborator choices restored')
        page.locator('#creatorConfirmed').check()
        page.evaluate('saveCreators()')
        expect(page.locator('#creatorStatus')).to_contain_text('Batch creators confirmed')
        saved=creators.approved_batch('existing')
        assert saved['creators'][0]['instagram_handle']=='fixture_guest'
        assert saved['creators'][0]['intent']=='invite'
        page.locator('#hold-0').check();page.evaluate('saveAsset(0)')
        expect(page.locator('#saved-0')).to_contain_text('Saved')
        page.reload()
        expect(page.locator('#hold-0')).to_be_checked()
        expect(page.locator('.creator-handle')).to_have_value('fixture_guest')
        assert read_state(r)['copy_drafts'][0]['editorial_hold'] is True
        assert read_state(r)['copy_drafts'][0]['post_text']=='Exact approved words'
        assert calls==[] and not read_state(r).get('schedule_requested_at')
        browser.close()


def test_vertical_settings_restore_and_ambiguous_save_without_owner_decisions(portal_server,monkeypatch):
    from playwright.sync_api import sync_playwright,expect
    import re,autoclip_project,vertical_edits
    r,url,_=portal_server;worker=Mock();monkeypatch.setattr(vertical_edits,'run',worker);before=read_state(r)
    monkeypatch.setattr(autoclip_project,'retained_export',lambda *_:dict(drive_file_id='isolated_media'))
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':844})
        def open_editor():
            page.locator('[data-video-editor]>summary').first.click();frame=page.frame_locator('[data-engine-frame]');expect(frame.locator('.studio-wb')).to_be_visible();return frame
        page.goto(url);frame=open_editor();frame.get_by_role('button',name='Subtitles',exact=True).click()
        expect(frame.get_by_role('button',name=re.compile('Caption style'))).to_contain_text('Default')
        frame.get_by_role('switch',name='Show captions',exact=True).click()
        frame.get_by_role('button',name='Frame',exact=True).click();frame.get_by_role('button',name='Blurred full frame',exact=True).click()
        expect(frame.get_by_role('button',name='Saved',exact=True)).to_be_visible(timeout=10000)
        page.reload();frame=open_editor();expect(frame.get_by_role('button',name='Blurred full frame',exact=True)).to_have_attribute('aria-pressed','true')
        frame.get_by_role('button',name='Subtitles',exact=True).click();expect(frame.get_by_role('switch',name='Show captions',exact=True)).to_have_attribute('aria-checked','false')
        assert not read_state(r).get('vertical_edits');posts=[]
        def ambiguous(route):
            response=route.fetch();posts.append({'status':response.status,'body':response.json()});route.fulfill(status=502,content_type='text/plain',body='isolated interrupted response')
        page.route('**/engine/studio/asset/export',ambiguous)
        with page.expect_response(lambda response:response.url.endswith('/studio/asset/export') and response.request.method=='POST') as interrupted:
            frame.get_by_role('button',name='Export MP4',exact=True).click()
        assert interrupted.value.status==502
        expect(frame.get_by_role('button',name=re.compile('Exporting'))).to_be_visible(timeout=10000)
        after=read_state(r);assert len(posts)==1 and posts[0]['status']==200
        assert after['vertical_edits']['existing:short:1']['id']==posts[0]['body']['job_id']
        assert after['website_clip_reviews']==before['website_clip_reviews'] and len(after['vertical_edits'])==1 and not after.get('schedule_requested_at')
        expect(frame.get_by_role('alert')).to_have_count(0);browser.close()


def test_title_cover_selection_refresh_and_interrupted_save(selectable,portal_server):
    from playwright.sync_api import sync_playwright,expect
    r,rid=selectable;_,url,calls=portal_server
    before=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        page=browser.new_page(viewport={'width':390,'height':844});page.goto(url)
        page.locator('[data-thumbnail-details] summary').first.click()
        page.locator('#thumbnail-0').check();posts=[]
        def interrupted(route):
            response=route.fetch();assert response.status==200;posts.append(route.request.url)
            route.fulfill(status=502,content_type='text/plain',body='isolated lost acknowledgement')
        page.route('**/asset/0',interrupted)
        page.evaluate('saveAsset(0)')
        expect(page.locator('#saved-0')).to_contain_text('confirmed by server readback')
        page.reload();expect(page.locator('#thumbnail-0')).to_be_checked()
        assert read_state(r)['copy_drafts'][0]['thumbnail']['receipt_id']==rid
        assert len(posts)==1 and read_state(r)['website_clip_reviews']==before['website_clip_reviews']
        page.unroute('**/asset/0',interrupted)
        page.locator('#title-0').fill('New owner title');page.evaluate('saveAsset(0)')
        expect(page.locator('#saved-0')).to_contain_text('Saved')
        page.reload();expect(page.locator('#thumbnail-0')).not_to_be_checked()
        assert not read_state(r)['copy_drafts'][0]['thumbnail_enabled']
        assert calls==[] and not read_state(r).get('schedule_requested_at')
        browser.close()


def test_manual_collaborator_at_handle_defaults_to_invite_and_survives_refresh(portal_server,monkeypatch):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server
    monkeypatch.setattr(__import__('creator_approval'),'approved_batch',r['creator_batch_reader'])
    before=read_state(r)['copy_drafts']
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':900});page.goto(url)
        page.get_by_role('button',name='Add Collaborator',exact=True).click()
        row=page.locator('.creator-choice').last
        expect(row.locator('.creator-selected')).to_be_checked();expect(row.locator('.creator-intent')).to_have_value('invite')
        row.locator('.creator-name').fill('Fixture guest');row.locator('.creator-handle').fill(' @Fixture_Guest ');row.locator('.creator-name').click()
        expect(row.locator('.creator-handle')).to_have_value('fixture_guest')
        page.locator('#creatorConfirmed').check();page.get_by_role('button',name='Confirm batch creators',exact=True).click()
        expect(page.locator('#creatorStatus')).to_have_text('Batch creators confirmed.')
        page.reload();expect(page.locator('.creator-choice').last.locator('.creator-handle')).to_have_value('fixture_guest')
        approved=r['creator_batch_reader']('existing');guest=next(c for c in approved['creators'] if c['instagram_handle']=='fixture_guest');assert guest['intent']=='invite'
        assert {c['instagram_handle'] for c in approved['creators']}=={'andrethefarmer','urbangardeningwithgray','fixture_guest'}
        assert read_state(r)['copy_drafts']==before and calls==[];browser.close()


@pytest.mark.parametrize("saved_hosts",[False,True])
def test_source_guest_is_visible_and_cannot_be_silently_omitted(portal_server,monkeypatch,saved_hosts):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server;state=read_state(r);state.update(show_id='TDOG',vid_title='Propagation w/ Felicia of @pothosiblyaboutplants');save_state(r,state)
    import creator_approval as creators
    monkeypatch.setattr(creators,'approved_batch',r['creator_batch_reader'])
    if saved_hosts:
        hosts=[dict(display_name='Andre',instagram_handle='andrethefarmer',intent='invite'),dict(display_name='Gray',instagram_handle='urbangardeningwithgray',intent='invite')]
        creators.confirm_batch('existing','TDOG','source','channel',hosts,'fixture owner',confirmed=True)
    before=r['creator_batch_reader']('existing')
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':900});page.goto(url)
        expect(page.locator('#creatorGuestNotice')).to_contain_text('episode guests')
        guest=page.locator('.creator-choice').last;expect(guest.locator('.creator-handle')).to_have_value('pothosiblyaboutplants')
        expect(guest.locator('.creator-selected')).not_to_be_checked()
        page.locator('#creatorConfirmed').check();page.get_by_role('button',name='Confirm batch creators',exact=True).click()
        expect(page.locator('#creatorStatus')).to_contain_text('pothosiblyaboutplants')
        assert r['creator_batch_reader']('existing')==before
        if saved_hosts:expect(page.locator('.creator-choice').first.locator('.creator-selected')).to_be_checked()
        guest.locator('.creator-selected').check();page.get_by_role('button',name='Confirm batch creators',exact=True).click()
        expect(page.locator('#creatorStatus')).to_have_text('Batch creators confirmed.')
        approved=r['creator_batch_reader']('existing');assert len(approved['creators'])==3 and approved['creators'][-1]['intent']=='invite'
        assert calls==[] and not read_state(r).get('schedule_requested_at');browser.close()


@pytest.mark.parametrize('width',[390,1365])
@pytest.mark.parametrize('dirty',[False,True])
def test_clip_status_ingress_reconciles_clean_copy_and_protects_unsaved_edit(selectable,portal_server,width,dirty):
    from playwright.sync_api import sync_playwright,expect
    r,rid=selectable;served,url,calls=portal_server
    assert r is served
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        page=browser.new_page(viewport={'width':width,'height':900});page.goto(url)
        before=r['client'].get('/api/ripped-shorts/review/'+r['token']).json()['items'][0]
        expect(page.locator('#thumbnail-0')).not_to_be_checked()
        if dirty:page.locator('#caption-0').fill('My genuine unsaved caption')
        # A different authorized session commits a cover selection. The normal
        # clip-status/return-from-editor entry point must reconcile the whole
        # review snapshot, not replace state while leaving clean copy stale.
        result=r['client'].post('/api/ripped-shorts/review/'+r['token']+'/asset/0',
            json=dict(action='save',copy_revision=before['copy_revision'],thumbnail_receipt_id=rid))
        assert result.status_code==200,result.text
        saved=result.json()['review']['items'][0]
        page.evaluate('readClipReview()')
        page.evaluate('refreshReviewState()')
        if dirty:
            expect(page.locator('#caption-0')).to_have_value('My genuine unsaved caption')
            expect(page.locator('#thumbnail-0')).not_to_be_checked()
            assert page.locator('#asset-0').get_attribute('data-copy-revision')==before['copy_revision']
            expect(page.locator('#saved-0')).to_contain_text('reconcile before saving')
            assert page.evaluate('JSON.parse(localStorage.getItem(draftKey(0))).complete_post')=='My genuine unsaved caption'
        else:
            expect(page.locator('#thumbnail-0')).to_be_checked()
            assert page.locator('#asset-0').get_attribute('data-copy-revision')==saved['copy_revision']
            assert page.evaluate('bodyFor(0).thumbnail_receipt_id')==rid
            expect(page.locator('#saved-0')).not_to_contain_text('reconcile before saving')
        assert calls==[] and not read_state(r).get('schedule_requested_at')
        assert read_state(r)['copy_drafts'][0]['thumbnail']['receipt_id']==rid
        browser.close()
