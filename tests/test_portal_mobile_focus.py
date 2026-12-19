"""Presentation regression fixtures; real browser, isolated records, no providers."""
import copy
import os
import pytest
from test_portal_browser import portal_server, tone_media, editor, review
from test_finished_clip_review import read_state, save_state

pytestmark=pytest.mark.skipif(os.getenv('PORTAL_BROWSER_TESTS')!='1',reason='Dedicated browser gate')

def restored_mode(page):
    page.locator('[data-video-editor]>summary').first.click()
    from playwright.sync_api import expect
    frame=page.frame_locator('[data-engine-frame]')
    expect(frame.get_by_role('button',name='Blurred full frame',exact=True)).to_have_attribute('aria-pressed','true')
    value='blurred'
    frame.get_by_role('button',name='Return to clip',exact=True).click()
    return value


def two_clips(r):
    state=read_state(r)
    state['result']['segments'].append(copy.deepcopy(state['result']['segments'][0]))
    state['candidate_reviews']['1']=copy.deepcopy(state['candidate_reviews']['0'])
    save_state(r,state)

def swipe(page, selector, x1=310, x2=55, y2=90):
    page.locator(selector).dispatch_event('touchstart',{'touches':[{'identifier':0,'clientX':x1,'clientY':90}], 'changedTouches':[]})
    page.locator(selector).dispatch_event('touchend',{'touches':[], 'changedTouches':[{'identifier':0,'clientX':x2,'clientY':y2}]})

@pytest.mark.parametrize('width',[360,390,430,1365])
def test_single_clip_entry_swipe_drafts_refresh_and_player_controls(portal_server,width,tone_media,monkeypatch):
    from playwright.sync_api import sync_playwright, expect
    from unittest.mock import Mock
    r,url,calls=portal_server
    # Reuse the existing Studio fixture's explicit source/timing prerequisites,
    # preserving this fixture's already approved media identity and boundaries.
    state=read_state(r);clip=state['result']['segments'][0];a=clip['start']
    clip['words']=[dict(start=a+i,end=a+i+.8,text=t) for i,t in enumerate(['A','complete','thought.'])]
    state['source_validation']={'source_sha256':__import__('hashlib').sha256(tone_media.read_bytes()).hexdigest()}
    save_state(r,state)
    executor=Mock();monkeypatch.setattr(r['tg'],'RENDER_EXECUTOR',executor)
    two_clips(r);before=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        page=browser.new_page(viewport={'width':width,'height':900});errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('http://127.0.0.1:') else route.abort())
        page.goto(url+'?stage=final#final',wait_until='load')
        expect(page.locator('.clip-card:visible')).to_have_count(1)
        expect(page.locator('.clip-card:visible')).to_have_attribute('data-asset','existing:short:1')
        assert page.evaluate('location.hash')=='#clip-existing-short-1'
        assert page.locator('.clip-card:visible').bounding_box()['y']<260
        assert page.locator('#workflow-test-status').count()==0
        page.locator('#caption-0').fill('Unsaved exact social caption 🌱')
        page.locator('[data-video-editor] summary').first.click()
        frame=page.frame_locator('[data-engine-frame]');frame.get_by_role('button',name='Blurred full frame',exact=True).click()
        expect(frame.get_by_role('button',name='Saved',exact=True)).to_be_visible(timeout=10000)
        frame.get_by_role('button',name='Return to clip',exact=True).click()
        video=page.locator('.clip-card:visible > video')
        video.evaluate('(v)=>{v.muted=true;return v.play();}')
        page.wait_for_function('document.querySelector(".clip-card:not([hidden]) video").currentTime>.1')
        video.evaluate('(v)=>{v.pause();v.currentTime=.6;}')
        page.wait_for_function('Math.abs(document.querySelector(".clip-card:not([hidden]) video").currentTime-.6)<.2')
        swipe(page,'.clip-card:visible > video')
        assert page.evaluate('activeReviewAsset')=='existing:short:1'
        swipe(page,'.clip-card:visible > h2',y2=400)
        assert page.evaluate('activeReviewAsset')=='existing:short:1'
        swipe(page,'.clip-card:visible > h2')
        assert page.evaluate('activeReviewAsset')=='existing:short:2'
        expect(page.locator('.clip-card:visible')).to_have_count(1)
        page.locator('[data-review-previous]').click()
        expect(page.locator('.clip-card:visible')).to_have_attribute('data-asset','existing:short:1')
        page.wait_for_function("(()=>{const v=document.querySelector('.clip-card:not([hidden]) > video');return v?.paused&&Math.abs(v.currentTime-.6)<.2;})()")
        expect(page.locator('#caption-0')).to_have_value('Unsaved exact social caption 🌱')
        assert video.evaluate('(v)=>v.paused&&v.currentTime>=.4')
        assert restored_mode(page)=='blurred'
        page.locator('[data-review-next]').click();page.reload(wait_until='load')
        expect(page.locator('.clip-card:visible')).to_have_attribute('data-asset','existing:short:2')
        page.locator('[data-review-previous]').click()
        expect(page.locator('#caption-0')).to_have_value('Unsaved exact social caption 🌱')
        assert restored_mode(page)=='blurred'
        page.locator('[data-publishing-details] summary').first.click()
        expect(page.locator('#caption-0')).to_be_hidden()
        page.locator('[data-publishing-details] summary').first.click()
        page.locator('[data-thumbnail-details] summary').first.click()
        expect(page.locator('#thumbnail-0')).to_be_visible()
        expect(page.locator('#thumbnail-0')).to_be_disabled()
        if not page.locator('#batch-publishing').evaluate('(e)=>e.open'):page.locator('#batch-publishing summary').click()
        expect(page.locator('#creatorReview')).to_be_visible()
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        assert {k:v for k,v in read_state(r).items() if k!='autoclip_drafts'}==before and calls==[] and errors==[]
        assert read_state(r)['autoclip_drafts']['existing:short:1']['draft']['ripped_framing_mode']=='blurred'
        executor.submit.assert_not_called()
        browser.close()

def test_approval_reveals_existing_copy_before_continuing(portal_server):
    from playwright.sync_api import sync_playwright, expect
    r,url,calls=portal_server;two_clips(r);s=read_state(r);s['website_clip_reviews']={};save_state(r,s)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        page=browser.new_page(viewport={'width':390,'height':900})
        page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('http://127.0.0.1:') else route.abort())
        page.goto(url,wait_until='load')
        expect(page.locator('#asset-0')).to_be_hidden()
        page.wait_for_function('document.querySelector(".clip-card video").readyState>=2')
        page.locator('#clip-playback-existing-short-1').check()
        page.locator('[data-approve-next]').first.click()
        expect(page.locator('#caption-0')).to_be_visible()
        assert page.evaluate('activeReviewAsset')=='existing:short:1'
        assert read_state(r)['website_clip_reviews']['existing:short:1']['choice']=='approve'
        page.locator('#caption-0').fill('Owner corrected publishing caption')
        page.locator('#title-0').fill('Independent Short title')
        version=read_state(r)['website_clip_reviews']['existing:short:1']['version']
        page.evaluate("window.nextClicks=0;document.querySelector('[data-approve-next]').addEventListener('click',()=>window.nextClicks++)")
        page.locator('[data-approve-next]').first.click()
        try:expect(page.locator('.clip-card:visible')).to_have_attribute('data-asset','existing:short:2')
        except AssertionError:
            raise AssertionError(page.evaluate("""()=>({clicks:window.nextClicks,busy:navigationSaves.size,card:activeReviewAsset,status:document.querySelector('[data-navigation-status]').textContent,saved:document.querySelector('#saved-0').textContent,publishingHidden:document.querySelector('[data-publishing-details]').hidden,editor:!!reviewCard(activeReviewAsset).querySelector('.asset[data-index]'),errors:[...document.querySelectorAll('[role=alert]')].map(x=>x.textContent)})"""))

        after=read_state(r)
        assert after['copy_drafts'][0]['post_text']=='Owner corrected publishing caption'
        assert after['website_clip_reviews']['existing:short:1']['version']==version
        assert calls==[] and not after.get('schedule_requested_at')
        browser.close()


def test_inactive_editor_focus_cannot_overwrite_active_clip_checkpoint(portal_server):
    from playwright.sync_api import sync_playwright,expect
    r,url,_=portal_server;two_clips(r);before=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':900});page.goto(url)
        page.evaluate('navigateReview(1)')
        expect(page.locator('.clip-card:visible')).to_have_attribute('data-asset','existing:short:2')
        # WebKit may deliver a queued focus event from the just-hidden editor.
        page.locator('.clip-card[hidden]').dispatch_event('focusin')
        assert page.evaluate('activeReviewAsset')=='existing:short:2'
        page.reload()
        expect(page.locator('.clip-card:visible')).to_have_attribute('data-asset','existing:short:2')
        assert read_state(r)==before;browser.close()


def test_cold_gallery_loads_only_active_verified_media(portal_server):
    """Hidden and duplicate publishing players must not start cold downloads."""
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server;two_clips(r);before=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        page=browser.new_page(viewport={'width':390,'height':900});requested=[]
        page.on('request',lambda request:requested.append(__import__('urllib.parse',fromlist=['unquote']).unquote(request.url)) if '/clip/' in request.url and '/media' in request.url else None)
        page.goto(url,wait_until='load')
        page.wait_for_function('document.querySelector(".clip-card:not([hidden]) > video").readyState>=2')
        assert requested and all('/existing:short:1/media' in u for u in requested),requested
        expect(page.locator('.clip-card[hidden] > video[src]')).to_have_count(0)
        expect(page.locator('.asset video[src]')).to_have_count(0)
        requested.clear();page.locator('[data-review-next]').click()
        page.wait_for_function('document.querySelector(".clip-card:not([hidden]) > video").readyState>=2')
        assert requested and all('/existing:short:2/media' in u for u in requested),requested
        requested.clear();page.reload(wait_until='load')
        expect(page.locator('.clip-card:visible')).to_have_attribute('data-asset','existing:short:2')
        page.wait_for_function('document.querySelector(".clip-card:not([hidden]) > video").readyState>=2')
        assert requested and all('/existing:short:2/media' in u for u in requested),requested
        assert read_state(r)==before and calls==[]
        browser.close()


def test_inactive_verified_revision_waits_for_navigation(portal_server):
    from playwright.sync_api import sync_playwright,expect
    from urllib.parse import unquote
    r,url,calls=portal_server;two_clips(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page()
        requested=[];page.on('request',lambda q:requested.append(unquote(q.url)) if '/clip/' in q.url and '/media' in q.url else None)
        page.goto(url,wait_until='load')
        first=page.locator('.clip-card:visible > video');first.evaluate('(v)=>{v.muted=true;return v.play()}')
        page.wait_for_function('document.querySelector(".clip-card:not([hidden]) > video").currentTime>.4')
        first.evaluate('(v)=>v.pause()')
        page.locator('#caption-0').fill('Unsaved publishing copy survives revision reconciliation')
        changed=read_state(r);changed['candidate_reviews']['1']['clip_url']='https://drive.google.com/file/d/exact_new_verified_fixture/view';save_state(r,changed)
        requested.clear();data=page.evaluate('refreshReviewState()')
        revision=next(c['media_revision'] for c in data['clips'] if c['asset_id']=='existing:short:2')
        assert not any('/existing:short:2/media' in u for u in requested)
        expect(page.locator('.clip-card[hidden] > video[src]')).to_have_count(0)
        assert first.evaluate('(v)=>v.paused&&v.currentTime>=.4')
        expect(page.locator('#caption-0')).to_have_value('Unsaved publishing copy survives revision reconciliation')
        page.locator('[data-review-next]').click()
        page.wait_for_function('document.querySelector(".clip-card:not([hidden]) > video").readyState>=2')
        assert any('/existing:short:2/media?rev='+revision in u for u in requested)
        active=page.locator('.clip-card:visible > video');active.evaluate('(v)=>{v.noReloads=0;v.addEventListener("loadstart",()=>v.noReloads++)}')
        page.evaluate('refreshReviewState()');assert active.evaluate('(v)=>v.noReloads')==0
        active.evaluate('(v)=>{v.muted=true;return v.play()}')
        page.wait_for_function('document.querySelector(".clip-card:not([hidden]) > video").currentTime>.4')
        active.evaluate('(v)=>v.pause()')
        page.wait_for_function('Number(localStorage.getItem(previewPositionKey(reviewCard(activeReviewAsset))))>.4')
        position=page.evaluate('Number(localStorage.getItem(previewPositionKey(reviewCard(activeReviewAsset))))')
        page.reload(wait_until='load')
        page.wait_for_function('document.querySelector(".clip-card:not([hidden]) > video").readyState>=2')
        assert page.evaluate('Number(localStorage.getItem(previewPositionKey(reviewCard(activeReviewAsset))))')==position
        expect(page.locator('.clip-card:visible [data-resume-preview]')).to_be_visible()
        assert active.evaluate('(v)=>v.currentTime==0')  # iOS-safe explicit resume remains required.
        assert read_state(r)==changed and calls==[]
        browser.close()


@pytest.mark.parametrize('width',[360,390,430])
def test_review_player_controls_are_above_fixed_finish_area(portal_server,width):
    from playwright.sync_api import sync_playwright
    r,url,calls=portal_server;before=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':width,'height':900});page.goto(url,wait_until='load')
        page.wait_for_function('document.querySelector(".clip-card:not([hidden]) > video").readyState>=2')
        page.evaluate('showReviewCard(reviewCard(activeReviewAsset),true)')
        player=page.locator('.clip-card:visible > video').bounding_box();footer=page.locator('.finish').bounding_box()
        assert player['y']+player['height']<=footer['y'],(player,footer)
        assert read_state(r)==before and calls==[]
        browser.close()
