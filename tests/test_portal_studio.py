"""Original AutoClip editor through the real authenticated host API/SQLite ledger."""
import copy,os,re
import json
from pathlib import Path
from unittest.mock import Mock
import pytest
from test_portal_browser import portal_server,tone_media,landscape_media,editor,review
from test_finished_clip_review import read_state,save_state
pytestmark=pytest.mark.skipif(os.getenv('PORTAL_BROWSER_TESTS')!='1',reason='Dedicated browser gate')

FEEDBACK_TRACE = r'''(() => {
let count=0;const rect=e=>{if(!e)return null;const r=e.getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height}};
const target=e=>e?{tag:e.tagName,id:e.id,cls:String(e.className||'').slice(0,80)}:null;
function note(kind,event){if(count++>=350)return;const d=document.getElementById('site-report');
console.debug('PORTAL_FEEDBACK_EVIDENCE '+JSON.stringify({kind,at:performance.now(),target:target(event?.target),x:event?.clientX,y:event?.clientY,
path:event?.composedPath?.().slice(0,4).map(target),point:typeof event?.clientX==='number'?document.elementsFromPoint(event.clientX,event.clientY).slice(0,4).map(target):null,
open:d?.open,summary:rect(d?.querySelector('summary')),textarea:rect(document.getElementById('site-message')),scrollY,editor:document.body?.dataset.editorActive,
videos:[...document.querySelectorAll('.clip-card>video')].filter(v=>v.getClientRects().length).map(v=>({rect:rect(v),ready:v.readyState,width:v.videoWidth,height:v.videoHeight}))}));}
for(const kind of ['pointerdown','pointerup','mousedown','mouseup','click','toggle','loadedmetadata','loadeddata'])document.addEventListener(kind,e=>note(kind,e),true);
addEventListener('resize',e=>note('window-resize',e));
addEventListener('DOMContentLoaded',()=>{const d=document.getElementById('site-report');if(d)new ResizeObserver(()=>note('report-resize')).observe(d);});
})();'''

@pytest.fixture
def engine_portal(portal_server,monkeypatch,tone_media,landscape_media):
    import autoclip_project,studio_editor,imageio_ffmpeg
    monkeypatch.setenv('FFMPEG_BINARY',imageio_ffmpeg.get_ffmpeg_exe())
    from fastapi.responses import FileResponse
    r,url,calls=portal_server;s=read_state(r)
    monkeypatch.setattr(r['web'],'_preview_response',lambda artifact:FileResponse(
        landscape_media if artifact.get('drive_file_id')=='verified_horizontal_asset' else tone_media,media_type='video/mp4'))
    s['result']['segments'][0].update(start=0.,end=3.,duration=3.,words=[dict(start=0.,end=2.,text='Original complete thought.')])
    s['source_validation']={'source_sha256':__import__('hashlib').sha256(tone_media.read_bytes()).hexdigest()}
    save_state(r,s)
    # Only external source/Drive IO is replaced. Auth, Draft, export admission,
    # review and copy persistence use the actual application and SQLite.
    monkeypatch.setattr(autoclip_project,'retained_export',lambda *_:dict(drive_file_id='isolated_retained_fixture'))
    original=studio_editor.data
    def data(*args,**kwargs):
        result=original(*args,**kwargs);result['source_url']='/source?revision=fixture';return result
    monkeypatch.setattr(studio_editor,'data',data)
    monkeypatch.setattr(r['web'],'candidate_source_media',lambda *_:FileResponse(tone_media,media_type='video/mp4'))
    monkeypatch.setattr(__import__('studio_source'),'frame_context',lambda rid,state,clip,at:(tone_media,dict(kind='video_frame',source_timestamp_sec=clip['bounds'][0]+at,output_timestamp_sec=at,clip_range=clip['bounds'],media_revision=clip['media_revision'])))
    executor=Mock();monkeypatch.setattr(r['tg'],'RENDER_EXECUTOR',executor)
    return r,url,calls,executor

def open_engine(page):
    from playwright.sync_api import expect
    page.locator('[data-video-editor]>summary').first.click()
    frame=page.frame_locator('[data-engine-frame]');expect(frame.locator('.studio-wb')).to_be_visible(timeout=15000)
    return frame

@pytest.mark.parametrize('width',[360,390,430,1365])
def test_studio_actual_edits_drafts_combined_request_and_return(engine_portal,width):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls,executor=engine_portal;before=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':width,'height':900});errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)));page.goto(url)
        frame=open_engine(page);video=frame.locator('video')
        video.evaluate('''async(v)=>{v.muted=true;await Promise.race([v.play(),new Promise((_,reject)=>setTimeout(()=>reject(Error(JSON.stringify({src:v.currentSrc,ready:v.readyState,network:v.networkState,error:v.error?.message}))),10000))])}''');page.wait_for_timeout(300);assert video.evaluate('(v)=>v.currentTime')>.1;video.evaluate('(v)=>v.pause()')
        frame.get_by_role('button',name='Source playback',exact=True).click()
        frame.get_by_role('button',name='Single speaker',exact=True).click()
        stage=frame.locator('.studio-wb-video-wrap.is-croppable');stage.scroll_into_view_if_needed();box=stage.bounding_box();assert box and box['width']>50 and box['height']>50
        page.mouse.move(box['x']+box['width']*.5,box['y']+box['height']*.4);page.mouse.down();page.mouse.move(box['x']+box['width']*.7,box['y']+box['height']*.4,steps=5);page.mouse.up()
        frame.get_by_role('button',name='Subtitles',exact=True).click()
        frame.get_by_test_id('caption-appearance-toggle').click()
        for name in ('Serif','Large','Cinema yellow','Upper'):frame.get_by_role('button',name=name,exact=True).click()
        overlay=frame.locator('.studio-caption-primary');assert overlay.is_visible(),overlay.evaluate("e=>({font:getComputedStyle(e).fontSize,parents:[e,e.parentElement,e.parentElement.parentElement,e.parentElement.parentElement.parentElement].map(p=>({cls:p.className,w:p.getBoundingClientRect().width,h:p.getBoundingClientRect().height,style:p.getAttribute('style')}))})")
        expect(frame.locator('.studio-caption-overlay')).to_have_css('color','rgb(255, 224, 76)')
        assert 'RippedAutoClipSerif' in frame.locator('.studio-caption-overlay').evaluate('(e)=>getComputedStyle(e).fontFamily')
        frame.get_by_label('Edit caption',exact=True).fill('CORRECTED COMPLETE THOUGHT.');frame.get_by_label('Edit caption',exact=True).blur()
        frame.get_by_role('button',name='Undo',exact=True).click();expect(frame.get_by_label('Edit caption',exact=True)).to_have_value('Original complete thought.')
        frame.get_by_role('button',name='Redo',exact=True).click();expect(frame.get_by_label('Edit caption',exact=True)).to_have_value('CORRECTED COMPLETE THOUGHT.')
        frame.get_by_role('switch').first.click()
        expect(frame.get_by_role('button',name='Saved',exact=True)).to_be_visible(timeout=10000)
        saved=read_state(r)['autoclip_drafts']['existing:short:1']['draft']
        assert saved['ripped_framing_mode']=='single' and saved['packaging']['captions_enabled'] is False
        assert saved['packaging']['cues'][0]['text']=='CORRECTED COMPLETE THOUGHT.'
        assert saved['caption_appearance']==dict(font_preset='serif',size_preset='large',color_preset='cinema_yellow',position_preset='upper')
        assert saved['scenes'][0]['crop_track'][0]['crop_x']!=.5
        assert executor.submit.call_count==0
        frame.get_by_role('button',name='Export MP4',exact=True).click()
        frame.get_by_role('button',name='Export preview',exact=True).click()
        expect(frame.locator('video')).to_have_attribute('src',re.compile('/exports/media-'))
        page.wait_for_function("fetch(document.querySelector('iframe').src+'/studio/asset').then(r=>r.json()).then(w=>w.jobs[0].status==='queued')")
        assert executor.submit.call_count==1
        frame.get_by_role('button',name='Return to clip',exact=True).click()
        expect(page.locator('.clip-card:visible>video')).to_be_visible()
        page.reload();frame=open_engine(page)
        frame.get_by_role('button',name='Export preview',exact=True).click()
        expect(frame.locator('video')).to_have_attribute('src',re.compile('/exports/media-'))
        assert read_state(r)['autoclip_drafts']['existing:short:1']['draft']==saved
        for key in ('result','website_clip_reviews','copy_drafts'):assert read_state(r)[key]==before[key]
        assert not read_state(r).get('schedule_requested_at') and calls==[] and errors==[]
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        assert frame.locator('body').evaluate('(e)=>e.scrollWidth<=innerWidth+1'),frame.locator('body').evaluate("()=>({width:innerWidth,scroll:document.body.scrollWidth,offenders:[...document.querySelectorAll('body *')].filter(e=>e.getBoundingClientRect().width&&e.getBoundingClientRect().right>innerWidth+1).slice(0,12).map(e=>({tag:e.tagName,cls:e.className,right:e.getBoundingClientRect().right,text:e.textContent.slice(0,50)}))})")
        browser.close()

def test_studio_frozen_explanation_and_horizontal_isolation(engine_portal):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls,executor=engine_portal;s=read_state(r);s['schedule_requested_at']='fixture';save_state(r,s);before=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':900});page.goto(url)
        frame=open_engine(page);expect(frame.locator('body')).to_contain_text('This submitted clip is protected from changes.')
        expect(frame.get_by_role('button',name='Export MP4',exact=True)).to_be_disabled()
        frame.get_by_role('button',name='Return to clip',exact=True).click()
        expect(page.locator('body')).not_to_have_attribute('data-editor-active','1')
        assert read_state(r)==before and not calls and executor.submit.call_count==0
        browser.close()

@pytest.mark.parametrize('brand,width',[('TDOG',390),('TCB',1365),('AGAPE_CHURCH',390),('',360)])
def test_gallery_draft_presentation_and_website_feedback(engine_portal,brand,width):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls,executor=engine_portal;s=read_state(r);s.update(show_id=brand,vid_title='');s['topic_result']={'segments':[copy.deepcopy(s['result']['segments'][0])]};s['topic_reviews']={'0':{'status':'rendered','segment_url':'https://drive.google.com/file/d/verified_horizontal_asset/view'}};save_state(r,s);before=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':width,'height':900})
        output=Path(os.environ['PORTAL_FEEDBACK_EVIDENCE_DIR']) if os.getenv('PORTAL_FEEDBACK_EVIDENCE_DIR') else None
        events=[];failed=False
        if output:
            page.context.tracing.start(screenshots=True,snapshots=True,sources=False)
            page.add_init_script(FEEDBACK_TRACE)
            def console(message):
                prefix='PORTAL_FEEDBACK_EVIDENCE '
                if message.text.startswith(prefix) and len(events)<700:events.append(json.loads(message.text[len(prefix):]))
            page.on('console',console)
        try:
            page.goto(url)
            expect(page.locator('h1')).to_have_text('Untitled import');expect(page.get_by_role('button',name='Add Collaborator')).to_have_count(int(brand in {'TDOG','TCB'}))
            frame=open_engine(page);frame.get_by_role('button',name='Source playback',exact=True).click();frame.get_by_role('button',name='Blurred full frame',exact=True).click()
            expect(frame.get_by_role('button',name='Saved',exact=True)).to_be_visible(timeout=10000)
            assert read_state(r)['autoclip_drafts']['existing:short:1']['draft']['layout']=='blur'
            frame.get_by_role('button',name='Return to clip',exact=True).click();page.locator('[data-review-next]').click()
            native=page.locator('.clip-card:visible');expect(native.locator('.pill')).to_have_text('16:9');expect(native.locator('[data-video-editor]')).to_have_count(0);expect(native.locator('[data-native-edit]')).to_be_disabled()
            page.locator('#site-report summary').click();page.locator('#site-message').fill('Test website issue');page.get_by_role('button',name='Send website feedback').click();expect(page.locator('#site-report p')).to_have_text('Website feedback saved.')
            for key in ('result','website_clip_reviews','copy_drafts'):assert read_state(r)[key]==before[key]
            assert not calls and executor.submit.call_count==0
        except BaseException:
            failed=True
            if output:
                output.mkdir(parents=True,exist_ok=True)
                name='feedback-'+(brand or 'unrouted')+'-'+str(width)
                (output/(name+'.json')).write_text(json.dumps(events),encoding='utf-8')
                try:
                    page.screenshot(path=str(output/(name+'.png')),full_page=True)
                    page.context.tracing.stop(path=str(output/(name+'.zip')))
                except Exception as error:
                    (output/(name+'-capture-error.txt')).write_text(type(error).__name__,encoding='utf-8')
            raise
        finally:
            if output and not failed:page.context.tracing.stop()
            browser.close()


@pytest.mark.parametrize('format',['9:16','16:9'])
def test_finished_player_keeps_geometry_when_metadata_arrives(engine_portal,monkeypatch,format):
    import asyncio,threading
    from fastapi.responses import JSONResponse
    from playwright.sync_api import sync_playwright,expect
    r,url,calls,executor=engine_portal;s=read_state(r)
    s['topic_result']={'segments':[copy.deepcopy(s['result']['segments'][0])]}
    s['topic_reviews']={'0':{'status':'rendered','segment_url':'https://drive.google.com/file/d/verified_horizontal_asset/view'}}
    save_state(r,s);before=read_state(r)
    clips=r['client'].get('/api/ripped-shorts/review/'+r['token']).json()['clips']
    asset=next(c['asset_id'] for c in clips if c['format']==format)
    # Delay the existing ASGI source boundary, not a browser URL-route guess.
    started=threading.Event();release=threading.Event()
    app=r['client'].app;original=app.middleware_stack;assert original is not None
    async def media_boundary(scope,receive,send):
        if scope['type']=='http' and scope.get('path','').endswith('/clip/'+asset+'/media'):
            started.set()
            if not await asyncio.to_thread(release.wait,8):
                return await JSONResponse({'detail':'Isolated media admission deadline'},status_code=503)(scope,receive,send)
        return await original(scope,receive,send)
    monkeypatch.setattr(app,'middleware_stack',media_boundary)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        try:
            page=browser.new_page(viewport={'width':390,'height':900})
            # Local media bypasses Python route callbacks, so the independent
            # ASGI event can arrive while this thread waits for admission.
            page.route(re.compile(r'^https?://(?!127\.0\.0\.1:)'),lambda route:route.abort())
            page.goto(url,wait_until='domcontentloaded')
            if format=='16:9':page.locator('[data-review-next]').click()
            card=page.locator('.clip-card:visible');expect(card.locator(':scope > p > .pill')).to_have_text(format)
            assert started.wait(5),'Actual ASGI media request must be admitted before measuring'
            video=card.locator(':scope > video');assert video.evaluate('v=>v.readyState')==0
            expected_source=video.evaluate('v=>new URL(v.dataset.previewSrc,location.href).href')
            geometry='''v=>({height:v.getBoundingClientRect().height,width:v.getBoundingClientRect().width,
                navigation:document.querySelector('.review-navigation').getBoundingClientRect().top+scrollY,
                report:document.querySelector('#site-report summary').getBoundingClientRect().top+scrollY})'''
            initial=video.evaluate(geometry)
            release.set()
            page.wait_for_function('([v,url])=>v.currentSrc===url&&v.readyState>=HTMLMediaElement.HAVE_METADATA&&v.videoWidth>0&&v.videoHeight>0',arg=[video.element_handle(),expected_source],timeout=5000)
            actual=video.evaluate(geometry)
            # Existing live validation text can change the page below the card;
            # metadata must not resize its player or move adjacent navigation.
            print(json.dumps({'format':format,'before':initial,'after':actual,'browser_dimensions':video.evaluate('v=>[v.videoWidth,v.videoHeight]')}))
            assert all(actual[k]==initial[k] for k in ('height','width','navigation')),{'format':format,'before':initial,'after':actual}
            assert video.evaluate('v=>v.currentSrc')==expected_source
            assert video.evaluate('v=>getComputedStyle(v).objectFit')=='contain'
            assert actual['height']<=900*.48
            page.locator('#site-report summary').click()
            expect(page.locator('#site-report')).to_have_js_property('open',True)
            page.locator('#site-message').fill('Delayed metadata layout regression')
            page.get_by_role('button',name='Send website feedback').click()
            expect(page.locator('#site-report p')).to_have_text('Website feedback saved.')
            after=read_state(r)
            for key in ('result','website_clip_reviews','copy_drafts'):assert after[key]==before[key]
            assert calls==[] and executor.submit.call_count==0 and not after.get('schedule_requested_at')
        finally:
            release.set()
            browser.close()


def test_reject_reason_feedback_next_is_durable_without_scheduling(portal_server):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server;state=read_state(r);state['result']['segments'].append(copy.deepcopy(state['result']['segments'][0]));state['candidate_reviews']['1']=copy.deepcopy(state['candidate_reviews']['0']);state['website_clip_reviews']={};save_state(r,state)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':900});page.goto(url,wait_until='load')
        page.get_by_role('button',name='Reject',exact=True).first.click();page.locator('#clip-reason-existing-short-1').select_option('poor_topic');page.locator('#clip-feedback-existing-short-1').fill('The point is redundant with the stronger selected clip.')
        page.get_by_role('button',name='Save Feedback & Next',exact=True).first.click();expect(page.locator('.clip-card:visible')).to_have_attribute('data-asset','existing:short:2')
        saved=read_state(r)['website_clip_reviews']['existing:short:1'];assert saved['choice']=='reject' and saved['reason']=='poor_topic' and 'redundant' in saved['feedback']
        assert calls==[] and not read_state(r).get('schedule_requested_at');browser.close()



from test_title_cover_selection import selectable
@pytest.mark.parametrize('width',[360,390,430,1365])
def test_thumbnail_visual_frames_title_recipe_and_exact_confirmation(engine_portal,selectable,monkeypatch,tone_media,width):
    import vertical_covers,subprocess,imageio_ffmpeg
    from fastapi.responses import Response
    from playwright.sync_api import sync_playwright,expect
    r,url,calls,executor=engine_portal;_,receipt_id=selectable;before=read_state(r);seen=[]
    def generate(rid,asset,body):
        seen.append(body);state=read_state(r);state['vertical_covers'][asset]['cover_options']=body['options'];state.setdefault('cover_requests',{})[asset]=dict(status='complete',cover_options=body['options']);save_state(r,state);return 'already_available'
    monkeypatch.setattr(vertical_covers,'queue',generate)
    jpeg=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(tone_media),'-frames:v','1','-f','image2pipe','-vcodec','mjpeg','-'])
    monkeypatch.setattr(r['web'],'retained_title_cover',lambda *_:Response(jpeg,media_type='image/jpeg'))
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':width,'height':900});page.goto(url);frame=open_engine(page)
        frame.get_by_role('button',name='Cover',exact=True).click()
        expect(frame.locator('.studio-cover-frame-card img').first).to_be_visible()
        expect(frame.locator('.studio-cover-frame-card img').first).to_have_js_property('complete',True)
        expect(frame.locator('.studio-cover-frame-card img').first).not_to_have_js_property('naturalWidth',0)
        assert frame.locator('body').evaluate('()=>document.documentElement.scrollWidth<=innerWidth+1')
        assert frame.locator('.studio-cover-frame-grid').evaluate('e=>getComputedStyle(e).display')=='grid'
        assert frame.locator('.studio-cover-frame-card').first.evaluate('e=>e.getBoundingClientRect().width')<200
        frame.locator('.studio-cover-frame-card').nth(2).click();assert frame.locator('.studio-cover-frame-card').nth(2).get_attribute('aria-checked')=='true'
        frame.locator('.studio-cover-form input').fill('Independent artwork words')
        frame.locator('.studio-cover-chips [role=radio]').last.click()
        frame.locator('.studio-cover-actions button').first.click()
        expect(frame.locator('.studio-cover-stage img')).to_be_visible(timeout=10000)
        assert len(seen)==1 and seen[0]['options']['title_text']=='Independent artwork words' and seen[0]['options']['recipe']=='bold_statement'
        frame.get_by_role('button',name='Use this thumbnail',exact=True).click()
        expect(frame.locator('[role=status]').last).to_contain_text('Thumbnail selection saved',timeout=10000)
        after=read_state(r);assert after['copy_drafts'][0]['thumbnail']['receipt_id']==receipt_id
        assert after['copy_drafts'][0]['video_title']==before['copy_drafts'][0]['video_title'] and after['website_clip_reviews']==before['website_clip_reviews']
        assert calls==[] and executor.submit.call_count==0 and not after.get('schedule_requested_at');browser.close()


def test_released_source_never_replaces_playable_verified_export(portal_server,monkeypatch):
    import autoclip_project
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server;before=read_state(r)
    monkeypatch.setattr(autoclip_project,'retained_export',lambda *_:dict(drive_file_id='isolated_retained_fixture'))
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':900});errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.goto(url)
        frame=open_engine(page);video=frame.locator('video');original=video.get_attribute('src')
        frame.get_by_role('button',name='Source playback',exact=True).click()
        expect(video).to_have_attribute('src',original)
        video.evaluate('''async(v)=>{v.muted=true;await Promise.race([v.play(),new Promise((_,reject)=>setTimeout(()=>reject(Error(JSON.stringify({src:v.currentSrc,ready:v.readyState,network:v.networkState,error:v.error?.message}))),10000))])}''');page.wait_for_timeout(300);assert video.evaluate('(v)=>v.currentTime')>.1
        video.evaluate('(v)=>v.pause()');assert not errors and read_state(r)==before and not calls;browser.close()


@pytest.mark.parametrize('mode',['active','blurred'])
def test_retained_framing_mode_fits_after_mobile_resize(engine_portal,monkeypatch,mode):
    from playwright.sync_api import sync_playwright,expect
    import studio_editor
    r,url,_,executor=engine_portal;before=read_state(r);data=studio_editor.data
    monkeypatch.setattr(studio_editor,'data',lambda *a,**kw:{**data(*a,**kw),'settings':{**data(*a,**kw)['settings'],'mode':mode}})
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':1365,'height':900})
        page.goto(url);frame=open_engine(page)
        frame.locator('body').evaluate('()=>document.fonts.ready')
        for width in (360,390,430):
            page.set_viewport_size({'width':width,'height':900})
            frame.locator('body').evaluate('async()=>{for(let n=0;n<20;n++)await new Promise(requestAnimationFrame)}')
            geometry=frame.locator('.engine-mode .ac-seg').evaluate('(e)=>({width:e.clientWidth,scroll:e.scrollWidth,document:document.documentElement.scrollWidth,viewport:innerWidth,wrap:getComputedStyle(e).flexWrap,children:[...e.children].map(c=>({tag:c.tagName,cls:c.className,width:c.offsetWidth,left:c.offsetLeft,top:c.offsetTop,transform:getComputedStyle(c).transform,flex:getComputedStyle(c).flex,white:getComputedStyle(c).whiteSpace}))})')
            assert geometry['scroll']<=geometry['width']+1 and geometry['document']<=geometry['viewport']+1,__import__('json').dumps(geometry)
            for label in ('Automatic','Single speaker','Active speaker','Blurred full frame'):
                expect(frame.get_by_role('button',name=label,exact=True)).to_be_visible()
        assert read_state(r)==before and executor.submit.call_count==0
        browser.close()


@pytest.mark.parametrize('width',[360,390,430,1365])
def test_dedicated_branded_editing_workspace_preserves_gallery(engine_portal,width):
    from playwright.sync_api import sync_playwright,expect
    r,url,_,executor=engine_portal;before=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':width,'height':900})
        page.goto(url);frame=open_engine(page)
        expect(page.locator('body')).to_have_attribute('data-editor-active','1')
        expect(page.locator('.finish')).to_be_hidden()
        box=page.locator('[data-engine-frame]').bounding_box();assert box and box['width']>=width-2 and box['height']>=760
        expect(frame.get_by_text('Ripped Shorts',exact=True)).to_be_visible()
        expect(frame.locator('body')).not_to_contain_text('upstream')
        expect(frame.locator('body')).not_to_contain_text('Speech boundaries stay validated')
        expect(frame.locator('video')).to_have_attribute('src',re.compile(r'/source(?:\?|$)'))
        origin=frame.locator('body').evaluate('()=>performance.timeOrigin')
        frame.get_by_role('button',name='Return to clip',exact=True).click()
        expect(page.locator('body')).not_to_have_attribute('data-editor-active','1')
        expect(page.locator('.clip-card:visible')).to_have_attribute('data-asset','existing:short:1')
        frame=open_engine(page);assert frame.locator('body').evaluate('()=>performance.timeOrigin')==origin
        assert read_state(r)==before and executor.submit.call_count==0
        browser.close()



@pytest.mark.parametrize('failure',[False,True])
def test_clean_frame_grid_reuses_source_preparation_before_showing_images(engine_portal,selectable,monkeypatch,tone_media,failure):
    import studio_editor,studio_source,threading
    from playwright.sync_api import sync_playwright,expect
    r,url,calls,executor=engine_portal;before=read_state(r);original=studio_editor.data
    from fastapi.responses import Response
    from PIL import Image
    from io import BytesIO
    image=BytesIO();Image.new('RGB',(120,200),'green').save(image,format='JPEG')
    monkeypatch.setattr(r['web'],'retained_title_cover',lambda *_:Response(image.getvalue(),media_type='image/jpeg'))
    available=False;preparing=False;started=threading.Event();release=threading.Event();prepares=[]
    def data(*args,**kwargs):
        result=original(*args,**kwargs);result['source_url']='/source?revision=fixture' if available else None;return result
    def status(*args):return dict(status='completed' if available else 'running' if preparing else 'idle',recommended=True,version='fixture' if available else None)
    def prepare(*args,**kwargs):
        nonlocal available,preparing
        prepares.append(args);preparing=True;started.set()
        if not release.wait(10):raise ValueError('Isolated source preparation test timed out')
        preparing=False
        if failure:raise ValueError('Isolated retained-source failure')
        available=True;return dict(status='completed',version='fixture')
    monkeypatch.setattr(studio_editor,'data',data);monkeypatch.setattr(studio_source,'status',status);monkeypatch.setattr(studio_source,'prepare',prepare)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':900});page.goto(url);frame=open_engine(page)
        frame.get_by_role('button',name='Cover',exact=True).click()
        assert started.wait(5)
        expect(frame.get_by_role('status').filter(has_text='Preparing thumbnail frames')).to_be_visible()
        assert frame.locator('.studio-cover-frame-card img').count()==0
        assert len(prepares)==1
        expect(frame.locator('.studio-cover-stage img')).to_be_visible()
        expect(frame.locator('.studio-cover-stage img')).to_have_js_property('naturalWidth',120)
        release.set()
        if failure:
            expect(frame.get_by_text('Original footage is unavailable right now. Your current video and artwork are preserved.',exact=True)).to_be_visible(timeout=10000)
            assert frame.locator('.studio-cover-frame-card img').count()==0
            page.wait_for_timeout(1100);assert len(prepares)==1
            expect(frame.locator('.studio-cover-stage img')).to_be_visible()
            expect(frame.locator('.studio-cover-stage img')).to_have_js_property('naturalWidth',120)
        else:
            expect(frame.locator('.studio-cover-frame-card img').first).to_be_visible(timeout=10000)
            expect(frame.locator('.studio-cover-frame-card img').first).not_to_have_js_property('naturalWidth',0)
            assert len(prepares)==1
        assert read_state(r)==before and calls==[] and executor.submit.call_count==0
        browser.close()


@pytest.mark.parametrize('metadata_failure',[False,True])
def test_original_cover_upper_band_option_uses_existing_submission(engine_portal,monkeypatch,metadata_failure):
    from playwright.sync_api import sync_playwright,expect
    import time
    r,url,calls,executor=engine_portal;before=read_state(r);queue=Mock(return_value='cover_requested')
    monkeypatch.setattr(__import__('vertical_covers'),'queue',queue)
    import threading
    from fastapi.responses import Response
    from PIL import Image
    from io import BytesIO
    photo=BytesIO();Image.new('RGB',(120,200),'green').save(photo,format='JPEG')
    monkeypatch.setattr(r['web'],'retained_title_cover',lambda *_:Response(photo.getvalue(),media_type='image/jpeg'))
    started=threading.Event();release=threading.Event();metadata_calls=[]
    # Delay the real ASGI read boundary; newer FastAPI includes routers lazily,
    # so no assumptions about private flattened route tables are needed.
    import asyncio
    from fastapi.responses import JSONResponse
    app=r['client'].app;original=app.middleware_stack;assert original is not None
    async def metadata(scope,receive,send):
        path=scope.get('path','')
        if scope['type']=='http' and '/engine/publish/covers/' in path and '/clips/studio-' in path and not path.endswith('/file'):
            metadata_calls.append(path);started.set()
            if not await asyncio.to_thread(release.wait,8):
                return await JSONResponse({'detail':'Isolated delayed metadata deadline'},status_code=503)(scope,receive,send)
            if metadata_failure and len(metadata_calls)==1:
                return await JSONResponse({'detail':'Isolated metadata failure'},status_code=503)(scope,receive,send)
        return await original(scope,receive,send)
    monkeypatch.setattr(app,'middleware_stack',metadata)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':900});page.goto(url)
        frame=open_engine(page);frame.get_by_role('button',name='Cover',exact=True).click()
        layout=frame.get_by_role('combobox',name='Thumbnail layout',exact=True)
        assert started.wait(5)
        try:
            expect(layout).to_have_count(0)
            expect(frame.locator('.studio-cover-actions button').first).to_be_disabled()
            expect(frame.locator('.studio-cover-stage img')).to_have_js_property('naturalWidth',120)
            assert queue.call_count==0
        finally:release.set()
        if metadata_failure:
            retry=frame.get_by_role('button',name='Try thumbnail settings again',exact=True)
            expect(retry).to_be_visible();expect(layout).to_have_count(0)
            expect(frame.locator('.studio-cover-stage img')).to_have_js_property('naturalWidth',120)
            assert queue.call_count==0
            retry.click()
        expect(layout).to_have_value('overlay')
        expect(frame.locator('.studio-cover-chip')).to_have_count(5)
        layout.select_option('upper_title_band');expect(frame.locator('.studio-cover-chip')).to_have_count(0)
        frame.locator('.studio-cover-form input.ac-input').fill('Citrus Needs Drainage')
        frame.locator('.studio-cover-frame-card').first.click()
        frame.locator('.studio-cover-actions button').first.click()
        deadline=time.monotonic()+3
        while not queue.called and time.monotonic()<deadline:time.sleep(.02)
        assert queue.call_count==1
        body=queue.call_args.args[2];assert body['options']['layout']=='upper_title_band'
        assert body['options']['title_text']=='Citrus Needs Drainage'
        assert body['media_revision']==r['client'].get('/api/ripped-shorts/review/'+r['token']).json()['clips'][0]['media_revision']
        assert read_state(r)==before and calls==[] and executor.submit.call_count==0
        browser.close()
