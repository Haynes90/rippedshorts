import copy,os
from unittest.mock import Mock
import pytest
from test_portal_browser import portal_server,tone_media,editor,review
from test_finished_clip_review import read_state,save_state

pytestmark=pytest.mark.skipif(os.getenv('PORTAL_BROWSER_TESTS')!='1',reason='Dedicated browser gate')

@pytest.mark.parametrize('width',[360,390,430,1365])
def test_studio_actual_edits_drafts_combined_request_and_return(portal_server,monkeypatch,width):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server;s=read_state(r);s['result']['segments'][0]['words']=[dict(start=10+i,end=10.8+i,text=w) for i,w in enumerate(['Original','complete','thought.'])];save_state(r,s)
    original=r['client'].get('/api/ripped-shorts/review/'+r['token']+'/clip/existing:short:1/editor').json()['cues'][0]['original']
    executor=Mock();monkeypatch.setattr(r['tg'],'RENDER_EXECUTOR',executor);before=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':width,'height':900});errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
        page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('http://127.0.0.1:') else route.abort());page.goto(url,wait_until='load')
        page.locator('[data-video-editor]>summary').first.click();expect(page.locator('[data-studio-ready]')).to_be_visible()
        expect(page.get_by_label('Framing mode')).to_have_value('auto')
        dimensions=page.locator('.studio-canvas').bounding_box();assert abs(dimensions['width']/dimensions['height']-9/16)<.01
        page.get_by_label('Framing mode').select_option('single')
        page.get_by_label('Manual horizontal crop').fill('0.7')
        page.get_by_role('button',name='Burned-in captions',exact=True).click()
        page.get_by_label('Caption font',exact=True).select_option('serif');page.get_by_label('Caption size',exact=True).select_option('large');page.get_by_label('Caption color',exact=True).select_option('cinema_yellow');page.get_by_label('Caption position',exact=True).select_option('upper')
        page.get_by_text('Correct an individual caption',exact=True).click();page.get_by_label('Caption text 1').fill(original.upper())
        page.get_by_role('button',name='Undo',exact=True).click();expect(page.get_by_label('Caption text 1')).to_have_value(original)
        page.get_by_role('button',name='Redo',exact=True).click();expect(page.get_by_label('Caption text 1')).to_have_value(original.upper())
        assert read_state(r)==before and executor.submit.call_count==0
        page.get_by_role('button',name='Return to clip',exact=True).click();expect(page.locator('.clip-card:visible>video')).to_be_visible()
        page.reload(wait_until='load');page.locator('[data-video-editor]>summary').first.click();expect(page.get_by_label('Framing mode')).to_have_value('single');expect(page.get_by_label('Manual horizontal crop')).to_have_value('0.7')
        with page.expect_response(lambda response:response.url.endswith('/video-settings') and response.request.method=='POST') as submitted:
            page.get_by_role('button',name='Generate Revised Preview',exact=True).click()
        assert submitted.value.status==200
        expect(page.locator('[data-studio-status]')).to_contain_text('Revised preview requested')
        saved=read_state(r);options=saved['vertical_edits']['existing:short:1']['settings']
        assert options['manual_crop']==.7 and options['style']['font_preset']=='serif' and options['style']['position_preset']=='upper'
        assert list(options['caption_overrides'].values())==[original.upper()];assert executor.submit.call_count==1
        for name in ['result','website_clip_reviews','copy_drafts']:assert saved[name]==before[name]
        assert not saved.get('schedule_requested_at') and calls==[] and errors==[]
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        browser.close()


def test_studio_frozen_explanation_and_horizontal_isolation(portal_server):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server;s=read_state(r);s['schedule_requested_at']='fixture';save_state(r,s);before=read_state(r)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':900});page.goto(url,wait_until='load')
        page.locator('[data-video-editor]>summary').first.click();expect(page.locator('[data-studio-ready]')).to_be_visible()
        expect(page.get_by_label('Framing mode')).to_be_disabled();expect(page.get_by_role('button',name='Generate Revised Preview',exact=True)).to_be_disabled()
        expect(page.locator('.ripped-studio')).to_contain_text('Submitted media is frozen')
        assert read_state(r)==before and calls==[]
        browser.close()


from test_title_cover_selection import selectable

def test_thumbnail_frame_text_style_and_explicit_selection_use_existing_copy_save(selectable,portal_server,monkeypatch,tone_media):
    import subprocess,imageio_ffmpeg,vertical_covers
    from playwright.sync_api import sync_playwright,expect
    r,receipt_id=selectable;_,url,calls=portal_server;before=read_state(r);seen=[]
    def generate(request_id,asset,body=None):
        seen.append(body);state=read_state(r);state['vertical_covers'][asset]['cover_options']=body['options'];state.setdefault('cover_requests',{})[asset]={'status':'complete','cover_options':body['options']};save_state(r,state);return 'already_available'
    monkeypatch.setattr(vertical_covers,'queue',generate)
    jpeg=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(tone_media),'-frames:v','1','-f','image2pipe','-vcodec','mjpeg','-'])
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':900})
        page.route('**/cover',lambda route:route.fulfill(status=200,content_type='image/jpeg',body=jpeg) if route.request.method=='GET' else route.continue_())
        page.goto(url,wait_until='load');page.locator('[data-video-editor]>summary').first.click();page.get_by_role('button',name='Thumbnail',exact=True).click()
        page.get_by_label('Thumbnail frame time').fill('1.5');page.get_by_label('Thumbnail title text').fill('Independent artwork words');page.get_by_label('Thumbnail style').select_option('impact')
        page.get_by_role('button',name='Generate thumbnail',exact=True).click();expect(page.locator('[data-studio-status]')).to_contain_text('Thumbnail ready')
        assert len(seen)==1 and seen[0]['options']=={'frame_time':1.5,'title_text':'Independent artwork words','style':'impact'}
        page.wait_for_function('document.querySelector(".studio-cover").naturalWidth>0')
        page.get_by_role('button',name='Confirm this thumbnail',exact=True).click();expect(page.locator('[data-studio-status]')).to_contain_text('Thumbnail selection saved')
        after=read_state(r);assert after['copy_drafts'][0]['thumbnail']['receipt_id']==receipt_id
        assert after['copy_drafts'][0]['video_title']==before['copy_drafts'][0]['video_title'] and after['website_clip_reviews']==before['website_clip_reviews']
        assert calls==[] and not after.get('schedule_requested_at');browser.close()


def test_reject_reason_feedback_next_is_durable_without_scheduling(portal_server):
    from playwright.sync_api import sync_playwright,expect
    r,url,calls=portal_server;state=read_state(r);state['result']['segments'].append(copy.deepcopy(state['result']['segments'][0]));state['candidate_reviews']['1']=copy.deepcopy(state['candidate_reviews']['0']);state['website_clip_reviews']={};save_state(r,state)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch();page=browser.new_page(viewport={'width':390,'height':900});page.goto(url,wait_until='load')
        page.get_by_role('button',name='Reject',exact=True).first.click();page.locator('#clip-reason-existing-short-1').select_option('poor_topic');page.locator('#clip-feedback-existing-short-1').fill('The point is redundant with the stronger selected clip.')
        page.get_by_role('button',name='Save Feedback & Next',exact=True).first.click();expect(page.locator('.clip-card:visible')).to_have_attribute('data-asset','existing:short:2')
        saved=read_state(r)['website_clip_reviews']['existing:short:1'];assert saved['choice']=='reject' and saved['reason']=='poor_topic' and 'redundant' in saved['feedback']
        assert calls==[] and not read_state(r).get('schedule_requested_at');browser.close()


@pytest.mark.parametrize("brand,width",[("TDOG",390),("TCB",1365),("AGAPE_CHURCH",390),("",360)])
def test_gallery_draft_presentation_and_website_feedback(portal_server,monkeypatch,brand,width):
    from playwright.sync_api import sync_playwright,expect
    import studio_editor
    r,url,calls=portal_server
    state=read_state(r)
    state.update(show_id=brand,vid_title='')
    state['topic_result']={'segments':[copy.deepcopy(state['result']['segments'][0])]}
    state['topic_reviews']={'0':{'status':'rendered','segment_url':state['candidate_reviews']['0']['clip_url']}}
    state['result']['segments'][0]['words']=[dict(start=10,end=12,text='A caption.')]
    save_state(r,state)
    before=read_state(r)
    original=studio_editor.data
    def source(*args,**kwargs):
        data=original(*args,**kwargs)
        return dict(data,start=0,end=3,duration=3,source_url=data['media_url'],
                    points=[dict(start=0,mode='crop',crop_x=.3),dict(start=1,mode='crop',crop_x=.8)])
    monkeypatch.setattr(studio_editor,'data',source)
    with sync_playwright() as pw:
        browser=getattr(pw,os.getenv('PORTAL_BROWSER','chromium')).launch()
        page=browser.new_page(viewport={'width':width,'height':900})
        page.goto(url,wait_until='load')
        expect(page.locator('h1')).to_have_text('Untitled import')
        expect(page.locator('#progressText')).to_have_text('1 of 2 playable previews reviewed')
        expect(page.get_by_role('button',name='Add Collaborator')).to_have_count(int(brand in {'TDOG','TCB'}))
        expect(page.locator('.clip-card:visible')).to_have_count(1)
        page.locator('[data-video-editor]>summary').click()
        mode=page.get_by_label('Framing mode')
        mode.select_option('active')
        player=page.locator('.studio-canvas.draft video')
        expect(player).to_have_css('object-position','30% 50%')
        page.get_by_label('Editor playback position').fill('1.5')
        expect(player).to_have_css('object-position','80% 50%')
        mode.select_option('blurred')
        expect(player).to_have_css('object-fit','contain')
        expect(page.locator('.studio-canvas canvas')).to_be_visible()
        page.get_by_label('Speaker position').select_option('right')
        expect(mode).to_have_value('single')
        expect(player).to_have_css('object-position','86% 50%')
        page.get_by_label('Manual horizontal crop').fill('0.41')
        expect(player).to_have_css('object-position','41% 50%')
        page.get_by_role('button',name='Burned-in captions').click()
        enabled=page.get_by_label('Enable burned-in captions')
        enabled.uncheck()
        overlay=page.locator('.studio-caption')
        expect(overlay).to_have_count(0)
        enabled.check()
        expect(overlay).to_be_visible()
        bottom=overlay.evaluate('e=>e.style.bottom')
        page.get_by_label('Caption position').select_option('upper')
        assert bottom!=overlay.evaluate('e=>e.style.bottom')
        page.get_by_label('Caption color').select_option('cinema_yellow')
        expect(overlay).to_have_css('color','rgb(255, 224, 76)')
        page.get_by_text('Correct an individual caption').click()
        page.get_by_label('Caption text 1').fill('Corrected words')
        expect(overlay).to_have_text('Corrected words')
        page.get_by_role('button',name='Thumbnail',exact=True).click()
        page.get_by_label('Thumbnail frame time').fill('1.2')
        page.wait_for_function('Math.abs(document.querySelector(".studio-art video").currentTime-1.2)<.1')
        page.get_by_label('Thumbnail title text').fill('Fresh cover')
        expect(page.locator('.studio-art strong')).to_have_text('Fresh cover')
        page.get_by_role('button',name='Return to clip').click()
        page.locator('[data-review-next]').click()
        native=page.locator('.clip-card:visible')
        expect(native.locator('.pill')).to_have_text('16:9')
        expect(native.locator('[data-video-editor]')).to_have_count(0)
        expect(native.locator('[data-native-edit]')).to_be_disabled()
        expect(native.locator('[data-restart-preview]')).to_be_visible()
        expect(native.locator('[data-review-problem] summary')).to_have_text('Reject')
        expect(native.locator('[data-approve-next]')).to_have_text('Approve')
        page.locator('#site-report summary').click()
        page.locator('#site-message').fill('Test website issue')
        page.get_by_role('button',name='Send website feedback').click()
        expect(page.locator('#site-report p')).to_have_text('Website feedback saved.')
        assert read_state(r)==before and not calls
        browser.close()
