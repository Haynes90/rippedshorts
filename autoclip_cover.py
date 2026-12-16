import hashlib,importlib,subprocess
from pathlib import Path
from autoclip_components.engine_imports import install,PREFIX
def render(video,title,destination,options):
    install();cb=importlib.import_module(PREFIX+'.services.cover_brief')
    from autoclip_components.runtime import get_ffmpeg_path
    frame=subprocess.check_output([get_ffmpeg_path(),'-v','error','-ss',str(options['frame_time']),'-i',str(video),'-frames:v','1','-f','image2pipe','-vcodec','mjpeg','-'],timeout=45)
    opts=cb.Options(recipe=options.get('recipe','auto'),mode='crop_grade_text_only',frame_time=options['frame_time'])
    brief=cb.plan(frame,title=options['title_text'],strategy='youtube_short',size=(1080,1920),origin={'kind':'verified_output','source_timestamp_sec':options['frame_time']},options=opts,locked=True)
    if brief.status!='ready':raise ValueError('Local cover construction is not ready')
    image,typesetting=cb.render(frame,brief)
    Path(destination).write_bytes(image)
    return dict(title_sha256=hashlib.sha256(title.encode()).hexdigest(),media_sha256=hashlib.file_digest(Path(video).open('rb'),'sha256').hexdigest(),sha256=hashlib.file_digest(Path(destination).open('rb'),'sha256').hexdigest(),engine='autoclip-45eea05-original-cover',recipe=brief.design['recipe'])
