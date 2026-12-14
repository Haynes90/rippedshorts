"""AutoClip vertical processing adapter. No intake, ASR, approval or publisher ownership."""
from __future__ import annotations
import hashlib,json,math,subprocess,tempfile,threading
from autoclip_components.runtime import _CONTEXT
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from autoclip_components import detection as detect,geometry,speaker_tracking as tracking
from autoclip_components.caption_appearance import CaptionAppearance,resolve_caption_appearance
from autoclip_components.runtime import get_ffmpeg_path
VERSION='autoclip-45eea05-ripped-v1'
MODES={'auto','single','active','blurred'}


def settings(value=None):
    value={} if value is None else value
    if not isinstance(value,dict) or set(value)-{'mode','speaker','captions','style','engine','manual_crop','caption_overrides'}:
        raise ValueError('Unsupported vertical settings')
    if value.get('engine',VERSION)!=VERSION:raise ValueError('Video settings version requires reconciliation')
    mode=value.get('mode','auto');speaker=value.get('speaker','left')
    if mode not in MODES or speaker not in {'left','right','top_left','top_right','bottom_left','bottom_right'}:raise ValueError('Choose a supported framing mode and spatial speaker')
    enabled=value.get('captions',True)
    if type(enabled) is not bool:raise ValueError('Caption toggle must be boolean')
    style=CaptionAppearance.model_validate(value.get('style') or {}).model_dump()
    result=dict(mode=mode,speaker=speaker,captions=enabled,style=style,engine=VERSION)
    crop=value.get('manual_crop')
    if crop is not None:
        if type(crop) not in (int,float) or not math.isfinite(crop) or not 0<=crop<=1:raise ValueError('Manual crop must be a finite position from zero to one')
        if mode=='blurred':raise ValueError('Manual crop is unavailable in full-frame mode')
        result['manual_crop']=float(crop)
    corrections=value.get('caption_overrides',{})
    if not isinstance(corrections,dict):raise ValueError('Caption corrections must reference measured caption identities')
    if corrections:
        if any(not isinstance(k,str) or len(k)!=24 or not isinstance(v,str) or not v.strip() or len(v)>500 for k,v in corrections.items()):raise ValueError('Invalid caption correction identity or text')
        result['caption_overrides']={k:v.strip() for k,v in sorted(corrections.items())}
    return result


def fingerprint(value):
    return hashlib.sha256(json.dumps(settings(value),sort_keys=True).encode()).hexdigest()


def speaker_regions(video,start,duration):
    """Reuse existing separator/whole-camera safeguards with AutoClip YuNet boxes."""
    import cv2
    from camera_layout import detect_regions,stable_regions
    capture=cv2.VideoCapture(str(video));observations=[];size=None
    try:
        for ratio in (.1,.5,.9):
            capture.set(cv2.CAP_PROP_POS_MSEC,(start+duration*ratio)*1000)
            ok,frame=capture.read()
            if not ok:return None
            h,w=frame.shape[:2];size=(w,h)
            with detect._detector_lock:
                _,rows=detect._detector(cv2,w,h,detect.MIN_SCORE).detect(frame)
                rows=rows.copy() if rows is not None else []
            boxes=[tuple(map(int,row[:4])) for row in rows]
            observations.append(detect_regions(frame,boxes))
        return stable_regions(observations,*size)
    finally:capture.release()


def plan(video,start,duration,options,units=()):
    import cv2
    capture=cv2.VideoCapture(str(video))
    try:
        width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:capture.release()
    if width<=0 or height<=0:raise ValueError('Source dimensions unavailable')
    base=dict(engine=VERSION,source_size=[width,height],mode=options['mode'],speaker=options['speaker'])
    if options.get('manual_crop') is not None:return {**base,'points':[dict(start=0.,crop_x=options['manual_crop'],mode='crop')],'basis':'owner_manual_crop'}
    if options['mode']=='blurred':return {**base,'points':[dict(start=0.,crop_x=.5,mode='fit')],'basis':'owner_full_frame'}
    layout=speaker_regions(video,start,duration)
    if layout and options['mode']=='single':
        cameras=[c for c in layout['regions'] if c['kind']=='camera']
        target=options['speaker'];vertical='_' in target
        chosen=[]
        for c in cameras:
            x,y,w,h=c['rect'];left=x+w/2<width/2;top=y+h/2<height/2
            if left==target.endswith('left') and (not vertical or top==target.startswith('top')):chosen.append(c)
        if len(chosen)==1:
            return {**base,'points':[dict(start=0.,crop_x=.5,mode='tile',rect=chosen[0]['rect'])],'basis':'owner_selected_verified_whole_camera','layout':layout}
        return {**base,'points':[dict(start=0.,crop_x=.5,mode='fit')],'basis':'selected_camera_ambiguous','fallback':True,'layout':layout}
    if options['mode']=='auto' and layout and len([c for c in layout['regions'] if c['kind']=='camera'])>=3:
        return {**base,'points':[dict(start=0.,crop_x=.5,mode='fit')],'basis':'multi_speaker_context_preserved','fallback':True,'layout':layout}
    fraction=geometry.window_fraction(width,height,1080,1920)
    points=[];observed_shots=[]
    with tempfile.TemporaryDirectory(prefix='ripped-framing-') as folder:
        shots=detect.split_shots(duration,detect.detect_cuts(Path(video),start,duration))
        for i,(a,b) in enumerate(shots):
            times=detect.sample_offsets(a,b)
            pairs=detect._grab_shot(Path(video),start+a,start+b,[start+t for t in times],Path(folder),str(i))
            samples=[]
            for at,pair in pairs:
                observed=detect._observe_pair(pair) if pair else None
                if observed is None:
                    samples.append(dict(offset=at-start-a,t=at,frontal=[],turned=[],wide=[]))
                else:samples.append(dict(offset=at-start-a,t=at,**observed))
            observed_shots.append((a,b,samples))
    # Preserve the upstream scene-wide binding/dominance step; do not choose a
    # different silent listener merely because a new shot begins.
    observed=[sample for _,_,samples in observed_shots for sample in samples]
    cues=[dict(start=u['start'],end=u['end'],speaker=str(u['speaker'])) for u in units
          if u.get('speaker') and u.get('speaker_verified') is True]
    binding=tracking.bind_speakers(observed,cues)
    if options['mode']=='single':
        positions=sorted(f['x'] for sample in observed for f in sample['frontal'])
        dominant=(min(positions) if options['speaker'].endswith('left') else max(positions)) if positions else None
    else:dominant=None if binding or options['mode']=='active' else tracking._dominant_talker(observed,fraction)
    for a,b,samples in observed_shots:
        points.extend(tracking.frame_observed(samples,a,b-a,fraction,cues,binding,dominant))
    if not points:points=[dict(start=0.,crop_x=.5,mode='fit')]
    points=geometry.merge_points(points)
    points=[p for p in points if 0<=float(p['start'])<duration]
    return {**base,'points':points,'basis':'autoclip_shot_face_mouth_evidence','fallback':any(p['mode']=='fit' for p in points)}


def caption_cues(units,start,end):
    cues=[];pending=[]
    for item in units:
        text=item.get('text') or item.get('word') or ''
        a,b=item.get('start'),item.get('end')
        if not isinstance(text,str) or not text.strip():continue
        if type(a) is bool or type(b) is bool:raise ValueError('Invalid caption timing')
        a,b=float(a),float(b)
        if not math.isfinite(a+b) or b<a:raise ValueError('Invalid caption timing')
        # Do not invent word timing or shorten partially included spoken units.
        if b<=start or a>=end:continue
        # These are display intervals only; retained speech timing is unchanged.
        # The immutable boundary specification independently owns speech cuts.
        a,b=max(a,start),min(b,end)
        if b==a:
            pending.append((a,text.strip()));continue
        cue_start=min([a]+[t for t,_ in pending])
        cue_text=' '.join([t for _,t in pending]+[text.strip()]);pending=[]
        cues.append((cue_start-start,b-start,cue_text))
    if pending:
        if not cues:raise ValueError('No positive measured caption interval')
        a,b,text=cues[-1];cues[-1]=(a,max(b,max(t for t,_ in pending)-start),text+' '+' '.join(t for _,t in pending))
    if any(a[0]>b[0] for a,b in zip(cues,cues[1:])):raise ValueError('Caption evidence is unordered')
    return cues


def caption_pages(cues,overrides=None):
    from autoclip_components.caption_chunks import _chunks
    pages=[]
    for group in _chunks(cues):
        start,end=group[0][0],max(c[1] for c in group)
        text=' '.join(c[2] for c in group)
        identity=hashlib.sha256(json.dumps([start,end,text],ensure_ascii=False).encode()).hexdigest()[:24]
        pages.append(dict(id=identity,start=start,end=end,text=text))
    corrections=overrides or {}
    if set(corrections)-{p['id'] for p in pages}:raise ValueError('Caption correction does not match the retained measured caption revision')
    return [{**p,'text':corrections.get(p['id'],p['text']),'original':p['text']} for p in pages]


def _clock(t):
    n=round(t*100);return f'{n//360000}:{n//6000%60:02}:{n//100%60:02}.{n%100:02}'


def caption_margin(style):
    return round(420-resolve_caption_appearance(style).position_offset_frac*1920)


def write_captions(path,cues,style,overrides=None):
    look=resolve_caption_appearance(style)
    # Common interior caption region; destination-overlay acceptance remains required.
    header='[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 0\n'
    header+='[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,OutlineColour,BackColour,Bold,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n'
    margin=caption_margin(style)
    font=look.ass_font_override or 'DejaVu Sans'
    header+=f'Style: Default,{font},{round(52*look.size_scale)},{look.ass_primary},{look.ass_outline_colour},{look.ass_back_colour},1,{look.ass_border_style},3,0,2,120,220,{margin},1\n'
    header+='[Events]\nFormat: Layer,Start,End,Style,Text\n'
    groups=caption_pages(cues,overrides)
    for group in groups:
        a,b,text=group['start'],group['end'],group['text']
        from autoclip_components.caption_chunks import _esc
        from autoclip_components.caption_layout import lines_for
        lines=lines_for(text,(1080-120-220)/(52*look.size_scale))
        safe=r'\N'.join(_esc(line) for line in lines)
        header+=f'Dialogue: 0,{_clock(a)},{_clock(b)},Default,{safe}\n'
    Path(path).write_text(header,encoding='utf-8')
    return len(groups)


_STREAM_LOCK = threading.Lock()
_STREAM_DIGESTS = {}


def review_stream(path, digest):
    """Serve a lossless compatibility copy of the old multi-shot 1080p export.

    The concat filter supplied a microsecond encoder time base. x264 signalled
    High 6.2 even for 30fps. Never change retained bytes or delivery identity.
    """
    import re
    import hashlib
    import shutil
    import logging
    with path.open('rb') as stream:
        header = stream.read(131072)
    avc = header.find(b'avc1', 64)
    if (avc < 0 or header[avc+28:avc+32] != bytes.fromhex('04380780')
            or bytes.fromhex('617663430164003e') not in header
            or not re.fullmatch('[0-9a-f]{64}',digest)):
        return path
    target = path.with_name('playback-' + digest + '.mp4')
    with _STREAM_LOCK:
        if target.is_file() and not target.is_symlink() and digest in _STREAM_DIGESTS:
            with target.open('rb') as cached:
                if hashlib.file_digest(cached,'sha256').hexdigest()==_STREAM_DIGESTS[digest]:
                    return target
        if shutil.disk_usage(path.parent).free < path.stat().st_size + 256 * 1024**2:
            return path
        try:
            # Limit stream copying to the measured concat timing fault.
            probe = subprocess.run([get_ffmpeg_path(),'-i',str(path),'-map','0:v','-c','copy',
                '-bsf:v','trace_headers','-frames:v','1','-f','null','-'],capture_output=True,timeout=15,check=True)
            if not re.search(rb'time_scale\s+[01]+ = 2000000\b',probe.stderr) or not re.search(
                    rb'num_units_in_tick\s+[01]+ = 1\b',probe.stderr):
                return path
            with tempfile.TemporaryDirectory(dir=path.parent) as directory:
                temp = Path(directory)/'stream.mp4'
                subprocess.run([get_ffmpeg_path(),'-v','error','-i',str(path),'-map','0',
                    '-c','copy','-bsf:v','h264_metadata=level=4.1:tick_rate=60/1',
                    '-movflags','+faststart',str(temp)],timeout=60,capture_output=True,check=True)
                with temp.open('rb') as check:
                    if bytes.fromhex('6176634301640029') not in check.read(131072):
                        raise ValueError('Unexpected compatibility stream header')
                with temp.open('rb') as verified:
                    checksum=hashlib.file_digest(verified,'sha256').hexdigest()
                temp.replace(target)
                _STREAM_DIGESTS[digest]=checksum
            return target
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logging.getLogger(__name__).warning('Review remux failed: %s',type(exc).__name__)
            return path


def render(video,start,duration,output,*,options=None,units=(),framing_plan=None):
    options=settings(options);video=Path(video);output=Path(output)
    if not all(math.isfinite(t) for t in (start,duration)) or start<0 or duration<=0:raise ValueError('Invalid approved interval')
    cues=caption_cues(units,start,start+duration) if options['captions'] else []
    if options['captions'] and not cues:raise ValueError('Timed caption evidence required; no retranscription started')
    proof=framing_plan or plan(video,start,duration,options,units)
    if proof.get('engine')!=VERSION:raise ValueError('Unverified framing plan version')
    points=proof['points'];graphs=[];outputs=[]
    for i,p in enumerate(points):
        a=float(p['start']);b=float(points[i+1]['start']) if i+1<len(points) else duration
        if not 0<=a<b<=duration:raise ValueError('Crop trajectory exceeds approved interval')
        label=f'p{i}';graphs.append(f'[0:v]trim=start={a}:end={b},setpts=PTS-STARTPTS[{label}]')
        if p['mode']=='tile':
            from camera_layout import blurred_full_frame
            x,y,w,h=p['rect']
            if not all(type(v) is int and v>=0 for v in (x,y,w,h)) or min(w,h)<=0:raise ValueError('Invalid camera evidence')
            graph=f'[{label}]crop={w}:{h}:{x}:{y}[tile{i}];'+blurred_full_frame(label=f'tile{i}',output=f'o{i}',suffix=f'v{i}')
        elif p['mode']=='fit':
            from camera_layout import blurred_full_frame
            graph=blurred_full_frame(label=label,output=f'o{i}',suffix=f'v{i}')
        else:
            x=float(p['crop_x'])
            if not math.isfinite(x) or not 0<=x<=1:raise ValueError('Invalid crop position')
            graph=f'[{label}]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920:(iw-ow)*{x}:0,setsar=1[o{i}]'
        graphs.append(graph);outputs.append(f'[o{i}]')
    # Multi-shot concat reports a 1/1000000 time base to x264.
    cadence = ',fps=30,format=yuv420p' if len(outputs)>1 else ''
    graphs.append(''.join(outputs)+f'concat=n={len(outputs)}:v=1:a=0{cadence}[framed]')
    with tempfile.TemporaryDirectory(prefix='ripped-captions-') as folder:
        label='framed'
        if cues:
            ass=Path(folder)/'captions.ass';event_count=write_captions(ass,cues,options['style'],options.get('caption_overrides'))
            escaped=str(ass.resolve()).replace('\\','/').replace(':',r'\:').replace("'",r"\'")
            graphs.append(f"[framed]subtitles=filename='{escaped}'[captioned]");label='captioned'
        command=[get_ffmpeg_path(),'-v','error','-y','-threads','2','-ss',str(start),'-t',str(duration),'-i',str(video),'-filter_complex_threads','2','-filter_complex',';'.join(graphs),'-map',f'[{label}]','-map','0:a:0?','-c:v','libx264','-preset','fast','-threads','2','-c:a','aac','-movflags','+faststart',str(output)]
        result=subprocess.run(command,capture_output=True,timeout=3600)
        if result.returncode:raise RuntimeError(f'FFmpeg render failed with code {result.returncode}: '+result.stderr.decode(errors='replace')[-3000:])
        if not output.is_file() or not output.stat().st_size:raise RuntimeError('FFmpeg render produced no usable vertical clip')
    proof.update(settings=options,caption_events=event_count if cues else 0,settings_revision=fingerprint({k:v for k,v in options.items() if k!='engine'}))
    output.with_suffix('.framing.json').write_text(json.dumps(proof),encoding='utf-8')
    return proof


def cover_options(value,title,duration):
    value={} if value is None else value
    if not isinstance(value,dict) or set(value)-{'frame_time','title_text','style'}:raise ValueError('Unsupported thumbnail options')
    at=value.get('frame_time',min(.5,max(0,duration-.05)));text=value.get('title_text',title);style=value.get('style','card')
    if type(at) not in (int,float) or not math.isfinite(at) or not 0<=at<duration:raise ValueError('Choose a frame within the verified clip')
    if not isinstance(text,str) or not text.strip() or len(text)>150:raise ValueError('Thumbnail title text must contain 1 to 150 characters')
    if style not in {'plain','impact','card'}:raise ValueError('Choose a supported thumbnail style')
    return dict(frame_time=float(at),title_text=text.strip(),style=style)


def cover(video,title,destination,*,options=None):
    """Title-specific cover from actual finished footage, no image provider."""
    from autoclip_components.cover_frame import extract_frame_jpeg
    if not isinstance(title,str) or not title.strip():raise ValueError('Clip title required for cover')
    with tempfile.TemporaryDirectory(prefix='ripped-cover-') as folder:
        image=Path(folder)/'frame.jpg';image.write_bytes(extract_frame_jpeg(Path(video),at_sec=(options or {}).get('frame_time',.5),max_width=1080))
        import textwrap
        text=Path(folder)/'title.txt';text.write_text('\n'.join(textwrap.wrap((options or {}).get('title_text',title),width=28)),encoding='utf-8')
        escaped=str(text.resolve()).replace(chr(92),'/').replace(':',r'\:').replace("'",r"\'")
        style=(options or {}).get('style','card')
        color='yellow' if style=='impact' else 'white';box='1' if style=='card' else '0'
        command=[get_ffmpeg_path(),'-v','error','-y','-i',str(image),'-vf',f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,drawtext=textfile='{escaped}':expansion=none:fontsize=56:fontcolor={color}:borderw=3:box={box}:boxcolor=black@0.6:x=(w-tw)/2:y=h*0.2",'-frames:v','1','-threads','2',str(destination)]
        result=subprocess.run(command,capture_output=True,timeout=30)
        if result.returncode or not Path(destination).is_file():raise RuntimeError('Title cover export failed')
    return dict(title_sha256=hashlib.sha256(title.encode()).hexdigest(),media_sha256=hashlib.sha256(Path(video).read_bytes()).hexdigest(),sha256=hashlib.sha256(Path(destination).read_bytes()).hexdigest(),engine=VERSION)
