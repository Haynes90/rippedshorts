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
    if not isinstance(value,dict) or set(value)-{'mode','speaker','captions','style','engine','manual_crop','caption_overrides','caption_projection'}:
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
    if 'caption_projection' in value:
        if value['caption_projection']!=CAPTION_PROJECTION_VERSION:raise ValueError('Unknown caption projection contract')
        result['caption_projection']=value['caption_projection']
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
    """Original AutoClip speaker orchestration plus existing verified camera input contract."""
    import cv2,autoclip_engine
    capture=cv2.VideoCapture(str(video))
    try:width,height=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:capture.release()
    if min(width,height)<=0:raise ValueError('Source dimensions unavailable')
    base=dict(engine=VERSION,source_size=[width,height],mode=options['mode'],speaker=options['speaker'])
    if options.get('manual_crop') is not None:return {**base,'points':[dict(start=0.,crop_x=options['manual_crop'],mode='crop')],'basis':'owner_manual_crop'}
    if options['mode']=='blurred':return {**base,'points':[dict(start=0.,crop_x=.5,mode='fit')],'basis':'owner_full_frame'}
    layout=speaker_regions(video,start,duration)
    if layout and options['mode']=='single':
        target=options['speaker'];chosen=[]
        for camera in [c for c in layout['regions'] if c['kind']=='camera']:
            x,y,w,h=camera['rect']
            if (x+w/2<width/2)==target.endswith('left') and ('_' not in target or (y+h/2<height/2)==target.startswith('top')):chosen.append(camera)
        if len(chosen)==1:return {**base,'points':[dict(start=0.,crop_x=.5,mode='tile',rect=chosen[0]['rect'])],'basis':'owner_selected_verified_whole_camera','layout':layout}
        return {**base,'points':[dict(start=0.,crop_x=.5,mode='fit')],'basis':'selected_camera_ambiguous','fallback':True,'layout':layout}
    if options['mode']=='auto' and layout and len([c for c in layout['regions'] if c['kind']=='camera'])>=3:
        return {**base,'points':[dict(start=0.,crop_x=.5,mode='fit')],'basis':'multi_speaker_context_preserved','fallback':True,'layout':layout}
    draft=dict(id='draft',title='Verified clip',hook='',scenes=[dict(id='scene',label='Verified passage',start=start,end=start+duration,evidence='Existing timing contract')],language='source',aspect='portrait',layout='crop',subtitles=False,original_audio=True,revision=1,ripped_framing_mode=options['mode'])
    result=autoclip_engine.auto_frame(Path(video),draft)
    points=result['scenes'][0].get('crop_track') or [dict(start=0.,crop_x=.5,mode='fit')]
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


CAPTION_PROJECTION_VERSION='measured-words-v2'


class _CanonicalPointDisplay(tuple):
    """Internal display barrier; never changes canonical measured word timing."""


def measured_caption_cues(units,start,end,*,canonical_spec=None):
    """Normalize retained measured words before the original AutoClip grouping.

    Historical whole-segment projection remains a reader compatibility contract.
    This boundary never guesses where words in a partial untimed segment occur.
    """
    from boundary_specification import transcript_units,BoundaryReviewRequired
    from transcript_timing import normalize_words
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in (start,end)) or not 0<=start<end:raise ValueError('Invalid caption interval')
    source_end=max([end]+[float(u['end']) for u in units if isinstance(u,dict) and type(u.get('end')) in (int,float) and math.isfinite(u['end'])])
    canonical=bool(canonical_spec and canonical_spec.get('status')=='VALIDATED' and __import__('render_recovery').digest(units)==__import__('render_recovery').digest(canonical_spec.get('speech_units')) and (start,end)==(canonical_spec['binding']['start'],canonical_spec['binding']['end']))
    measured=[];all_rows=[]
    for index,item in enumerate(units):
        if not isinstance(item,dict):raise BoundaryReviewRequired('CAPTION_WORD_TIMING_REQUIRED',segment_index=index)
        if item.get('words'):rows=transcript_units([item],source_end)
        elif 'word' in item:rows=normalize_words([item],source_end)[0]
        else:rows=transcript_units([item],source_end)
        all_rows.extend({**row,'caption_source_index':index,'caption_word_index':wi,
            'caption_measured_word':bool(item.get('words') or 'word' in item)} for wi,row in enumerate(rows))
    for row in all_rows:
        a,b=row['start'],row['end']
        if b==a:
            if not start<=a<end:continue
        elif b<=start or a>=end:continue
        if a<start<b or a<end<b:
            category='CAPTION_BOUNDARY_RECONCILIATION_REQUIRED' if row['caption_measured_word'] else 'CAPTION_WORD_TIMING_REQUIRED'
            if not canonical:
                raise BoundaryReviewRequired(category,edge='start' if a<start<b else 'end',
                    segment_index=row['caption_source_index'],word_index=row['caption_word_index'],
                    unit_start=a,unit_end=b,cut_start=start,cut_end=end)
            row={**row,'start':max(a,start),'end':min(b,end)}  # Display only; immutable measured speech and source cuts are unchanged.
        measured.append(row)
    if measured:measured,_=normalize_words(measured,source_end)  # Validate selected chronology only; no sorting of source evidence.
    # Keep point words at the inclusive opening without inventing their duration.
    # A point at the exclusive end belongs to the following passage unless an
    # independent canonical speech contract establishes a different selection.
    cues=[];pending=[]
    for row in measured:
        a,b,text=row['start'],row['end'],row['word'].strip()
        if a==b:
            pending.append((a,text));continue
        cues.append((min([a]+[t for t,_ in pending])-start,b-start,
            ' '.join([t for _,t in pending]+[text])))
        pending=[]
    if pending:
        if cues and canonical and len(pending)==1 and start+cues[-1][1]<pending[0][0]<end:
            # A validated terminal point has no measured duration. Its display
            # may last until the immutable cut, but must not start in a prior
            # caption page. This is not new speech timing or boundary padding.
            at,text=pending[0]
            cues.append(_CanonicalPointDisplay((at-start,end-start,text)))
        else:
            if not cues or any(at>start+cues[-1][1] for at,_ in pending):raise BoundaryReviewRequired('CAPTION_POSITIVE_TIMING_REQUIRED')
            a,b,text=cues[-1];cues[-1]=(a,b,text+' '+' '.join(t for _,t in pending))
    if any(a[0]>b[0] for a,b in zip(cues,cues[1:])):raise BoundaryReviewRequired('CAPTION_TIMING_UNORDERED')
    return cues


def caption_pages(cues,overrides=None):
    from autoclip_components.caption_chunks import _chunks
    pages=[];groups=[];ordinary=[]
    for cue in cues:
        if isinstance(cue,_CanonicalPointDisplay):
            groups.extend(_chunks(ordinary));ordinary=[]
            groups.append([cue])  # Keep the original grouper from showing this point early.
        else:ordinary.append(cue)
    groups.extend(_chunks(ordinary))
    for group in groups:
        start,end=group[0][0],max(c[1] for c in group)
        text=' '.join(c[2] for c in group)
        identity=hashlib.sha256(json.dumps([start,end,text],ensure_ascii=False).encode()).hexdigest()[:24]
        page=dict(id=identity,start=start,end=end,text=text)
        if isinstance(group[0],_CanonicalPointDisplay):page['display_basis']='canonical_point_display_until_cut'
        pages.append(page)
    corrections=overrides or {}
    if set(corrections)-{p['id'] for p in pages}:raise ValueError('Caption correction does not match the retained measured caption revision')
    return [{**p,'text':corrections.get(p['id'],p['text']),'original':p['text']} for p in pages]


def projected_caption_pages(units,start,end,version,overrides=None,*,canonical_spec=None):
    """Attach measured source occurrences to original AutoClip caption grouping.

    References are migration evidence, not an alternative transcript authority.
    A legacy segment/word text mismatch remains readable but is not guessed.
    """
    import re
    from boundary_specification import transcript_units
    from transcript_timing import normalize_words
    legacy=version=='legacy-segments-v1'
    if not legacy and version!=CAPTION_PROJECTION_VERSION:raise ValueError('Unknown caption projection contract')
    pages=caption_pages(caption_cues(units,start,end) if legacy else measured_caption_cues(units,start,end,canonical_spec=canonical_spec),overrides)
    tokens=[];refs=[]
    source_end=max([end]+[float(u['end']) for u in units if isinstance(u,dict) and type(u.get('end')) in (int,float) and math.isfinite(u['end'])])
    from boundary_specification import BoundaryReviewRequired
    from transcript_timing import TranscriptTimingError
    try:
        for index,item in enumerate(units):
            a,b=item['start'],item['end']
            if legacy and (b<=start or a>=end):continue
            rows=transcript_units([item],source_end) if 'word' not in item else normalize_words([item],source_end)[0]
            for wi,row in enumerate(rows):
                a,b=row['start'],row['end']
                if not legacy and not (start<=a<end if a==b else (b>start and a<end if canonical_spec else start<=a<b<=end)):continue
                for ti,word in enumerate(row['word'].split()):
                    source_index=item.get('segment_index',index) if 'word' in item else index
                    word_index=item.get('word_index',wi) if 'word' in item else row.get('word_index')
                    tokens.append(word);refs.append([source_index,word_index,ti])
    except (BoundaryReviewRequired,TranscriptTimingError,KeyError,TypeError,ValueError):
        if legacy:return [{**p,'token_refs':None} for p in pages]
        raise
    normalize=lambda word:''.join(re.findall(r'\w+',word.casefold()))
    page_tokens=[p['original'].split() for p in pages]
    if [normalize(t) for t in tokens]!=[normalize(t) for row in page_tokens for t in row]:
        return [{**p,'token_refs':None} for p in pages]
    cursor=0;out=[]
    for page,row in zip(pages,page_tokens):
        out.append({**page,'token_refs':refs[cursor:cursor+len(row)]});cursor+=len(row)
    return out


def caption_margin(style):
    return round(420-resolve_caption_appearance(style).position_offset_frac*1920)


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
    """One original AutoClip output engine; host identities/timing stay authoritative."""
    options=settings(options);video=Path(video);output=Path(output)
    if not all(math.isfinite(t) for t in (start,duration)) or start<0 or duration<=0:raise ValueError('Invalid approved interval')
    proof=framing_plan or plan(video,start,duration,options,units)
    if proof.get('engine')!=VERSION:raise ValueError('Unverified framing plan version')
    points=proof['points'];previous=-1.
    for point in points:
        at=float(point['start'])
        if not 0<=at<duration or at<=previous:raise ValueError('Crop trajectory exceeds approved interval')
        previous=at
    canonical_spec=(_CONTEXT.get() or {}).get('caption_boundary_specification')
    pages=projected_caption_pages(units,start,start+duration,CAPTION_PROJECTION_VERSION,options.get('caption_overrides'),canonical_spec=canonical_spec) if options['captions'] else []
    if options['captions']:options['caption_projection']=CAPTION_PROJECTION_VERSION
    if options['captions'] and not pages:raise ValueError('Timed caption evidence required; no retranscription started')
    import autoclip_draft,autoclip_engine
    data=dict(start=start,end=start+duration,title='Verified clip',settings=options,points=points,cues=pages)
    draft=autoclip_draft.initial(data)
    region=next((p['rect'] for p in points if p.get('mode')=='tile'),None)
    def checkpoint():
        import render_recovery as recovery
        token=recovery._PREVIEW_LEASE.get()
        if token:autoclip_engine.check_authority(token['request_id'])
    result=autoclip_engine.render(video,draft,output,ffmpeg=get_ffmpeg_path(),ffprobe=__import__('os').getenv('FFPROBE_BINARY','ffprobe'),checkpoint=checkpoint,words=units,source_region=region)
    proof={**proof,'caption_projection':CAPTION_PROJECTION_VERSION if options['captions'] else None,'render_engine':'autoclip-original-45eea05','settings':options,'settings_revision':fingerprint(options),'caption_events':len(pages),'render_result':result}
    if any(p.get('display_basis') for p in pages):proof['caption_display']=[dict(page_id=p['id'],basis=p['display_basis'],source_start=start+p['start'],source_end=start+p['end']) for p in pages if p.get('display_basis')]
    output.with_suffix('.framing.json').write_text(json.dumps(proof),encoding='utf-8')
    return proof


def cover_options(value,title,duration):
    value={} if value is None else value
    if not isinstance(value,dict) or set(value)-{'frame_time','title_text','style','recipe','layout'}:raise ValueError('Unsupported thumbnail options')
    at=value.get('frame_time',min(.5,max(0,duration-.05)));text=value.get('title_text',title);style=value.get('style','card')
    if type(at) not in (int,float) or not math.isfinite(at) or not 0<=at<duration:raise ValueError('Choose a frame within the verified clip')
    if not isinstance(text,str) or not text.strip() or len(text)>150:raise ValueError('Thumbnail title text must contain 1 to 150 characters')
    if style not in {'plain','impact','card'}:raise ValueError('Choose a supported thumbnail style')
    recipe=value.get('recipe')
    if recipe is not None and recipe not in {'auto','photo_focus','culture_editorial','tech_question','bold_statement'}:raise ValueError('Choose an existing AutoClip cover recipe')
    layout=value.get('layout','overlay')
    if not isinstance(layout,str) or layout not in {'overlay','upper_title_band'}:raise ValueError('Choose an existing thumbnail layout')
    # Preserve historical overlay identities; the explicit new layout owns a new receipt.
    return dict(frame_time=float(at),title_text=text.strip(),style=style,**({'recipe':recipe} if recipe is not None else {}),**({'layout':layout} if layout!='overlay' else {}))


def cover(video,title,destination,*,options=None,**source_context):
    """Original local AutoClip cover engine, including historical option adaptation."""
    from autoclip_cover import render as original_cover
    configured=dict(options or {});configured.setdefault('frame_time',.5);configured.setdefault('title_text',title)
    configured.setdefault('recipe',{'plain':'photo_focus','impact':'bold_statement','card':'culture_editorial'}.get(configured.get('style'),'auto'))
    return original_cover(video,title,destination,configured,**source_context)
