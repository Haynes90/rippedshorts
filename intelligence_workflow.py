"""Bind source intelligence to the existing two format selectors and review flow."""
import json
import os

import production_intelligence as intelligence


def sentence_first(state):
    return state.get('sentence_first_version')==1 or ((state.get('review_interface')=='website' or os.getenv('RIPPED_PREVIEW_FIRST_ENABLED','false').lower()=='true')
        and str(state.get('show_id') or '').upper() in {'TCB','TDOG'} and not state.get('candidate_reviews'))


def discovery_scopes(state):
    """Use the saved hierarchy, not highlight eligibility, for source coverage."""
    mapping=saved_mapping(state)
    scopes=[]
    for topic in mapping.get('topics') or []:
        scopes.append({'id':topic['topic_id'],'kind':'topic',
            **{k:topic[k] for k in ('title','summary','start','end','first_segment','last_segment') if k in topic}})
    for position,moment in enumerate(mapping.get('episode_moments') or []):
        scopes.append({'id':'moment:'+str(position),'kind':'moment',**moment})
    # Batch existing map references to avoid one full-transcript call per topic.
    # This is a context batching size, not an editorial or candidate/output cap.
    return [{'id':'coverage:'+intelligence.identity(scopes[i:i+20]),'kind':'coverage-batch',
             'members':scopes[i:i+20]} for i in range(0,len(scopes),20)]


def discovery_context(segments, scope):
    """Keep original timed units/words and adjacent speech; never rebase timestamps.

    Unknown references fall back to the complete retained transcript. The final
    cross-topic pass always sees the complete source. No new editorial limits.
    """
    if scope.get('kind') != 'coverage-batch':
        return segments, {'source_segment_indices':list(range(len(segments))), 'full_source':True}
    selected=set()
    for member in scope.get('members',[]):
        first,last=member.get('first_segment'),member.get('last_segment')
        if type(first) is int and type(last) is int and 0<=first<=last<len(segments):
            matches=list(range(first,last+1))
        elif isinstance(member.get('start'),(int,float)) and isinstance(member.get('end'),(int,float)):
            a,b=member['start'],member['end']
            matches=[i for i,s in enumerate(segments) if float(s['start'])<b and
                     float(s.get('end',float(s['start'])+float(s.get('duration',0))))>a]
        else:
            matches=[]
        if not matches:
            return segments, {'source_segment_indices':list(range(len(segments))), 'full_source':True}
        # Adjacent retained units give the selector question/answer context;
        # sentence construction still uses the entire source for expansion.
        selected.update(range(max(0,min(matches)-2),min(len(segments),max(matches)+3)))
    indices=sorted(selected)
    if not indices:
        return segments, {'source_segment_indices':list(range(len(segments))), 'full_source':True}
    return [segments[i] for i in indices], {'source_segment_indices':indices,'full_source':False}


def replacement_candidates(state,segments,video,lane,attempted,pass_number):
    """Bounded independent discovery with existing selectors/rubrics/map/learning.

    Rejections are machine evidence, never misattributed as owner preferences.
    """
    import main, telegram_intake as tg
    from selection_specs import selector_result, highlight_framework, source_map_context
    mapping=saved_mapping(state)
    aspect='9:16' if lane=='short' else '16:9'
    learning=intelligence.learning_context(mapping['source'],aspect,mapping['topics'])
    specification=tg._configured_short_framework_prompt() if lane=='short' else highlight_framework()
    scopes=discovery_scopes(state)
    scope=scopes[pass_number-1] if pass_number<=len(scopes) else {'id':'full-source','kind':'cross-topic'}
    selected_segments,context_proof=discovery_context(segments,scope)
    selected_map=(source_map_context(mapping) if context_proof['full_source'] else
        {k:mapping[k] for k in ('map_id','source','analysis_version') if k in mapping} |
        {'coverage':scope,'source_segment_indices':context_proof['source_segment_indices']})
    brand_context=tg._brand_short_prompt(state,lane=='short')
    configuration={k:state.get(k) for k in ('show_id','show_name','workflow_type','youtube_channel_id')}
    provenance={'configuration_sha256':intelligence.identity(configuration),'configuration':configuration}
    pass_binding='discovery-pass-input:'+intelligence.identity(state['discovery_operation_id'],lane,pass_number)
    fingerprint=intelligence.identity(mapping['map_id'],scope,context_proof,specification,configuration,brand_context)
    with intelligence.database() as db:
        db.execute('BEGIN IMMEDIATE')
        from render_recovery import _get,_put,_PREVIEW_LEASE,preview_authority
        if _PREVIEW_LEASE.get() is not None:
            preview_authority(db,state['discovery_operation_id'],admission=True)
        frozen=_get(db,pass_binding,'discovery_pass_input')
        if frozen:
            if frozen['fingerprint']!=fingerprint:
                from render_recovery import PreviewConflict
                raise PreviewConflict('Discovery configuration changed; reconcile the saved pass before continuing',
                    expected_fingerprint=frozen['fingerprint'],observed_fingerprint=fingerprint)
            learning=frozen['learning']
            peers=frozen.get('qualified_passages',[])
            recipe=frozen.get('recipe','sentence-first-v3')
        else:
            from render_recovery import editorial_peers
            peers=editorial_peers(state['discovery_operation_id'],state,lane)
            recipe='sentence-first-diversity-v4'
            _put(db,'discovery_pass_input',pass_binding,dict(fingerprint=fingerprint,learning=learning,
                qualified_passages=peers,recipe=recipe))
    context=(specification+'\nCURRENT OWNER WORKFLOW: Analyze both formats concurrently; only presentation and approval wait for Shorts confirmation. Retain all editorial and timing requirements from the specification.\nCONFIGURED SOURCE CONTEXT:\n'+intelligence.encoded(configuration)+'\n'+brand_context
        +'\nCOVERAGE FOCUS (context may extend outside this scope; do not require highlight eligibility):\n'+intelligence.encoded(scope)
        +'\nSHARED VERIFIED SOURCE MAP:\n'+intelligence.encoded(selected_map)
        +intelligence.learning_prompt(learning)+'\nMACHINE ATTEMPTS (not owner rejections):\n'+intelligence.encoded(attempted)
        +'\nEXISTING VERIFIED SAME-FORMAT PASSAGES (final media, not approvals):\n'+intelligence.encoded(peers)
        +'\nFind other worthwhile complete spoken passages in the supplied coverage. Disjoint transcript ranges are separate excerpts, never adjacent speech. Include necessary questions, setup, responses and payoffs. Returning subjects are allowed; do not duplicate successful or editorially rejected passages. Technical holds are not editorial rejection. Quality over silence and quantity. No quota. Timestamps are provisional until sentence/context/acoustic construction validates them. Never invent speech or timing. Return no suggestions if none meet the approved rubric.')
    key='sentence-discovery-v3:'+intelligence.identity(state['discovery_operation_id'],mapping['map_id'],aspect,pass_number,scope,context_proof,specification,configuration,brand_context,intelligence.identity(learning))
    if recipe=='sentence-first-diversity-v4':
        key='sentence-discovery-v4:'+intelligence.identity(key,peers)
    def analyze():
        import time
        started=time.monotonic()
        from render_recovery import _PREVIEW_LEASE,preview_authority
        if _PREVIEW_LEASE.get() is not None:
            with intelligence.database() as db:
                preview_authority(db,state['discovery_operation_id'],admission=True)
        if lane=='short':
            from selection_specs import source_selector_segments
            result=selector_result(main.call_openai_for_clips(source_selector_segments(selected_segments,mapping['source']),context))
        else:
            # A completed provider response survives deterministic local failure.
            with intelligence.database() as db:
                saved_response=_get(db,key+':response','selector_response')
            if saved_response:
                if any(saved_response.get(k)!=v for k,v in dict(request_id=state['discovery_operation_id'],lane=lane,pass_number=pass_number,scope_id=scope['id']).items()):
                    from render_recovery import PreviewConflict
                    raise PreviewConflict('Saved selector response binding changed')
                from selection_specs import CandidateList
                suggestions=CandidateList(saved_response['suggestions'],saved_response.get('candidate_errors',[]))
            else:
                suggestions=tg._topic_break_suggestions(selected_segments,intelligence_context=context)
            # Preserve successful provider output before local numeric/range
            # construction, so a local failure is not confused with a timeout.
            intelligence.record('selector_response',key+':response',dict(
                request_id=state['discovery_operation_id'],lane=lane,pass_number=pass_number,
                scope_id=scope['id'],suggestions=list(suggestions),candidate_errors=getattr(suggestions,'candidate_errors',[])))
            built=tg._build_contiguous_topic_segments(selected_segments,suggestions,minimum_seconds=180)
            result={'segments':list(built),'candidate_errors':getattr(built,'candidate_errors',[])}
        result=selector_result(result,expected_identity={k:v for k,v in {
            'source_video_id':mapping['source'].get('source_video_id'),
            'video_id':mapping['source'].get('source_video_id')}.items() if v})
        result['discovery_complete']=not result.get('candidate_errors')
        if not context_proof['full_source']:
            supplied=set(context_proof['source_segment_indices']);valid=[];outside=[]
            for clip in result.get('segments') or []:
                included={i for i,s in enumerate(segments) if float(s['start'])<float(clip['end']) and
                    float(s.get('end',float(s['start'])+float(s.get('duration',0))))>float(clip['start'])}
                if included and included<=supplied:
                    valid.append(clip)
                else:
                    outside.append({'candidate':clip,'category':'OUTSIDE_SUPPLIED_DISCOVERY_CONTEXT'})
            result['segments']=valid
            result['context_holds']=outside  # Retained cache evidence, never owner rejection.
        from source_ingestion import select_non_overlapping
        result['segments']=select_non_overlapping(result['segments'],limit=len(result['segments']),allow_overlap=False)
        result=intelligence.rank_with_evidence(result,learning)
        for clip in result.get('segments') or []:
            clip['candidate_id']='sentence-'+intelligence.identity(key,clip.get('candidate_id'),clip['start'],clip['end'])
            clip['selection_provenance']={**(clip.get('selection_provenance') or {}),
                'discovery_recipe':'sentence-first-v3','discovery_id':key,'coverage_scope':scope,'transcript_context':context_proof,**provenance,
                'map_id':mapping['map_id'],'rubric_sha256':__import__('hashlib').sha256(specification.encode()).hexdigest(),
                'specification':(__import__('selection_specs').short_framework_provenance(specification) if lane=='short' else __import__('selection_specs').framework_provenance()),
                'attempted_intervals':len(attempted),'learning_examples':len(learning.get('examples') or [])}
        result=intelligence.candidate_records(mapping,aspect,result,learning)
        result['execution_evidence']={'elapsed_seconds':round(time.monotonic()-started,3),
            'source_segments':len(segments),'supplied_segments':len(selected_segments),
            'context_characters':len(context),'scope_id':scope['id'],
            'provider_usage':(result.get('selection_provenance') or {}).get('provider_usage') or
                next(((c.get('selection_provenance') or {}).get('provider_usage')
                     for c in result.get('segments',[]) if (c.get('selection_provenance') or {}).get('provider_usage')),None)}
        return result
    from render_recovery import preview_cached_analysis
    return preview_cached_analysis(state.get('discovery_operation_id'),key,analyze)


def prepare(state, segments):
    source = {'brand_id': str(state.get('show_id') or '').upper(), 'show_id': state.get('show_id'),
              'source_video_id': (state.get('parsed') or {}).get('video_id'),
              'source_channel_id': state.get('youtube_channel_id'), 'title': state.get('vid_title'),
              **{k:state.get(k) for k in ('show_name','workflow_type')},
              'transcript_artifact': (state.get('source_validation') or {}).get('transcript_file_id')}
    # Import existing scoped review decisions into the additive ledger once per revision;
    # never edit, reset or supersede the original request records.
    with intelligence.database() as db:
        table=db.execute("SELECT name FROM sqlite_master WHERE name='telegram_requests'").fetchone()
        rows=db.execute('SELECT request_id,state_json FROM telegram_requests ORDER BY updated_at DESC LIMIT 100').fetchall() if table else []
    for row in rows:
        prior=json.loads(row['state_json'])
        if prior.get('show_id')==source['brand_id']:
            intelligence.feedback_snapshot(row['request_id'],prior)
    from hierarchical_intelligence import mapping as hierarchical_mapping
    mapping = hierarchical_mapping(source, segments)
    return mapping


def analyze_highlights(mapping, segments, video, *, drafts=False):
    import telegram_intake as tg
    context = intelligence.learning_context(mapping['source'], '16:9', mapping['topics'])
    from selection_specs import highlight_framework
    specification=highlight_framework()
    brand_context = tg._brand_short_prompt(mapping['source'],False)
    prompt = specification+'\nCURRENT OWNER WORKFLOW: Analyze both formats concurrently; only presentation and approval wait for Shorts confirmation. Retain all editorial and timing requirements from the specification.\nSHARED FULL-SOURCE TOPIC MAP:\n'+intelligence.encoded(mapping)+intelligence.learning_prompt(context)
    configuration={k:mapping['source'].get(k) for k in ('show_id','show_name','workflow_type','source_channel_id')}
    prompt += '\nCONFIGURED SOURCE CONTEXT: '+intelligence.encoded(configuration)
    prompt += '\nSHOW CONTEXT: '+brand_context+'\nDiscover valuable tangents and unusual moments throughout the source, including outside major topics. Never force a quota. Select focused topic arcs (for example a substantive seed-saving technique), not entire chapters by default. Preserve complete conversational context and the established minimum 180 seconds; no arbitrary maximum.'
    def analyze():
        suggestions = tg._topic_break_suggestions(segments, intelligence_context=prompt)
        proposals = tg._build_contiguous_topic_segments(segments, suggestions)
        topics = proposals if drafts else tg._preflight_candidates(video, proposals)
        if not topics:
            suggestions = tg._topic_break_suggestions(segments, semantic_fallback=True, intelligence_context=prompt)
            proposals = tg._build_contiguous_topic_segments(segments, suggestions, minimum_seconds=180)
            topics = proposals if drafts else tg._preflight_candidates(video, proposals)
        result = intelligence.rank_with_evidence({'segments':topics,'candidate_errors':getattr(proposals,'candidate_errors',[]),
            'discovery_complete':not getattr(proposals,'candidate_errors',[]),'selection':'shared_full_source_map'}, context)
        from selection_specs import framework_provenance
        result['selection_provenance']={'specification_sha256':__import__('hashlib').sha256(specification.encode()).hexdigest(), 'specification':framework_provenance(),
            'configuration':configuration,'configuration_sha256':intelligence.identity(configuration)}
        result['segments'].sort(key=lambda c:c['start'])
        return intelligence.candidate_records(mapping, '16:9', result, context)
    # Freeze the completed lane for this unchanged source/specification. New
    # feedback applies to future sources, not a silent rerun of this batch.
    return intelligence.cached_analysis(mapping['map_id']+':16:9:'+intelligence.identity(os.getenv('OPENAI_MODEL'), specification, brand_context, configuration, mapping.get('analysis_version'), 'sentence-first-v1' if drafts else 'minimum-180-v2'), analyze)


def start(state, segments, video, short_prompt):
    import main
    import telegram_intake as tg
    mapping = prepare(state, segments)
    context = intelligence.learning_context(mapping['source'], '9:16', mapping['topics'])
    configuration={k:state.get(k) for k in ('show_id','show_name','workflow_type','youtube_channel_id')}
    prompt = short_prompt+'\nCONFIGURED SOURCE CONTEXT:\n'+intelligence.encoded(configuration)+'\nSHARED FULL-SOURCE TOPIC MAP:\n'+intelligence.encoded(mapping)+intelligence.learning_prompt(context)
    prompt += '\nSENTENCE-LEVEL CLIP FARMING: Examine the full transcript for strong individual explanations, funny exchanges, useful statements and complete question-answer moments. Expand verified boundaries for complete thoughts, setup, context and payoff. Sentence punctuation alone is not acoustic evidence. Do not constrain clips to chapter/topic boundaries or force quotas; returning topics and cross-topic exchanges are eligible. Preserve the approved rubric and speech-boundary validation.'
    def short():
        def analyze():
            # Existing semantic and exact transcript-boundary validation is retained.
            from selection_specs import selector_result,source_selector_segments
            provider_segments=source_selector_segments(segments,mapping['source'])
            from source_ingestion import select_non_overlapping
            try:
                response=main.call_openai_for_clips(provider_segments, prompt)
            except RuntimeError as exc:
                if str(exc).startswith('OpenAI response was not valid JSON:'):
                    raise ValueError('Shorts response failed JSON validation') from None
                raise  # authentication/provider failures must not be disguised as editorial rejection
            result = (selector_result(response) if sentence_first(state) else
                      tg.validate_complete_candidates(selector_result(response), segments, maximum=None))
            result['selection_provenance'] = {**(result.get('selection_provenance') or {}),
                **intelligence.prompt_evidence(main.OPENAI_MODEL, main.openai_clip_prompt(provider_segments,prompt), '9:16')}
            result['selection_provenance']['specification_sha256'] = __import__('hashlib').sha256(short_prompt.encode()).hexdigest()
            from selection_specs import short_framework_provenance
            result['selection_provenance'].update(specification=short_framework_provenance(short_prompt),
                configuration=configuration,configuration_sha256=intelligence.identity(configuration))
            result['segments']=select_non_overlapping(result['segments'],limit=len(result['segments']),allow_overlap=False)
            result = intelligence.rank_with_evidence(result, context)
            return intelligence.candidate_records(mapping, '9:16', result, context)
        revision=(intelligence.identity(main.OPENAI_MODEL,prompt,'sentence-first-v1') if sentence_first(state)
                  else intelligence.identity(main.OPENAI_MODEL,prompt))
        return intelligence.cached_analysis(mapping['map_id']+':9:16:'+revision, analyze)
    futures = intelligence.parallel_analyses(short, lambda: analyze_highlights(mapping, segments, video, drafts=sentence_first(state)))
    state['source_intelligence'] = {'map_id': mapping['map_id'], 'analysis_id': mapping['analysis_id'],
                                  'version': intelligence.VERSION}
    # The independent highlight result is in SQLite, never merged over live review state.
    return futures['9:16'], mapping


def shorts_for_review(state, future, segments, video):
    """Expose a valid sibling without retrying or approving a rejected format."""
    try:
        return future.result()
    except ValueError as exc:
        if (getattr(exc,'operational_failure',None) or {}).get('category')=='AUTHENTICATION_FAILED':
            raise
        if ':9:16:' not in str(getattr(exc,'analysis_id','')):
            raise
        highlights=prepared_highlights(state,segments,video)
        if not highlights.get('segments'):
            raise exc
        state['topic_result']=highlights
        state['format_failures']={**state.get('format_failures',{}),'9:16':{
            'analysis_id':exc.analysis_id,'category':'FORMAT_VALIDATION_FAILED',
            'status':'held','retry_requires_owner':True}}
        return {'segments':[], 'format_failure':state['format_failures']['9:16']}


def prepared_highlights(state, segments, video):
    # Completed editorial decisions stay frozen when preview mode is enabled.
    saved=state.get('topic_result')
    if isinstance(saved,dict) and isinstance(saved.get('segments'),list):
        return saved
    mapping=saved_mapping(state)
    with intelligence.database() as db:
        cached=db.execute("SELECT result FROM source_analyses WHERE status='PASSED' AND analysis_id LIKE ?",
                          (mapping['map_id']+':16:9:%',)).fetchall()
    if len(cached)>1:
        raise ValueError('Multiple saved highlight revisions require reconciliation')
    if cached:
        saved=json.loads(cached[0]['result'])
        if not isinstance(saved,dict) or not isinstance(saved.get('segments'),list):
            raise ValueError('Saved highlight candidates are invalid')
        return saved
    return analyze_highlights(mapping, segments, video, drafts=sentence_first(state))


def saved_mapping(state):
    from production_intelligence import database
    key = state['source_intelligence']['map_id']
    with database() as db:
        source = db.execute('SELECT payload FROM intelligence_records WHERE record_id=? AND kind=?', (key,'source')).fetchone()
        rows = db.execute("SELECT payload FROM intelligence_records WHERE kind='topic'").fetchall()
    if not source:
        raise ValueError('Saved source map is unavailable; retain existing selections')
    mapping = json.loads(source['payload'])
    mapping['topics'] = [json.loads(r['payload']) for r in rows if json.loads(r['payload']).get('map_id') == key]
    return mapping


def observe(request_id, state):
    """SQLite first. Sheets errors are retained and retried on subsequent progress."""
    if not str(state.get('show_id') or '').strip():
        return
    intelligence.feedback_snapshot(request_id, state)


def sync():
    from google_sheets import sheets_service
    sheet = (os.getenv('RIPPED_SHORTS_LOG_SHEET_ID') or os.getenv('PODCAST_SHEET_ID') or '14VruBxjaaE9DyPSdBidMeuPHew3nHUC5sRNGXtLCsis').strip()
    if not sheet:
        return
    return intelligence.sync_sheets(sheets_service(), sheet)


