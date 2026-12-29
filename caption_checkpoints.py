"""Resolve durable copy without letting generated snapshots erase human edits."""
from datetime import datetime, timezone
import hashlib
import json
import re
import secrets


def complete_post(draft):
    if draft.get('post_editor_version') == 1:
        return str(draft.get('post_text') or '')
    field = 'social_caption' if draft.get('asset_type') == '9:16_SHORT' or (not draft.get('asset_type') and draft.get('social_caption')) else 'video_description'
    text = str(draft.get(field) or '')
    present = {tag.casefold() for tag in re.findall(r'(?<!\w)#\w+', text, re.UNICODE)}
    missing = []
    for tag in re.findall(r'(?<!\w)#\w+', str(draft.get('hashtags') or ''), re.UNICODE):
        if tag.casefold() not in present:
            missing.append(tag); present.add(tag.casefold())
    return text + ('\n\n' if text and missing else '') + ' '.join(missing)


def editor_revision(draft):
    values = [draft.get(k) for k in ('asset_id','social_caption','video_title','video_description','hashtags','post_text','post_editor_version','web_review_saved_at','copy_status','editorial_hold')]
    if 'thumbnail' in draft:values.extend([draft.get('thumbnail'),draft.get('thumbnail_enabled')])
    if draft.get('instagram_reel_mode', 'REGULAR') != 'REGULAR':values.append({'instagram_reel_mode':draft['instagram_reel_mode']})
    return hashlib.sha256(json.dumps(values,ensure_ascii=False).encode()).hexdigest()


def reel_policy_revision(state):
    """Compare project settings and saved copy atomically, without a new authority."""
    values = [state.get('instagram_reel_policy'), state.get('copy_drafts'),
              state.get('schedule_master')]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def assign_reel_modes(state):
    """Append stable project-local slots; never revise saved or submitted copy."""
    from batch_progress import copy_frozen
    policy = state.get('instagram_reel_policy') or {}
    if policy.get('version') != 1 or policy.get('mode') not in {'ALTERNATE', 'RANDOM'}:
        return
    assignments = policy.setdefault('assignments', {})
    overrides = policy.setdefault('overrides', {})
    drafts = [d for d in state.get('copy_drafts') or []
              if d.get('asset_type') == '9:16_SHORT' and d.get('asset_id')]
    # Existing assignments are immutable. New clips append, even if discovered
    # with an earlier historical number; overrides still consume their own slot.
    def order(draft):
        suffix = str(draft['asset_id']).rsplit(':', 1)[-1]
        return (int(suffix) if suffix.isdigit() else 0, str(draft['asset_id']))

    for draft in sorted(drafts, key=order):
        asset = draft['asset_id']
        if asset in assignments:
            continue
        slot = len(assignments)
        assignments[asset] = slot
        if (copy_frozen(state, asset) or draft.get('web_review_saved_at')
                or draft.get('user_edited') or draft.get('copy_status') in {'approved', 'edited'}
                or 'instagram_reel_mode' in draft):
            overrides[asset] = draft.get('instagram_reel_mode', 'REGULAR')
            continue
        if policy['mode'] == 'RANDOM':
            policy.setdefault('random_modes', {})[asset] = secrets.choice(('TRIAL', 'REGULAR'))
        if automatic_reel_mode(state, asset) == 'TRIAL':
            draft['instagram_reel_mode'] = 'TRIAL'
        else:
            draft.pop('instagram_reel_mode', None)


def automatic_reel_mode(state, asset_id):
    policy = state.get('instagram_reel_policy') or {}
    chosen = (policy.get('random_modes') or {}).get(asset_id)
    if chosen in ('TRIAL', 'REGULAR'):
        return chosen
    slot = (policy.get('assignments') or {}).get(asset_id)
    return 'TRIAL' if isinstance(slot, int) and slot % 2 == 0 else 'REGULAR'


def missing_copy_fields(draft):
    """Technical completeness only; never infer editorial approval from text."""
    missing = []
    if not complete_post(draft).strip():
        missing.append('caption' if draft.get('asset_type') == '9:16_SHORT' else 'description')
    if draft.get('asset_type') in {'9:16_SHORT', '16:9_HIGHLIGHT'} and not str(draft.get('video_title') or '').strip():
        missing.append('video title')
    return missing


def transport_copy(asset, draft=None):
    """The single editor already includes its hashtags; never append them twice."""
    draft = draft or asset
    result=dict(asset)
    mode = draft.get('instagram_reel_mode', 'REGULAR')
    if mode not in {'REGULAR', 'TRIAL'}:
        raise ValueError('Invalid Instagram Reel mode')
    if mode == 'TRIAL':result['instagram_reel_mode'] = mode
    else:result.pop('instagram_reel_mode', None)
    if draft.get('thumbnail_enabled') and draft.get('thumbnail'):
        result.update(thumbnail=draft['thumbnail'],media_revision=draft['thumbnail']['media_revision'])
    else:result.pop('thumbnail',None)
    if draft.get('post_editor_version') != 1:
        return result
    field = 'social_caption' if draft.get('asset_type') == '9:16_SHORT' else 'video_description'
    return {**result, field:complete_post(draft), 'hashtags':'',
            'post_editor_version':1, 'post_text':complete_post(draft),
            'video_title':draft.get('video_title', asset.get('video_title',''))}


def _recorded_time(value):
    try:
        parsed = datetime.fromisoformat(str(value or "").strip().replace("Z", "+00:00"))
        return parsed.replace(tzinfo=parsed.tzinfo or timezone.utc).timestamp()
    except (ValueError, TypeError, OverflowError):
        return float("-inf")


def caption_checkpoints(rows, request_id):
    result, ranks = {}, {}
    fields = (
        ("social_caption", "final_caption", "ai_caption"),
        ("video_title", "final_title", "ai_title"),
        ("video_description", "final_description", "ai_description"),
        ("hashtags", "hashtags", None),
    )
    for index, row in enumerate(rows):
        if str(row.get("request_id") or "").strip() != str(request_id).strip():
            continue
        asset_id = str(row.get("asset_id") or "").strip()
        decision = str(row.get("decision") or "").strip().upper()
        if not asset_id or decision not in {"", "EDITED", "ACCEPTED"}:
            continue
        for target, final_field, ai_field in fields:
            value = str(row.get(final_field) or "")
            if not value.strip():
                continue
            ai = str(row.get(ai_field) or "") if ai_field else ""
            human = decision == "EDITED" or bool(ai.strip() and value.strip() != ai.strip())
            rank = (human, _recorded_time(row.get("recorded_at")), index)
            key = (asset_id, target)
            if key not in ranks or rank > ranks[key]:
                ranks[key] = rank
                result.setdefault(asset_id, {})[target] = value
                result[asset_id]["copy_source"] = "CAPTION_LEARNING_CHECKPOINT"
    return result
