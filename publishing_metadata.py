"""Narrow current-owner metadata amendments; original submission stays immutable."""
import hashlib
import hmac
import json
import re
from datetime import datetime, timezone


def canonical(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def state_revision(state):
    return fingerprint({k:state.get(k) for k in ("parsed","copy_drafts","creator_approval","schedule_master","result","topic_result","candidate_reviews","topic_reviews","website_clip_reviews","source_validation","transcript_evidence","publishing_metadata_corrections")})


def sign(record,secret):
    if not secret:
        raise ValueError("Metadata service authorization is unavailable")
    return hmac.new(secret.encode(),canonical(record).encode(),hashlib.sha256).hexdigest()


def prepare(request_id,state,original_creators,assets,source_revision,body):
    """Validate one exact metadata-only operation without mutating the input."""
    allowed={"operation_id","kind","source_video_id","expected_state_revision","source_revision",
             "expected_amendment_revision","authorization_ref","changes","creator_approval"}
    if not isinstance(body,dict) or set(body)-allowed:
        raise ValueError("Unsupported metadata correction fields")
    op=body.get("operation_id")
    if not isinstance(op,str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,100}",op):
        raise ValueError("A bounded metadata operation identity is required")
    request_hash=fingerprint(body)
    history=state.get("publishing_metadata_corrections") or []
    if (not isinstance(history,list) or any(not isinstance(p,dict) or not isinstance(p.get("record"),dict)
            or not isinstance(p["record"].get("operation_id"),str) or not isinstance(p.get("request_hash"),str) for p in history)):
        raise ValueError("Source metadata journal requires reconciliation")
    for previous in history:
        if previous["record"]["operation_id"]==op:
            if previous["request_hash"]!=request_hash:
                raise ValueError("Metadata operation identity conflicts with saved work")
            return previous
    if body.get("expected_state_revision")!=state_revision(state):
        raise ValueError("Source metadata changed; reconcile before correction")
    if (body.get("expected_amendment_revision")!=len(history)
            or type(body.get("expected_amendment_revision")) is not int):
        raise ValueError("Metadata amendment revision changed")
    video=str((state.get("parsed") or {}).get("video_id") or "")
    if not video or body.get("source_video_id")!=video or body.get("source_revision")!=source_revision:
        raise ValueError("Source or original handoff revision conflicts")
    auth=body.get("authorization_ref")
    if not isinstance(auth,str) or not 16<=len(auth)<=200:
        raise ValueError("Current delegated owner authorization must be recorded")
    record=dict(schema_version=1,operation_id=op,kind=body.get("kind"),request_id=request_id,
        source_video_id=video,source_revision=source_revision,source_state_revision=state_revision(state),
        amendment_revision=len(history)+1,approved_at=datetime.now(timezone.utc).isoformat(),
        actor="owner-delegated:metadata-operator",authorization_ref=auth)
    if record["kind"]=="youtube_title":
        if "creator_approval" in body:
            raise ValueError("Title and creator corrections are separate operations")
        changes=body.get("changes")
        if not isinstance(changes,list) or not 1<=len(changes)<=50:
            raise ValueError("Choose a bounded set of existing Shorts")
        source_assets={a["asset_id"]:a for a in assets}
        drafts={a.get("asset_id"):a for a in state.get("copy_drafts") or []}
        seen=set();result=[]
        for change in changes:
            if not isinstance(change,dict) or set(change)!={"asset_id","transcript_sha256","original_title","title"}:
                raise ValueError("Only a transcript-bound title correction is permitted")
            aid=change["asset_id"]
            if not isinstance(aid,str) or len(aid)>200 or not isinstance(change["original_title"],str):
                raise ValueError("Invalid metadata asset identity or title")
            asset=source_assets.get(aid);draft=drafts.get(aid)
            if aid in seen or not asset or not draft or not aid.startswith(request_id+":short:"):
                raise ValueError("Choose one existing Short from this source")
            seen.add(aid)
            text=str(asset.get("transcript") or "")
            if not text.strip() or hashlib.sha256(text.encode()).hexdigest()!=change["transcript_sha256"]:
                raise ValueError("Canonical clip transcript changed")
            title=change["title"]
            if not isinstance(title,str) or not title.strip() or title!=title.strip() or len(title)>100:
                raise ValueError("A complete YouTube title of at most 100 characters is required")
            old=str(draft.get("video_title") or "")
            for previous in history:
                for saved in previous["record"].get("changes",[]):
                    if saved["asset_id"]==aid:old=saved["title"]
            if change["original_title"]!=old:
                raise ValueError("Current publishing title changed")
            result.append(dict(change))
        record["changes"]=result
    elif record["kind"]=="instagram_collaborators":
        if "changes" in body or not original_creators:
            raise ValueError("Creator-only correction requires original source approval")
        new=body.get("creator_approval")
        old=original_creators
        for previous in history:
            if previous["record"]["kind"]=="instagram_collaborators":old=previous["record"]["creator_approval"]
        batch_fields={"request_id","brand_id","source_video_id","source_channel_id","scope","approved_by","approved_at","approval_revision","creators"}
        if (not isinstance(new,dict) or set(new)!=batch_fields
                or old.get("request_id")!=request_id or old.get("source_video_id")!=video
                or any(new.get(k)!=old.get(k) for k in ("request_id","brand_id","source_video_id","source_channel_id","scope"))):
            raise ValueError("Creator correction must retain the same source identity")
        if type(new.get("approval_revision")) is not int or new.get("approval_revision")!=old.get("approval_revision",0)+1:
            raise ValueError("Creator approval revision changed")
        entries=new.get("creators")
        if not isinstance(entries,list) or not entries or len(entries)>30:
            raise ValueError("Invalid current creator choices")
        handles=[];invitees=[]
        for person in entries:
            person_fields={"creator_id","display_name","instagram_handle","intent","verification_status","recurring_host","source_association_confirmed","standing_invite_authorized"}
            if (not isinstance(person,dict) or set(person)!=person_fields
                    or any(type(person[k]) is not bool for k in ("recurring_host","source_association_confirmed","standing_invite_authorized"))):
                raise ValueError("Invalid creator identity")
            handle=person.get("instagram_handle")
            if (not isinstance(handle,str) or not re.fullmatch(r"[a-z0-9_](?:[a-z0-9._]{0,28}[a-z0-9_])?",handle)
                    or ".." in handle or not person.get("display_name") or person.get("intent") not in {"invite","mention","none"}):
                raise ValueError("Confirm a normalized creator handle and explicit choice")
            if (person.get("creator_id")!=hashlib.sha256(handle.encode()).hexdigest()[:24]
                    or person.get("verification_status")!="human_confirmed"
                    or not isinstance(person["display_name"],str) or len(person["display_name"])>120):
                raise ValueError("Current confirmed creator identity is required")
            handles.append(handle)
            if person["intent"]=="invite":invitees.append(handle)
        old_handles={p["instagram_handle"] for p in old["creators"]}
        if any(not p["source_association_confirmed"] or p["recurring_host"] or p["standing_invite_authorized"]
               for p in entries if p["instagram_handle"] not in old_handles):
            raise ValueError("Confirm this source association without granting standing invitations")
        current_by_handle={p["instagram_handle"]:p for p in entries}
        if any(current_by_handle.get(p["instagram_handle"])!=p for p in old["creators"]):
            raise ValueError("Preserve all existing creator choices and identity fields")
        required={p["instagram_handle"] for p in old["creators"] if p["intent"]=="invite"}
        if len(handles)!=len(set(handles)) or len(invitees)>3 or not required<=set(invitees):
            raise ValueError("Preserve existing invitees and the native collaborator limit")
        record["creator_approval"]={**new,"approved_by":record["actor"],"approved_at":record["approved_at"]}
    else:
        raise ValueError("Only YouTube title or Instagram creator corrections are supported")
    return {"record":record,"request_hash":request_hash,"phase":"SOURCE_APPROVED"}



def original_revision(state):
    """Keep the accepted handoff revision distinct from the current source view."""
    response=(state.get("schedule_master") or {}).get("shorts_response") or {}
    return str(response.get("approved_caption_revision") or "")


def source_context(request_id,state):
    from creator_approval import approved_batch
    from telegram_intake import _copy_review_assets
    creators=approved_batch(request_id)
    assets=_copy_review_assets(state,request_id)
    return creators,assets


def preflight(request_id,state,creators,assets):
    drafts={a.get("asset_id"):a for a in state.get("copy_drafts") or []}
    return dict(request_id=request_id,source_video_id=(state.get("parsed") or {}).get("video_id"),
        source_revision=original_revision(state) or None,source_state_revision=state_revision(state),
        amendment_revision=len(state.get("publishing_metadata_corrections") or []),original_creators=creators,
        assets=[dict(asset_id=a["asset_id"],original_title=str(drafts[a["asset_id"]].get("video_title") or ""),
            transcript_sha256=hashlib.sha256(str(a.get("transcript") or "").encode()).hexdigest())
            for a in assets if a["asset_id"] in drafts and a["asset_id"].startswith(request_id+":short:")],
        corrections=list(state.get("publishing_metadata_corrections") or []))


def register_confirmed_creators(record):
    """Reuse the verified directory; never make a guest a standing brand invite."""
    if record["kind"]!="instagram_collaborators":return
    from creator_approval import _db
    from contextlib import closing
    batch=record["creator_approval"]
    with closing(_db()) as db,db:
        for person in batch["creators"]:
            handle=person["instagram_handle"]
            cid=hashlib.sha256(handle.encode()).hexdigest()[:24]
            if person.get("creator_id")!=cid:
                raise ValueError("Creator identity must match the verified handle")
            db.execute("INSERT OR IGNORE INTO creator_directory VALUES(?,?,?,?,?)",
                (cid,person["display_name"],handle,record["actor"],record["approved_at"]))
            db.execute("INSERT OR IGNORE INTO creator_brands VALUES(?,?,0,0)",(cid,batch["brand_id"]))
