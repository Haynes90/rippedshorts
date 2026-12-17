"""Current metadata delegation cannot change frozen media or old owner work."""
import copy
import hashlib
import json
import sqlite3
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import caption_review_web as web
import publishing_metadata as metadata


@pytest.fixture
def source(tmp_path,monkeypatch):
    path=tmp_path/"source.db"
    def connect():
        db=sqlite3.connect(path);db.row_factory=sqlite3.Row;return db
    original=dict(parsed={"video_id":"source"},show_id="TDOG",copy_drafts=[
        dict(asset_id="request:short:1",asset_type="9:16_SHORT",video_title="",social_caption="Exact approved caption",copy_status="edited")],
        schedule_master={"shorts_status":"accepted","shorts_response":{"approved_caption_revision":"a"*64,"receipt":"immutable"}},
        website_clip_reviews={"request:short:1":{"status":"approved","media_revision":"retained-revision"}})
    assets=[dict(asset_id="request:short:1",transcript="Ube is more than a food trend.")]
    with connect() as db:
        db.execute("CREATE TABLE telegram_requests(request_id TEXT PRIMARY KEY,state_json TEXT,updated_at TEXT)")
        db.execute("INSERT INTO telegram_requests VALUES(?,?,?)",("request",json.dumps(original),"before"))
    monkeypatch.setattr(web,"connect",connect)
    monkeypatch.setattr(metadata,"source_context",lambda rid,state:(None,assets))
    monkeypatch.setenv("SCHEDULE_MASTER_SHARED_SECRET","fixture-service")
    monkeypatch.setenv("RIPPED_SHORTS_SHARED_SECRET","fixture-operator")
    app=FastAPI();app.include_router(web.router);client=TestClient(app)
    def state():
        with connect() as db:return json.loads(db.execute("SELECT state_json FROM telegram_requests").fetchone()[0])
    headers={"X-Schedule-Master-Secret":"fixture-service","X-Ripped-Shorts-Secret":"fixture-operator"}
    body=dict(operation_id="title-correction-1",kind="youtube_title",source_video_id="source",source_revision="a"*64,
        expected_state_revision=metadata.state_revision(original),expected_amendment_revision=0,
        authorization_ref="Current owner delegated title correction; not historical approval",
        changes=[dict(asset_id="request:short:1",transcript_sha256=hashlib.sha256(assets[0]["transcript"].encode()).hexdigest(),original_title="",title="Ube Is More Than a Food Trend")])
    return dict(client=client,state=state,headers=headers,body=body,original=original,connect=connect,assets=assets)


def test_title_correction_retains_original_and_is_idempotent(source):
    r=source;path="/api/ripped-shorts/metadata-corrections/request"
    response=r["client"].post(path,headers=r["headers"],json=r["body"])
    assert response.status_code==200,response.text
    proof=response.json();record=proof["record"]
    assert proof["signature"]==metadata.sign(record,"fixture-service")
    assert record["actor"]=="owner-delegated:metadata-operator"
    assert record["source_revision_origin"]=="source_original_handoff"
    after=r["state"]();assert {k:v for k,v in after.items() if k!="publishing_metadata_corrections"}==r["original"]
    again=r["client"].post(path,headers=r["headers"],json=r["body"])
    assert again.status_code==200 and again.json()==proof
    assert r["state"]()==after
    conflict=copy.deepcopy(r["body"]);conflict["changes"][0]["title"]="Different words"
    assert r["client"].post(path,headers=r["headers"],json=conflict).status_code==409
    assert r["state"]()==after


@pytest.mark.parametrize("change",["state","source","transcript","asset","revision","caption","title","authorization","authorization_length"])
def test_invalid_amendment_has_no_effect(source,change):
    r=source;body=copy.deepcopy(r["body"])
    if change=="state":body["expected_state_revision"]="stale"
    elif change=="source":body["source_video_id"]="another-source"
    elif change=="transcript":body["changes"][0]["transcript_sha256"]="wrong"
    elif change=="asset":body["changes"][0]["asset_id"]="another:short:1"
    elif change=="revision":body["expected_amendment_revision"]=True
    elif change=="caption":body["changes"][0]["caption"]="Unapproved change"
    elif change=="title":body["changes"][0]["title"]="x"*101
    elif change=="authorization_length":body["authorization_ref"]="a"*201
    else:body["authorization_ref"]=""
    assert r["client"].post("/api/ripped-shorts/metadata-corrections/request",headers=r["headers"],json=body).status_code==409
    assert r["state"]()==r["original"]


def test_operator_auth_and_technical_session_cannot_approve(source):
    r=source;path="/api/ripped-shorts/metadata-corrections/request"
    assert r["client"].get(path).status_code==401
    assert r["client"].post(path,json=r["body"]).status_code==401
    headers={**r["headers"],"x-ripped-review-purpose":"technical_validation"}
    assert r["client"].post(path,headers=headers,json=r["body"]).status_code==403
    assert r["state"]()==r["original"]
    preflight=r["client"].get(path,headers=r["headers"])
    assert preflight.status_code==200
    assert preflight.json()["source_state_revision"]==r["body"]["expected_state_revision"]


def creator_batch():
    def person(handle,intent="invite"):
        return dict(creator_id=hashlib.sha256(handle.encode()).hexdigest()[:24],
            display_name=handle,instagram_handle=handle,intent=intent,verification_status="human_confirmed",
            recurring_host=False,source_association_confirmed=False,standing_invite_authorized=False)
    old=dict(request_id="request",brand_id="TDOG",source_video_id="source",source_channel_id="channel",
        scope="approved_batch",approved_by="original owner",approved_at="original date",approval_revision=1,
        creators=[person("host"),person("credited_guest","none")])
    new=copy.deepcopy(old);new["approval_revision"]=2;new["creators"].append({**person("growfolds"),"source_association_confirmed":True})
    return old,new


def creator_body(source,new):
    body={k:v for k,v in source["body"].items() if k!="changes"}
    body.update(operation_id="creator-correction-1",kind="instagram_collaborators",creator_approval=new)
    return body


def test_creator_correction_keeps_history_and_registers_guest_without_standing_invite(source,monkeypatch,tmp_path):
    import creator_approval as creators
    r=source;old,new=creator_batch()
    monkeypatch.setattr(creators,"connect",r["connect"])
    monkeypatch.setattr(creators,"DEFAULTS_PATH",tmp_path/"no-defaults.json")
    with creators._db() as db:
        db.execute("INSERT INTO batch_creator_approvals VALUES(?,?)",("request",json.dumps(old)));db.commit()
    monkeypatch.setattr(metadata,"source_context",lambda rid,state:(creators.approved_batch(rid),r["assets"]))
    body=creator_body(r,new)
    original_projection=metadata.register_confirmed_creators
    attempts=[]
    def project(record):
        attempts.append(record)
        if len(attempts)==1:raise RuntimeError("isolated transient directory failure")
        return original_projection(record)
    monkeypatch.setattr(metadata,"register_confirmed_creators",project)
    first=r["client"].post("/api/ripped-shorts/metadata-corrections/request",headers=r["headers"],json=body)
    assert first.status_code==200 and first.json()["directory_projection"]=="PENDING"
    retained=r["state"]()
    response=r["client"].post("/api/ripped-shorts/metadata-corrections/request",headers=r["headers"],json=body)
    assert len(attempts)==2
    assert r["state"]()==retained and len(retained["publishing_metadata_corrections"])==1
    assert response.status_code==200,response.text
    proof=response.json();assert proof["signature"]==metadata.sign(proof["record"],"fixture-service")
    assert proof["record"]["creator_approval"]["creators"][:2]==old["creators"]
    assert creators.approved_batch("request")==old
    assert {k:v for k,v in r["state"]().items() if k!="publishing_metadata_corrections"}==r["original"]
    guest=next(p for p in creators.suggestions("TDOG") if p["instagram_handle"]=="growfolds")
    assert guest["standing_invite_authorized"]==0 and guest["recurring_host"]==0
    assert r["client"].post("/api/ripped-shorts/metadata-corrections/request",headers=r["headers"],json=body).json()==proof


@pytest.mark.parametrize("change",["remove_credit","change_host","identity","source","unknown_field","duplicate","too_many","unverified","association","string_bool","missing_field","standing","recurring"])
def test_creator_correction_rejects_lost_approval_or_unconfirmed_identity(source,change):
    old,new=creator_batch();r=source
    if change=="remove_credit":new["creators"].pop(1)
    elif change=="change_host":new["creators"][0]["display_name"]="Different"
    elif change=="identity":new["creators"][-1]["creator_id"]="wrong"
    elif change=="source":new["source_video_id"]="other"
    elif change=="unknown_field":new["creators"][-1]["unapproved_rule"]=True
    elif change=="duplicate":new["creators"].append(copy.deepcopy(new["creators"][-1]))
    elif change=="too_many":
        for handle in ("extra_one","extra_two"):
            p=copy.deepcopy(new["creators"][-1]);p.update(instagram_handle=handle,creator_id=hashlib.sha256(handle.encode()).hexdigest()[:24]);new["creators"].append(p)
    elif change=="association":new["creators"][-1]["source_association_confirmed"]=False
    elif change=="string_bool":new["creators"][-1]["recurring_host"]="false"
    elif change=="missing_field":new["creators"][-1].pop("source_association_confirmed")
    elif change=="standing":new["creators"][-1]["standing_invite_authorized"]=True
    elif change=="recurring":new["creators"][-1]["recurring_host"]=True
    else:new["creators"][-1]["verification_status"]="suggestion"
    with pytest.raises(ValueError):metadata.prepare("request",r["original"],old,r["assets"],"a"*64,creator_body(r,new))
    assert r["state"]()==r["original"]


def test_legacy_reference_is_explicit_not_invented_source_approval(source):
    r=source;state=copy.deepcopy(r["original"]);state["schedule_master"]["shorts_response"]={"receipt":"legacy ack"}
    with r["connect"]() as db:db.execute("UPDATE telegram_requests SET state_json=?",(json.dumps(state),))
    body=copy.deepcopy(r["body"]);body["expected_state_revision"]=metadata.state_revision(state)
    response=r["client"].post("/api/ripped-shorts/metadata-corrections/request",headers=r["headers"],json=body)
    assert response.status_code==200,response.text
    assert response.json()["record"]["source_revision_origin"]=="consumer_original_handoff"
    assert r["state"]()["schedule_master"]==state["schedule_master"]
