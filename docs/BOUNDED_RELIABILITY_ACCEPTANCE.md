# Bounded review-to-scheduling reliability assessment

## Transcript integrity corrective action — request 97dab588

Post-release contract review reproduced two further shared defects. Approved-scope
filtering still assumed a duration field even when a measured end existed; it now
consumes the measured end and retains duration-only compatibility. An empty approved
scope raises a typed hold instead of warning and continuing with the full transcript.
Both-format request integration fixtures protect that fail-closed behavior. Word composition
in mixed windows, word-only provider responses and sentence joining now encloses
the maximum measured word end, including overlapping words with ordered starts.
Neither correction changes individual word times, editorial rules or approved scope.
Regression fixtures fail on the prior implementation and protect the three composition
paths plus missing/null/stale redundant durations. Existing verified media is reused;
no historical candidate, decision, transcript or render is rewritten to test this.

Baseline `d93d4ecb076628c157bc23822ec7269b13ef9c2a`. The authorized read-only
capture retained 15,399 bytes in four fragments, checksum
`05ff59781652de0f4685402575731f80e030c0d844d4bacb4be1638f2bc96db3`.
Of 6,274 persisted transcript units, 209 were nonblank zero-duration measured-word
wrappers. Mixed word/segment transcription windows caused `transcribe_source` to
emit each measured word as a standalone segment. Topic mapping correctly rejected
the resulting invalid segment intervals; the generic late error obscured the cause.
Audio Master's separate timing hold preceded the fallback; its unavailable raw
response is not reconstructed or attributed to this composition defect.

Reuse `transcript_timing` for versioned ordered/finite interval validation, aliases,
word/speaker retention and explicit measured-word reassembly without padding.
Apply it at mixed-window composition, JSON/text ingress, retained request admission
and topic mapping. Preserve the valid topic-map projection and cache identity.
Remove invented cache durations and sermon millisecond rounding. Typed deterministic
holds preserve source/transcript evidence and are excluded from watchdog retries.
The existing doubly authenticated operator GET exposes bounded content-free timing
diagnostics; no new endpoint, service, storage or provider operation is introduced.

Impact: both formats and all intake brands use the shared transcript evidence.
Protect boundary/acoustic checks, source identity, valid caches, owner decisions,
captions, collaborators, immutable media, scheduling and publication safeguards.
Rollback is the prior revision, without deleting records or rewriting transcripts.
Recovery revalidates the retained source-bound transcript before analysis, preserving
measured words and the original diagnostic receipt. It requires no new acquisition
or transcription if the retained evidence passes the canonical validator.

Production effectiveness and engineering-assisted recovery remain pending until
the release gates and actual request continuation pass; local tests are not proof
of autonomous success or the 90% reliability target.

## Autonomous construction corrective action — November 30

Current scope extends the existing contracts below, not the earlier source's
acceptance result. Engineering baseline: PR122. Historical source recovery and
fresh-source autonomous success remain separate cohorts. Physical iOS playback
is an open acceptance gate; Chromium and decoded audio are not device listening.

| Defect / first detectable point | Earliest owner and correction | Dependencies / protected behavior | Verification / rollback |
|---|---|---|---|
| Constructor searches quiet only although validator permits supported word transitions | `boundary_specification.construct_preview_candidate` uses the existing 100ms timed-speech margin only for measured word timing, without crossing neighboring words | Both formats, TCB/TDOG construction; shared validator remains available to other routes. No invented word timing, silence or editorial eligibility | Different sample rates, adjacent speech, segment-only evidence; revert code, retain immutable media/history |
| Constructor may choose an unrepresentable timestamp inside a narrow feasible interval | `feasible_cut` chooses an actual FFmpeg microsecond tick inside the interval; no tick means no supported choice | Existing exact-bound specification, source hash and render/export consumers unchanged; no relaxation of 20ms requirement | Submicrosecond intervals, existing timing fixtures, consume/export contracts; no changes to frozen legacy timestamps |
| Budget expires within construction, leaving an unresumable intent or poisoning analysis cache | Check admission before each step and before entering the semantic cache; persist only a known safe budget-pause checkpoint bound to candidate/source/transcript | Existing lease fencing, immutable assessments, finalization and restart mechanisms. Unknown/interrupted provider outcomes remain held | Pause/resume and changed-binding tests plus release guards; no unbounded retries. An admitted provider call still has its existing 15s connect/600s read timeout and is not forcibly interrupted |
| Malformed semantic references or missing required editorial fields first caught after provider response | Existing `review_thought` requests strict structured output for the already-required evidence fields and supplied reference range | Existing prompts/playbooks unchanged; local validation remains independent. No reconstructed historical responses or technical-negative learning | Provider payload schema and invalid-reference/editorial regressions; provider rejection is a held technical failure, not an editorial rejection |
| Any render incorrectly implies complete candidate preparation | Existing API adds pure `preview_completion` reconciliation over every candidate; unresolved work remains PARTIAL/intervention-required | Owner counts, media revisions, scheduling eligibility and approval gates unchanged | Mixed ready/held/deferred integration fixture; old fields retained |
| Technical cards interrupt normal editorial review | Existing gallery keeps verified players first and groups historical holds in a collapsed processing section | Numbering, transcripts, diagnostic anchors/history preserved; no technical approval controls | Gallery ordering and owner submission regressions |

### Stage contracts mapped to the existing implementation

All stages preserve stable request/source identities. Completion requires the
named evidence, not a successful notification. Existing SQLite records own local
state; retained-media and external provider receipts own their external results.

| Logical stage | Existing owner / required output and completion evidence | Failure / recovery ownership and regression coverage |
|---|---|---|
| Intake and duplicates | `telegram_intake`, `source_ingestion`: stable request and source, unfinished checkpoint reuse | Intake/recovery and source-hardening tests; no duplicate request to escape a hold |
| Metadata/media | `source_ingestion`, AudioMaster handoff: authorized metadata and checksummed retained source | Existing acquisition/storage classification and retained-source tests |
| Audio preparation | `main`: decodable source passage with audio proof | Independent audio gate, stored-transcript/media tests |
| Transcription | `transcript_timing`, handoff normalization: measured words/segments/speakers and source revision | Reuse authoritative transcript; normalization/timing tests |
| Topic mapping | `hierarchical_intelligence`: source-bound complete topic/conversation map | Durable cached analyses; topic-reference tests |
| Discovery | `intelligence_workflow`, `render_recovery`: checkpointed coverage and proposals, separate output ceilings | Finite scope/budget stops are not proof of candidate completion; discovery guards |
| Semantic construction | `boundary_specification`, `clip_completion`: complete setup/payoff and valid cited units | Bounded versioned construction; semantic and changed-passage tests |
| Sentence/speech edges | Same constructor/validator: complete intended units captured | Shared context and reference checks; sentence-first tests |
| Acoustic edges | Same timing helpers: measured quiet or existing supported word-timing alternative | Independent acoustic threshold and sample-rate tests |
| Editorial/format | Existing Docs/Sheets specifications and `prepare_for_render`: final passage satisfies original recommendation and format | Missing evidence is technical, false editorial evidence stays a hold; editorial tests |
| Diversity | Existing same-format `editorial_peers` and semantic evidence | Distinct complete thought, cross-format companions preserved; integrity tests |
| Rendering | `render_complete_clip`: consume immutable validated boundary specification | FFmpeg uses those exact bounds; boundary/render tests |
| Export verification | Existing source/export correlation, full decode and dimensions/audio proof | Failed output never becomes a playable approval target; export tests |
| Retention/delivery | Existing Drive receipt and authenticated media proxy | Receipt identity, range/auth checks; retained-upload/player tests |
| Candidate reconciliation | `preview_completion`: every candidate disposition counted, technical unknowns explicit | Pure projection; never deletes holds or converts them to owner rejection |
| Review readiness | Existing review API: partial versus resolved, verified players only | Gallery/processing-state tests; no claim of physical Safari from emulation |
| Owner review | Existing website durable, revision-guarded attestation | Technical sessions cannot vote; approval-integrity/persistence tests |
| Scheduling handoff | Existing final gates/outbox: exact approved batch with durable acknowledgment | Existing idempotent receipt reconciliation, no acceptance replay |
| Publication verification | ScheduleMaster provider receipt and destination retrieval | Separate destination authorization; queue acceptance is not publication |
| Cleanup | Existing dependency-aware completion and 48-hour temporary-preview policy | Preserve active reviews/final media/source dependencies; retention tests |

Configuration authority remains editable Google Docs and Sheets with the existing
recorded fallback/provenance, brand/format learning isolation and no quota padding.
This change does not edit those documents or portfolio destination configuration.
Local synthetic regression results do not establish production effectiveness or
the 90% autonomous target. Record actual deployment/recovery/device outcomes in
the shared reliability register before closing this corrective action.

Scope: the existing November 20 request and its six owner-approved assets. No
transcription, discovery, rendering, publishing, credential changes or architecture changes.

## Observed live result

Final copy approval checkpoint: 2026-11-23 16:29:47 UTC. Schedule Master acknowledgment:
16:29:54 UTC. Six accepted outbox records correspond to 16 unique schedule rows
(TCB rows 288–303). The authoritative rows are SCHEDULE_PLANNED; Short 4 is absent.
All frozen approved copy/title snapshots and Drive identities match the owner
records. Creator snapshots match, including equivalent UTC timestamp serialization.

Receipt correlation: TW-e4b5a329-e2a6-46d2-8367-0b22a820f2a5.
Track: TCB:OD0uyyq13d8. Delivery IDs are the existing asset IDs suffixed by platform.

| Asset | Instagram (America/New_York) | Facebook | YouTube |
|---|---|---|---|
| Short 1 | Nov 24 09:00 | Nov 24 09:10 | Nov 24 09:00 |
| Short 2 | Nov 23 21:00 | Nov 23 21:10 | Nov 23 21:00 |
| Short 3 | Nov 24 21:00 | Nov 24 21:10 | Nov 24 21:00 |
| Short 5 | Nov 25 09:00 | Nov 25 09:10 | Nov 25 09:00 |
| Highlight 1 | N/A | Dec 19 19:15 | Dec 19 19:15 |
| Highlight 2 | N/A | Dec 30 16:00 | Dec 30 16:00 |

Dates are 2026; offsets are -05:00. The existing queue assigned them; this inspection
did not change them. Ten Meta deliveries passed the existing nonpublishing provider
preflight. Six YouTube deliveries have valid schedules but channel-read verification
is blocked (YOUTUBE_CHANNEL_READ_SCOPE_MISSING); the upload grant itself passes.
Global publishing and Agape stay disabled. No post was published. Canva is not an
active configured scheduling destination; the owner's intended meaning of “Canvas”
cannot be inferred from configuration alone.

## Classification of the incident-related paths

| Path/risk | Classification | Evidence/action |
|---|---|---|
| Complete-passage construction, material contraction/editorial score reuse | Already resolved and adequately tested | PRs 102/103; sentence-first and immutable-boundary regressions, seven retained real exports. Rough conversational openings/recaps remain editorial choices, not proof of an acoustic defect. |
| Source identity, pre-render audio, exact bounds, export verification | Already resolved and adequately tested | Source/revision bindings, full decode, source/export alignment, independent audio checks; existing boundary/export tests. No reprocessing needed. |
| Lost website votes, stale revisions, ambiguous save response | Already resolved and adequately tested | PRs 102/104, durable decisions and copy survive actual deployment/reload; existing conflict and readback tests. Six actual owner votes persisted. |
| Missing highlight copy/overwriting owner text | Already resolved and adequately tested | PR104 generation connection, immutable cache and concurrent-edit protection. Actual final descriptions reached Schedule Master. |
| Stale learning checkpoint overriding unified-editor wording during handoff | Missing regression protection | Existing transport_copy already restores authoritative exact post and removes duplicate hashtag transport. Added an actual handoff regression; no production-code change needed. |
| Telegram send fails AFTER accepted receipt/local commit | Confirmed failure-path defect, not observed for this accepted batch | Red test reproduced accepted state being changed to failed and outbox demoted to RETRY. Isolate that send exception; retain accepted result and receipt. |
| Uncertain provider response and interrupted outbox ACK projection | Missing regression protection | Added explicit tests preserving approval, retry payload identity and locally durable receipt without an immediate duplicate POST. Existing mechanisms reused. |
| Render interruption/unknown outcomes | Already resolved and adequately tested | Existing leases and immutable receipts keep uncertain renders held; completed siblings survive and unchanged media is reused. |
| General schema/architecture/style changes | Low-priority hypothetical issue | No demonstrated need; no changes. |

## Minimal correction and release gate

Only `_handoff_shorts_to_schedule_master` changes: notification exceptions cannot
demote committed acceptance; failed-handoff notification errors cannot obscure its
already-persisted diagnostic. No handoff payload, schedule, retry policy, publishing
permission, worker or storage design changes.

Targeted suites cover the correction plus existing sentence-first, boundary,
request-scoped recovery, caption, website finalization, creator and durable-job
contracts. This PR requires separate deployment authorization. The current batch
must not be resubmitted to deploy or test it. A new normal TDOG request can use the
existing processing/review path; unrestricted publishing readiness is not claimed
while global pause and the specific YouTube channel-read safeguard remain in effect.


## 2026-12-15 direct AutoClip engine checkpoint — not production acceptance

See the active checkpoint in AUTOCLIP_INTEGRATION.md. Seventeen deterministic
engine/provenance tests, strict TypeScript, isolated original-editor lifecycle and
one real retained-footage encode plus local cover were verified. Production is
unchanged. Caption-style parity, durable host/worker/API integration, Pillow backend
dependency authorization and controlled release remain open. No autonomous success
or owner approval is counted. Existing media/decisions and native16:9 remain intact.


## 2026-12-16 original AutoClip engine integration — implementation, not production acceptance

See AUTOCLIP_INTEGRATION.md's active checkpoint for exact controls, checks, resource
measurements and unresolved release gates. Original editor/renderer/cover components
now use existing host authorization, Draft ledger, worker and media receipts. Draft
identity collision, editor-close state corruption, mobile embedding overflow and
stale/source/cover gateway defects were reproduced and corrected locally. Approved
Pillow and frontend security pins are isolated and clean. Production remains e840e4de;
94 protected previews and publishing configuration remain unchanged. No new owner
approval, provider call, scheduling, publication or autonomous success is counted.
Physical iPhone and destination thumbnail acceptance remain open. Do not close the
integration or systemic reliability objective based on these local checks.


### Exact-head CI findings and corrections

PR147 retains the existing AutoClip integration acceptance checkpoint. Linux CI reproduced two host error-contract gaps (silent-source preflight and nice-wrapped FFmpeg diagnostic identity), now protected by focused regressions. Full first-head portal gates passed; final exact-head CI/deployment remain pending. The recovered source is not an autonomous fresh-source success. No owner approvals, publishing permissions or schedules changed. See docs/AUTOCLIP_INTEGRATION.md for exact evidence and unresolved device acceptance.

## Coordinated Uncle Josh completion checkpoint

Implementation and independent local acceptance are recorded together in the
existing AUTOCLIP_INTEGRATION.md register. Original loudnorm/sample-clock mismatch,
missing original Cover styles and stale source-restore persistence have targeted
root-cause corrections and independent regression evidence. Delegated review is
an explicit authorized editorial action with truthful audit provenance, never an
automatic technical approval. Production remains PR149 until exact-head release
gates pass. Retained gallery has25playable clips, zero decisions/scheduling at the
operator baseline; Short52 wording remains uncertain. Do not count engineering-
assisted recovery as fresh-source autonomous success. Physical iPhone, real revised
export/cover and downstream receipts remain open until observed.
