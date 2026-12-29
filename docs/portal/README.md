# Production portal reference and protected baseline

## Stateful audio export verification

The independent export check must decode both source and output edges relative
to the approved passage origin. Re-seeking the source tail changes stateful codec
history (reproduced with retained HE-AAC), causing false mismatch holds even for
lossless exports. Keep the existing 0.985 correlation threshold, interval/volume
checks and rejection of shifted audio. Select edge samples after decoding using
the existing 8 kHz comparison grid; do not search for a lag or move approved cuts.
`tests/test_export_sample_origin.py` covers stateful-decoder fault injection,
44.1/48 kHz AAC/lossless controls and shifted-audio rejection. Filtered PCM stdout
remains bounded to one edge; tail decoding may process the full approved passage.

Operator diagnostics also join exact retained construction intent/result and
assessment records with candidate, source and transcript-revision guards. Only
machine codes, semantic booleans and finite acoustic measurements are projected;
private explanations remain in the existing ledger. No assessments are rerun.

## Retained hold diagnostics and transcript milestone

The shared timed-transcript correction is an implementation milestone, not a
systemic reliability closeout. The existing two-secret operational GET must
preserve bounded retained candidate failure codes and assessment identifiers.
It must not export speech, owner copy, credentials or raw exception text. See
`tests/test_operational_candidate_diagnostics.py` for both format routes and
read-only/privacy invariants. Detailed semantic responses remain in the ledger;
an unavailable response must not be inferred from a presentation summary.

At baseline `3d0a1e468179a5fea14bd35eee406832898f06fa`, the current recovery has
24 verified media and 14 unresolved technical holds. Discovery completion is not
construction completion. Deferred holds permit local-source cleanup only after
the existing retained-source identity check, output-retention checks and worker
dependency checks; review and publication remain independent. Historical recovery
does not count as first-pass autonomous success. Physical iOS acceptance remains
unverified. Existing isolated Chromium/WebKit finalization uses a scheduler double,
not proof of a new live ScheduleMaster intake.

This reference indexes the existing website. Requirements remain in AGENTS.md, the Portfolio Engineering Standard, MOBILE_REVIEW.md and REVIEW_COPY_FINALIZATION.md. Machine-readable capabilities and test references: [capabilities.json](capabilities.json). Technical acceptance never supplies owner editorial consent.

## Illustrated production baseline

Private captures use the actual owner-facing page with every non-GET request blocked. Chromium desktop and 390px viewport screenshots; these are not physical iPhone/Safari acceptance. Yellow numbers are temporary screenshot annotations, not deployed controls.

| Reference | Visible control and purpose | Handler / API | Persistence and prerequisites |
|---|---|---|---|
| 1 | Review progress | `updateProgress`, review GET | Authoritative current-media owner decisions; completion differs from clip preparation |
| 2 | Featured people / collaborator confirmation | `saveCreators`, POST `/review/{token}/creators` | Existing creator approval/revision; native invite intent is separate from provider acceptance |
| 3 | Video, audio, reload and resume | existing preview player, GET `/review/{token}/clip/{asset}/media` | Retained verified media, authorized request identity and byte ranges; no rendering |
| 4 | Transcript and sentence context | rendered details; comparison GET | Retained final excerpt and supported boundaries; no new transcription |
| 5 | Playback/framing confirmations | `clipRequirements`, `clipDecision` | Required for exact render approval; viewing alone is not approval |
| 6–8 | Approve; Reject → Reason → Save Feedback & Next | `clipDecision`, `rejectAndNext`, POST `/review/{token}/clip/{asset}` | Version/revision guard, reasoned rejection and durable acknowledgment |
| 9 | Previous/Next, swipe, Approve then Save & Next | `navigateReview`, existing approval and copy save handlers | One active clip; approval reveals publishing fields, and confirmed copy save advances |
| 10 | Complete caption/title/description, hashtags, favorite, feedback, hold; Keep/Regenerate/Save | `saveAsset`, `regenAsset`, POST `/review/{token}/asset/{index}` | Exact owner text, editor revision, persisted drafts; regeneration cannot overwrite edits |
| 11 | Finish & Schedule / Check scheduling status | `finishReview`, POST `/review/{token}/finish` | Verified approved unheld media, complete copy, creator approval; reconcile uncertain existing receipt without repeating intake |
| 12 | Actionable errors and acknowledgment | `globalStatus`, per-card status | 404/502/timeout preserve input; accepted queue receipt does not claim publication |

Leave unused appears for preview-first cards and remains distinct from rejection. Edit/compare alternatives opens the existing boundary/framing review. Clip defects use the single rejection/feedback path; Report a Problem records website feedback separately without editorial learning. Incomplete candidate diagnostics remain in the existing authenticated backend/status projection, outside the simplified owner gallery. Explicit pre-render candidate-selection workflows retain their existing controls; they cannot approve finished media. Telegram remains intake/notification/navigation only.

Private annotated screenshots are retained in the Tech Wizardry workspace at `railway-workflow/repository-docs/rippedshorts/PORTAL_REFERENCE_ILLUSTRATED.md`. They are intentionally not uploaded to GitHub.

## Workflow and dependency map

```mermaid
flowchart LR
 Intake[Existing intake / duplicate identity] --> Evidence[Retained source, transcript and topic map]
 Evidence --> Preview[Existing validation / FFmpeg / Drive receipts]
 Preview --> Gallery[Verified website gallery]
 Preview --> Diagnostics[Existing authenticated diagnostic projection]
 Gallery --> Decisions[Versioned owner review decisions]
 Decisions --> Copy[Exact copy + creator approval + per-clip hold]
 Copy --> Finish[Guarded final approval]
 Finish --> Outbox[Existing durable Schedule Handoff Outbox]
 Outbox --> SM[ScheduleMaster intake / queue / receipt]
 SM --> Reconcile[Authenticated receipt reconciliation]
 Reconcile --> Gallery
 SM --> Provider[Authorized destination dispatch and publication verification]
```

`caption_review_web` is the frontend/API coordinator. `clip_review_ui` and `mobile_review_ui` implement the existing controls. `finished_clip_review` and `clip_review_state` own revision-bound decisions. `caption_checkpoints` preserves editable copy; `creator_approval` owns collaborator revision. `telegram_intake._handoff_shorts_to_schedule_master` retains the existing outbox contract. ScheduleMaster remains a separate dependency and is not redeployed for this correction.

## Shared defects and change impact

* Per-clip scheduling holds were treated as whole-batch blockers even though the existing handoff excludes only held assets. Align frontend and finalization eligibility with the existing handoff; preserve held media and owner decisions.
* A clean editor could receive a newer revision without its corresponding saved text. Update clean values and revision together. Retain dirty text separately and require conflict reconciliation. The deterministic probe fails on the prior implementation and passes on the correction.
* Downstream acceptance can commit despite an interrupted upstream response. The prior readback ran only when local state already said accepted, leaving recovered outbox deliveries displayed as pending. Reconcile the authenticated existing receipt on status check before any repeated intake, with exact source, media, copy, collaborator, delivery-manifest and concurrency guards. Preserve the original diagnostic.
* A historical error without retained request correlation cannot be assigned a precise cause. Current persisted outcomes and isolated precommit404/committed-response502 fault tests are different evidence and must be reported separately.

Production-derived incident records, job identifiers, receipt details and screenshots remain in the private local acceptance evidence, not this repository reference.

Protected: existing media and receipts, all decisions and owner text, held/rejected/unused distinctions, actor provenance, framing/boundary checks, creator metadata, output ceilings, source cleanup, idempotency, ScheduleMaster queue policy, Agape isolation and production publishing authorization.

Rollback: restore the previous reviewed application revision using the established Railway release procedure. No schema migration or destructive data repair. Reconciled receipts retain the original failure evidence and downstream immutable IDs; never delete accepted receipts or replay intake as rollback.

## Coverage and acceptance rules

The register is a lookup inventory, not proof that every capability is verified. Existing API/integration suites cover revision conflicts, decisions, adjustments, copy generation/manual precedence, creators, technical-session denial, held/rejected/unused selections, outbox/restart and duplicate protection. `test_portal_browser.py` adds real rendered Chromium/WebKit desktop/mobile tests: playback progression/seek/pause, decoded audio, input/durable save/reload, committed502 reconciliation, precommit404 draft recovery, finalization and receipt, duplicate decision clicks, rejection/adjustment and 20+20 mixed capacity/navigation. Browser scheduling is an isolated mock with SQLite persistence, never a live provider action.

Windows Playwright WebKit lacks Web Audio: its decoded-audio test is explicitly skipped on that platform; the Linux WebKit CI gate must run it. Mobile viewport tests do not establish physical iPhone/Safari behavior. Technical acceptance does not create production owner decisions. Actual publication requires provider evidence, not queue acceptance.

Before release: required existing CI plus dedicated Chromium/WebKit gates, fresh affected index/diff-impact, targeted source review and preservation baseline. After release: verify exact deployment and real sessions; reconcile Steven once, do not resubmit; verify Richie saved work and preserved hold with final approval still pending. Record actual deployed revision and results here and in the existing reliability register.

## AutoClip vertical component integration

`vertical_engine` replaces the 9:16 FFmpeg/planning entry using the reviewed AutoClip component subset pinned in `autoclip_components/PROVENANCE.json`. Existing native horizontal rendering, editorial selectors, transcript authority, Google Docs/Sheets, owner-review history, collaborators and scheduling remain authoritative. No AutoClip app, queue, installer or publisher is started.

Per-asset portal settings persist in the existing request row and immutable audit ledger. `vertical_edits` runs on the existing executor and fenced leases, reuses exact validated speech for visual-only changes, retains prior playable media, and requires renewed review for changed media. Deterministic holds do not retry unchanged. Current clip titles drive source-frame covers; `vertical_covers` reconciles existing Drive intents before upload. Titles/collaborators never require video rendering. Retained media and original approvals/history remain available; rendering a cover is not provider thumbnail upload or publication evidence.

New required checks extend the existing stored-transcript and portal workflows. Use P21–P23 plus protected P01–P20. Local actual-render and isolated contract evidence is tracked in the portfolio AutoClip integration register; production and physical-device acceptance remain separate gates.


Optional title covers extend existing P23copy review: generate/view the current cover, explicitly select it, then save. The exact title/media revision/receipt is transported through the existing ScheduleMaster approval hash. Changed media/title requires renewed cover selection; technical sessions and frozen submissions cannot select new covers. Provider contracts and production evidence are in ../AUTOCLIP_INTEGRATION.md. No production approval or publication is implied by a cover preview.

## Focused mobile presentation change impact

Baseline:1a073d3676c4880f64033c9ee13bcbec1b590f50. Native index search,
mobile_review_ui/clip_review_ui impact queries and _page references locate the existing
frontend handlers and their API consumers. Source and retained navigation history
confirm that navigateReview only scrolled stacked cards; no swipe handler existed in
the current implementation. stage=final#final targets the bottom copy section. Earlier
coverage checked DOM count and active asset, not single-card visibility or initial
fragment positioning. The new rendered regression fails on that baseline(two visible
cards) and protects the actual interaction rather than restoring historical source.

Change: existing card visibility/navigation, load positioning and safe swipes; existing
copy forms progressively revealed by current clip approval; labeled details for existing
secondary controls; revision-bound local collaborator drafts. Direct consumers are
caption_review_web._page, finished cards, existing card-fragment refresh and creator UI.
Approval, copy, creator, finalization, ScheduleMaster and AudioMaster APIs/data contracts
are unchanged. No rendering, processing, learning or publishing-policy code changes.

Risks: focus/player interruption, hidden controls losing access, premature copy approval,
gesture interference and draft loss. Regression coverage includes all three mobile
widths plus desktop, mixed capacity, actual isolated save/finalization acknowledgments,
ambiguous502/404, copy/cover/creator persistence, progressive approval and same-node
navigation. Technical sessions cannot gain owner authority. Protect native16:9 and
all production records. Existing Chromium/WebKit CI gates enforce the affected tests.
Rollback is the preceding exact deployment, with no data/media migration or replay.
Production preservation and physical-device limits remain separate acceptance evidence.

## Pinned AutoClip Studio review workspace

PR142 adds a self-hosted React island through `studio_editor` (read-only identity-bound
projection) and `studio_review_ui` (existing save/retention adapters). `Edit Video`
opens framing, burned-in captions and thumbnail tabs in the active clip. The pinned
upstream reducer, caption presets and selected shared UI are directly reused;
host-dependent components are adapted. See `docs/AUTOCLIP_INTEGRATION.md` and
`studio_frontend/PROVENANCE.json` for exact reuse and licensing.

Visual caption corrections do not modify source transcripts or speech timing.
Framing/caption changes create one explicit versioned preview request through the
existing worker; they cannot inherit approval. Thumbnail frame/artwork choices use
the existing cover ledger and explicit copy save. Frozen and technical sessions
remain read-only. Opening the editor does not acquire source footage. Explicit
Source preparation may restore identity-verified retained Drive footage using the
existing storage floor and bounded30-minute active-use lease. Normal cleanup is
independent of pending editorial review and resumes after active use. Native16:9
keeps its existing editing/production path. The authenticated backend retains
all held-candidate diagnostics. No additional scheduling/publishing mechanism exists.

The Studio canvas reserves its known9:16 dimensions before metadata loads, avoiding
late control movement. Browser tests assert the aspect ratio and actual POST/save
outcomes, draft restoration, rejection, thumbnail selection and frozen protections.
Required CI and read-only production preservation remain release gates. Physical
iPhone and live provider thumbnail acceptance remain separate unverified limits.

## Dec 14 owner review change impact

P03–P09, P12, P18 and P21–P23 govern the shared owner experience. The finished
card owns playback, decisions and progressive publishing details. Candidate
selection before rendering and comparison decisions retain their own evidence
and cannot certify a final export. The previous adjustment endpoint remains
available for historical records. Website feedback has no editorial sign.
Retain the pinned AutoClip stage, inspector, presets, history and cover controls.
Live previews use retained positions and are approximate until verified export.
Run the portal workflow for future changes and exercise the documented brand,
media, freeze and review state matrix. Never use owner records for fixture writes.
The timing repair affects vertical review delivery only. The original Drive
object, revision and destination receipts must remain byte-for-byte authoritative.
Rollback uses the prior application revision without replaying any job.


## Post-deployment qualification and effectiveness

PR 144 exact reviewed head `75cf4a9b228f9571ba6a6ef379088be4b21987ef`:
all six required GitHub Actions jobs succeeded. Independent read-only acceptance
on the fresh, editable mixed-format gallery confirmed 25/25 valid MP4 range
responses, 20/20 vertical editor projections with matching revision identity,
measured caption cues and an available source, and 0 owner decisions or scheduling
requests. In the single replacement Chrome tab (prior session unavailable), the
initial active card, navigation, reasoned rejection controls, actual source
framing modes and manual crop, caption toggle/position/color/text correction,
thumbnail frame/style draft, verified media playback and restart
were exercised without saving any owner decisions or edits. Physical iPhone and
full production edit/approval/handoff qualification remain separate.

The real FFmpeg mixed-format test now also exercises a revised Short through the
existing worker and isolated media receipt provider: full decode, changed decoded-video hash and revision,
prior approval invalidation, preserved transcript/bounds/metadata/siblings, no
additional semantic assessment, no duplicate render/upload, and no scheduling.
This is synthetic source media and a provider double, not live provider delivery.

For continued qualification, reuse the retained intake, source, transcript,
selection/boundary, render, gallery and handoff evidence. Record first-pass versus
recovered outcomes and each failure's affected route, verified cause, targeted
correction, regression and next eligible source effectiveness result in the
existing private portfolio reliability register. A successful recovery is not
proof of first-pass reliability. Do not replay an accepted job or regenerate an
unchanged verified asset. Do not close physical-device or destination receipt
acceptance until observed on the device or authorized delivery, respectively.


## Guest collaborator review

The existing source-level creator confirmation accepts `@handle` and stores the
canonical lowercase username without a leading `@`. Manual Add Collaborator rows
start included with native invitation intent; existing saved credit/mention choices
are preserved. Explicit source-title handles are unconfirmed, unselected suggestions
in new review sessions. Confirmation must account for those handles, including an
explicit credit-only choice when no invitation is desired. Names without handles
are never resolved by guessing; the episode-specific notice asks the owner to add
and confirm them. No paid identity/provider request or caption rewrite is involved.

Existing confirmations, immutable accepted batches, three-invitation limit, technical
session isolation, approval revision and ScheduleMaster transport remain unchanged.
Historical deliveries are not retroactively edited or replayed by this correction.
Regression: tests/test_creator_media_workflow.py and the existing Chromium/WebKit
portal gate's manual @handle and explicit-source-guest cases.


## Authoritative vertical engine and current acceptance

Use the latest docs/AUTOCLIP_INTEGRATION.md checkpoint. Initial9:16 production and
edited exports both invoke the original pinned AutoClip renderer. The gallery
opens its original coordinated editor in a full-size branded workspace, retains
the mounted draft on return and hides the scheduling footer while editing. Frozen
and technical sessions remain readonly and can return to review. Metadata-only
drafts do not admit a video render. Static and multi-shot verified vertical exports
use the same narrowly gated legacy playback compatibility path. Preserve immutable
retained media and owner approval identities. See P04/P18/P21–23 and the existing
browser gate. PhysicaliPhone, fresh-source and destination-delivery evidence remain
separate; neither successful byte ranges nor a healthy deployment closes them.

## Coordinated completion safeguards

See the single current AUTOCLIP_INTEGRATION.md checkpoint for source-bound
normalized audio verification, audited corrected-contract recovery, original Cover
styles and retained-source preparation after cleanup. Existing owner-review
authorization now supports explicit delegated editorial provenance, without
converting technical evidence into approval. Direct owner review remains default;
technical tokens cannot write. Exact revision and lost-response reconciliation
include the review basis. Native16:9 and downstream scheduling contracts remain
protected. Production acceptance and physical iPhone evidence remain separate.

## Media delivery contract corrections

| Defect and responsible component | Reused dependencies and protected behavior | Verification and rollback |
| --- | --- | --- |
| Cold retained covers failed409 because shared Drive metadata omitted the checksum required by existing delivery validation. Request md5Checksum in audio_master_handoff.drive_metadata. | Existing Drive authorization, retention receipt, title/media binding, SHA check and private cache; AudioMaster ingress/intake/preview consumers accept the additive metadata field. No new publishing path. | Real requested-field fixture fails before/passes after;20affected tests and separate replay pass. Verify existing production cover without regeneration. Restore prior commit; no data migration. |
| Original AutoClip rounded blur/fit scale carries non-square SAR; coded-size-only export checks missed actual display aspect. | Original manifest-checked layout graphs + portrait-only canvas adapter; independent measured SAR/DAR acceptance and workspace metadata. Native16:9, source/transcript/timing, audio correlation, media identities and approvals protected. | Six one-frame layout/source cases, independent guard/workspace/native replay, required full CI and actual owner-media verification. Existing verified siblings are not regenerated. Restore prior reviewed commit; retain old media and audit. |

Independent verifier is distinct from implementation. See the existing integration
checkpoint for actual production outcomes, not merely code presence. Corrected36
caption/render acceptance,54retained-cover selection,35caption/boundary reconciliation,
52uncertain wording, physicaliPhone and fresh-source effectiveness remain separate.



### Source-authority adapter impact record

| Change | Dependencies/protected behavior | Verification/rollback |
|---|---|---|
| Versioned measured caption projection and audited occurrence migration | Canonical transcript → original AutoClip captions/draft/export; current media, owner edits, legacy snapshots and native16:9 protected | Nested/point/global-order/partial-word fixtures, migration/source-binding/stale-save tests; no automatic render. Revert code only with pending v2 operations reconciled; preserve all draft/audit/media records. |
| Clean original thumbnail frames | Existing source preparation/cache/leases → original AutoClip local frame picker/cover planner/typesetter → retained cover and existing metadata handoff | Strict extraction, source/export clock, source-change fencing, released reusable lease and browser cleanup/failure/retained-image tests. Historical cover receipts remain valid; no forced regeneration or selected-thumbnail reset. |
| One rendered candidate's canonical operator evidence | Existing two-secret read-only status projection and checksum ledger | Exact identity/bounds/status, numeric reference bounds and no-write tests; no worker restart, transcript export or provider call. |

See the latest `AUTOCLIP_INTEGRATION.md` checkpoint for exact deployment, independent
verifier evidence, implementation-versus-production status and unresolved gates.


### Cold gallery media admission correction

| Defect/root cause | Change and protected dependencies | Verification and rollback |
|---|---|---|
| Production cold gallery emitted every finished-video source plus duplicate publishing players before navigation hid/removed them. Revision refresh also loaded inactive media. Logs showed 57–72s gallery reads alongside 86–91s media requests; exact thread-pool exhaustion was not measured. | Keep finished-player URLs inert until their card is selected; omit duplicate copy players; defer inactive verified revisions. Preserve paused visited players and unchanged refresh positions. Both formats retain their existing authenticated range/checksum/receipt delivery; no backend lock, renderer, approval, native16:9 production or scheduling policy changes. | Isolated request-count regression fails before/passes after; maximum40 mixed clips emit40 inert players; navigation, restored active clip, inactive revision and unchanged refresh are checked. Existing Chromium/WebKit and full release gates required. Revert this scoped UI change without data migration; all saved media and owner work remain intact. |


Normal state application now delegates to the existing finished-player reconciler
after preserving dirty publishing copy. The observed background export had NEW
authoritative state but OLD DOM because only missing cards were reconciled.
The normal-refresh regression fails before/passes after, with no added poller,
iframe bridge, bundle rebuild, provider call or media regeneration. Existing
in-flight owner-decision guards remain intact.


### Authorized upper-band and measured mobile obstruction

| Defect/change | Dependencies/protected behavior | Verification/rollback |
|---|---|---|
| Clean original frame contains embedded comments beneath current overlay headline. Owner authorized pinned original upper-title-band painter as an explicit option. | Original Cover Design painter and frame focus; same queue/options/worker/lease/intent/retention/metadata path. Default and five overlay recipes stay compatible; no image provider/video rerender/native16:9 change. | Actual original Pillow output, focus/hash/size failure tests, receipt identity/idempotency, original UI payload and independent bound-footage composition review. Full-resolution production confirmation remains pending. Revert code after reconciling pending layout jobs; preserve historical receipts and artwork. |
| Mobile inline70vh overrides existing responsive48svh rule and overlaps84px with the fixed scheduling area. | Remove only main finished-player conflicting height; existing responsive class/object-fit policy and all navigation/controls remain. | Actual geometry retained; dedicated360/390/430 browser regression fails before/passes after. Verify production geometry; physical iPhone remains separate. |


The first upper-band CI run exposed an original Cover hydration race: owner
controls could change default layout/frame/style before the pending metadata
read unconditionally restored old settings. The guarded original component now
admits edits and generation only after the required view loads; configuration
remains optional and ok:false (no prior cover) remains valid. Existing artwork,
lightbox and download stay outside the gate. A failed metadata read exposes
explicit retry using a metadata-only epoch, not image-version changes or queued
generation. The original effect cleanup fences stale replies. Actual delayed
HTTP and503 browser faults preserve the displayed JPEG and submit nothing until
ready; explicit retry then produces exactly one upper-band/title/frame request.
No new polling, provider, service, source processing or video render was added.


### Canonical terminal-point caption display impact

| Defect/root cause | Shared correction and protected dependencies | Verification/rollback |
|---|---|---|
| Validated selected terminal point rejected by positive-duration display adapter; normal caption grouping could otherwise show it early. | Exact selected-unit/cut binding permits one display-only point→cut interval after measured speech; private partition barrier reuses original AutoClip grouping. Initial/revision framing proofs retain basis. Canonical timing, acoustics, manual crop, old drafts/media, owner decisions, native16:9 and distribution unchanged. | Retained and translated timing, final Draft packaging, source refs, repeated projection, invalid authority/multipoint/all-point/exclusive-cut tests; initial+revision receipt tests. Required CI and independent review precede selective34 migration/render. Revert scoped code while preserving drafts, receipts and playable revisions. |


### Complete review-state ingress impact

| Confirmed defect | Minimal correction / protected behavior | Verification / rollback |
|---|---|---|
| Clip-status reads replaced shared state without reconciling clean copy first, manufacturing a later false-dirty thumbnail/revision conflict. Native omitted cover fields also differed from empty read values. | Route readClipReview through existing applyReviewState, retaining request guard and existing refreshClipReview/player/save protections. Compare only native optional missing/empty thumbnail absence equivalently; nonempty selections remain strict. No server API, media, approvals, title/copy values, local-draft authority, scheduling policy or native payload change. | Actual clean/dirty browser regression at mobile/desktop plus existing copy/title/cover contracts; required CI and distinct verifier. Preserve true unsaved edits; current38 recovery is limited to the exact proven old INITIAL baseline, with its audit retained. Roll back code without data migration or new render. |

Native index impact plus source-verified dynamic callers include Studio close,
clip-save/processing status and the existing review refresh. Embedded JavaScript
edges are not fully represented by the graph; source evidence remains necessary.
Source25approval/copy/20vertical art acceptance is retained in the existing
integration record. Finish submission and current downstream receipts are
verified separately; never infer scheduling from local projected asset IDs.


## Guest omission prevention and delegated metadata correction

A saved host-only batch must not hide a later episode guest suggestion. Existing
verified directory handles may match the source title with or without `@`.
Unverified names are never converted to guessed handles. Require an explicit
choice at creator Save, Finish, and admission of a new ScheduleMaster handoff.
Keep accepted receipts and submitted batches immutable; do not replay intake.

The existing two-secret operator boundary exposes bounded metadata preflight
and correction at `/api/ripped-shorts/metadata-corrections/{request_id}`. A current
delegated-owner correction appends a signed, source-state/transcript-bound record
to the existing request state. It does not change the original approved copy,
creator batch, clip review, media, or scheduling receipt. Legacy bare-ACK sources
must label the original revision as a consumer handoff reference; never claim it
is a newly recovered historical source approval. ScheduleMaster must independently
match that reference to its immutable accepted context before local application.

The consumer retains the proof beside its existing validation evidence, applies
only the authorized title or unstarted Instagram creator fields, and reads the
result back. `SOURCE_APPROVED` and `LOCAL_APPLIED` do not mean the destination
metadata or invitation was confirmed. Existing published Instagram invitations
are not resent. Provider acceptance is distinct from collaborator acceptance.
YouTube metadata updates require a compatible grant or an authorized signed-in
Studio session; the existing upload configuration must not change silently.
Shared-secret rotation requires reconciliation of previously signed amendments;
there is no new key service or automatic historical proof rewrite.

Tests: `test_publishing_metadata.py`, `test_creator_media_workflow.py`, and the
fresh/saved-host cases in `test_portal_browser.py`. Use the existing CI gates.
Rollback uses the previous reviewed application revision; preserve amendment
history and reconcile affected queued metadata before reverting consumer support.
Do not delete proofs or restore old operational fields without an audited plan.

## Recurrence controls and operational alerts

Preview-first approval requires the exact current media revision as well as the
existing playback, framing, optimistic-version and authorization checks. Legacy
compatibility comes from saved workflow state, never from an omitted field.

New portal problem reports retain their private evidence and alert intent in one
SQLite transaction. The existing maintenance worker processes at most one alert
per pass and no faster than 300 seconds (or its longer configured interval).
Only the existing authorized request recipient receives fixed, content-free text
with opaque request/incident references. No transcript, report text, review token,
URL or raw exception is sent. There is no historical backfill. Newly observed
review-notification failures use this same incident path; ordinary preparation
is not an incident. This is bounded detection at those paths, not full-site
continuous monitoring or permission to change content.

A SENDING claim is durable before transmission. Missing acknowledgement,
transport interruption or crash requires verification and is never blindly
resent. COMPLETE means alert acknowledgement only. The existing doubly
authenticated operator status exposes bounded incident state; it does not mark
issues resolved. Media, owner decisions and scheduling remain independent.

The existing full application-contract CI job now admits top-level Python and
all test changes; expensive media jobs retain their established path scope.
Browser and physical-iPhone acceptance remain distinct from these checks.

### Instagram Reel audience choice

Project settings offer Manual, Trial → Regular alternation, or Randomize Trial /
Regular for new unreviewed 9:16 Shorts. Randomize makes one independent choice per
new asset and stores it; refresh, reordering and later policy changes do not reroll
existing choices. It does not impose a quota or promise an equal split. Each project
has its own assignments. Saved assignments persist by asset
identity; later clips append and do not change earlier choices. Individual
Regular/Trial overrides consume their normal sequence position. Choose Automatic
to return an editable clip to its assigned choice. Saving untouched automatic copy
does not create an override. Saved owner choices and submitted copy stay unchanged;
native16:9 does not consume a sequence position. Legacy projects remain manual
with Regular as the default. No production data migration is performed.

The existing version1 request JSON stores the project policy, assignments, overrides
and optional `random_modes` map. Legacy alternating slots keep their parity-based
choices. Switching policies preserves all existing assignments and affects only
new unassigned assets. No random policy value is sent to a publishing provider.
`caption_checkpoints.assign_reel_modes` resolves concrete modes when project
choices are saved or an approved preview first receives a copy draft. The existing
copy revision, outbox and ScheduleMaster contract receive only REGULAR/TRIAL.
Project saves use a transaction and revision comparison against current copy and
submission state. They neither approve clips nor create scheduling or render work.
Regression references: `tests/test_instagram_trial_reels.py` and the
project-policy desktop/mobile cases in `tests/test_portal_browser.py`. Controlled
deployment and live Trial/provider eligibility remain separate acceptance gates.

The existing 9:16 publishing fields include Regular Reel (default) and Trial Reel. This setting affects Instagram only. Trial is bound to the saved copy revision, approved handoff and durable outbox; stale tabs and submitted assets cannot change it. The last saved choice and unsaved local edits survive refresh. Copy regeneration cannot reset the audience choice. Native 16:9 has no Trial control. Captions, collaborators, media, approvals and schedules retain their existing contracts.

Trial uses manual sharing to followers in Instagram and depends on destination eligibility. It does not remove collaborator invitations or silently fall back to Regular on provider rejection. Local real-browser save/refresh checks passed at desktop and mobile widths; this is not live publishing or physical-iPhone acceptance. Source/consumer contract and mocked-provider tests use no production writes. Release gates remain separate.

### Stable player geometry during metadata loading

`clip_review_ui.finished_cards` reserves the authoritative 9:16 or 16:9 aspect ratio before lazy media admission. Existing responsive width, height limits, containment, controls and revision-bound URLs remain unchanged. No wrapper, renderer, navigation or approval logic changes. Baselines measured portrait player/navigation movement of256px and landscape movement of22px; the two-format local WebKit regression now passes exact player/navigation stability, actual media admission, natural website-feedback save and owner-state preservation.

The native Studio fixture now serves independently checked landscape media instead of reusing a portrait clip. `tests/test_portal_studio.py::test_finished_player_keeps_geometry_when_metadata_arrives` checks encoded fixture size independently from browser metadata readiness, binds the selected asset/source URL and preserves real interaction assertions. It does not assume browser-reported pixel dimensions remain equal to coded dimensions. Other live validation text can still move lower controls; the original Linux report-click cause is not established by this correction. New-head CI, production and physical-device acceptance are separate gates. Rollback restores the prior template; no data migration or media regeneration is required.
