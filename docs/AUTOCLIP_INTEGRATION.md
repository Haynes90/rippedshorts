# AutoClip integration register — Ripped Shorts 9:16

Status: direct engine replacement is active and incomplete. PR139/normalized Studio remain historical deployed evidence; they are not proof of this engine replacement. The latest implementation checkpoint below is authoritative for outstanding work. This register extends the existing Portfolio Engineering Standard and portal capability register, not a replacement playbook.

## Pinned evidence and protected baseline

- Requested external repository only: https://github.com/zhouxiaoka/autoclip
- Reviewed checkout: `autoclip-reference`, commit `45eea05a804e602d0da72098438de5039577762a`. Root MIT license, copyright AutoClip Team; retain license and attribution for reused code. Model/font/transitive licenses still require asset-level verification.
- Ripped main/index: `dd97cea27e23f9fbe55ca20bf2ef647b34cfe9fb`; Check-CodebaseIndex Fresh=True, existing MCP registration unchanged. Last verified production has 26 retained previews; this task has not refreshed or changed production state.
- Tools actually used: Portfolio Engineering Standard v1.5; repository/global instructions; existing portal README/capabilities; native Ripped symbol/search/impact calls; source verification of main.create_clip_file and native create_topic_segment_file; external symbol-map cache (1588 files, subsequent warm queries). Initial cache write EPERM resolved through authorized standard-cache access. Dynamic renderer callback edges are not captured by graph impact; inspect callers explicitly.
- Existing in-progress PR138 and its three local modified files remain isolated in `portfolio-ripped-titles-dec10`. Do not mix those uncommitted changes into this modernization or release them as tested.

## Feature parity and disposition

| Capability | Existing implementation | AutoClip implementation at pinned commit | Gap, dependencies and disposition |
|---|---|---|---|
| Vertical render entry | main.py:create_clip_file; boundary_specification.py; clip_completion.py:render_complete_clip | backend/services/publish_export.py:export_clip; studio rendering | Retain Ripped entry, exact validated cuts, independent audio/decode verification, receipts and fencing. Replace applicable 9:16 filter/planning internals only. Do not call AutoClip produce/import jobs. |
| Automatic speaker framing | active_speaker.py audiovisual tracks; camera_layout.py conservative tiles; main.py:_build_vertical_filter | studio/framing_parts/detection.py shot/face observations; pipeline.py:scan_speakers/auto_frame; geometry.py crop expressions; speaker_tracking.py cues/stabilization | Integrate shot-aware detection/trajectory where independently verified. Existing OpenCV headless 4.11 must remain the single OpenCV distribution. Adapt cancellation/resource budgets to existing worker, not AutoClip runtime installer. |
| Selected speaker | Existing smart/blurred comparison and revision controls in clip_review_state.py and portal | speaker_tracking.py explicit speaker binding and trajectory | Selected speaker UI/identity contract still needs source-backed mapping and tests; spatial face identity is not a verified personal identity. Reuse existing portal controls. |
| Active switching | active_speaker.py | framing_parts speaker_tracking.py and geometry.segment_track | Compare real interview/podcast crops, hard cuts, stabilization, confidence. No automatic migration of approved media. |
| Uncertain/blurred framing | camera_layout.blurred_full_frame; explicit owner-selected blurred revision | framing_parts geometry fit spans; jobs._apply_framing fallback | Retain full composition on uncertainty. AutoClip default fallbacks differ by platform; do not import Chinese platform defaults into existing brand routing. |
| Burned captions | Social copy is distinct from burned speech captions; existing renderer has no new controls installed | studio/caption_appearance.py; packaging_render.py:scene_ass; publish_export subtitle styles/filter | Integrate retained timed transcript adapter and libass rendering. No new ASR authority. Preserve source speech, measured words and speakers. Safe placement must be measured against actual existing destination overlays; upstream presets alone are not proof. |
| Style/toggle | Existing portal revision/save controls | CaptionAppearance and Draft.subtitles; frontend Studio editor | Reuse preset contract with existing portal/save/version handling. Caption/framing changes invalidate only the affected render revision and its approval. Do not deploy AutoClip frontend application. |
| Clip titles | Existing transcript copy generator/editor/transport; independent-title PR138 pending | Studio packaging/post copy | Retain established editorial generation/configuration; import only applicable mechanisms. Preserve exact owner titles. No external selection prompt replacement. |
| Source-frame covers | Current destination contract requires verification before extension | services/cover.py:extract_frame_jpeg, resolve_clip_frame, generate_cover; cover planner | Reuse local source-frame/title layout subset, excluding optional image-provider generation and AutoClip project/job persistence. Bind cover to media/title revision. Asset-level fonts/licenses and destination support pending. |
| Destination thumbnails | ScheduleMaster authoritative | AutoClip publish/export kits and providers | Retain ScheduleMaster; do not activate AutoClip publishers. Actual thumbnail support/scopes and Shorts cover behavior must be verified destination by destination before asserting upload capability. |
| Untitled local import | Existing intake/handoff/transcript contracts | Import/Studio source metadata paths | Test existing import without title/description/transcript; reuse valid retained metadata/transcript. Generate missing content-derived metadata only; no unnecessary whole-source reanalysis. |
| Editorial intelligence | hierarchical_intelligence, intelligence_workflow, selection_specs, brand Docs/Sheets and learning | AutoClip discovery/LLM/ASR | RETAIN Ripped, do not import AutoClip discovery, duration policy, analysis prompts, ASR, learning or output quotas. |
| Native horizontal | main.create_topic_segment_file; existing native selection/copy/review | AutoClip landscape paths | RETAIN unchanged. Both rendering and metadata regression protection mandatory on shared changes. |
| Retention/recovery/approval | durable_jobs, render_recovery, Drive receipts, portal review, outbox | AutoClip Studio jobs/store/export caches | RETAIN existing ownership. No second SQLite, queue, runtime installer, cancellation authority or scheduling state. |

## Integration decision and impacts

Prefer direct, pinned component reuse behind the existing vertical renderer over an isolated AutoClip service. Full-service adoption would duplicate projects, storage, task cancellation, provider settings and publishing; no demonstrated need justifies those costs on the existing 5GB allocation. Importing the full dependency file would also replace framework/SDK versions and install test/MCP tooling unnecessarily. Review only the minimal transitive subset; dependency installation remains subject to existing approval rules.

Flow: approved source/transcript/boundary specification -> existing asset ticket/lease -> vertical framing plan + caption settings -> FFmpeg output -> existing independent media validation -> Drive receipt -> portal media revision -> genuine owner approval -> existing ScheduleMaster outbox. Metadata/collaborator changes must not render video; title change invalidates only the corresponding cover/metadata. Keep stale media approvals invalid and prevent frozen-batch mutation. Keep boundary timestamps authoritative, not reinterpreted by AutoClip Scene conversion.

Implementation sequence: protect native 16:9 and current 26 receipts; qualify minimal AutoClip geometry/detection and caption dependencies; integrate one vertical entry with versioned settings; connect existing per-asset portal revision controls; integrate local title-cover subset and supported destination fields; verify real-media cases; then retire only replaced legacy branches. Rollback uses prior app revision and preserved historical artifacts/settings; no destructive migration.

## Verification evidence and open gates

A direct local import of the pinned caption_appearance module, using existing isolated dependencies, exercised all 144 font/size/color/position combinations and rejected an invalid position. Evidence `.railway-operator-tools/AUTOCLIP_CAPTION_PROBE.json`. This proves preset resolution only: not safe placement, synchronization, video playback, integration or production readiness. No AutoClip dependencies installed, provider calls made, media regenerated or production changes performed.

Required real-media coverage remains pending: untitled import, single speaker, two-person interview, multi-speaker podcast, existing vertical footage, blurred full-frame and previous failures. For each: framing confidence/fallback, exact speech/audio, caption synchronization/safe region, source-frame cover/title, per-asset regeneration and revision/approval consistency. Reuse current portal Chromium/WebKit suite; physical iOS remains a separate unverified device gate. Source media must be retained or rehydrated only when a legitimate render dependency exists, within 5GB and existing admission/cleanup guards.

Remaining gates: model/font attribution, minimal import closure, current installed codec/libass capability, real-media crop evaluation, platform-specific thumbnail capability, settings-to-render identity tests, resource peak measurement, affected CI, controlled deployment and actual owner-session acceptance. No feature is marked integrated/deployed based on upstream documentation or local preset tests.

## Implementation progress — 2026-12-13

Worktree `feat/autoclip-vertical`, baseline dd97cea27e23f9fbe55ca20bf2ef647b34cfe9fb. Reused pinned AutoClip YuNet detection, shot splitting/frame sampling, speaker voting/stabilization, crop geometry, caption presets/spatial wrapping/grouping/escaping and actual-source frame extraction. Model MIT attribution and source checksums are retained. No additional dependency, installer, database, worker, service, transcription or publisher is introduced. Estimated word/screen timing functions are excluded; caption display intervals do not modify retained speech evidence or validated cuts.

Retained: existing transcript/semantic/acoustic contracts and independent export validation; whole-camera/context protections; native horizontal renderer; editorial frameworks/brand configuration/learning; authentic owner decisions and review history; collaborator/copy contracts; existing Drive/SQLite evidence, leases, executor, watchdog and cleanup. Replaced: 9:16 render-entry implementation. Modified: existing portal settings/title controls, visual-only specification rebinding, asset ticket identity and exact-revision retention/recovery. Removed from the imported subset: upstream app/jobs/store/installer/publishing and unused geometry/time-estimation paths. Legacy compatibility helpers are not yet retired pending full replacement acceptance.

New behavior: per-asset framing/caption changes preserve prior playable media and audit records, require review of changed media, reuse validated speech without another model call, reconcile uncertain retained outcomes and stop deterministic unchanged retries. Caption/title/collaborator edits preserve exact human wording. Title changes generate only metadata/covers; collaborators do not render media. Cover intents reconcile accepted uploads before any retry. Production technical sessions remain read-only.

Evidence to date: 144 caption preset combinations; 24 existing framing/review tests; 36 render/finalization/collaborator tests; 29 cover/decision/error regressions; visual-only rebinding fixtures across TCB, TDOG and Agape; revision success/failure/restart fixtures. Counts overlap and are not summed as independent tests. Initial full local suite:1196 passed/5 failed/13 skipped, including two failures independently reproduced on unchanged main in Windows, an obsolete source-string assertion, a DOM harness selector gap and a suite-only read-only check affected by asynchronous optional cover work. The latter fixture/behavior gaps were corrected and targeted tests pass; exact-head required CI remains pending.

Actual local retained-media controls rendered three modes at1080x1920, each fully decoded with6214932 decoded audio bytes and a title cover, using0model/provider inference calls. Initial timings47.875/49.406/49.156seconds. Subsequent grid safety and spatial wrapping changes require affected final render verification; those earlier measurements are not claimed as final-candidate acceptance. Source169827057bytes was reused from its existing Drive identity and SHA25626a6fa17024822da2f7f509ad34db244771417fa4b2bc852bb0ac815036c559a. No production source download or media regeneration occurred.

Fresh production baseline: deployment e822c156-544f-41f8-9fcf-edbc9c05439c, SHA dd97cea, one healthy worker, /data volume, normal startup, auto-deployment disabled, unchanged configuration fingerprint. Current request97dab588 contains26 playable previews and19 persisted verified website approvals; preserve the current records, not the earlier zero-approval snapshot. Two other live galleries contain23 and20 previews. One older historical bearer link is expired; no authentication policy was weakened or session record modified. Evidence is in AUTOCLIP_PRODUCTION_BASELINE/AUTOCLIP_GALLERIES_BEFORE.

Remaining release gates: final actual-footage verification for affected controls, Chromium/WebKit persistence and ambiguity tests, exact-head CI, diff-impact review, controlled deployment, unchanged media/owner-state checks and live owner-facing control availability. Physical iPhone acceptance is distinct and pending. ScheduleMaster currently has no thumbnail field on IntakeAsset; a generated retained cover is not proof of provider thumbnail delivery. Current title transport remains compatible; provider-specific cover delivery must not be falsely claimed. No scheduling or publishing is authorized.

### Final local verification update

The rendered-browser regression exposed missing caption-style option interpolation before release. Corrected at the generated control; the test now verifies default style, unsaved settings after reload, committed-response502 reconciliation, one request, unchanged owner decisions and no scheduling. Chromium:8passed. Windows WebKit:7passed/1explicit Windows audio limitation. Linux WebKit audio remains a required CI gate; physical iPhone remains unverified.

Final local retained-footage renders:1080x1920,35.232047seconds, full decode and6214932 audio bytes each; blurred44.578s/single52.000s/active49.078s,34 measured caption events. Selected/active fallback was exercised; this is no claim of infallible speaker identification. Title cover uses the actual rendered frame. No model/ASR/provider inference calls and no production media changes.

Compatibility limit: ScheduleMaster IntakeAsset has no thumbnail transport field. The retained cover and authenticated preview are available in Ripped Shorts; delivery of a custom thumbnail to a destination is not represented as integrated or verified. The existing video_title transport is reused without a ScheduleMaster deployment.

Additional local footage controls used six-second single-camera, two-person and already-vertical crops derived from the same retained source, explicitly not independent new sources. All fully decoded with nonzero audio;15.015/20.219/15.781seconds respectively. Actual active-mode crop trajectories were exercised. Source title cover produced a checked JPEG.

Final broad local run:1201passed/3failed/14skipped,60subtests. Two failures reproduce on unchanged main on Windows path handling. The third was a physical SQLite file comparison with pending fixture WAL writes; settling setup WAL before the unchanged-file assertion resolves it,18affected tests passed. No diagnostic endpoint behavior was changed or assertion weakened. Required Linux CI remains authoritative for release.

CI caught a dependency-boundary regression in the dependency-free stored-transcript gate: setting vertical context imported the full renderer and Pydantic. Moved the shared ContextVar to the existing lightweight runtime adapter. The unchanged gate now passes with site packages disabled (12tests,2codec skips locally);17affected component tests pass. Actual renderer/validation behavior is unchanged.

The complete Linux gate exposed a second environment gap: its real-render tests executed the new engine without the application's declared Pydantic/OpenCV dependencies. The dependency-free unit boundary is preserved; the actual-render job now installs the existing requirements, like the production image and other regression jobs. No new dependency or weaker assertion is introduced. Local alignment/index-refresh execution was blocked twice by permission-review service timeouts, before either command started; production stays unchanged pending all release gates.


## Release and acceptance closeout — 2026-12-13

PR139 tested head e68dc5e7e78c71b3baf1bc0ee597022408b06023 merged as e4089ef874e8e0c537dbc395ed4a9150c47c3d55 and deployed through the established Ripped-only procedure, deployment d19a17a1-f6d6-4709-8009-074c41de9e02. All six checks passed, including1211Linux regressions/60subtests. Command approval recovered; exact-commit freshness and diff-impact completed without repeating successful media controls. One healthy worker, normal startup, /data unchanged, auto-deploy false and configuration fingerprint unchanged. Fresh disk baseline:2988150784free/4838498304total bytes; no volume expansion.

All three production galleries preserve existing media, captions/titles, collaborators, owner decisions and scheduling state:23/6,20/14,26/19playable/current approvals. Only the new false cover_ready projection was added. Live authenticated Chromium verified20Shorts/6highlights,20video editors,19copy title fields, no console errors, playback progression/seek/pause/resume for one clip in each format, decoded audio bytes88509/88042, desktop and390px layouts with no horizontal overflow. No production owner action or regeneration. Human audibility and physical iPhone remain separate; viewport/browser evidence is not device acceptance. The extension was unavailable; reuse the existing working Playwright setup for subsequent checks.

### Final optional-cover contract

The confirmed transport gap is corrected through existing Ripped copy saves and ScheduleMaster IntakeAsset. An optional explicit owner checkbox selects a retained cover receipt, exact media revision and title. Selection is persisted/audited, clears for changed title/media, survives reload/interrupted responses and cannot be submitted by technical sessions or after batch freeze. Historical media, approvals and unselected cover evidence remain. Cover generation alone never creates editorial approval. Legacy payload/copy hashes remain identical when no cover is selected.

ScheduleMaster uses existing thumbnail_url/status and frozen asset/workflow evidence: no schema, queue or service replacement. Instagram Reels receives a checksum/size-bound URL through the existing signed Drive proxy; Facebook Page Videos receives checked JPEG bytes in the same video upload. YouTube retains the independent approved Short title and accepted video ID, waits for processing, verifies channel/title, then applies its cover with a durable pre-call intent and response receipt. Unknown outcomes never replay video/image uploads. Existing permissions and publishing gates remain; missing account capability/read permission is an explicit hold. Stories/carousels and other unconfigured destination mechanisms do not gain thumbnail support.

Current provider documentation was checked: YouTube thumbnails.set supports Shorts after processing succeeds; Instagram supports cover_url; Facebook Page/videos supports thumb multipart. These are supported API contracts, not proof of actual account/provider delivery. No live scheduling, provider media upload or publication is performed during integration acceptance. A genuine owner-selected cover and separately authorized delivery are required for live provider appearance/readback.

Retired after replacement verification: unused main._build_vertical_filter and main._build_crop_filter entries. Shared historical geometry/plan helpers and existing artifact compatibility remain; the active9:16 path uses AutoClip components exclusively. Native16:9 renderer and editorial discovery/frameworks/learning are not changed.

Verification reused: six actual retained/derived footage controls,144preset combinations, PR139media checks and preserved gallery receipts. Added targeted explicit-cover/cross-repository/intake/provider/tamper/unknown-outcome tests. No new source, transcript, model call, infrastructure or production media render. Brand logos, advanced transcript editing and additional framing modes remain deferred.

Closeout verification:9explicit-cover/untitled/cross-repository tests passed;25affected portal/copy tests passed in Chromium (one local cross-checkout test omitted when its root was unset; the separate configured cross-repository test passed and is required in CI). The new interrupted cover-save scenario also passed WebKit. ScheduleMaster PR30 contains the existing-provider transport; final head16b06f813c9c24716b03e78aefa5e07829838059 adds frozen-payload digest verification before serving/applying images. Instagram signed cover URLs bind exact size/SHA256; ordinary video signatures remain unchanged. No new real-footage render or paid provider analysis was needed.

CI contract-access correction: the default Ripped GitHub Actions token cannot read private ScheduleMaster. No additional credential or permission was introduced. Both existing suites now verify the same versioned wire fixture (SHA256550d361279adb60b565cbfef601a5affeb3f4701207fba266b4220ce81df1e1d, consumer model blobb761d5bbc6d3f1a2b903052ecfa241941eeeb281), and direct local producer-to-consumer model/hash replay remains enabled and verified. CI gains always-running wire assertions instead of a private checkout or a skipped contract test. Provider implementation also uses the existing recovery-attempt budget for processing waits and explicit authorization/unknown-outcome states; the canonical wire contract is unchanged.

Final outbox recovery contract: the existing fallback Sheets outbox also reconstructs assets during restart recovery. Added optional thumbnail_json/media_revision to that same producer/consumer so the approved cover and copy digest survive recovery. Existing owned-column/formula protections and immutable receipts remain. Isolated recovery tests cover both directions; no production outbox is submitted or replayed.

## Studio frontend integration — December 2026 (current implementation)

Pinned upstream remains45eea05a804e602d0da72098438de5039577762a. Existing main
b0e23094957fbd574f9b96299f31d84057bac05b is the release baseline. No previous
backend assessment or completed mode renders were repeated.

| Component | Decision and host boundary |
|---|---|
| captionAppearance.ts | Direct unchanged reuse; same four-axis presets as the existing Python renderer. Preview positions consume the renderer's caption-margin calculation. |
| editorReducer.ts | Direct unchanged reuse of30-entry undo/redo/coalescing and save reconciliation, with a host Draft type containing one immutable passage. |
| Segmented/Btn | Selected unchanged implementation bodies; unrelated UI providers excluded. |
| StudioEditor / EditorStage / EditorInspector | Adapted React island in the existing Edit Video disclosure, with source/export distinction, crop drag/snap, caption sample/controls and three compact tabs. Existing auth, asset IDs, save handlers, leases, renderer and receipts stay authoritative. |
| ExportCover | Adapted actual-frame/time, title, supported plain/impact/card styles and preview/confirmation workflow. No upstream image provider or publishing API. |
| useDraftPersistence | Adapted revision-bound local backup in the existing ripped-video namespace; old saved settings migrate. No project API/autosave authority. |
| useEditorFraming / useEditorSubtitles / useEditorPlayback | Evaluated, not imported whole: project/installer/timeline/transcript-edit APIs conflict with host ownership. Existing Ripped framing, measured-caption, bounded media and revision contracts are retained. |

Provenance uses exact Git-blob SHA256 (not Windows worktree hashes), recorded in
studio_frontend/PROVENANCE.json. Upstream MIT and React/runtime notices accompany
the self-hosted bundle. React18.3.1, ReactDOM18.3.1, esbuild0.21.5 and
TypeScript5.9.2 match the pinned lock; the owner approved the minimal isolated
build installation. No production Node service/runtime or external CDN is needed.
Existing browser CI verifies types and deterministic bundled assets.

Manual horizontal crop is optional normalized0..1 data in the existing visual
settings contract, with deterministic rendering instead of another tracking engine.
Caption corrections reference exact measured caption-page identities, preserve all
timing/source words and live only in versioned visual revisions. Unknown references,
nonfinite numbers, malformed data and frozen/technical-session writes fail closed.
Legacy settings without these optional edits retain identical fingerprints. Existing
construction/specification rebinding and independent media validation remain in use.

Thumbnail options add a validated current-video frame, independent artwork text and
supported style to the existing cover receipt identity and upload intent. The approved
YouTube title remains unchanged and remains the v1 ScheduleMaster title/media binding.
Exact repeated requests reuse their receipt; uncertain uploads retain existing holds.
No ScheduleMaster deployment, new publisher or optional image service is introduced.

The owner header now retains title/expiry, source-level brand collaborators and review
progress. Internal workflow/status/construction diagnostics remain in existing backend
and authorized operator APIs instead of the owner page. Clip title/metadata/player,
navigation, Restart Video, editor, transcript/context and approval/rejection reuse the
existing components. Rejection reasons and feedback use the same ledger and learning;
technical issues use adjustment reporting and remain excluded from negative topic
weights. Progressive copy, collaborators, favorites, holds, thumbnails, exact saves
and final scheduling gates remain intact. No owner decisions or publications are made
by technical verification.

Source draft preview reuses the existing authenticated, identity-checked source GET
only when the verified local source remains available. It never downloads/retranscribes
on editor open or extends source retention merely for editorial review. After cleanup,
the verified output and caption appearance sample remain usable; crop/source preview
is explicitly unavailable. An explicit revised render uses existing retained-source
recovery. Draft previews cannot satisfy final media approval. Native16:9 keeps its
existing comparison/adjustment and production routes, with no vertical editor/renderer.

Current verification:38focused backend/retention contracts passed; Chromium18browser
cases passed; WebKit17passed/1existing Windows audio limitation. A new combined
retained-footage control was necessary for new crop/text/style behavior:35.232047s,
1080x1920, full decode,6,214,932decoded audio bytes,34caption events;26.703s render.
One selected1.5s-frame cover with independent artwork text passed. Source SHA256
26a6fa17024822da2f7f509ad34db244771417fa4b2bc852bb0ac815036c559a, outputSHA256
4fe42d4287d20baf08fa8675b1db2f03614bd0167e3f120e14c5f7229ce73b4e.
Zero provider/model requests, production uploads or production changes for this control.
It is isolated feature evidence, not owner approval, a publication or autonomous success.
Required CI and controlled deployed preservation/live checks remain release gates.

Supersedes the old inline framing/style controls, not historical artifacts/settings.
Advanced timeline/full-source transcript editing, logos/templates and unrelated
enhancements remain deferred. Physical iPhone and actual provider thumbnail delivery
remain distinct owner/account acceptance limits. Do not retry unchanged authorization
blockers or automatically regenerate approved media.


Release-gate follow-up: the explicit website pre-render candidate-selection route
remains available; operational/held diagnostics are removed only from the owner
gallery, with all seven-state fixture records still asserted through the existing
API/diagnostic renderer. Updated assertions preserve independent source-range,
selection, media-denial and scheduling protections.55affected contract tests pass.
The Studio canvas now reserves known vertical dimensions before metadata loads;
the WebKit save test observes the actual request and durable revision.19WebKit
cases pass locally with one existing Windows audio limitation. The earlier isolated
Linux360WebKit click failure did not retain enough evidence to establish a unique
cause; the expanded request/geometry assertions and exact-head CI remain required.
No existing valid media was rerendered to investigate the browser failure.


## Engine replacement directive — active, not accepted

The owner supersedes the earlier host-reimplementation boundary. Applicable vertical
editing/rendering/export/cover behavior must directly reuse pinned AutoClip as a
coordinated system. Existing adapted Studio remains production baseline only until
parity is proved. Do not describe the previous filter/preset integration as complete
engine replacement. Native16:9 and the Ripped owner review shell remain protected.

Pinned original editor, hooks, export state/poll/save queue, timeline/types and core
render/cover modules are staged byte-for-byte in autoclip_components/upstream_studio.
PROVENANCE.json records exact hashes and upstream-lock package versions. They are
not wired, import-complete, runtime-qualified or deployed. The provenance regression
only verifies source integrity; it cannot establish functional acceptance.

Confirmed host lifecycle gaps: StudioEditor keeps initial data/current export and
has no render-completion polling/selection. refreshClipReview marks a changed media
revision stale; openStudio rejects a revision mismatch rather than selecting its
completed export. Original useEditorExport/draftExportState/pollWorkspace/saveQueue
provide the missing coordinated behavior and must replace, not duplicate, those paths.

Read-only current owner gallery observation: Shorts34/35 both have complete v1 edits.
Both verified exports played; toggling captions switched to retained source, played
without a Chromium media error and made no production writes. This does not reproduce
or disprove physicaliPhone failure. ENGINE_PLAYBACK_OBSERVATION retains exact revisions.

Direct upstream component imports require more than previously authorized React-only
dependencies: exact package list in PROVENANCE.json. No additional dependency install
has been performed. Native download/telemetry/publishing/template-installer application
boundaries must be mapped or disabled through explicit host adapters, never introduced
as independent services. Upstream project-local JSON store is not adopted as a second
source of truth: existing immutable ledger/worker/approval/storage boundaries must map
to upstream Draft/Workspace/RenderJob contracts. Source transcription remains Ripped
authority. Optional external cover generation must remain unreachable; reuse local
frame/cover rendering. Never accept upstream clean-render fallback as success when
requested captions/effects are absent. Independent Ripped media validation stays.

Next implementation gate: approve required isolated frontend package installation;
then wire original components through host adapters, replace worker render call with
upstream render_draft, add visual frame/cover API adapters, and prove parity before
retiring existing vertical implementations. No merge/deployment or new render occurred.


### 2026-12-15 — authorized dependencies and direct-engine implementation checkpoint

Branch `feat/autoclip-engine-direct`, base0035cc0c7bf940c65efcd8bddb1355d9a452e460.
Production remains e840e4de5e71995203152ba4f00d67f166d8c69a; no service/config,
owner decision, media, source, scheduling or publishing changes in this checkpoint.

Six authorized upstream-lock frontend pins installed once in the existing isolated
build environment, scripts disabled: antd5.27.4, axios1.21.1, i18next26.4.2,
react-i18next17.0.14, react-router-dom6.30.6, zustand4.5.7. Completed `npm ls`
passes; exact package/installed/lock versions agree. Lock SHA256
1ceee86562fe8e6373005118fefb9d813d50f96b014f3a413114ad5ab2572461 remained
unchanged during audit. Audit:1high/2moderate,0critical package findings, covering
React Router advisories and existing esbuild development-server advisory. No audit
fix or silent version changes. Fixed bounded internal router paths, no SSR and no
esbuild server narrow reachability; final host/API security review is still required.

Original StudioEditor, stage/inspector/topbar, saveQueue, pollWorkspace, persistence,
framing/subtitle/playback/source-preview/export hooks and ExportCover now build as
one coordinated editor in an isolated same-origin host entry. Full strict TypeScript
check passes. The build metafile excludes PostHog, Tauri and independent publishing.
Host compatibility modules replace application API, desktop, telemetry, installers
and independent store boundaries. Nothing is mounted in the production portal yet.
Original rendering/model/packaging/geometry/cover sources and licensed fonts are
manifest-checked. Namespaced import adaptation avoids a global `backend` alias.

Confirmed adapter requirements, reproduced locally: unique per-asset draft scope
prevents local-cache collisions; authoritative latest export identity restores failed
job visibility on reopen while retaining the previous completed video; the original
topbar's clean-source shortcut must not bypass edits in source-preview mode; the
original global border-box prerequisite prevents8px mobile input overflow. These
are host adapters, not replacement editor implementations.

17deterministic provenance/lock/authority/fencing/output-preservation tests pass.
Isolated Chromium API-double acceptance passes autosave, one explicit render per
click, background polling/completed-revision selection, failed-revision preservation,
reload, actual visible frame images/selection and360/390/430/1280layouts. No page
errors or horizontal overflow. This is not production database/worker acceptance.
The API double initially altered a completed job when injecting a later failure;
that fixture defect is corrected. Browser request cancellation during reload can
produce a server-side ConnectionAbortedError; no browser/media failure was observed.

One actual original-renderer control reused retained footage:35.232047s approved
passage,1080x1920,35.233s export, full decode and6,752,000decoded PCM bytes,
71.875s including verification, no renderer warnings or provider calls. Source SHA
26a6fa17024822da2f7f509ad34db244771417fa4b2bc852bb0ac815036c559a; output SHA
1760281ba3761037b7c16e96a5927b6bebb52e14e997f5b648654d16d4f2f2f2.
Local ffprobe is absent: the probe boundary used measured OpenCV/FFmpeg facts;
actual encoding/decode/audio ran. Production Docker already includes ffprobe.
An initial missing atomic-file helper was detected after encoding; the incomplete
host replacement was removed in favor of the original output_branding module with
branding disabled. Original atomic replacement passes a deterministic file test.

Visual inspection does NOT accept caption-style parity: podcast_en/pop emits inline
accent/white resets that override selected color and can derive karaoke word times
when exact words do not match edited text. Evaluate the original whole-cue classic
path with retained measured cue identities; do not fabricate word timing or claim
this control proves every caption preset. Preserve this export, do not rerender it.

The original local cover_design.design generated an actual1080x1920cover from a
selected1.5s frame in2.313s, SHA
69c6e7e3517a3fa3b49a2cff33b75a5fc302b620938418e6055d88f2c294fd98.
It used local Pillow13.0.0 already installed in the Codex runtime, zero image/vision
providers and zero uploads. This does not prove all recipe styles, final confirmation
or destination delivery.

Release prerequisite: pinned AutoClip pyproject declares Pillow==13.0.0; current
Ripped requirements omit Pillow. Its existing original title/cover modules import
PIL, so production cannot import them reliably until this backend dependency is
explicitly authorized for backend installation. A one-line requirements pin is prepared
for review, not installed or deployed. The six-package frontend authorization does
not authorize silently expanding the backend dependency set. No production install
has been made. Reuse the existing local Pillow13.0.0 for tests.

Outstanding implementation: durable Draft/Workspace/RenderJob projection over the
existing SQLite ledger; authenticated host API/media/frame/cover adapters; connect
explicit original-engine exports to existing vertical_edits lease/retention/receipt
workflow; exact immutable export playback; whole-cue caption/style parity; all three
framing controls/real outputs; native16:9 and owner-state regressions; WebKit and
physical iPhone distinction; required CI and scoped release. Retire the old adapted
9:16 engine only after parity. Do not deploy this incomplete branch. Production,
ScheduleMaster, AudioMaster and current publishing behavior remain unchanged.

Evidence retained in existing operator directory: ENGINE_NPM_COMPATIBILITY.json,
ENGINE_NPM_AUDIT.json, ENGINE_IMPORT_IMPACT.json, ENGINE_PYTHON_IMPACT.json,
ENGINE_TYPECHECK.txt, ENGINE_EDITOR_ACCEPTANCE.json, ENGINE_DIRECT_RENDER_ACCEPTANCE.json,
ENGINE_DIRECT_COVER_ACCEPTANCE.json. Reuse their valid scope; do not reinterpret
isolated fixtures or encoding as live owner acceptance or autonomous reliability.

Index/checkpoint verification: existing CLI built the missing isolated branch index
(364files,3181symbols,0parse failures), with the main MCP registration unchanged.
Native impact_of(vertical_edits.py), find_refs(studio_editor.data), scoped source
reads, TypeScript AST import closure and Python import impact informed adapters.
Branch diff-impact against0035cc inspected145changed paths,133affected files;
17unresolved paths are binary fonts/images with no symbol definitions. Dynamic
callback/import boundaries were checked explicitly. Staged Git blobs for101pinned
source/assets match recorded SHA256 exactly. Host-authored diff checks pass; four
upstream font licenses retain original trailing spaces and publish_export retains
an original final blank line. These pinned upstream bytes are not reformatted.


## 2026-12-16 direct-engine integration acceptance checkpoint

Production remains e840e4de5e71995203152ba4f00d67f166d8c69a, deployment
3abebd8a-57b7-41f8-9028-1b840d602850. Read-only operator verification: one worker,
normal startup, /data, automatic deployment false, config fingerprint
1014f04b33116eeb93d851247a512be913ea4967700aba728f8db2fce881c9c1.
Four protected galleries retain 23/20/26/25 previews (94 total); current TDOG
893b78ec retains zero owner reviews. No production mutation, scheduling or publication.

Implemented: original coordinated StudioEditor/Stage/Inspector/Topbar, playback,
Draft persistence, save queue, workspace polling, export selection and visual cover
components are now connected through the existing authenticated review API, generic
SQLite evidence ledger, vertical_edits executor/leases and immutable Drive receipts.
No AutoClip project store, application backend, installer, provider, transcription,
publisher or secondary queue is enabled. Original source bytes remain manifest-bound.
The custom vertical output/cover FFmpeg engines have been replaced with original
render_draft and local cover planning/typesetting. Legacy media/settings and cached
frontend assets remain compatible; old custom editor is not mounted by new pages.

Confirmed adapter defects corrected: colon asset routing; source-to-output cover
frame clock; stale thumbnail revision rejection; malformed gateway requests; exact
saved Draft binding in export admission; background status persistence; editor close
calling the read-and-refresh contract rather than resetting state with undefined;
301–371px embedded mobile toolbar/transport overflow; unavailable cleaned source
replacing a playable export; and distinct crop Drafts sharing a legacy render ticket.
The optional vertical_draft_revision now participates in the existing render ticket
and visual-only boundary rebind. Historical tickets without that field are unchanged.
Verified legacy whole-camera regions are bound through Draft, source preview,
original frame detection and original output graph; arbitrary regions are rejected.

Pillow13.0.0 installed in the isolated backend, pip check clean, production pin ready.
Frontend security exceptions: react-router-dom7.18.7 and esbuild0.25.0, same router/
builder architecture; the other approved exact pins remain. Full npm audit reports
zero findings. No lifecycle scripts/native installers/telemetry were enabled.
Owner-authorized fonttools4.69.1/brotli1.2.1 are build-only. The pinned original serif
WOFF2 subsets were verified, decompressed/merged into a6,343,008-byte TTF, SHA256
a7aa503906d21b5f335fff2d4208d6ce366df5d4c57a21babd92b9cc1f1dd9e5.
Exact original family-name binding was confirmed by FFmpeg fontselect; outlines and
editorial content were not redesigned. Browser and renderer use the same bundled
font data. Upstream's platform-specific Rounded family is unavailable on this host;
its bundled sans fallback is explicit in the editor. This is not a distinct rounded
face acceptance claim. SIL licenses and bundled dependency notices are preserved.

Actual changed-condition retained-footage evidence:35.233s1080x1920 outputs, full
decode and6,752,000 decoded audio bytes each. Whole-cue/crop18.906s; true serif
caption17.813s; original single20.468s, active18.984s and blurred18.953s. One1.86s
original scan was reused. Single and active produced the same crop track for this
passage; this does not demonstrate an actual speaker switch. Five local original
cover recipes generated1080x1920 images in under0.6s each. Zero provider calls or
uploads in these controls. Local ffprobe is absent: only its probe boundary used
actual OpenCV/FFmpeg measurements; actual encode/decode/audio ran. Linux CI's real
FFprobe gate remains required and now extends the preserved real-render regression
through original Draft save, worker, receipt, exact completed export and stale approval.

Local evidence:29 contract/provenance tests passed;43 affected identity/boundary/
recovery tests passed with2 local FFprobe skips;46 prior affected component tests
passed with2 such skips. Eleven original-editor browser tests passed in Chromium
and WebKit at360/390/430/1365, including save/refresh, background admission, previous
media preservation, frozen protection, original frame images/cover confirmation,
native16:9 isolation and owner-state preservation. Five WebKit shell/navigation/
progressive-approval tests passed. Additional crop-gesture/style/undo and cleaned-
source cases are being verified; do not treat earlier runs as coverage of later edits.
Strict TypeScript and reproducible bundle checks passed. Final CI/release not yet run.

Index evidence: native find_symbol(_ensure_render_source), impact_of(vertical_edits)
and impact_of(preview_ticket) plus branch CLI update/impact and scoped caller/tests
reads informed host adapters. The TypeScript graph has name-collision edges, so
actual imports/build metafile independently establish the module boundary. Main MCP
registration remains unchanged. No cross-application contract changed; ScheduleMaster
and AudioMaster deployments/configuration are untouched.

Remaining gates: final affected tests, source-region browser equivalence, active-
speaker switching on a passage with demonstrated speaker changes, final diff/index
impact, exact-head CI, scoped production release/preservation/playback. Physical
iPhone and owner-authorized destination thumbnail receipt remain separate pending
acceptance. A cleaned full source is not downloaded on editor open; the previous
export stays playable, Draft edits persist, and explicit rendering uses existing
source recovery. Interactive source preview needs retained/recovered source bytes.
No autonomous reliability success is counted from this engineering-assisted work.

Evidence lives in the existing operator directory: ENGINE_PRODUCTION_BASELINE_CURRENT,
ENGINE_GALLERIES_CURRENT, ENGINE_NPM_AUDIT_AFTER, ENGINE_WHOLE_CUE_ACCEPTANCE,
ENGINE_SERIF_CAPTION_ACCEPTANCE, ENGINE_FRAMING_ACCEPTANCE, ENGINE_COVER_RECIPES_ACCEPTANCE,
ENGINE_FONT_CONVERSION and ENGINE_SERIF_PROBE JSON receipts. Reuse matching artifacts.


Additional final-gate findings: source portrait sizing inside an indefinite-height
fieldset resolved to zero width/font size. An explicit aspect-derived width fixes
actual visible captions/crop interaction; the browser test now asserts nonzero stage
dimensions and performs a real pointer drag, caption appearance changes and Undo/
Redo before checking persisted values. A known4xx export rejection cannot reconcile
against unrelated legacy media, and ambiguous export readback requires a genuine
admitted original-engine job. Prior completed original-engine revision numbers are
resolved from the existing immutable success/audit pair while a newer edit is pending.
The frontend HTTP adapter fault-injection test runs in the existing browser gate.
The converted font is reproducible offline using tools/convert_autoclip_font.py and
the recorded original subset hashes; no build-tool package ships in production.


### Final framing and release-gate checkpoint

The retained six-second two-person control demonstrated real active-speaker changes
(crop centres0.837 to0.517 at3.3s; original scanner/tracker). It also reproduced a
host mode-binding defect: ambiguous Single Speaker incorrectly followed the same
changes. The adapter now feeds only the original selected speaker's observations
to the original tracker; no confident speaker uses its existing full-frame fallback.
No new detection/tracking algorithm or threshold was introduced. Both regression
checks failed before and pass after correction; all20 engine contract tests pass.
The corrected single export decoded fully with1,152,000 audio bytes in5.312s, SHA256
2004c455fae680a44689e367663b83658b426ec45b25aecc22501f0578ff01f6.
The unchanged active export SHA256 is
4a9cd25ffb1adaae39692a73a0589a40564664adee05932f24ac6f36f3f33184.
These are isolated retained-footage controls, not new owner assets or approvals.

The final local suite recorded1267 passes,35 skips,60 subtests and six failures.
Three exposed adapter/test-boundary issues plus one iframe-reload regression, all
corrected and verified by focused checks. The actual render needs Linux FFprobe;
two storage lifecycle failures reproduce on untouched main0035 under this Windows
host. They remain visible; no storage safeguards or assertions were changed.
The existing real-render CI test is extended through the original Draft/export,
worker/retention receipt and exact completed revision without removing old checks.

An isolated environment compatibility blocker (FastAPI0.165.1 with OpenTelemetry
API1.46.0) failed before endpoint execution. Verified upstream patch0.165.2 fixes
the positional logger call (fastapi/fastapi#16881); only that existing isolated
dependency was patched, pip check passes, and no exporter was enabled. This is not
an AutoClip or portal defect. Production requirements are otherwise unchanged.

Final branch-index queries cannot resolve the newly introduced namespaced adapter
edges. Scoped original pipeline imports and the build metafile verify actual
consumers. Framing changes affect only applicable portrait modes. Source boundaries,
16:9 selection/rendering, copy, review decisions, ScheduleMaster and AudioMaster
contracts are protected. Release CI and production effectiveness remain required.


Final affected gates:13 WebKit tests passed (including ambiguous export admission,
360/390/430/1365 layouts, actual crop gesture, caption style/text/Undo/Redo, durable
save, background export/navigation, previous revision, visual covers and cleaned
source). Five changed Chromium cases passed; earlier unchanged gate results remain
applicable.33 engine/project/provenance checks pass. A reproduced embedded JSON
script-termination defect is corrected by escaping '<' as a JSON Unicode escape;
the failing trust-boundary regression now passes. Strict TypeScript and byte-exact
bundle checks pass (836877 JS bytes,110845 CSS bytes,1514 modules, no forbidden
application/telemetry/publisher dependencies). npm audit reports zero findings.
107 original pinned source blobs pass manifest integrity verification.

Exact-head remote CI, controlled deployment and production effectiveness have not
yet run at this checkpoint. Physical iPhone acceptance remains unavailable; WebKit
coverage is not a physical-device claim. No scheduling/publication was performed.


### Exact-head CI findings and corrections

PR147 first Linux gate:1281 tests passed,28 skipped; two failures exposed the
portrait source-audio error contract and POSIX-only FFmpeg diagnostics. The host
portrait entry now applies the existing source-audio preflight before encoding.
The original AutoClip POSIX limiter prefixes FFmpeg with `nice -n 10`; the host
diagnostic adapter now recognizes that exact original wrapper rather than assuming
FFmpeg is argv0.47 affected checks pass locally, including direct/wrapped-command
fault injection. No silent-media requirement, FFmpeg assertion or fallback was
weakened. Required final Linux CI remains authoritative.

The first index build reported one parse failure without a responsible path.
Existing gate diagnostics now replay only indexed tree-sitter entries on failure
and report bounded path/type/message before preserving the original zero-failure
assertion. The next exact-head index gate passed; no deterministic parser defect
was reproduced locally. This is not classified as a corrected parser root cause.

The initial long Windows temp path caused74 failed/error cases. Rechecking only
those with a shorter isolated path produced71 passes; remaining failures are the
missing local FFprobe and two already-reproduced Windows storage baseline cases.
Linux CI's first full suite passed both storage tests and the real original-engine
render, worker, retention and exact export regression. Chromium and WebKit full
portal gates both passed at the first PR head. New source-audio/diagnostic changes
require exact-head CI before release; no production state changed in this work.


### Production release and narrow selector correction

PR147 exact reviewed head47422b051acd36feea49bfd85265c2a2a496c868 passed all six
checks; full Linux suite1286passed/28skipped/60subtests. Merged/deployed revision
21b7870b9211f9c3b82baeb4b1c5df1780eb232a, deployment
1325f69a-f932-432e-ba10-0f803ecc4750. One running worker, normal startup, /data,
auto-deploy false and exact configuration fingerprint unchanged. Initial public
route502 during startup reconciled successfully without redeploy. Readback retains
all94previews (23/20/26/25), exact media receipts/bounds/transcripts/decisions,
copy drafts, collaborators and scheduling results. Storage2047750144free bytes
of4838498304; no volume expansion. No approval, scheduling or publication writes.

Owner-URL observation: Shorts34/35 main video and original editor export advance,
seek and pause/resume in Chromium and WebKit. Chromium decoded audio bytes are
positive. The Linux WebKit runtime exposes zero audio tracks/decoded-byte counters;
this is not audible WebKit or physicaliPhone acceptance. Retained encode/audio
proof and Chromium decode are separate evidence. Technical observation blocks all
mutations and generated no owner requests. No retained media was regenerated.

Production acceptance found a narrow-layout defect for retained Active/Blurred
modes that initial Automatic-only coverage missed. The host framing Segmented
control's animated selection thumb extended its scroll bounds across rows at301px
embedded width. Wrapping alone did not resolve that decoration. The mobile adapter
now wraps all four original buttons and uses the original static selected-button
appearance; only the decorative thumb is omitted for this control below600px.
No button, handler, upstream component or other editor layout is replaced/hidden.
Both actual retained-mode regressions failed before correction and pass after.
They verify360/390/430after desktop resize, all buttons visible and owner state
unchanged. Source/editor renderer/native16:9/metadata/scheduling are unaffected;
build JS unchanged, CSS111050bytes. No new render workload is needed for this CSS.
Final follow-up CI/deployment and the same production selector measurement remain
required. PhysicaliPhone and owner-authorized destination thumbnail evidence remain
pending; the engineering-assisted work is not an autonomous production success.


### Workflow completion: verified b5a687 baseline and scoped correction

This checkpoint supersedes earlier outstanding-release statements above. PR148
merged/deployed b5a687636b2ec407d6da1be465f5d2c47dada9ad; all94 retained previews
and their review/copy/scheduling identities were preserved. The current task starts
there, after reviewing PR139–148, not from the original adapted Studio.

Actual index use: existing freshness helper Fresh=True at b5a687; native Ripped
find_symbol/find_refs for create_clip_file/render_complete_clip/write_captions;
impact_of autoclip_project.py; source verification of dynamic renderer callbacks
and frontend build graph (these have incomplete graph edges). Global/repository
AGENTS, Standardv1.6, OPERATIONS/APPLICATIONS/ALIGNMENT and this register informed
the protected boundaries. No new package, browser installation or authentication.

Authoritative engine: both initial Short processing (generate_preview →
render_complete_clip → main.create_clip_file → vertical_engine.render) and edited
revisions (vertical_edits.run → autoclip_engine.render_revision) call the original
pinned services.studio.render.render_draft. The existing real-render regression
now asserts initial-production provenance explicitly. Original coordinated editor,
framing scanner/pipeline, caption painter, exports, polling, draft save queue and
visual cover components remain active. Host adapters retain validated source/cue
identities, existing SQLite/executor/leases, receipts, owner gates and distribution.
The selected whole-camera region adapter protects historical source layouts;
native16:9 remains on create_topic_segment_file. No second vertical renderer.

Confirmed defects and corrections:
- First Short34 is a static single-point legacy crop with H.264 High6.2 and SPS
  tick1/time_scale2000000; healthy35/36 have High4.0/time_scale60. Existing lossless
  compatibility delivery was restricted to multi-point gallery exports and absent
  from editor exports. Apply it to all receipt-verified vertical delivery, still
  gated by the existing exact bad-header/SPS checks. Do not alter retained bytes,
  checksum, asset revision or approval identity. Two receipt-backed tests fail
  before this change and pass afterward. This is evidence-supported compatibility
  correction, not physicaliPhone acceptance.
- The retained-source adapter added a synthetic version query when status became
  completed despite serving identical media. This reloaded playing footage and
  left WebKit play() pending. Keep the same identity-validated source URL. Bound
  browser play promises so failures produce evidence rather than hanging CI.
- The iframe was constrained inside the review card and shared its scheduling
  footer. Use a branded full-viewport editing workspace in the existing shell;
  hide Finish while open, retain the mounted original editor, preserve clip and
  draft state on return. Readonly/frozen sessions retain working Return navigation
  while edits/export remain disabled. Source preview is the initial editable mode
  when local verified source exists; exact completed export remains selectable.
- Metadata-only saved drafts could admit unnecessary FFmpeg work. Compare the
  canonical render snapshot inside the existing transactional admission boundary;
  omit only known nonvisual labels/revision clocks, preserve every visual field.
  Return actionable no-video-change feedback without relabeling immutable exports.
- Retired unused vertical_engine.write_captions/_clock. Canonical measured cue
  projection remains; all vertical painting uses the original pinned painter.
  Inactive historical frontend provenance is preserved, not mounted as a second
  editor or silently removed from audit records.

Impact/protection: gallery and editor media → existing preview cache/range delivery;
editor shell → original component hierarchy; visual identity → vertical_edits
transaction/idempotency. No changes to editorial selection, transcript authority,
native16:9, shared models, ScheduleMaster, publishing, owner approval or storage
allocation. Roll back code to b5a687; no data migration or retained-media rewrite.

Local evidence:44 affected contract/revision/caption tests passed;18 Chromium
rendered-editor workflows passed including360/390/430/1365, undo/redo, save, exact
export admission, covers and owner-state protection. WebKit/release gates remain
required at the exact candidate. Existing real-footage style/framing/cover renders
from PR147 are reused because the renderer and upstream source bytes are unchanged.

Acceptance still required: exact-head CI; controlled release; current owner URL;
one retained unsubmitted canary through actual render/retention/playback/cover;
physicaliPhone; genuinely fresh-source autonomous qualification. Source34–36 local
footage is verified available. The source-preview preparation adapter still only
reports local availability: on-demand interactive restoration after source cleanup
is an outstanding workflow gap, not proof of missing retained Drive footage.
Existing explicit render recovery remains available. Do not retain full source
indefinitely for editorial review or trigger a new acquisition to hide this gap.
No owner approval, scheduling or publication was performed in local verification.


Release-gate finding: the first PR149 full suite reached1289passes/34skips with
one failure in the newly added initial-render provenance assertion. It used the
gallery projection name `framing`; render_complete_clip authoritatively returns
`framing_plan`. Correct the assertion to inspect that actual persisted render proof;
do not remove it or change the producer contract. Both browser gates, index,
media-dependency and render gates passed. Exact revised-head full CI is required;
no deployment or production render was admitted on the failing revision.

Canary prerequisite finding: Short36 has a valid transcript-derived title but no
approved publishing-copy draft. Cover preparation required that later draft,
making pre-review thumbnails unavailable. Reuse the existing title-cover worker
with saved-copy title preference and fallback to the selected clip's own title;
never fall back to the source-video title. Recheck that same title at worker fences.
Prepare unselected covers for new original-engine initial previews. Final thumbnail
selection and distribution still require exact saved-copy/media/receipt matching;
no approval or publishing copy is created by preparation. Existing current/approved
media is not regenerated. The retained-media and original-engine paths own this
correction; native16:9 and ScheduleMaster transport remain unchanged. The canary
will verify actual generated artwork after revised-head release checks.

The revised full suite passed1290tests; the next WebKit gate exposed a desktop
navigation/refresh checkpoint mismatch. A deterministic isolated regression proves
that a late focusin event from a hidden card overwrites activeReviewAsset and its
localStorage checkpoint. Ignore inactive cards at the shared rememberReview
boundary. Preserve visible-card navigation, swipe, drafts and playback. This
prevents the reproduced mechanism; no claim is made that logs captured the exact
browser event ordering of the intermittent CI incident. Do not hide the failed
gate or remove the refresh assertion. Re-run affected navigation coverage and the
required final-head gates after this correction.

Automated review found a new admission edge case: after a held edit, the latest
requested settings are not the verified media baseline. The retained-state
captions-off/crop-change/revert-crop regression failed409 before correction.
Resolve the current original-engine export's exact success/audit pair and media
receipt; for legacy initial media, project its verified framing settings rather
than held settings. Preserve failed drafts and prevent unchanged retries. Missing
completed-export identity requires reconciliation, not a guessed baseline. No
production attempt was made with the defective new guard.

### PR149 production result and material audio-contract decision

PR149 final head dc92efa51db5732aa8ca868f28a2bcd12077f689 passed all six gates:
1294tests/35skips/60subtests plus Chromium/WebKit, real render, media and index.
Merged/deployed12e7fd9dff5b5d9004bc8672e83210119bfe1952, deployment
a5ae4520-da88-42fc-ad97-a57839ca714b. One worker, normal startup, /data, automatic
deployment false, same configuration fingerprint and all94previews/owner fields
preserved. Registered native index checkout was fast-forwarded and refreshed.

Actual owner URL observation: Shorts34/35 main and original-editor exports advance,
seek and pause/resume in Chromium and WebKit at360/390/430/1365 with no overflow.
Chromium decodes audio; this Windows WebKit exposes no audio counters. Static34
now serves High4.1/faststart/206 instead of High6.2, through existing lossless remux;
retained source checksum/revision is unchanged. PhysicaliPhone remains unverified.

One authorized unsubmitted Short36 canary saved a caption/framing draft and one
explicit background render; navigation/refresh did not cancel it. The revision
held at render_export/BoundaryReviewRequired after56.96seconds. Previous media,
all25source previews, metadata and owner decisions remain intact; saved draft is
retained. A separate mutation-blocked browser check actually played the prior
video and decoded its audio after the failure. No retry, approval, scheduling or
publication followed. Minimum sampled free space2023903232bytes/4838498304;
this is a sampled minimum, not a continuous peak measurement. No new acquisition,
transcription, selection or paid model request was initiated.

Production retained only the exception class, not BoundaryReviewRequired details;
the exact historic reason is unavailable. A7.5second local audio-only replay of
the retained exact source/cut and original AutoClip audio filters establishes a
specific compatibility mechanism: original loudness normalization yields start
correlation0.97543 against the required0.985; plain resampling passes0.99725start
and0.99997end. No threshold was changed. This is a controlled local reproduction,
not recovered production exception evidence. Upstream audio also rounds74.161772s
to74.166667s at30fps; the plain comparison passes, so rounding is not established
as the canary failure cause. Do not invent historical diagnostics or retry unchanged.

AutoClip's original loudness processing and Ripped's raw-source waveform contract
need an explicit integration decision: preserve normalization with an independently
validated normalized-source comparison, or intentionally bypass normalization for
source-dynamics preservation. Both must retain strict timing/speech checks and
the existing correlation requirement. Material departures require owner approval;
neither audio behavior nor verification requirements were changed in production.

Independent confirmed correction prepared in draft: capture sanitized, bounded
render failure details and traceback identifiers in the existing fenced ledger;
expose only identity-joined machine codes/numeric measurements through the existing
two-secret operator interface. Missing historical details remain explicitly absent.
17affected diagnostic/recovery/status tests and the added size-bound test pass.
No new service, queue, provider or unrestricted response archive. This diagnostics
patch is not deployed; full exact-head gates remain required before any release.

Overall engine acceptance remains FAILED/INCOMPLETE. Actual revised playback,
production thumbnail completion, on-demand interactive source restoration after
cleanup, physicaliPhone and fresh-source autonomous acceptance remain open. No90%
reliability claim; the current work is engineering-assisted. Use the existing
private WORKFLOW_* receipts and shared ALIGNMENT checkpoint; do not repeat completed
renders, diagnostic capture or a portfolio audit.

## Coordinated completion — Option1 audio contract and owner workflow

Baseline: deployed PR149 merge12e7fd9dff5b5d9004bc8672e83210119bfe1952;
PR150 prior reviewed head4ae34027f548a59cb403d651f056ebf94720aae1. This
checkpoint records implementation and independent local evidence, not a new
production acceptance claim. Controlled release and Short36 acceptance remain gates.

### Confirmed causes and shared corrections

Original loudnorm preserves normalized PCM but its timestamp discontinuity caused
the encoder duration limit to drop1,835 samples (38.229ms at48kHz). Upstream
scene_duration also rounded an approved74.161772s passage to74.166667s. The
audio compatibility adapter consumes exact canonical cuts and adds only
`asetpts=N/SR/TB` after original loudnorm. Independent PCM SHA256 is identical
before/after this clock correction; no fabricated silence, speech trimming,
time stretching, threshold reduction or replacement normalizer.

`autoclip-normalized-source-v1` binds pinned engine, source SHA256, exact bounds,
48kHz and canonical sample clock. The independent verifier derives the normalized
reference from the canonical source, never export-provided filters or measurements.
Original0.985 correlation and quiet-window protections remain; all aligned2s
windows now verify this profile, including the middle of a passage. Raw/legacy
and native16:9 paths retain their existing verifier. Temporary PCM allocation
uses the existing disk safety floor and is removed after verification.

Corrected-contract recovery creates a new audited edit, preserves the old hold,
and never changes an old held render intent back to pending. Automatic recovery
requires exact linked request/asset/edit diagnostics, unchanged saved export intent,
a recognized audio class and a bounded contract upgrade. Unknown historical
evidence needs explicit authorized admission; same-contract unchanged failures
stay held. Existing finalization, version, lease and receipt guards still apply.

The original ExportCover component was missing original quick-output-cover.css.
Six unconstrained480px images caused512px document width at390px mobile and
placed actions below6,000px. The exact pinned stylesheet (Git blob
0aee6aa1ae5b347a9863a8d33cd4d84467c23331) is now directly imported and covered
by the existing four-width thumbnail interaction test. No replacement cover UI.

Original source-preview preparation now calls the existing authenticated retained
Drive/cache recovery. GET never acquires source footage. An explicit source
request uses existing leases, a30-minute active-edit dependency and storage floor;
no YouTube fallback. Containment, size/hash, source binding and fence checks occur
before installation and completion. Only current source-path/timestamp fields are
merged, preserving concurrent owner drafts/copy/decisions. Cleanup resumes after
active use expires; durable footage remains available for the review period.
The previous verified export remains available during preparation/failure.

Delegated editorial review is disclosed through bounded versioned review_basis
within the existing owner-review endpoint. It records authorization/evidence
references, editorial conclusion and decoded-source-correlated audio basis; it
does not claim personal hearing. Server binds request, asset, media revision and
session. It grants no privilege and cannot turn a technical token into an owner
session. Direct owner attestation is the unchanged default. Lost acknowledgements
compare the exact basis; existing disputed-feedback and approval safeguards remain.

### Impact, preservation, independent evidence and rollback

Earliest responsible boundaries: AutoClip audio timing adapter; Ripped independent
export contract; original Cover stylesheet inclusion; retained-source persistence;
existing review provenance. Consumers: initial9:16 and revised9:16 workers,
gallery/source delivery, owner decisions and existing metadata/ScheduleMaster
selection. Native16:9, canonical transcript, collaborator routing, published or
frozen records and provider idempotency are protected. No ScheduleMaster or
AudioMaster application change, new queue/service, publishing flag or volume change.

Independent verifier retained PCM identity, exact sample-count controls, unchanged
0.985 checks and shift/reverse/truncation/middle-mute/quiet-signal rejection.
Independent runs:7 contract-recovery plus9 eligibility controls;12 delegated
review and9 source-safety cases. Root controls:19 audio-profile tests,35 recovery/
watchdog checks, four-width Cover interaction plus retained-export test (5passed),
and deterministic source HTTP/status fault injection. Full exact-head repository
and Chromium/WebKit CI remain release gates; Windows-specific existing path
assertions are recorded separately, not weakened. Reuse unaffected prior renders.

Rollback is the previous exact deployed commit with normal single-worker startup,
same5GB volume/configuration and no destructive migration. Old decisions/media and
held edit audit remain intact; new-profile media may not be substituted without
independent verification and subsequent authorized editorial review.

### Current production and requirements still open

Operator read-only acceptance covers25 clips (20Shorts,5native highlights),
zero owner decisions or scheduling at capture, unchanged metadata/collaborators,
actual Chromium progression/seek/pause and decoded audio at three positions.
This is not physical iPhone testing or a claim of personal audible listening.
Saved creator invitation choices remain unchanged. Brand copy preparation reuses
actual accessible owner project examples and configured editable writing guides;
canonical transcripts and editorial frameworks were not modified.

Short52's plant-name caption is uncertain: no guessed correction or approval.
One bounded cache-first transcription requires the separate explicit destination
permission requested after automatic approval rejection. Other eligible work can
continue independently. Physical iPhone, actual recovered36 revision, completed
visual-cover selection, authorized ScheduleMaster receipts and genuinely fresh
source effectiveness remain separate outstanding production gates.

Original rounded-font alias has no bundled upstream font; the existing sans
fallback is a documented parity limitation, not full rounded-font verification.
On-screen titles, multiscene editorial cuts, external image providers, translation,
independent publishing and unrelated native apps remain excluded/deferred under
existing architectural boundaries; do not claim unqualified complete upstream parity.
Global Portfolio Standardv1.7 independent verification/checkpoint enforcement was
installed and independently checked (13isolated controls plus actual idempotency).
No autonomous production success or90% reliability target is inferred here.

### Retained caption evidence and full-gate corrections

Full Linux CI reproduced portal label/count and ordinary-watchdog integration
regressions; corrected without relaxing assertions.88affected checks passed.
A subsequent full gate exposed an old DOM fixture missing HTMLElement.dataset;
the fixture now represents the actual DOM contract. All approval/version/lost-save
assertions remain intact;27affected editor/persistence/evidence checks passed.
Actual Chromium and WebKit gates passed before this fixture-only correction.

Short35 shows a confirmed spelling mismatch and caption words absent from the
final excerpt at both edges. Existing saved revision4 already fixes Epic Gardening
and must be preserved. The precise raw timing cause remains unconfirmed: old API
returned only constructed cues. A bounded private GET `studio/asset/subtitle-evidence`
now exposes only this playable asset's retained candidate/source edge units and
word timing with exact media/source identities, explicit truncation/invalid fields,
private no-store headers and128KiB ceiling. It performs no write, model call,
download or render; avoids a diagnostic worker interruption. Do not reconstruct
missing timing or infer the specific root cause before retrieving this evidence.

## Live canary and cold-cover metadata correction

PR150 deployed6983bd65385ce43cf293d4504594a27dc66e5973 after all6checks:
1347passed,38skips,60subtests; strictTypeScript/Chromium/WebKit passed. Normal
singleworker,/data,autodeployfalse and configuration are preserved.94existing
previews survived release. Live Cover grid passes360/390/430/desktop with actual
images. One corrected36export completed in background; actual new revision
promoted without reload, plays/seeks/pauses with decoded audio at threepositions,
previousV1 still serves206. Browser dimensions differ from nominal jobmetadata;
independent media probing is pending, so no36editorialapproval yet.

One explicitly delegated54approval and publishing-copy save persisted with truthful
provenance. One visual-cover generation completed, but cold image retrieval returned
409`Cover retention identity changed`. The original cover worker independently
verified Drive MD5; the shared `audio_master_handoff.drive_metadata` requested
id/name/size/mimeType/trashed and omitted md5Checksum. The cold delivery guard
correctly rejected that incomplete metadata. Add the missing authoritative field;
do not bypass validation, regenerate the retained cover or change receipt identity.

A new real-field-filtering Drive fixture reproduces409 before correction and200
afterward through the actual authenticated cover route, private cache, SHA check,
readback and no state changes.20affected cover/handoff tests pass; separate verifier
replayed the new cold-cache case. Existing title/media/collaborator/approval binding
and native16:9 remain protected. Publishing metadata and generated artwork are
preserved; selection and ScheduleMaster handoff remain pending live verification.

Short35 raw retained nested words prove the whole-segment caption projection defect;
versioned caption correction and intended-ending reconciliation are separate active
work, preserving saved revision4. Short52 remains unresolved. No scheduling,
publication, autonomous reliability success or physicaliPhone acceptance is inferred.

### Actual display geometry — shared prevention and independent export guard

The36canary independently decoded as coded1080x1920 with non-square pixels:
H264 SAR1697:1711 and container/effectiveSAR34304:34587/DAR2144:3843. This explains
Chromium's1080x1936 display; it is not an encoder-height error. The original blur
background graph scales down/up through rounded dimensions and passes compensated
SAR into overlay/encode; fit can do likewise. Original crop paths generally reset
SAR. Existing completion acceptance checked coded width/height and did not request
SAR/DAR, so this display mismatch passed. Nominal workspace dimensions obscured it.

Reuse the exact original `_layout_filters` through a manifest-checked alias. The
namespaced host adapter adds `setsar=1` at the completed portrait canvas boundary,
before caption/export consumers. Original background/framing/caption code is not
replaced. Landscape and native16:9 remain unchanged. Six one-frame real encodes
across blur/fit/crop and640x360/854x480 reproduced three failures before correction
and pass after it; no whole clip repeated for this deterministic defect.

Independent post-render validation now requests actual sample/display aspect and
requires1080x1920,SAR1:1,DAR9:16 for original AutoClip vertical outputs. It preserves
existing native horizontal requirements, audio/source/timing/retention checks and
records measured geometry/container duration in completion evidence. Workspace
reports that measured evidence when available, separately from canonical speech
duration; historical nominal canvas metadata is explicitly identified as such.
Missing or invalid portrait aspect metadata becomes an actionable technical hold.

62affected media/cover/audio tests and61editor/revision/completion tests passed
locally. Independent SAR review and exact-head CI remain release gates. Current36
approval stays held despite working playback. Existing25clips/media and saved54
approval/copy are preserved; do not regenerate siblings or infer all are affected.
The existing54cover must be read/reconciled after the metadata fix, not regenerated.



## Coordinated production checkpoint and source-authority corrections

PR151 deployed `ae9e77a0821a50c6a797a7e015bd1106fbe1612d` after six successful
exact-head checks (1361passed,38skips,60subtests; Chromium,WebKit,real render and
production image). Single worker, normal startup, /data, disabled autodeploy,
configuration and94existing previews were preserved. Short36's genuine Feijoa
correction completed in background (190.844seconds to observation, not a measured
encoder runtime); actual owner-gallery progression/seek/pause/decoded audio and
visible corrected caption passed. Independent actual-stream inspection confirms
1080x1920,SAR1:1,DAR9:16,AAC48kHzstereo/30fps. Earlier revisions remain retained.
No physical-iPhone or personal-listening claim is made.

Thirteen eligible Uncle Josh previews now have explicit owner-authorized delegated
editorial approvals and saved publishing copy; each action was read back against
its exact media revision. All three creator choices are preserved. Twelve remain
pending. No ScheduleMaster submission or publication has occurred. Measured free
volume space after these actions:1,978,720,256 of4,838,498,304bytes (40.9%); existing
5GB allocation and268,435,456byte safety floor remain unchanged.

The following shared corrections are implemented locally; required exact-head CI,
controlled release and their actual production canaries remain gates:

| Confirmed mismatch | Earliest correction and direct reuse | Protection/evidence |
|---|---|---|
| Whole transcript segments were clamped in display time without projecting their measured nested words; ten retained Shorts show potential edge exposure. | `vertical_engine.measured_caption_cues/projected_caption_pages` reuse canonical `transcript_units/normalize_words`, then original AutoClip grouping. New captioned renders use versioned measured-word projection. | Preserve legacy readers and original source text; global ordering checked without sorting; opening point words retained; unsupported partial/trailing point evidence holds. Raw exposure is not proof of an audio defect. |
| Changing caption page identities could strand saved owner text. | Existing `autoclip_project.save` transaction/version ledger and `autoclip_draft.reproject_captions` bind source/transcript/unit/media identities and map edits by measured source occurrence. | Old drafts/export snapshots remain immutable. Exact one-to-one corrections survive regrouping; removed, ambiguous or unsupported insertions hold without discarding work. Captions-disabled framing avoids this new dependency. |
| Save keys tracked only in latest state could be reused after another save. | Existing per-key `autoclip_save_receipt` binds submitted digest/media/source before old payload validation. | A→B→changedA conflicts; identicalA returns current work without restoring older content or adding revisions. Metadata-only visual identity cannot admit rendering. |
| Rendered candidate canonical evidence was inaccessible in normal diagnostics. | Existing doubly authenticated status GET accepts one `construction_asset`; exact current VALIDATED specification joins source/transcript/asset/bounds and exposes bounded numeric refs/acoustic evidence. | No transcripts, provider operations, worker interruption or writes. Intended, suggested and semantic ranges remain distinct; missing/invalid evidence is explicit. Short35 still requires this production evidence before any recut. |
| Ripped supplied a burned export to AutoClip cover planning; original AutoClip selects original footage before captions/overlays. | Restore original `studio.cover_design.pick_frame`, strict original extraction and `cover_brief.plan/render/typesetting`, through existing managed source identity/preparation/lease adapters. | No upstream store/orchestrator/vision/image provider/publisher. Explicit source/export clocks and frame hashes; seek precision is not measured PTS. Original source comments remain. New cover/source/title/media contracts are fenced through upload/commit; historical artwork remains available. |
| Clean-frame grid could appear before source restoration, while a source gate could hide retained artwork. | Reuse parent original `useSourcePreview/preparePreview`; original Cover preview/lightbox remain mounted, only source-dependent form/grid is gated. | Existing-source preparation is bounded and shared, not a second poller. Actual isolated Chromium success/failure tests verify visible retained artwork, source-ready images, preserved video/SQLite state, and no unchanged retry loop. Reusable source lease is RELEASED; versioned cover receipts remain COMPLETE. |

The extracted original `cover_frame` has one documented safety adaptation: strict
selected-frame callers fail on the initial extraction error instead of silently
substituting framezero; historical callers retain original fallback behavior.
The namespaced `services.cover` shim exports only that extractor and error type.
Automatic original frame selection is explicitly local (`context=None`,
`local_revision=0`); a direct original-function fixture prohibits vision calls.

Existing thumbnail54 now delivers successfully after PR151, but independent visual
review held confirmation because headline overlapped source/comment and burned
caption text. The clean-input correction requires a new visually reviewed canary;
do not claim generated or HTTP200 artwork equals acceptable composition. Short52
and a companion highlight retain uncertain plant-name evidence; no guessed text or
unapproved transcription is used. Scheduling, physicaliPhone, destination thumbnail
delivery and genuinely fresh autonomous effectiveness remain separate gates.

Independent verification found and tested timing, stale-key, canonical-reference,
legacy-reader, source-clock, fencing and reusable-resource-lease defects before
release. No native16:9 renderer, editorial framework, collaborator contract,
ScheduleMaster payload, publication authorization or storage policy was replaced.
No engineering-assisted recovery counts as fresh autonomous success.


### Canonical selection, actual local evidence and operator incident

Caption presentation and revised rendering now reuse the exact immutable
specification's selected speech units, preserving original global segment/word
references. The read-only resolver checks current source/transcript/candidate and
the retained snapshot without treating a provisional V2 ticket as playable V1.
Render `consume` additionally requires current ticket/review revisions and physical
source hash. Only that trusted consumed specification enters the existing scoped
render context. Raw neighboring ASR words cannot override validated intended speech;
unsupported raw partial words still hold. Display-only clipping never changes
measured word timestamps, source cuts, acoustic thresholds or canonical transcript.
Independent focused canonical tests passed; actual Short35 evidence remains open.

Two isolated Chromium cases verify original retained artwork remains visible while
source preparation runs or fails; only new frame-selection/generation controls
wait for source availability. Local source/lease/clock/fencing tests passed. One
representative retained real-footage thumbnail rendered/decoded1080x1920 in2.266s,
with zero provider calls/video encodes/uploads. That historical source and fixture
headline do not establish Uncle Josh identity or production54 visual acceptance.
The local actual-video gate stopped before encoding because local FFprobe is absent;
the required Linux real-render gate supplies FFprobe. No assertion or validation was
disabled to bypass that environment limitation.

One separately authorized14second operator ASR capture used a misbound historical
source. It consumed one provider response (14seconds;2.609seconds observed) and is
explicitly invalid for Short52/companion/transcript/editorial conclusions. Original
evidence/cache is preserved; no second call or production decision change occurred.
This was an operator provenance breach of existing engineering requirements, not a
production ASR failure. The existing standard/global entrypoint now explicitly require
source/job/artifact/window execution-manifest checks before credentials/cache/provider
use; thirteen installation/discovery controls passed and the exact clarification
was independently reviewed. Behavioral preflight tests are separate and still required.


### Production source-contract release and cold gallery acceptance

PR152 exact head2dc27591531eb3d7d6863c0a6ac1313c3a830eb7 passed all six gates
(1408tests,40skips,60subtests;41Chromium/41WebKit). Deployed merge
5efa96034622d5582df6b5e9cd39de99d759cb12 preserves94previews,13delegated
Josh decisions/copy, collaborators, scheduling state and normal single-worker
configuration. The existing main index is fresh at that revision. One bounded
authenticated Short35 evidence read supports caption-only intended-speech
migration at unchanged validated cuts; production render acceptance remains
separate. Clean-source thumbnail54 visual acceptance remains separate.

The next live canary exposed cold gallery fanout before any mutation: hidden
and duplicate player URLs were admitted eagerly, and inactive revision refresh
also started media requests. Scoped UI admission now loads only the selected
card, preserves visited pause/seek state and defers inactive revised media.
No backend media guard or upstream engine changed. The existing portal impact
record and request-count/40clip/inactive-revision regressions track this defect;
exact-head CI and controlled production verification remain required.

The separate misbound ASR operation cannot support Short52/Highlight3 wording.
Its consumed entrypoint is permanently closed before credentials/cache/network;
independent14scope and5retirement cases pass. Original evidence is preserved.
No second ASR request was made. Physical iPhone, remaining Josh dispositions,
ScheduleMaster receipts, destination thumbnail delivery and fresh autonomous
acceptance remain outstanding; no90percent reliability claim is made.


Short35's one caption-only production export completed (job b84d968c110fe1959aca2198cd4c4196,
media33dcb6656eebaa2dcbaed2be05e63a25c4485d8cf1cf207972610a4a6cad8574).
Independent captured-frame review confirms Kevin at Epic and the intended sense
ending; original-editor progression/seek/pause/decoded audio passed. Parent state
already observed completion but its existing card remained on the old revision.
Correct normal applyReviewState to reuse refreshClipReview after dirty-copy
preservation. Actual normal-entrypoint regression reproduces then passes; no new
poller or export bridge is needed. Parent production acceptance remains pending.

Clean-source cover54 removes burned captions, but its headline still overlaps
an embedded source comment. All five visible frames retain that comment; no
blind second generation or confirmation. Owner explicitly authorized adding
pinned AutoClip's original studio.cover_design.design upper-title-band option,
preserving the current five overlay recipes and one queue. This authorized
follow-up is not yet implemented or accepted.


### Owner-authorized original upper-title-band layout

The owner authorized the explicit upper-title-band option after the clean-source
Short54 cover still overlaid embedded stream comments. Directly reuse pinned
backend/services/studio/cover_design.py::design (source SHA256
e16fa1cdcde543f6132e52e81ea383123bc15a85177da2a8fa89ac719b4c3fbd),
including its original title band, fit/English rewrap, fonts, palette, crop and
composition. No original painter code was copied into a competing implementation.

The same original-frame analysis/admission, vertical_covers queue, source lease,
worker fences, upload intent, retention receipt and copy/thumbnail confirmation
remain authoritative. Explicit layout is version-bound through cover_options;
absent/explicit overlay canonicalize to historical identities. All five existing
overlay recipes preserve their original branch; upper-band typography is not
misrepresented as culture_editorial styling. The guarded component build adds
the layout choice to original ExportCover state and hides inapplicable recipe
controls while preserving frame selection, title editing, preview and confirmation.
Use only the original plan's detected full-frame face centre on the same SHA/size
JPEG; absent detection preserves the original default and remains a visual gate.
Existing intent/receipt now records bounded painter/layout/font/text/focus proof.
No new dependency, provider, service, transcript authority or video render path.
Native16:9, approved media, previous artwork and distribution contracts are intact.

Verification:16new deterministic tests include unchanged recipes, invalid layouts,
actual original Pillow output, exact-frame/invalid-focus rejection, fallback and
existing-queue idempotency/proof persistence;34affected cover/source tests passed.
Original UI submission passed through the existing authenticated route. Correctly
bound actual480x270Short54frame component preview took1.469s,0provider/video/upload,
SHA93c20d4b2ede3982af8cbd0fddbcfe42b2e7c28f2e2d6de935e62aa281b6ffc4.
Independent visual review confirms readable complete headline separated from
the face and embedded comment. This is a component composition preview, NOT a
production thumbnail or final resolution acceptance. Full-resolution retained
cover, explicit confirmation and destination delivery remain release/live gates.

Actual390x900review additionally showed84pixels of video under Finish&Schedule.
The finished-player inline70vh overrode the existing mobile48svh class rule.
Remove only that conflicting inline height; existing contain/responsive policy
owns layout again. The new obstruction regression fails before/passes at360,
390and430 after; no review redesign or native video production change.

PR153 is deployed dbf204044ed8703f636f372f8a2426132a2285f0. Actual same-tab reload
admitted only activeShort35 (2ranges), leaving24hidden URLs inert; API200in0.891s
and gallery selected its verified33dcbrevision. Initial HTML still took29.83s,
so fast coldHTML is not claimed.25previews/13reviews/collaborators preserved.
Short34 has separate canonical terminal-point display work pending, not an
authorization to recut, invent measured speech duration or regenerate siblings.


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


### Canonical terminal-point caption display (production acceptance pending)

Retained Short34 canonical speech ends in a measured point word at454.8800048828125,
inside validated cuts413.617022–455.06979. Earlier measured speech ends at
454.29998779296875. The display adapter incorrectly required a positive word
interval despite the independently validated passage. Raw speech timing, source,
semantic/acoustic specification and manual crop remain unchanged.

The shared measured projection now permits exactly one terminal point after a
positive measured cue only when selected units and cuts match the VALIDATED
canonical specification. Its display starts at the measured point and ends at
the immutable cut. An internal barrier feeds separate partitions to original
AutoClip _chunks, preventing premature display through page merging. Existing
ordinary v2 page identities and legacy readers are unchanged. Missing/mismatched
canonical identity, multiple unresolved points and all-point input stay held;
points at/after the exclusive cut remain excluded. No acoustic threshold,
transcript duration, editorial rule or rendering engine changes.

Initial and edited render adapters retain the explicit display basis in their
existing framing proof. Tests reproduce the old failure at three source offsets,
check final original Draft packaging, exact occurrence references, immutability,
manual crop and negative cases;28 focused checks pass. Affected suite109 passed
with one known local FFprobe-unavailable media test blocked; mandatory Linux CI
must verify actual media before release. Independent review and production34
caption migration/export acceptance remain separate release gates.

PR154 production is bae62cb92e3d92bc018be0d7c6842731e69e05ea: all six checks
passed (1425 tests,47 skipped,60 subtests;48 Chromium and48 WebKit), one worker,
/data, normal startup, autodeploy disabled and all94 retained previews preserved.
Same-tab loaded-video mobile geometry passes360/390/430; physical iPhone pending.
One full-resolution Short54 upper-band generation produced1080x1920/191655bytes,
SHA d09d1287a5ccec11215916b28d1157a562a5a58b747ff77a92a4e86e34407eca.
Root visual review confirms readable headline separate from embedded comments
and face. Independent review and final confirmation remain pending; no video
rerender or provider call. Destination thumbnail delivery is not yet verified.


### Production artwork and finalization state-ingress checkpoint

PR155 is deployed b595e408b9265371000b77f8666f6fa5210e2ca6. Short34 plus37/39/41/42/
43/47/49 and the owner-confirmed52 caption correction independently passed actual
rendered-media/browser/frame acceptance. Source cuts, crop/style, original media
and canonical speech evidence remain preserved.52 now visibly burns 'a Buddha
palm'; original ASR 'poem' is retained. Native H3 has no burned captions and was
not regenerated. These are engineering-assisted recoveries, not fresh-source success.

All25playable outputs have genuine disclosed delegated editorial approval and
saved publishing copy.20vertical covers have independently verified actual art
and selected title/media-bound receipts:5valid originals reused,14new final
images in this preparation phase(34plus13), and previously closed54.
Actual image bytes total3,979,828; this is not volume utilization or billing.
Six old-image composition collisions were resolved by existing original clean
upper-band generation. Their historical generation origin is unknown; they do
not prove the current queue's original-source contract is defective. Native16:9
custom cover authoring remains outside the existing vertical-only route;
horizontal media/publishing behavior is preserved. No new provider request.

Before any Finish POST, a strict preflight found one clean client copy stale
after a clip-only status read. readClipReview replaced state through
refreshClipReview without applying copy reconciliation first. The next normal
refresh misclassified unchanged older thumbnail fields as unsaved edits. Exact
production INITIAL/local-draft/DOM evidence shows no new owner edit.
The shared ingress now delegates to existing applyReviewState, preserving its
genuine-dirty guard, then existing clip reconciliation. No new poller or data path.
A second shared comparison gap treated native16's intentionally omitted optional
thumbnail field as different from the empty read projection; only that absent/
empty case is equivalent, while actual nonempty cover changes remain unequal.
Native request bodies remain unchanged.

Real rendered-browser regression fails before/passes after at390and1365pixels
for clean and genuinely dirty edits;18affected copy/title/cover checks pass.
Independent code review passed. Exact CI, controlled release and actual restored
finalization remain acceptance gates recorded in the existing PR/reliability
records. No scheduling POST had occurred at this checkpoint;25approvals/20covers
remain intact. Owner explicitly paused Kevin/fresh-source work after Josh;
no fresh-source intake or reliability claim is authorized.
