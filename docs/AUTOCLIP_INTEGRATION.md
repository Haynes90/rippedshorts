# AutoClip integration register — Ripped Shorts 9:16

Status: PR139 deployed and preservation/live-control verification passed. Optional approved-cover transport and redundant-entry retirement are in controlled closeout. This register extends the existing Portfolio Engineering Standard and portal capability register, not a replacement playbook.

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
