# Mobile review: focused refresh correction

Recovery closeout uses the same finished-media decisions and ScheduleMaster GET
readback. Playback checks are stored with the exact media revision; historical
current-media approvals already validated by the server remain valid evidence.
Completion copy digests include selected assets only, never unused drafts.
Source cleanup reconciles the existing accepted receipt against authoritative
scheduled deliveries, then retains successful evidence in the existing SQLite
intelligence ledger keyed by the exact media, copy, creator and decision state.
Changed or reopened work invalidates that evidence. Missing/mismatched/simulated
readback fails closed. Shared sources and active work remain protected; preview
caches retain their separate 48-hour completion clock. Operators can restrict the
existing cleanup sweep to exact paths without weakening its eligibility checks.

Fresh YouTube intake passes through `schedule_route_gate`, installed by both web
entry points. That wrapper must persist `review_interface=website` too; changing
only the underlying Telegram intake does not affect its intercepted requests.
Explicit owner brand context is resolved against active Show Config rows, either
from the authenticated intake's `show_id` or a named `TCB:`/`TDOG:` message. Source
channel identity is never fabricated from the chosen destination. Unknown source
channels retain the existing route-choice gate. Route selection is intake routing,
not clip approval, and cannot authorize scheduling. The wrapper no longer generates
retired re-rip/reuse controls; existing processor source/history reuse remains.

The existing caption save, clip decision, player and approval APIs remain authoritative.
Approving a clip now appends its existing copy editor instead of reloading the page.
Polling appends newly available rendered cards without replacing active players or inputs.
Previous/next navigation and Approve & Next reuse existing saved decisions; navigation
advances only after copy saves and a current approval are acknowledged. Playback position
is retained locally per exact media revision. Other clips' unsaved text stays in place.

A passive status refresh must not upgrade unsaved copy to another editor's newer revision.
Version conflicts still require reconciliation; they never authorize overwriting saved text.

Scope excludes new issue lifecycles, ScheduleMaster endpoints, collaborator contracts,
rendering, processing, scheduling and publishing changes. Existing Request Adjustment,
Who's Featured, copy approval and final handoff remain unchanged.

Validation: isolated API tests and JavaScript interaction/parse tests. Physical Safari
and deployed browser acceptance are still required; isolated tests do not establish them.

## Owner-session playback and acceptance

Test the exact owner-facing URL, including its query/stage and persistent browser
state. A clean technical token does not exercise saved owner playback positions.
Saved positions remain scoped to token, asset and media revision, but are offered
through an explicit Resume control rather than forcing a seek during metadata
loading. Metadata availability is not proof of a usable seek range. Resume waits
for an available range; Reload preview from start reloads the same authenticated
media after a user gesture and cannot change reviews, captions or approvals.
Buffering, browser restrictions and media errors must remain actionable and must
not be called successful playback. There are no automatic download/render retries.

Held candidates appear inline in the numbered gallery without a player or decision
controls, with a link to their existing transcript/hold details. Stable candidate
numbers are not renumbered to hide unsuccessful construction. Playable counts
and approval gates remain based only on verified completed media.

For each intended player retain availability/range results, actual playback
progression, audio evidence, seeking and pause/resume results, browser/device,
session purpose and test URL. Record owner-session and clean-session observations
separately. HTTP success, full decode, a Safari User-Agent and a mobile viewport
are not physical iOS Safari verification. Keep final acceptance FAILED/OPEN or
PENDING OWNER DEVICE VERIFICATION when the reported device failure is unresolved;
never overwrite an owner-reported failure with a desktop-only pass.

## One authoritative review interface

Telegram accepts source submissions and retains essential processing/failure notifications.
Every request now uses the existing authenticated website for clip, framing, copy,
collaborator and scheduling approvals. Previously issued `rs:` review callbacks and
legacy caption replies cannot change decisions or schedule anything, including for
older requests without a website flag. Named operator recovery commands retain their
existing authorization and exact-revision safeguards.

The four Telegram review/control payload builders and their mutating callback branches
are removed. Compatibility presenters only invoke `review_navigation.notify_safely`.
One receipt-backed message per request is updated across stages and contains one
`Review Clips` URL button. An uncertain Telegram send remains held for reconciliation.
Shared render, copy-checkpoint, approval, retained-media and ScheduleMaster functions
remain in place for the website; no historic decisions are migrated or deleted.

## Existing reliability gaps corrected

Audio Master transcript import preserves measured words, sentence records and speaker
metadata. Approved sermon normalization rebases measured times only; evidence crossing
an approved edge is retained and marked for review rather than invented or silently
accepted. Feedback observation/edit capture supports every explicitly identified brand;
existing brand/format filters still isolate the learning used by future recommendations.
Pipeline-managed source copies become removable after source-dependent processing,
full required discovery/candidate reconciliation, and verified media retention complete;
owner review, copy edits and scheduling alone do not retain the full source. Live leases,
pending boundary adjustments, incomplete checkpoints and uncertain media remain protected.
Deferred bounded technical holds require an exact retained source before local release.
Successful FFmpeg export duplicates are removed only after exact-revision receipt and
live Drive checksum verification. Temporary review caches retain their separate 48-hour
policy; durable approved media, transcripts, history and user originals are preserved.
The existing doubly authenticated status GET accepts `include_storage=true` for bounded
before/after inventory and cleanup evidence without replacing or interrupting the worker.

Regression coverage includes inert historical controls, request ownership, one navigation
receipt, website saves/approvals/handoff, rich transcript rebasing, brand-specific ranking,
shared-source protection and disposable-file retention. Legacy tests asserting Telegram
review menus are replaced by these website-only behavioral regressions. Production
proof is recorded separately; tests alone do not establish a 90% operational success rate.

## Focused review restoration — December 2026

The active gallery now presents one existing playable card at a time, across both
formats. Previous/Next and directional swipes share navigateReview; gestures starting
on video, seeking controls, inputs, links or buttons never navigate. Vertical gestures
remain scrolling. Navigation retains the same player/editor nodes, pauses inactive
players, and does not reload, regenerate media or submit decisions.

Existing stage=final#final links previously targeted the bottom copy section; the
existing navigation only scrolled stacked cards and had no swipe handler. Initial
position now restores the request-scoped active asset and replaces the fragment with
that card, including after document load. The explicit iOS Resume behavior remains.

Publishing details remain the existing form, revealed only for authoritative current
clip approval. Approve & Next first approves and reveals copy; Save & Next confirms
the existing copy save before advancing, without resubmitting current clip approval.
Collaboration, thumbnail selection, framing/burned-in video captions, problem reporting
and technical diagnostics remain accessible through labeled details. Social publishing
captions are labeled separately. One shared creator panel moves only when the active
card changes; editable collaborator drafts survive refresh bound to the saved creator
revision, without conferring approval or overriding protected standing-host controls.

Protected APIs, media identities, copy/version guards, learning, native16:9 rendering,
AudioMaster and ScheduleMaster transport, finalization and publishing are unchanged.
tests/test_portal_mobile_focus.py covers360/390/430px and desktop, fragments, safe
swipes, playback/seek, drafts, refresh and progressive approval. The existing browser
workflow runs it alongside persistence/finalization tests in Chromium and WebKit.
Physical iPhone/Safari remains separate owner acceptance. Rollback is the preceding
application revision; the presentation change requires no database or media migration.
