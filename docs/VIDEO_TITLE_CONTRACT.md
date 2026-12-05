# Approved video titles

Applies to both `9:16_SHORT` and `16:9_HIGHLIGHT` in the existing review workflow.
This correction does not change production data, media or publishing controls.

## Failure and correction

`telegram_intake._copy_review_assets` omitted the Short's existing candidate title.
The website displayed, serialized and saved titles only for highlights. Copy
completeness also required a title only for highlights. Therefore a Short could
reach final approval with an empty title. The downstream uploader's source-title
fallback hid the missing approval rather than resolving it.

Reuse the candidate title and `_generate_schedule_copy` for transcript-specific
suggestions. Both editor cards expose **Video Title** alongside the separate
caption/description editor. Existing local draft protection, optimistic revision
checks, durable SQLite save and final-approval gates apply to that field.

Saving an empty or overlength title preserves entered text but leaves copy
incomplete. The maximum supported title length is 100 characters; the publisher
must never truncate an owner-approved title. Suggested titles can be edited or
replaced before final approval.

Missing-title generation uses the existing cached metadata generator. When the
caption was manually edited, fill **only** the missing title, preserve all manual
body text/hashtags, and require approval of the suggestion. Existing nonblank
manual/accepted titles cannot be overwritten by regeneration.

## Existing field responsibilities

| Layer | Field / responsibility |
|---|---|
| Candidate | `title`: source-specific editorial suggestion, not copy approval |
| Copy draft | `video_title`: editable title; `ai_video_title`: suggestion snapshot |
| Approval | `editor_revision` and `copy_revision` already include `video_title` |
| Caption Learning | `ai_title` / `final_title`: suggestion and exact saved title |
| Durable handoff | `video_title` on the approved asset, bound to its existing ID/revision |
| ScheduleMaster | `generated_title`: suggestion; `final_title`: approved publication title |
| YouTube | `snippet.title`: exact `final_title`; no source-title/default fallback |

`transport_copy` restores the current draft title after checkpoint merging for
both formats, so an older checkpoint cannot replace the current editor's title.
Scheduling reconciliation must not regenerate approved copy or alter its media.

## Regression and acceptance

Synthetic tests cover both generators, visible fields, JavaScript Short-title
serialization, actual SQLite title saves/reopens, stale-save rejection, title-only
generation preserving a manual caption and exact title transport. Existing copy
checkpoint tests remain in the focused suite. No private transcript, owner record,
review capability or provider receipt is included in these tests.

The paired ScheduleMaster correction blocks missing/unapproved YouTube titles
through the existing copy-integrity hold. Meta Shorts remain independent. Existing
provider receipts, unknown outcomes and separate configuration holds stay protected.

Before deployment: complete relevant CI and review both application diffs. After
separate release authorization, verify the actual mobile/desktop editor with owner
actions. Existing uploaded videos are reconciled by provider ID; changing their
metadata requires explicit authorization, never another upload. No production
publication is a test for this correction.
