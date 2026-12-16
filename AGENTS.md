# Ripped Shorts — Codex guidance

## Railway operational policy

For enchanting-fascination / production, start at `railway-workflow/AGENTS.md` in the Tech Wizardry workspace. Use application requirements RS-01, RS-02 and SM-01. Preserve artifact and approval identity across intake routes. Keep the customer pilot governed by its own scope.

## Navigate before changing code
- In an indexed checkout, run `codebase-index doctor` and `codebase-index update`; use `search`, `refs`, `impact`, and `diff-impact` to narrow code exploration.
- Verify graph results against source code, tests, and runtime contracts; missing edges do not prove a dependency is absent.
- If the indexer is unavailable, inspect source directly. Never invent index findings.
- For changes to the Audio Master handoff, inspect `Haynes90/audiomaster` independently. This tool does not provide a unified multi-repository graph.

## Change discipline
- Timed transcripts share `transcript_timing.normalize_transcript` across acquisition, retained caches, Audio Master ingress and topic mapping. Preserve measured words/speakers, ordering and source identity; only explicit measured word wrappers may be reassembled. Never invent duration or sort uncertain input. Keep deterministic transcript holds out of unchanged watchdog retries. See `tests/test_transcript_contract.py` and the existing bounded reliability record.
- Follow Portfolio Engineering Standard §18 for external AI data. Reuse `selection_specs` envelope/candidate contracts and the existing evidence/cache ledger. Preserve candidate-level failure evidence and incomplete coverage; never turn an operational failure into valid empty content. Add deterministic recorded-response/adversarial and checkpoint regression tests to existing CI. Keep editorial frameworks and owner approvals independent of technical validation.
- For source/provider failures, distinguish acquisition from verification and
  inspect retained file/transcript checkpoints before any retry. Preserve exact
  timing and source revision; reuse the official public metadata and existing
  speech caches before considering new credentials or provider calls. Optional
  notifications must not undo successful machine work or replace human approval.
- Change only verified responsible code; avoid refactors and unrelated edits.
- Preserve retained jobs, existing approvals, publishing pauses, scheduling constraints, and retry/idempotency behavior unless explicitly authorized.
- Run targeted and contract tests. Do not deploy, replay, publish, or change production settings without explicit authorization.

## Freshness
- The CI smoke test builds a temporary index on push/PR; it is not shared with local or cloud Codex workspaces.
- On each local checkout/pull, run `codebase-index update`. For continuous local updates, run `codebase-index watch --debounce 500` with the `[watch]` extra.
- For local and cloud installation, parser preflight, and optional MCP setup, follow `docs/CODEBASE_INDEX.md`.

## Protected website baseline

For portal, approval, copy, collaborator, finalization or handoff changes, consult `docs/portal/README.md` and its `capabilities.json` component/test register. Reuse the existing requirements and regression suites; update affected capability evidence and the change-impact record. Run the existing required checks and dedicated Chromium/WebKit portal workflow. Production acceptance must verify saved outcomes and downstream receipts; technical sessions must not create owner decisions. Preserve documented physical-device and historical-log limitations.

## Independent engine verification and checkpoint recovery

For AutoClip/portal changes, use the existing integration and capability registers
for direct reuse, adapters, retired paths and independent verifier evidence.
Resume identity-verified checkpoints; preserve verified media revisions and
distinguish technical checks from authorized editorial decisions. Native16:9,
distribution and approval contracts remain protected. Assign one production
browser owner and a verifier distinct from the implementer. Apply the installed
Portfolio Engineering Standard §§6–12 and §15; do not infer acceptance from CI,
imported source, visible controls or deployment alone.
