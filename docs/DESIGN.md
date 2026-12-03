# `omp-autobio` — Autobiographical Context Compression for `omp`

**Target host:** `omp` `19.4.1` (`@oh-my-pi/pi-coding-agent` `19.4.1`)  
**Status:** Implemented design specification (synced with `v0.1.0` on `omp` `19.4.1`)

---

## 1. Purpose and Core Principles

Persistent agent personas (e.g., Vega, Cassini, long-running research or campaign personas) should never have their session cleared or collapsed into a third-person briefing checkpoint. Multiple real-world sessions append to and fold one continuous trajectory.

Core principles (adapted from Anima Research's autobiographical strategy, MoonL88537's continuity notes, and vgel's rolling-tail harness notes, stripped of overengineering):

1. **`omp-autobio` never destroys host-retained history.** Raw messages remain untouched in `omp`'s JSONL session log (`omp-autobio` never writes a `type: "compaction"` entry that causes `/resume` to collapse history into one summary checkpoint, and disables automatic in-place destructive pruning). *Scope note:* `omp`'s own JSONL persistence truncates individual strings above 500K chars and drops `jsonlEvents`, and an explicit operator `/shake` command mutates history outside `session_before_compact`; `omp-autobio` guarantees it never destroys host-retained history itself.
2. **Three regions: `Foundation Head + Middle + Tail`.**
   - **Foundation Head** (verbatim, curated, cache-stable): system prompt, tools, instructions, plus the session's bound **Agent Profile Identity Document** (`*.md` with standard `omp` agent YAML frontmatter, e.g. `~/.omp/agent/agents/<name>.md` or `.omp/agents/<name>.md`, curated by the agent itself over time via `autobio_profile` or edits). Because core identity lives in this curated document, `headConversationTokens` defaults to **`0`** — no arbitrary early conversation turns need to be locked verbatim (though `headConversationTokens > 0` remains optionally configurable).
   - **Middle** (autobiographical fold segments): ordered, non-overlapping, contiguous spans of raw branch entries before Tail, folded into first-person recollections authored by **the exact same active model** (`ctx.model`), rendered in context as clearly labeled autobiographical memory data (without inventing fake assistant provider provenance).
   - **Tail** (verbatim): the newest turns kept word-for-word so the agent continues mid-thought with full tool fidelity.
3. **Strict on-policy voice.** Autobiographical summaries are ALWAYS authored by the exact active session model object (`ctx.model`). Never silently substitute a cheaper or different model for summary writing. If the active model cannot run, abort the fold and leave the active view unchanged.
4. **Zero hindsight bias.** A folding call NEVER sees the Tail, newer segments, current live `context_notes`, per-turn system overrides, or post-hoc hints/rollover notes from a later turn. Each `L1` fold sees only `Head + earlier segments + target raw slice`. Each halving merge sees only `Head + earlier segments + segments being merged`.
5. **Preflighted, CAS-committed swaps.** Preflight the entire rendered request (Head + prior segments + slice + framing + instruction + output reserve) against the effective window before calling the model. Accept only complete text-only `stop` responses whose full rendered replacement is strictly smaller than the replaced span. Commit only via CAS on `(sessionId, sessionGeneration, baseStateSeq, unchanged covered prefix, identical model object reference)`, staging and publishing cleanly between requests.
6. **Agent agency + automatic safety net.** Supports agent-initiated folding at natural pauses (`autobio_fold`, with an optional note-to-future-self kept strictly in the Tail), proactive background folding before hard overflow, and manual `/autobio fold`.
7. **Lossless host-retained retrieval + cheap parallel scouts.** Full host-retained history lives on the JSONL branch; summaries only need narrative continuity and index cues. Provide deterministic search/read/timeline tools ($0) plus `autobio_scout` for parallel read-only trawling of raw history by a fast cheap model (`@smol` / `scoutModel`), with citation verification.
8. **Scoped suppression of competing compression + honest transport boundaries.** Suppresses built-in `omp` auto-compaction, destructive automatic pruning, snapcompact, and automatic `contextPromotion`, plus transport-appropriate request-level provider compression scrubbing. Explicitly rejects stateful server-side conversation transports (`antigravity-acp`, `cursor-agent`, `gitlab-duo-agent`, `devin-agent`) whose server memory `omp-autobio` cannot govern, and fails closed on direct side-inference calls whenever host secret obfuscation (`secrets.enabled`) is active.

### Explicit Non-Goals (Anti-Overengineering Guardrails)

- **No Anima multi-solver / logical-clock labyrinth.** No `flat-profile` / `kv-stable` / `kv-unified` solvers, no 6-of-same-level mandatory merge clock, no multi-turn `transitionPaceTokens` easing, no per-span resolution pinning solver.
- **No external SQLite/Chronicle database.** `omp`'s own append-only JSONL session branch (`pi.appendEntry` + `sessionManager.getBranch()`) is the single source of truth; `/resume`, `/branch`, and `/tree` recovery follow directly from branch snapshots. (Note: `appendEntry` is a logical branch append, not an fsync transactional database commit.)
- **No mandatory web server or browser UI.** Primary UX is native TUI (compact status widget + `/autobio` command), SSH-friendly, zero open ports.
- **No silent activation on subagents or unrelated sessions.** Default-off globally unless opted in via profile/workspace config or `/autobio enable`; gated on `ctx.agent.kind !== "main"` (not `depth > 0`, since `/tan` clones run at `depth: 0`) unless `enableInSubagents: true`.

---

## 2. Grounding in `omp` 19.4.1 Internals

Verified against `@oh-my-pi/pi-coding-agent`, `@oh-my-pi/pi-agent-core`, and `@oh-my-pi/pi-ai` `19.4.1`:

| Host mechanism | Verified location | Impact on `omp-autobio` design |
|---|---|---|
| `buildSessionContext()` | `session/session-context.ts:461-688,752-826` | Any `type: "compaction"` entry collapses history before `firstKeptEntryId` into a `compactionSummary` on `/resume`. **Never write a `compaction` entry.** State lives in `omp-autobio:state` custom entries. Also respects `reset_boundary` (`/clear`), prior native `compaction`, `excludeFromContext`, retry/empty assistant omission, and safe-slot `context_notes`. |
| `emitContext()` | `extensibility/extensions/runner.ts:2850-2919` | Runs before each LLM request with a cloned `event.messages` array; `getContextHistoryIndex` is temporary and cleared on return. Match and replace only provably aligned contiguous closed spans; keep unmatched synthetic/extension/in-flight messages **in place where they were**. Mark synthesized memory blocks with `markPerCallContextMessage`. |
| Handler timeouts | `extensibility/extensions/runner.ts:2306-2359,2847,2941`; `session/agent-session.ts:6058,6595,6624,6704` | Event handlers time out at **30 s** (`session_shutdown`: **2 s**); a timed-out/throwing `context` handler leaves input unchanged. **Automatic folding runs detached in background and publishes staged results cleanly between requests.** Because `agent_end` is fire-and-forget while `session_stop` is awaited (up to 30 s), headless `print`/`json` runs wait up to **25 s** in `session_stop` (`1.5 s` in `session_shutdown`) for an in-flight fold and publish before exiting. Tool `autobio_fold` and `/autobio fold` run directly without the 30 s event cap. |
| Competing host automation | `session/session-maintenance.ts:899-969,3588-3608,3790-3810,3890-3907,4014-4025`; `session/context-settings.ts:74-486` | Override session-only scoped settings via `findScopedSettings()` + `lookup()`: `compaction.enabled`, `midTurnEnabled`, `idleEnabled`, `asyncEnabled`, `experimentalContextManagement`, `methodOrder`, `supersedeReads`, `dropUseless`, `snapcompact.systemPrompt`, `snapcompact.toolResults`, **and `contextPromotion.enabled`** (which otherwise drops failed turns and retries *before* `compaction.enabled`). Snapshot prior **own runtime override** via `overlayLayers()` and call `clearOverride()` on deactivate when none existed. Also veto `session_before_compact` with `{ cancel: true }`. |
| Transport-specific wire controls | `pi-ai/src/providers/anthropic.ts`, `anthropic-wire.ts:324`, `openai-responses.ts:609-639`, `google-shared.ts:1078-1095`, `antigravity-cli.ts:31-76`, `cursor.ts:5120-5260`, `gitlab-duo-workflow.ts:1045-1081`, `devin.ts:79-82,250-298` | `before_provider_request` scrubs only request-level compaction controls: strip Anthropic top-level `compaction`, filter `compact_*` and `clear_tool_uses_*` from Anthropic `context_management.edits` and `compact-*` from `anthropic_beta`/`betas` (also under Bedrock `additionalModelRequestFields`), **preserving** `clear_thinking_20251015` and keeping legacy `compact_*` edits/betas whenever the request replays a signed `compaction` content block; filter `compaction` items from OpenAI Responses `context_management` array; rewrite `truncation: "auto"` → `"disabled"` (**preserving** `previous_response_id` and Google `cachedContent`). **Reject unsupported stateful transports** (`api`: `antigravity-acp`, `cursor-agent`, `gitlab-duo-agent`, `devin-agent`; `provider`: `antigravity-cli`, `cursor`, `gitlab-duo-agent`, `devin`). |
| Side inference & privacy boundary | `session/agent-session.ts:14932-15045`; `session/session-provider-boundary.ts:208-294`; `secrets/settings.ts:13` | Use exact captured `ctx.model`, `apiKey: ctx.modelRegistry.resolver(model, owningSessionId)`, unique side `sessionId`, abort signal, and let `pi-ai` resolve model headers/baseUrl natively (never resolve command-backed headers twice). Render historical turns/tools as **quoted structured text** so side calls require zero tool schemas (`tools: []`). Fail closed on side inference (`fold` and `autobio_scout`) when `secrets.enabled` is `true` because extensions cannot access the host's private `SecretObfuscator`. |
| Subagents, models, and tools | `extensibility/extensions/types.ts:624-676`; `session/session-tools.ts:2585-2605` | Gate subagents on `ctx.agent.kind !== "main"`. Resolve scout role via `ctx.models.resolve("@smol")`. On activation transitions and session rebinds only, diff ONLY our **6** owned `autobio_*` tool names against `pi.getActiveTools()` — never overwrite unrelated user tool choices. |

---

## 3. Architecture & Data Model

### 3.1 Session State Persistence (Custom Entries Only)

Persisted via `pi.appendEntry`:
- `omp-autobio:config` — session-local enable/disable, bound profile ref, and config overrides (`{ version: 1, enabled?: boolean, agentProfile?: AgentProfileRef | null, overrides?: Partial<AutobioProfileConfig> }`).
- `omp-autobio:state` — complete atomic fold snapshot (`AutobioStateV1`).

```ts
export interface FoldSegment {
  id: string;                 // "L1-001", "L2-001"
  level: number;              // 1 = folded from raw turns, 2+ = halved from prior segments
  startEntryId: string;       // inclusive raw branch entry ID
  endEntryId: string;         // inclusive raw branch entry ID
  startTurn: number;          // 1-based turn unit number (after active boundary)
  endTurn: number;
  startTimestamp: number;
  endTimestamp: number;
  rawTokens: number;          // estimated raw tokens of covered entries
  summaryTokens: number;      // estimated tokens of full rendered memory block (incl. framing)
  toolsUsed: string[];        // distinct tool names invoked in this span (index cue)
  authoredByModel: string;    // exact requested model "provider/id"
  servedModel?: string;       // response.upstreamModel ?? response.model when different from requested id
  summary: string;            // first-person autobiographical prose
  childIds?: string[];        // provenance IDs for level > 1
  createdAt: number;
}

export interface AutobioStateV1 {
  version: 1;
  /** Inclusive end entry ID of optional locked verbatim Head conversation turns; null by default when headConversationTokens === 0. */
  headEndEntryId: string | null;
  /** Ordered, contiguous, non-overlapping folded Middle segments. */
  segments: FoldSegment[];
  /** Monotonic sequence counter for segment IDs and CAS state revision. */
  nextSeq: number;
  /** Branch leaf entry ID at the moment the last Middle fold committed (generation boundary). */
  commitLeafEntryId: string | null;
  /** Leaf entry ID when the Foundation Head system prompt last changed (scrubs all prior assistants, even before fold #1). */
  prefixCommitLeafEntryId?: string | null;
  /** SHA-256 digest of the last Foundation Head block applied in `before_agent_start`. */
  lastSystemPromptDigest?: string | null;
  /** Prefix-change generation counter (bumped on each committed fold, Head digest change, or state reset). */
  prefixGeneration: number;
  lastRolloverNote?: { text: string; createdAt: number; afterEntryId: string };
  stats: {
    foldCount: number;
    halvingCount: number;
    lastFoldAt: number;
    lastFoldTokensBefore: number;
    lastFoldTokensAfter: number;
  };
}
```

### 3.2 Active Boundary & Rewind Recovery

On `session_start`, `session_switch`, `session_tree`, `session_branch`, `session_clear`:
1. Walk `branch = ctx.sessionManager.getBranch()`.
2. Compute `activeBoundaryIndex`:
   - Start after the newest `reset_boundary` entry (`/clear`), if any. (`onSessionClear` re-appends the session's `omp-autobio:config` entry after `/clear` so enablement and profile binding survive while fold state resets.)
   - If a prior native `compaction` entry exists after that boundary (from before `omp-autobio` was enabled), fence the active raw slice at its retained region (`firstKeptEntryId`, or `compactionIdx + 1` when `preserveData.openaiRemoteCompaction` is present or `firstKeptEntryId` is missing) so alignment matches `buildSessionContext()`.
3. Build `entryIndexById` for entries after `activeBoundaryIndex`.
4. Scan backward (after `activeBoundaryIndex`) for the newest `omp-autobio:state` entry whose `headEndEntryId` (if non-null) and every `segment.startEntryId`/`endEntryId` exist in `entryIndexById` in strictly increasing branch order. Rewinding on `/branch` or `/tree` automatically recovers the newest valid prior snapshot (or empty state).

---

## 4. Budget Geometry & Two-Stage Folding Algorithm

### 4.1 Configuration & Effective Window Clamping

Config resolution order: built-in defaults → `~/.omp/agent/omp-autobio/config.json` (or `OMP_AUTOBIO_CONFIG`) → matching profile (by `cwd` glob/prefix + `model` glob) → workspace `.omp/autobio.json` → session `omp-autobio:config` entry.

Defaults:
- `enabled: false`
- `headTokens: 40_000` (budget allowance for fixed system+tools + bound agent profile identity doc; `headConversationTokens` defaults to **`0`** so no arbitrary early conversation turns are locked verbatim)
- `tailTokens: 70_000` (verbatim recent turns)
- `softThresholdRatio: 0.70` (minimum occupancy for non-forced `autobio_fold` / `/autobio fold` without `tailTokens`/`--tail`; no rollover hint is injected into the conversation), `autoThresholdRatio: 0.80`, `hardThresholdRatio: 0.90`, `targetRatio: 0.55`
- `maxInputTokensPerPass: 100_000`, `l1CompressionRatio: 0.20`, `minSummaryTokens: 400`, `maxSummaryTokens: 6_000`, `maxHalvingSteps: 3`
- `maxScouts: 4` (hard cap `8`), `enableInSubagents: false`

Proportional clamping on smaller windows `W`:
- `effectiveBudget = min(config.budgetTokens ?? W, W)`
- Threshold monotonicity enforced: `soft <= auto <= hard`, and `targetTokens = min(floor(effectiveBudget * config.targetRatio), softThresholdTokens)`.
- `headConvTargetTokens = min(floor(config.headConversationTokens), floor(effectiveBudget * 0.25))`
- `messageAllowance = max(0, targetTokens - fixedOverheadTokens - headConvTargetTokens)`
- `tailTargetTokens = min(floor(config.tailTokens), floor(effectiveBudget * 0.45), floor(messageAllowance * 0.75))` (the `0.75 * messageAllowance` cap keeps small windows from starving Middle)
- `middleBudgetTokens = max(config.minSummaryTokens, messageAllowance - tailTargetTokens)`

### 4.2 Turn-Unit Partitioning

Group persisted conversation entries (after `activeBoundaryIndex`, skipping `excludeFromContext` and retry/empty error assistant turns) into atomic **turn units** starting at each `user` message (or standalone non-tool entry) and bundling all subsequent `assistant` + `toolResult` messages until the next turn start.
- Head end, segment boundaries, and Tail start ALWAYS fall on turn-unit boundaries (`toolCall`/`toolResult` pairs never split).
- Head locks on the first fold to the longest prefix of turn units fitting `effectiveHeadConv` without overlapping Tail.
- Tail keeps the newest suffix of turn units fitting `effectiveTail`, always keeping at least the newest 1 turn unit verbatim. A one-shot `tailTokens` (`autobio_fold`) or `--tail <tokens>` (`/autobio fold`) override clamps to `[0, tailTargetTokens]`, moves only the Middle/Tail boundary for that fold (still keeping ≥ 1 turn unit), and bypasses the `softThresholdTokens` no-op gate.

### 4.3 Two-Stage Folding (One-Shot L1 + Stepwise Halving)

All side-inference summarization calls:
- **Exact same model object** (`ctx.model`), `apiKey: ctx.modelRegistry.resolver(model, owningSessionId)`, unique side `sessionId = "${sessionId}:autobio-fold:${seq}"`, `tools: []`. On reasoning-capable models without an explicit effort override, side calls pass `disableReasoning: true` (skipped only when a `lowest-effort` OpenAI-compatible endpoint has no declared effort ladder), and on shared-cap reasoning adapters (`openai-completions`, `google-interactions`, etc., excluding `anthropic-messages`, `google-generative-ai`, `google-vertex`, and `anthropic-adaptive` Bedrock where `pi-ai` already inflates `maxTokens`) add reasoning headroom (`+12_288` fold / `+8_192` scout) bounded by `model.maxTokens` and `wireLimit - inputTokens` so a mandatory or lowest-effort thinking preamble never starves the visible reply.
- **Fail closed (live policy & redaction boundary):** Recheck `secrets.enabled` across every hook, tool/command entry, `before_provider_request`, fold admission/steps/`beforeDispatch`/commit/publication, and scout entry/dispatch/return; enabling `secrets.enabled` mid-flight aborts and invalidates any in-flight or staged fold and discards scout results. Distinguish host `secrets.enabled` from third-party `context`-hook redaction/exclusion extensions: `align.ts` fails open on live requests whenever an earlier handler omits, rewrites, or marks an entry `excludeFromContext: true`, but third-party context hooks do not fence raw-branch side calls (`fold`/`scout`). Reject unsupported transports (`antigravity-acp`, `cursor-agent`, `gitlab-duo-agent`, `devin-agent` / providers `antigravity-cli`, `cursor`, `gitlab-duo-agent`, `devin`).
- **Zero hindsight:** Prompt contains ONLY a neutral autobiographical first-person system framing (plus optional static persona name label — NEVER the live mutable Agent Profile body, NO live per-turn system overrides from other extensions, NO live `context_notes`, NO Tail, NO post-hoc focus hints), optional locked Head turns (if configured), earlier folded segments, and the target raw slice (or segments to halve) rendered as quoted structured text (including tool names, bounded args, and tool results). Because the living Agent Profile may be authored or updated later (e.g. during `/autobio migrate`), excluding it from side folds guarantees strict zero hindsight while keeping Core Identity cleanly separated from Middle continuity.
- **Full-request preflight (exact admission):** Budget geometry and status display use fast `chars/4` estimates, while final fold admission (`maxInputTokensPerPass` and the 90% request ceiling `floor(effectiveBudget * 0.90)`) counts the ENTIRE rendered request (`system + messages + maxTokens output reserve`, where `outputReserve = min(model.maxTokens, ceil(targetTokens * 1.5) + 256)`) using `countTokensExact` via the host `@oh-my-pi/pi-agent-core` `Tokenizer` (o200k fallback; calibrated estimate on Gemini 4). If a candidate slice exceeds the limit, shrink it by dropping trailing turn units (down to 1 turn unit). Before declaring a lone turn unit `unfit`, retry rendering along the rescue ladder with tighter tool-result/arg and intermediate `[my reasoning]` bounds (`4000/2000 → 2000/1000 → 1000/500 → 500/0 → 250/0` chars, marking elisions and omitting transient thinking on the tightest rungs; user and assistant prose are never truncated). If even 1 turn unit + Head + prior segments + output reserve does not fit (or exceeds `maxInputTokensPerPass`), abort cleanly and mark the session `unfit` with an actionable message (never sending an oversized 400 or silently truncating).
- **Strict acceptance & atomic rollback:** Require `stopReason === "stop"`, text-only content (zero `toolCall` blocks), non-empty trimmed summary, and `renderedSummaryTokens < replacedSpanTokens`. A fold cycle is atomic: any `error`, `blocked`, `aborted`, or `stale` step discards every earlier pass in that cycle; only `unfit` (a boundary rather than a failure) preserves earlier valid passes.

**Stage 1 (L1):** Partition `unfoldedMiddle` into the fewest contiguous turn-unit slices whose exact quoted-transcript tokens fit `<= maxInputTokensPerPass` and full-request preflight (normally 1 slice = one-shot fold). Target `clamp(floor(rawTokens * l1CompressionRatio), minSummaryTokens, maxSummaryTokens)` additionally capped at `floor(rawTokens / 2)`. Fold each slice sequentially into `L1` segments.

**Stage 2 (Stepwise halving):** While `sum(seg.summaryTokens) > middleBudget` and `halvingSteps < maxHalvingSteps`:
- Select the oldest contiguous prefix of `candidateSegments` (at least 2 segments when `>= 2` exist, growing until covering `>= 50%` of compiled Middle tokens; or the single segment if only 1 oversized segment exists).
- Target `max(minSummaryTokens, floor(selectedTokens * 0.5))`.
- Fold ONLY `Head + selected oldest prefix` (Tail and newer segments strictly excluded) into one merged `L(maxLevel + 1)` segment.
- Multi-segment merges (`count >= 2`) require strict reduction (`merged.summaryTokens < selectedTokens`) or fail atomically. Single-segment re-condensations (`count === 1`, no merge) require at least 20% reduction (`SINGLE_SEGMENT_MIN_REDUCTION_RATIO = 0.2`); otherwise Stage 2 stops cleanly at the prose density floor, preserving earlier passes, and halve-only background auto-folds suppress repeat retries for that `(nextSeq, model, middleBudget)` until new turns enter Middle or state/model/budget changes.

**Stage 3 (CAS Commit & Stage-Between-Requests):**
- Verify `(sessionId, sessionGeneration, baseState.nextSeq, unchanged covered prefix IDs on live branch, ctx.model === capturedModel, !isSecretsEnabled())`.
- Stage the completed fold (tagged `"background"` or `"immediate"`) and publish at the next prompt boundary (`before_agent_start`, first `context`, `agent_end` only when `!willContinue`, loop counter matches, and `ctx.isIdle()`, idle completion, headless `session_stop`, or `session_shutdown`). Explicit caller folds carrying `tailTokens` or `note` supersede an in-flight or already-staged `"background"` auto-fold without touching `"immediate"` folds; plain caller folds await an in-flight background fold (waking on settlement, background abort/invalidation, or caller signal), verify `(generation, sessionId, model, nextSeq)` before adopting or retrying, and return `stale` if the session or model changed mid-wait. Mid tool loop, a staged fold activates early at `hardThresholdTokens` ONLY for unsigned `openai-completions` loops (model has no `thinking.prefixBinding`, API is `openai-completions`, and every assistant reply since the last user message came from `openai-completions`); Anthropic, Bedrock, Google, Responses, and any `prefixBinding` model always wait for the loop to close. At publish time, `takeStagedIfValid` re-stamps `commitLeafEntryId` to the live leaf, carries forward live `prefixCommitLeafEntryId`/`lastSystemPromptDigest`, bumps `prefixGeneration`, and appends `omp-autobio:state`. Automatic background folds back off for `60 s` after a provider `error`.

---

## 5. `context` Hook Alignment & Memory Rendering

On `context` (`pi.on("context", ...)`):
1. Publish any staged fold state whose CAS invariants still hold.
2. If disabled, or BOTH `state.segments.length === 0` AND no pre-change system-prompt scrubbing is needed (`!state.prefixCommitLeafEntryId`), return `undefined`.
3. Align `event.messages` monotonically against active branch entries (after `activeBoundaryIndex`) using exact semantic matching (`role`, `timestamp`, `customType`, `toolResult.toolName`, `text`, `image` `mimeType`+`data`, and `toolCall` `id`+`name`+deep-equal `arguments`).
   - Unmatched synthetic/extension/in-flight messages (e.g., `wiki-memory-pin`, `context_notes`, streaming/unpersisted tool results) stay **in place at their exact relative positions**.
   - **Strict full-span coverage:** Any live message marked `excludeFromContext === true` never matches a record. Replace a `FoldSegment` (`startEntryId..endEntryId`) ONLY when every persisted record in its span matches in order (barring host-elided dangling-call-only turns) and no unrecognized `assistant`/`toolResult` sits inside the span. If an earlier context handler omitted, rewrote, or marked `excludeFromContext: true` on any record in the span, fail open (warn and return `undefined`) rather than reintroducing omitted history.
4. Render each replaced segment as a single `user` message marked with `markPerCallContextMessage`:
   ```text
   [Autobiographical Memory L1-001 · L1 · turns 5–14 · 2026-12-01..2026-12-02 · tools: bash, read, edit]
   (First-person recollection authored by your same model; verbatim history remains accessible via autobio_search / autobio_read / autobio_scout.)

   <exact first-person summary prose>
   ```
   This preserves first-person voice verbatim, disables Anthropic server-side Message Threads safely without breaking rolling Tail cache breakpoints, and never invents fake `assistant` provider provenance.
5. **Generation-boundary provider-aware scrubbing for pre-change assistants:**
   - Two distinct prefix boundaries apply whenever `prefixGeneration > 0`:
     - **Middle fold boundary** (`state.commitLeafEntryId`, when `segments.length > 0`): covers pre-fold Tail assistant messages (`entryIndex <= entryIndexById.get(commitLeafEntryId)`) without touching locked Head turns.
     - **System-prompt prefix boundary** (`state.prefixCommitLeafEntryId`, updated ONLY when `before_agent_start` actually applies a changed Foundation Head digest — NOT mid-tool-loop): covers EVERY assistant message at or before `prefixCommitLeafEntryId` (including locked Head turns and even before fold #1!), because a Head system-prompt change alters the prefix before all prior turns.
   - Post-change / post-fold Tail messages are ALWAYS passed through by exact object reference!
   - For candidate pre-change assistant messages only:
     - When the model has prefix-bound thinking (`model.thinking?.prefixBinding === true`) or Anthropic/Bedrock/Google signed thinking blocks (`thinking` with `thinkingSignature`, `redactedThinking`), strip only those invalidatable thinking blocks while keeping `text` and `toolCall` blocks intact (and clearing `thoughtSignature` on Google toolCall blocks only if present on pre-change turns).
    - On OpenAI Responses-family pre-change assistant turns, strip BOTH carriers of server-issued reasoning while preserving visible text and tool calls: clear `thinkingSignature` from `thinking` blocks and drop `openaiResponsesHistory` `providerPayload` — except when it carries `encryptedReasoningFloor: true`, in which case replace it with an item-less incremental floor marker (`dt: true, items: [], encryptedReasoningFloor: true`) so refused earlier blobs stay protected without replaying stale items. On Google turns whose blocks were scrubbed, also drop `geminiNativeContent` `providerPayload`.
    - On OpenAI Responses-family pre-change assistant turns, strip BOTH carriers of server-issued reasoning while preserving visible text and tool calls: clear `thinkingSignature` from `thinking` blocks and drop `openaiResponsesHistory` `providerPayload` — except when it carries `encryptedReasoningFloor: true`, in which case replace it with an item-less incremental floor marker (`dt: true, items: [], encryptedReasoningFloor: true`) so refused earlier blobs stay protected without replaying stale items. If the newest `encryptedReasoningFloor`-bearing assistant in the original live array does not survive with its marker (e.g., folded into Middle, dropped, or scrubbed to empty), propagate the floor to every retained earlier Responses-family assistant (including locked Head turns) by stripping their `thinkingSignature`s and encrypted `reasoning` items from `openaiResponsesHistory`. On Google turns whose blocks were scrubbed, also drop `geminiNativeContent` `providerPayload`.

---

## 6. Persistent-Agent Profiles, Retrieval, and Tools

### 6.1 System Prompt Kernel, Bundled Skill, and Core Identity Separation
- **Core architectural split:**
  - **Foundation Head (slow-changing Core Identity):** System prompt kernel + bound Agent Profile document (`*.md` with native `omp` agent frontmatter). Holds enduring personality, values, voice, working principles, and relationships — things that change very slowly over time if at all. Never a chronological log or scratchpad.
  - **Middle (Overall Identity & Continuity + External Memory Elicitation):** First-person autobiographical fold segments carrying lived continuity, evolving arcs, reasoning, and exact cues that elicit deeper recall from both raw session history (`autobio_search` / `autobio_read` / `autobio_scout`) and external memories (wiki memory, notes, project files).
  - **Tail (Working Memory):** Verbatim recent turns.
- **Bundled skill (`skills/autobio/SKILL.md`):** Auto-discovered by `omp` (`discovery/omp-plugins.ts`) as `skill://autobio` whenever `omp-autobio` is loaded as an extension. Explains the Head/Middle/Tail philosophy, how to keep Core Identity separate from Middle continuity and external memories, and full usage of all 6 tools and `/autobio` workflows.
- **Compact System Prompt Kernel + Head injection (`before_agent_start`):**
  - When active, `before_agent_start` returns `{ systemPrompt: [...event.systemPrompt, headBlock] }` (always a new array, never mutating `event.systemPrompt` in place).
  - The single deterministic block contains: (1) a concise static kernel (~120 tokens) explaining the Head/Middle/Tail split and pointing to `skill://autobio`, plus (2) the bound Core Identity Profile body (if bound and present on disk, or a pending note during migration).
  - Cached by SHA-256 digest (`lastSystemPromptDigest` persisted in `AutobioStateV1`). Ordinary turns keep identical bytes; when the block digest changes (migration, attach, detach, `autobio_profile` write, external edit, or `disable → enable` after any prompt sent while inactive cleared `lastSystemPromptDigest` to `null`) and `before_agent_start` actually runs for the next prompt, `prefixGeneration` increments and `prefixCommitLeafEntryId` stamps the current leaf so prior signed thinking is scrubbed safely. This one-off cache-bust during bootstrap/migration amortizes over the long persistent session-of-sessions.
- **Native `omp` Agent Profile compatibility & concurrency safety:**
  - Uses `omp`'s native `parseFrontmatter` (`@oh-my-pi/pi-utils`, tolerating leading HTML comments before `---`). Requires string `name` and `description`; `main`/`sub` reserved; supports `thinking-level`/`thinkingLevel`/`thinking` and `model` YAML array or CSV string. Preserves leading comments and all unfamiliar frontmatter keys untouched.
  - Discovery checks explicit path → nearest `.omp/agents/` directory walking up from `cwd` → `<agentDir>/agents/` (`PI_CODING_AGENT_DIR` or `~/.omp/agent`), matching frontmatter `name`. Note: files in `.omp/agents/` or `~/.omp/agent/agents/` are native `omp` agent definitions visible to subagent discovery; users wanting private storage can pass `--path <file>`.
  - New files are created owner-only (`0600`) via exclusive create (`temp + linkSync`, falling back to `openSync("wx")`). Updates preserve existing file mode, write through symlinks to their resolved target (rejecting dangling symlinks), compute `contentHash` / `readRawProfileHash` / under-lock CAS as the SHA-256 of the raw file bytes (`Buffer`), and serialize through a cooperating `${path}.autobio.lock` lockfile (`"wx"`, storing `{ pid, nonce, acquiredAt }`) + atomic temp/rename. Foreign locks are never renamed or unlinked: after `lockWaitMs` (default 1 s) writes fail closed (`locked`, naming the lock path and recorded owner PID; manual cleanup is required if a process crashes inside the sub-millisecond critical section).
- **Session start & migration flows (19.4.1-safe):**
  - `/autobio start [name|path]` — preflights the profile BEFORE switching; calls `ctx.newSession({ setup })` where `setup(manager)` writes `omp-autobio:config`, `await manager.setSessionName(ref.name, "user")`, and `await manager.ensureOnDisk()`. Because `omp` 19.4.1 fires `session_switch` BEFORE `setup(manager)` and resets widgets after `setup`, the handler checks `!result.cancelled && setupRan && ctx.sessionManager.getSessionId() === newSessionId`, then explicitly rehydrates config/profile, syncs owned tools + suppression, applies frontmatter `model` / `thinking-level`, and refreshes the TUI widget. (With no argument, lists discovered profiles.)
  - `/autobio migrate <name> [--project | --path <file>] [--overwrite]` — validates name & target path (refuses overwrite unless `--overwrite`), appends `omp-autobio:config`, activates suppression + owned tools immediately (surfacing pending profile status in widget until written), and sends the migration prompt via `pi.sendUserMessage(prompt, { deliverAs: "followUp" })` so active tool batches are never interrupted mid-flight. With `--overwrite` on a valid profile, the prompt requires reading first and passing `expectedHash`; on an unparseable file, it stores an in-memory one-shot `{ sessionId, path, contentHash }` raw-byte grant (cleared on first write or any reconfigure) so `autobio_profile` exposes only `malformed: true` + `contentHash` (zero raw file bytes or parse errors), requires `expectedHash === grant.contentHash`, and passes the granted hash to under-lock CAS.
  - `/autobio attach <name|path>` (also enables autobiographical context) / `/autobio profile` / `/autobio detach` — bind an existing profile to the current session, inspect the active core identity doc, or detach it.

### 6.2 Owned Tools (6 tools)
All 6 tools register with `loadMode: "essential"`, `defaultInactive: true`, toggled by diffing ONLY these 6 names against `pi.getActiveTools()` on activation transitions:
- `autobio_profile` ($0): Read or evolve the session's bound core identity profile file on disk (`action: "read" | "write"`, affecting every session bound to that file from each session's next prompt). Restricted strictly to the session's bound profile path, enforces optimistic concurrency (`expectedHash` / no-clobber) and one-shot hash-only replacement for authorized unparseable files, preserves leading HTML comments and YAML frontmatter fields, enforces a safe token ceiling (`<= 35%` of `effectiveBudget` via `countTokensExact`), and writes atomically (`0600` new, preserving mode/symlinks on update).
- `autobio_timeline` ($0): Map of Foundation Head (including bound profile tokens), folded Middle segments, unfolded Middle, Tail, budget & suppression status.
- `autobio_search` ($0): Full-text / regex search over active raw branch (fenced at `reset_boundary`, skipping `excludeFromContext`). Regex scans run off-thread in a Bun `Worker` with a 1,500 ms hard timeout behind a single per-process slot reserved synchronously before launch and released only on worker `close` (so regex scans run strictly one at a time per process; literal searches run inline and unrestricted) and reject backreferences/nested quantifiers. Returns `entryId`, `turn`, `timestamp`, `role`, `segmentId`, bounded snippet.
- `autobio_read` ($0): Paginated verbatim read by `segmentId`, `fromEntryId`/`toEntryId`, or `fromTurn`/`toTurn`, with cursor supporting **intra-entry character offsets** for giant entries (`maxChars` default 12,000, cap 40,000).
- `autobio_scout` (`scoutModel` or `ctx.models.resolve("@smol")` fallback active model): Parallel read-only raw-history trawl (default 4 scouts, hard cap 8). Fails closed on live `secrets.enabled` rechecks at entry, dispatch, and return. Validates returned `entryId`s exist in the assigned chunk and verbatim quotes match the entry text; reports partial coverage on timeout/failure.
- `autobio_fold` (exact active model): Agent-initiated fold at natural pauses with optional `note` (kept in Tail/tool result only — never injected into fold prompt!), `force`, and one-shot `tailTokens` (clamped `[0, tailTargetTokens]`, keeps ≥ 1 turn unit, bypasses `softThresholdTokens`).

---

## 7. Commands, TUI, and Verification Plan

- `/autobio [start [name|path]|migrate <name>|attach <name|path>|profile|detach|status|fold [--force] [--tail <tokens>]|enable|disable|inspect [id]|config|reset-state]` + compact one-line TUI widget (`autobio[vega]: H 12k · M 24k (3 segs) · T 62k / 512k (19%)` + `[folding...]` / `[unfit]` / `[secrets-paused]` / `[profile pending]` / `[fold error]`).
- **Unit tests** (`test/unit/`): config/clamping/transport-guard, agent profile discovery/frontmatter preservation/atomic write/hash refresh, suppression/own-override restore/payload scrubber, branch/boundary/turn-units/rewind recovery, alignment/in-place synthetic preservation/generation thinking scrub, prompts/zero-hindsight/preflight, fold engine/CAS/halving/strict acceptance, retrieval/intra-entry pagination/scout citation verification.
- **Integration tests** (`test/integration/`): full hook lifecycle, `/autobio start` + `/autobio migrate` + `autobio_profile` self-curation + Head refresh, multi-fold + L2 halving + rewind + `/resume`, `session_before_compact` veto, delayed background fold canceled on switch/model-change/reset, `secrets.enabled` fail-closed, giant-turn `unfit` surfacing, signed post-fold tool-loop replay.
- **Deterministic E2E (`test/e2e/run.ts`, in CI)**: real compiled `omp/19.4.1` against local loopback mock OpenAI-compatible server + mock provider; covers profile-bound Head injection + curation, L1 + L2 folds, wire payload suppression, zero hindsight on wire, multi-process `--resume` with zero `compaction` entries, and all 6 `autobio_*` tools.
- **Paid real-agent E2E (`test/e2e/paid-deepseek.ts --paid`, opt-in, NOT in CI)**: paired two-agent `opencode-go/deepseek-v4.1-flash` (`--thinking high`, `--budget 20000`, soft `--max-usd 2` ceiling against session-reported cost + estimated fold/scout side-call cost) multi-phase trajectory (14 prompts across 7 processes: 1 fresh + 6 `--continue`, living agent profile in Head, planted needles in Phase 1–3, workspace rotated away before Phase 4 recall probes via `autobio_search`/`read`/`scout`, deterministic JSONL audit). Hosted CI (`GITHUB_ACTIONS`, `GITLAB_CI`, `BUILDKITE`, `CIRCLECI`, `JENKINS_URL`, `TF_BUILD`) is unconditionally refused regardless of `OMP_AUTOBIO_PAID=1`.
