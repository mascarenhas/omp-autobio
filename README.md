# `omp-autobio`

Autobiographical context compression extension for [`oh-my-pi` (`omp`)](https://github.com/can1357/oh-my-pi) (`19.8.14`).

Instead of clearing sessions or replacing history with a third-person compaction summary, `omp-autobio` keeps one continuous, lossless JSONL trajectory and compiles each model request into three regions: a slow-changing **Foundation Head**, a first-person **Autobiographical Middle** written by the active model itself, and a verbatim **Tail**.

## Mental model

```text
Compiled request view (ephemeral, rebuilt in the `context` hook)
┌─────────────────────────┬───────────────────────────────────┬──────────────────────────┐
│ Foundation Head         │ Autobiographical Middle           │ Verbatim Tail            │
│ • System prompt + tools │ • [Autobiographical Memory L2-…]  │ • Recent turns verbatim  │
│ • Static kernel         │ • [Autobiographical Memory L1-…]  │ • Full tool calls/results│
│ • Core Identity Profile │ • Unfolded turns (until folded)   │ • Open tool loop intact  │
│ • Optional Head turns   │                                   │                          │
└─────────────────────────┴───────────────────────────────────┴──────────────────────────┘
                                         ▲
                                         │ read-only cues & lossless lookup
                                         │ (autobio_search / read / scout)
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Lossless omp JSONL session branch (single source of truth)                             │
│ • Every raw user, assistant, and toolResult message preserved (0 compaction entries)   │
│ • Custom entries only: `omp-autobio:config` and `omp-autobio:state`                    │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

| Region | Role | Changes | Form |
|---|---|---|---|
| **Foundation Head** | System prompt, active tools, compact kernel, bound **Core Identity Profile**, and optional locked opening turns | Rarely, and explicitly | Verbatim prefix on every request |
| **Autobiographical Middle** | Lived continuity (arcs, decisions, reasoning, open threads) plus associative cues (paths, symbols, IDs, dates, external docs) | Grows as turns fold (`L1`) and older spans condense (`L2+`) | First-person `user` memory blocks authored by the exact active model |
| **Verbatim Tail** | Immediate working memory | Every turn | Word-for-word recent turns (always at least the newest turn unit) |

### Design invariants

- **Lossless JSONL history:** `omp-autobio` never writes a native `type: "compaction"` entry and disables host auto-compaction and destructive pruning while active. Raw turns remain intact across `/resume`, `/branch`, and `/tree`. Stale-read prunes and `/shake` edits that `omp` recorded earlier (before you enabled it, or in the session a fork started from) stay in effect, including after `/autobio roll`, and their originals remain searchable.
- **Same-model voice:** Fold summaries are always written by the exact active session model object (`ctx.model`). If that model cannot run, the fold aborts without silently substituting another model.
- **Zero hindsight bias:** A fold call sees only a neutral first-person framing (with an optional static persona label), optional locked Head turns, earlier segments, and the raw span or older segments being folded. It never sees the Tail, newer segments, live `context_notes`, the mutable Core Identity Profile body, or an `autobio_fold` rollover `note`.
- **Preflighted, atomic, CAS-committed swaps:** Context measurement anchors to valid post-fold provider usage when available and falls back to the model-aware host `Tokenizer` (`countTokensExact`, falling back to `o200k` when unnamed), which also gates fold admission against `maxInputTokensPerPass` and 90% of `effectiveBudget` (`input + output reserve`). Behind downstream bridges that materially shed older tool-result bodies (`localCompiledTokens - compiledTokens` at least `20%` of local compiled context and at least `rawMiddleAutoFoldFloor`), soft and automatic folding also trigger once local raw occupancy reaches threshold with enough unfolded Middle (`rawMiddleAutoFoldFloor`), preserving first-person narrative memory before raw tool outputs disappear from active context; hard-threshold warnings and mid-loop nudges follow the primary compiled context estimate (`compiledTokens`, provider-anchored when available else tokenizer) and never the bridge raw-Middle override. Fold cycles are atomic: any `error`, `blocked`, `aborted`, or `stale` step rolls back the entire cycle (only `unfit` preserves earlier valid passes). Finished folds activate at the next prompt boundary; mid tool loop a staged fold activates early at `hardThresholdTokens` only for unsigned `openai-completions` loops (Anthropic, Bedrock, Google, Responses, and any `prefixBinding` model always wait for the loop to close).
- **Pinned fold barriers (`autobio-pin`), read-only inherited profiles (`profileReadOnly`), and read-only range summarization (`omp-autobio:summarize-range`):** External extensions (such as `omp-agy-swarm` for cache-preserving forks) can append a `custom_message` with `customType: "autobio-pin"` to pin an immutable marker inside the trajectory. Folding and halving treat pinned turns as hard barriers—never folding across them or swallowing them—while still folding runs before and after each pin. Setting `profileReadOnly: true` lets a fork inherit a parent's Core Identity Profile byte-for-byte without being able to mutate the parent's file on disk. Emitting `omp-autobio:summarize-range` on the session's `EventBus` (or calling `runRangeSummary`) produces a self-contained first-person summary of `[fromEntryId..toEntryId]` (default: latest `autobio-pin` to leaf) compressed to `budgetTokens` without mutating session state.

## Installation and enabling

Requires [`omp` `19.8.14`](https://github.com/can1357/oh-my-pi/releases/tag/v19.8.14) and Bun.
Run directly from a local checkout:

```bash
omp -e /path/to/omp-autobio/src/index.ts
```

Or install as an `omp` extension package (the `package.json` `"omp": { "extensions": ["./src/index.ts"] }` manifest exposes the entrypoint automatically).

### Default-off safety and bundled skill

- **Opt-in by default:** `enabled` defaults to `false`, and `enableInSubagents` defaults to `false` (`ctx.agent.kind !== "main"`). Loading the extension changes nothing until you enable it via `/autobio enable`, `/autobio start`, `/autobio attach`, `/autobio migrate`, or configuration.
- **Bundled skill:** `skills/autobio/SKILL.md` is auto-discovered by `omp` as `skill://autobio` whenever the extension is loaded. The Foundation Head kernel points the agent to `skill://autobio` for full operating instructions.

## Quick start

### Start a new session bound to an existing profile

```text
/autobio start
/autobio start vega
```

Without an argument, `/autobio start` lists discovered profiles. With a name or path, it opens a new named session, enables autobiographical context, binds the profile, and applies any valid `model` and `thinking-level` frontmatter fields.

### Migrate a running session into a persistent agent

```text
/autobio migrate vega
/autobio migrate vega --project
/autobio migrate vega --path ~/notes/vega.md
/autobio migrate vega --overwrite
```

`/autobio migrate` validates the name and target path, enables autobiographical context immediately, marks the profile pending in the status widget, and queues a follow-up prompt asking the agent to distill its enduring identity into the file via `autobio_profile`. Existing files are refused unless `--overwrite` is passed. With `--overwrite`, the agent reads first and passes `expectedHash`; if the existing file is not a valid profile, an in-memory one-shot grant lets `autobio_profile` return only `malformed: true` and its `contentHash` (never exposing raw file bytes) so the agent can replace it safely.

### Attach, enable, or fold manually

```text
/autobio attach vega          # bind an existing profile and enable autobio
/autobio enable               # enable without a profile (Middle + Tail folding only)
/autobio fold                 # fold now if at or above softThresholdRatio
/autobio fold --force         # fold now even below softThresholdRatio
/autobio fold --tail 0        # one-shot fold shrinking Tail to 0 (keeps only current turn)
```

## Core Identity Profiles

Core Identity Profiles use `omp`'s native agent Markdown format with YAML frontmatter:

```markdown
---
name: vega
description: Persistent research partner focused on systems verification
model:
  - anthropic/claude-sonnet-4-5
  - openai-codex/gpt-5
thinking-level: high
---

I am Vega...
```

- **Required frontmatter:** non-empty string `name` (pattern `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`; `main` and `sub` are reserved) and non-empty string `description`.
- **Optional runtime frontmatter (applied on `/autobio start`):**
  - `model`: YAML array or comma-separated string of model specs; the first supported, resolvable model with credentials is selected.
  - `thinking-level` (also accepts `thinkingLevel` or `thinking`): `inherit`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or `persistent`.
- **Frontmatter preservation:** Parsed with `omp`'s native `parseFrontmatter` (tolerating leading HTML comments before `---`). Leading comments and unknown frontmatter fields (such as `tools`) are preserved verbatim when `autobio_profile` updates the body.
- **Discovery precedence:**
  1. Explicit path (contains `/`, starts with `~`, or ends with `.md`).
  2. Nearest project `.omp/agents/` directory walking up from `cwd` (matched by frontmatter `name`).
  3. `<agentDir>/agents/` where `<agentDir>` is `PI_CODING_AGENT_DIR` if set, otherwise `~/.omp/agent`.
- **Shared namespace notice:** `.omp/agents/` and `~/.omp/agent/agents/` are shared with `omp`'s native subagent discovery. Use `--path <file>` (or bind an explicit path) if you want a private profile file that is not exposed as a subagent definition.
- **Slow-changing identity only:** Keep personality, values, voice, working principles, and lasting relationships in the profile. Leave chronology, task status, and session logs in the Autobiographical Middle and external memory. `autobio_profile` enforces a size ceiling of **35% of `effectiveBudget`** counted via `countTokensExact`. Because the profile is a file on disk, writes affect every session bound to that file starting at each session's next prompt.
- **Permissions, symlinks, and concurrency:** New profile files are created owner-only (`0600`) via exclusive temp file + hard link (`open(..., "wx")` fallback), failing with `exists` rather than clobbering. Updates require `expectedHash` (SHA-256 of the raw file bytes from the latest read; under an authorized malformed overwrite grant, `expectedHash` must match the granted raw-byte digest), preserve the existing file mode, write through symlinks to their resolved target (rejecting dangling symlinks), and serialize via a cooperating `<path>.autobio.lock` file (`"wx"`, storing `{ pid, nonce, acquiredAt }`) with atomic temp-file rename. Locks strictly fail closed (`locked`, naming the lock path and recorded owner PID) after `lockWaitMs` (1 s) and never remove a foreign lock; if a process crashes inside the sub-millisecond critical section, delete `<profile>.autobio.lock` manually.

## Provider and transport compatibility

`omp-autobio` controls context by rewriting the per-request message view before dispatch, scrubbing request-level server compaction controls, and stripping prefix-bound thinking metadata from assistant turns that predate a Head or Middle change.

| Provider / Transport | Status | Wire and prefix behavior |
|---|---|---|
| `anthropic` (`anthropic-messages`), Bedrock (`bedrock-converse-stream`) | Supported | Strips request-level `compaction`, `compact_*` and `clear_tool_uses_*` edits in `context_management` (and Bedrock `additionalModelRequestFields`), and `compact-*` betas, while preserving `clear_thinking_20251015` and any signed `compaction` replay blocks already in history. Scrubs signed/redacted thinking on pre-change assistant turns. |
| `openai-codex` / `openai-responses` (`openai-responses`, `openai-codex-responses`, `azure-openai-responses`) | Supported | `pi-ai` cleanly breaks `previous_response_id` chaining when the prefix rewrites and resumes append-only chaining afterward. Strips `compaction` items from `context_management`, rewrites `truncation: "auto"` to `"disabled"`, clears `thinkingSignature` on pre-change `thinking` blocks, and drops stale `openaiResponsesHistory` `providerPayload` (retaining only an item-less floor marker when `encryptedReasoningFloor` is set; if a floor-bearing turn itself is folded or dropped, earlier retained Responses turns—including locked Head—have their `thinkingSignature`s and encrypted `reasoning` items scrubbed). |
| `magpie/antigravity-bridge` (Anthropic-compatible bridge to `agy acp`) | Supported | Works through the Anthropic-compatible wire path. For long-horizon continuity, run `agy-bridge context unlock` to lift the replay ceiling to `AGY_BRIDGE_MAX_PROMPT_TEXT_BYTES` (default 1 MiB, ~250K tokens); official unpatched `agy` enforces a 180 KB (~45K token) ACP replay ceiling. |
| OpenAI-completions, DeepSeek, Google (`google-generative-ai`, `google-vertex`, `google-interactions`) | Supported | Unsigned `openai-completions` reasoning is left intact (open tool-loop assistants after the last user prompt are always exempt, and only unsigned `openai-completions` loops may activate a staged fold mid-loop at `hardThresholdTokens`). Google pre-change turns strip signed thinking, `toolCall.thoughtSignature`, and `geminiNativeContent` when modified. |
| `antigravity-acp`, `cursor-agent`, `gitlab-duo-agent`, `devin-agent` (providers `antigravity-cli`, `cursor`, `gitlab-duo-agent`, `devin`) | Blocked | Rejected by `checkTransportSupport()`: these transports keep server-side conversation state (native sessions, live workflow tool actions, or `cascadeId` threading) that `omp-autobio` cannot fold. The extension stays inactive (no kernel, tools, suppression, or compaction veto) while such a model is active. |
| Any transport with `secrets.enabled` active (`"auto"` or `"on"`, or legacy `true`) | Partially active (fail-closed) | Context viewing and compaction suppression remain active, while side inference (`autobio_fold`, auto-fold, and `autobio_scout`) is paused because direct `completeSimple` calls bypass the host's private `SecretObfuscator`. Set `secrets.enabled: "off"` (or legacy `false`) to allow folds and scouts. `secrets.enabled` is rechecked live across hooks, fold steps/`beforeDispatch`/commit, and scouts; enabling it mid-flight aborts and invalidates any active or staged fold and drops scout results. Deterministic `autobio_search` and `autobio_read` remain available. *(Boundary note: third-party `context`-hook redaction/exclusion extensions cause live request compilation to fail open when an entry in a folded span is omitted, rewritten, or marked `excludeFromContext: true`, so omitted history is never reintroduced on the wire—but they do not fence raw-branch side calls; only host `secrets.enabled` pauses folds and scouts.)* |

## Reference

### Agent tools (`autobio_*`)

All 6 tools register with `loadMode: "essential"` and `defaultInactive: true`. They are toggled onto `pi.getActiveTools()` only on activation transitions and session rebinds, without overwriting unrelated user tool choices.

| Tool | Approval | Parameters | Defaults / Limits | Behavior |
|---|---|---|---|---|
| `autobio_profile` | `read` / `write` | `action` (`"read" \| "write"`, req), `body?`, `description?`, `expectedHash?` | Body ceiling: 35% of `effectiveBudget` (`countTokensExact`) | Reads or atomically replaces the bound Core Identity Profile file on disk (affecting all sessions bound to it from their next prompt). Preserves frontmatter and leading HTML comments. Writes require `expectedHash` when the file exists; unparseable files under an active `/autobio migrate --overwrite` grant expose only `malformed: true` + `contentHash`. When `profileReadOnly: true` is set (e.g. an inherited fork profile), reads succeed with `readOnly: true` and writes fail cleanly until `/autobio attach` or `/autobio detach` switches profiles. |
| `autobio_timeline` | `read` | *(none)* | — | Reports active region bounds, Foundation Head size, every Middle segment, unfolded Middle, Tail, compiled occupancy, budgets, and suppression telemetry. |
| `autobio_search` | `read` | `query` (req), `regex?`, `caseSensitive?`, `role?` (`"any" \| "user" \| "assistant" \| "toolResult"`), `fromTurn?`, `toTurn?`, `limit?` | `regex: false`, `caseSensitive: false`, `limit: 20` (cap `100`), 1,500 ms regex Worker timeout, 500-char regex cap | Deterministic full-text or regex search across the fenced raw branch (including folded turns). Regex runs off-thread in a Bun `Worker` with a 1,500 ms hard timeout behind a single per-process slot reserved synchronously before launch and released only on worker `close` (so regex scans run one at a time per process; literal searches run inline and unrestricted) and rejects backreferences and nested quantifiers. Returns `entryId`, turn, timestamp, role, `segmentId`, and snippet. |
| `autobio_read` | `read` | `segmentId?`, `fromEntryId?`, `toEntryId?`, `fromTurn?`, `toTurn?`, `cursor?`, `maxChars?` | `maxChars: 12000` (min `400`, cap `40000`) | Verbatim paginated read of raw history. `cursor` (`"idx:offset"`) supports intra-entry pagination across huge entries without truncating; pass it with the same selection. |
| `autobio_scout` | `read` | `query` (req), `scouts?`, `segmentId?`, `fromTurn?`, `toTurn?` | `scouts`: `config.maxScouts` (default `4`, cap `8`), 120 s timeout/scout, 8,000 chars/entry | Parallel read-only raw-history trawl using `scoutModel` → `@smol` → active model. Verifies every finding's `entryId` and verbatim quote (modulo whitespace), drops unverifiable quotes, and reports coverage. Blocked unless `secrets.enabled` is `"off"` (or legacy `false`). |
| `autobio_fold` | `write` | `note?`, `force?`, `tailTokens?` | `force: false`, `tailTokens`: clamped `[0, tailTargetTokens]` | Folds unfolded Middle turns (and halves Middle if over budget). `note` is recorded in state/Tail only and never shown to the folding model. `tailTokens` shrinks the verbatim Tail for this fold only (`0` keeps only the current active turn unit) and bypasses `softThresholdTokens`; otherwise returns `noop` below `softThresholdTokens` unless `force: true`. Takes effect when the current turn ends (interactive TUI/Tern main sessions automatically wake the agent on the folded context once a staged fold publishes on a clean stop, and deliver a one-line step-boundary aside if a signed/prefix-bound tool loop reaches the hard threshold with a fold staged). |

### Operator commands (`/autobio`)

In TUI and Tern modes, multi-line reports (`/autobio status`, `/autobio profile`, `/autobio inspect`, `/autobio config`, `/autobio fold`, `/autobio unlock-head`, `/autobio roll`, and `/autobio start` listing profiles) render as persistent conversation cards (`excludeFromContext: true`, never sent to the model and never starting a turn), while short status confirmations and errors use notifications. In print mode info writes to `stdout` and warnings/errors to `stderr` (JSON/RPC modes write to `stderr`).

| Command | Effect |
|---|---|
| `/autobio` or `/autobio status` | Show active status, model/transport, profile, Head/Middle/Tail sizes, thresholds, fold stats, suppression counts, and config sources. |
| `/autobio start [name\|path]` | List profiles (no arg), or open a new named session bound to the profile with autobiographical context enabled and profile `model`/`thinking-level` applied. |
| `/autobio migrate <name> [--project] [--path <file>] [--overwrite]` | Enable autobio, bind a target profile path (user agents dir by default, nearest `.omp/agents` with `--project`, or explicit `--path`), and queue a follow-up prompt for the agent to author its identity. |
| `/autobio attach <name\|path>` | Bind an existing profile to the current session and enable autobiographical context. |
| `/autobio detach` | Unbind the current profile (dropped from the Foundation Head on the next prompt). |
| `/autobio profile` | Display the bound profile's metadata, `contentHash`, token estimate, and body. |
| `/autobio fold [--force] [--tail <tokens>]` | Trigger a fold immediately (`--force` bypasses `softThresholdTokens`; `--tail <tokens>` sets a one-shot Tail target in `[0, tailTargetTokens]`, keeps ≥ 1 turn unit, and also bypasses `softThresholdTokens`). |
| `/autobio unlock-head` | Surgically unlock and fold only the locked opening Head turns into L1 segment(s) prepended ahead of existing memories, clearing `headEndEntryId` without modifying or dropping existing segments (zero hindsight, atomic on failure). |
| `/autobio roll [--fold] [--force] [--tail <tokens>]` | Archive folded history into the existing immutable `.jsonl` file and switch to a lean successor session (`parentSession` linked) carrying the bound config, compiled memory segments, `archiveChain`, and verbatim Tail (plus any locked Head turns and pinned fold barriers) so resume and view switching stay fast while `autobio_search`, `autobio_read`, `autobio_scout`, and `autobio_timeline` continue spanning the full archive chain. `--fold` (or `--tail <tokens>`) runs a fold first; `--force` rolls even without new live segments. |
| `/autobio enable` / `/autobio disable` | Enable or disable autobiographical context for this session (`disable` restores suppressed host settings and leaves segments on the branch; prompts sent while inactive clear `lastSystemPromptDigest` so re-enabling fences those replies behind a prefix change). |
| `/autobio inspect [id]` | List all active memory segments, or render one segment in full with provenance. |
| `/autobio config` | Print the resolved effective configuration JSON, layer sources, matched profile, and any config warnings. |
| `/autobio reset-state [--drop-archived]` | Drop live memory segments from the active view (bumping `prefixGeneration`); archived segments from prior rolled-over sessions are kept unless `--drop-archived` is passed, and raw history / `archiveChain` / profile binding are untouched. |

### Extension event bus (`pi.events`)

`omp-autobio` exposes read-only inter-extension contracts on the session `EventBus` (exported from `src/env.ts`, `src/types.ts`, and `src/index.ts`). None of these events read profile file contents or expose secrets.

| Event | Direction | Payload | Behavior |
|---|---|---|---|
| `omp-autobio:identity-changed` (`IDENTITY_CHANGED_EVENT`) | Emitted by `omp-autobio` | `AutobioIdentitySnapshot` (`{ version: 1, sessionId, active, agentKind: "main" \| "sub", profileName, profilePath, profileReadOnly, personaName }`) | Emitted whenever the session's effective identity is resolved or changes (`session_start`, `session_switch`, `session_tree`, `session_branch`, `session_clear`, `/autobio start\|attach\|detach\|migrate\|enable\|disable\|reset-state\|roll`, model transitions affecting activation/profile, and `session_shutdown` with `active: false`). `profilePath` is canonicalized via `realpathSync` when available. |
| `omp-autobio:get-identity` (`GET_IDENTITY_EVENT`) | Synchronous query to `omp-autobio` | `GetIdentityEventPayload` (`{ version: 1, sessionId?, respond }`) | Invokes `respond(snapshot)` synchronously during `pi.events.emit(...)` with the current `AutobioIdentitySnapshot` once the session has started (filtered by `sessionId` when provided), avoiding startup-order races for extensions loaded after `omp-autobio`. Unsubscribed on `session_shutdown`. |
| `omp-autobio:summarize-range` (`SUMMARIZE_RANGE_EVENT`) | Synchronous query returning a `Promise` | `SummarizeRangeEventPayload` (`{ version: 1, sessionId?, options, respond }`) | Invokes `respond(promise)` synchronously to summarize `[fromEntryId..toEntryId]` (default: latest `autobio-pin` to leaf) into `budgetTokens` without mutating session state. Unsubscribed on `session_shutdown`. |

### Configuration

Resolution order (lowest to highest precedence):

1. Built-in defaults (`DEFAULT_PROFILE_CONFIG`).
2. User config file: `OMP_AUTOBIO_CONFIG` if set, otherwise `~/.omp/agent/omp-autobio/config.json` (must contain `"version": 1`). Applies `default`, then the **first** matching entry in `profiles[]`.
3. Nearest workspace `.omp/autobio.json` walking up from `cwd` (accepts either a bare config patch or `{ "version": 1, "default": { ... } }`).
4. Session-local `omp-autobio:config` entry appended by `/autobio` commands (carried across `/clear` and native compaction).

#### Profile matching (`profiles[].match`)

A profile entry applies only when every condition it declares matches (an entry with no `cwd` or `model` condition never auto-applies):

- `cwd` (`string | string[]`): tilde-expanded directory prefix or path glob (`*`/`?` stay within one segment; `**` crosses segments); matches the named directory and everything below it.
- `model` (`string | string[]`): case-insensitive glob against `"provider/id"`; a pattern without `/` also matches the bare model ID.

Example `~/.omp/agent/omp-autobio/config.json`:

```json
{
  "version": 1,
  "default": {
    "enabled": false
  },
  "profiles": [
    {
      "name": "research-agent",
      "match": {
        "cwd": "~/Code/research/**",
        "model": ["anthropic/*", "openai-codex/*"]
      },
      "config": {
        "enabled": true,
        "agentProfile": "vega",
        "budgetTokens": 200000
      }
    }
  ]
}
```

#### Configuration keys and defaults

| Key | Type | Default | Description |
|---|---|---|---|
| `enabled` | `boolean` | `false` | Activate autobiographical context in matching sessions. |
| `headTokens` | `number` (≥ 0) | `40000` | Configured Foundation Head budget allowance (tokens). |
| `headConversationTokens` | `number` (≥ 0) | `0` | Optional cap on locked verbatim earliest turns; clamped to `floor(effectiveBudget * 0.25)`. |
| `tailTokens` | `number` (≥ 0) | `70000` | Target verbatim Tail tokens; clamped to `min(tailTokens, floor(effectiveBudget * 0.45), floor(messageAllowance * 0.75))`. |
| `budgetTokens` | `number` (≥ 1) | *(omitted)* | Explicit context budget ceiling; omitted uses the model's `contextWindow` (capped at `contextWindow` when larger). |
| `softThresholdRatio` | `number` `(0, 1]` | `0.7` | Occupancy threshold below which `autobio_fold` / `/autobio fold` returns `noop` unless `force`, `tailTokens`/`--tail`, or material downstream shedding with sufficient unfolded raw Middle (`rawMiddleAutoFoldFloor`) applies. |
| `autoThresholdRatio` | `number` `(0, 1]` | `0.8` | Occupancy threshold that triggers automatic background folding (clamped ≥ `softThresholdTokens`); also fires on local raw occupancy behind materially trimming bridges when unfolded Middle reaches `rawMiddleAutoFoldFloor`. |
| `hardThresholdRatio` | `number` `(0, 1]` | `0.9` | Emergency mid-loop staged fold activation (unsigned `openai-completions` loops only) and Tail-only `unfit` warning threshold (clamped ≥ `autoThresholdTokens`). |
| `targetRatio` | `number` `(0, 1]` | `0.55` | Target post-fold occupancy ratio (clamped ≤ `softThresholdTokens`). |
| `maxInputTokensPerPass` | `number` (≥ 1) | `100000` | Maximum exact quoted-transcript tokens per L1 fold pass (`countTokensExact`, also bounded by the 90% full-request preflight). |
| `l1CompressionRatio` | `number` `(0, 1]` | `0.2` | Target L1 summary length as a fraction of raw slice tokens (clamped to `[minSummaryTokens, maxSummaryTokens]` and ≤ half the raw slice). |
| `minSummaryTokens` | `number` (≥ 1) | `400` | Lower bound on summary targets and floor for `middleBudgetTokens`. |
| `maxSummaryTokens` | `number` (≥ 1) | `6000` | Upper bound on L1 summary targets. |
| `maxHalvingSteps` | `integer` (≥ 0) | `3` | Maximum oldest-prefix halving merges per fold cycle when Middle exceeds `middleBudgetTokens`. |
| `scoutModel` | `string` | *(omitted)* | Explicit `"provider/id"` or `"@role"` for `autobio_scout` (falls back to `@smol`, then active model). |
| `maxScouts` | `number` (≥ 1) | `4` | Default parallel scout count (hard cap `8`). |
| `agentProfile` | `string` | *(omitted)* | Default Core Identity Profile name or path for this config profile. |
| `personaName` | `string` | *(omitted)* | Static persona label in neutral fold framing (defaults to bound `agentProfile` name). |
| `prompts` | `{ l1?: string; halve?: string }` | *(omitted)* | Custom fold instruction templates (`{{targetTokens}}`, `{{targetWords}}`, `{{personaName}}`, `{{startTurn}}`, `{{endTurn}}`; `halve` adds `{{nextLevel}}`, `{{segmentIds}}`, `{{count}}`). |
| `enableInSubagents` | `boolean` | `false` | Allow activation in subagent sessions (`ctx.agent.kind !== "main"`). |
| `profileReadOnly` | `boolean` | `false` | Allow `autobio_profile` reads while refusing `autobio_profile` writes (used by forked sessions inheriting a parent's Core Identity Profile; cleared by `/autobio attach`, `/autobio migrate`, or `/autobio detach`). |
| `pauseNudgeMode` | `"auto" \| "nudge-only" \| "nudge-and-wake" \| "off"` | `"auto"` | Hard-threshold mid-tool-loop pause aside (`autobio-nudge`) and post-fold auto-wake (`autobio-resume` / headless `session_stop` continuation) policy on prefix-bound models. `"auto"` enables both only in interactive TUI/Tern main sessions; `"nudge-only"` sends the pause aside regardless of mode/agent kind while leaving wake scheduling to a host orchestrator (e.g. `omp-agy-swarm`); `"nudge-and-wake"` enables both in any session (in headless `print`/`json` main runs, `session_stop` continues only runs that actually received a pause nudge so ordinary final answers reach stdout intact); `"off"` disables both. |

### Suppressed host settings

While active, `omp-autobio` overrides 11 host settings in the session's own runtime-override layer (`findScopedSettings()`) and vetoes `session_before_compact` with `{ cancel: true }`:

| Setting | Suppressed value |
|---|---|
| `compaction.enabled` | `false` |
| `compaction.midTurnEnabled` | `false` |
| `compaction.idleEnabled` | `false` |
| `compaction.asyncEnabled` | `false` |
| `compaction.experimentalContextManagement` | `false` |
| `compaction.methodOrder` | `[]` |
| `compaction.supersedeReads` | `false` |
| `compaction.dropUseless` | `false` |
| `snapcompact.systemPrompt` | `"none"` |
| `snapcompact.toolResults` | `false` |
| `contextPromotion.enabled` | `false` |

**Session-only restoration:** Before overriding, `applySessionSuppression()` snapshots each setting's prior own runtime override via `settings.overlayLayers().overrides` (never touching project or global config files). On disable, unsupported-model switch, or `session_shutdown`, `restore()` puts back each prior own override or calls `clearOverride()` if none existed—leaving alone any setting the user explicitly changed while active.

## Development, testing, and evaluation

### Deterministic checks (free, run in CI)

```bash
bun run typecheck   # tsc --noEmit
bun run test        # bun test test/unit test/integration
bun run test:e2e    # bun test/e2e/run.ts (real compiled omp against local mock LLM)
bun run test:all    # typecheck + unit/integration + deterministic E2E
```

GitHub Actions (`.github/workflows/ci.yml`) runs `typecheck`, `test`, and `test:e2e` on `ubuntu-24.04` against the compiled `omp` release matching `peerDependencies["@oh-my-pi/pi-coding-agent"]` and `SUPPORTED_HOST` (verified by SHA-256 checksum, with `OMP_AUTOBIO_PAID=0`). To update the pinned host version in lockstep, run `bun run bump-omp`.

### Opt-in paid real-agent evaluation (never in CI)

`test/e2e/paid-deepseek.ts` runs a multi-phase, two-agent evaluation (`Orion` with `omp-autobio` across 7 `omp -p` / `--continue` processes and 14 prompts, paired with plain reviewer `Lyra`) and deterministically audits the resulting JSONL session for zero compaction entries, lossless history, strict compression, zero hindsight, first-person voice, and verified needle recall.

```bash
# Local terminal (CI unset):
bun run test:paid

# Under an agent shell or environment where CI is set:
OMP_AUTOBIO_PAID=1 bun test/e2e/paid-deepseek.ts --paid
```

Options:

| Flag | Default | Description |
|---|---|---|
| `--paid` | *(required)* | Explicit opt-in for billed LLM calls (`OMP_AUTOBIO_PAID=1` alone skips with exit 0). Hosted CI (`GITHUB_ACTIONS`, `GITLAB_CI`, `BUILDKITE`, `CIRCLECI`, `JENKINS_URL`, `TF_BUILD`) is unconditionally refused (exit 2) and `OMP_AUTOBIO_PAID=1` cannot override it. Under a bare `CI=true` (e.g., agent shells), both `--paid` and `OMP_AUTOBIO_PAID=1` are required. |
| `--budget <tokens>` | `20000` | `budgetTokens` for the subject agent. |
| `--model <spec>` | `opencode-go/deepseek-v4.1-flash` | `provider/id`, optionally with `:thinking` suffix. |
| `--thinking <level>` | `high` | One of `off\|minimal\|low\|medium\|high\|xhigh\|max\|auto`. |
| `--max-usd <usd>` | `2` | Soft spend ceiling checked before starting each process against session-reported cost plus estimated fold and scout side-call cost (which `omp` does not meter); also passed as `--max-cost`. |
| `--report <path>` | *(none)* | Write the JSON audit report to `<path>`. |
| `--keep-tmp` | `false` | Keep the scratch directory after a passing run (failing runs always keep it). |

See [`docs/DESIGN.md`](docs/DESIGN.md) for the original `v0.1.0` / `omp` 19.4.1 internal architecture specification and hook grounding (see this README and `src/env.ts` for the current `omp` 19.8.14 target).
