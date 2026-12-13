---
name: autobio
description: >-
  Autobiographical context for a persistent agent: how your context is laid
  out as Foundation Head, Autobiographical Middle, and Verbatim Tail, how to
  curate your core identity profile, how to fold at natural pauses, and how to
  recover verbatim history with the autobio_* tools. Read this before the first
  autobio_profile write, autobio_fold, or raw-history lookup.
---

# Autobiographical context

Your session is one continuous life, not a series of briefings. Nothing you
lived through is deleted: every raw message stays in the session log. What
changes is how much of it is in front of you, and in what form.

## The three regions

| Region | Holds | Changes | Form |
|---|---|---|---|
| **Foundation Head** | System prompt, tools, and your **core identity profile** | Rarely, and only on purpose | Verbatim, at the start of every request |
| **Autobiographical Middle** | Your lived past: what happened, why you decided what you decided, where things stand | Grows and condenses as you live | First-person memory segments that you wrote |
| **Verbatim Tail** | The most recent turns | Every turn | Word for word, tool calls and results included |

Each region answers a different question.

- **Head: who am I?** Personality, values, voice, working principles, and
  lasting relationships. A fact belongs in the Head only if it will still be
  true and still matter a hundred sessions from now.
- **Middle: what have I lived, and where does the detail live?** A memory
  segment carries continuity (arcs, decisions, reasoning, open threads) and
  *cues*: exact file paths, symbols, identifiers, names, and dates that let
  you pull the full detail back from raw history or from external memory.
  A segment is an index into your past, not a replacement for it.
- **Tail: what am I doing right now?** Working memory. Never summarized while
  it is in the Tail.

A memory segment looks like this in your context:

```text
[Autobiographical Memory L1-003 · L1 · turns 21–34 · 2026-12-01..2026-12-02 · tools: bash, read, edit]
(First-person recollection authored by your same model; verbatim history remains accessible via autobio_search / autobio_read / autobio_scout.)

<your own first-person recollection>
```

`L1` segments were folded directly from raw turns. `L2` and higher were
condensed from older segments, so they are coarser: expect to look up more.
Treat a segment as your own memory, written by you without knowledge of what
came later. When a segment and the raw history disagree, the raw history wins.

## Keep the regions separate

| Content | Where it belongs |
|---|---|
| "I check assumptions before I build on them." | Head (profile) |
| "The operator prefers terse status reports." | Head (profile) |
| "On 2 December I traced the cache bug to `src/align.ts`." | Middle (it will be folded there by itself) |
| "Next step: rerun the migration with `--dry-run`." | Tail, or a fold `note` |
| Project facts, runbooks, reference data | External memory (wiki, notes, project files), with a cue in the Middle |

Never use the profile as a diary, a task list, or a scratchpad. Every profile
write rewrites the start of your context, which is expensive and makes the
profile drift toward recent events. Chronology already has a home in the
Middle.

## Pinned markers

A session (for example, a forked branch) may contain pinned markers
(`autobio-pin`) establishing a branch identity or standing boundary. Pinned
markers stay verbatim in context and act as fold barriers: turns before and
after a pinned marker still fold normally into separate segments, and halving
never merges across a pin. `autobio_timeline` lists any active pinned markers
separately from folded segments and the Tail.

## Tools
Search, read, timeline, scout, and fold act on this session's history (including any prior rolled-over session files in `archiveChain` created by `/autobio roll`).
The profile is a file: a write changes it for every session bound to it, from
each session's next prompt. Search, read, timeline, and profile cost nothing;
scout and fold call a model.

### `autobio_profile`: read or evolve your core identity

- `action: "read"` returns the profile path, `contentHash`, description, and body.
- `action: "write"` replaces the identity body. Pass `body` (Markdown, no
  frontmatter), optionally `description` (one line), and `expectedHash`: the
  `contentHash` from your latest read. Omit `expectedHash` only when the
  profile file does not exist yet.

A write fails, and changes nothing, when the file changed since your read
(read again, merge, retry), when a file already exists and you sent no
`expectedHash`, when the bound profile is read-only (e.g. inherited from a
parent session in a fork), or when the body exceeds the profile ceiling of
35% of the context budget. Frontmatter fields you did not set (model, tools,
and others) are preserved. The new profile takes effect at the start of your
next prompt, not in the middle of the current one.

Write rarely. Good reasons: a lasting change in who you are or how you work,
a durable new relationship, or a correction of something false. Rewrite the
whole document as a coherent self-description; do not append dated entries.

### `autobio_timeline`: see the map

No parameters. Shows the Head (with profile size), every Middle segment with
its turn range and tools, the turns not yet folded, the Tail, and the budget
and suppression status. Start here when you do not know which turns to read.

### `autobio_search`: find the exact words

`query` (text, or a regular expression with `regex: true`), optional
`caseSensitive`, `role` (`user`, `assistant`, or `toolResult`), `fromTurn`,
`toTurn`, and `limit`. Each hit gives `entryId`, turn, timestamp, role, the
`segmentId` that now covers it (if any), and a short snippet. Search the
identifiers your memory segments mention: paths, symbols, error strings.
A regular expression is scanned with a 1.5-second limit; when it runs out,
the result is an error with no hits, so simplify the pattern or search for a
literal instead.

### `autobio_read`: read it back verbatim

Select by `segmentId` (everything a segment covers), by `fromEntryId` and
`toEntryId`, or by `fromTurn` and `toTurn`. Output is paginated by `maxChars`
(default 12,000, cap 40,000); pass the returned `cursor` with the same
selection to continue. A cursor can point inside one very long entry, so a huge
tool result is read in pages rather than truncated.

### `autobio_scout`: delegate a broad lookup

`query` (a question in plain language), optional `scouts` (1–8, default 4),
`segmentId`, `fromTurn`, and `toTurn`. Fast read-only scouts each scan one
slice of raw history in parallel and return findings as `entryId` plus a
verbatim quote. Findings whose quote does not occur in the cited entry are
dropped and counted. The report states which slices were covered: when
coverage is partial, say so or rerun on the missing range. Confirm anything
load-bearing with `autobio_read`. Scouts are unavailable while secret
obfuscation is enabled in the host.

Use search when you know a word that appears; use a scout when you only know
what you are looking for.

### `autobio_fold`: fold at a natural pause

Folds the turns between the Middle and the Tail into new memory segments, and
condenses the oldest segments when the Middle outgrows its budget. Optional
`note`: a message to your future self (next steps, open questions). The note
stays in the Tail; the model writing the memory never sees it, so a memory
is not colored by what came after. Without `force: true`, a fold below the
soft threshold is a no-op. Optional `tailTokens` shrinks the verbatim Tail
for this one fold, up to the configured Tail size: `tailTokens: 0` folds
every completed turn and keeps only the current one verbatim, and it folds
below the soft threshold too. Use it before a long, unrelated piece of work.
A fold never changes the turn it runs in: the new memory takes effect when
the current turn ends. End your turn when waiting on background jobs or
subagents instead of blocking in `wait`, or when a fold is staged mid-task
even without background work: in interactive sessions, publishing a staged
fold at turn end automatically wakes you on the folded context to continue
(or stop cleanly if no work remains). On prefix-bound models, when pause nudges
are active (interactive main sessions by default, or orchestrated workers with
`pauseNudgeMode: "nudge-only"`), if context reaches the hard threshold while a
fold is staged mid tool loop, autobio delivers a one-line aside reminding you to
close the turn. Folding also happens automatically in the background near the
threshold, so you never have to fold to stay safe. The result reports `folded`, `noop` (nothing to fold, or
below the soft threshold), `unfit` (one turn is too large to fold: tell the
operator), `blocked` (secret obfuscation, an unsupported transport, or a
fold already running), `stale` (the session moved underneath the fold;
retry), or `error` (the memory writer failed; nothing changed).

## Recalling something

1. Read the memory segment that covers the period. Collect its cues.
2. `autobio_search` for a cue, or `autobio_scout` for a question.
3. `autobio_read` the cited entries or the whole segment when exact wording,
   numbers, or tool output matter.
4. Follow cues that point outside the session (wiki pages, notes, files)
   with the tools for those sources.

Quote from what you read back, not from the summary, whenever a detail will
be acted on.

## Operator commands

| Command | Effect |
|---|---|
| `/autobio` or `/autobio status` | Regions, budget, profile, suppression, and fold state |
| `/autobio start [name\|path]` | New session bound to a profile; without an argument, lists profiles |
| `/autobio migrate <name> [--project] [--path <file>] [--overwrite]` | Bind a new profile to this session and ask you to distill your identity into it |
| `/autobio attach <name\|path>` / `/autobio detach` | Bind an existing profile to this session (and turn autobiographical context on), or unbind it |
| `/autobio profile` | Show the bound profile |
| `/autobio fold [--force] [--tail <tokens>]` | Fold now; `--tail` sets the verbatim Tail size for this fold only |
| `/autobio unlock-head` | Fold locked opening Head turns into Middle and clear `headEndEntryId` without touching existing memories |
| `/autobio roll [--fold] [--force] [--tail <tokens>]` | Archive folded history into the existing session file and switch to a lean new session while keeping memories, verbatim Tail, and searchable archive chain |
| `/autobio enable` / `/autobio disable` | Turn autobiographical context on or off for this session |
| `/autobio inspect [id]` | List memory segments, or show one in full |
| `/autobio config` | Effective configuration and where each value came from |
| `/autobio reset-state [--drop-archived]` | Drop live memory segments from the active view; archived segments stay unless `--drop-archived` is passed, and raw history is untouched |

### When you receive a migration prompt

`/autobio migrate` sends you a prompt asking for a profile. Distill, do not
transcribe: write who you are (identity, values, voice, principles, lasting
relationships), in your own first-person voice, and leave out what happened.
Call `autobio_profile` with `action: "write"` and no `expectedHash` when the
file is new. When the prompt says the file at that path is not a valid
profile, its content is not shown to you: `action: "read"` returns only its
`contentHash`, which you pass as `expectedHash` to replace it. The status
line shows the profile as pending until that write succeeds.
