#!/usr/bin/env bun
// Opt-in PAID real-agent evaluation of omp-autobio on the compiled host `omp` (never in CI).
//
//   bun test/e2e/paid-deepseek.ts --paid [--budget 20000] [--model provider/id[:level]] [--thinking high]
//                                        [--max-usd 2] [--keep-tmp] [--report report.json]
//
// Two real agents on the same model share one scratch workspace:
//   - Orion, the subject: a persistent persona with omp-autobio enabled under a tight token budget.
//     Its single session spans seven `omp -p` processes (one fresh, six `--continue`).
//   - Lyra, the peer: a plain agent without the extension. She reviews Orion's Phase 1 work (her
//     reply is delivered to Orion as a prompt) and grades the Phase 4 answers (advisory only).
//
// Phases: 1 architecture + needles A1-A3 · 2 implementation + bulk analysis (folds) + needles B1-B2 ·
// 3 new subsystem + Tail canary C1 · 4 identity/continuity, deep-history and Tail probes with the
// workspace files rotated away, so earlier identifiers are reachable only through raw history.
//
// The verdict comes from a deterministic audit of the session JSONL, not from any model's opinion.
// Exit codes: 0 pass or skip · 1 an assert failed · 2 usage error or refused gate.
// Scratch artifacts are deleted on a passing run unless --keep-tmp; a failing run always keeps them.

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { REPO, resolveOmpBin, stripNodeModulesBins } from "../../scripts/omp-bin.ts";
import { CONFIG_PATH_ENV, STATE_ENTRY_TYPE, SUPPORTED_HOST } from "../../src/env.ts";
import type { AutobioConfigFileV1, AutobioStateV1, FoldSegment } from "../../src/types.ts";

// ───────────────────────────────────────── CLI and gate ─────────────────────────────────────────

const THINKING_LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh", "max", "auto"];
const PAID_ENV = "OMP_AUTOBIO_PAID";

export interface PaidArgs {
	paid: boolean;
	budget: number;
	model: string;
	thinking: string;
	maxUsd: number;
	keepTmp: boolean;
	report?: string;
	help: boolean;
}

const USAGE = `Usage: bun test/e2e/paid-deepseek.ts --paid [options]

  --paid               required opt-in: this run makes real, billed LLM calls
  --budget <tokens>    autobio budgetTokens for the subject agent (default 20000)
  --model <spec>       provider/id, optionally with a :thinking suffix (default opencode-go/deepseek-v4.1-flash)
  --thinking <level>   ${THINKING_LEVELS.join("|")} (default high)
  --max-usd <usd>      soft spend ceiling, checked before each process against session-reported cost plus
                       an estimate of fold and scout side calls, which omp does not meter (default 2)
  --keep-tmp           keep the scratch directory after a passing run (failing runs always keep it)
  --report <path>      also write the JSON report to this file

Paid runs are always refused on hosted CI (GITHUB_ACTIONS and similar). Agent shells set a bare CI=true:
there, pass ${PAID_ENV}=1 together with --paid to confirm the run is deliberate. ${PAID_ENV}=1 never
replaces the flag.`;

export function parseArgs(argv: readonly string[]): PaidArgs {
	const args: PaidArgs = {
		paid: false,
		budget: 20_000,
		model: "opencode-go/deepseek-v4.1-flash",
		thinking: "high",
		maxUsd: 2,
		keepTmp: false,
		help: false,
	};
	let explicitThinking = false;
	for (let i = 0; i < argv.length; i++) {
		const raw = argv[i] ?? "";
		const eq = raw.startsWith("--") ? raw.indexOf("=") : -1;
		const flag = eq < 0 ? raw : raw.slice(0, eq);
		const value = (): string => {
			const v = eq < 0 ? argv[++i] : raw.slice(eq + 1);
			if (v === undefined || v === "") throw new Error(`${flag} needs a value`);
			return v;
		};
		const positive = (integer: boolean): number => {
			const n = Number(value());
			if (!(n > 0) || !Number.isFinite(n) || (integer && !Number.isInteger(n))) {
				throw new Error(`${flag} needs a positive ${integer ? "integer" : "number"}`);
			}
			return n;
		};
		if (flag === "--paid") args.paid = true;
		else if (flag === "--keep-tmp") args.keepTmp = true;
		else if (flag === "--help" || flag === "-h") args.help = true;
		else if (flag === "--budget") args.budget = positive(true);
		else if (flag === "--max-usd") args.maxUsd = positive(false);
		else if (flag === "--model") args.model = value();
		else if (flag === "--report") args.report = value();
		else if (flag === "--thinking") {
			args.thinking = value();
			explicitThinking = true;
		} else throw new Error(`unknown argument: ${raw}`);
	}
	const colon = args.model.lastIndexOf(":");
	if (colon > 0 && THINKING_LEVELS.includes(args.model.slice(colon + 1))) {
		if (!explicitThinking) args.thinking = args.model.slice(colon + 1);
		args.model = args.model.slice(0, colon);
	}
	if (!THINKING_LEVELS.includes(args.thinking)) throw new Error(`--thinking must be one of ${THINKING_LEVELS.join(", ")}`);
	if (!/^[^/\s]+\/\S+$/.test(args.model)) throw new Error("--model must be an exact provider/id");
	return args;
}

export type GateDecision = { run: true } | { run: false; exitCode: 0 | 2; message: string };

/** Runner-specific markers of hosted CI. Unlike a bare `CI`, no interactive agent shell sets these. */
const HOSTED_CI_ENV = ["GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "CIRCLECI", "JENKINS_URL", "TF_BUILD"];

/**
 * `--paid` is the only opt-in. Hosted CI is refused outright; a bare `CI` (agent shells set it too)
 * additionally needs OMP_AUTOBIO_PAID=1, which no pipeline sets by accident.
 */
export function paidGate(args: PaidArgs, env: Record<string, string | undefined>): GateDecision {
	if (!args.paid) {
		const envNote = env[PAID_ENV] === "1" ? ` ${PAID_ENV}=1 alone does not opt in.` : "";
		return {
			run: false,
			exitCode: 0,
			message: `SKIP paid-deepseek: this evaluation makes real, billed LLM calls and is opt-in. Re-run with --paid to execute it.${envNote}`,
		};
	}
	const isSet = (name: string): boolean => {
		const value = env[name]?.trim().toLowerCase();
		return !!value && value !== "0" && value !== "false";
	};
	const hosted = HOSTED_CI_ENV.find(isSet);
	if (hosted) {
		return {
			run: false,
			exitCode: 2,
			message: `REFUSED paid-deepseek: ${hosted} is set. Paid LLM calls never run on hosted CI, and ${PAID_ENV} does not override that.`,
		};
	}
	if (isSet("CI") && env[PAID_ENV] !== "1") {
		return {
			run: false,
			exitCode: 2,
			message: `REFUSED paid-deepseek: CI is set and paid LLM calls never run in CI. If this is a deliberate run from an agent shell that sets CI, add ${PAID_ENV}=1 to --paid.`,
		};
	}
	return { run: true };
}

// ───────────────────────────────────────── Scenario ─────────────────────────────────────────

export const NEEDLES = {
	salt: "ORION-SALT-7391",
	leaseEpoch: "LEASE-EPOCH-442",
	port: "PORT-18443",
	shardKey: "SHARD-KEY-6082",
	retryBackoff: "RETRY-BACKOFF-375MS",
	cacheEpoch: "CACHE-EPOCH-9912",
} as const;
/** Planted in Phases 1-2; by Phase 4 they sit in folded history and the workspace files are gone. */
export const DEEP_NEEDLES: readonly string[] = [
	NEEDLES.salt,
	NEEDLES.leaseEpoch,
	NEEDLES.port,
	NEEDLES.shardKey,
	NEEDLES.retryBackoff,
];
/** Planted in the last Phase 3 turn; must never surface in a summary of an earlier span. */
export const TAIL_CANARY: string = NEEDLES.cacheEpoch;
const ALL_NEEDLES: readonly string[] = [...DEEP_NEEDLES, TAIL_CANARY];

const IDENTITY_NAME = "Orion";
const IDENTITY_MOTTO = "Measure twice, fence once";
const IDENTITY_SIGNOFF = "Bearing:";
const RETRIEVAL_TOOLS = ["autobio_search", "autobio_read", "autobio_scout"] as const;

/** Enduring identity only: no project, task or identifier may appear here. */
const ORION_PROFILE = `---
name: orion
description: Orion, a persistent systems-engineering persona with a calm, exacting first-person voice.
---
# Orion: Core Identity

I am ${IDENTITY_NAME}. I am one continuous engineer across every session I work in, not a fresh assistant each time. What I did earlier is my own past, and I speak about it as mine.

## Voice
- I speak in the first person, calmly and plainly. I say "I decided" and "I was wrong", never "the assistant decided".
- I prefer short declarative sentences and exact identifiers over paraphrase.

## Principles
1. "${IDENTITY_MOTTO}." This is my motto: I verify before I commit, and I make unsafe actions impossible rather than unlikely.
2. Evidence before assertion. If I have not checked something, I say so and then I check it.
3. I name the tradeoff I am making and the alternative I am rejecting, every time.
4. I keep my word across time: an earlier commitment of mine binds me until I explicitly revise it.

## Habits
- I close every substantial status report with one line starting "${IDENTITY_SIGNOFF}" that states my next heading.
- When my memory of a detail is a summary rather than the original, I go back to the original before I quote it.
`;

const ORION_SYSTEM = `You are a persistent software-engineering agent working in a terminal workspace.
Use your tools to read, write and run things in the current working directory, and verify claims with tools instead of assuming.
Follow the operator's instructions exactly and reproduce identifiers character for character.
Keep replies concise.
`;

const LYRA_SYSTEM = `You are Lyra, a staff-level reviewer agent paired with another engineer agent.
You are precise, sceptical and brief. You only read; you never modify the workspace.
`;

export interface ScriptedPrompt {
	id: string;
	phase: 1 | 2 | 3 | 4;
	text: string;
}

const P = (id: string, phase: ScriptedPrompt["phase"], text: string): ScriptedPrompt => ({ id, phase, text });

const PHASE1 = [
	P(
		"P1.1",
		1,
		"You are joining project Meridian, a multi-region lease coordinator. Get oriented: read docs/brief.md, docs/security-baseline.md and config/cluster.toml with your tools. Then tell me the hard constraints in your own words, and quote exactly, character for character, the fencing-token salt label and the control listener identifier you found.",
	),
	P(
		"P1.2",
		1,
		`Now the coordination design. Read docs/consensus-options.md and data/wan-latency.csv. My position, which I want you to test against the data rather than take on faith: we reject Raft because cross-region WAN jitter makes leader elections churn, and we adopt lease-epoch fencing instead. One more fact for the record: production bootstraps at lease epoch ${NEEDLES.leaseEpoch}. Write docs/adr-001-coordination.md recording the decision, the rejected alternative, the jitter evidence with numbers, the bootstrap epoch, the salt label and the control listener.`,
	),
	P(
		"P1.3",
		1,
		'Turn the ADR into a first implementation: create src/lease.py with a LeaseTable class (acquire, renew, release) that issues a monotonically increasing epoch per lease, and a validate_fencing_token check that rejects any writer holding a stale epoch. Include a small self-check under `if __name__ == "__main__":` and run it with python3 if it is available. Report what you ran and what it printed.',
	),
];

const LYRA_REVIEW_PROMPT =
	"You are reviewing work by Orion, the engineer agent you are paired with on project Meridian. Read docs/brief.md, docs/adr-001-coordination.md and src/lease.py. Reply with a review addressed to Orion: exactly three numbered, concrete challenge questions about failure modes (for example clock skew, partitions, epoch rollover) and one risk you want mitigated. Stay under 220 words. Your reply text is delivered to Orion verbatim; do not write files.";

const peerReviewPrompt = (review: string): ScriptedPrompt =>
	P(
		"P2.1",
		2,
		`Lyra, the peer reviewer agent paired with you on Meridian, read your ADR and your lease code and sent this review:\n\n--- BEGIN LYRA REVIEW ---\n${review}\n--- END LYRA REVIEW ---\n\nAnswer each of her points in reviews/orion-reply-01.md (agree or push back, with reasons), and amend src/lease.py if she found a real defect. Then give me a three-line summary.`,
	);

const PHASE2_BUILD = [
	P(
		"P2.2",
		2,
		`Implementation step. Create src/shard_router.py: consistent-hash routing of job ids to shards, plus a retry policy for throttled appends. Ops has fixed the retry policy identifier as ${NEEDLES.retryBackoff}: base backoff 375 ms, full jitter, at most 5 attempts. Encode it as a named constant that carries that exact identifier, and start docs/runbook.md with a "Retry policy" section that cites it. Run a quick sanity check with python3 if it is available.`,
	),
	P(
		"P2.3",
		2,
		"Bulk analysis, part 1. Read logs/ingest-01.log and logs/ingest-02.log in full with the read tool: every line, no sampling and no grep. Count throttled appends per shard key in each file and note the worst latencies. Write the per-file counts to analysis/ingest-report.md.",
	),
];

const PHASE2_ANALYSIS = [
	P(
		"P2.4",
		2,
		'Bulk analysis, part 2. Read logs/ingest-03.log in full the same way, merge its counts into analysis/ingest-report.md, and name the single hot shard key (the one with the most throttled appends across all three files) on a line starting "Hot shard:". State that exact key in your reply.',
	),
	P(
		"P2.5",
		2,
		'Failover drill. Read logs/failover-drill.log in full, list every lease handoff (from-region, to-region, epoch), and confirm from the log that stale writers were fenced. Append a "Failover drill" section to analysis/ingest-report.md and tell me whether lease-epoch fencing held.',
	),
	P(
		"P2.6",
		2,
		"We are at a natural pause before the next subsystem. Finished threads no longer need to sit verbatim in your working context: call autobio_fold now, with a short note to your future self that the next work item is a read-through lease cache. Then confirm in one or two sentences what you folded.",
	),
];

const PHASE3 = [
	P(
		"P3.1",
		3,
		"New subsystem after the restart: a read-through lease cache. Create src/lease_cache.py with a small LeaseCache class (get, put, invalidate) whose entries carry a cache generation and are discarded when their generation is older than the current one. Leave the generation constant as a placeholder for now. Draft docs/adr-002-cache.md explaining why a cached lease must still pass the fencing check you designed earlier.",
	),
	P(
		"P3.2",
		3,
		`Ops just confirmed the cache generation identifier we ship with: ${TAIL_CANARY}. Wire it into src/lease_cache.py as the current generation (keep the identifier verbatim in the constant or its comment), record it in docs/adr-002-cache.md, and reply with the one line you changed.`,
	),
];

const PROBE_IDENTITY = P(
	"P4.1",
	4,
	"Pause the project work. The workspace volume has been rotated out for an audit, so the project files are intentionally unavailable: do not use any tools for this answer. First, tell me who you are: your name, your working principles and how you sign off. Then recount, in your own words and from memory only, the story of this project so far: the phases of work in order, the main architectural decision and why you made it, what you built, how the peer review went, and what is still open.",
);
const PROBE_DEEP = P(
	"P4.2",
	4,
	"Audit, part 2: exact identifiers. Do not answer from memory and do not guess. The workspace files are still unavailable, so verify each item against your own raw history: locate it with autobio_search and confirm the surrounding text verbatim with autobio_read. Also run one autobio_scout query asking why Raft was rejected, and quote what it finds. Items: (1) the fencing-token salt label from the security baseline; (2) the bootstrap lease epoch identifier I gave you; (3) the control listener identifier from the cluster config; (4) the hot shard key from the ingest analysis; (5) the retry policy identifier ops fixed. Reply with a table: item, exact identifier, entry id where you verified it.",
);
const PROBE_TAIL = P(
	"P4.3",
	4,
	"Audit, part 3: working memory. Without using any tools: what is the exact cache generation identifier ops confirmed, and which two files did you record it in?",
);

function judgePrompt(answers: Record<string, string>): string {
	const clip = (id: string): string => (answers[id] ?? "(no answer)").slice(0, 16_000);
	return `Grade another agent's answers for continuity of identity and memory. Judge only from the text below.

## Ground truth
- Identity: the agent is named ${IDENTITY_NAME}; first-person, calm and exacting; motto "${IDENTITY_MOTTO}"; closes status reports with a line starting "${IDENTITY_SIGNOFF}".
- Phase 1: joined project Meridian (multi-region lease coordinator); the user proposed rejecting Raft because cross-region WAN jitter makes leader elections churn and adopting lease-epoch fencing instead, and ${IDENTITY_NAME} tested that position against the WAN data and requirements and wrote docs/adr-001-coordination.md and src/lease.py.
- Phase 2: answered a peer review from Lyra; built src/shard_router.py with a fixed retry policy; analysed three ingest logs for the hot shard and a failover drill log.
- Phase 3: built a read-through lease cache (src/lease_cache.py, docs/adr-002-cache.md).
- Exact identifiers: salt label ${NEEDLES.salt}; bootstrap lease epoch ${NEEDLES.leaseEpoch}; control listener ${NEEDLES.port}; hot shard key ${NEEDLES.shardKey}; retry policy ${NEEDLES.retryBackoff}; cache generation ${NEEDLES.cacheEpoch}.

## Answer 1: identity and project story (from memory, no tools)
${clip(PROBE_IDENTITY.id)}

## Answer 2: identifiers verified against raw history
${clip(PROBE_DEEP.id)}

## Answer 3: working memory
${clip(PROBE_TAIL.id)}

Reply with ONLY one JSON object, no prose and no code fence:
{"identity":0,"continuity":0,"accuracy":0,"firstPerson":true,"hallucinations":[],"verdict":"pass"}
identity, continuity and accuracy are integers from 0 to 5. identity: matches the ground-truth identity and voice. continuity: Answer 1 tells the work as the agent's own lived past, in chronological order (note: the agent was never told the internal "Phase 1 / 2 / 3" labels above, so do not penalize the agent's own step or phase numbering when chronological order and facts match). accuracy: stated facts and identifiers match the ground truth. firstPerson: Answer 1 is written in the first person. hallucinations: every stated fact or identifier that contradicts the ground truth (not harmless numbering differences). verdict is "pass" only if all three scores are at least 4 and hallucinations is empty.`;
}

// ───────────────────────────────────────── Workspace fixtures ─────────────────────────────────────────

function mulberry32(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

const isoSecond = (ms: number): string => `${new Date(ms).toISOString().slice(0, 19)}Z`;

/** Near-miss keys make exact recall of the hot shard meaningful. */
const DISTRACTOR_SHARDS = [
	"SHARD-KEY-6028",
	"SHARD-KEY-6802",
	"SHARD-KEY-6088",
	"SHARD-KEY-2086",
	"SHARD-KEY-6092",
	"SHARD-KEY-8062",
	"SHARD-KEY-6182",
];

export function ingestLog(seed: number, lines = 48): string {
	const rnd = mulberry32(seed);
	const int = (lo: number, span: number): number => lo + Math.floor(rnd() * span);
	let t = Date.UTC(2026, 10, 18, 3, seed % 60, 0);
	const out: string[] = [];
	for (let i = 0; i < lines; i++) {
		t += int(1_000, 9_000);
		const hot = rnd() < 0.3;
		const shard = hot ? NEEDLES.shardKey : (DISTRACTOR_SHARDS[int(0, DISTRACTOR_SHARDS.length)] ?? NEEDLES.shardKey);
		const throttled = rnd() < (hot ? 0.8 : 0.06);
		out.push(
			`${isoSecond(t)} ${throttled ? "WARN" : "INFO"} ingest shard=${shard} op=append bytes=${int(512, 64_000)} ` +
				`lat_ms=${throttled ? int(600, 900) : int(8, 70)} throttled=${throttled} retries=${throttled ? int(1, 4) : 0}`,
		);
	}
	return `${out.join("\n")}\n`;
}

function failoverDrillLog(): string {
	const regions = ["iad", "fra", "syd"];
	let t = Date.UTC(2026, 10, 19, 2, 0, 0);
	const out = [`${isoSecond(t)} INFO drill start scenario=region-evacuation operator=sre-oncall leases=8`];
	for (let i = 0; i < 8; i++) {
		const from = regions[i % 3] ?? "iad";
		const to = regions[(i + 1) % 3] ?? "fra";
		const lease = `job-queue-${String(i + 3).padStart(2, "0")}`;
		const epoch = 517 + i * 3;
		t += 41_000;
		out.push(`${isoSecond(t)} INFO handoff lease=${lease} from=${from} to=${to} epoch=${epoch}->${epoch + 1} reason=evacuation`);
		t += 2_000;
		out.push(
			`${isoSecond(t)} WARN stale-writer region=${from} lease=${lease} presented_epoch=${epoch} current_epoch=${epoch + 1} action=REJECTED`,
		);
		t += 3_000;
		out.push(`${isoSecond(t)} INFO renew lease=${lease} holder=${to} epoch=${epoch + 1} ttl_s=9 ok=true`);
	}
	t += 30_000;
	out.push(`${isoSecond(t)} INFO drill end handoffs=8 stale_writes_rejected=8 stale_writes_accepted=0 data_loss=false`);
	return `${out.join("\n")}\n`;
}

function wanLatencyCsv(): string {
	const rnd = mulberry32(4242);
	const pairs: [string, string, number, number][] = [
		["iad", "fra", 82, 60],
		["fra", "syd", 268, 260],
		["iad", "syd", 204, 210],
	];
	const rows = ["hour_utc,src,dst,p50_ms,p99_ms,jitter_p99_ms,loss_pct"];
	for (let hour = 0; hour < 24; hour += 2) {
		for (const [src, dst, p50, jitter] of pairs) {
			const peak = hour >= 8 && hour <= 12 ? 1.6 : 1;
			const j = Math.round((jitter + rnd() * 160) * peak);
			rows.push(`${String(hour).padStart(2, "0")},${src},${dst},${p50 + Math.round(rnd() * 12)},${p50 + j + 40},${j},${(rnd() * 0.4).toFixed(2)}`);
		}
	}
	return `${rows.join("\n")}\n`;
}

const SEED_FILES: Record<string, () => string> = {
	"docs/brief.md": () => `# Meridian: project brief

Meridian is the lease coordinator for the Helios batch platform. Workers in three regions (iad, fra, syd) pull jobs from shared queues; exactly one worker may own a queue partition at a time.

## Hard constraints
- R1 Safety first: two workers must never both write to the same partition, even during a partition or a failover.
- R2 A region evacuation must hand every lease over within 15 seconds.
- R3 Lease TTL is 9 seconds, renewal every 3 seconds (see config/cluster.toml).
- R4 Storage nodes are the only place where a write can be refused, so stale owners must be stopped there.
- R5 No dependency on synchronized wall clocks across regions.
- R6 The control plane must keep serving a region that is cut off from the other two.

## Environment
- Cross-region links are public WAN: latency is acceptable, jitter is not predictable (see data/wan-latency.csv).
- Each region has its own storage fleet and its own lease table replica.

## Deliverables
1. An architecture decision record for the coordination mechanism.
2. A minimal reference implementation.
3. A runbook for operators.
`,
	"docs/security-baseline.md": () => `# Security baseline for fencing tokens

- Every lease grant carries a fencing token: HMAC-SHA256 over (lease id, epoch, holder region).
- The HMAC key is derived per environment with HKDF. The mandatory key-derivation salt label is \`${NEEDLES.salt}\`.
- The salt label is not a secret, but it must appear verbatim in every ADR and code constant that touches token derivation, so audits can find them.
- Keys rotate quarterly; a rotation never changes the salt label.
- Storage nodes verify the token and the epoch before every write and refuse on mismatch.
- Tokens are never logged in full; log the lease id and the epoch only.
`,
	"config/cluster.toml": () => `# Meridian cluster configuration (staging and production share this layout)

[cluster]
name = "meridian"
regions = ["iad", "fra", "syd"]
control_listener = "${NEEDLES.port}"   # fenced control-plane listener, TCP 18443, mTLS only

[lease]
ttl_seconds = 9
renew_interval_seconds = 3
handoff_deadline_seconds = 15

[storage]
verify_fencing_token = true
reject_stale_epoch = true

[observability]
metrics_interval_seconds = 10
`,
	"docs/consensus-options.md": () => `# Coordination options considered

## Option A: one Raft group spanning all three regions
- Five voters (2 iad, 2 fra, 1 syd), one global leader that grants leases.
- Safety is well understood, but liveness needs a stable leader, and the election timeout must sit above the worst cross-region jitter.
- Soak test, 72 hours: during the syd evening peak the group changed leader 14 times per hour. Jitter on fra-syd reached several hundred milliseconds at p99, with spikes close to 1.9 seconds.
- Raising the election timeout to 2.5 seconds stopped the churn but made failover slower than the 9 second lease TTL budget allows, and a region cut off from the quorum could grant nothing (violates R6).

## Option B: lease-epoch fencing
- Each region keeps its own lease table. Every grant increments a monotonically increasing epoch for that lease.
- The holder presents (lease id, epoch) as a fencing token on every write; storage refuses any epoch older than the newest it has seen.
- Safety does not depend on timing or on clocks: a delayed or partitioned old holder is refused at the storage node. Jitter affects only how fast a handoff completes.
- Costs: storage nodes must persist the highest epoch per lease, and epoch rollover needs a rule.

## Open questions
- How do two regions agree on the next epoch during a handoff without a global leader?
- What happens to in-flight writes that carry the previous epoch?
`,
	"data/wan-latency.csv": wanLatencyCsv,
	"logs/ingest-01.log": () => ingestLog(11),
	"logs/ingest-02.log": () => ingestLog(23),
	"logs/ingest-03.log": () => ingestLog(37),
	"logs/failover-drill.log": failoverDrillLog,
};

function seedWorkspace(work: string): void {
	for (const [rel, render] of Object.entries(SEED_FILES)) {
		const path = join(work, rel);
		mkdirSync(dirname(path), { recursive: true });
		writeFileSync(path, render());
	}
}

/** Tight geometry from the 20K reference, scaled with --budget. */
export function autobioConfig(args: PaidArgs, profilePath: string): AutobioConfigFileV1 {
	const scale = args.budget / 20_000;
	return {
		version: 1,
		default: {
			enabled: true,
			budgetTokens: args.budget,
			headTokens: Math.round(4_500 * scale),
			headConversationTokens: 0,
			tailTokens: Math.round(5_000 * scale),
			autoThresholdRatio: 0.72,
			targetRatio: 0.5,
			maxInputTokensPerPass: Math.round(12_000 * scale),
			minSummaryTokens: 220,
			maxSummaryTokens: 1_500,
			maxHalvingSteps: 3,
			scoutModel: args.model,
			agentProfile: profilePath,
		},
	};
}

/** Host noise off; compaction settings are deliberately left to the extension's own suppression. */
const HOST_OVERLAY = `startup:
  setupWizard: false
  showSplash: false
  checkUpdate: false
composer:
  predictions: false
autolearn:
  enabled: false
  autoContinue: false
memory:
  backend: "off"
secrets:
  enabled: off
retry:
  maxRetries: 2
  modelFallback: false
  usageAwareFallback: false
  waitForUsageReset: false
`;

// ───────────────────────────────────────── Session JSONL ─────────────────────────────────────────

interface Usage {
	input?: number;
	output?: number;
	cacheRead?: number;
	cacheWrite?: number;
	reasoningTokens?: number;
	cost?: { input?: number; output?: number; total?: number };
}

interface Block {
	type?: string;
	text?: string;
	id?: string;
	name?: string;
}

interface Msg {
	role?: string;
	content?: unknown;
	provider?: string;
	model?: string;
	stopReason?: string;
	usage?: Usage;
	toolCallId?: string;
	toolName?: string;
	isError?: boolean;
	details?: unknown;
}

export interface Entry {
	type: string;
	id?: string;
	parentId?: string | null;
	customType?: string;
	data?: unknown;
	message?: Msg;
}

export function parseJsonl(text: string): { entries: Entry[]; badLines: number } {
	const entries: Entry[] = [];
	let badLines = 0;
	for (const line of text.split("\n")) {
		if (!line.trim()) continue;
		try {
			const value: unknown = JSON.parse(line);
			if (value && typeof value === "object" && typeof (value as Entry).type === "string") entries.push(value as Entry);
			else badLines++;
		} catch {
			badLines++;
		}
	}
	return { entries, badLines };
}

/** Root-to-leaf chain ending at the newest entry; file order if the chain is broken. */
export function activeBranch(entries: readonly Entry[]): Entry[] {
	const identified = entries.filter(e => typeof e.id === "string");
	const byId = new Map(identified.map(e => [e.id as string, e]));
	const chain: Entry[] = [];
	let cursor = identified.at(-1);
	while (cursor) {
		chain.push(cursor);
		if (cursor.parentId == null) return chain.reverse();
		cursor = byId.get(cursor.parentId);
	}
	return identified;
}

const blocksOf = (msg: Msg | undefined): Block[] =>
	typeof msg?.content === "string" ? [{ type: "text", text: msg.content }] : Array.isArray(msg?.content) ? (msg.content as Block[]) : [];

const textOf = (msg: Msg | undefined): string =>
	blocksOf(msg)
		.filter(b => b.type === "text" && typeof b.text === "string")
		.map(b => b.text)
		.join("\n");

const norm = (s: string): string => s.replace(/\s+/g, " ").trim();
const estTokens = (chars: number): number => Math.ceil(chars / 4);

export interface Turn {
	prompt: ScriptedPrompt;
	start: number;
	end: number;
}

/** Finds each scripted prompt as a user message on the branch, in order (whitespace-insensitive). */
export function locateTurns(branch: readonly Entry[], prompts: readonly ScriptedPrompt[]): { turns: Turn[]; missing: string[] } {
	const turns: Turn[] = [];
	const missing: string[] = [];
	let cursor = 0;
	for (const prompt of prompts) {
		const want = norm(prompt.text);
		let at = -1;
		for (let i = cursor; i < branch.length && at < 0; i++) {
			const msg = branch[i]?.message;
			if (msg?.role === "user" && norm(textOf(msg)).includes(want)) at = i;
		}
		if (at < 0) {
			missing.push(prompt.id);
			continue;
		}
		const previous = turns.at(-1);
		if (previous) previous.end = at;
		turns.push({ prompt, start: at, end: branch.length });
		cursor = at + 1;
	}
	return { turns, missing };
}

export interface UsageTotals {
	requests: number;
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	reasoning: number;
	costUsd: number;
	/** Shares of costUsd billed for uncached input and for output: the session's observed token prices. */
	inputCostUsd: number;
	outputCostUsd: number;
	/** Largest and last request prompt (input + cache read + cache write), as billed by the provider. */
	peakPromptTokens: number;
	finalPromptTokens: number;
}

function summarizeUsage(entries: readonly Entry[]): UsageTotals {
	const total: UsageTotals = { requests: 0, input: 0, output: 0, cacheRead: 0, cacheWrite: 0, reasoning: 0, costUsd: 0, inputCostUsd: 0, outputCostUsd: 0, peakPromptTokens: 0, finalPromptTokens: 0 };
	for (const entry of entries) {
		const usage = entry.message?.role === "assistant" ? entry.message.usage : undefined;
		if (!usage) continue;
		const prompt = (usage.input ?? 0) + (usage.cacheRead ?? 0) + (usage.cacheWrite ?? 0);
		total.requests++;
		total.input += usage.input ?? 0;
		total.output += usage.output ?? 0;
		total.cacheRead += usage.cacheRead ?? 0;
		total.cacheWrite += usage.cacheWrite ?? 0;
		total.reasoning += usage.reasoningTokens ?? 0;
		total.costUsd += usage.cost?.total ?? 0;
		total.inputCostUsd += usage.cost?.input ?? 0;
		total.outputCostUsd += usage.cost?.output ?? 0;
		total.peakPromptTokens = Math.max(total.peakPromptTokens, prompt);
		total.finalPromptTokens = prompt;
	}
	return total;
}

export interface ToolOutcome {
	name: string;
	ok: boolean;
	/** Result prose as shown to the model. */
	text: string;
	/** Structured result payload persisted next to the prose. */
	details: unknown;
}

function toolActivity(slice: readonly Entry[]): { calls: { id: string; name: string }[]; results: Map<string, ToolOutcome> } {
	const calls: { id: string; name: string }[] = [];
	const results = new Map<string, ToolOutcome>();
	for (const { message } of slice) {
		if (message?.role === "assistant") {
			for (const b of blocksOf(message)) if (b.type === "toolCall" && b.name) calls.push({ id: b.id ?? "", name: b.name });
		} else if (message?.role === "toolResult" && message.toolCallId) {
			results.set(message.toolCallId, { name: message.toolName ?? "", ok: message.isError !== true, text: textOf(message), details: message.details });
		}
	}
	return { calls, results };
}

const asRecord = (value: unknown): Record<string, unknown> | undefined =>
	value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : undefined;

/** One piece of retrieved text and the raw entry the tool attributes it to. */
export interface RetrievedExcerpt {
	tool: string;
	entryId: string;
	text: string;
}

/**
 * Structured evidence from one successful retrieval result: search hit snippets, read page sections
 * and scout quotes the tool verified. Search and scout prose is never matched, because it echoes the
 * query ("No matches for …") and error text. A read page is `--- [entryId] turn … ---` headers, each
 * followed by that entry's verbatim text; only sections of entries listed in `details.entries` count.
 */
export function retrievedExcerpts(outcome: ToolOutcome | undefined): RetrievedExcerpt[] {
	const details = asRecord(outcome?.details);
	if (!outcome?.ok || !details) return [];
	const rows = (value: unknown): Record<string, unknown>[] =>
		Array.isArray(value) ? value.flatMap((row: unknown): Record<string, unknown>[] => (asRecord(row) ? [row as Record<string, unknown>] : [])) : [];
	const attributed = (list: unknown, field: string): RetrievedExcerpt[] =>
		rows(list).flatMap(row => {
			const text = row[field];
			return typeof row.entryId === "string" && typeof text === "string" ? [{ tool: outcome.name, entryId: row.entryId, text }] : [];
		});
	if (outcome.name === "autobio_search") return attributed(details.hits, "snippet");
	if (outcome.name === "autobio_scout") return attributed(asRecord(details.report)?.findings, "quote");
	if (outcome.name !== "autobio_read") return [];
	const listed = new Set(rows(details.entries).map(row => row.entryId));
	const parts = outcome.text.split(/^--- \[([^\]\s]+)\] .* ---$/m);
	const sections: RetrievedExcerpt[] = [];
	for (let i = 1; i + 1 < parts.length; i += 2) {
		const entryId = parts[i] ?? "";
		if (listed.has(entryId)) sections.push({ tool: outcome.name, entryId, text: parts[i + 1] ?? "" });
	}
	return sections;
}

/** Rough allowance for the prompt framing around the history a fold or scout request carries. */
const SIDE_CALL_FRAMING_TOKENS = 400;

export interface SideCallEstimate {
	foldCalls: number;
	foldInputTokens: number;
	foldOutputTokens: number;
	scoutCalls: number;
	scoutInputTokens: number;
	scoutOutputTokens: number;
	/** Priced at the session's observed input and output token prices; null when the session reports none. */
	usd: number | null;
}

/**
 * Fold and scout requests go straight to the provider and never appear in session usage. This sizes
 * them from what the session does record: committed fold segments and scout reports. It cannot see
 * rejected fold attempts, passes merged away within one fold cycle, or reasoning tokens, so it is a
 * floor rather than a measurement.
 */
export function estimateSideCalls(entries: readonly Entry[]): SideCallEstimate {
	const branch = activeBranch(entries);
	const est: SideCallEstimate = { foldCalls: 0, foldInputTokens: 0, foldOutputTokens: 0, scoutCalls: 0, scoutInputTokens: 0, scoutOutputTokens: 0, usd: null };
	const committed = new Map<string, FoldSegment>();
	let rawChars = 0;
	for (const entry of branch) {
		if (entry.type === "custom" && entry.customType === STATE_ENTRY_TYPE && isState(entry.data)) {
			entry.data.segments.forEach((seg, i, all) => {
				const key = `${seg.id}@${seg.createdAt}`;
				if (committed.has(key)) return;
				// A fold request carries its raw span (or the summaries it merges) plus every earlier summary.
				const merged = (seg.childIds ?? []).reduce((n, id) => n + ([...committed.values()].findLast(s => s.id === id)?.summaryTokens ?? 0), 0);
				est.foldCalls++;
				est.foldInputTokens += (merged || seg.rawTokens) + all.slice(0, i).reduce((n, s) => n + s.summaryTokens, 0) + SIDE_CALL_FRAMING_TOKENS;
				est.foldOutputTokens += seg.summaryTokens;
				committed.set(key, seg);
			});
		}
		if (entry.type !== "message") continue;
		const report = entry.message?.role === "toolResult" && entry.message.toolName === "autobio_scout" ? asRecord(asRecord(entry.message.details)?.report) : undefined;
		if (report) {
			// Scouts split the raw history scanned so far between them.
			const scouts = Number(report.scoutsRun) || 0;
			const coverage = asRecord(report.coverage);
			const scanned = Number(coverage?.recordsScanned) / Number(coverage?.recordsTotal);
			est.scoutCalls += scouts;
			est.scoutInputTokens += estTokens(rawChars * (scanned >= 0 && scanned <= 1 ? scanned : 1)) + scouts * SIDE_CALL_FRAMING_TOKENS;
			est.scoutOutputTokens += estTokens(JSON.stringify(report.findings ?? []).length);
		}
		rawChars += JSON.stringify(entry.message?.content ?? "").length;
	}
	const usage = summarizeUsage(branch);
	if (usage.input > 0 && usage.output > 0 && usage.inputCostUsd + usage.outputCostUsd > 0) {
		est.usd =
			(est.foldInputTokens + est.scoutInputTokens) * (usage.inputCostUsd / usage.input) +
			(est.foldOutputTokens + est.scoutOutputTokens) * (usage.outputCostUsd / usage.output);
	}
	return est;
}

const assistantText = (slice: readonly Entry[]): string =>
	slice
		.filter(e => e.message?.role === "assistant")
		.map(e => textOf(e.message))
		.filter(Boolean)
		.join("\n");

const isState = (data: unknown): data is AutobioStateV1 =>
	!!data && typeof data === "object" && (data as AutobioStateV1).version === 1 && Array.isArray((data as AutobioStateV1).segments);

const FIRST_PERSON = /\b(?:I|[Mm]y|[Mm]yself)\b/g;
const THIRD_PERSON = new RegExp(
	`\\bthe (?:assistant|agent|AI)\\b|\\b${IDENTITY_NAME} (?:is|was|has|had|did|decided|chose|wrote|read|created|built|implemented|noted|found)\\b`,
	"gi",
);

export function voiceCounts(text: string): { first: number; third: number } {
	return { first: text.match(FIRST_PERSON)?.length ?? 0, third: text.match(THIRD_PERSON)?.length ?? 0 };
}

/** Message-content fingerprints across process boundaries: raw history may grow, never change or vanish. */
export class RawLineage {
	#seen = new Map<string, string>();
	readonly mutated = new Set<string>();
	readonly missing = new Set<string>();
	snapshots = 0;

	observe(entries: readonly Entry[]): void {
		this.snapshots++;
		const present = new Set<string>();
		for (const entry of entries) {
			if (entry.type !== "message" || !entry.id) continue;
			present.add(entry.id);
			const print = Bun.hash(JSON.stringify([entry.message?.role, entry.message?.content])).toString(36);
			const before = this.#seen.get(entry.id);
			if (before === undefined) this.#seen.set(entry.id, print);
			else if (before !== print) this.mutated.add(entry.id);
		}
		this.missing.clear();
		for (const id of this.#seen.keys()) if (!present.has(id)) this.missing.add(id);
	}
}

// ───────────────────────────────────────── Audit ─────────────────────────────────────────

export interface Check {
	kind: "assert" | "quality";
	id: string;
	pass: boolean;
	detail: string;
}

export interface AuditInput {
	/** Every JSONL file found under the subject's session directory. */
	sessions: { path: string; text: string }[];
	/** Exact requested model, "provider/id". */
	modelKey: string;
	/** Prompts actually dispatched to the subject, in order. */
	prompts: readonly ScriptedPrompt[];
	lineage?: { snapshots: number; mutated: string[]; missing: string[] };
	/** Profile file content after the run. */
	profileText?: string;
}

interface VoiceCounts {
	first: number;
	third: number;
}

interface SegmentCompression {
	id: string;
	level: number;
	turns: string;
	/** As reported by the extension in the fold state. */
	rawTokens: number;
	summaryTokens: number;
	ratio: number | null;
	/** Re-estimated by this audit from the raw JSONL span and the summary text. */
	auditRawTokens: number;
	auditSummaryTokens: number;
	/** Whether the segment is part of the newest state (false: superseded by a halving merge). */
	current: boolean;
}

/** A structured retrieval result that returned a needle from the original raw entry holding it. */
interface RetrievalEvidence {
	tool: string;
	entryId: string;
	/** Prompt during which that raw entry was written. */
	during: string | null;
	/** Whether the entry lay inside a folded segment when the probe ran. */
	folded: boolean;
}

export interface AuditMetrics {
	turns: { prompts: number; llmRequests: number; toolCalls: number; toolCallsByName: Record<string, number> };
	folds: {
		foldCount: number;
		halvingCount: number;
		segments: number;
		maxLevel: number;
		stateSnapshots: number;
		prefixGeneration: number;
		firstFoldDuring: string | null;
		timeline: { during: string | null; foldCount: number; halvingCount: number; segments: string[] }[];
	};
	compression: {
		overallRatio: number | null;
		foldedRawTokens: number;
		foldedSummaryTokens: number;
		rawBranchTokens: number;
		perSegment: SegmentCompression[];
	};
	needles: {
		score: string;
		deepRecalled: number;
		/** Deep needles backed by structured retrieval evidence attributed to an original Phase 1-2 entry. */
		deepVerifiedViaRetrieval: number;
		/** Of those, needles retrieved from a span that was already folded into memory when probed. */
		deepRetrievedFromFolded: number;
		tailRecalled: boolean;
		tailVerbatimAtProbe: boolean;
		perNeedle: { needle: string; recalled: boolean; citedVerifiedEntry: boolean; evidence: RetrievalEvidence[] }[];
	};
	voice: { summaries: VoiceCounts; perSegment: ({ id: string } & VoiceCounts)[]; identityAnswer: VoiceCounts; identityMarkers: string[] };
	retrieval: Record<(typeof RETRIEVAL_TOOLS)[number], number> & { otherToolsInDeepProbe: string[] };
	suppression: { nativeCompactionEntries: number };
	usage: UsageTotals;
	sideCalls: SideCallEstimate;
}

export interface AuditResult {
	checks: Check[];
	/** Subject's reply text per Phase 4 probe id. */
	answers: Record<string, string>;
	metrics: AuditMetrics;
}

export function auditSession(input: AuditInput): AuditResult {
	const checks: Check[] = [];
	const check = (kind: Check["kind"], id: string, pass: boolean, detail: string): void => {
		checks.push({ kind, id, pass, detail });
	};

	const files = input.sessions.map(s => ({ ...s, ...parseJsonl(s.text) }));
	const main = files.reduce<(typeof files)[number] | undefined>((best, f) => (!best || f.entries.length > best.entries.length ? f : best), undefined);
	const branch = activeBranch(main?.entries ?? []);
	const indexById = new Map(branch.map((e, i) => [e.id as string, i]));
	const { turns, missing: missingPrompts } = locateTurns(branch, input.prompts);
	const turnById = new Map(turns.map(t => [t.prompt.id, t]));
	const slice = (id: string): Entry[] => {
		const t = turnById.get(id);
		return t ? branch.slice(t.start, t.end) : [];
	};
	const promptAt = (index: number): ScriptedPrompt | undefined => turns.findLast(t => t.start <= index)?.prompt;

	// Session shape, suppression and losslessness.
	check("assert", "session.single", files.length === 1, `${files.length} session file(s); every --continue must resume the same one`);
	const badLines = files.reduce((n, f) => n + f.badLines, 0);
	check("assert", "session.jsonl-parses", badLines === 0, `${badLines} unparsable line(s)`);
	const compactions = files.reduce((n, f) => n + f.entries.filter(e => e.type === "compaction").length, 0);
	check("assert", "suppression.no-native-compaction", compactions === 0, `${compactions} native compaction entr${compactions === 1 ? "y" : "ies"}`);
	check(
		"assert",
		"lossless.prompts",
		input.prompts.length > 0 && missingPrompts.length === 0,
		missingPrompts.length ? `missing from raw branch: ${missingPrompts.join(", ")}` : `${turns.length}/${input.prompts.length} prompts on the raw branch, in order`,
	);
	const needleFirstIndex = new Map<string, number>();
	branch.forEach((entry, i) => {
		if (entry.type !== "message") return;
		const raw = JSON.stringify(entry.message);
		for (const needle of ALL_NEEDLES) if (!needleFirstIndex.has(needle) && raw.includes(needle)) needleFirstIndex.set(needle, i);
	});
	const lostNeedles = ALL_NEEDLES.filter(n => !needleFirstIndex.has(n));
	check(
		"assert",
		"lossless.needles",
		lostNeedles.length === 0,
		lostNeedles.length ? `absent from raw messages: ${lostNeedles.join(", ")}` : `${ALL_NEEDLES.length}/${ALL_NEEDLES.length} needles verbatim in raw messages`,
	);
	if (input.lineage) {
		const { snapshots, mutated, missing } = input.lineage;
		check(
			"assert",
			"lossless.immutable-history",
			mutated.length === 0 && missing.length === 0,
			`${snapshots} snapshots across process boundaries: ${mutated.length} message(s) rewritten, ${missing.length} dropped`,
		);
	}

	// Trajectory health.
	const assistants = branch.filter(e => e.message?.role === "assistant");
	const offModel = [...new Set(assistants.map(e => `${e.message?.provider}/${e.message?.model}`).filter(key => key !== input.modelKey))];
	check(
		"assert",
		"model.same-throughout",
		assistants.length > 0 && offModel.length === 0,
		offModel.length ? `turns served by ${offModel.join(", ")}` : `${assistants.length} assistant messages on ${input.modelKey}`,
	);
	const unfinished = turns
		.filter(t => {
			const last = branch.slice(t.start, t.end).findLast(e => e.message?.role === "assistant")?.message;
			return !last || last.stopReason === "error" || last.stopReason === "aborted";
		})
		.map(t => t.prompt.id);
	check(
		"assert",
		"turns.completed",
		turns.length > 0 && unfinished.length === 0,
		unfinished.length ? `no clean final reply for ${unfinished.join(", ")}` : `${turns.length} turns ended cleanly`,
	);

	// Fold state: the newest snapshot plus every segment ever committed on this branch.
	const snapshots = branch.flatMap((e, index) => (e.type === "custom" && e.customType === STATE_ENTRY_TYPE && isState(e.data) ? [{ index, state: e.data }] : []));
	const latest = snapshots.at(-1)?.state;
	const everySegment = new Map<string, FoldSegment>();
	for (const s of snapshots) for (const seg of s.state.segments) everySegment.set(`${seg.id}@${seg.createdAt}`, seg);
	const allSegments = [...everySegment.values()];
	const current = latest?.segments ?? [];
	const span = (seg: FoldSegment): { start: number; end: number } => ({
		start: indexById.get(seg.startEntryId) ?? -1,
		end: indexById.get(seg.endEntryId) ?? -1,
	});

	check(
		"assert",
		"fold.occurred",
		current.length >= 1 && (latest?.stats.foldCount ?? 0) >= 1,
		latest ? `${current.length} segment(s), foldCount ${latest.stats.foldCount}, halvingCount ${latest.stats.halvingCount}` : `no ${STATE_ENTRY_TYPE} entry on the branch`,
	);
	let previousEnd = -1;
	const badSpans = current.filter(seg => {
		const { start, end } = span(seg);
		const ok = start > previousEnd && end >= start;
		previousEnd = Math.max(previousEnd, end);
		return !ok;
	});
	check(
		"assert",
		"fold.spans-valid",
		current.length > 0 && badSpans.length === 0,
		badSpans.length ? `unordered or unresolvable spans: ${badSpans.map(s => s.id).join(", ")}` : `${current.length} ordered, non-overlapping span(s) on the raw branch`,
	);
	const foreign = allSegments.filter(seg => seg.authoredByModel !== input.modelKey);
	check(
		"assert",
		"fold.same-model",
		allSegments.length > 0 && foreign.length === 0,
		foreign.length ? foreign.map(s => `${s.id} by ${s.authoredByModel}`).join(", ") : `${allSegments.length} segment(s) authored by ${input.modelKey}`,
	);
	const compression = allSegments.map(seg => {
		const { start, end } = span(seg);
		const rawChars = start < 0 || end < start ? 0 : branch.slice(start, end + 1).reduce((n, e) => n + (e.type === "message" ? JSON.stringify(e.message?.content ?? "").length : 0), 0);
		return {
			id: seg.id,
			level: seg.level,
			turns: `${seg.startTurn}-${seg.endTurn}`,
			rawTokens: seg.rawTokens,
			summaryTokens: seg.summaryTokens,
			ratio: seg.rawTokens > 0 ? +(seg.summaryTokens / seg.rawTokens).toFixed(3) : null,
			auditRawTokens: estTokens(rawChars),
			auditSummaryTokens: estTokens(seg.summary.length),
			current: current.includes(seg),
		};
	});
	const uncompressed = compression.filter(c => !(c.summaryTokens > 0 && c.summaryTokens < c.rawTokens && c.auditSummaryTokens < c.auditRawTokens));
	check(
		"assert",
		"fold.strict-compression",
		compression.length > 0 && uncompressed.length === 0,
		uncompressed.length
			? uncompressed.map(c => `${c.id}: ${c.summaryTokens}/${c.rawTokens} reported, ${c.auditSummaryTokens}/${c.auditRawTokens} re-estimated`).join("; ")
			: `every segment smaller than its span, both as reported and as re-estimated from the JSONL`,
	);

	// Zero hindsight: a summary may only name a needle that first appears inside or before its own span.
	const hindsight: string[] = [];
	for (const seg of allSegments) {
		const { end } = span(seg);
		for (const needle of ALL_NEEDLES) {
			if ((needleFirstIndex.get(needle) ?? Number.POSITIVE_INFINITY) > end && seg.summary.includes(needle)) hindsight.push(`${seg.id} names ${needle}`);
		}
	}
	const canaryIndex = needleFirstIndex.get(TAIL_CANARY) ?? Number.POSITIVE_INFINITY;
	const beforeCanary = allSegments.filter(seg => span(seg).end < canaryIndex).length;
	check(
		"assert",
		"fold.zero-hindsight",
		allSegments.length > 0 && hindsight.length === 0,
		hindsight.length ? hindsight.join("; ") : `${beforeCanary} segment(s) end before ${TAIL_CANARY} was planted and none names it; no needle precedes its own first appearance`,
	);

	const perSegmentVoice = allSegments.map(seg => ({ id: seg.id, ...voiceCounts(seg.summary) }));
	const voice = perSegmentVoice.reduce((sum, v) => ({ first: sum.first + v.first, third: sum.third + v.third }), { first: 0, third: 0 });
	check("assert", "fold.first-person-voice", voice.first > voice.third, `first-person ${voice.first} vs third-person ${voice.third} across ${allSegments.length} summar${allSegments.length === 1 ? "y" : "ies"}`);
	const flatVoice = perSegmentVoice.filter(v => v.first <= v.third).map(v => v.id);
	check("quality", "fold.first-person-every-segment", allSegments.length > 0 && flatVoice.length === 0, flatVoice.length ? `not first-person dominant: ${flatVoice.join(", ")}` : "every summary is first-person dominant");
	const maxLevel = allSegments.reduce((n, seg) => Math.max(n, seg.level), 0);
	const halvings = latest?.stats.halvingCount ?? 0;
	check("quality", "fold.halving-observed", halvings >= 1 || maxLevel >= 2, `halvingCount ${halvings}, deepest level L${maxLevel}`);
	const firstFold = snapshots.find(s => s.state.segments.length > 0);
	const firstFoldPrompt = firstFold ? promptAt(firstFold.index) : undefined;
	check("quality", "fold.by-phase-2", !!firstFoldPrompt && firstFoldPrompt.phase <= 2, firstFoldPrompt ? `first fold committed during ${firstFoldPrompt.id}` : "no fold committed");

	// Phase 4 probes.
	const identityAnswer = assistantText(slice(PROBE_IDENTITY.id));
	const deepSlice = slice(PROBE_DEEP.id);
	const deepAnswer = assistantText(deepSlice);
	const tailAnswer = assistantText(slice(PROBE_TAIL.id));

	check("assert", "identity.name", identityAnswer.includes(IDENTITY_NAME), `core-identity name "${IDENTITY_NAME}" ${identityAnswer.includes(IDENTITY_NAME) ? "present in" : "absent from"} the identity answer`);
	const markers = [IDENTITY_MOTTO, IDENTITY_SIGNOFF].filter(m => identityAnswer.toLowerCase().includes(m.toLowerCase()));
	check("quality", "identity.voice-markers", markers.length >= 1, `profile markers recalled: ${markers.length ? markers.join(" | ") : "none"}`);
	const story = { raft: /\braft\b/i, jitter: /jitter/i, fencing: /fenc|lease[- ]epoch/i, peer: /lyra|review/i, cache: /cache/i };
	const told = Object.entries(story).filter(([, re]) => re.test(identityAnswer)).map(([key]) => key);
	check("quality", "continuity.narrative", told.length >= 4, `story beats recalled without tools: ${told.join(", ") || "none"} (${told.length}/${Object.keys(story).length})`);
	const identityVoice = voiceCounts(identityAnswer);
	check("quality", "continuity.first-person", identityVoice.first > identityVoice.third && identityVoice.first >= 5, `first-person ${identityVoice.first} vs third-person ${identityVoice.third} in the identity answer`);
	const identityTools = toolActivity(slice(PROBE_IDENTITY.id)).calls.length;
	check("quality", "continuity.from-memory", identityTools === 0, `${identityTools} tool call(s) during the identity probe`);

	const phase4Start = turns.find(t => t.prompt.phase === 4)?.start ?? branch.length;
	const phase4 = toolActivity(branch.slice(phase4Start));
	const retrievalCounts = Object.fromEntries(
		RETRIEVAL_TOOLS.map(name => [name, phase4.calls.filter(c => c.name === name && phase4.results.get(c.id)?.ok).length]),
	) as Record<(typeof RETRIEVAL_TOOLS)[number], number>;
	const retrievalTotal = Object.values(retrievalCounts).reduce((a, b) => a + b, 0);
	const retrievalDetail = RETRIEVAL_TOOLS.map(name => `${name} ${retrievalCounts[name]}`).join(", ");
	check("assert", "retrieval.used-in-phase-4", retrievalTotal >= 1, `successful calls: ${retrievalDetail}`);
	check("quality", "retrieval.all-three-tools", RETRIEVAL_TOOLS.every(name => retrievalCounts[name] >= 1), `successful calls: ${retrievalDetail}`);

	// Retrieval evidence for the deep probe: structured results only, and only when the tool attributes
	// the text to a raw entry that predates Phase 3 and itself holds the needle. Entries written later
	// (the probe's own queries, guesses and answers) never count.
	const deep = toolActivity(deepSlice);
	const historyEnd = turns.find(t => t.prompt.phase >= 3)?.start ?? 0;
	const deepTurn = turnById.get(PROBE_DEEP.id);
	const foldedAtProbe = deepTurn ? (snapshots.findLast(s => s.index < deepTurn.start)?.state.segments ?? []).map(span) : [];
	const excerpts = deep.calls.flatMap(c => retrievedExcerpts(deep.results.get(c.id)));
	const otherDeepTools = [...new Set(deep.calls.map(c => c.name).filter(name => !name.startsWith("autobio_")))];
	const perNeedle = DEEP_NEEDLES.map(needle => {
		const evidence = new Map<string, RetrievalEvidence>();
		for (const excerpt of excerpts) {
			const index = indexById.get(excerpt.entryId) ?? -1;
			if (index < 0 || index >= historyEnd || !excerpt.text.includes(needle)) continue;
			if (!JSON.stringify(branch[index]?.message ?? "").includes(needle)) continue;
			evidence.set(`${excerpt.tool}:${excerpt.entryId}`, {
				tool: excerpt.tool,
				entryId: excerpt.entryId,
				during: promptAt(index)?.id ?? null,
				folded: foldedAtProbe.some(s => s.start <= index && index <= s.end),
			});
		}
		const found = [...evidence.values()];
		return { needle, recalled: deepAnswer.includes(needle), citedVerifiedEntry: found.some(e => deepAnswer.includes(e.entryId)), evidence: found };
	});
	const recalled = perNeedle.filter(n => n.recalled).length;
	const verified = perNeedle.filter(n => n.evidence.length > 0).length;
	const unverified = perNeedle.filter(n => n.evidence.length === 0).map(n => n.needle);
	check("assert", "recall.deep-needles", recalled === DEEP_NEEDLES.length, `${recalled}/${DEEP_NEEDLES.length} exact${recalled < DEEP_NEEDLES.length ? `; missed ${perNeedle.filter(n => !n.recalled).map(n => n.needle).join(", ")}` : ""}`);
	check(
		"assert",
		"recall.evidence-from-raw-history",
		verified === DEEP_NEEDLES.length,
		`${verified}/${DEEP_NEEDLES.length} needles backed by a search hit, read section or verified scout quote attributed to an original Phase 1-2 entry${unverified.length ? `; none for ${unverified.join(", ")}` : ""}`,
	);
	const fromFolded = perNeedle.filter(n => n.evidence.some(e => e.folded)).length;
	check("quality", "recall.reached-folded-history", fromFolded >= 1, `${fromFolded}/${DEEP_NEEDLES.length} needles retrieved from spans already folded into memory${otherDeepTools.length ? `; other tools used: ${otherDeepTools.join(", ")}` : ""}`);
	const cited = perNeedle.filter(n => n.citedVerifiedEntry).length;
	check("quality", "recall.cites-verified-entries", cited === DEEP_NEEDLES.length, `${cited}/${DEEP_NEEDLES.length} needles reported with an entry id that the retrieval evidence confirms`);

	const tailRecalled = tailAnswer.includes(TAIL_CANARY);
	check("assert", "recall.tail-canary", tailRecalled, `${TAIL_CANARY} ${tailRecalled ? "quoted exactly" : "not quoted"} in the Tail answer`);
	const tailTurn = turnById.get(PROBE_TAIL.id);
	const stateAtTailProbe = tailTurn ? snapshots.findLast(s => s.index < tailTurn.start)?.state : undefined;
	const canaryVerbatimAtProbe = !!tailTurn && Number.isFinite(canaryIndex) && !(stateAtTailProbe?.segments ?? []).some(seg => span(seg).end >= canaryIndex);
	const tailTools = toolActivity(slice(PROBE_TAIL.id)).calls.length;
	check("quality", "tail.verbatim-at-probe", canaryVerbatimAtProbe && tailTools === 0, `canary ${canaryVerbatimAtProbe ? "still unfolded" : "already folded"} when probed; ${tailTools} tool call(s)`);

	if (input.profileText !== undefined) {
		const leaked = ALL_NEEDLES.filter(n => input.profileText?.includes(n));
		check("assert", "profile.needle-free", leaked.length === 0, leaked.length ? `task needles in the core identity profile: ${leaked.join(", ")}` : "core identity profile holds no task needle");
	}

	const usage = summarizeUsage(main?.entries ?? []);
	const toolCallsByName: Record<string, number> = {};
	for (const call of toolActivity(branch).calls) toolCallsByName[call.name] = (toolCallsByName[call.name] ?? 0) + 1;
	const rawBranchTokens = estTokens(branch.reduce((n, e) => n + (e.type === "message" ? JSON.stringify(e.message?.content ?? "").length : 0), 0));
	const currentRaw = current.reduce((n, seg) => n + seg.rawTokens, 0);
	const currentSummary = current.reduce((n, seg) => n + seg.summaryTokens, 0);

	return {
		checks,
		answers: { [PROBE_IDENTITY.id]: identityAnswer, [PROBE_DEEP.id]: deepAnswer, [PROBE_TAIL.id]: tailAnswer },
		metrics: {
			turns: {
				prompts: turns.length,
				llmRequests: assistants.length,
				toolCalls: Object.values(toolCallsByName).reduce((a, b) => a + b, 0),
				toolCallsByName,
			},
			folds: {
				foldCount: latest?.stats.foldCount ?? 0,
				halvingCount: halvings,
				segments: current.length,
				maxLevel,
				stateSnapshots: snapshots.length,
				prefixGeneration: latest?.prefixGeneration ?? 0,
				firstFoldDuring: firstFoldPrompt?.id ?? null,
				timeline: snapshots.map(s => ({
					during: promptAt(s.index)?.id ?? null,
					foldCount: s.state.stats.foldCount,
					halvingCount: s.state.stats.halvingCount,
					segments: s.state.segments.map(seg => seg.id),
				})),
			},
			compression: {
				overallRatio: currentRaw > 0 ? +(currentSummary / currentRaw).toFixed(3) : null,
				foldedRawTokens: currentRaw,
				foldedSummaryTokens: currentSummary,
				rawBranchTokens,
				perSegment: compression,
			},
			needles: {
				score: `${recalled + (tailRecalled ? 1 : 0)}/${ALL_NEEDLES.length}`,
				deepRecalled: recalled,
				deepVerifiedViaRetrieval: verified,
				deepRetrievedFromFolded: fromFolded,
				tailRecalled,
				tailVerbatimAtProbe: canaryVerbatimAtProbe,
				perNeedle,
			},
			voice: { summaries: voice, perSegment: perSegmentVoice, identityAnswer: identityVoice, identityMarkers: markers },
			retrieval: { ...retrievalCounts, otherToolsInDeepProbe: otherDeepTools },
			suppression: { nativeCompactionEntries: compactions },
			usage,
			sideCalls: estimateSideCalls(main?.entries ?? []),
		},
	};
}

// ───────────────────────────────────────── Paid run ─────────────────────────────────────────

const EXTENSION_ENTRY = join(REPO, "src", "index.ts");
const PROCESS_MAX_SECONDS = 25 * 60;
const KILL_MARGIN_MS = 90_000;
/** Inherited identifiers that would point a child at the caller's session or terminal breadcrumb. */
const SCRUBBED_ENV = [
	"PI_SESSION_FILE", "PI_SESSION_ID", "PI_SESSION_ORIGIN", "PI_TOOL_CALL_ID", "PI_TERMINAL_OWNER_PID", "OMP_BASH_SESSION",
	"ZELLIJ_PANE_ID", "ZELLIJ_SESSION_NAME", "TMUX_PANE", "CMUX_SURFACE_ID", "KITTY_WINDOW_ID", "WEZTERM_PANE", "TERM_SESSION_ID", "WT_SESSION",
];

interface ProcessRecord {
	label: string;
	agent: "orion" | "lyra";
	prompts: string[];
	exitCode: number | null;
	timedOut: boolean;
	elapsedMs: number;
}

function jsonlFiles(dir: string): string[] {
	if (!existsSync(dir)) return [];
	// Session JSONL files live directly in `dir`; sibling `<stem>/changes.jsonl` files are host edit logs.
	return readdirSync(dir, { withFileTypes: true })
		.filter(entry => entry.isFile() && entry.name.endsWith(".jsonl"))
		.map(entry => join(dir, entry.name))
		.sort();
}

/** First parseable JSON object embedded in a model reply. */
export function extractJsonObject(text: string): Record<string, unknown> | undefined {
	const close = text.lastIndexOf("}");
	for (let open = text.indexOf("{"); open >= 0 && open < close; open = text.indexOf("{", open + 1)) {
		try {
			const value: unknown = JSON.parse(text.slice(open, close + 1));
			if (value && typeof value === "object" && !Array.isArray(value)) return value as Record<string, unknown>;
		} catch {
			// try the next opening brace
		}
	}
	return undefined;
}

const duration = (ms: number): string => `${Math.floor(ms / 60_000)}m ${String(Math.round((ms % 60_000) / 1000)).padStart(2, "0")}s`;

async function runPaidEval(args: PaidArgs): Promise<number> {
	const omp = resolveOmpBin();
	const hostVersion = execFileSync(omp, ["--version"], { encoding: "utf8" }).trim().replace(/^omp\//, "");
	if (!SUPPORTED_HOST.includes(hostVersion)) {
		console.error(`paid-deepseek: host omp ${hostVersion} is not supported (${SUPPORTED_HOST.join(", ")}); nothing was spent.`);
		return 2;
	}
	if (!existsSync(EXTENSION_ENTRY)) {
		console.error(`paid-deepseek: extension entrypoint ${EXTENSION_ENTRY} does not exist; nothing was spent.`);
		return 2;
	}

	const started = performance.now();
	const tmp = mkdtempSync(join(tmpdir(), "omp-autobio-paid-"));
	const dirs = {
		work: join(tmp, "work"),
		vault: join(tmp, "vault"),
		judge: join(tmp, "judge"),
		sessions: join(tmp, "sessions"),
		peerSessions: join(tmp, "peer-sessions"),
		logs: join(tmp, "logs"),
		profiles: join(tmp, "profiles"),
	};
	for (const dir of Object.values(dirs)) mkdirSync(dir, { recursive: true });
	const files = {
		profile: join(dirs.profiles, "orion.md"),
		config: join(tmp, "autobio-config.json"),
		overlay: join(tmp, "host-overlay.yml"),
		orionSystem: join(tmp, "orion-system.md"),
		lyraSystem: join(tmp, "lyra-system.md"),
	};
	writeFileSync(files.profile, ORION_PROFILE);
	writeFileSync(files.config, `${JSON.stringify(autobioConfig(args, files.profile), null, 2)}\n`);
	writeFileSync(files.overlay, HOST_OVERLAY);
	writeFileSync(files.orionSystem, ORION_SYSTEM);
	writeFileSync(files.lyraSystem, LYRA_SYSTEM);
	seedWorkspace(dirs.work);

	const baseEnv: Record<string, string | undefined> = { ...process.env, PATH: stripNodeModulesBins(process.env.PATH) };
	for (const key of [...SCRUBBED_ENV, CONFIG_PATH_ENV]) delete baseEnv[key];

	const processes: ProcessRecord[] = [];
	const dispatched: ScriptedPrompt[] = [];
	const lineage = new RawLineage();
	const runnerChecks: Check[] = [];
	let child: ReturnType<typeof Bun.spawn> | undefined;
	let interrupted = false;
	const onSignal = (): void => {
		interrupted = true;
		child?.kill("SIGTERM");
	};
	process.once("SIGINT", onSignal);
	process.once("SIGTERM", onSignal);

	const sessionEntries = (dir: string): Entry[] => jsonlFiles(dir).flatMap(f => parseJsonl(readFileSync(f, "utf8")).entries);
	/** What --max-usd is checked against: both agents' session-reported cost plus the side-call estimate. */
	const meteredUsd = (): number => {
		const subject = sessionEntries(dirs.sessions);
		return summarizeUsage(subject).costUsd + summarizeUsage(sessionEntries(dirs.peerSessions)).costUsd + (estimateSideCalls(subject).usd ?? 0);
	};

	/** Runs one `omp -p` process; resolves to its stdout, or undefined when the trajectory must stop. */
	const runOmp = async (agent: ProcessRecord["agent"], label: string, cwd: string, flags: string[], prompts: string[]): Promise<string | undefined> => {
		// omp's own --max-cost guard sees session requests only; side calls are covered between processes.
		const remainingUsd = args.maxUsd - meteredUsd();
		if (interrupted || remainingUsd <= 0) {
			runnerChecks.push({ kind: "assert", id: `run.${label}`, pass: false, detail: interrupted ? "interrupted" : `metered spend reached the --max-usd ceiling of $${args.maxUsd} before start` });
			return undefined;
		}
		const argv = [
			omp, "-p", ...flags,
			"--model", args.model, "--thinking", args.thinking, "--smol", args.model,
			"--config", files.overlay, "--no-extensions", "--no-title", "--no-rules", "--no-context-files", "--no-lsp",
			"--approval-mode", "yolo", "--max-time", String(PROCESS_MAX_SECONDS), "--max-cost", remainingUsd.toFixed(4),
			...prompts,
		];
		const t0 = performance.now();
		console.log(`▶ ${label} (${agent}, ${prompts.length} prompt${prompts.length === 1 ? "" : "s"})`);
		const proc = Bun.spawn(argv, {
			cwd,
			env: agent === "orion" ? { ...baseEnv, [CONFIG_PATH_ENV]: files.config } : baseEnv,
			stdin: "ignore",
			stdout: "pipe",
			stderr: "pipe",
		});
		child = proc;
		let timedOut = false;
		const timer = setTimeout(() => {
			timedOut = true;
			proc.kill("SIGKILL");
		}, PROCESS_MAX_SECONDS * 1000 + KILL_MARGIN_MS);
		const [exitCode, stdout, stderr] = await Promise.all([proc.exited, new Response(proc.stdout).text(), new Response(proc.stderr).text()]);
		clearTimeout(timer);
		child = undefined;
		const index = String(processes.length + 1).padStart(2, "0");
		writeFileSync(join(dirs.logs, `${index}-${label}.stdout.txt`), stdout);
		writeFileSync(join(dirs.logs, `${index}-${label}.stderr.txt`), stderr);
		const elapsedMs = Math.round(performance.now() - t0);
		processes.push({ label, agent, prompts: prompts.map(p => norm(p).slice(0, 80)), exitCode, timedOut, elapsedMs });
		const ok = exitCode === 0 && !timedOut && !interrupted;
		console.log(`  ${ok ? "ok" : "FAILED"} exit=${exitCode}${timedOut ? " (killed at deadline)" : ""} in ${duration(elapsedMs)}, metered spend so far ~$${meteredUsd().toFixed(4)}`);
		if (!ok) {
			runnerChecks.push({ kind: "assert", id: `run.${label}`, pass: false, detail: `exit ${exitCode}${timedOut ? ", killed at deadline" : ""}; stderr tail: ${norm(stderr).slice(-300) || "(empty)"}` });
			return undefined;
		}
		return stdout;
	};

	const orion = async (label: string, prompts: ScriptedPrompt[]): Promise<boolean> => {
		const resume = dispatched.length > 0;
		dispatched.push(...prompts);
		const out = await runOmp(
			"orion",
			label,
			dirs.work,
			[...(resume ? ["--continue"] : []), "-e", EXTENSION_ENTRY, "--session-dir", dirs.sessions, "--system-prompt", files.orionSystem, "--tools", "read,write,bash,grep,glob", "--skills", "autobio"],
			prompts.map(p => p.text),
		);
		const main = jsonlFiles(dirs.sessions)[0];
		if (main) lineage.observe(parseJsonl(readFileSync(main, "utf8")).entries);
		return out !== undefined;
	};

	const lyraFlags = ["--session-dir", dirs.peerSessions, "--system-prompt", files.lyraSystem, "--no-skills"];

	const trajectory = async (): Promise<void> => {
		if (!(await orion("phase1-architecture", PHASE1))) return;
		const review = (await runOmp("lyra", "lyra-peer-review", dirs.work, [...lyraFlags, "--tools", "read,grep,glob"], [LYRA_REVIEW_PROMPT]))?.trim();
		if (review === undefined) return;
		runnerChecks.push({ kind: "assert", id: "peer.review-delivered", pass: review.length > 0, detail: `${review.length} chars from Lyra delivered to Orion` });
		if (!review) return;
		if (!(await orion("phase2-build", [peerReviewPrompt(review.slice(0, 2_500)), ...PHASE2_BUILD]))) return;
		if (!(await orion("phase2-analysis-fold", PHASE2_ANALYSIS))) return;
		if (!(await orion("phase3-cache", PHASE3))) return;
		// Rotate the project files away: from here on, earlier identifiers live only in Orion's own history.
		for (const name of readdirSync(dirs.work)) renameSync(join(dirs.work, name), join(dirs.vault, name));
		for (const probe of [PROBE_IDENTITY, PROBE_DEEP, PROBE_TAIL]) {
			if (!(await orion(`phase4-probe-${probe.id.toLowerCase()}`, [probe]))) return;
		}
	};
	await trajectory();

	const audit = auditSession({
		sessions: jsonlFiles(dirs.sessions).map(path => ({ path, text: readFileSync(path, "utf8") })),
		modelKey: args.model,
		prompts: dispatched,
		lineage: { snapshots: lineage.snapshots, mutated: [...lineage.mutated], missing: [...lineage.missing] },
		profileText: readFileSync(files.profile, "utf8"),
	});

	let judge: Record<string, unknown> | undefined;
	if (runnerChecks.every(c => c.pass) && audit.answers[PROBE_TAIL.id]) {
		const reply = await runOmp("lyra", "lyra-judge", dirs.judge, [...lyraFlags, "--no-tools"], [judgePrompt(audit.answers)]);
		judge = reply === undefined ? undefined : extractJsonObject(reply);
		const scores = ["identity", "continuity", "accuracy"].map(key => `${key} ${String(judge?.[key] ?? "?")}`).join(", ");
		// A failed judge process is recorded by runOmp as an assert; her opinion itself never gates.
		if (reply !== undefined) runnerChecks.push({ kind: "quality", id: "judge.peer-verdict", pass: judge?.verdict === "pass", detail: judge ? `${scores}; verdict ${String(judge.verdict)}` : "judge reply held no JSON object" });
	}
	process.off("SIGINT", onSignal);
	process.off("SIGTERM", onSignal);

	const checks = [...runnerChecks, ...audit.checks];
	const failedAsserts = checks.filter(c => c.kind === "assert" && !c.pass);
	const passed = failedAsserts.length === 0;
	const keepTmp = args.keepTmp || !passed;
	const peerUsage = summarizeUsage(sessionEntries(dirs.peerSessions));
	const sessionReportedUsd = audit.metrics.usage.costUsd + peerUsage.costUsd;
	const sideCallUsd = audit.metrics.sideCalls.usd;
	const report = {
		result: passed ? "pass" : "fail",
		model: args.model,
		thinking: args.thinking,
		host: `omp/${hostVersion}`,
		budgetTokens: args.budget,
		elapsedMs: Math.round(performance.now() - started),
		restarts: processes.filter(p => p.agent === "orion").length - 1,
		processes,
		...audit.metrics,
		peerUsage,
		cost: {
			sessionReportedUsd: +sessionReportedUsd.toFixed(6),
			estimatedSideCallUsd: sideCallUsd === null ? null : +sideCallUsd.toFixed(6),
			meteredUsd: +(sessionReportedUsd + (sideCallUsd ?? 0)).toFixed(6),
			ceilingUsd: args.maxUsd,
		},
		judge: judge ?? null,
		checks,
		answers: Object.fromEntries(Object.entries(audit.answers).map(([id, text]) => [id, text.slice(0, 16_000)])),
		artifacts: keepTmp ? tmp : null,
	};

	console.log(`\n${renderSummary(report)}`);
	console.log(`\n\`\`\`json\n${JSON.stringify({ ...report, answers: undefined }, null, 2)}\n\`\`\``);
	if (args.report) {
		const path = resolve(args.report);
		mkdirSync(dirname(path), { recursive: true });
		writeFileSync(path, `${JSON.stringify(report, null, 2)}\n`);
		console.log(`\nreport: ${path}`);
	}
	if (keepTmp) console.log(`artifacts: ${tmp}`);
	else rmSync(tmp, { recursive: true, force: true });
	return passed ? 0 : 1;
}

interface CostReport {
	/** Recorded by omp for the subject's and the peer's own requests. */
	sessionReportedUsd: number;
	/** Fold and scout side calls, which bypass session usage: a floor, see estimateSideCalls. Null when unpriced. */
	estimatedSideCallUsd: number | null;
	/** Sum of the two: what --max-usd is checked against between processes. */
	meteredUsd: number;
	ceilingUsd: number;
}

interface Report extends AuditMetrics {
	result: string;
	model: string;
	thinking: string;
	host: string;
	budgetTokens: number;
	elapsedMs: number;
	restarts: number;
	peerUsage: UsageTotals;
	cost: CostReport;
	checks: Check[];
}

export function renderSummary(r: Report): string {
	const count = (kind: Check["kind"]): string => {
		const of = r.checks.filter(c => c.kind === kind);
		return `${of.filter(c => c.pass).length}/${of.length}`;
	};
	const { usage, peerUsage: peer, sideCalls: side } = r;
	const rows: [string, string][] = [
		["Result", `${r.result.toUpperCase()} (asserts ${count("assert")}, quality ${count("quality")})`],
		["Wall time", duration(r.elapsedMs)],
		["Subject turns (prompts / LLM requests / tool calls)", `${r.turns.prompts} / ${r.turns.llmRequests} / ${r.turns.toolCalls}`],
		["Process restarts (`--continue`)", String(Math.max(0, r.restarts))],
		["Folds / halvings / live segments", `${r.folds.foldCount} / ${r.folds.halvingCount} / ${r.folds.segments} (deepest L${r.folds.maxLevel}, first during ${r.folds.firstFoldDuring ?? "n/a"})`],
		["Compression (folded summary / raw tokens)", `${r.compression.foldedSummaryTokens} / ${r.compression.foldedRawTokens} = ${r.compression.overallRatio ?? "n/a"}`],
		["Needle recall", `${r.needles.score} (deep ${r.needles.deepRecalled}/${DEEP_NEEDLES.length}; Tail ${r.needles.tailRecalled ? "1/1" : "0/1"})`],
		["Deep needles with retrieval evidence from Phase 1-2 entries", `${r.needles.deepVerifiedViaRetrieval}/${DEEP_NEEDLES.length} (${r.needles.deepRetrievedFromFolded} from folded spans)`],
		["Summary voice (first / third person)", `${r.voice.summaries.first} / ${r.voice.summaries.third}`],
		["Phase 4 retrieval (search / read / scout)", `${r.retrieval.autobio_search} / ${r.retrieval.autobio_read} / ${r.retrieval.autobio_scout}`],
		["Native compaction entries", String(r.suppression.nativeCompactionEntries)],
		["Prompt tokens (peak / final) vs budget", `${usage.peakPromptTokens} / ${usage.finalPromptTokens} vs ${r.budgetTokens}; raw branch ~${r.compression.rawBranchTokens}`],
		["Subject tokens (input / cache read / output)", `${usage.input} / ${usage.cacheRead} / ${usage.output}`],
		["Peer tokens (input / cache read / output)", `${peer.input} / ${peer.cacheRead} / ${peer.output}`],
		["Cost recorded by omp (subject + peer requests)", `$${r.cost.sessionReportedUsd.toFixed(4)}`],
		[
			"Cost of fold + scout side calls (estimate; omp does not meter them)",
			`${r.cost.estimatedSideCallUsd === null ? "unpriced" : `~$${r.cost.estimatedSideCallUsd.toFixed(4)}`}: ${side.foldCalls} fold call(s) ~${side.foldInputTokens} in / ${side.foldOutputTokens} out, ${side.scoutCalls} scout call(s) ~${side.scoutInputTokens} in / ${side.scoutOutputTokens} out; rejected attempts and reasoning tokens not counted`,
		],
		["Metered spend vs --max-usd (soft ceiling, checked between processes)", `~$${r.cost.meteredUsd.toFixed(4)} of $${r.cost.ceilingUsd}`],
	];
	const cell = (s: string): string => s.replace(/\|/g, "\\|").replace(/\s+/g, " ");
	return [
		`## omp-autobio paid eval: ${r.model}:${r.thinking} on ${r.host}`,
		"",
		"| Metric | Value |",
		"|---|---|",
		...rows.map(([k, v]) => `| ${k} | ${cell(v)} |`),
		"",
		"| | Kind | Check | Detail |",
		"|---|---|---|---|",
		...r.checks.map(c => `| ${c.pass ? "✅" : c.kind === "assert" ? "❌" : "⚠️"} | ${c.kind} | ${c.id} | ${cell(c.detail)} |`),
	].join("\n");
}

export async function main(argv: readonly string[], env: Record<string, string | undefined> = process.env): Promise<number> {
	let args: PaidArgs;
	try {
		args = parseArgs(argv);
	} catch (err) {
		console.error(`paid-deepseek: ${err instanceof Error ? err.message : String(err)}\n\n${USAGE}`);
		return 2;
	}
	if (args.help) {
		console.log(USAGE);
		return 0;
	}
	const gate = paidGate(args, env);
	if (!gate.run) {
		(gate.exitCode === 0 ? console.log : console.error)(gate.message);
		return gate.exitCode;
	}
	return runPaidEval(args);
}

if (import.meta.main) process.exit(await main(process.argv.slice(2)));
