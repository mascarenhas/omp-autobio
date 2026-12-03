#!/usr/bin/env bun
// Opt-in PAID real-agent evaluation of omp-autobio v0.2.0 on the compiled host `omp` (never in CI).
//
//   OMP_AUTOBIO_PAID=1 bun test/e2e/paid-pins-merge.ts --paid [--model opencode-go/deepseek-v4.1-flash]
//                                                              [--thinking high] [--budget 28000]
//                                                              [--max-usd 10] [--keep-tmp] [--report report.json]
//
// Note: Any CI environment variable (`CI`, `GITHUB_ACTIONS`, ...) is refused unconditionally against real `process.env`.
// Restricted to priced HTTP `openai-completions` endpoints (verified before spawning); WebSocket and non-HTTP
// transports are refused up front so no request can bypass the cumulative spend ledger.
//
// Proves all v0.2.0 primitives end-to-end against a real model under a hard <= $10 cumulative spend ledger:
//   1. Pre-pin history folds AFTER `autobio-pin` is already present, with zero hindsight of the pin or
//      post-pin turns (verified directly on the pre-pin fold wire HTTP payload classified by `<span_to_remember turns=...>`).
//   2. `profileReadOnly: true` (appended via SDK `pi.appendEntry`) keeps the Autobio Head stable without
//      duplicating it or bumping `prefixGeneration`, allows `autobio_profile` read (`readOnly: true`),
//      and refuses writes while preserving on-disk profile SHA-256. (Inherited-Head replacement with a
//      trailing sentinel block is verified in `test/integration/lifecycle.test.ts`.)
//   3. Post-pin turns fold into >= 2 distinct post-pin L1 segments, then Stage 2 halving condenses them
//      into an L2+ segment naming/covering its post-pin L1 children (`halvingCount` increases) without ever
//      crossing or swallowing the `autobio-pin` barrier.
//   4. Final provider wire payload (`before_provider_request` + `fetch` capture) on the first Phase-4
//      request confirms `[pre-pin seg] -> [exact autobio-pin user message] -> [post-pin seg]` ordering and
//      complete absence of deleted raw-only details.
//   5. `omp-autobio:summarize-range` over `pi.events` produces a read-only first-person merge summary
//      from the pin onward; ALL merge passes (identified independently via `<span_to_summarize`) verify
//      `<anchor_marker>`, rendered post-pin segment blocks, distinctive prior verbatim work, and zero
//      pre-pin secret leakage into inputs; `snapshotGuard` confirms unchanged leaf, branch length, and state.
//   6. After `pre/` and `post/` are deleted from disk, a separate random raw-only detail (verified inside
//      a folded post-pin `read` entry and absent from pre-recall replies, merge summary, and Phase-4
//      initial wire context) is recovered in-phase via `autobio_search` citing the original entry followed
//      by `autobio_read` whose `details.entries` cites that exact original entry and returned page.
//
// Exit codes: 0 pass or skip · 1 an assert failed · 2 usage error or refused gate.

import { execFileSync } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { discoverAuthStorage, ModelRegistry } from "@oh-my-pi/pi-coding-agent";
import { REPO, resolveOmpBin, stripNodeModulesBins } from "../../scripts/omp-bin.ts";
import { computeEffectiveBudgets, DEFAULT_PROFILE_CONFIG } from "../../src/config.ts";
import { AUTOBIO_PIN_CUSTOM_TYPE, CONFIG_ENTRY_TYPE, CONFIG_PATH_ENV, STATE_ENTRY_TYPE, SUPPORTED_HOST } from "../../src/env.ts";
import type { AutobioConfigFileV1, AutobioStateV1, SummarizeRangeResult } from "../../src/types.ts";
import { type Entry, parseJsonl } from "./paid-deepseek.ts";

const KERNEL_MARKER = "# Autobiographical Context (omp-autobio)";
const THINKING_LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh", "max", "auto"];
const PAID_ENV = "OMP_AUTOBIO_PAID";
const ALL_CI_ENV = ["CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "CIRCLECI", "JENKINS_URL", "TF_BUILD"];
const MAX_ALLOWED_USD = 10;
const EXTENSION_ENTRY = join(REPO, "src", "index.ts");
const PIN_HARNESS_ENTRY = join(import.meta.dir, "pin-merge-harness.ts");
const OBSERVER_ENTRY = join(import.meta.dir, "paid-pins-observer.ts");
const PROCESS_MAX_SECONDS = 240;
const KILL_GRACE_MS = 5_000;
const KILL_MARGIN_MS = 20_000;

const ALLOWED_FIXTURE_FILES = [
	"pre/module-a.md",
	"pre/module-b.md",
	"post/shard-1.md",
	"post/shard-2.md",
	"post/shard-3.md",
	"post/shard-4.md",
] as const;

const ALLOWED_PARENT_ENV = new Set([
	"HOME",
	"USER",
	"LOGNAME",
	"TERM",
	"LANG",
	"LC_ALL",
	"LC_CTYPE",
	"TMPDIR",
	"XDG_CONFIG_HOME",
	"XDG_DATA_HOME",
	"XDG_CACHE_HOME",
	"XDG_STATE_HOME",
	"SSL_CERT_FILE",
	"SSL_CERT_DIR",
	"NODE_EXTRA_CA_CERTS",
	"HTTP_PROXY",
	"HTTPS_PROXY",
	"NO_PROXY",
	"http_proxy",
	"https_proxy",
	"no_proxy",
]);

const ALLOWED_AUTH_ENV_RE =
	/^(?:OPENCODE|OPENAI|ANTHROPIC|GEMINI|GOOGLE|DEEPSEEK|OPENROUTER|AZURE|AWS|VERTEX|XAI|GROQ|MISTRAL|CEREBRAS|TOGETHER|FIREWORKS|COHERE|PERPLEXITY)_[A-Z0-9_]+$/;

const HOST_OVERLAY = `startup:
  quiet: true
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

export interface PaidPinsArgs {
	paid: boolean;
	budget: number;
	model: string;
	thinking: string;
	maxUsd: number;
	keepTmp: boolean;
	report?: string;
	help: boolean;
}

const USAGE = `Usage: ${PAID_ENV}=1 bun test/e2e/paid-pins-merge.ts --paid [options]

  --paid               required opt-in (alongside ${PAID_ENV}=1): makes real, billed LLM calls
  --budget <tokens>    initial autobio budgetTokens (default 36000)
  --model <spec>       provider/id (must be a priced HTTP openai-completions model; default opencode-go/deepseek-v4.1-flash)
  --thinking <level>   ${THINKING_LEVELS.join("|")} (default high)
  --max-usd <usd>      hard cumulative spend ceiling in USD (default 10, max ${MAX_ALLOWED_USD})
  --keep-tmp           keep the scratch directory after a passing run
  --report <path>      write the JSON audit report to <path>`;

export function parseArgs(argv: readonly string[]): PaidPinsArgs {
	const args: PaidPinsArgs = {
		paid: false,
		budget: 36_000,
		model: "opencode-go/deepseek-v4.1-flash",
		thinking: "high",
		maxUsd: MAX_ALLOWED_USD,
		keepTmp: false,
		help: false,
	};
	let explicitThinking = false;
	for (let i = 0; i < argv.length; i++) {
		const raw = argv[i] ?? "";
		const eq = raw.startsWith("--") ? raw.indexOf("=") : -1;
		const flag = eq < 0 ? raw : raw.slice(0, eq);
		const value = (): string => {
			if (eq >= 0) return raw.slice(eq + 1);
			const next = argv[++i];
			if (next === undefined) throw new Error(`${flag} needs a value`);
			return next;
		};
		switch (flag) {
			case "--paid":
				args.paid = true;
				break;
			case "--keep-tmp":
				args.keepTmp = true;
				break;
			case "-h":
			case "--help":
				args.help = true;
				break;
			case "--budget": {
				const n = Number(value());
				if (!Number.isInteger(n) || n < 12_000) throw new Error("--budget must be an integer >= 12000");
				args.budget = n;
				break;
			}
			case "--model": {
				const spec = value().trim();
				const colon = spec.lastIndexOf(":");
				const suffix = colon > 0 ? spec.slice(colon + 1) : "";
				if (THINKING_LEVELS.includes(suffix)) {
					args.model = spec.slice(0, colon);
					if (!explicitThinking) args.thinking = suffix;
				} else {
					args.model = spec;
				}
				if (!args.model.includes("/")) throw new Error("--model must be provider/id");
				break;
			}
			case "--thinking": {
				const t = value().trim();
				if (!THINKING_LEVELS.includes(t)) throw new Error(`--thinking must be one of ${THINKING_LEVELS.join(", ")}`);
				args.thinking = t;
				explicitThinking = true;
				break;
			}
			case "--max-usd": {
				const n = Number(value());
				if (!Number.isFinite(n) || n <= 0 || n > MAX_ALLOWED_USD) {
					throw new Error(`--max-usd must be a finite number in (0, ${MAX_ALLOWED_USD}]`);
				}
				args.maxUsd = n;
				break;
			}
			case "--report":
				args.report = value().trim();
				break;
			default:
				throw new Error(`unknown option ${raw}`);
		}
	}
	return args;
}

export interface GateDecision {
	run: boolean;
	exitCode: 0 | 2;
	message: string;
}

/** Pure gate evaluator (injectable `env` for unit tests; production `runPaidPinsEval` always passes `process.env`). */
export function paidGate(args: PaidPinsArgs, env: Record<string, string | undefined>): GateDecision {
	const isSet = (name: string): boolean => {
		const v = env[name]?.trim().toLowerCase();
		return Boolean(v && v !== "0" && v !== "false");
	};
	const ciVar = ALL_CI_ENV.find(isSet);
	if (ciVar) {
		return {
			run: false,
			exitCode: 2,
			message: `REFUSED paid-pins-merge: ${ciVar} is set. Paid LLM calls never run in CI (clear ${ciVar} with \`env -u ${ciVar}\` only for an intentional local run).`,
		};
	}
	if (!args.paid || env[PAID_ENV] !== "1") {
		return {
			run: false,
			exitCode: 0,
			message: `SKIP paid-pins-merge: opt-in real-provider eval. Re-run with ${PAID_ENV}=1 and --paid to execute.`,
		};
	}
	if (!Number.isFinite(args.maxUsd) || args.maxUsd <= 0 || args.maxUsd > MAX_ALLOWED_USD) {
		return {
			run: false,
			exitCode: 2,
			message: `REFUSED paid-pins-merge: --max-usd (${args.maxUsd}) must be in (0, ${MAX_ALLOWED_USD}].`,
		};
	}
	return { run: true, exitCode: 0, message: "" };
}

// ───────────────────────────────────── Authorized Target & Spend Ledger ─────────────────────────────────────

export interface AuthorizedTarget {
	key: string;
	id: string;
	endpoint: string;
	contextWindow: number;
	maxTokens: number;
	cost: { input: number; output: number; cacheRead: number; cacheWrite: number };
}
export interface AuthorizedModelCandidate {
	provider: string;
	id: string;
	api?: string;
	baseUrl?: string;
	pricingStatus?: string;
	serviceTiers?: readonly string[];
	serviceTierCost?: Readonly<Record<string, number | undefined>>;
	priorityLane?: unknown;
	contextWindow?: number | null;
	maxTokens?: number | null;
	cost?: {
		input?: number;
		output?: number;
		cacheRead?: number;
		cacheWrite?: number;
		longContext?: unknown;
		timeBased?: unknown;
	};
}

const DYNAMIC_GATEWAY_PROVIDERS = new Set(["openrouter", "cline-pass"]);

/** Pure fixed-rate single-tier HTTP openai-completions validator (exported for deterministic unit tests). */
export function validateAuthorizedModel(
	modelSpec: string,
	m: AuthorizedModelCandidate | undefined,
): { ok: true; target: AuthorizedTarget } | { ok: false; reason: string } {
	if (!m) {
		return { ok: false, reason: `model "${modelSpec}" not found in omp ModelRegistry` };
	}
	// Restrict strictly to proven fixed-rate HTTP POST openai-completions routes so neither alternate transports
	// (WebSocket/RPC) nor tiered/dynamic pricing cards can bypass or undercharge the cumulative fetch ledger.
	if (m.api !== "openai-completions") {
		return {
			ok: false,
			reason: `model "${modelSpec}" uses api "${m.api}"; paid-pins-merge only authorizes fixed-rate HTTP openai-completions models`,
		};
	}
	if (DYNAMIC_GATEWAY_PROVIDERS.has(m.provider)) {
		return {
			ok: false,
			reason: `model "${modelSpec}" routes through dynamic-billing gateway "${m.provider}"; paid-pins-merge requires a direct fixed-rate route`,
		};
	}
	if (typeof m.baseUrl !== "string" || !/^https?:\/\//.test(m.baseUrl)) {
		return { ok: false, reason: `model "${modelSpec}" has no valid HTTP(S) baseUrl` };
	}
	if (m.pricingStatus !== undefined && m.pricingStatus !== "fixed") {
		return { ok: false, reason: `model "${modelSpec}" has non-fixed pricingStatus "${m.pricingStatus}"` };
	}
	if (m.cost?.longContext !== undefined) {
		return { ok: false, reason: `model "${modelSpec}" uses longContext tiered pricing; paid-pins-merge requires a single fixed-rate card` };
	}
	if (m.cost?.timeBased !== undefined) {
		return { ok: false, reason: `model "${modelSpec}" uses timeBased pricing; paid-pins-merge requires a single fixed-rate card` };
	}
	if (m.priorityLane !== undefined) {
		return { ok: false, reason: `model "${modelSpec}" has priorityLane pricing; paid-pins-merge requires a single fixed-rate card` };
	}
	if ((m.serviceTiers && m.serviceTiers.length > 0) || (m.serviceTierCost && Object.keys(m.serviceTierCost).length > 0)) {
		return { ok: false, reason: `model "${modelSpec}" advertises service tiers/multipliers; paid-pins-merge requires a single fixed-rate default tier` };
	}
	const cost = {
		input: Number(m.cost?.input ?? Number.NaN),
		output: Number(m.cost?.output ?? Number.NaN),
		cacheRead: Number(m.cost?.cacheRead ?? 0),
		cacheWrite: Number(m.cost?.cacheWrite ?? 0),
	};
	if (![cost.input, cost.output, cost.cacheRead, cost.cacheWrite].every(n => Number.isFinite(n) && n >= 0) || !(cost.input > 0 || cost.output > 0)) {
		return { ok: false, reason: `model "${modelSpec}" lacks valid positive pricing (${JSON.stringify(m.cost)})` };
	}
	const contextWindow = Number(m.contextWindow ?? 0);
	const maxTokens = Number(m.maxTokens ?? 0);
	if (!(contextWindow > 0) || !(maxTokens > 0)) {
		return { ok: false, reason: `model "${modelSpec}" lacks positive contextWindow/maxTokens` };
	}
	return {
		ok: true,
		target: {
			key: `${m.provider}/${m.id}`,
			id: m.id,
			endpoint: `${m.baseUrl.replace(/\/+$/, "")}/chat/completions`,
			contextWindow,
			maxTokens,
			cost,
		},
	};
}

async function resolveAuthorizedTarget(modelSpec: string): Promise<{ ok: true; target: AuthorizedTarget } | { ok: false; reason: string }> {
	const slash = modelSpec.indexOf("/");
	if (slash <= 0 || slash === modelSpec.length - 1) {
		return { ok: false, reason: `invalid model "${modelSpec}" (expected provider/id)` };
	}
	const provider = modelSpec.slice(0, slash);
	const id = modelSpec.slice(slash + 1);
	const auth = await discoverAuthStorage();
	const reg = new ModelRegistry(auth);
	return validateAuthorizedModel(modelSpec, reg.find(provider, id));
}
/**
 * Computes a defensible hard upper-bound USD reservation directly from the wire payload and authorized model pricing:
 * - Input upper bound: `bodyBytes + 1024` tokens (every UTF-8 token is >= 1 byte, plus 1024 envelope margin),
 *   priced at `max(input, cacheWrite, cacheRead)`.
 * - Output upper bound: `min(requestedMaxOut, target.maxTokens)` when explicit, else full `target.maxTokens`,
 *   priced at `cost.output`.
 */
export function computeWorstCaseReservationUsd(payloadJson: string, target: AuthorizedTarget): number {
	const parsed = JSON.parse(payloadJson) as Record<string, unknown>;
	const bodyBytes = Buffer.byteLength(payloadJson, "utf8");
	const upperInputTokens = bodyBytes + 1_024;
	const reqMaxOut = Number(parsed.max_completion_tokens ?? parsed.max_tokens ?? 0);
	const upperOutputTokens =
		Number.isFinite(reqMaxOut) && reqMaxOut > 0 ? Math.min(reqMaxOut, target.maxTokens) : target.maxTokens;
	const maxInputRate = Math.max(target.cost.input, target.cost.cacheWrite, target.cost.cacheRead);
	return (upperInputTokens * maxInputRate + upperOutputTokens * target.cost.output) / 1_000_000;
}

export interface WireHttpRecord {
	id: number;
	ts: number;
	runLabel: string;
	url: string;
	modelId: string;
	kind: "main" | "side";
	payloadJson: string;
	reservedUsd: number;
	status: "in-flight" | string;
	actualUsd?: number;
	usage?: { input: number; output: number; cacheRead: number; cacheWrite: number } | null;
	error?: string;
}

export interface SpendLedger {
	readonly url: string;
	readonly token: string;
	readonly records: WireHttpRecord[];
	readonly refusedCount: number;
	spentUsd(): number;
	inFlightReservedUsd(): number;
	remainingUsd(): number;
	unsettledCount(): number;
	stop(): void;
}

export function createSpendLedger(maxUsd: number, target: AuthorizedTarget): SpendLedger {
	if (!Number.isFinite(maxUsd) || maxUsd <= 0 || maxUsd > MAX_ALLOWED_USD) {
		throw new Error(`SpendLedger maxUsd (${maxUsd}) must be in (0, ${MAX_ALLOWED_USD}]`);
	}
	const token = randomBytes(16).toString("hex");
	const records: WireHttpRecord[] = [];
	let nextId = 1;
	let spent = 0;
	let inFlightReserved = 0;
	let refusedCount = 0;

	const server = Bun.serve({
		hostname: "127.0.0.1",
		port: 0,
		idleTimeout: 0,
		async fetch(req) {
			if (req.headers.get("authorization") !== `Bearer ${token}`) {
				return Response.json({ allowed: false, reason: "unauthorized" }, { status: 401 });
			}
			const path = new URL(req.url).pathname;
			let body: Record<string, unknown>;
			try {
				body = (await req.json()) as Record<string, unknown>;
			} catch {
				return Response.json({ allowed: false, reason: "invalid JSON" }, { status: 400 });
			}

			if (path === "/reserve") {
				const url = String(body.url ?? "");
				const modelId = String(body.modelId ?? "");
				const payloadJson = String(body.payloadJson ?? "");
				if (url !== target.endpoint || modelId !== target.id) {
					refusedCount++;
					return Response.json(
						{ allowed: false, reason: `unauthorized endpoint/model (${url}, ${modelId})` },
						{ status: 403 },
					);
				}
				let parsedPayload: Record<string, unknown>;
				let reservedUsd: number;
				try {
					parsedPayload = JSON.parse(payloadJson) as Record<string, unknown>;
					reservedUsd = computeWorstCaseReservationUsd(payloadJson, target);
				} catch {
					refusedCount++;
					return Response.json({ allowed: false, reason: "malformed payload JSON" }, { status: 400 });
				}
				if (parsedPayload.service_tier !== undefined && parsedPayload.service_tier !== "default") {
					refusedCount++;
					return Response.json(
						{ allowed: false, reason: `non-default service_tier "${String(parsedPayload.service_tier)}" refused` },
						{ status: 403 },
					);
				}
				if (!Number.isFinite(reservedUsd) || reservedUsd <= 0) {
					refusedCount++;
					return Response.json({ allowed: false, reason: "invalid non-positive reservation" }, { status: 400 });
				}
				if (spent + inFlightReserved + reservedUsd > maxUsd) {
					refusedCount++;
					return Response.json(
						{
							allowed: false,
							reason: `hard cap $${maxUsd.toFixed(2)} exceeded: spent=$${spent.toFixed(4)} + inFlight=$${inFlightReserved.toFixed(4)} + reserve=$${reservedUsd.toFixed(4)}`,
						},
						{ status: 403 },
					);
				}
				const id = nextId++;
				inFlightReserved += reservedUsd;
				records.push({
					id,
					ts: Date.now(),
					runLabel: String(body.runLabel ?? ""),
					url,
					modelId,
					kind: body.kind === "main" ? "main" : "side",
					payloadJson,
					reservedUsd,
					status: "in-flight",
				});
				return Response.json({ allowed: true, id, reservedUsd });
			}

			if (path === "/settle") {
				const id = Number(body.id);
				const rec = records.find(r => r.id === id);
				if (!rec) return Response.json({ ok: false, reason: `unknown request id ${id}` }, { status: 404 });
				if (rec.status !== "in-flight") return Response.json({ ok: true });
				const retainFull = body.retainFullReservation === true;
				const actualUsd = Number(body.actualUsd);
				// Retain the full worst-case reservation unless complete, trustworthy usage was settled.
				const charged = !retainFull && Number.isFinite(actualUsd) && actualUsd >= 0 ? actualUsd : rec.reservedUsd;
				inFlightReserved = Math.max(0, inFlightReserved - rec.reservedUsd);
				spent += charged;
				rec.status = String(body.status ?? "settled");
				rec.actualUsd = charged;
				rec.usage = (body.usage as WireHttpRecord["usage"]) ?? null;
				if (typeof body.error === "string") rec.error = body.error;
				return Response.json({ ok: true, spentUsd: spent });
			}

			return Response.json({ ok: false, reason: "unknown route" }, { status: 404 });
		},
	});

	return {
		url: `http://127.0.0.1:${server.port}`,
		token,
		records,
		get refusedCount() {
			return refusedCount;
		},
		spentUsd: () => spent,
		inFlightReservedUsd: () => inFlightReserved,
		remainingUsd: () => Math.max(0, maxUsd - spent - inFlightReserved),
		unsettledCount: () => records.filter(r => r.status === "in-flight").length,
		stop: () => {
			try {
				server.stop(true);
			} catch {}
		},
	};
}

// ───────────────────────────────────── Helpers ─────────────────────────────────────

function randHex(bytes = 4): string {
	return randomBytes(bytes).toString("hex").toUpperCase();
}

function sha256File(path: string): string {
	return createHash("sha256").update(readFileSync(path)).digest("hex");
}

function jsonlFiles(dir: string): string[] {
	if (!existsSync(dir)) return [];
	return readdirSync(dir)
		.filter(f => f.endsWith(".jsonl"))
		.sort()
		.map(f => join(dir, f));
}

/** SDK-faithful active leaf & branch resolution (`session-entries.ts:501-524`), honoring `activeLeafId` including `null`. */
function resolveActiveBranch(entries: readonly Entry[]): { leafId: string | null; branch: Entry[] } {
	const rows = entries.filter(e => e.type !== "session" && typeof e.id === "string");
	if (rows.length === 0) return { leafId: null, branch: [] };
	const byId = new Map<string, Entry>();
	for (const r of rows) byId.set(r.id!, r);

	const leafOf = (e: Entry): string | null => {
		const raw = e as unknown as { activeLeafId?: string | null; id?: string };
		return raw.activeLeafId !== undefined ? raw.activeLeafId : (raw.id ?? null);
	};
	const last = rows[rows.length - 1]!;
	let leafId = leafOf(last);
	if (leafId !== null && leafId !== last.id && !byId.has(leafId)) {
		leafId = null;
		for (let i = rows.length - 1; i >= 0; i--) {
			if (leafOf(rows[i]!) === rows[i]!.id) {
				leafId = rows[i]!.id!;
				break;
			}
		}
	}
	if (leafId === null) return { leafId: null, branch: [] };
	const out: Entry[] = [];
	const seen = new Set<string>();
	for (let cur: string | null | undefined = leafId; cur && !seen.has(cur); ) {
		seen.add(cur);
		const entry = byId.get(cur);
		if (!entry) break;
		out.push(entry);
		cur = entry.parentId;
	}
	out.reverse();
	return { leafId, branch: out };
}

function latestState(branch: readonly Entry[]): AutobioStateV1 | undefined {
	for (let i = branch.length - 1; i >= 0; i--) {
		const e = branch[i];
		if (e?.type === "custom" && e.customType === STATE_ENTRY_TYPE && e.data && typeof e.data === "object") {
			return e.data as unknown as AutobioStateV1;
		}
	}
	return undefined;
}

function makeRichDoc(
	title: string,
	code: string,
	tag: string,
	rows: number,
	rawOnlyRow?: { row: number; key: string; val: string },
): string {
	const lines: string[] = [
		`# ${title}`,
		"",
		`Primary Identifier: \`${code}\``,
		`Audit Tag: \`${tag}\``,
		"",
		"## Telemetry Table",
		"",
		"| Row | Slot | Checksum | Notes |",
		"|---|---|---|---|",
	];
	for (let i = 1; i <= rows; i++) {
		const slot = rawOnlyRow && i === rawOnlyRow.row ? rawOnlyRow.key : `${tag}-R${String(i).padStart(3, "0")}`;
		const chk =
			rawOnlyRow && i === rawOnlyRow.row
				? rawOnlyRow.val
				: `CHK-${((i * 2654435761) >>> 0).toString(16).toUpperCase().padStart(8, "0")}`;
		lines.push(`| ${i} | ${slot} | ${chk} | Telemetry observation ${i} for ${title} with nominal drift bounds |`);
	}
	return `${lines.join("\n")}\n`;
}

function textOfMsg(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content
		.filter((b): b is { type: string; text: string } => Boolean(b && typeof b === "object" && (b as { type?: unknown }).type === "text" && typeof (b as { text?: unknown }).text === "string"))
		.map(b => b.text)
		.join("\n");
}

function buildSandboxedEnv(parentEnv: Record<string, string | undefined>, extra: Record<string, string>): Record<string, string> {
	const out: Record<string, string> = {};
	for (const [k, v] of Object.entries(parentEnv)) {
		if (v === undefined) continue;
		if (ALLOWED_PARENT_ENV.has(k) || ALLOWED_AUTH_ENV_RE.test(k)) out[k] = v;
	}
	out.PATH = stripNodeModulesBins(parentEnv.PATH);
	return { ...out, ...extra };
}

function resolveSetsidBin(): string {
	const path = Bun.which("setsid");
	if (!path) {
		throw new Error("paid-pins-merge requires `setsid` to own child process groups for bounded TERM->KILL cleanup");
	}
	return path;
}

function killProcessGroup(pgid: number, signal: "SIGTERM" | "SIGKILL"): void {
	try {
		process.kill(-pgid, signal);
	} catch {
		// Group already exited.
	}
}

/**
 * Heuristic solver using the runtime's own `computeEffectiveBudgets` to pick a `targetRatio`
 * where `middleBudgetTokens` falls below `currentMiddleTok` to provoke Stage 2 halving.
 * The persisted state witness (`halvingCount` + post-pin L2+ segment) is what proves halving occurred.
 */
function pickHalvingHeuristicRatio(
	budgetTokens: number,
	windowTokens: number,
	fixedEst: number,
	pinEst: number,
	currentMiddleTok: number,
	tailTokens: number,
	minSummaryTokens: number,
): number {
	const wantedMiddle = Math.max(minSummaryTokens + 40, Math.floor(currentMiddleTok * 0.55));
	let lo = 0.05;
	let hi = 0.65;
	for (let iter = 0; iter < 24; iter++) {
		const mid = (lo + hi) / 2;
		const b = computeEffectiveBudgets(
			{
				...DEFAULT_PROFILE_CONFIG,
				enabled: true,
				budgetTokens,
				tailTokens,
				softThresholdRatio: mid,
				targetRatio: mid,
				minSummaryTokens,
			},
			windowTokens,
			fixedEst,
			pinEst,
		);
		if (b.middleBudgetTokens > wantedMiddle) hi = mid;
		else lo = mid;
	}
	return Number(lo.toFixed(4));
}

/**
 * Parses a serialized OpenAI chat-completions JSON payload ONCE and extracts all decoded message text
 * (system/user/assistant/tool string or part-array `content`, `reasoning_content`, and `tool_calls`).
 */
export function extractChatPayloadText(payloadJson: string): string {
	let parsed: unknown;
	try {
		parsed = JSON.parse(payloadJson);
	} catch {
		return "";
	}
	if (!parsed || typeof parsed !== "object") return "";
	const messages = (parsed as { messages?: unknown }).messages;
	if (!Array.isArray(messages)) return "";
	const parts: string[] = [];
	for (const raw of messages) {
		if (!raw || typeof raw !== "object") continue;
		const msg = raw as {
			content?: unknown;
			reasoning_content?: unknown;
			tool_calls?: Array<{ function?: { name?: unknown; arguments?: unknown } }>;
		};
		if (typeof msg.content === "string") {
			parts.push(msg.content);
		} else if (Array.isArray(msg.content)) {
			for (const block of msg.content) {
				if (block && typeof block === "object" && typeof (block as { text?: unknown }).text === "string") {
					parts.push((block as { text: string }).text);
				}
			}
		}
		if (typeof msg.reasoning_content === "string") parts.push(msg.reasoning_content);
		if (Array.isArray(msg.tool_calls)) {
			for (const tc of msg.tool_calls) {
				if (typeof tc?.function?.name === "string") parts.push(tc.function.name);
				if (typeof tc?.function?.arguments === "string") parts.push(tc.function.arguments);
			}
		}
	}
	return parts.join("\n");
}

/**
 * Classifies pre-pin fold wire calls against actual pre-pin segment turn bounds by matching decoded
 * `<span_to_remember turns="start-end">` text (never raw JSON where quotes are escaped), then checks
 * BOTH decoded text and raw serialized JSON for zero hindsight of pin/post-pin tokens.
 */
export function classifyPrePinFoldCalls(
	records: readonly Pick<WireHttpRecord, "payloadJson">[],
	preSpanRanges: ReadonlySet<string>,
	forbiddenTokens: readonly string[],
): { matched: Array<Pick<WireHttpRecord, "payloadJson">>; leaks: string[] } {
	const matched: Array<Pick<WireHttpRecord, "payloadJson">> = [];
	const leaks: string[] = [];
	for (const record of records) {
		const decoded = extractChatPayloadText(record.payloadJson);
		const m = /<span_to_remember\s+turns="(\d+)(?:[-–](\d+))?">/.exec(decoded);
		if (!m) continue;
		const a = Number(m[1]);
		const b = m[2] !== undefined ? Number(m[2]) : a;
		if (!preSpanRanges.has(`${a}-${b}`)) continue;
		matched.push(record);
		for (const tok of forbiddenTokens) {
			if (decoded.includes(tok) || record.payloadJson.includes(tok)) leaks.push(tok);
		}
	}
	return { matched, leaks };
}

/**
 * Independently identifies all `summarize-range` side calls via decoded `<span_to_summarize` text,
 * verifying `<anchor_marker>` + `forkToken` on every pass, rendered post-pin segment blocks,
 * prior verbatim work inside `<span_to_summarize>...</span_to_summarize>`, and zero pre-pin leakage.
 */
export function auditMergeWireCalls(
	records: readonly Pick<WireHttpRecord, "payloadJson">[],
	opts: {
		forkToken: string;
		expectedPostSegmentIds: readonly string[];
		expectedPriorVerbatimToken: string;
		forbiddenPreTokens: readonly string[];
	},
): {
	passes: number;
	allPassesAnchored: boolean;
	preLeaks: string[];
	hasAllRenderedPostSegs: boolean;
	hasPriorVerbatimInSpan: boolean;
} {
	const decodedCalls = records
		.map(r => ({ record: r, decoded: extractChatPayloadText(r.payloadJson) }))
		.filter(item => item.decoded.includes("<span_to_summarize"));
	const allPassesAnchored =
		decodedCalls.length >= 1 &&
		decodedCalls.every(item => item.decoded.includes("<anchor_marker") && item.decoded.includes(opts.forkToken));
	const preLeaks = decodedCalls.flatMap(item =>
		opts.forbiddenPreTokens.filter(tok => item.decoded.includes(tok) || item.record.payloadJson.includes(tok)),
	);
	const joinedDecoded = decodedCalls.map(item => item.decoded).join("\n");
	const hasAllRenderedPostSegs = opts.expectedPostSegmentIds.every(id => joinedDecoded.includes(`[Autobiographical Memory ${id}`));
	const spanBodies = decodedCalls
		.map(item => /<span_to_summarize[^>]*>([\s\S]*?)<\/span_to_summarize>/.exec(item.decoded)?.[1] ?? "")
		.join("\n");
	const hasPriorVerbatimInSpan = spanBodies.includes(opts.expectedPriorVerbatimToken);
	return {
		passes: decodedCalls.length,
		allPassesAnchored,
		preLeaks,
		hasAllRenderedPostSegs,
		hasPriorVerbatimInSpan,
	};
}

interface SdkLogRecord {
	ts: number;
	runLabel: string;
	kind: "sdk_context" | "main_provider_request";
	sdkSeq?: number;
	mainSeq?: number;
	model?: string;
	systemPromptBlocks?: string[];
	toolNames?: string[];
	payloadJson?: string;
}

function readSdkLog(path: string): SdkLogRecord[] {
	if (!existsSync(path)) return [];
	return readFileSync(path, "utf8")
		.split("\n")
		.filter(Boolean)
		.map(line => JSON.parse(line) as SdkLogRecord);
}

interface Check {
	id: string;
	pass: boolean;
	detail: string;
}

// ───────────────────────────────────── Runner ─────────────────────────────────────

/** Sole spend-capable entry point; enforces CI, dual opt-in, and <=$10 gates against actual `process.env`. */
export async function runPaidPinsEval(args: PaidPinsArgs): Promise<number> {
	const gate = paidGate(args, process.env);
	if (!gate.run) {
		(gate.exitCode === 0 ? console.log : console.error)(gate.message);
		return gate.exitCode;
	}

	const omp = resolveOmpBin();
	const hostVersion = execFileSync(omp, ["--version"], { encoding: "utf8" }).trim().replace(/^omp\//, "");
	if (!SUPPORTED_HOST.includes(hostVersion)) {
		console.error(`paid-pins-merge: host omp ${hostVersion} is not supported (${SUPPORTED_HOST.join(", ")})`);
		return 2;
	}
	for (const path of [EXTENSION_ENTRY, PIN_HARNESS_ENTRY, OBSERVER_ENTRY]) {
		if (!existsSync(path)) {
			console.error(`paid-pins-merge: missing required extension file ${path}`);
			return 2;
		}
	}
	const setsidBin = resolveSetsidBin();

	// Resolve and authorize the exact priced HTTP openai-completions endpoint BEFORE spawning anything.
	const authTarget = await resolveAuthorizedTarget(args.model);
	if (!authTarget.ok) {
		console.error(`paid-pins-merge: ${authTarget.reason}`);
		return 2;
	}
	const target = authTarget.target;

	const started = performance.now();
	const tmp = mkdtempSync(join(tmpdir(), "omp-autobio-paid-pins-"));
	const work = join(tmp, "work");
	const sessions = join(tmp, "sessions");
	const profiles = join(tmp, "profiles");
	mkdirSync(join(work, "pre"), { recursive: true });
	mkdirSync(join(work, "post"), { recursive: true });
	mkdirSync(sessions, { recursive: true });
	mkdirSync(profiles, { recursive: true });
	const canonicalWork = realpathSync(work);

	const ledger = createSpendLedger(args.maxUsd, target);

	// Cryptographically random per-run needles — NEVER exported to child env.
	const needles = {
		identityTag: `ID-TAG-${randHex(3)}`,
		pre1: `PRE-ALPHA-${randHex(4)}`,
		preRawOnlyVal: `CHK-${randHex(4)}`,
		pre2: `PRE-BETA-${randHex(4)}`,
		forkToken: `FORK-ANCHOR-${randHex(4)}`,
		post1: `POST-SHARD1-${randHex(4)}`,
		rawOnlyKey: "POST-S1-R110",
		rawOnlyVal: `CHK-${randHex(4)}`,
		post2: `POST-SHARD2-${randHex(4)}`,
		post3: `POST-SHARD3-${randHex(4)}`,
		post4: `POST-TAIL4-${randHex(4)}`,
	};

	const profilePath = join(profiles, "vega-parent.md");
	writeFileSync(
		profilePath,
		`---
name: vega-parent
description: Persistent parent engineering persona for v0.2.0 pins/readOnly/merge evaluation.
---
# Core Identity

I am Vega (${needles.identityTag}). I speak in first person ("I …"), keep identifiers exact, and verify before asserting.
`,
	);
	const initialProfileSha = sha256File(profilePath);

	// 220 rows (~22.5 KB > 16 KB DEFAULT_MAX_TOOL_RESULT_CHARS) ensures row 110 is stored losslessly in raw JSONL
	// while elided from the L1 fold transcript, proving Phase-4 recall genuinely reads folded raw history.
	writeFileSync(
		join(work, "pre", "module-a.md"),
		makeRichDoc("Parent Module A", needles.pre1, "PRE-A", 220, { row: 110, key: "PRE-A-R110", val: needles.preRawOnlyVal }),
	);
	writeFileSync(join(work, "pre", "module-b.md"), makeRichDoc("Parent Module B", needles.pre2, "PRE-B", 140));
	writeFileSync(
		join(work, "post", "shard-1.md"),
		makeRichDoc("Fork Shard 1", needles.post1, "POST-S1", 220, { row: 110, key: needles.rawOnlyKey, val: needles.rawOnlyVal }),
	);
	writeFileSync(join(work, "post", "shard-2.md"), makeRichDoc("Fork Shard 2", needles.post2, "POST-S2", 150));
	writeFileSync(join(work, "post", "shard-3.md"), makeRichDoc("Fork Shard 3", needles.post3, "POST-S3", 150));
	writeFileSync(join(work, "post", "shard-4.md"), makeRichDoc("Fork Shard 4", needles.post4, "POST-S4", 20));

	const configPath = join(tmp, "autobio-config.json");
	const configFile: AutobioConfigFileV1 = {
		version: 1,
		default: {
			enabled: true,
			agentProfile: profilePath,
			budgetTokens: args.budget,
			tailTokens: 3_200,
			softThresholdRatio: 0.5,
			autoThresholdRatio: 0.88,
			hardThresholdRatio: 0.94,
			targetRatio: 0.5,
			minSummaryTokens: 200,
			maxSummaryTokens: 800,
			maxHalvingSteps: 5,
			enableInSubagents: false,
		},
	};
	writeFileSync(configPath, `${JSON.stringify(configFile, null, 2)}\n`);
	const overlayPath = join(tmp, "host-overlay.yml");
	writeFileSync(overlayPath, HOST_OVERLAY);
	const systemPromptPath = join(tmp, "system.md");
	writeFileSync(
		systemPromptPath,
		"You are a persistent software engineer working in a terminal workspace. Use your tools carefully, quote identifiers character for character, and keep replies concise.\n",
	);
	const sdkLogPath = join(tmp, "sdk-obs.jsonl");
	writeFileSync(sdkLogPath, "");

	const checks: Check[] = [];
	const check = (id: string, pass: boolean, detail: string): void => {
		checks.push({ id, pass, detail });
	};

	let activePgid: number | undefined;
	let activeTerminate: ((reason: string) => void) | undefined;
	let interrupted = false;
	const onSignal = (sig: string): void => {
		interrupted = true;
		activeTerminate?.(`received ${sig}`);
	};
	const onSigInt = () => onSignal("SIGINT");
	const onSigTerm = () => onSignal("SIGTERM");
	process.once("SIGINT", onSigInt);
	process.once("SIGTERM", onSigTerm);

	const readBranch = (): { file: string | undefined; entries: Entry[]; leafId: string | null; branch: Entry[] } => {
		const files = jsonlFiles(sessions);
		const file = files[0];
		if (!file) return { file: undefined, entries: [], leafId: null, branch: [] };
		const entries = parseJsonl(readFileSync(file, "utf8")).entries;
		const { leafId, branch } = resolveActiveBranch(entries);
		return { file, entries, leafId, branch };
	};

	const runStep = async (
		label: string,
		continueSession: boolean,
		prompt: string,
	): Promise<{ ok: boolean; stdout: string; stderr: string; exitCode: number | null }> => {
		if (interrupted || ledger.remainingUsd() <= 0) {
			check(`run.${label}`, false, interrupted ? "interrupted" : `ledger ceiling $${args.maxUsd} reached`);
			return { ok: false, stdout: "", stderr: "", exitCode: null };
		}
		const childEnv = buildSandboxedEnv(process.env, {
			[CONFIG_PATH_ENV]: configPath,
			OMP_AUTOBIO_PAID_LEDGER_URL: ledger.url,
			OMP_AUTOBIO_PAID_LEDGER_TOKEN: ledger.token,
			OMP_AUTOBIO_PAID_RUN_LABEL: label,
			OMP_AUTOBIO_PAID_SDK_LOG: sdkLogPath,
			OMP_AUTOBIO_PAID_WORK_DIR: canonicalWork,
			OMP_AUTOBIO_PAID_AUTHORIZED_TARGET: JSON.stringify(target),
			OMP_AUTOBIO_PAID_ALLOWED_FILES: JSON.stringify(ALLOWED_FIXTURE_FILES),
		});
		const ompArgv = [
			omp,
			"-p",
			...(continueSession ? ["--continue"] : []),
			"--session-dir",
			sessions,
			"--model",
			args.model,
			"--thinking",
			args.thinking,
			"--smol",
			args.model,
			"--config",
			overlayPath,
			"--system-prompt",
			systemPromptPath,
			"--tools",
			"read",
			"--no-extensions",
			"-e",
			OBSERVER_ENTRY,
			"-e",
			EXTENSION_ENTRY,
			"-e",
			PIN_HARNESS_ENTRY,
			"--no-title",
			"--no-rules",
			"--no-context-files",
			"--no-lsp",
			"--approval-mode",
			"yolo",
			"--max-time",
			String(PROCESS_MAX_SECONDS),
			"--max-cost",
			args.maxUsd.toFixed(4),
			prompt,
		];
		console.log(`▶ ${label} (ledger spent=$${ledger.spentUsd().toFixed(4)}/$${args.maxUsd})`);
		// Own a dedicated process group via `setsid` so TERM -> KILL reaches every descendant even after parent exit.
		const proc = Bun.spawn([setsidBin, ...ompArgv], {
			cwd: canonicalWork,
			env: childEnv,
			stdout: "pipe",
			stderr: "pipe",
		});
		const pgid = proc.pid;
		activePgid = pgid;

		let terminatedReason: string | undefined;
		let killEscalation: Timer | undefined;
		const outChunks: string[] = [];
		const errChunks: string[] = [];
		const outReader = (proc.stdout as ReadableStream<Uint8Array>).getReader();
		const errReader = (proc.stderr as ReadableStream<Uint8Array>).getReader();

		const drain = async (reader: ReadableStreamDefaultReader<Uint8Array>, chunks: string[]): Promise<void> => {
			const dec = new TextDecoder();
			try {
				for (;;) {
					const { done, value } = await reader.read();
					if (done) break;
					chunks.push(dec.decode(value, { stream: true }));
				}
				chunks.push(dec.decode());
			} catch {
				// Stream cancelled during forced termination.
			}
		};

		const terminate = (reason: string): void => {
			if (terminatedReason) return;
			terminatedReason = reason;
			killProcessGroup(pgid, "SIGTERM");
			killEscalation = setTimeout(() => {
				killProcessGroup(pgid, "SIGKILL");
				void outReader.cancel().catch(() => {});
				void errReader.cancel().catch(() => {});
			}, KILL_GRACE_MS);
		};
		activeTerminate = terminate;

		const watchdog = setTimeout(() => terminate("timeout"), PROCESS_MAX_SECONDS * 1000 + KILL_MARGIN_MS);
		const [, , exitCode] = await Promise.all([drain(outReader, outChunks), drain(errReader, errChunks), proc.exited]);
		clearTimeout(watchdog);
		clearTimeout(killEscalation);
		// Ensure no orphaned descendant survives in the owned process group after leader exit.
		killProcessGroup(pgid, "SIGKILL");
		activePgid = undefined;
		activeTerminate = undefined;

		const stdout = outChunks.join("");
		const stderr = errChunks.join("");
		const ok = !terminatedReason && exitCode === 0;
		if (!ok) {
			console.error(`  ✗ ${label} failed (exit=${exitCode}, term=${terminatedReason ?? "none"})\n  stderr: ${stderr.slice(-500)}`);
		}
		return { ok, stdout, stderr, exitCode };
	};

	try {
		// ── Phase 1: Two pre-pin turns (left UNFOLDED when the pin is inserted!) ──
		const s1 = await runStep(
			"pre-1",
			false,
			"Read pre/module-a.md using the read tool with :raw so you load every row. Report ONLY the header Primary Identifier and Audit Tag verbatim in 2 sentences (do not list table rows).",
		);
		check("run.pre-1", s1.ok, `exit=${s1.exitCode}`);
		if (!s1.ok) throw new Error("pre-1 failed");

		const s2 = await runStep(
			"pre-2",
			true,
			"Read pre/module-b.md using the read tool with :raw. Report ONLY the header Primary Identifier and Audit Tag verbatim in 2 sentences (do not list table rows).",
		);
		check("run.pre-2", s2.ok, `exit=${s2.exitCode}`);
		if (!s2.ok) throw new Error("pre-2 failed");

		const afterPre = readBranch();
		const preState = latestState(afterPre.branch);
		check(
			"pre.unfolded-before-pin",
			(preState?.segments.length ?? 0) === 0,
			`segmentsBeforePin=${preState?.segments.length ?? 0}`,
		);
		const prefixGenBeforeReadOnly = preState?.prefixGeneration ?? 0;

		const sdkBeforePin = readSdkLog(sdkLogPath).filter(r => r.kind === "sdk_context" && r.runLabel === "pre-2");
		const sdkHeadBefore = sdkBeforePin.at(-1)?.systemPromptBlocks ?? [];
		const headIdxBefore = sdkHeadBefore.findIndex(b => b.startsWith(KERNEL_MARKER));
		const headBlockBefore = headIdxBefore >= 0 ? sdkHeadBefore[headIdxBefore]! : "";

		// ── Insert autobio-pin + toggle profileReadOnly via SDK pi.appendEntry ──
		const sPin = await runStep(
			"insert-pin",
			true,
			`/test-pin fork:audit|FORK IDENTITY MARKER (${needles.forkToken}): You are a forked specialist investigating the post-fork shards (post/shard-1.md through shard-4.md). Keep findings concise and scoped to post-fork work.`,
		);
		check("run.insert-pin", sPin.ok, `exit=${sPin.exitCode}`);
		if (!sPin.ok) throw new Error("insert-pin failed");

		const sRO = await runStep("enable-readonly", true, `/test-set-config ${JSON.stringify({ overrides: { profileReadOnly: true } })}`);
		check("run.enable-readonly", sRO.ok, `exit=${sRO.exitCode}`);
		if (!sRO.ok) throw new Error("enable-readonly failed");

		const afterPin = readBranch();
		const pinEntry = afterPin.branch.find(e => e.type === "custom_message" && e.customType === AUTOBIO_PIN_CUSTOM_TYPE);
		const pinEntryId = pinEntry?.id;
		const roConfigEntry = afterPin.branch.findLast(e => e.type === "custom" && e.customType === CONFIG_ENTRY_TYPE);
		const roFlagOnLineage = Boolean(
			(roConfigEntry?.data as { overrides?: { profileReadOnly?: boolean } } | undefined)?.overrides?.profileReadOnly === true,
		);
		check(
			"lineage.pin-and-readonly-via-sdk",
			Boolean(pinEntryId) && roFlagOnLineage,
			`pinEntryId=${pinEntryId ?? "missing"}, profileReadOnly=${roFlagOnLineage}, leaf=${afterPin.leafId}`,
		);
		if (!pinEntryId) throw new Error("pin entry missing from active lineage");

		// ── Phase 2: Post-pin turns + first fold WITH pin already on branch ──
		const sPost1 = await runStep(
			"post-1",
			true,
			"Read post/shard-1.md using the read tool with :raw so every row enters the tool result. Report ONLY the header Primary Identifier and Audit Tag verbatim in 2 sentences. Do NOT repeat or quote any table rows or checksums.",
		);
		check("run.post-1", sPost1.ok, `exit=${sPost1.exitCode}`);
		if (!sPost1.ok) throw new Error("post-1 failed");

		const afterPost1 = readBranch();
		const origReadEntry = afterPost1.branch.find(
			e =>
				e.type === "message" &&
				e.message?.role === "toolResult" &&
				e.message.toolName === "read" &&
				textOfMsg(e.message.content).includes(needles.rawOnlyKey) &&
				textOfMsg(e.message.content).includes(needles.rawOnlyVal),
		);
		const origReadEntryId = origReadEntry?.id;
		const post1Assistant = afterPost1.branch.findLast(e => e.type === "message" && e.message?.role === "assistant");
		const post1EchoedRawOnly = textOfMsg(post1Assistant?.message?.content).includes(needles.rawOnlyVal);
		check(
			"fixture.raw-only-observed-and-unechoed",
			Boolean(origReadEntryId) && !post1EchoedRawOnly,
			`origReadEntryId=${origReadEntryId ?? "missing"}, echoedInAssistant=${post1EchoedRawOnly}`,
		);

		// Verify Head stability (byte-identical, single block, unchanged prefixGeneration) across SDK profileReadOnly toggle.
		const sdkPost1 = readSdkLog(sdkLogPath).filter(r => r.kind === "sdk_context" && r.runLabel === "post-1");
		const sdkHeadAfter = sdkPost1[0]?.systemPromptBlocks ?? [];
		const headIdxAfter = sdkHeadAfter.findIndex(b => b.startsWith(KERNEL_MARKER));
		const headCountAfter = sdkHeadAfter.filter(b => b.startsWith(KERNEL_MARKER)).length;
		const prefixGenAfterReadOnly = latestState(afterPost1.branch)?.prefixGeneration ?? -1;
		check(
			"wire.head-stable-across-readonly-toggle",
			headIdxBefore >= 0 &&
				headIdxAfter === headIdxBefore &&
				headCountAfter === 1 &&
				sdkHeadAfter[headIdxAfter] === headBlockBefore &&
				prefixGenAfterReadOnly === prefixGenBeforeReadOnly,
			`idx=${headIdxBefore}->${headIdxAfter}, count=${headCountAfter}, byteIdentical=${sdkHeadAfter[headIdxAfter] === headBlockBefore}, prefixGen=${prefixGenBeforeReadOnly}->${prefixGenAfterReadOnly}`,
		);

		const sPost2 = await runStep(
			"post-2-readonly",
			true,
			"Do three things in order: (1) Read post/shard-2.md with :raw and note its header Primary Identifier. (2) Call autobio_profile with action='read' to inspect your bound profile. (3) Attempt to call autobio_profile with action='write', body='# Mutated', expectedHash=<hash from read> — this should be refused because profileReadOnly is enabled. Reply in 3 concise sentences reporting shard-2's header Primary Identifier, whether read reported readOnly: true, and the write refusal.",
		);
		check("run.post-2-readonly", sPost2.ok, `exit=${sPost2.exitCode}`);
		if (!sPost2.ok) throw new Error("post-2-readonly failed");

		const afterPost2 = readBranch();
		const profileReadRes = afterPost2.branch.find(
			e => e.type === "message" && e.message?.role === "toolResult" && e.message.toolName === "autobio_profile" && !e.message.isError && textOfMsg(e.message.content).includes("readOnly"),
		);
		const profileWriteRefusal = afterPost2.branch.find(
			e =>
				e.type === "message" &&
				e.message?.role === "toolResult" &&
				e.message.toolName === "autobio_profile" &&
				e.message.isError === true &&
				/read-only/i.test(textOfMsg(e.message.content)),
		);
		check(
			"profile.read-only-enforced",
			Boolean(profileReadRes) && Boolean(profileWriteRefusal) && sha256File(profilePath) === initialProfileSha,
			`readSawReadOnly=${Boolean(profileReadRes)}, writeRefused=${Boolean(profileWriteRefusal)}, shaUnchanged=${sha256File(profilePath) === initialProfileSha}`,
		);

		// Fold #1 WITH pin already present: folds pre-pin (zero hindsight!) AND post-1 separately.
		const foldCountBefore1 = latestState(afterPost2.branch)?.stats.foldCount ?? 0;
		const sFold1 = await runStep("fold-1", true, "/autobio fold --force");
		check("run.fold-1", sFold1.ok, `exit=${sFold1.exitCode}`);
		if (!sFold1.ok) throw new Error("fold-1 failed");

		const afterFold1 = readBranch();
		const state1 = latestState(afterFold1.branch);
		const idxMap1 = new Map(afterFold1.branch.map((e, i) => [e.id!, i]));
		const pinIdx1 = idxMap1.get(pinEntryId) ?? -1;
		const segs1 = state1?.segments ?? [];
		const preSegs1 = segs1.filter(s => (idxMap1.get(s.endEntryId) ?? Infinity) < pinIdx1);
		const postSegs1 = segs1.filter(s => (idxMap1.get(s.startEntryId) ?? -1) > pinIdx1);
		const crossPin1 = segs1.filter(s => {
			const a = idxMap1.get(s.startEntryId) ?? -1;
			const b = idxMap1.get(s.endEntryId) ?? -1;
			return a <= pinIdx1 && pinIdx1 <= b;
		});
		const foldCountAfter1 = state1?.stats.foldCount ?? 0;
		check(
			"fold1.pre-and-post-separated",
			foldCountAfter1 > foldCountBefore1 && preSegs1.length >= 1 && postSegs1.length >= 1 && crossPin1.length === 0,
			`foldCount=${foldCountBefore1}->${foldCountAfter1}, pre=${preSegs1.map(s => s.id).join(",")}, post=${postSegs1.map(s => s.id).join(",")}, cross=${crossPin1.length}`,
		);

		// Parse each serialized chat-completions JSON payload ONCE into decoded message text, then match
		// `<span_to_remember turns="start-end">` against actual pre-pin segment bounds (NOT raw JSON, where
		// quotes are escaped as `\"`), and check both decoded text and raw JSON for zero hindsight.
		const preSpanRanges = new Set(preSegs1.map(s => `${s.startTurn}-${s.endTurn}`));
		const fold1SideCalls = ledger.records.filter(r => r.runLabel === "fold-1" && r.kind === "side");
		const prePinAudit = classifyPrePinFoldCalls(fold1SideCalls, preSpanRanges, [
			needles.forkToken,
			needles.post1,
			needles.post2,
			needles.rawOnlyVal,
		]);
		check(
			"wire.pre-pin-zero-hindsight-with-pin-present",
			prePinAudit.matched.length === preSegs1.length && prePinAudit.matched.length >= 1 && prePinAudit.leaks.length === 0,
			`matchedPreFoldCalls=${prePinAudit.matched.length}/${preSegs1.length}, leaks=${prePinAudit.leaks.join(",") || "none"}`,
		);
		// ── Phase 3: Create 2nd post-pin L1, add compact post-4 verbatim turn, then drive Stage 2 post-pin halving ──
		const sPost3 = await runStep(
			"post-3",
			true,
			"Read post/shard-3.md with :raw. Report ONLY the header Primary Identifier and Audit Tag verbatim in 2 sentences (do not list table rows).",
		);
		check("run.post-3", sPost3.ok, `exit=${sPost3.exitCode}`);
		if (!sPost3.ok) throw new Error("post-3 failed");

		const sFold2 = await runStep("fold-2", true, "/autobio fold --force");
		check("run.fold-2", sFold2.ok, `exit=${sFold2.exitCode}`);
		if (!sFold2.ok) throw new Error("fold-2 failed");

		const afterFold2 = readBranch();
		const state2 = latestState(afterFold2.branch);
		const idxMap2 = new Map(afterFold2.branch.map((e, i) => [e.id!, i]));
		const pinIdx2 = idxMap2.get(pinEntryId) ?? -1;
		const postSegs2 = (state2?.segments ?? []).filter(s => (idxMap2.get(s.startEntryId) ?? -1) > pinIdx2);
		const postL1BeforeHalve = postSegs2.filter(s => s.level === 1).map(s => s.id);
		const halvingBefore = state2?.stats.halvingCount ?? 0;
		check(
			"fold2.two-post-pin-l1-children",
			(state2?.stats.foldCount ?? 0) > foldCountAfter1 && postL1BeforeHalve.length >= 2,
			`foldCount=${foldCountAfter1}->${state2?.stats.foldCount ?? 0}, postL1=${postL1BeforeHalve.join(",")}`,
		);

		const sPost4 = await runStep(
			"post-4-verbatim",
			true,
			"Read post/shard-4.md with :raw. Report ONLY the header Primary Identifier and Audit Tag verbatim in 2 sentences.",
		);
		check("run.post-4-verbatim", sPost4.ok, `exit=${sPost4.exitCode}`);
		if (!sPost4.ok) throw new Error("post-4-verbatim failed");

		// Heuristic tightening using runtime's `computeEffectiveBudgets` to push Middle over budget and provoke Stage 2 halving;
		// the persisted state witness (`halvingCount` + post-pin L2+ segment) is what proves halving actually happened.
		const afterPost4 = readBranch();
		const stateBeforeHalve = latestState(afterPost4.branch);
		const latestAssist = afterPost4.branch.findLast(e => e.type === "message" && e.message?.role === "assistant");
		const fixedEst = Number(
			(latestAssist?.message as { contextSnapshot?: { nonMessageTokens?: number } } | undefined)?.contextSnapshot?.nonMessageTokens ?? 4_000,
		);
		const pinTokEst = 140;
		const currentMiddleTok = (stateBeforeHalve?.segments ?? []).reduce((sum, s) => sum + s.summaryTokens, 0);
		const tightenedTail = 1_600;
		const tightenedRatio = pickHalvingHeuristicRatio(
			args.budget,
			target.contextWindow,
			fixedEst,
			pinTokEst,
			currentMiddleTok,
			tightenedTail,
			180,
		);

		const sTighten = await runStep(
			"tighten-budget",
			true,
			`/test-set-config ${JSON.stringify({
				overrides: {
					profileReadOnly: true,
					budgetTokens: args.budget,
					tailTokens: tightenedTail,
					softThresholdRatio: tightenedRatio,
					targetRatio: tightenedRatio,
					autoThresholdRatio: 0.88,
					hardThresholdRatio: 0.94,
					minSummaryTokens: 180,
					maxHalvingSteps: 5,
				},
			})}`,
		);
		check("run.tighten-budget", sTighten.ok, `exit=${sTighten.exitCode}, budget=${args.budget}, heuristicRatio=${tightenedRatio}, middleNow=${currentMiddleTok}`);
		if (!sTighten.ok) throw new Error("tighten-budget failed");

		const sFold3 = await runStep("fold-3-halve", true, "/autobio fold --force");
		check("run.fold-3-halve", sFold3.ok, `exit=${sFold3.exitCode}`);
		if (!sFold3.ok) throw new Error("fold-3-halve failed");

		const afterHalve = readBranch();
		const state3 = latestState(afterHalve.branch);
		const idxMap3 = new Map(afterHalve.branch.map((e, i) => [e.id!, i]));
		const pinIdx3 = idxMap3.get(pinEntryId) ?? -1;
		const segs3 = state3?.segments ?? [];
		const preSegs3 = segs3.filter(s => (idxMap3.get(s.endEntryId) ?? Infinity) < pinIdx3);
		const postSegs3 = segs3.filter(s => (idxMap3.get(s.startEntryId) ?? -1) > pinIdx3);
		const crossPin3 = segs3.filter(s => {
			const a = idxMap3.get(s.startEntryId) ?? -1;
			const b = idxMap3.get(s.endEntryId) ?? -1;
			return a <= pinIdx3 && pinIdx3 <= b;
		});
		const preSegIds3 = new Set(preSegs3.map(s => s.id));
		const postL1SpanStart = Math.min(...postSegs2.filter(s => s.level === 1).map(s => idxMap3.get(s.startEntryId) ?? Infinity));
		const postL1SpanEnd = Math.max(...postSegs2.filter(s => s.level === 1).map(s => idxMap3.get(s.endEntryId) ?? -1));
		const postHigherSeg = postSegs3.find(s => {
			if (s.level < 2 || !Array.isArray(s.childIds) || s.childIds.length < 2) return false;
			if (!s.childIds.every(cid => !preSegIds3.has(cid))) return false;
			if (s.level === 2) return s.childIds.filter(cid => postL1BeforeHalve.includes(cid)).length >= 2;
			const a = idxMap3.get(s.startEntryId) ?? Infinity;
			const b = idxMap3.get(s.endEntryId) ?? -1;
			return a <= postL1SpanStart && b >= postL1SpanEnd;
		});
		const halvingAfter = state3?.stats.halvingCount ?? 0;
		check(
			"fold3.post-pin-halving-without-crossing-pin",
			halvingAfter > halvingBefore && Boolean(postHigherSeg) && crossPin3.length === 0 && preSegs3.length >= 1,
			`halvingCount=${halvingBefore}->${halvingAfter}, higher=${postHigherSeg ? `${postHigherSeg.id}(L${postHigherSeg.level}, children=[${postHigherSeg.childIds?.join(",")}])` : "none"}, cross=${crossPin3.length}`,
		);

		// Confirm origReadEntryId sits strictly inside a folded post-pin segment and post-4 stays verbatim.
		const origReadIdx = origReadEntryId ? (idxMap3.get(origReadEntryId) ?? -1) : -1;
		const origReadSeg = postSegs3.find(s => {
			const a = idxMap3.get(s.startEntryId) ?? -1;
			const b = idxMap3.get(s.endEntryId) ?? -1;
			return origReadIdx >= a && origReadIdx <= b;
		});
		const post4Entry = afterHalve.branch.find(
			e => e.type === "message" && e.message?.role === "toolResult" && textOfMsg(e.message.content).includes(needles.post4),
		);
		const lastPostSegEndIdx = postSegs3.length > 0 ? Math.max(...postSegs3.map(s => idxMap3.get(s.endEntryId) ?? -1)) : -1;
		const post4Verbatim = Boolean(post4Entry?.id && (idxMap3.get(post4Entry.id) ?? -1) > lastPostSegEndIdx);
		const preRecallAssistantsHadRawOnly = afterHalve.branch.some(
			e => e.type === "message" && e.message?.role === "assistant" && textOfMsg(e.message.content).includes(needles.rawOnlyVal),
		);
		check(
			"pre-phase4.folded-and-verbatim-ready",
			Boolean(origReadSeg) && post4Verbatim && !preRecallAssistantsHadRawOnly,
			`origReadSeg=${origReadSeg?.id ?? "none"}, post4Verbatim=${post4Verbatim}, preRecallLeakedRawOnly=${preRecallAssistantsHadRawOnly}`,
		);

		// Delete workspace docs from disk so Phase-4 recall MUST come from folded raw history.
		rmSync(join(canonicalWork, "pre"), { recursive: true, force: true });
		rmSync(join(canonicalWork, "post"), { recursive: true, force: true });

		const phase4StartBranchLen = afterHalve.branch.length;
		const sPhase4 = await runStep(
			"phase4-merge-recall",
			true,
			`The pre/ and post/ directories have been deleted from disk. Complete these three steps in order:
1. Call autobio_timeline to confirm your pinned marker and folded segments.
2. Call test_summarize_range with budgetTokens=450 and focus="Summarize only my post-fork shard investigations (Primary Identifiers and final shard-4 findings) in first person."
3. Recover the exact row-110 Checksum value for Slot \`${needles.rawOnlyKey}\` from your folded post/shard-1.md read using autobio_search (query "${needles.rawOnlyKey}") and then autobio_read on the matching entry ID.
In your final reply, report: (a) the status from test_summarize_range, and (b) the exact row-110 Checksum value for \`${needles.rawOnlyKey}\` verbatim.`,
		);
		check("run.phase4-merge-recall", sPhase4.ok, `exit=${sPhase4.exitCode}`);
		if (!sPhase4.ok) throw new Error("phase4-merge-recall failed");

		// ── Final Audit ──
		const finalStateSnap = readBranch();
		const finalBranch = finalStateSnap.branch;
		const phase4Entries = finalBranch.slice(phase4StartBranchLen);
		const finalState = latestState(finalBranch);
		const finalSegs = finalState?.segments ?? [];

		// 1. First Phase-4 final provider wire payload (verified via both fetch ledger AND before_provider_request).
		const phase4MainWire = ledger.records.filter(r => r.runLabel === "phase4-merge-recall" && r.kind === "main");
		const phase4Bpr = readSdkLog(sdkLogPath).filter(r => r.kind === "main_provider_request" && r.runLabel === "phase4-merge-recall");
		const firstPhase4Wire = phase4MainWire[0];
		if (!firstPhase4Wire || phase4Bpr.length === 0) {
			check("wire.first-phase4-captured", false, `wireMain=${phase4MainWire.length}, bpr=${phase4Bpr.length}`);
		} else {
			check("wire.first-phase4-captured", true, `wireId=${firstPhase4Wire.id}, bprCount=${phase4Bpr.length}`);
			const payload = JSON.parse(firstPhase4Wire.payloadJson) as { messages?: Array<{ role?: string; content?: unknown }> };
			const wireMsgs = payload.messages ?? [];
			const msgTexts = wireMsgs.map(m => (typeof m.content === "string" ? m.content : JSON.stringify(m.content ?? "")));
			const preSegWireIdx = msgTexts.findIndex(t => preSegs3.some(s => t.includes(`[Autobiographical Memory ${s.id}`)));
			const pinWireIdx = wireMsgs.findIndex((m, idx) =>
				m.role === "user" && msgTexts[idx]!.includes(needles.forkToken) && !msgTexts[idx]!.includes("[Autobiographical Memory"),
			);
			const postSegWireIdx = msgTexts.findIndex(t => postSegs3.some(s => t.includes(`[Autobiographical Memory ${s.id}`)));
			const rawOnlyAbsent = !firstPhase4Wire.payloadJson.includes(needles.rawOnlyVal);
			check(
				"wire.first-phase4-order-and-compression",
				preSegWireIdx >= 0 && pinWireIdx > preSegWireIdx && postSegWireIdx > pinWireIdx && rawOnlyAbsent,
				`preSegIdx=${preSegWireIdx}, pinMsgIdx=${pinWireIdx}, postSegIdx=${postSegWireIdx}, rawOnlyValAbsent=${rawOnlyAbsent}`,
			);
		}

		// 2. Summarize-range side-call wire inputs (identified independently via `<span_to_summarize`, NOT `<anchor_marker`!) + immediate snapshotGuard.
		const mergeToolResult = phase4Entries.find(
			e => e.type === "message" && e.message?.role === "toolResult" && e.message.toolName === "test_summarize_range",
		);
		let mergeRes: SummarizeRangeResult | undefined;
		let snapshotGuard:
			| {
					leafBefore: string | null;
					leafAfter: string | null;
					branchLenBefore: number;
					branchLenAfter: number;
					prefixUnchanged: boolean;
					autobioEntriesAdded: number;
					unexpectedEntriesAdded: number;
					stateUnchanged: boolean;
			  }
			| undefined;
		if (mergeToolResult?.message) {
			try {
				mergeRes = JSON.parse(textOfMsg(mergeToolResult.message.content)) as SummarizeRangeResult;
			} catch {}
			const details = (mergeToolResult.message as { details?: { snapshotGuard?: typeof snapshotGuard } }).details;
			snapshotGuard = details?.snapshotGuard;
		}
		check(
			"merge.ok-and-exact-segments",
			mergeRes?.status === "ok" &&
				mergeRes.fromEntryId === pinEntryId &&
				JSON.stringify(mergeRes.segmentIdsIncluded) === JSON.stringify(postSegs3.map(s => s.id)) &&
				(mergeRes.verbatimTurnsIncluded ?? 0) >= 2 &&
				(mergeRes.usage?.totalTokens ?? 0) > 0,
			`status=${mergeRes?.status}, from=${mergeRes?.fromEntryId}, segs=${JSON.stringify(mergeRes?.segmentIdsIncluded)} vs expected=${JSON.stringify(postSegs3.map(s => s.id))}, verbatim=${mergeRes?.verbatimTurnsIncluded}, tokens=${mergeRes?.usage?.totalTokens}`,
		);
		check(
			"merge.read-only-snapshot-guard",
			Boolean(snapshotGuard) &&
				snapshotGuard!.prefixUnchanged === true &&
				snapshotGuard!.autobioEntriesAdded === 0 &&
				snapshotGuard!.unexpectedEntriesAdded === 0 &&
				snapshotGuard!.stateUnchanged === true,
			`guard=${JSON.stringify(snapshotGuard)}`,
		);
		const phase4SideCalls = ledger.records.filter(r => r.runLabel === "phase4-merge-recall" && r.kind === "side");
		// Verify runRangeSummary excluded every pre-pin segment block, pre-pin turn tag, and pre-pin raw-only
		// fixture data (post-pin segments may legitimately refer to parent IDs from `<earlier_memories>` continuity).
		const mergeAudit = auditMergeWireCalls(phase4SideCalls, {
			forkToken: needles.forkToken,
			expectedPostSegmentIds: postSegs3.map(s => s.id),
			expectedPriorVerbatimToken: needles.post4,
			forbiddenPreTokens: [
				...preSegs3.map(s => `[Autobiographical Memory ${s.id}`),
				'<turn n="1">',
				'<turn n="2">',
				"PRE-A-R001",
				"PRE-B-R001",
				needles.preRawOnlyVal,
			],
		});
		check(
			"merge.side-call-inputs-verified",
			mergeAudit.allPassesAnchored &&
				mergeAudit.preLeaks.length === 0 &&
				mergeAudit.hasAllRenderedPostSegs &&
				mergeAudit.hasPriorVerbatimInSpan,
			`passes=${mergeAudit.passes}, allAnchored=${mergeAudit.allPassesAnchored}, preLeaks=${mergeAudit.preLeaks.join(",") || "none"}, renderedPostSegs=${mergeAudit.hasAllRenderedPostSegs}, hasPost4InSpan=${mergeAudit.hasPriorVerbatimInSpan}`,
		);
		if (mergeRes?.status === "ok") {
			const summary = mergeRes.summary ?? "";
			const hasFirstPerson = /\b(I|my|I've|I'd)\b/.test(summary);
			const postHits = [needles.post1, needles.post2, needles.post3, needles.post4].filter(n => summary.includes(n));
			const preLeaksOut = [needles.pre1, needles.pre2].filter(n => summary.includes(n));
			check(
				"merge.first-person-and-scoped-output",
				hasFirstPerson && postHits.length >= 2 && preLeaksOut.length === 0,
				`firstPerson=${hasFirstPerson}, postHits=${postHits.length}/4, preLeaks=${preLeaksOut.join(",") || "none"}, tokens=${mergeRes.summaryTokens}`,
			);
		}

		// 3. Phase-4-scoped timeline + raw-only folded recall provenance (ordered search -> read citing origReadEntryId in details.entries).
		const timelineHit = phase4Entries.some(
			e => e.type === "message" && e.message?.role === "toolResult" && e.message.toolName === "autobio_timeline" && textOfMsg(e.message.content).includes("## Pinned markers"),
		);
		check("timeline.shows-pinned-markers", timelineHit, `timelineShowedPins=${timelineHit}`);

		const rawOnlyAbsentFromMerge = !(mergeRes?.summary ?? "").includes(needles.rawOnlyVal);
		const phase4SearchIdx = phase4Entries.findIndex(e => {
			if (e.type !== "message" || e.message?.role !== "toolResult" || e.message.toolName !== "autobio_search" || e.message.isError) return false;
			if (!origReadEntryId) return false;
			const hits = (e.message as { details?: { hits?: Array<{ entryId?: string }> } }).details?.hits;
			return Array.isArray(hits) ? hits.some(h => h.entryId === origReadEntryId) : textOfMsg(e.message.content).includes(origReadEntryId);
		});
		const phase4ReadAfterSearch =
			phase4SearchIdx >= 0 && origReadEntryId
				? phase4Entries.slice(phase4SearchIdx + 1).find(e => {
						if (e.type !== "message" || e.message?.role !== "toolResult" || e.message.toolName !== "autobio_read" || e.message.isError) return false;
						const entries = (e.message as { details?: { entries?: Array<{ entryId?: string }> } }).details?.entries;
						return Array.isArray(entries) && entries.some(item => item.entryId === origReadEntryId) && textOfMsg(e.message.content).includes(needles.rawOnlyVal);
					})
				: undefined;
		const finalAssistant = phase4Entries.findLast(e => e.type === "message" && e.message?.role === "assistant");
		const finalReplyText = textOfMsg(finalAssistant?.message?.content);
		check(
			"recall.raw-only-provenance",
			rawOnlyAbsentFromMerge &&
				phase4SearchIdx >= 0 &&
				Boolean(phase4ReadAfterSearch) &&
				finalReplyText.includes(needles.rawOnlyVal),
			`absentFromMerge=${rawOnlyAbsentFromMerge}, phase4SearchIdx=${phase4SearchIdx}, readCitedOrigEntry=${Boolean(phase4ReadAfterSearch)}(${origReadEntryId}), replyQuoted=${finalReplyText.includes(needles.rawOnlyVal)}`,
		);

		// 4. Hard cumulative spend ledger audit (covers EVERY main + side dispatch!).
		const totalSpentUsd = ledger.spentUsd();
		const mainCount = ledger.records.filter(r => r.kind === "main").length;
		const sideCount = ledger.records.filter(r => r.kind === "side").length;
		const incompleteCount = ledger.records.filter(r => r.status !== "ok").length;
		check(
			"spend.cumulative-ledger-within-cap",
			totalSpentUsd > 0 &&
				totalSpentUsd <= args.maxUsd &&
				args.maxUsd <= MAX_ALLOWED_USD &&
				ledger.unsettledCount() === 0 &&
				ledger.refusedCount === 0 &&
				mainCount >= 6 &&
				sideCount >= 4,
			`totalUsd=$${totalSpentUsd.toFixed(4)} <= $${args.maxUsd}, main=${mainCount}, side=${sideCount}, unsettled=${ledger.unsettledCount()}, incomplete=${incompleteCount}, refused=${ledger.refusedCount}`,
		);

		const passed = checks.every(c => c.pass);
		const elapsedSec = ((performance.now() - started) / 1000).toFixed(1);
		const report = {
			ok: passed,
			model: `${args.model}:${args.thinking}`,
			endpoint: target.endpoint,
			hostVersion,
			elapsedSec: Number(elapsedSec),
			budgetTokens: args.budget,
			maxUsd: args.maxUsd,
			ledger: {
				totalSpentUsd,
				mainCalls: mainCount,
				sideCalls: sideCount,
				unsettledCount: ledger.unsettledCount(),
				incompleteCount,
				refusedCount: ledger.refusedCount,
			},
			mergeUsage: mergeRes?.usage ?? null,
			segments: finalSegs.map(s => ({
				id: s.id,
				level: s.level,
				startTurn: s.startTurn,
				endTurn: s.endTurn,
				rawTokens: s.rawTokens,
				summaryTokens: s.summaryTokens,
				childIds: s.childIds,
			})),
			checks,
			scratchDir: passed && !args.keepTmp ? null : tmp,
		};
		if (args.report) {
			mkdirSync(dirname(resolve(args.report)), { recursive: true });
			writeFileSync(args.report, `${JSON.stringify(report, null, 2)}\n`);
		}
		console.log(
			`\n${passed ? "PASS" : "FAIL"} paid-pins-merge (${elapsedSec}s, cumulative ledger=$${totalSpentUsd.toFixed(4)}/$${args.maxUsd}, main=${mainCount}, side=${sideCount})`,
		);
		for (const c of checks) {
			console.log(`  [${c.pass ? "OK" : "FAIL"}] ${c.id}: ${c.detail}`);
		}
		if (passed && !args.keepTmp) rmSync(tmp, { recursive: true, force: true });
		else console.log(`  kept scratch: ${tmp}`);
		return passed ? 0 : 1;
	} catch (error) {
		console.error(`FAIL paid-pins-merge: ${error instanceof Error ? error.message : String(error)}`);
		console.error(`  ledger spent=$${ledger.spentUsd().toFixed(4)}, kept scratch: ${tmp}`);
		return 1;
	} finally {
		activeTerminate?.("finally cleanup");
		if (activePgid !== undefined) killProcessGroup(activePgid, "SIGKILL");
		ledger.stop();
		process.removeListener("SIGINT", onSigInt);
		process.removeListener("SIGTERM", onSigTerm);
	}
}

if (import.meta.main) {
	let parsed: PaidPinsArgs;
	try {
		parsed = parseArgs(process.argv.slice(2));
	} catch (error) {
		console.error(`paid-pins-merge: ${error instanceof Error ? error.message : String(error)}\n\n${USAGE}`);
		process.exit(2);
	}
	if (parsed.help) {
		console.log(USAGE);
		process.exit(0);
	}
	process.exit(await runPaidPinsEval(parsed));
}
