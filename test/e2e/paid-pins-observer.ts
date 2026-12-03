// Test-only observer, spend-ledger gate, and strict fixture sandbox for opt-in paid evaluations
// (never loaded in production or CI).
//
// 1. Disables `globalThis.WebSocket` and wraps `globalThis.fetch` so ONLY POSTs to the single
//    pre-authorized fixed-rate HTTP chat-completions endpoint (`OMP_AUTOBIO_PAID_AUTHORIZED_TARGET`)
//    and parent ledger are permitted. Any other URL, HTTP method, non-default `service_tier`, or
//    unrecognized `body.model` fails closed before any bytes leave the process.
// 2. Reserves a defensible hard upper-bound cost in the parent cumulative ledger BEFORE sending
//    (1 byte/token input upper bound + full output maxTokens at worst applicable rates), records
//    the lossless wire JSON payload, and ONLY settles down to actual usage when BOTH terminal
//    completion AND terminal usage (either on the `finish_reason` frame itself or in a documented
//    post-finish empty-choices usage trailer followed by `[DONE]`, or non-stream JSON carrying both
//    `finish_reason` and `usage`) are observed without error. Partial pre-finish usage frames,
//    truncated streams, or ambiguous responses retain the FULL reservation.
// 3. Records `before_provider_request` and SDK `streamFn` `systemPrompt` blocks to `OMP_AUTOBIO_PAID_SDK_LOG`,
//    throwing on capture error.
// 4. Sandboxes `tool_call`: only exact allowlisted fixture files (`OMP_AUTOBIO_PAID_ALLOWED_FILES`)
//    for `read` (no `~`, leading `/`, `..`, `://`, symlinks, or nonexistent files) plus `autobio_*`
//    and `test_summarize_range`.

import { appendFileSync, existsSync, realpathSync, statSync } from "node:fs";
import { join } from "node:path";
import type { AgentSession, ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import { AgentRegistry, MAIN_AGENT_ID } from "@oh-my-pi/pi-coding-agent";

const NATIVE_FETCH = globalThis.fetch;

const LEDGER_URL = process.env.OMP_AUTOBIO_PAID_LEDGER_URL?.trim() ?? "";
const LEDGER_TOKEN = process.env.OMP_AUTOBIO_PAID_LEDGER_TOKEN?.trim() ?? "";
const RUN_LABEL = process.env.OMP_AUTOBIO_PAID_RUN_LABEL?.trim() ?? "unknown";
const SDK_LOG_PATH = process.env.OMP_AUTOBIO_PAID_SDK_LOG?.trim() ?? "";
const WORK_DIR_RAW = process.env.OMP_AUTOBIO_PAID_WORK_DIR?.trim() ?? "";
const WORK_DIR_REAL = WORK_DIR_RAW && existsSync(WORK_DIR_RAW) ? realpathSync(WORK_DIR_RAW) : "";

export interface AuthorizedTarget {
	key: string;
	id: string;
	endpoint: string;
	contextWindow: number;
	maxTokens: number;
	cost: { input: number; output: number; cacheRead: number; cacheWrite: number };
}

function parseAuthorizedTarget(): AuthorizedTarget | undefined {
	const raw = process.env.OMP_AUTOBIO_PAID_AUTHORIZED_TARGET?.trim();
	if (!raw) return undefined;
	const parsed = JSON.parse(raw) as AuthorizedTarget;
	if (
		!parsed ||
		typeof parsed.id !== "string" ||
		!parsed.id ||
		typeof parsed.endpoint !== "string" ||
		!/^https?:\/\//.test(parsed.endpoint) ||
		!(parsed.maxTokens > 0) ||
		!parsed.cost ||
		![parsed.cost.input, parsed.cost.output, parsed.cost.cacheRead, parsed.cost.cacheWrite].every(
			n => typeof n === "number" && Number.isFinite(n) && n >= 0,
		) ||
		!(parsed.cost.input > 0 || parsed.cost.output > 0)
	) {
		throw new Error("paid-pins-observer: invalid OMP_AUTOBIO_PAID_AUTHORIZED_TARGET");
	}
	return parsed;
}

function parseAllowedFiles(): Set<string> | undefined {
	const raw = process.env.OMP_AUTOBIO_PAID_ALLOWED_FILES?.trim();
	if (!raw) return undefined;
	const list = JSON.parse(raw);
	if (!Array.isArray(list) || !list.every(item => typeof item === "string" && item.length > 0)) {
		throw new Error("paid-pins-observer: invalid OMP_AUTOBIO_PAID_ALLOWED_FILES");
	}
	return new Set(list);
}

const AUTHORIZED_TARGET = parseAuthorizedTarget();
const ALLOWED_FILES = parseAllowedFiles();

const ALLOWED_EXTENSION_TOOLS = new Set([
	"autobio_profile",
	"autobio_timeline",
	"autobio_search",
	"autobio_read",
	"autobio_scout",
	"autobio_fold",
	"test_summarize_range",
]);

let sdkSeq = 0;
let mainSeq = 0;
const pendingSettlements = new Set<Promise<void>>();

function writeSdkLog(record: Record<string, unknown>): void {
	if (!SDK_LOG_PATH) return;
	appendFileSync(SDK_LOG_PATH, `${JSON.stringify({ ts: Date.now(), runLabel: RUN_LABEL, ...record })}\n`);
}

async function ledgerPost(path: string, body: Record<string, unknown>): Promise<Record<string, unknown>> {
	const res = await NATIVE_FETCH(`${LEDGER_URL}${path}`, {
		method: "POST",
		headers: {
			"content-type": "application/json",
			authorization: `Bearer ${LEDGER_TOKEN}`,
		},
		body: JSON.stringify(body),
	});
	const text = await res.text();
	let parsed: Record<string, unknown> = {};
	try {
		parsed = JSON.parse(text) as Record<string, unknown>;
	} catch {
		parsed = { raw: text };
	}
	if (!res.ok) {
		throw new Error(`paid-pins ledger ${path} failed (${res.status}): ${String(parsed.reason ?? text)}`);
	}
	return parsed;
}

export interface ParsedUsage {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	reportedCostUsd?: number;
}

export interface UsageFinalityResult {
	trustworthy: boolean;
	usage?: ParsedUsage;
	sawFinishReason: boolean;
	sawDone: boolean;
	sawNonTerminalUsage: boolean;
}

function isObject(v: unknown): v is Record<string, unknown> {
	return Boolean(v && typeof v === "object" && !Array.isArray(v));
}

function nonNegNum(v: unknown): number | undefined {
	return typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : undefined;
}

/**
 * Extracts OpenAI / DeepSeek chat-completions usage counters from `obj.usage` only.
 * Mirrors `pi-ai`'s `parseChunkUsage` cache-hit/cache-miss handling and captures optional
 * gateway-reported dollar cost so settlement never underreports a provider-billed charge.
 */
function firstPositiveNumber(...values: Array<number | undefined>): number {
	for (const v of values) {
		if (v !== undefined && v > 0) return v;
	}
	return 0;
}

export function extractOpenAiUsage(obj: unknown): ParsedUsage | undefined {
	if (!isObject(obj) || !isObject(obj.usage)) return undefined;
	const u = obj.usage;
	const totalIn = nonNegNum(u.prompt_tokens);
	const out = nonNegNum(u.completion_tokens);
	if (totalIn === undefined || out === undefined) return undefined;

	const details = isObject(u.prompt_tokens_details) ? u.prompt_tokens_details : undefined;
	const topCachedTokens = nonNegNum(u.cached_tokens);
	const dsCacheHit = nonNegNum(u.prompt_cache_hit_tokens);
	const dsCacheMiss = nonNegNum(u.prompt_cache_miss_tokens);
	const cachedFromDetails = nonNegNum(details?.cached_tokens);
	const cachedContentTokenCount = nonNegNum(u.cachedContentTokenCount);

	// Reject conflicting positive cache-read fields or inconsistent DeepSeek hit+miss totals fail-closed.
	const positiveCacheReads = [topCachedTokens, dsCacheHit, cachedFromDetails, cachedContentTokenCount].filter(
		(v): v is number => v !== undefined && v > 0,
	);
	if (positiveCacheReads.length > 1 && new Set(positiveCacheReads).size > 1) return undefined;
	if (dsCacheHit !== undefined && dsCacheMiss !== undefined && dsCacheHit + dsCacheMiss !== totalIn) return undefined;

	// Mirror pi-ai's parseChunkUsage + calculateOpenAIUsageAccounting: take first positive cache-read count
	// (never let an explicit 0 compatibility field mask a positive hit counter) and compute input from prompt remainder.
	const cacheRead = firstPositiveNumber(topCachedTokens, dsCacheHit, cachedFromDetails, cachedContentTokenCount);
	const explicitCacheWrite = nonNegNum(u.cache_creation_input_tokens) ?? nonNegNum(details?.cache_write_tokens);
	const isDeepSeekUsage =
		dsCacheHit !== undefined &&
		dsCacheMiss !== undefined &&
		explicitCacheWrite === undefined &&
		dsCacheMiss > 0;
	const cacheWrite = isDeepSeekUsage ? 0 : (explicitCacheWrite ?? 0);
	if (cacheRead + cacheWrite > totalIn) return undefined;
	const uncachedIn = totalIn - cacheRead - cacheWrite;
	if (uncachedIn + cacheRead + cacheWrite !== totalIn) return undefined;

	let reportedCostUsd = nonNegNum(u.cost);
	if (u.is_byok === true && isObject(u.cost_details)) {
		const upstream = nonNegNum(u.cost_details.upstream_inference_cost);
		if (upstream !== undefined) reportedCostUsd = (reportedCostUsd ?? 0) + upstream;
	}
	return {
		input: uncachedIn,
		output: out,
		cacheRead,
		cacheWrite,
		...(reportedCostUsd !== undefined ? { reportedCostUsd } : {}),
	};
}
export function computeUsd(usage: ParsedUsage, cost: AuthorizedTarget["cost"]): number {
	const tokenUsd =
		(usage.input * cost.input +
			usage.output * cost.output +
			usage.cacheRead * cost.cacheRead +
			usage.cacheWrite * cost.cacheWrite) /
		1_000_000;
	return usage.reportedCostUsd !== undefined ? Math.max(tokenUsd, usage.reportedCostUsd) : tokenUsd;
}

function choicesHaveFinishReason(choices: unknown[]): boolean {
	return choices.some(c => isObject(c) && typeof c.finish_reason === "string" && c.finish_reason.length > 0);
}

/**
 * Stateful OpenAI SSE finality tracker. Only accepts usage when it arrives either:
 * (a) on a terminal frame carrying a non-empty `choices[i].finish_reason`, OR
 * (b) on a documented post-finish empty-choices usage trailer (`choices: []`) after `finish_reason` was observed.
 * Intermediate/partial usage frames before `finish_reason`, or streams missing `[DONE]`, never settle.
 */
export function createOpenAiSseFinalityTracker(): {
	consumeData(raw: string): void;
	finish(): UsageFinalityResult;
} {
	let sawFinishReason = false;
	let sawDone = false;
	let sawNonTerminalUsage = false;
	let invalidatedUsage = false;
	let finalUsage: ParsedUsage | undefined;

	const consumeData = (raw: string): void => {
		const trimmed = raw.trim();
		if (!trimmed) return;
		if (trimmed === "[DONE]") {
			sawDone = true;
			return;
		}
		let obj: unknown;
		try {
			obj = JSON.parse(trimmed);
		} catch {
			return;
		}
		if (!isObject(obj)) return;
		const hasChoicesArray = Array.isArray(obj.choices);
		const choices: unknown[] = hasChoicesArray ? (obj.choices as unknown[]) : [];
		const hasFinish = hasChoicesArray && choicesHaveFinishReason(choices);
		if (hasFinish) sawFinishReason = true;
		const hasExplicitUsage = obj.usage !== undefined && obj.usage !== null;
		if (!hasExplicitUsage) return;
		const qualifiesAsFinal = hasFinish || (sawFinishReason && hasChoicesArray && choices.length === 0);
		const u = extractOpenAiUsage(obj);
		if (!u) {
			// A qualifying terminal or post-finish trailer frame carrying an explicit malformed/incongruent usage
			// payload invalidates any earlier usage so settlement fails closed and retains the full reservation.
			if (qualifiesAsFinal) {
				invalidatedUsage = true;
				finalUsage = undefined;
			}
			return;
		}
		if (qualifiesAsFinal) {
			if (!invalidatedUsage) finalUsage = u;
		} else {
			sawNonTerminalUsage = true;
		}
	};

	return {
		consumeData,
		finish: () => {
			const trustworthy = Boolean(!invalidatedUsage && sawFinishReason && sawDone && finalUsage);
			return {
				trustworthy,
				usage: trustworthy ? finalUsage : undefined,
				sawFinishReason,
				sawDone,
				sawNonTerminalUsage,
			};
		},
	};
}

/** Pure helper for deterministic unit tests of SSE stream usage finality. */
export function parseTerminalOpenAiStreamUsage(sseText: string): UsageFinalityResult {
	const tracker = createOpenAiSseFinalityTracker();
	for (const line of sseText.split("\n")) {
		const t = line.trim();
		if (t.startsWith("data:")) tracker.consumeData(t.slice(5));
	}
	return tracker.finish();
}

/** Non-stream JSON finality parser: requires BOTH a non-empty `choices[i].finish_reason` AND valid `usage`. */
export function parseTerminalOpenAiJsonUsage(jsonText: string): UsageFinalityResult {
	let obj: unknown;
	try {
		obj = JSON.parse(jsonText);
	} catch {
		return { trustworthy: false, sawFinishReason: false, sawDone: false, sawNonTerminalUsage: false };
	}
	if (!isObject(obj)) {
		return { trustworthy: false, sawFinishReason: false, sawDone: false, sawNonTerminalUsage: false };
	}
	const choices = Array.isArray(obj.choices) ? obj.choices : [];
	const sawFinishReason = choicesHaveFinishReason(choices);
	const usage = extractOpenAiUsage(obj);
	const trustworthy = Boolean(sawFinishReason && usage);
	return {
		trustworthy,
		usage: trustworthy ? usage : undefined,
		sawFinishReason,
		sawDone: sawFinishReason,
		sawNonTerminalUsage: Boolean(!sawFinishReason && usage),
	};
}

async function readBodyText(input: RequestInfo | URL, init?: RequestInit): Promise<string> {
	const headers = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined));
	const isGzip = (headers.get("content-encoding") ?? "").toLowerCase().includes("gzip");
	const decodeBytes = (bytes: Uint8Array): string => {
		const plain = isGzip ? Bun.gunzipSync(new Uint8Array(bytes)) : bytes;
		return new TextDecoder().decode(plain);
	};
	if (init?.body !== undefined && init.body !== null) {
		if (typeof init.body === "string") return init.body;
		if (init.body instanceof Uint8Array) return decodeBytes(init.body);
		if (init.body instanceof ArrayBuffer) return decodeBytes(new Uint8Array(init.body));
		if (ArrayBuffer.isView(init.body)) {
			return decodeBytes(new Uint8Array(init.body.buffer, init.body.byteOffset, init.body.byteLength));
		}
		const ab = await new Response(init.body as BodyInit).arrayBuffer();
		return decodeBytes(new Uint8Array(ab));
	}
	if (input instanceof Request) {
		const ab = await input.clone().arrayBuffer();
		return decodeBytes(new Uint8Array(ab));
	}
	return "";
}

function installNetworkGate(): void {
	if (!LEDGER_URL) return;
	if (!AUTHORIZED_TARGET) {
		throw new Error("paid-pins-observer: OMP_AUTOBIO_PAID_AUTHORIZED_TARGET is required when ledger is active");
	}
	const target = AUTHORIZED_TARGET;
	const ledgerOrigin = new URL(LEDGER_URL).origin;

	// Defense-in-depth: block WebSocket transports so no provider can bypass the HTTP spend ledger.
	(globalThis as unknown as { WebSocket: unknown }).WebSocket = class DisabledWebSocket {
		constructor(url: unknown) {
			throw new Error(`paid-pins-observer refused WebSocket connection to ${String(url)}`);
		}
	};

	globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
		const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
		let origin = "";
		try {
			origin = new URL(url).origin;
		} catch {
			throw new Error(`paid-pins-observer refused malformed URL "${url}"`);
		}
		if (origin === ledgerOrigin) {
			return NATIVE_FETCH(input, init);
		}
		const method = (init?.method ?? (input instanceof Request ? input.method : "GET")).toUpperCase();
		if (method !== "POST" || url !== target.endpoint) {
			throw new Error(`paid-pins-observer refused unauthorized request: ${method} ${url} (only POST ${target.endpoint} is permitted)`);
		}

		const bodyText = await readBodyText(input, init);
		let parsed: Record<string, unknown>;
		try {
			parsed = JSON.parse(bodyText) as Record<string, unknown>;
		} catch {
			throw new Error(`paid-pins-observer refused non-JSON POST to ${url}`);
		}
		// Never fall back to another model's price or allow non-default service_tier multipliers.
		const wireModelId = typeof parsed.model === "string" ? parsed.model : "";
		if (wireModelId !== target.id) {
			throw new Error(`paid-pins-observer refused model "${wireModelId || "(none)"}": only "${target.id}" is authorized`);
		}
		if (parsed.service_tier !== undefined && parsed.service_tier !== "default") {
			throw new Error(`paid-pins-observer refused non-default service_tier "${String(parsed.service_tier)}"`);
		}

		// Parent ledger independently recomputes and enforces the defensible hard upper-bound reservation
		// (1 byte/token input + full maxTokens output at worst applicable rates) before admitting the request.
		const hasTools = Array.isArray(parsed.tools) && parsed.tools.length > 0;
		const reserveRes = await ledgerPost("/reserve", {
			runLabel: RUN_LABEL,
			url,
			modelId: wireModelId,
			kind: hasTools ? "main" : "side",
			payloadJson: bodyText,
		});
		const requestId = Number(reserveRes.id);
		const reservedUsd = Number(reserveRes.reservedUsd);

		let response: Response;
		try {
			response = await NATIVE_FETCH(input, init);
		} catch (error) {
			// Ambiguous transport/network error may have already incurred full input+output billing: retain full reservation.
			await ledgerPost("/settle", {
				id: requestId,
				status: "transport-error",
				retainFullReservation: true,
				error: error instanceof Error ? error.message : String(error),
			}).catch(() => {});
			throw error;
		}

		if (!response.ok || !response.body) {
			await ledgerPost("/settle", {
				id: requestId,
				status: response.ok ? "empty-body" : `http-${response.status}`,
				retainFullReservation: true,
			}).catch(() => {});
			return response;
		}

		const contentType = response.headers.get("content-type") ?? "";
		const [forCaller, forMeter] = response.body.tee();
		const settlePromise = (async () => {
			let finality: UsageFinalityResult = {
				trustworthy: false,
				sawFinishReason: false,
				sawDone: false,
				sawNonTerminalUsage: false,
			};
			let parseError: string | undefined;
			try {
				const reader = forMeter.getReader();
				const decoder = new TextDecoder();
				let buf = "";
				if (contentType.includes("text/event-stream")) {
					const tracker = createOpenAiSseFinalityTracker();
					for (;;) {
						const { done, value } = await reader.read();
						if (done) break;
						buf += decoder.decode(value, { stream: true });
						let nl: number;
						while ((nl = buf.indexOf("\n")) >= 0) {
							const line = buf.slice(0, nl).trim();
							buf = buf.slice(nl + 1);
							if (line.startsWith("data:")) tracker.consumeData(line.slice(5));
						}
					}
					buf += decoder.decode();
					for (const line of buf.split("\n")) {
						const t = line.trim();
						if (t.startsWith("data:")) tracker.consumeData(t.slice(5));
					}
					finality = tracker.finish();
				} else {
					for (;;) {
						const { done, value } = await reader.read();
						if (done) break;
						buf += decoder.decode(value, { stream: true });
					}
					buf += decoder.decode();
					finality = parseTerminalOpenAiJsonUsage(buf);
				}
			} catch (error) {
				parseError = error instanceof Error ? error.message : String(error);
			}

			// Settle to actual usage ONLY when terminal completion AND terminal usage were observed without error;
			// partial/early usage frames, truncated streams, or missing finish_reason retain the FULL reservation.
			const trustworthy = Boolean(!parseError && finality.trustworthy && finality.usage);
			const actualUsd = trustworthy && finality.usage ? computeUsd(finality.usage, target.cost) : reservedUsd;
			await ledgerPost("/settle", {
				id: requestId,
				status: trustworthy ? "ok" : parseError ? "stream-error" : "incomplete-usage",
				retainFullReservation: !trustworthy,
				actualUsd,
				usage: trustworthy ? finality.usage : null,
				error: parseError,
			}).catch(() => {});
		})();

		pendingSettlements.add(settlePromise);
		void settlePromise.finally(() => pendingSettlements.delete(settlePromise));

		return new Response(forCaller, {
			status: response.status,
			statusText: response.statusText,
			headers: response.headers,
		});
	}) as typeof fetch;
}

function stripReadSelector(rawPath: string): string {
	return rawPath.replace(/:(?:raw|(?:\d+(?:[-+]\d*)?(?:,\d+(?:[-+]\d*)?)*)|-\d+)(?::raw)?$/i, "");
}

function isAllowedFixtureRead(rawPath: string): boolean {
	if (!WORK_DIR_REAL || !ALLOWED_FILES) return false;
	const trimmed = rawPath.trim();
	// Reject empty, URI schemes, home expansion (`~`), absolute paths, parent traversal, or `./` normalization tricks.
	if (!trimmed || trimmed.includes("://") || trimmed.startsWith("~") || trimmed.startsWith("/") || trimmed.includes("\\")) {
		return false;
	}
	const clean = stripReadSelector(trimmed);
	if (!ALLOWED_FILES.has(clean)) return false;
	const expected = join(WORK_DIR_REAL, clean);
	try {
		if (!existsSync(expected) || !statSync(expected).isFile()) return false;
		return realpathSync(expected) === expected;
	} catch {
		return false;
	}
}

installNetworkGate();

export default function paidPinsObserver(pi: ExtensionAPI): void {
	let hookedStream = false;

	const attachStreamObserver = (): void => {
		if (hookedStream || !SDK_LOG_PATH) return;
		const main = AgentRegistry.global().get(MAIN_AGENT_ID)?.session as AgentSession | undefined;
		const agent = main?.agent;
		if (!agent || typeof agent.streamFn !== "function") return;
		hookedStream = true;
		const orig = agent.streamFn;
		agent.streamFn = (model, context, options) => {
			writeSdkLog({
				kind: "sdk_context",
				sdkSeq: ++sdkSeq,
				model: `${model.provider}/${model.id}`,
				systemPromptBlocks: Array.isArray(context.systemPrompt) ? context.systemPrompt : [],
				toolNames: (context.tools ?? []).map(t => t.name),
			});
			return orig(model, context, options);
		};
	};

	pi.on("session_start", () => attachStreamObserver());
	pi.on("before_agent_start", () => attachStreamObserver());

	pi.on("before_provider_request", (event, ctx) => {
		writeSdkLog({
			kind: "main_provider_request",
			mainSeq: ++mainSeq,
			model: ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "",
			payloadJson: JSON.stringify(event.payload ?? null),
		});
	});

	pi.on("tool_call", event => {
		if (!WORK_DIR_REAL || !ALLOWED_FILES) return;
		const name = event.toolName;
		if (ALLOWED_EXTENSION_TOOLS.has(name)) return;
		if (name === "read") {
			const input = event.input as { path?: unknown } | undefined;
			const target = typeof input?.path === "string" ? input.path : "";
			if (isAllowedFixtureRead(target)) return;
			return {
				block: true,
				reason: `paid-pins sandbox: read path "${target}" is not in the fixed fixture allowlist`,
			};
		}
		return {
			block: true,
			reason: `paid-pins sandbox: tool "${name}" is disabled for this evaluation`,
		};
	});

	pi.on("session_shutdown", async () => {
		if (pendingSettlements.size === 0) return;
		await Promise.race([
			Promise.allSettled([...pendingSettlements]),
			new Promise<void>(resolve => setTimeout(resolve, 5_000)),
		]);
	});
}
