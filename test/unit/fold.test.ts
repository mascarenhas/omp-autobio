import { describe, expect, test } from "bun:test";
import { type AssistantMessage, type Context, type Effort, type Model, type SimpleStreamOptions, streamSimple } from "@oh-my-pi/pi-ai";
import { getBundledModel } from "@oh-my-pi/pi-catalog/models";
import { compileContextView, estimateMemorySegmentTokens } from "../../src/align.ts";
import { type BranchEntryLike, buildActiveBranchSnapshot, countTokensExact, createEmptyAutobioState, isValidAutobioState } from "../../src/branch.ts";
import { DEFAULT_PROFILE_CONFIG } from "../../src/config.ts";
import { ARCHIVE_ANCHOR_ENTRY_TYPE, AUTOBIO_PIN_CUSTOM_TYPE, STATE_ENTRY_TYPE } from "../../src/env.ts";
import {
	type CompleteFn,
	type FoldContextDeps,
	type LiveFoldView,
	runTransactionalFold,
	SingleFlightFoldController,
} from "../../src/fold.ts";
import type { AutobioProfileConfig, AutobioStateV1, EffectiveBudgets, FoldSegment } from "../../src/types.ts";

const T0 = 1_796_000_000_000;
const MODEL = { id: "m1", provider: "test", api: "openai-completions", maxTokens: 8_000, contextWindow: 100_000 } as unknown as Model;
const OTHER_MODEL = { ...MODEL } as Model;
/** Incompressible text: about 12,350 tokens in 28,700 characters. */
const ROWS = Array.from({ length: 1_500 }, (_, index) => `row ${index} value ${(index * 7919) % 10007}`).join("\n");
const BIG_TOOL_OUTPUT = `RESULT-HEAD\n${ROWS}`;
const GIANT_PROSE = `GIANT ${ROWS}\n${ROWS}`;

interface TurnSpec {
	id: string;
	/** Text of the user prompt (default: ~500 tokens of filler tagged with the turn id). */
	user?: string;
	/** Text of the tool result (default: a short line). */
	toolOutput?: string;
}

/** One turn unit of four entries `<id>a..d`: user, assistant tool call, tool result, assistant answer. */
function turnEntries(spec: TurnSpec, index: number): BranchEntryLike[] {
	const ts = T0 + index * 60_000;
	const iso = new Date(ts).toISOString();
	const callId = `call-${spec.id}`;
	const message = (suffix: string, body: Record<string, unknown>) => ({
		type: "message",
		id: `${spec.id}${suffix}`,
		timestamp: iso,
		message: { ...body, timestamp: ts },
	});
	return [
		message("a", { role: "user", content: spec.user ?? `CANARY-${spec.id} ${"lorem ipsum ".repeat(170)}` }),
		message("b", {
			role: "assistant",
			content: [{ type: "toolCall", id: callId, name: "bash", arguments: { command: `make ${spec.id}` } }],
			stopReason: "toolUse",
		}),
		message("c", {
			role: "toolResult",
			toolCallId: callId,
			toolName: "bash",
			content: [{ type: "text", text: spec.toolOutput ?? `built ${spec.id}` }],
			isError: false,
		}),
		message("d", { role: "assistant", content: [{ type: "text", text: `finished ${spec.id}` }], stopReason: "stop" }),
	];
}

function branchOf(...specs: Array<string | TurnSpec>): BranchEntryLike[] {
	return specs.flatMap((spec, index) => turnEntries(typeof spec === "string" ? { id: spec } : spec, index));
}

function stateEntry(id: string, state: AutobioStateV1): BranchEntryLike {
	return { type: "custom", id, timestamp: new Date(T0).toISOString(), customType: STATE_ENTRY_TYPE, data: state } as BranchEntryLike;
}

/** A seeded segment over whole turns `fromId..toId`, padded so its active-model token cost matches `summaryTokens`. */
function seededSegment(id: string, level: number, fromId: string, toId: string, turn: number, summary: string, summaryTokens: number): FoldSegment {
	const make = (text: string): FoldSegment => ({
		id,
		level,
		startEntryId: `${fromId}a`,
		endEntryId: `${toId}d`,
		startTurn: turn,
		endTurn: turn,
		startTimestamp: T0,
		endTimestamp: T0,
		rawTokens: 20_000,
		summaryTokens,
		toolsUsed: ["bash"],
		authoredByModel: "test/m1",
		summary: text,
		createdAt: T0,
	});
	const base = make(summary);
	if (estimateMemorySegmentTokens(base, MODEL) >= summaryTokens) return base;
	let lo = 0;
	let hi = summaryTokens * 2;
	while (lo < hi) {
		const mid = (lo + hi) >> 1;
		if (estimateMemorySegmentTokens(make(`${summary}${" a".repeat(mid)}`), MODEL) < summaryTokens) lo = mid + 1;
		else hi = mid;
	}
	return make(`${summary}${" a".repeat(lo)}`);
}

function budgetsOf(overrides: Partial<EffectiveBudgets> = {}): EffectiveBudgets {
	return {
		windowTokens: 100_000,
		effectiveBudget: 100_000,
		fixedOverheadTokens: 0,
		headConvTargetTokens: 0,
		// A zero Tail target keeps exactly the newest turn verbatim.
		tailTargetTokens: 0,
		middleBudgetTokens: 50_000,
		softThresholdTokens: 70_000,
		autoThresholdTokens: 80_000,
		hardThresholdTokens: 90_000,
		targetTokens: 55_000,
		...overrides,
	};
}

function reply(text: string, extra: Partial<AssistantMessage> = {}): AssistantMessage {
	return { role: "assistant", content: [{ type: "text", text }], model: "m1", stopReason: "stop", timestamp: 0, ...extra } as AssistantMessage;
}

interface Call {
	model: Model;
	context: Context;
	options: SimpleStreamOptions;
	text: string;
}

interface Harness {
	deps: FoldContextDeps;
	/** Every request handed to the provider layer, dispatched or not. */
	calls: Call[];
	/** Requests that got past `beforeDispatch`, i.e. whose bytes would have left the process. */
	dispatched: number;
	branch: BranchEntryLike[];
	live: { generation: number; model: Model | undefined; secrets: boolean };
}

/** Exact input tokens of a recorded request, counted the way the engine admits it (two 8-token envelopes). */
function exactRequestTokens(call: Call): number {
	let tokens = 16;
	for (const part of call.context.systemPrompt ?? []) tokens += countTokensExact(part, MODEL);
	for (const message of call.context.messages) tokens += countTokensExact(String(message.content), MODEL);
	return tokens;
}

function harness(
	branch: BranchEntryLike[],
	options: {
		respond?: (call: Call, index: number) => AssistantMessage | Promise<AssistantMessage>;
		config?: Partial<AutobioProfileConfig>;
		budgets?: Partial<EffectiveBudgets>;
		note?: string;
		/** Runs when the engine resolves credentials for a request: after its own pre-call checks, before dispatch. */
		onResolveKey?: (callIndex: number) => void;
		now?: () => number;
	} = {},
): Harness {
	const calls: Call[] = [];
	const live = { generation: 7, model: MODEL as Model | undefined, secrets: false };
	// Mirrors the host: `beforeDispatch` runs last, and a throw there means nothing is sent.
	const completeFn: CompleteFn = async (model, context, streamOptions) => {
		const call: Call = {
			model,
			context,
			options: streamOptions ?? {},
			text: [...(context.systemPrompt ?? []), ...context.messages.map(message => (typeof message.content === "string" ? message.content : ""))].join("\n"),
		};
		calls.push(call);
		streamOptions?.beforeDispatch?.();
		result.dispatched++;
		return options.respond ? options.respond(call, calls.length - 1) : reply(`MEMORY-${calls.length} I worked through it.`);
	};
	const result: Harness = {
		calls,
		dispatched: 0,
		branch,
		live,
		deps: {
			sessionId: "sess",
			sessionGeneration: live.generation,
			getSessionGeneration: () => live.generation,
			getModel: () => live.model,
			getSnapshot: () => buildActiveBranchSnapshot(result.branch),
			config: { ...DEFAULT_PROFILE_CONFIG, minSummaryTokens: 20, ...options.config },
			budgets: budgetsOf(options.budgets),
			isSecretsEnabled: () => live.secrets,
			getApiKeyResolver: (model, sessionId) => {
				options.onResolveKey?.(calls.length);
				return `key:${model.id}:${sessionId}`;
			},
			completeFn,
			note: options.note,
			now: options.now ?? (() => T0 + 999),
		},
	};
	return result;
}

describe("runTransactionalFold guards", () => {
	test("fails closed without calling the model when secrets are on, no model is active, or the transport is unsupported", async () => {
		const secrets = harness(branchOf("t1", "t2", "t3"));
		secrets.live.secrets = true;
		expect((await runTransactionalFold(secrets.deps)).status).toBe("blocked");

		const noModel = harness(branchOf("t1", "t2", "t3"));
		noModel.live.model = undefined;
		expect((await runTransactionalFold(noModel.deps)).status).toBe("blocked");

		const cursor = harness(branchOf("t1", "t2", "t3"));
		cursor.live.model = { ...MODEL, api: "cursor-agent", provider: "cursor" } as unknown as Model;
		const blocked = await runTransactionalFold(cursor.deps);
		expect(blocked.status).toBe("blocked");
		expect(blocked.state).toBeUndefined();
		expect(secrets.calls.length + noModel.calls.length + cursor.calls.length).toBe(0);
	});

	test("is a noop when only the Tail exists and the Middle fits its budget", async () => {
		const h = harness(branchOf("t1"));
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("noop");
		expect(h.calls).toHaveLength(0);
	});
});

describe("L1 folding", () => {
	test("folds the unfolded Middle in one same-model, tool-less call and proposes a committed state", async () => {
		const seeded: AutobioStateV1 = { ...createEmptyAutobioState(), prefixCommitLeafEntryId: "t1d", lastSystemPromptDigest: "digest-1", prefixGeneration: 4 };
		const h = harness([...branchOf("t1", "t2", "t3", "t4"), stateEntry("s0", seeded)], { note: "NOTE-CANARY resume with the retry path" });
		const abort = new AbortController();
		const result = await runTransactionalFold({ ...h.deps, signal: abort.signal });

		expect(result.status).toBe("folded");
		expect(h.calls).toHaveLength(1);
		const call = h.calls[0]!;
		expect(call.model).toBe(MODEL);
		expect(call.context.tools).toEqual([]);
		expect(call.options.apiKey).toBe("key:m1:sess");
		expect(call.options.sessionId).toBe("sess:autobio-fold:1");
		expect(call.options.signal).toBe(abort.signal);

		// Zero hindsight: the slice is there; the Tail and the rollover note are not.
		expect(call.text).toContain("CANARY-t1");
		expect(call.text).toContain("CANARY-t3");
		expect(call.text).not.toContain("CANARY-t4");
		expect(call.text).not.toContain("NOTE-CANARY");

		const state = result.state!;
		expect(state.segments).toHaveLength(1);
		const segment = state.segments[0]!;
		expect(segment).toMatchObject({
			id: "L1-001",
			level: 1,
			startEntryId: "t1a",
			endEntryId: "t3d",
			startTurn: 1,
			endTurn: 3,
			toolsUsed: ["bash"],
			authoredByModel: "test/m1",
			summary: "MEMORY-1 I worked through it.",
		});
		expect(segment.summaryTokens).toBe(estimateMemorySegmentTokens(segment));
		expect(segment.summaryTokens).toBeLessThan(segment.rawTokens);
		expect(result.addedSegments).toEqual([segment]);
		expect(state.nextSeq).toBe(2);
		expect(state.headEndEntryId).toBeNull();
		expect(state.commitLeafEntryId).toBe("s0");
		expect(state.prefixCommitLeafEntryId).toBe("t1d");
		expect(state.lastSystemPromptDigest).toBe("digest-1");
		expect(state.prefixGeneration).toBe(5);
		expect(state.lastRolloverNote).toEqual({ text: "NOTE-CANARY resume with the retry path", createdAt: T0 + 999, afterEntryId: "s0" });
		expect(state.stats.foldCount).toBe(1);
		expect(result.tokensAfter!).toBeLessThan(result.tokensBefore!);
		expect(state.stats.lastFoldTokensAfter).toBe(result.tokensAfter!);
	});

	test("locks the Head on the first fold and shows it to the fold as opening turns", async () => {
		const h = harness(branchOf("t1", "t2", "t3", "t4"), { budgets: { headConvTargetTokens: 700 } });
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(result.state!.headEndEntryId).toBe("t1d");
		expect(result.state!.segments[0]).toMatchObject({ startEntryId: "t2a", endEntryId: "t3d" });
		expect(h.calls[0]!.text).toContain("<opening_turns");
		expect(h.calls[0]!.text).toContain("CANARY-t1");
	});

	test("packs slices by maxInputTokensPerPass; each pass sees earlier memories but no later turn", async () => {
		const h = harness(branchOf("t1", "t2", "t3", "t4"), { config: { maxInputTokensPerPass: 700 } });
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(h.calls).toHaveLength(3);
		expect(result.state!.segments.map(segment => [segment.id, segment.startEntryId, segment.endEntryId])).toEqual([
			["L1-001", "t1a", "t1d"],
			["L1-002", "t2a", "t2d"],
			["L1-003", "t3a", "t3d"],
		]);
		expect(h.calls.map(call => call.options.sessionId)).toEqual(["sess:autobio-fold:1", "sess:autobio-fold:2", "sess:autobio-fold:3"]);
		const second = h.calls[1]!.text;
		expect(second).toContain("MEMORY-1");
		expect(second).toContain("CANARY-t2");
		expect(second).not.toContain("CANARY-t1");
		expect(second).not.toContain("CANARY-t3");
		expect(second).not.toContain("CANARY-t4");
		expect(result.state!.stats.foldCount).toBe(3);
	});

	test("preflights the whole request by exact token count: slices shrink until input + output reserve fit 90% of the budget", async () => {
		const h = harness(branchOf("t1", "t2", "t3", "t4"), { budgets: { effectiveBudget: 1_900 } });
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(h.calls).toHaveLength(3);
		for (const call of h.calls) {
			expect(exactRequestTokens(call) + call.options.maxTokens!).toBeLessThanOrEqual(Math.floor(1_900 * 0.9));
		}
		expect(result.state!.segments.at(-1)!.endEntryId).toBe("t3d");
	});

	test("admits by the model tokenizer, not chars/4: dense text an estimate would wave through is refused", async () => {
		const dense = `CANARY-t1 ${"§¶†‡•¤".repeat(300)}`;
		expect(countTokensExact(dense, MODEL)).toBeGreaterThan(2 * Math.ceil(dense.length / 4));

		const admitted = harness(branchOf({ id: "t1", user: dense }, "t2"), { budgets: { effectiveBudget: 3_600 } });
		expect((await runTransactionalFold(admitted.deps)).status).toBe("folded");
		const call = admitted.calls[0]!;
		const exact = exactRequestTokens(call) + call.options.maxTokens!;
		const estimated = Math.ceil(call.text.length / 4) + call.options.maxTokens!;
		expect(exact).toBeLessThanOrEqual(Math.floor(3_600 * 0.9));

		// At a tighter limit, chars/4 says the request fits, while the model tokenizer refuses it.
		const limit = Math.floor(2_450 * 0.9);
		expect(estimated).toBeLessThanOrEqual(limit);
		expect(exact).toBeGreaterThan(limit);
		const refused = harness(branchOf({ id: "t1", user: dense }, "t2"), { budgets: { effectiveBudget: 2_450 } });
		const result = await runTransactionalFold(refused.deps);
		expect(result.status).toBe("unfit");
		expect(result.state).toBeUndefined();
		expect(refused.calls).toHaveLength(0);
	});

	test("tightens the tool-result bound before declaring a single turn unfit", async () => {
		const h = harness(branchOf({ id: "t1", toolOutput: BIG_TOOL_OUTPUT }, "t2"), { budgets: { effectiveBudget: 5_334 } });
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		const call = h.calls[0]!;
		expect(call.text).toContain("CANARY-t1");
		expect(call.text).toContain("RESULT-HEAD");
		// 4,000 chars of tool output do not fit this budget; 2,000 do, and the cut is marked with its size.
		expect(call.text).toContain(`[… ${BIG_TOOL_OUTPUT.length - 2_000} chars elided …]`);
		expect(exactRequestTokens(call) + call.options.maxTokens!).toBeLessThanOrEqual(Math.floor(5_334 * 0.9));
	});

	test("enforces maxInputTokensPerPass on a lone turn unit: tighter tool results first, then unfit", async () => {
		// This turn's quoted transcript is ~2,160 tokens with 4,000 chars of tool output, ~850 with 1,000, ~520 with 250.
		const fits = harness(branchOf({ id: "t1", toolOutput: BIG_TOOL_OUTPUT }, "t2"), { config: { maxInputTokensPerPass: 950 } });
		expect((await runTransactionalFold(fits.deps)).status).toBe("folded");
		expect(fits.calls[0]!.text).toContain(`[… ${BIG_TOOL_OUTPUT.length - 1_000} chars elided …]`);

		const never = harness(branchOf({ id: "t1", toolOutput: BIG_TOOL_OUTPUT }, "t2"), { config: { maxInputTokensPerPass: 450 } });
		const result = await runTransactionalFold(never.deps);
		expect(result.status).toBe("unfit");
		expect(result.reason).toContain("maxInputTokensPerPass");
		expect(result.state).toBeUndefined();
		expect(never.calls).toHaveLength(0);
	});

	test("returns unfit without calling the model when a single turn cannot fit", async () => {
		const h = harness(branchOf({ id: "t1", user: GIANT_PROSE }, "t2"), { budgets: { effectiveBudget: 4_000 } });
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("unfit");
		expect(result.reason).toContain("turn 1");
		expect(result.state).toBeUndefined();
		expect(h.calls).toHaveLength(0);
	});

	test("an unfoldable unit is a boundary: the turns before it fold now, and the next cycle reports unfit", async () => {
		const h = harness(branchOf("t1", { id: "t2", user: GIANT_PROSE }, "t3"), { budgets: { effectiveBudget: 4_000 } });
		const first = await runTransactionalFold(h.deps);
		expect(first.status).toBe("folded");
		expect(first.reason).toContain("stopped at an unfoldable unit: turn 2");
		expect(first.state!.segments.map(segment => segment.endEntryId)).toEqual(["t1d"]);
		expect(h.calls).toHaveLength(1);

		h.branch = [...h.branch, stateEntry("s1", first.state!)];
		const second = await runTransactionalFold(h.deps);
		expect(second.status).toBe("unfit");
		expect(second.reason).toContain("turn 2");
		expect(h.calls).toHaveLength(1);
	});

	test("a one-shot tailTokens override moves only the Middle/Tail boundary, within the session Tail target", async () => {
		const foldWith = async (tailTokens?: number) => {
			const h = harness(branchOf("t1", "t2", "t3", "t4"), { budgets: { tailTargetTokens: 1_200 } });
			const result = await runTransactionalFold({ ...h.deps, tailTokens });
			return { end: result.state?.segments.at(-1)?.endEntryId, text: h.calls[0]?.text ?? "" };
		};
		// The session Tail target keeps turns 3 and 4 verbatim.
		expect((await foldWith()).end).toBe("t2d");
		const tight = await foldWith(0);
		expect(tight.end).toBe("t3d");
		expect(tight.text).toContain("CANARY-t3");
		expect(tight.text).not.toContain("CANARY-t4");
		expect((await foldWith(-5)).end).toBe("t3d");
		// A larger or non-finite value never widens the Tail past the session target.
		expect((await foldWith(999_999)).end).toBe("t2d");
		expect((await foldWith(Number.NaN)).end).toBe("t2d");
	});
});

describe("strict acceptance", () => {
	const cases: Array<[string, AssistantMessage]> = [
		["a truncated reply", reply("I was in the middle of", { stopReason: "length" })],
		["a provider error", reply("", { stopReason: "error", errorMessage: "overloaded" })],
		["a reply with tool calls", { ...reply("I will check."), content: [{ type: "toolCall", id: "c", name: "bash", arguments: {} }] } as AssistantMessage],
		["empty prose", reply("   ")],
		["a memory no smaller than what it replaces", reply("I ".repeat(4_000))],
	];
	test.each(cases)("rejects %s and proposes no state", async (_label, response) => {
		const h = harness(branchOf("t1", "t2"), { respond: () => response });
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("error");
		expect(result.state).toBeUndefined();
	});

	test("a thrown provider failure is an error, not an exception", async () => {
		const h = harness(branchOf("t1", "t2"), {
			respond: () => {
				throw new Error("socket hang up");
			},
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("error");
		expect(result.reason).toContain("socket hang up");
	});
});

describe("stepwise halving", () => {
	function seededBranch(count: number, summaryTokens: number): BranchEntryLike[] {
		const ids = Array.from({ length: count }, (_, index) => `t${index + 1}`);
		const state: AutobioStateV1 = {
			...createEmptyAutobioState(),
			nextSeq: count + 1,
			segments: ids.map((id, index) => seededSegment(`L1-00${index + 1}`, 1, id, id, index + 1, `SEEDED-${index + 1} I remember part ${index + 1}.`, summaryTokens)),
		};
		return [...branchOf(...ids, "tail"), stateEntry("s0", state)];
	}

	test("merges the oldest prefix covering half the Middle into the next level, excluding newer segments and the Tail", async () => {
		const h = harness(seededBranch(3, 3_000), { budgets: { middleBudgetTokens: 5_000 } });
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(result.halvingSteps).toBe(1);
		expect(h.calls).toHaveLength(1);
		const text = h.calls[0]!.text;
		expect(text).toContain("SEEDED-1");
		expect(text).toContain("SEEDED-2");
		expect(text).not.toContain("SEEDED-3");
		expect(text).not.toContain("CANARY-tail");
		expect(text).toContain("3000 tokens");
		expect(h.calls[0]!.context.tools).toEqual([]);

		const [merged, untouched] = result.state!.segments as [FoldSegment, FoldSegment];
		expect(result.state!.segments).toHaveLength(2);
		expect(merged).toMatchObject({ id: "L2-004", level: 2, startEntryId: "t1a", endEntryId: "t2d", childIds: ["L1-001", "L1-002"], rawTokens: 40_000 });
		expect(merged.summaryTokens).toBeLessThan(6_000);
		expect(untouched.id).toBe("L1-003");
		expect(result.addedSegments).toEqual([merged]);
		expect(result.state!.stats.halvingCount).toBe(1);
		expect(result.state!.stats.foldCount).toBe(0);
		expect(result.state!.nextSeq).toBe(5);
	});

	test("stops at maxHalvingSteps and raises the level past the highest merged child", async () => {
		const h = harness(seededBranch(4, 3_000), {
			budgets: { middleBudgetTokens: 100 },
			config: { maxHalvingSteps: 2 },
			respond: () => reply(`I still remember a lot. ${"detail ".repeat(550)}`),
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(result.halvingSteps).toBe(2);
		expect(h.calls).toHaveLength(2);
		expect(result.state!.segments.map(segment => segment.level)).toEqual([3, 1]);
		expect(result.state!.segments[0]!.childIds).toEqual(["L2-005", "L1-003"]);
		expect(h.calls[1]!.text).not.toContain("SEEDED-4");
	});
});

describe("atomic fold cycle", () => {
	test("a provider failure on the second slice discards the first slice too", async () => {
		const h = harness(branchOf("t1", "t2", "t3", "t4"), {
			config: { maxInputTokensPerPass: 700 },
			respond: (_call, index) => (index === 1 ? reply("", { stopReason: "error", errorMessage: "overloaded" }) : reply("MEMORY I did it.")),
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("error");
		expect(result.reason).toContain("overloaded");
		expect(result.state).toBeUndefined();
		expect(result.addedSegments).toBeUndefined();
		expect(h.calls).toHaveLength(2);
	});

	test("a rejected halving merge discards the L1 pass of the same cycle, and nothing is staged", async () => {
		const state: AutobioStateV1 = {
			...createEmptyAutobioState(),
			nextSeq: 2,
			segments: [seededSegment("L1-001", 1, "t1", "t1", 1, "SEEDED-1 I remember part 1.", 3_000)],
		};
		const h = harness([...branchOf("t1", "t2", "tail"), stateEntry("s0", state)], {
			budgets: { middleBudgetTokens: 1_000 },
			respond: (_call, index) => (index === 0 ? reply("MEMORY I folded turn two.") : reply("cut", { stopReason: "length" })),
		});
		const controller = new SingleFlightFoldController();
		const result = await controller.runImmediate(h.deps, { stage: true });
		expect(result.status).toBe("error");
		expect(result.state).toBeUndefined();
		expect(h.calls).toHaveLength(2);
		expect(controller.hasStaged).toBe(false);
	});
});

describe("secret obfuscation enabled mid-flight", () => {
	/** `now()` is first read when a pass has been accepted, i.e. strictly between two requests. */
	const enableAfterFirstPass = (h: () => Harness) => () => {
		h().live.secrets = true;
		return T0 + 999;
	};

	test("between L1 slices: the next slice is never sent and the first is not committed", async () => {
		const h: Harness = harness(branchOf("t1", "t2", "t3", "t4"), {
			config: { maxInputTokensPerPass: 700 },
			now: enableAfterFirstPass(() => h),
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("blocked");
		expect(result.reason).toContain("secrets.enabled");
		expect(result.state).toBeUndefined();
		expect(h.calls).toHaveLength(1);
	});

	test("after the engine's own check, at dispatch: beforeDispatch refuses and nothing leaves the process", async () => {
		const h: Harness = harness(branchOf("t1", "t2", "t3", "t4"), {
			config: { maxInputTokensPerPass: 700 },
			onResolveKey: callIndex => {
				if (callIndex === 1) h.live.secrets = true;
			},
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("blocked");
		expect(result.state).toBeUndefined();
		// The second request reached the provider layer and was stopped at its dispatch gate.
		expect(h.calls).toHaveLength(2);
		expect(h.dispatched).toBe(1);
	});

	test("before halving: the merge is never sent and the L1 pass is not committed", async () => {
		const state: AutobioStateV1 = {
			...createEmptyAutobioState(),
			nextSeq: 2,
			segments: [seededSegment("L1-001", 1, "t1", "t1", 1, "SEEDED-1 I remember part 1.", 3_000)],
		};
		const h: Harness = harness([...branchOf("t1", "t2", "tail"), stateEntry("s0", state)], {
			budgets: { middleBudgetTokens: 1_000 },
			now: enableAfterFirstPass(() => h),
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("blocked");
		expect(result.state).toBeUndefined();
		expect(h.calls).toHaveLength(1);
		expect(h.calls[0]!.text).toContain("<span_to_remember");
	});

	test("before commit: a finished fold is refused, and a controller stages nothing", async () => {
		const h: Harness = harness(branchOf("t1", "t2"), { now: enableAfterFirstPass(() => h) });
		const controller = new SingleFlightFoldController();
		const settled: string[] = [];
		controller.startBackground(h.deps, result => void settled.push(result.status));
		await controller.whenIdle();
		expect(settled).toEqual(["blocked"]);
		expect(h.calls).toHaveLength(1);
		expect(controller.hasStaged).toBe(false);
	});
});

describe("CAS validation", () => {
	test("is stale when the model object changes mid-fold, even for an identical model", async () => {
		const h = harness(branchOf("t1", "t2"), {
			respond: () => {
				h.live.model = OTHER_MODEL;
				return reply("MEMORY I did it.");
			},
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("stale");
		expect(result.state).toBeUndefined();
	});

	test("is stale when the session generation changes mid-fold", async () => {
		const h = harness(branchOf("t1", "t2"), {
			respond: () => {
				h.live.generation++;
				return reply("MEMORY I did it.");
			},
		});
		expect((await runTransactionalFold(h.deps)).status).toBe("stale");
	});

	test("is stale when the covered span left the live branch or was replaced by a fork", async () => {
		const rewound = harness(branchOf("t1", "t2", "t3"), {
			respond: () => {
				rewound.branch = rewound.branch.slice(0, 6);
				return reply("MEMORY I did it.");
			},
		});
		expect((await runTransactionalFold(rewound.deps)).status).toBe("stale");

		const forked = harness(branchOf("t1", "t2", "t3"), {
			respond: () => {
				// Same boundary ids, but an entry inside the covered span was swapped out.
				forked.branch = forked.branch.map((entry, index) => (index === 2 ? { ...entry, id: "forked" } : entry));
				return reply("MEMORY I did it.");
			},
		});
		expect((await runTransactionalFold(forked.deps)).status).toBe("stale");
	});

	test("is stale when another state was committed meanwhile", async () => {
		const h = harness(branchOf("t1", "t2", "t3"), {
			respond: () => {
				h.branch = [...h.branch, stateEntry("s9", { ...createEmptyAutobioState(), nextSeq: 5 })];
				return reply("MEMORY I did it.");
			},
		});
		expect((await runTransactionalFold(h.deps)).status).toBe("stale");
	});

	test("is stale when the state was replaced by a different revision with the same sequence number", async () => {
		const h = harness(branchOf("t1", "t2", "t3"), {
			respond: () => {
				h.branch = [...h.branch, stateEntry("s9", { ...createEmptyAutobioState(), headEndEntryId: "t1d" })];
				return reply("MEMORY I did it.");
			},
		});
		expect((await runTransactionalFold(h.deps)).status).toBe("stale");
	});

	test("adopts prefix fields a system-prompt change stamped while the fold was running", async () => {
		const h = harness(branchOf("t1", "t2", "t3"), {
			respond: () => {
				const bumped: AutobioStateV1 = { ...createEmptyAutobioState(), prefixCommitLeafEntryId: "t3d", lastSystemPromptDigest: "digest-2", prefixGeneration: 1 };
				h.branch = [...h.branch, stateEntry("s1", bumped)];
				return reply("MEMORY I did it.");
			},
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(result.state).toMatchObject({ prefixCommitLeafEntryId: "t3d", lastSystemPromptDigest: "digest-2", prefixGeneration: 2, commitLeafEntryId: "s1" });
	});

	test("is aborted when the signal fires mid-fold", async () => {
		const abort = new AbortController();
		const h = harness(branchOf("t1", "t2"), {
			respond: () => {
				abort.abort();
				return reply("MEMORY I did it.");
			},
		});
		const result = await runTransactionalFold({ ...h.deps, signal: abort.signal });
		expect(result.status).toBe("aborted");
		expect(result.state).toBeUndefined();
	});
});

describe("SingleFlightFoldController", () => {
	test("allows one fold at a time", async () => {
		const { promise: gate, resolve: release } = Promise.withResolvers<void>();
		const h = harness(branchOf("t1", "t2"), {
			respond: async () => {
				await gate;
				return reply("MEMORY I did it.");
			},
		});
		const controller = new SingleFlightFoldController();
		const first = controller.runImmediate(h.deps);
		expect(controller.inFlight).toBe(true);
		expect((await controller.runImmediate(h.deps)).status).toBe("blocked");
		expect(controller.startBackground(h.deps)).toBe(false);
		release();
		expect((await first).status).toBe("folded");
		expect(controller.inFlight).toBe(false);
		expect(controller.hasStaged).toBe(false);
		expect(h.calls).toHaveLength(1);
	});

	test("stages a background fold and re-stamps it for the request boundary that takes it", async () => {
		const h = harness(branchOf("t1", "t2", "t3"));
		const controller = new SingleFlightFoldController();
		const settled: string[] = [];
		expect(controller.startBackground(h.deps, result => void settled.push(result.status))).toBe(true);
		await controller.whenIdle();
		expect(settled).toEqual(["folded"]);
		expect(controller.hasStaged).toBe(true);

		// A reply to the request that was in flight lands after the fold finished: it is still pre-fold.
		h.branch = [...h.branch, ...turnEntries({ id: "t4" }, 3)];
		const taken = controller.takeStagedIfValid({ sessionGeneration: 7, snapshot: buildActiveBranchSnapshot(h.branch), model: MODEL });
		expect(taken?.status).toBe("folded");
		expect(taken!.state.commitLeafEntryId).toBe("t4d");
		expect(taken!.state.segments.map(segment => segment.endEntryId)).toEqual(["t2d"]);
		expect(controller.hasStaged).toBe(false);
		expect(controller.takeStagedIfValid({ sessionGeneration: 7, snapshot: buildActiveBranchSnapshot(h.branch) })).toBeUndefined();
	});

	const dropCases: Array<[string, (h: Harness) => LiveFoldView]> = [
		["the session generation moved on", h => ({ sessionGeneration: 8, snapshot: buildActiveBranchSnapshot(h.branch), model: MODEL })],
		["the model object changed", h => ({ sessionGeneration: 7, snapshot: buildActiveBranchSnapshot(h.branch), model: OTHER_MODEL })],
		["the branch was rewound", h => ({ sessionGeneration: 7, snapshot: buildActiveBranchSnapshot(h.branch.slice(0, 5)), model: MODEL })],
		[
			"an unrelated state was committed",
			h => ({
				sessionGeneration: 7,
				snapshot: buildActiveBranchSnapshot([...h.branch, stateEntry("s9", { ...createEmptyAutobioState(), nextSeq: 9 })]),
				model: MODEL,
			}),
		],
		[
			"a different revision with the same sequence number replaced the base",
			h => ({
				sessionGeneration: 7,
				snapshot: buildActiveBranchSnapshot([...h.branch, stateEntry("s9", { ...createEmptyAutobioState(), headEndEntryId: "t1d" })]),
				model: MODEL,
			}),
		],
	];
	test.each(dropCases)("drops the staged fold when %s", async (_label, liveOf) => {
		const h = harness(branchOf("t1", "t2", "t3"));
		const controller = new SingleFlightFoldController();
		controller.startBackground(h.deps);
		await controller.whenIdle();
		expect(controller.hasStaged).toBe(true);
		expect(controller.takeStagedIfValid(liveOf(h))).toBeUndefined();
		expect(controller.hasStaged).toBe(false);
	});

	test("drops the staged fold once its own state is already on the branch: only the taken result may be persisted", async () => {
		const h = harness(branchOf("t1", "t2", "t3"));
		const controller = new SingleFlightFoldController();
		controller.startBackground(h.deps, result => {
			h.branch = [...h.branch, stateEntry("s1", result.state!)];
		});
		await controller.whenIdle();
		expect(controller.hasStaged).toBe(true);
		expect(controller.takeStagedIfValid({ sessionGeneration: 7, snapshot: buildActiveBranchSnapshot(h.branch), model: MODEL })).toBeUndefined();
		expect(controller.hasStaged).toBe(false);
	});

	test("still publishes when only the system-prompt prefix moved between fold and boundary", async () => {
		const h = harness(branchOf("t1", "t2", "t3"));
		const controller = new SingleFlightFoldController();
		controller.startBackground(h.deps);
		await controller.whenIdle();
		const bumped: AutobioStateV1 = { ...createEmptyAutobioState(), prefixCommitLeafEntryId: "t3d", lastSystemPromptDigest: "digest-2", prefixGeneration: 3 };
		h.branch = [...h.branch, stateEntry("s1", bumped)];
		const taken = controller.takeStagedIfValid({ sessionGeneration: 7, snapshot: buildActiveBranchSnapshot(h.branch), model: MODEL });
		expect(taken!.state).toMatchObject({ commitLeafEntryId: "s1", prefixCommitLeafEntryId: "t3d", lastSystemPromptDigest: "digest-2", prefixGeneration: 4 });
		expect(taken!.state.segments.map(segment => segment.endEntryId)).toEqual(["t2d"]);
	});

	test("invalidate aborts the in-flight fold and nothing is staged", async () => {
		const h = harness(branchOf("t1", "t2"), {
			respond: call => {
				const { promise, reject } = Promise.withResolvers<AssistantMessage>();
				call.options.signal!.addEventListener("abort", () => reject(new Error("request aborted")));
				return promise;
			},
		});
		const controller = new SingleFlightFoldController();
		const settled: string[] = [];
		controller.startBackground(h.deps, result => void settled.push(result.status));
		expect(controller.inFlight).toBe(true);
		controller.invalidate();
		expect(controller.inFlight).toBe(false);
		await controller.whenIdle();
		expect(settled).toEqual(["aborted"]);
		expect(controller.hasStaged).toBe(false);
	});

	test("cancelBackground aborts a detached fold so an immediate fold can supersede it cleanly", async () => {
		const { promise: bgGate, resolve: releaseBg } = Promise.withResolvers<void>();
		const { promise: bgCallbackRan, resolve: markBgCallbackRan } = Promise.withResolvers<void>();
		let bgAborted = false;
		const h = harness(branchOf("t1", "t2", "t3"), {
			respond: async (call, index) => {
				if (index === 0) {
					call.options.signal!.addEventListener("abort", () => {
						bgAborted = true;
						releaseBg();
					});
					await bgGate;
					throw new Error("aborted");
				}
				return reply("MEMORY-IMMEDIATE I superseded the background fold.");
			},
		});
		const controller = new SingleFlightFoldController();
		expect(controller.startBackground(h.deps, () => {
			markBgCallbackRan();
			throw new Error("late background callback failure");
		})).toBe(true);
		expect(controller.inFlightKind).toBe("background");
		expect(controller.cancelBackground()).toBe(true);
		expect(bgAborted).toBe(true);
		expect(controller.inFlight).toBe(false);

		const result = await controller.runImmediate(h.deps, { stage: true });
		expect(result.status).toBe("folded");
		expect(controller.hasStaged).toBe(true);
		// Late rejection from the superseded background callback must not wipe the immediate fold's staged state.
		await bgCallbackRan;
		await Promise.resolve();
		expect(controller.hasStaged).toBe(true);
		expect(controller.cancelBackground()).toBe(false);
	});

	test("grants reasoning headroom and sets disableReasoning on reasoning models without violating wire limits", async () => {
		const reasoningModel = {
			id: "deepseek-r",
			provider: "opencode-go",
			api: "openai-completions",
			reasoning: true,
			contextWindow: 1_000_000,
			maxTokens: 32_000,
			thinking: { mode: "effort", efforts: ["low", "high"] },
		} as unknown as Model;
		const h = harness(branchOf("t1", "t2", "t3"), { budgets: { effectiveBudget: 20_000 } });
		h.live.model = reasoningModel;
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(h.calls[0]!.options.disableReasoning).toBe(true);
		expect(h.calls[0]!.options.reasoning).toBeUndefined();
		expect(h.calls[0]!.options.maxTokens!).toBeGreaterThan(12_000);

		// Caller-pinned reasoning is forwarded instead of disableReasoning, while still keeping headroom.
		const lowEffort = "low" as Effort;
		const pinned = harness(branchOf("t1", "t2", "t3"), { budgets: { effectiveBudget: 20_000 } });
		pinned.live.model = reasoningModel;
		const pinnedResult = await runTransactionalFold({ ...pinned.deps, reasoning: lowEffort });
		expect(pinnedResult.status).toBe("folded");
		expect(pinned.calls[0]!.options.disableReasoning).toBeUndefined();
		expect(pinned.calls[0]!.options.reasoning).toBe(lowEffort);
		expect(pinned.calls[0]!.options.maxTokens!).toBeGreaterThan(12_000);

		// A small-window reasoning model still bounds wire maxTokens to its real context window.
		const tightReasoningModel = { ...reasoningModel, contextWindow: 6_000, maxTokens: 32_000 } as unknown as Model;
		const tight = harness(branchOf("t1", "t2"), { budgets: { effectiveBudget: 6_000 } });
		tight.live.model = tightReasoningModel;
		const tightResult = await runTransactionalFold(tight.deps);
		expect(tightResult.status).toBe("folded");
		const tightCall = tight.calls[0]!;
		expect(exactRequestTokens(tightCall) + tightCall.options.maxTokens!).toBeLessThanOrEqual(Math.floor(6_000 * 0.9));
	});

	test("grants headroom when reasoning stays off, and avoids double-adding when pi-ai inflates for explicit or mandatory effort", async () => {
		const anthropicModel = {
			id: "claude-sonnet-5-5",
			provider: "anthropic-api",
			api: "anthropic-messages",
			reasoning: true,
			contextWindow: 1_000_000,
			maxTokens: 128_000,
			thinking: { mode: "anthropic-adaptive", efforts: ["minimal", "low", "medium", "high", "xhigh"] },
		} as unknown as Model;
		const lowEffort = "low" as Effort;

		for (const adapter of [
			{ provider: "anthropic-api", api: "anthropic-messages", thinking: { mode: "anthropic-adaptive", efforts: ["low", "high"] } },
			{ provider: "amazon-bedrock", api: "bedrock-converse-stream", thinking: { mode: "anthropic-adaptive", efforts: ["low", "high"] } },
			{ provider: "google", api: "google-generative-ai", thinking: { mode: "google-level", efforts: ["low", "high"] } },
			{ provider: "google-vertex", api: "google-vertex", thinking: { mode: "google-budget", efforts: ["low", "high"] } },
		]) {
			const m = { ...anthropicModel, ...adapter } as unknown as Model;

			// Reasoning stays off under disableReasoning: pi-ai forwards maxTokens uninflated -> must include FOLD_REASONING_HEADROOM_TOKENS.
			const disabledRun = harness(branchOf("t1", "t2", "t3"), { budgets: { effectiveBudget: 20_000 } });
			disabledRun.live.model = m;
			const disabledRes = await runTransactionalFold(disabledRun.deps);
			expect(disabledRes.status).toBe("folded");
			expect(disabledRun.calls[0]!.options.disableReasoning).toBe(true);
			expect(disabledRun.calls[0]!.options.maxTokens!).toBeGreaterThan(12_000);

			// Explicit reasoning pinned: pi-ai adds thinking budget on top -> keep uninflated visibleReserve.
			const pinnedRun = harness(branchOf("t1", "t2", "t3"), { budgets: { effectiveBudget: 20_000 } });
			pinnedRun.live.model = m;
			const pinnedRes = await runTransactionalFold({ ...pinnedRun.deps, reasoning: lowEffort });
			expect(pinnedRes.status).toBe("folded");
			expect(pinnedRun.calls[0]!.options.disableReasoning).toBeUndefined();
			expect(pinnedRun.calls[0]!.options.reasoning).toBe(lowEffort);
			expect(pinnedRun.calls[0]!.options.maxTokens!).toBeLessThan(2_000);
		}

		const captureGoogleWireConfig = async (
			model: Model,
			opts: SimpleStreamOptions,
		): Promise<Record<string, unknown> | undefined> => {
			const ac = new AbortController();
			let wire: Record<string, unknown> | undefined;
			const stream = streamSimple(
				model,
				{ systemPrompt: ["sys"], messages: [{ role: "user", content: [{ type: "text", text: "hi" }], timestamp: T0 }] },
				{
					apiKey: "test-key",
					maxTokens: opts.maxTokens,
					disableReasoning: opts.disableReasoning,
					reasoning: opts.reasoning,
					signal: ac.signal,
					onPayload: payload => {
						wire = payload as Record<string, unknown>;
						ac.abort();
					},
				},
			);
			await stream.result().catch(() => {});
			return wire?.config as Record<string, unknown> | undefined;
		};

		// Mandatory-effort Gemini 3+ (`requiresEffort: true`, `!suppressWhenOff`): pi-ai clamps `disableReasoning: true`
		// to `low` and adds its own 4,096-token headroom, so autobio must pass uninflated `visibleReserve`.
		const mandatoryGemini = getBundledModel("google", "gemini-4-neon");
		expect(mandatoryGemini.thinking?.requiresEffort).toBe(true);
		expect(mandatoryGemini.thinking?.suppressWhenOff).toBeFalsy();
		const mandatoryRun = harness(branchOf("t1", "t2", "t3"), { budgets: { effectiveBudget: 20_000 } });
		mandatoryRun.live.model = mandatoryGemini;
		const mandatoryRes = await runTransactionalFold(mandatoryRun.deps);
		expect(mandatoryRes.status).toBe("folded");
		const mandatoryCall = mandatoryRun.calls[0]!;
		expect(mandatoryCall.options.disableReasoning).toBe(true);
		expect(mandatoryCall.options.maxTokens!).toBeLessThan(2_000);
		const mandatoryCfg = await captureGoogleWireConfig(mandatoryGemini, mandatoryCall.options);
		const mandatoryThinking = mandatoryCfg?.thinkingConfig as Record<string, unknown> | undefined;
		expect(mandatoryCfg?.maxOutputTokens).toBe(mandatoryCall.options.maxTokens! + 4_096);
		expect(mandatoryThinking?.thinkingLevel).toBe("LOW");

		// When `suppressWhenOff: true` is also set, pi-ai leaves thinking off without inflating `maxOutputTokens`,
		// so autobio grants headroom once and the wire adapter forwards it unchanged.
		const suppressedGemini = {
			...mandatoryGemini,
			thinking: { ...mandatoryGemini.thinking, suppressWhenOff: true },
		} as unknown as Model;
		const suppressedRun = harness(branchOf("t1", "t2", "t3"), { budgets: { effectiveBudget: 20_000 } });
		suppressedRun.live.model = suppressedGemini;
		const suppressedRes = await runTransactionalFold(suppressedRun.deps);
		expect(suppressedRes.status).toBe("folded");
		const suppressedCall = suppressedRun.calls[0]!;
		expect(suppressedCall.options.maxTokens!).toBeGreaterThan(12_000);
		const suppressedCfg = await captureGoogleWireConfig(suppressedGemini, suppressedCall.options);
		expect(suppressedCfg?.maxOutputTokens).toBe(suppressedCall.options.maxTokens);
	});

	test("single-segment Stage 2 halving stops at the prose density floor instead of churning micro-rephrases", async () => {
		const dense = `DENSE-1 ${"fact ".repeat(600)}`;
		const state: AutobioStateV1 = {
			...createEmptyAutobioState(),
			nextSeq: 2,
			segments: [seededSegment("L1-001", 1, "t1", "t1", 1, dense, 1_000)],
		};
		// Returning 95% of the segment size (< 20% reduction) stops Stage 2 cleanly with noop and 1 call (not maxHalvingSteps).
		const floor = harness([...branchOf("t1", "tail"), stateEntry("s0", state)], {
			budgets: { middleBudgetTokens: 200 },
			config: { maxHalvingSteps: 3 },
			respond: () => reply(`DENSE-1 ${"fact ".repeat(710)}`),
		});
		const floorResult = await runTransactionalFold(floor.deps);
		expect(floorResult.status).toBe("noop");
		expect(floor.calls).toHaveLength(1);

		// When Stage 1 just folded a turn and the single segment hits the density floor, the L1 fold is preserved.
		const l1Preserved = harness(branchOf("t1", "t2", "t3", "t4"), {
			budgets: { middleBudgetTokens: 100 },
			config: { maxHalvingSteps: 3 },
			respond: (_call, index) =>
				index === 0 ? reply(`L1-PROSE ${"detail ".repeat(120)}`) : reply(`L1-PROSE ${"detail ".repeat(110)}`),
		});
		const l1Result = await runTransactionalFold(l1Preserved.deps);
		expect(l1Result.status).toBe("folded");
		expect(l1Result.halvingSteps).toBe(0);
		expect(l1Result.state!.segments.map(s => s.id)).toEqual(["L1-001"]);
		expect(l1Preserved.calls).toHaveLength(2);

		// Genuine >= 20% single-segment shrinkage is still accepted.
		const shrunk = harness([...branchOf("t1", "tail"), stateEntry("s0", state)], {
			budgets: { middleBudgetTokens: 200 },
			config: { maxHalvingSteps: 3 },
			respond: () => reply("I kept the core facts briefly."),
		});
		const shrunkResult = await runTransactionalFold(shrunk.deps);
		expect(shrunkResult.status).toBe("folded");
		expect(shrunkResult.halvingSteps).toBe(1);
		expect(shrunkResult.state!.segments[0]!.level).toBe(2);
	});

	test("dropStagedBackground drops background-staged folds only and waitForBackground wakes on invalidate even if provider ignores abort", async () => {
		const h = harness(branchOf("t1", "t2", "t3"));
		const controller = new SingleFlightFoldController();
		expect(controller.startBackground(h.deps)).toBe(true);
		await controller.whenIdle();
		expect(controller.stagedKind).toBe("background");
		expect(controller.dropStagedBackground()).toBe(true);
		expect(controller.hasStaged).toBe(false);

		await controller.runImmediate(h.deps, { stage: true });
		expect(controller.stagedKind).toBe("immediate");
		expect(controller.dropStagedBackground()).toBe(false);
		expect(controller.hasStaged).toBe(true);
		controller.invalidate();

		// Provider ignores abort completely: waitForBackground must still wake immediately on invalidate().
		const neverResolves = new Promise<AssistantMessage>(() => {});
		const hung = harness(branchOf("t1", "t2", "t3"), { respond: () => neverResolves });
		expect(controller.startBackground(hung.deps)).toBe(true);
		const waiting = controller.waitForBackground();
		controller.invalidate();
		await waiting;
		expect(controller.inFlight).toBe(false);
	});

	test("rescues a multi-tool reasoning turn by shrinking and dropping intermediate thinking blocks while keeping prose verbatim", async () => {
		const iso = new Date(T0).toISOString();
		const thinkingChunk = "REASONING-SCRATCHPAD ".repeat(110); // > 2,000 chars per tool step
		const msg = (id: string, body: Record<string, unknown>) =>
			({
				type: "message",
				id,
				timestamp: iso,
				message: body,
			}) as BranchEntryLike;
		const longTurn: BranchEntryLike[] = [
			msg("rt1-u", { role: "user", content: "CANARY-MULTI-TOOL-USER: implement and verify the lease refactor.", timestamp: T0 }),
		];
		for (let step = 0; step < 25; step++) {
			const callId = `rt1-call-${step}`;
			longTurn.push(
				msg(`rt1-a-${step}`, {
					role: "assistant",
					content: [
						{ type: "thinking", thinking: `step ${step} ${thinkingChunk}` },
						{ type: "toolCall", id: callId, name: "bash", arguments: { command: `pytest -k case_${step}` } },
					],
					stopReason: "toolUse",
					timestamp: T0 + step * 1000,
				}),
				msg(`rt1-r-${step}`, {
					role: "toolResult",
					toolCallId: callId,
					toolName: "bash",
					content: [{ type: "text", text: `ok case_${step} ${"output ".repeat(40)}` }],
					isError: false,
					timestamp: T0 + step * 1000 + 500,
				}),
			);
		}
		longTurn.push(
			msg("rt1-end", {
				role: "assistant",
				content: [{ type: "text", text: "CANARY-MULTI-TOOL-DONE: all 25 lease checks pass." }],
				stopReason: "stop",
				timestamp: T0 + 30_000,
			}),
		);
		// At default 2,000-char thinking, 25 steps emit ~10,000+ tokens of [my reasoning] alone; dropping
		// intermediate reasoning on the rescue ladder lets this turn fit well under 4,500 tokens.
		const h = harness([...longTurn, ...branchOf("t2")], {
			config: { maxInputTokensPerPass: 4_500 },
			budgets: { effectiveBudget: 12_000 },
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(h.calls).toHaveLength(1);
		const prompt = h.calls[0]!.text;
		expect(prompt).toContain("CANARY-MULTI-TOOL-USER");
		expect(prompt).toContain("CANARY-MULTI-TOOL-DONE");
		expect(prompt).not.toContain("REASONING-SCRATCHPAD");
		expect(prompt).not.toContain("\n[my reasoning]\n");
		expect(exactRequestTokens(h.calls[0]!) + h.calls[0]!.options.maxTokens!).toBeLessThanOrEqual(Math.floor(12_000 * 0.9));
	});
});

describe("pinned fold barriers (autobio-pin)", () => {
	function pinEntry(id: string, index: number, text: string, label?: string): BranchEntryLike {
		return {
			type: "custom_message",
			id,
			timestamp: new Date(T0 + index * 60_000).toISOString(),
			customType: AUTOBIO_PIN_CUSTOM_TYPE,
			content: text,
			display: true,
			attribution: "user",
			...(label ? { details: { label } } : {}),
		} as BranchEntryLike;
	}

	test("folds pre-pin and post-pin runs into separate segments with zero hindsight on pre-pin", async () => {
		const branch: BranchEntryLike[] = [
			...turnEntries({ id: "t1" }, 0),
			pinEntry("pin1", 1, "PIN-IDENTITY-CANARY: worker beta", "fork:beta"),
			...turnEntries({ id: "t2" }, 2),
			...turnEntries({ id: "tail" }, 3),
		];
		const h = harness(branch, { budgets: { tailTargetTokens: 500 } });
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(h.calls).toHaveLength(2);
		// Pass 1 (pre-pin t1): zero hindsight — never sees the pin or post-pin turns.
		expect(h.calls[0]!.text).toContain("CANARY-t1");
		expect(h.calls[0]!.text).not.toContain("PIN-IDENTITY-CANARY");
		expect(h.calls[0]!.text).not.toContain("CANARY-t2");
		// Pass 2 (post-pin t2): sees pre-pin memory + pinned marker in context, never sees Tail.
		expect(h.calls[1]!.text).toContain("PIN-IDENTITY-CANARY");
		expect(h.calls[1]!.text).toContain("CANARY-t2");
		expect(h.calls[1]!.text).not.toContain("CANARY-tail");
		// Two distinct segments that leave pin1 uncovered between them.
		expect(result.state!.segments).toHaveLength(2);
		expect(result.state!.segments[0]).toMatchObject({ id: "L1-001", startEntryId: "t1a", endEntryId: "t1d" });
		expect(result.state!.segments[1]).toMatchObject({ id: "L1-002", startEntryId: "t2a", endEntryId: "t2d" });
	});

	test("skips a tiny pre-pin turn instead of wedging post-pin folding", async () => {
		const branch: BranchEntryLike[] = [
			...turnEntries({ id: "tiny", user: "short ping", toolOutput: "ok" }, 0),
			pinEntry("pin1", 1, "PIN-IDENTITY-CANARY", "fork:tiny"),
			...turnEntries({ id: "t2" }, 2),
			...turnEntries({ id: "tail" }, 3),
		];
		const h = harness(branch, { budgets: { tailTargetTokens: 500 } });
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(h.calls).toHaveLength(1);
		expect(h.calls[0]!.text).toContain("short ping");
		expect(h.calls[0]!.text).toContain("PIN-IDENTITY-CANARY");
		expect(h.calls[0]!.text).toContain("CANARY-t2");
		expect(result.state!.segments).toHaveLength(1);
		expect(result.state!.segments[0]).toMatchObject({ id: "L1-001", startEntryId: "t2a", endEntryId: "t2d" });
	});

	test("halving never merges across a pin and moves on to post-pin runs when the pre-pin run is at its floor", async () => {
		const branch: BranchEntryLike[] = [
			...turnEntries({ id: "t1" }, 0),
			pinEntry("pin1", 1, "PIN-BARRIER", "fork:halve"),
			...turnEntries({ id: "t2" }, 2),
			...turnEntries({ id: "t3" }, 3),
			...turnEntries({ id: "tail" }, 4),
		];
		// Pre-pin L1-001 is already at minSummaryTokens (400); post-pin L1-002 and L1-003 are 3000 tok each.
		const state: AutobioStateV1 = {
			...createEmptyAutobioState(),
			nextSeq: 4,
			segments: [
				seededSegment("L1-001", 1, "t1", "t1", 1, "PRE-PIN-FLOOR.", 400),
				seededSegment("L1-002", 1, "t2", "t2", 3, "POST-PIN-A.", 3_000),
				seededSegment("L1-003", 1, "t3", "t3", 4, "POST-PIN-B.", 3_000),
			],
		};
		const h = harness([...branch, stateEntry("s0", state)], {
			config: { minSummaryTokens: 400 },
			budgets: { middleBudgetTokens: 3_500 },
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(result.halvingSteps).toBe(1);
		expect(h.calls).toHaveLength(1);
		expect(h.calls[0]!.text).toContain("POST-PIN-A");
		expect(h.calls[0]!.text).toContain("POST-PIN-B");
		expect(h.calls[0]!.text).toContain("PIN-BARRIER");
		expect(h.calls[0]!.text).not.toContain("PRE-PIN-FLOOR");
		expect(result.state!.segments.map(s => [s.id, s.startEntryId, s.endEntryId])).toEqual([
			["L1-001", "t1a", "t1d"],
			["L2-004", "t2a", "t3d"],
		]);
	});

	test("keeps earlier valid pre-pin slice and leaves tiny unshrinkable pre-pin suffix verbatim before pin", async () => {
		const branch: BranchEntryLike[] = [
			...turnEntries({ id: "t1", user: `BIG-PRE ${"detail ".repeat(480)}`, toolOutput: "big ".repeat(480) }, 0),
			...turnEntries({ id: "tiny2", user: "short pre-pin note ".repeat(24), toolOutput: "ok ".repeat(24) }, 1),
			pinEntry("pin1", 2, "PIN-BARRIER", "fork:suffix"),
			...turnEntries({ id: "t3", user: `POST-WORK ${"post ".repeat(300)}`, toolOutput: "res ".repeat(300) }, 3),
			...turnEntries({ id: "tail" }, 4),
		];
		// Force t1 (~1020 tok) into slice 1 and tiny2 (~140 tok) into slice 2 via maxInputTokensPerPass, and make tiny2's summary longer than raw.
		const h = harness(branch, {
			config: { maxInputTokensPerPass: 1_080, minSummaryTokens: 150 },
			budgets: { tailTargetTokens: 500 },
			respond: call => {
				if (call.text.includes("short pre-pin note")) {
					return reply("Overly verbose summary ".repeat(45));
				}
				return reply("Compact factual summary.");
			},
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		expect(result.state!.segments.map(s => [s.id, s.startEntryId, s.endEntryId])).toEqual([
			["L1-001", "t1a", "t1d"],
			["L1-002", "t3a", "t3d"],
		]);
	});

	test("caps Stage 2 halving attempts (not only accepted replacements) at maxHalvingSteps across multiple pin-separated runs", async () => {
		const branch: BranchEntryLike[] = [
			...turnEntries({ id: "t1" }, 0),
			pinEntry("pin1", 1, "PIN-1", "fork:1"),
			...turnEntries({ id: "t2" }, 2),
			pinEntry("pin2", 3, "PIN-2", "fork:2"),
			...turnEntries({ id: "t3" }, 4),
			...turnEntries({ id: "tail" }, 5),
		];
		const state: AutobioStateV1 = {
			...createEmptyAutobioState(),
			nextSeq: 4,
			segments: [
				seededSegment("L1-001", 1, "t1", "t1", 1, "SEG-1.", 1_200),
				seededSegment("L1-002", 1, "t2", "t2", 3, "SEG-2.", 1_200),
				seededSegment("L1-003", 1, "t3", "t3", 5, "SEG-3.", 1_200),
			],
		};
		// Return non-shrinking single-segment re-condensations (> 90% of input) so every attempt hits density floor.
		const h = harness([...branch, stateEntry("s0", state)], {
			config: { minSummaryTokens: 200, maxHalvingSteps: 1 },
			budgets: { middleBudgetTokens: 1_500 },
			respond: () => reply("dense prose ".repeat(900)),
		});
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("noop");
		expect(h.calls).toHaveLength(1);
	});

	test("persists dense singleton exhaustion across cycles so maxHalvingSteps=1 advances to reducible post-pin runs on retry", async () => {
		const branch: BranchEntryLike[] = [
			...turnEntries({ id: "t1" }, 0),
			pinEntry("pin1", 1, "PIN-1", "fork:advance"),
			...turnEntries({ id: "t2" }, 2),
			...turnEntries({ id: "t3" }, 3),
			...turnEntries({ id: "tail" }, 4),
		];
		const state: AutobioStateV1 = {
			...createEmptyAutobioState(),
			nextSeq: 4,
			segments: [
				seededSegment("L1-001", 1, "t1", "t1", 1, "DENSE-PRE.", 1_200),
				seededSegment("L1-002", 1, "t2", "t2", 3, "POST-A.", 1_200),
				seededSegment("L1-003", 1, "t3", "t3", 4, "POST-B.", 1_200),
			],
		};
		const exhaustedSingleSegments = new Set<string>();
		const mk = () =>
			harness([...branch, stateEntry("s0", state)], {
				config: { minSummaryTokens: 200, maxHalvingSteps: 1 },
				budgets: { middleBudgetTokens: 2_000 },
				respond: call => {
					if (call.text.includes("DENSE-PRE.")) return reply("dense prose ".repeat(900));
					return reply("Compact merged post-pin memory.");
				},
			});

		// Cycle 1: attempts dense pre-pin singleton L1-001, hits floor, records it, and defers remaining post-pin work.
		const c1 = mk();
		const r1 = await runTransactionalFold({ ...c1.deps, exhaustedSingleSegments });
		expect(r1.status).toBe("noop");
		expect(r1.deferred).toBe(true);
		expect(c1.calls).toHaveLength(1);
		expect(c1.calls[0]!.text).toContain("DENSE-PRE.");
		expect(exhaustedSingleSegments.size).toBe(1);

		// Cycle 2: skips dense L1-001 immediately and condenses the reducible post-pin pair in one dispatch.
		const c2 = mk();
		const r2 = await runTransactionalFold({ ...c2.deps, exhaustedSingleSegments });
		expect(r2.status).toBe("folded");
		expect(r2.halvingSteps).toBe(1);
		expect(c2.calls).toHaveLength(1);
		expect(c2.calls[0]!.text).toContain("POST-A.");
		expect(c2.calls[0]!.text).toContain("POST-B.");
		expect(c2.calls[0]!.text).not.toContain("DENSE-PRE.");
		expect(r2.state!.segments.map(s => [s.id, s.startEntryId, s.endEntryId])).toEqual([
			["L1-001", "t1a", "t1d"],
			["L2-004", "t2a", "t3d"],
		]);
	});

	test("maxHalvingSteps=0 never marks over-budget reducible Middle as deferred and reports halving disabled", async () => {
		const branch: BranchEntryLike[] = [
			...turnEntries({ id: "t1" }, 0),
			...turnEntries({ id: "t2" }, 1),
			...turnEntries({ id: "tail" }, 2),
		];
		const state: AutobioStateV1 = {
			...createEmptyAutobioState(),
			nextSeq: 3,
			segments: [
				seededSegment("L1-001", 1, "t1", "t1", 1, "SEG-A.", 1_200),
				seededSegment("L1-002", 1, "t2", "t2", 2, "SEG-B.", 1_200),
			],
		};
		const h = harness([...branch, stateEntry("s0", state)], {
			config: { minSummaryTokens: 200, maxHalvingSteps: 0 },
			budgets: { middleBudgetTokens: 1_500 },
			respond: () => reply("Should never be called."),
		});
		const res = await runTransactionalFold(h.deps);
		expect(res.status).toBe("noop");
		expect(res.deferred).toBeUndefined();
		expect(res.reason).toContain("maxHalvingSteps=0");
		expect(h.calls).toHaveLength(0);
	});
});

describe("Anthropic classifier-cot-extraction handling", () => {
	test("omits [my reasoning] and scrubs stored <think> segments across L1 batching and Stage 2 halving", async () => {
		const claudeModel = {
			id: "claude-opus-5-5",
			provider: "anthropic",
			api: "anthropic-messages",
			reasoning: true,
			maxTokens: 128_000,
			contextWindow: 1_000_000,
		} as unknown as Model;
		const iso = new Date(T0).toISOString();
		const turnWithThinking = (id: string, idx: number): BranchEntryLike[] =>
			[
				{
					type: "message",
					id: `${id}a`,
					timestamp: iso,
					message: { role: "user", content: `USER-${id} ${"lorem ipsum dolor ".repeat(140)}`, timestamp: T0 + idx * 60_000 },
				},
				{
					type: "message",
					id: `${id}b`,
					timestamp: iso,
					message: {
						role: "assistant",
						content: [
							{ type: "thinking", thinking: `PRIVATE-THINKING-${id}`, thinkingSignature: "sig" },
							{ type: "text", text: `ANSWER-${id}` },
						],
						stopReason: "stop",
						timestamp: T0 + idx * 60_000 + 1_000,
					},
				},
			] as unknown as BranchEntryLike[];
		const branch = [
			...turnWithThinking("h1", 0),
			...turnWithThinking("old1", 1),
			...turnWithThinking("old2", 2),
			...turnWithThinking("t1", 3),
			...turnWithThinking("t2", 4),
			...turnWithThinking("tail", 5),
		];
		// Seed two existing stored segments (including legacy inline `<think>` and `¶think:` text) so Stage 2 halving fires.
		const existingState = {
			version: 1 as const,
			headEndEntryId: "h1b",
			commitLeafEntryId: "old2b",
			nextSeq: 3,
			prefixGeneration: 1,
			segments: [
				{
					id: "L1-001",
					level: 1,
					startEntryId: "old1a",
					endEntryId: "old1b",
					startTurn: 2,
					endTurn: 2,
					startTimestamp: T0 + 60_000,
					endTimestamp: T0 + 61_000,
					rawTokens: 900,
					summaryTokens: 450,
					toolsUsed: [],
					authoredByModel: "anthropic/claude-opus-5-5",
					summary: `<think>LEGACY-STORED-COT-1</think>\nI finished old1. ${"detail ".repeat(350)}`,
					createdAt: T0 + 62_000,
				},
				{
					id: "L1-002",
					level: 1,
					startEntryId: "old2a",
					endEntryId: "old2b",
					startTurn: 3,
					endTurn: 3,
					startTimestamp: T0 + 120_000,
					endTimestamp: T0 + 121_000,
					rawTokens: 900,
					summaryTokens: 450,
					toolsUsed: [],
					authoredByModel: "anthropic/claude-opus-5-5",
					summary: `¶user: old2\u2588¶think:LEGACY-STORED-SNAP-COT\u2588¶ai:I finished old2. ${"notes ".repeat(350)}`,
					createdAt: T0 + 122_000,
				},
			],
			stats: { foldCount: 2, halvingCount: 0, lastFoldAt: T0 + 122_000, lastFoldTokensBefore: 1800, lastFoldTokensAfter: 900 },
		};
		const branchWithState = [
			...branch,
			{ type: "custom", id: "st1", timestamp: iso, customType: STATE_ENTRY_TYPE, data: existingState } as unknown as BranchEntryLike,
		];
		let callIndex = 0;
		const h = harness(branchWithState, {
			budgets: { headConvTargetTokens: 450, tailTargetTokens: 0, middleBudgetTokens: 500 },
			respond: () => {
				callIndex++;
				return reply(callIndex === 1 ? "I completed t1 and t2 cleanly." : "I consolidated old1 and old2 cleanly.");
			},
		});
		h.live.model = claudeModel;
		const result = await runTransactionalFold(h.deps);
		expect(result.status).toBe("folded");
		// 1 batched L1 pass covering both t1 and t2 + 1 Stage 2 halving pass merging L1-001 & L1-002.
		expect(h.calls).toHaveLength(2);
		expect(result.halvingSteps).toBe(1);
		const l1Text = h.calls[0]!.text;
		const halveText = h.calls[1]!.text;
		expect(l1Text).toContain("USER-h1");
		expect(l1Text).toContain("ANSWER-t1");
		expect(l1Text).toContain("ANSWER-t2");
		expect(halveText).toContain("<memories_to_merge");
		expect(halveText).toContain("I finished old1.");
		expect(halveText).toContain("I finished old2.");
		for (const reqText of [l1Text, halveText]) {
			expect(reqText).not.toContain("PRIVATE-THINKING-");
			expect(reqText).not.toContain("[my reasoning]");
			expect(reqText).not.toContain("LEGACY-STORED-COT-1");
			expect(reqText).not.toContain("LEGACY-STORED-SNAP-COT");
		}
	});

	test("unlockHead folds multi-turn locked Head with zero hindsight and prepends L1 segments without touching existing memories", async () => {
		const raw = branchOf("h1", "h2", "e1", "e2", "u5", "tail");
		const seg1 = seededSegment("L1-001", 1, "e1", "e1", 3, "EXISTING-MEMORY-T3", 450);
		const seg2 = seededSegment("L1-002", 1, "e2", "e2", 4, "EXISTING-MEMORY-T4", 450);
		const baseState: AutobioStateV1 = {
			...createEmptyAutobioState(),
			headEndEntryId: "h2d",
			segments: [seg1, seg2],
			nextSeq: 3,
			commitLeafEntryId: "e2d",
			prefixGeneration: 2,
			stats: { foldCount: 2, halvingCount: 1, lastFoldAt: T0, lastFoldTokensBefore: 3_000, lastFoldTokensAfter: 900 },
		};
		const branch = [...raw, stateEntry("st-base", baseState)];
		let pass = 0;
		const h = harness(branch, {
			// Tight enough so h1 and h2 fold in two separate left-to-right L1 passes, and Middle (900+) is
			// intentionally over middleBudgetTokens (500) to prove unlockHead never runs Stage 2 halving.
			config: { maxInputTokensPerPass: 650, minSummaryTokens: 40, maxSummaryTokens: 200 },
			budgets: { headConvTargetTokens: 0, tailTargetTokens: 0, middleBudgetTokens: 500 },
			respond: () => {
				pass++;
				return reply(pass === 1 ? "I completed head turn one (HEAD-MEM-1)." : "I completed head turn two (HEAD-MEM-2).");
			},
		});

		const result = await runTransactionalFold({ ...h.deps, unlockHead: true });
		expect(result.status).toBe("folded");
		expect(result.halvingSteps).toBe(0);
		expect(h.calls).toHaveLength(2);
		// Pass 1 sees ONLY h1: no <opening_turns>, no h2, no later existing memories, no unfolded/tail turns.
		expect(h.calls[0]!.text).toContain("CANARY-h1");
		expect(h.calls[0]!.text).not.toContain("<opening_turns");
		expect(h.calls[0]!.text).not.toContain("CANARY-h2");
		expect(h.calls[0]!.text).not.toContain("EXISTING-MEMORY-T3");
		expect(h.calls[0]!.text).not.toContain("CANARY-u5");
		expect(h.calls[0]!.text).not.toContain("CANARY-tail");
		// Pass 2 sees ONLY L1-003 (just written for h1) and h2: still zero hindsight of existing segments after Head.
		expect(h.calls[1]!.text).toContain("HEAD-MEM-1");
		expect(h.calls[1]!.text).toContain("CANARY-h2");
		expect(h.calls[1]!.text).not.toContain("<opening_turns");
		expect(h.calls[1]!.text).not.toContain("EXISTING-MEMORY-T3");
		expect(h.calls[1]!.text).not.toContain("EXISTING-MEMORY-T4");
		expect(h.calls[1]!.text).not.toContain("CANARY-u5");

		const next = result.state!;
		expect(next.headEndEntryId).toBeNull();
		expect(next.nextSeq).toBe(5);
		expect(next.prefixGeneration).toBe(3);
		expect(next.stats.foldCount).toBe(4);
		expect(next.stats.halvingCount).toBe(1);
		expect(next.segments.map(s => [s.id, s.startTurn, s.endTurn])).toEqual([
			["L1-003", 1, 1],
			["L1-004", 2, 2],
			["L1-001", 3, 3],
			["L1-002", 4, 4],
		]);
		// Existing segments are preserved bit-for-bit untouched.
		expect(next.segments[2]).toEqual(seg1);
		expect(next.segments[3]).toEqual(seg2);
		expect(result.addedSegments?.map(s => s.id)).toEqual(["L1-003", "L1-004"]);
		expect(result.tokensAfter!).toBeLessThan(result.tokensBefore!);
		expect(result.reason).toContain("2 existing segment(s) untouched");
		expect(result.reason).toContain("run /autobio fold --force to condense");
	});

	test("unlockHead is noop when no Head is locked and strictly atomic on unfit Head turns", async () => {
		const raw = branchOf("h1", { id: "h2", user: GIANT_PROSE }, "e1", "tail");
		const seg1 = seededSegment("L1-001", 1, "e1", "e1", 3, "EXISTING-T3", 200);
		// 1. No locked Head -> noop with zero model calls.
		const unlockedState: AutobioStateV1 = {
			...createEmptyAutobioState(),
			headEndEntryId: null,
			segments: [seg1],
			nextSeq: 2,
			commitLeafEntryId: "e1d",
			prefixGeneration: 1,
		};
		const hNoop = harness([...raw, stateEntry("st-noop", unlockedState)], {});
		const noopRes = await runTransactionalFold({ ...hNoop.deps, unlockHead: true });
		expect(noopRes.status).toBe("noop");
		expect(noopRes.reason).toContain("no opening turns are locked");
		expect(hNoop.calls).toHaveLength(0);

		// 2. Locked 2-turn Head where h1 folds cleanly but h2 is unfit -> strictly atomic (no partial state).
		const lockedState: AutobioStateV1 = { ...unlockedState, headEndEntryId: "h2d" };
		const hUnfit = harness([...raw, stateEntry("st-locked", lockedState)], {
			config: { maxInputTokensPerPass: 2_000, minSummaryTokens: 40, maxSummaryTokens: 200 },
			budgets: { headConvTargetTokens: 0, tailTargetTokens: 0 },
			respond: () => reply("I summarized h1 cleanly."),
		});
		const unfitRes = await runTransactionalFold({ ...hUnfit.deps, unlockHead: true });
		expect(unfitRes.status).toBe("unfit");
		expect(unfitRes.state).toBeUndefined();
		expect(hUnfit.calls).toHaveLength(1);
	});

	test("unlockHead ahead of archived segments preserves wire order and prevents live-before-archived Stage 2 merges", async () => {
		const iso = new Date(T0).toISOString();
		const h1 = turnEntries({ id: "h1" }, 0);
		const tail = turnEntries({ id: "t4" }, 3);
		const anchor: BranchEntryLike = {
			type: "custom",
			id: "anc-1",
			timestamp: iso,
			customType: ARCHIVE_ANCHOR_ENTRY_TYPE,
			data: { version: 1, skippedTurns: 2, startTurn: 2, endTurn: 3 },
		} as BranchEntryLike;
		const arch1: FoldSegment = {
			...seededSegment("L1-001", 1, "a2", "a2", 2, "ARCHIVED-T2", 400),
			archived: true,
			anchorEntryId: "anc-1",
		};
		const arch2: FoldSegment = {
			...seededSegment("L1-002", 1, "a3", "a3", 3, "ARCHIVED-T3", 400),
			archived: true,
			anchorEntryId: "anc-1",
		};
		const baseState: AutobioStateV1 = {
			...createEmptyAutobioState(),
			headEndEntryId: "h1d",
			segments: [arch1, arch2],
			nextSeq: 3,
			commitLeafEntryId: "h1d",
			prefixGeneration: 1,
		};
		const branch = [...h1, anchor, ...tail, stateEntry("st-arch", baseState)];
		const h = harness(branch, {
			config: { minSummaryTokens: 40, maxSummaryTokens: 200 },
			budgets: { headConvTargetTokens: 0, tailTargetTokens: 0, middleBudgetTokens: 1_200 },
			respond: () => reply("I unlocked and folded head turn 1 (LIVE-HEAD-MEM)."),
		});
		const unlocked = await runTransactionalFold({ ...h.deps, unlockHead: true });
		expect(unlocked.status).toBe("folded");
		const nextState = unlocked.state!;
		expect(nextState.headEndEntryId).toBeNull();
		expect(nextState.segments.map(s => [s.id, Boolean(s.archived), s.startTurn, s.endTurn])).toEqual([
			["L1-003", false, 1, 1],
			["L1-001", true, 2, 2],
			["L1-002", true, 3, 3],
		]);

		// Verify validity and wire compilation order: [L1-003 (live)] -> [L1-001 (archived)] -> [L1-002 (archived)] -> [t4].
		const branchAfter = [...branch, stateEntry("st-unlocked", nextState)];
		const snapAfter = buildActiveBranchSnapshot(branchAfter, MODEL);
		expect(isValidAutobioState(snapAfter.state, snapAfter.entryIndexById, snapAfter.turns)).toBe(true);
		const liveMsgs = snapAfter.records.map(r => {
			const msg = r.message as Record<string, unknown>;
			return (msg.role === "assistant" && !msg.api ? { ...msg, api: MODEL.api } : msg) as never;
		});
		const compiled = compileContextView({ messages: liveMsgs, snapshot: snapAfter, model: MODEL });
		expect(compiled.changed).toBe(true);
		const wire = JSON.stringify(compiled.messages);
		const iHead = wire.indexOf("LIVE-HEAD-MEM");
		const iArch1 = wire.indexOf("ARCHIVED-T2");
		const iArch2 = wire.indexOf("ARCHIVED-T3");
		const iTail = wire.indexOf("CANARY-t4");
		expect(iHead).toBeGreaterThan(-1);
		expect(iArch1).toBeGreaterThan(iHead);
		expect(iArch2).toBeGreaterThan(iArch1);
		expect(iTail).toBeGreaterThan(iArch2);
		expect(wire).not.toContain("CANARY-h1");

		// Now run a normal Stage 2 halving fold with tight Middle budget: live L1-003 MUST NOT merge with archived L1-001.
		const hHalve = harness(branchAfter, {
			config: { minSummaryTokens: 40, maxSummaryTokens: 200, maxHalvingSteps: 2 },
			budgets: { headConvTargetTokens: 0, tailTargetTokens: 0, middleBudgetTokens: 500 },
			respond: call => {
				if (call.text.includes("LIVE-HEAD-MEM")) {
					// Refuse single-segment compression of live L1-003 so Stage 2 moves on to the archived run.
					return reply(`I kept live head dense. ${"dense ".repeat(140)}`);
				}
				return reply("I condensed archived turns 2 and 3 (CONDENSED-ARCH-2-3).");
			},
		});
		const halved = await runTransactionalFold(hHalve.deps);
		expect(halved.status).toBe("folded");
		expect(halved.state!.segments.map(s => [s.id, Boolean(s.archived), s.startTurn, s.endTurn])).toEqual([
			["L1-003", false, 1, 1],
			["L2-004", true, 2, 3],
		]);
		expect(halved.state!.segments[1]!.startEntryId).toBe("a2a");
		expect(halved.state!.segments[1]!.endEntryId).toBe("a3d");
		expect(halved.state!.segments[1]!.anchorEntryId).toBe("anc-1");
	});

	test("unlockHead splits Head turns across dropped archive turn gaps instead of spanning missing turns", async () => {
		const iso = new Date(T0).toISOString();
		const h1 = turnEntries({ id: "h1" }, 0);
		const gapAnchor: BranchEntryLike = {
			type: "custom",
			id: "anc-gap",
			timestamp: iso,
			customType: ARCHIVE_ANCHOR_ENTRY_TYPE,
			data: { version: 1, skippedTurns: 2, startTurn: 2, endTurn: 3 },
		} as BranchEntryLike;
		const h4 = turnEntries({ id: "h4" }, 3);
		const e5 = turnEntries({ id: "e5" }, 4);
		const tail = turnEntries({ id: "t6" }, 5);
		const seg5 = seededSegment("L1-001", 1, "e5", "e5", 5, "EXISTING-T5", 200);
		const baseState: AutobioStateV1 = {
			...createEmptyAutobioState(),
			headEndEntryId: "h4d",
			segments: [seg5],
			nextSeq: 2,
			commitLeafEntryId: "e5d",
			prefixGeneration: 1,
		};
		const branch = [...h1, gapAnchor, ...h4, ...e5, ...tail, stateEntry("st-gap", baseState)];
		let pass = 0;
		const h = harness(branch, {
			config: { maxInputTokensPerPass: 50_000, minSummaryTokens: 40, maxSummaryTokens: 200 },
			budgets: { headConvTargetTokens: 0, tailTargetTokens: 0, middleBudgetTokens: 2_000 },
			respond: () => {
				pass++;
				return reply(pass === 1 ? "I remembered turn 1 before gap." : "I remembered turn 4 after gap.");
			},
		});
		const res = await runTransactionalFold({ ...h.deps, unlockHead: true });
		expect(res.status).toBe("folded");
		expect(h.calls).toHaveLength(2);
		expect(h.calls[0]!.text).toContain("CANARY-h1");
		expect(h.calls[0]!.text).not.toContain("CANARY-h4");
		expect(h.calls[1]!.text).toContain("CANARY-h4");
		expect(res.state!.headEndEntryId).toBeNull();
		expect(res.state!.segments.map(s => [s.id, s.startTurn, s.endTurn, s.startEntryId, s.endEntryId])).toEqual([
			["L1-002", 1, 1, "h1a", "h1d"],
			["L1-003", 4, 4, "h4a", "h4d"],
			["L1-001", 5, 5, "e5a", "e5d"],
		]);
		const snapAfter = buildActiveBranchSnapshot([...branch, stateEntry("st-after-gap", res.state!)], MODEL);
		expect(isValidAutobioState(snapAfter.state, snapAfter.entryIndexById, snapAfter.turns)).toBe(true);
	});
});
