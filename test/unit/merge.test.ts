import { describe, expect, test } from "bun:test";
import type { AssistantMessage, Context, Model, SimpleStreamOptions } from "@oh-my-pi/pi-ai";
import { type BranchEntryLike, buildActiveBranchSnapshot, createEmptyAutobioState } from "../../src/branch.ts";
import { DEFAULT_PROFILE_CONFIG } from "../../src/config.ts";
import { AUTOBIO_PIN_CUSTOM_TYPE, STATE_ENTRY_TYPE } from "../../src/env.ts";
import type { CompleteFn } from "../../src/fold.ts";
import { runRangeSummary } from "../../src/merge.ts";
import type { AutobioProfileConfig, AutobioStateV1, EffectiveBudgets, FoldSegment, SummarizeRangeOptions } from "../../src/types.ts";

const T0 = 1_796_000_000_000;
const MODEL = { id: "m1", provider: "test", api: "openai-completions", maxTokens: 8_000, contextWindow: 100_000 } as unknown as Model;

function turnEntries(id: string, index: number, text?: string): BranchEntryLike[] {
	const ts = T0 + index * 60_000;
	const iso = new Date(ts).toISOString();
	return [
		{
			type: "message",
			id: `${id}u`,
			timestamp: iso,
			message: { role: "user", content: text ?? `PROMPT-${id} ${"work detail ".repeat(80)}`, timestamp: ts },
		} as BranchEntryLike,
		{
			type: "message",
			id: `${id}a`,
			timestamp: iso,
			message: {
				role: "assistant",
				content: [{ type: "text", text: `REPLY-${id} observed FINDING-${id}.` }],
				stopReason: "stop",
				timestamp: ts + 1_000,
			},
		} as BranchEntryLike,
	];
}

function pinEntry(id: string, index: number, content: string, label?: string): BranchEntryLike {
	const ts = T0 + index * 60_000;
	return {
		type: "custom_message",
		id,
		timestamp: new Date(ts).toISOString(),
		customType: AUTOBIO_PIN_CUSTOM_TYPE,
		content,
		display: true,
		attribution: "user",
		...(label ? { details: { label } } : {}),
	} as BranchEntryLike;
}

function stateEntry(id: string, state: AutobioStateV1): BranchEntryLike {
	return { type: "custom", id, timestamp: new Date(T0).toISOString(), customType: STATE_ENTRY_TYPE, data: state } as BranchEntryLike;
}

function budgetsOf(overrides: Partial<EffectiveBudgets> = {}): EffectiveBudgets {
	return {
		windowTokens: 100_000,
		effectiveBudget: 100_000,
		fixedOverheadTokens: 0,
		headConvTargetTokens: 0,
		tailTargetTokens: 500,
		middleBudgetTokens: 20_000,
		softThresholdTokens: 70_000,
		autoThresholdTokens: 80_000,
		hardThresholdTokens: 90_000,
		targetTokens: 55_000,
		...overrides,
	};
}

function reply(text: string, overrides: Partial<AssistantMessage> = {}): AssistantMessage {
	return {
		role: "assistant",
		content: text ? [{ type: "text", text }] : [],
		api: MODEL.api,
		provider: MODEL.provider,
		model: MODEL.id,
		usage: { input: 200, output: 80, cacheRead: 10, cacheWrite: 0, totalTokens: 290, cost: { input: 0.001, output: 0.002, cacheRead: 0, cacheWrite: 0, total: 0.003 } },
		stopReason: "stop",
		timestamp: T0,
		...overrides,
	};
}

function makeDeps(
	branch: BranchEntryLike[],
	options: SummarizeRangeOptions,
	overrides: {
		model?: Model | undefined;
		secrets?: boolean;
		config?: Partial<AutobioProfileConfig>;
		budgets?: Partial<EffectiveBudgets>;
		respond?: (context: Context, index: number, opts?: SimpleStreamOptions) => AssistantMessage | Promise<AssistantMessage>;
	} = {},
) {
	const calls: Array<{ context: Context; text: string; options?: SimpleStreamOptions }> = [];
	const live = { secrets: overrides.secrets ?? false, gen: 1, model: "model" in overrides ? overrides.model : MODEL };
	const completeFn: CompleteFn = async (_model, context, callOpts) => {
		const text = `${(context.systemPrompt ?? []).join("\n")}\n${context.messages.map(m => (typeof m.content === "string" ? m.content : "")).join("\n")}`;
		if (overrides.respond) {
			// Let tests mutate live state before beforeDispatch runs (simulating a provider-slot wait).
			const res = await overrides.respond(context, calls.length, callOpts);
			callOpts?.beforeDispatch?.();
			calls.push({ context, text, options: callOpts });
			return res;
		}
		callOpts?.beforeDispatch?.();
		calls.push({ context, text, options: callOpts });
		return reply(`I completed pass ${calls.length} cleanly.`);
	};
	const deps = {
		sessionId: "sess-merge",
		sessionGeneration: live.gen,
		getSessionGeneration: () => live.gen,
		getModel: () => live.model,
		getSnapshot: () => buildActiveBranchSnapshot(branch, live.model),
		config: { ...DEFAULT_PROFILE_CONFIG, ...overrides.config },
		budgets: budgetsOf(overrides.budgets),
		isSecretsEnabled: () => live.secrets,
		getApiKeyResolver: () => "test-key",
		options,
		completeFn,
		personaName: "fork-worker",
	};
	return { deps, calls, live };
}

describe("runRangeSummary", () => {
	test("defaults to latest autobio-pin through leaf, combines post-pin segments and verbatim turns, excludes pre-pin history, and meters usage", async () => {
		const postSeg: FoldSegment = {
			id: "L1-002",
			level: 1,
			startEntryId: "t3u",
			endEntryId: "t3a",
			startTurn: 4,
			endTurn: 4,
			startTimestamp: T0 + 180_000,
			endTimestamp: T0 + 181_000,
			rawTokens: 400,
			summaryTokens: 60,
			toolsUsed: ["read"],
			authoredByModel: "test/m1",
			summary: "I analyzed POST-SEG-FACT in src/worker.ts.",
			createdAt: T0 + 200_000,
		};
		const preSeg: FoldSegment = {
			id: "L1-001",
			level: 1,
			startEntryId: "t1u",
			endEntryId: "t1a",
			startTurn: 1,
			endTurn: 1,
			startTimestamp: T0,
			endTimestamp: T0 + 1_000,
			rawTokens: 400,
			summaryTokens: 60,
			toolsUsed: [],
			authoredByModel: "test/m1",
			summary: "PRE-PIN-SECRET-SEG happened in parent.",
			createdAt: T0 + 10_000,
		};
		const branch: BranchEntryLike[] = [
			...turnEntries("t1", 0, "PRE-PIN-RAW-1"),
			...turnEntries("t2", 1, "PRE-PIN-RAW-2"),
			pinEntry("pin1", 2, "FORK-IDENTITY: investigate cache alignment", "fork:cache"),
			...turnEntries("t3", 3, "POST-FOLDED-TURN"),
			...turnEntries("t4", 4, "POST-VERBATIM-TURN"),
			stateEntry("s1", { ...createEmptyAutobioState(), nextSeq: 3, segments: [preSeg, postSeg] }),
		];
		const observedUsage: number[] = [];
		const { deps, calls } = makeDeps(branch, {
			budgetTokens: 600,
			focus: "Highlight cache alignment verdict",
			onUsage: usage => observedUsage.push(usage.totalTokens),
		});

		const result = await runRangeSummary(deps);
		expect(result.status).toBe("ok");
		expect(result.fromEntryId).toBe("pin1");
		expect(result.toEntryId).toBe("s1");
		expect(result.lastIncludedEntryId).toBe("t4a");
		expect(result.verbatimTurnsIncluded).toBe(1);
		expect(result.passes).toBe(1);
		expect(result.usage).toEqual({ input: 200, output: 80, cacheRead: 10, cacheWrite: 0, totalTokens: 290, costTotal: 0.003 });
		expect(observedUsage).toEqual([290]);
		expect(calls).toHaveLength(1);
		const req = calls[0]!.text;
		expect(req).toContain('<anchor_marker turn="3" label="fork:cache">');
		expect(req).toContain("FORK-IDENTITY: investigate cache alignment");
		expect(req).toContain("POST-SEG-FACT");
		expect(req).toContain("POST-VERBATIM-TURN");
		expect(req).toContain("Highlight cache alignment verdict");
		expect(req).not.toContain("PRE-PIN-RAW-1");
		expect(req).not.toContain("PRE-PIN-RAW-2");
		expect(req).not.toContain("PRE-PIN-SECRET-SEG");
	});

	test("falls back to full active branch when no pin exists and honors explicit fromEntryId/toEntryId", async () => {
		const branch: BranchEntryLike[] = [
			...turnEntries("t1", 0, "TURN-ONE"),
			...turnEntries("t2", 1, "TURN-TWO"),
			...turnEntries("t3", 2, "TURN-THREE"),
		];
		const full = makeDeps(branch, { budgetTokens: 400 });
		const r1 = await runRangeSummary(full.deps);
		expect(r1.status).toBe("ok");
		expect(r1.fromEntryId).toBe("t1u");
		expect(r1.toEntryId).toBe("t3a");
		expect(r1.verbatimTurnsIncluded).toBe(3);

		const sliced = makeDeps(branch, { fromEntryId: "t2u", toEntryId: "t2a", budgetTokens: 400 });
		const r2 = await runRangeSummary(sliced.deps);
		expect(r2.status).toBe("ok");
		expect(sliced.calls[0]!.text).toContain("TURN-TWO");
		expect(sliced.calls[0]!.text).not.toContain("TURN-ONE");
		expect(sliced.calls[0]!.text).not.toContain("TURN-THREE");
	});

	test("uses hierarchical map-reduce when post-pin work exceeds maxInputTokensPerPass, keeping anchor_marker on every pass", async () => {
		const branch: BranchEntryLike[] = [
			pinEntry("pin1", 0, "FORK-ANCHOR: long investigation", "fork:long"),
			...turnEntries("t1", 1, `CHUNK-A ${"alpha beta ".repeat(220)}`),
			...turnEntries("t2", 2, `CHUNK-B ${"gamma delta ".repeat(220)}`),
			...turnEntries("t3", 3, `CHUNK-C ${"epsilon zeta ".repeat(220)}`),
			...turnEntries("t4", 4, `CHUNK-D ${"eta theta ".repeat(220)}`),
		];
		const { deps, calls } = makeDeps(
			branch,
			{ budgetTokens: 400 },
			{
				config: { maxInputTokensPerPass: 900, minSummaryTokens: 100 },
				respond: (_ctx, index) => reply(`Condensed pass ${index + 1}: key facts retained.`),
			},
		);

		const result = await runRangeSummary(deps);
		expect(result.status).toBe("ok");
		expect(result.passes).toBeGreaterThanOrEqual(3);
		expect(result.usage!.totalTokens).toBe(290 * result.passes!);
		for (const call of calls) {
			expect(call.text).toContain("FORK-ANCHOR: long investigation");
		}
		expect(calls.at(-1)!.text).toContain("[Condensed span");
	});

	test("fails closed on secrets, empty post-pin range, bad entry id, bad budget, and abort inside onUsage", async () => {
		const pinOnly = [pinEntry("pin1", 0, "FORK-ANCHOR")];
		expect((await runRangeSummary(makeDeps(pinOnly, { budgetTokens: 400 }).deps)).status).toBe("empty");

		const branch = [...turnEntries("t1", 0), pinEntry("pin1", 1, "ANCHOR"), ...turnEntries("t2", 2)];
		expect((await runRangeSummary(makeDeps(branch, { budgetTokens: 400 }, { secrets: true }).deps)).status).toBe("blocked");
		expect((await runRangeSummary(makeDeps(branch, { budgetTokens: 0 }).deps)).status).toBe("error");
		expect((await runRangeSummary(makeDeps(branch, { fromEntryId: "missing", budgetTokens: 400 }).deps)).status).toBe("error");

		// Abort triggered by onUsage halts before subsequent map-reduce passes.
		const ac = new AbortController();
		const bigBranch = [
			pinEntry("pin1", 0, "ANCHOR"),
			...turnEntries("t1", 1, "one ".repeat(400)),
			...turnEntries("t2", 2, "two ".repeat(400)),
			...turnEntries("t3", 3, "three ".repeat(400)),
		];
		const aborted = makeDeps(
			bigBranch,
			{
				budgetTokens: 400,
				signal: ac.signal,
				onUsage: () => ac.abort(),
			},
			{ config: { maxInputTokensPerPass: 700, minSummaryTokens: 100 } },
		);
		const rAbort = await runRangeSummary(aborted.deps);
		expect(rAbort.status).toBe("aborted");
		expect(aborted.calls).toHaveLength(1);
	});

	test("clips interior-entry ranges strictly so pre-start and post-end entries of the same turn are never disclosed", async () => {
		const ts = T0;
		const branch: BranchEntryLike[] = [
			{
				type: "message",
				id: "u1",
				timestamp: new Date(ts).toISOString(),
				message: { role: "user", content: "PRE-RANGE-USER-SECRET", timestamp: ts },
			} as BranchEntryLike,
			{
				type: "message",
				id: "a1",
				timestamp: new Date(ts + 1_000).toISOString(),
				message: {
					role: "assistant",
					content: [{ type: "toolCall", id: "tc1", name: "read", arguments: { path: "PRE-RANGE-ARG.txt" } }],
					stopReason: "toolUse",
					timestamp: ts + 1_000,
				},
			} as BranchEntryLike,
			{
				type: "message",
				id: "tr1",
				timestamp: new Date(ts + 2_000).toISOString(),
				message: {
					role: "toolResult",
					toolCallId: "tc1",
					toolName: "read",
					content: [{ type: "text", text: "IN-RANGE-TOOL-PAYLOAD" }],
					isError: false,
					timestamp: ts + 2_000,
				},
			} as BranchEntryLike,
			{
				type: "message",
				id: "a2",
				timestamp: new Date(ts + 3_000).toISOString(),
				message: {
					role: "assistant",
					content: [{ type: "text", text: "POST-RANGE-ASSISTANT-SECRET" }],
					stopReason: "stop",
					timestamp: ts + 3_000,
				},
			} as BranchEntryLike,
		];
		const { deps, calls } = makeDeps(branch, { fromEntryId: "tr1", toEntryId: "tr1", budgetTokens: 300 });
		const result = await runRangeSummary(deps);
		expect(result.status).toBe("ok");
		expect(result.fromEntryId).toBe("tr1");
		expect(result.toEntryId).toBe("tr1");
		expect(result.lastIncludedEntryId).toBe("tr1");
		expect(calls).toHaveLength(1);
		expect(calls[0]!.text).toContain("IN-RANGE-TOOL-PAYLOAD");
		expect(calls[0]!.text).not.toContain("PRE-RANGE-USER-SECRET");
		expect(calls[0]!.text).not.toContain("PRE-RANGE-ARG.txt");
		expect(calls[0]!.text).not.toContain("POST-RANGE-ASSISTANT-SECRET");
	});

	test("resolves a mid-exchange pin to its exact record ID, renders only the pin as anchor, and retains post-pin records as work", async () => {
		const ts = T0;
		const branch: BranchEntryLike[] = [
			{
				type: "message",
				id: "u1",
				timestamp: new Date(ts).toISOString(),
				message: { role: "user", content: "PRE-EXCHANGE-USER-SECRET", timestamp: ts },
			} as BranchEntryLike,
			{
				type: "message",
				id: "a1",
				timestamp: new Date(ts + 1_000).toISOString(),
				message: {
					role: "assistant",
					content: [{ type: "toolCall", id: "tc1", name: "read", arguments: { path: "PRE-EXCHANGE-ARG.txt" } }],
					stopReason: "toolUse",
					timestamp: ts + 1_000,
				},
			} as BranchEntryLike,
			pinEntry("pin-mid", 2, "MID-EXCHANGE-PIN-MARKER", "fork:mid"),
			{
				type: "message",
				id: "tr1",
				timestamp: new Date(ts + 3_000).toISOString(),
				message: {
					role: "toolResult",
					toolCallId: "tc1",
					toolName: "read",
					content: [{ type: "text", text: "POST-MID-PIN-RESULT" }],
					isError: false,
					timestamp: ts + 3_000,
				},
			} as BranchEntryLike,
			{
				type: "message",
				id: "a2",
				timestamp: new Date(ts + 4_000).toISOString(),
				message: {
					role: "assistant",
					content: [{ type: "text", text: "POST-MID-PIN-CONCLUSION" }],
					stopReason: "stop",
					timestamp: ts + 4_000,
				},
			} as BranchEntryLike,
		];
		const { deps, calls } = makeDeps(branch, { budgetTokens: 350 });
		const result = await runRangeSummary(deps);
		expect(result.status).toBe("ok");
		expect(result.fromEntryId).toBe("pin-mid");
		expect(result.toEntryId).toBe("a2");
		expect(result.lastIncludedEntryId).toBe("a2");
		expect(result.verbatimTurnsIncluded).toBe(1);
		expect(calls).toHaveLength(1);
		const req = calls[0]!.text;
		const anchorMatch = /<anchor_marker[^>]*>([\s\S]*?)<\/anchor_marker>/.exec(req);
		expect(anchorMatch).not.toBeNull();
		expect(anchorMatch![1]).toContain("MID-EXCHANGE-PIN-MARKER");
		expect(anchorMatch![1]).not.toContain("POST-MID-PIN-RESULT");
		expect(req).toContain("POST-MID-PIN-RESULT");
		expect(req).toContain("POST-MID-PIN-CONCLUSION");
		expect(req).not.toContain("PRE-EXCHANGE-USER-SECRET");
		expect(req).not.toContain("PRE-EXCHANGE-ARG.txt");
	});

	test("beforeDispatch aborts before sending if session generation or model changes while awaiting provider slot", async () => {
		const branch = [pinEntry("pin1", 0, "ANCHOR"), ...turnEntries("t1", 1, "WORK-PAYLOAD")];
		const genSwitch = makeDeps(branch, { budgetTokens: 350 }, {
			respond: () => {
				genSwitch.live.gen++;
				return reply("should never dispatch");
			},
		});
		const rGen = await runRangeSummary(genSwitch.deps);
		expect(rGen.status).toBe("aborted");
		expect(genSwitch.calls).toHaveLength(0);

		const modelSwitch = makeDeps(branch, { budgetTokens: 350 }, {
			respond: () => {
				modelSwitch.live.model = { ...MODEL, id: "m2" } as unknown as Model;
				return reply("should never dispatch");
			},
		});
		const rModel = await runRangeSummary(modelSwitch.deps);
		expect(rModel.status).toBe("aborted");
		expect(modelSwitch.calls).toHaveLength(0);
	});

	test("enforces maxInputTokensPerPass on a lone oversized turn identically to multi-item mode without dispatching", async () => {
		const hugeText = "oversized payload token ".repeat(600);
		const branch = [pinEntry("pin1", 0, "ANCHOR"), ...turnEntries("t1", 1, hugeText)];
		const { deps, calls } = makeDeps(branch, { budgetTokens: 300 }, { config: { maxInputTokensPerPass: 150 } });
		const result = await runRangeSummary(deps);
		expect(result.status).toBe("unfit");
		expect(calls).toHaveLength(0);
	});
});

describe("runRangeSummary Anthropic classifier-cot-extraction", () => {
	test("omits thinking blocks and [my reasoning] legend for Anthropic models", async () => {
		const claudeModel = {
			id: "claude-fable-5-2",
			provider: "anthropic",
			api: "anthropic-messages",
			reasoning: true,
			maxTokens: 128_000,
			contextWindow: 1_000_000,
		} as unknown as Model;
		const iso = new Date(T0).toISOString();
		const branch = [
			pinEntry("pin1", 0, "FORK-ANCHOR", "fork:claude"),
			{
				type: "message",
				id: "u1",
				timestamp: iso,
				message: { role: "user", content: "Investigate bug", timestamp: T0 + 60_000 },
			},
			{
				type: "message",
				id: "a1",
				timestamp: iso,
				message: {
					role: "assistant",
					content: [
						{ type: "thinking", thinking: "PRIVATE-MERGE-COT-SECRET", thinkingSignature: "sig" },
						{ type: "text", text: "VISIBLE-MERGE-FINDING" },
					],
					stopReason: "stop",
					timestamp: T0 + 61_000,
				},
			},
		] as BranchEntryLike[];
		const { deps, calls } = makeDeps(branch, { budgetTokens: 350 }, { model: claudeModel });
		const res = await runRangeSummary(deps);
		expect(res.status).toBe("ok");
		expect(calls).toHaveLength(1);
		expect(calls[0]!.text).toContain("VISIBLE-MERGE-FINDING");
		expect(calls[0]!.text).not.toContain("PRIVATE-MERGE-COT-SECRET");
		expect(calls[0]!.text).not.toContain("[my reasoning]");
	});
});
