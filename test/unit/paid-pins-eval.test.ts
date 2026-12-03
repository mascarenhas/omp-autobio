import { describe, expect, test } from "bun:test";
import { buildL1FoldRequest, buildRangeSummaryRequest } from "../../src/prompts.ts";
import type { FoldSegment, TurnUnit } from "../../src/types.ts";
import {
	auditMergeWireCalls,
	classifyPrePinFoldCalls,
	computeWorstCaseReservationUsd,
	createSpendLedger,
	extractChatPayloadText,
	validateAuthorizedModel,
} from "../e2e/paid-pins-merge.ts";
import {
	computeUsd,
	extractOpenAiUsage,
	parseTerminalOpenAiJsonUsage,
	parseTerminalOpenAiStreamUsage,
} from "../e2e/paid-pins-observer.ts";

function makeTurn(turn: number, text: string, pinned = false, pinLabel?: string): TurnUnit {
	return {
		turn,
		startEntryId: `e${turn}a`,
		endEntryId: `e${turn}b`,
		entryIds: [`e${turn}a`],
		startTimestamp: turn * 1_000,
		endTimestamp: turn * 1_000 + 500,
		entries: [
			{
				entryId: `e${turn}a`,
				branchIndex: turn,
				entryType: pinned ? "custom_message" : "message",
				role: pinned ? "custom" : "user",
				timestamp: turn * 1_000,
				plainText: text,
				estimatedTokens: 20,
				toolsUsed: [],
				message: { role: "user", content: text, timestamp: turn * 1_000 },
				...(pinned ? { customType: "autobio-pin", pinLabel } : {}),
			},
		],
		estimatedTokens: 20,
		toolsUsed: [],
		...(pinned ? { pinned: true, pinLabel } : {}),
	};
}

function makeSeg(id: string, startTurn: number, endTurn: number, summary: string): FoldSegment {
	return {
		id,
		level: 2,
		startEntryId: `e${startTurn}a`,
		endEntryId: `e${endTurn}b`,
		startTurn,
		endTurn,
		startTimestamp: startTurn * 1_000,
		endTimestamp: endTurn * 1_000 + 500,
		rawTokens: 400,
		summaryTokens: 120,
		toolsUsed: [],
		authoredByModel: "opencode-go/deepseek-v4.1-flash",
		summary,
		createdAt: 10_000,
	};
}

describe("paid-pins-merge audit helpers (zero-spend deterministic fixtures)", () => {
	test("classifyPrePinFoldCalls decodes serialized OpenAI JSON chat payloads (escaped turns quotes) and detects hindsight leaks", () => {
		const preReq = buildL1FoldRequest({
			headTurns: [],
			priorSegments: [],
			sliceTurns: [makeTurn(1, "Read PRE-ALPHA-1111"), makeTurn(2, "Read PRE-BETA-2222")],
			targetTokens: 200,
		});
		const postReq = buildL1FoldRequest({
			headTurns: [],
			priorSegments: [makeSeg("L1-001", 1, 2, "I read PRE-ALPHA-1111 and PRE-BETA-2222.")],
			priorPinnedTurns: [makeTurn(3, "FORK-ANCHOR-9999", true, "fork:audit")],
			sliceTurns: [makeTurn(4, "Read POST-SHARD1-3333")],
			targetTokens: 200,
		});
		// Actual serialized OpenAI chat-completions JSON payloads (quotes inside messages are JSON-escaped as \").
		const preWire = JSON.stringify({
			model: "deepseek-v4.1-flash",
			messages: [
				{ role: "system", content: preReq.systemPrompt },
				{ role: "user", content: preReq.userText },
			],
		});
		const postWire = JSON.stringify({
			model: "deepseek-v4.1-flash",
			messages: [
				{ role: "system", content: postReq.systemPrompt },
				{ role: "user", content: postReq.userText },
			],
		});
		// Sanity: raw JSON genuinely escapes the quotes around turns="1-2".
		expect(preWire).toContain('turns=\\"1-2\\"');
		expect(extractChatPayloadText(preWire)).toContain('<span_to_remember turns="1-2">');

		const clean = classifyPrePinFoldCalls(
			[{ payloadJson: preWire }, { payloadJson: postWire }],
			new Set(["1-2"]),
			["FORK-ANCHOR-9999", "POST-SHARD1-3333"],
		);
		expect(clean.matched).toHaveLength(1);
		expect(clean.leaks).toEqual([]);

		// Negative oracle: injecting a post-pin token into the pre-pin request is caught.
		const leakyPreWire = JSON.stringify({
			model: "deepseek-v4.1-flash",
			messages: [
				{ role: "system", content: preReq.systemPrompt },
				{ role: "user", content: `${preReq.userText}\nLEAKED FORK-ANCHOR-9999` },
			],
		});
		const leaky = classifyPrePinFoldCalls(
			[{ payloadJson: leakyPreWire }],
			new Set(["1-2"]),
			["FORK-ANCHOR-9999", "POST-SHARD1-3333"],
		);
		expect(leaky.matched).toHaveLength(1);
		expect(leaky.leaks).toEqual(["FORK-ANCHOR-9999"]);
	});

	test("auditMergeWireCalls parses serialized chat JSON for <span_to_summarize>, rendered segments, post4 verbatim, and pre-pin leaks", () => {
		const req = buildRangeSummaryRequest({
			anchorPin: makeTurn(3, "FORK-ANCHOR-9999", true, "fork:audit"),
			items: [
				{ kind: "segment", segment: makeSeg("L2-004", 4, 5, "Post-fork shards POST-SHARD1 and POST-SHARD2.") },
				{ kind: "turn", turn: makeTurn(6, "Verbatim tail POST-TAIL4-7777") },
			],
			targetTokens: 300,
			isIntermediate: false,
		});
		const wire = JSON.stringify({
			model: "deepseek-v4.1-flash",
			messages: [
				{ role: "system", content: req.systemPrompt },
				{ role: "user", content: req.userText },
			],
		});
		const ok = auditMergeWireCalls([{ payloadJson: wire }], {
			forkToken: "FORK-ANCHOR-9999",
			expectedPostSegmentIds: ["L2-004"],
			expectedPriorVerbatimToken: "POST-TAIL4-7777",
			forbiddenPreTokens: ["PRE-ALPHA-1111"],
		});
		expect(ok.passes).toBe(1);
		expect(ok.allPassesAnchored).toBe(true);
		expect(ok.preLeaks).toEqual([]);
		expect(ok.hasAllRenderedPostSegs).toBe(true);
		expect(ok.hasPriorVerbatimInSpan).toBe(true);
	});
	test("validateAuthorizedModel accepts fixed-rate HTTP openai-completions and rejects tiered, time-based, service-tier, priority-lane, gateway, and non-completions routes", () => {
		const base = {
			provider: "opencode-go",
			id: "deepseek-v4.1-flash",
			api: "openai-completions",
			baseUrl: "https://opencode.ai/inference/go/v1",
			contextWindow: 1_000_000,
			maxTokens: 384_000,
			cost: { input: 0.15, output: 0.6, cacheRead: 0.003, cacheWrite: 0 },
		};
		expect(validateAuthorizedModel("opencode-go/deepseek-v4.1-flash", base).ok).toBe(true);
		expect(
			validateAuthorizedModel("x/m", { ...base, cost: { ...base.cost, longContext: { inputThreshold: 128_000, input: 1, output: 2, cacheRead: 0, cacheWrite: 0 } } }).ok,
		).toBe(false);
		expect(
			validateAuthorizedModel("x/m", { ...base, cost: { ...base.cost, timeBased: { offPeakMultiplier: 0.5, peakWindows: [] } } }).ok,
		).toBe(false);
		expect(validateAuthorizedModel("x/m", { ...base, serviceTierCost: { priority: 2 } }).ok).toBe(false);
		expect(validateAuthorizedModel("x/m", { ...base, serviceTiers: ["priority"] }).ok).toBe(false);
		expect(validateAuthorizedModel("x/m", { ...base, priorityLane: { id: "fast" } }).ok).toBe(false);
		expect(validateAuthorizedModel("x/m", { ...base, pricingStatus: "variable" }).ok).toBe(false);
		expect(validateAuthorizedModel("openrouter/deepseek", { ...base, provider: "openrouter" }).ok).toBe(false);
		expect(validateAuthorizedModel("cline-pass/deepseek", { ...base, provider: "cline-pass" }).ok).toBe(false);
		expect(validateAuthorizedModel("openai/gpt-5", { ...base, api: "openai-responses" }).ok).toBe(false);
	});

	test("parent SpendLedger rejects non-default service_tier before admitting request", async () => {
		const auth = validateAuthorizedModel("opencode-go/deepseek-v4.1-flash", {
			provider: "opencode-go",
			id: "deepseek-v4.1-flash",
			api: "openai-completions",
			baseUrl: "https://opencode.ai/inference/go/v1",
			contextWindow: 1_000_000,
			maxTokens: 384_000,
			cost: { input: 0.15, output: 0.6, cacheRead: 0.003, cacheWrite: 0 },
		});
		expect(auth.ok).toBe(true);
		if (!auth.ok) return;
		const ledger = createSpendLedger(5, auth.target);
		try {
			const res = await fetch(`${ledger.url}/reserve`, {
				method: "POST",
				headers: { "content-type": "application/json", authorization: `Bearer ${ledger.token}` },
				body: JSON.stringify({
					runLabel: "tier-test",
					url: auth.target.endpoint,
					modelId: auth.target.id,
					kind: "main",
					payloadJson: JSON.stringify({ model: auth.target.id, service_tier: "priority", messages: [{ role: "user", content: "hi" }] }),
				}),
			});
			expect(res.status).toBe(403);
			expect(ledger.refusedCount).toBe(1);
			expect(ledger.records).toHaveLength(0);
		} finally {
			ledger.stop();
		}
	});

	test("SSE and JSON usage finality rejects partial pre-finish usage followed by finish_reason+[DONE] without final usage", () => {
		// Regression fixture: early partial usage on non-terminal delta, followed by finish_reason + [DONE] with NO final usage.
		const partialOnlySse = [
			`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: "hi" }, finish_reason: null }], usage: { prompt_tokens: 100, completion_tokens: 2 } })}`,
			`data: ${JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })}`,
			"data: [DONE]",
		].join("\n\n");
		const partialRes = parseTerminalOpenAiStreamUsage(partialOnlySse);
		expect(partialRes.trustworthy).toBe(false);
		expect(partialRes.usage).toBeUndefined();
		expect(partialRes.sawNonTerminalUsage).toBe(true);
		expect(partialRes.sawFinishReason).toBe(true);
		expect(partialRes.sawDone).toBe(true);

		// Valid SSE: early partial usage superseded by documented post-finish empty-choices usage trailer + [DONE].
		const trailerSse = [
			`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: "hi" }, finish_reason: null }], usage: { prompt_tokens: 100, completion_tokens: 2 } })}`,
			`data: ${JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })}`,
			`data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 100, completion_tokens: 45, prompt_cache_hit_tokens: 80, prompt_cache_miss_tokens: 20 } })}`,
			"data: [DONE]",
		].join("\n\n");
		const trailerRes = parseTerminalOpenAiStreamUsage(trailerSse);
		expect(trailerRes.trustworthy).toBe(true);
		expect(trailerRes.usage).toEqual({ input: 20, output: 45, cacheRead: 80, cacheWrite: 0 });

		// Missing/null/non-array `choices` on a post-finish metadata frame MUST NOT be coerced to `choices: []`.
		for (const badTrailer of [
			{ usage: { prompt_tokens: 100, completion_tokens: 45 } },
			{ choices: null, usage: { prompt_tokens: 100, completion_tokens: 45 } },
			{ choices: "none", usage: { prompt_tokens: 100, completion_tokens: 45 } },
		]) {
			const metaSse = [
				`data: ${JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })}`,
				`data: ${JSON.stringify(badTrailer)}`,
				"data: [DONE]",
			].join("\n\n");
			const metaRes = parseTerminalOpenAiStreamUsage(metaSse);
			expect(metaRes.trustworthy).toBe(false);
			expect(metaRes.usage).toBeUndefined();
			expect(metaRes.sawNonTerminalUsage).toBe(true);
		}

		// Mixed OpenAI+DeepSeek cache fields: explicit zero cached_tokens must NOT mask positive prompt_cache_hit_tokens,
		// and input + cacheRead + cacheWrite must account for 100% of prompt_tokens.
		const mixedDialects = extractOpenAiUsage({
			usage: {
				prompt_tokens: 100,
				completion_tokens: 45,
				prompt_tokens_details: { cached_tokens: 0 },
				prompt_cache_hit_tokens: 80,
				prompt_cache_miss_tokens: 20,
			},
		});
		expect(mixedDialects).toEqual({ input: 20, output: 45, cacheRead: 80, cacheWrite: 0 });

		// Incongruent counters (mismatched hit+miss vs prompt_tokens, conflicting positive cache counters, or sum > prompt_tokens) fail closed.
		expect(
			extractOpenAiUsage({
				usage: { prompt_tokens: 100, completion_tokens: 45, prompt_cache_hit_tokens: 60, prompt_cache_miss_tokens: 20 },
			}),
		).toBeUndefined();
		expect(
			extractOpenAiUsage({
				usage: {
					prompt_tokens: 100,
					completion_tokens: 45,
					prompt_tokens_details: { cached_tokens: 50 },
					prompt_cache_hit_tokens: 80,
				},
			}),
		).toBeUndefined();
		expect(
			extractOpenAiUsage({
				usage: {
					prompt_tokens: 100,
					completion_tokens: 45,
					prompt_tokens_details: { cached_tokens: 80 },
					cache_creation_input_tokens: 50,
				},
			}),
		).toBeUndefined();
		expect(
			extractOpenAiUsage({
				usage: { prompt_tokens: 100, completion_tokens: 45, cached_tokens: 0, cachedContentTokenCount: 70 },
			}),
		).toEqual({ input: 30, output: 45, cacheRead: 70, cacheWrite: 0 });
		expect(
			extractOpenAiUsage({
				usage: { prompt_tokens: 100, completion_tokens: 45, cached_tokens: 40, cachedContentTokenCount: 70 },
			}),
		).toBeUndefined();

		// Regression: finish_reason frame with valid usage followed by qualifying `choices: []` trailer carrying
		// incongruent usage MUST invalidate settlement (never fall back to the earlier smaller finish-frame usage).
		const invalidatedTrailerSse = [
			`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: "hi" }, finish_reason: "stop" }], usage: { prompt_tokens: 100, completion_tokens: 2 } })}`,
			`data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 100, completion_tokens: 45, prompt_cache_hit_tokens: 60, prompt_cache_miss_tokens: 20 } })}`,
			"data: [DONE]",
		].join("\n\n");
		const invalidatedRes = parseTerminalOpenAiStreamUsage(invalidatedTrailerSse);
		expect(invalidatedRes.trustworthy).toBe(false);
		expect(invalidatedRes.usage).toBeUndefined();

		// Control: finish_reason frame with valid usage followed by `choices: []` frame with NO usage (`usage: null`) stays valid.
		const nullUsageTrailerSse = [
			`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: "hi" }, finish_reason: "stop" }], usage: { prompt_tokens: 100, completion_tokens: 12 } })}`,
			`data: ${JSON.stringify({ choices: [], usage: null })}`,
			"data: [DONE]",
		].join("\n\n");
		const nullUsageRes = parseTerminalOpenAiStreamUsage(nullUsageTrailerSse);
		expect(nullUsageRes.trustworthy).toBe(true);
		expect(nullUsageRes.usage).toEqual({ input: 100, output: 12, cacheRead: 0, cacheWrite: 0 });

		// Valid SSE: usage directly on the finish_reason frame + [DONE].
		const sameFrameSse = [
			`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: "ok" }, finish_reason: "stop" }], usage: { prompt_tokens: 50, completion_tokens: 10 } })}`,
			"data: [DONE]",
		].join("\n\n");
		const sameFrameRes = parseTerminalOpenAiStreamUsage(sameFrameSse);
		expect(sameFrameRes.trustworthy).toBe(true);
		expect(sameFrameRes.usage).toEqual({ input: 50, output: 10, cacheRead: 0, cacheWrite: 0 });

		// Truncated SSE: post-finish trailer present but stream dropped before [DONE] -> fail closed.
		const truncatedSse = [
			`data: ${JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })}`,
			`data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 100, completion_tokens: 45 } })}`,
		].join("\n\n");
		expect(parseTerminalOpenAiStreamUsage(truncatedSse).trustworthy).toBe(false);

		// Non-stream JSON: usage alone without finish_reason MUST NOT settle.
		const noFinishJson = JSON.stringify({
			choices: [{ index: 0, message: { role: "assistant", content: "partial" }, finish_reason: null }],
			usage: { prompt_tokens: 100, completion_tokens: 10 },
		});
		expect(parseTerminalOpenAiJsonUsage(noFinishJson).trustworthy).toBe(false);

		// Non-stream JSON: finish_reason + usage settles cleanly, and provider-reported cost acts as lower bound.
		const validJson = JSON.stringify({
			choices: [{ index: 0, message: { role: "assistant", content: "done" }, finish_reason: "stop" }],
			usage: { prompt_tokens: 1000, completion_tokens: 500, cost: 0.05 },
		});
		const jsonRes = parseTerminalOpenAiJsonUsage(validJson);
		expect(jsonRes.trustworthy).toBe(true);
		expect(computeUsd(jsonRes.usage!, { input: 0.15, output: 0.6, cacheRead: 0.003, cacheWrite: 0 })).toBe(0.05);
		expect(extractOpenAiUsage({ prompt_tokens: 10, completion_tokens: 5 })).toBeUndefined(); // root without `.usage` rejected
		expect(
			computeWorstCaseReservationUsd(JSON.stringify({ model: "deepseek-v4.1-flash", messages: [{ role: "user", content: "a" }] }), {
				key: "opencode-go/deepseek-v4.1-flash",
				id: "deepseek-v4.1-flash",
				endpoint: "https://opencode.ai/inference/go/v1/chat/completions",
				contextWindow: 1_000_000,
				maxTokens: 384_000,
				cost: { input: 0.15, output: 0.6, cacheRead: 0.003, cacheWrite: 0 },
			}),
		).toBeGreaterThan(0.23);
	});
});
