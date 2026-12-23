import { describe, expect, test } from "bun:test";
import type { AssistantMessage } from "@oh-my-pi/pi-ai";
import { textWithoutThinking } from "@oh-my-pi/snapcompact";
import { buildActiveBranchSnapshot, estimateTokensFromText, projectRecordText, PROVIDER_ERROR_NOT_EXECUTED_TEXT } from "../../src/branch.ts";
import {
	assistantText,
	buildHalvingFoldRequest,
	buildL1FoldRequest,
	buildRangeSummaryRequest,
	buildScoutRequest,
	type FoldRequest,
	INTERRUPTED_THINKING_CUSTOM_TYPE,
	parseScoutFindings,
	renderTurnAsQuotedTranscript,
	stripLeadingThinkTags,
	stripSnapcompactThinking,
	validateSummaryResponse,
} from "../../src/prompts.ts";
import type { FoldSegment, TurnUnit } from "../../src/types.ts";

const T0 = 1_796_000_000_000;

function iso(ts: number): string {
	return new Date(ts).toISOString();
}

/** One turn unit: user prompt, assistant tool call, tool result, assistant answer (4 entries `<id>a..d`). */
function turnEntries(id: string, index: number, opts: { user: string; answer: string; toolOutput?: string; args?: unknown }) {
	const ts = T0 + index * 60_000;
	const callId = `call-${id}`;
	return [
		{ type: "message", id: `${id}a`, timestamp: iso(ts), message: { role: "user", content: opts.user, timestamp: ts } },
		{
			type: "message",
			id: `${id}b`,
			timestamp: iso(ts + 1),
			message: {
				role: "assistant",
				content: [
					{ type: "thinking", thinking: `weighing options for ${id}` },
					{ type: "toolCall", id: callId, name: "bash", arguments: opts.args ?? { command: `ls ${id}` } },
				],
				stopReason: "toolUse",
				timestamp: ts + 1,
			},
		},
		{
			type: "message",
			id: `${id}c`,
			timestamp: iso(ts + 2),
			message: {
				role: "toolResult",
				toolCallId: callId,
				toolName: "bash",
				content: [{ type: "text", text: opts.toolOutput ?? `output of ${id}` }],
				isError: false,
				timestamp: ts + 2,
			},
		},
		{
			type: "message",
			id: `${id}d`,
			timestamp: iso(ts + 3),
			message: { role: "assistant", content: [{ type: "text", text: opts.answer }], stopReason: "stop", timestamp: ts + 3 },
		},
	];
}

function turnsOf(...specs: Array<Parameters<typeof turnEntries>[2] & { id: string }>): TurnUnit[] {
	const branch = specs.flatMap((spec, index) => turnEntries(spec.id, index, spec));
	return buildActiveBranchSnapshot(branch).turns;
}

function segmentOver(id: string, level: number, turns: TurnUnit[], summary: string): FoldSegment {
	const first = turns[0]!;
	const last = turns.at(-1)!;
	return {
		id,
		level,
		startEntryId: first.startEntryId,
		endEntryId: last.endEntryId,
		startTurn: first.turn,
		endTurn: last.turn,
		startTimestamp: first.startTimestamp,
		endTimestamp: last.endTimestamp,
		rawTokens: 5_000,
		summaryTokens: 500,
		toolsUsed: ["bash"],
		authoredByModel: "test/m1",
		summary,
		createdAt: T0,
	};
}

function requestText(request: FoldRequest): string {
	return [...request.systemPrompt, ...request.messages.map(message => (typeof message.content === "string" ? message.content : ""))].join("\n");
}

function reply(content: AssistantMessage["content"], extra: Partial<AssistantMessage> = {}): AssistantMessage {
	return { role: "assistant", content, model: "m1", stopReason: "stop", timestamp: 0, ...extra } as AssistantMessage;
}

test("side requests quote a custom message as a host shake left it, while its original stays readable", () => {
	const answer = turnEntries("t1", 0, { user: "go", answer: "done" });
	const note = (content: string) => ({ type: "custom_message", id: "note", timestamp: iso(T0 - 1), customType: "report", content, display: true });
	const branch = [note("intro SHAKEN-OUT-BLOCK outro"), ...answer];
	const snapshot = buildActiveBranchSnapshot(branch, undefined, { modelBranch: [note("intro [block elided] outro"), ...answer] });
	const sliceTurns = snapshot.turns;
	const requests = [
		buildL1FoldRequest({ sliceTurns, headTurns: [], priorSegments: [], targetTokens: 100 }),
		buildRangeSummaryRequest({ items: sliceTurns.map(turn => ({ kind: "turn" as const, turn })), targetTokens: 100 }),
	];
	for (const request of requests) {
		expect(JSON.stringify(request)).toContain("intro [block elided] outro");
		expect(JSON.stringify(request)).not.toContain("SHAKEN-OUT-BLOCK");
	}
	for (const omitThinking of [false, true]) expect(projectRecordText(snapshot.records[0]!, omitThinking)).toContain("SHAKEN-OUT-BLOCK");
});

describe("renderTurnAsQuotedTranscript", () => {
	test("renders prose verbatim, tool calls with arguments, and tool results as quoted text", () => {
		const [turn] = turnsOf({ id: "t1", user: "Please inspect src/lease.ts", answer: "The lease epoch lives in src/lease.ts:42." });
		const text = renderTurnAsQuotedTranscript(turn!);
		expect(text).toContain("turn 1");
		expect(text).toContain("[user]\nPlease inspect src/lease.ts");
		expect(text).toContain('[my tool call: bash]\n{"command":"ls t1"}');
		expect(text).toContain("[tool result: bash]\noutput of t1");
		expect(text).toContain("[me]\nThe lease epoch lives in src/lease.ts:42.");
		expect(text).toContain("[my reasoning]\nweighing options for t1");
	});

	test("bounds tool results and arguments but never truncates prose", () => {
		const prose = `start ${"p".repeat(30_000)} end`;
		const output = `HEAD-MARK ${"x".repeat(50_000)} TAIL-MARK`;
		const [turn] = turnsOf({ id: "t1", user: prose, answer: "done", toolOutput: output, args: { blob: "y".repeat(20_000) } });
		const text = renderTurnAsQuotedTranscript(turn!, 1_000);
		expect(text).toContain(prose);
		expect(text).toContain("HEAD-MARK");
		expect(text).toContain("TAIL-MARK");
		expect(text).toContain(`[… ${output.length - 1_000} chars elided …]`);
		expect(text.length).toBeLessThan(prose.length + 1_000 + 1_000 + 600);
	});

	test("a tighter bound yields a smaller rendering of the same turn", () => {
		const [turn] = turnsOf({ id: "t1", user: "go", answer: "done", toolOutput: "z".repeat(40_000) });
		expect(renderTurnAsQuotedTranscript(turn!, 250).length).toBeLessThan(renderTurnAsQuotedTranscript(turn!).length);
	});
});

describe("fold requests", () => {
	const turns = turnsOf(
		{ id: "h1", user: "HEAD-CANARY opening brief", answer: "understood" },
		{ id: "p1", user: "older work", answer: "older answer" },
		{ id: "s1", user: "SLICE-CANARY-1 refactor src/fold.ts", answer: "refactored" },
		{ id: "s2", user: "SLICE-CANARY-2 add tests", answer: "tests added" },
	);
	const [head, prior, slice1, slice2] = turns as [TurnUnit, TurnUnit, TurnUnit, TurnUnit];
	const priorSegment = segmentOver("L1-001", 1, [prior], "PRIOR-MEMORY I had already mapped the module.");

	test("L1 request holds exactly framing, Head turns, earlier memories and the slice", () => {
		const request = buildL1FoldRequest({
			sliceTurns: [slice1, slice2],
			headTurns: [head],
			priorSegments: [priorSegment],
			targetTokens: 800,
			personaName: "Vega",
		});
		const text = requestText(request);
		expect(text).toContain("HEAD-CANARY");
		expect(text).toContain("PRIOR-MEMORY");
		expect(text).toContain("SLICE-CANARY-1");
		expect(text).toContain("SLICE-CANARY-2");
		expect(text).toContain('<span_to_remember turns="3-4">');
		expect(text).toContain("800 tokens");
		expect(text).toContain('"Vega"');
		// The earlier turn reaches the model only through its memory, never as a second raw copy.
		expect(text).not.toContain("older work");
		expect(request.messages).toHaveLength(1);
		expect(request.messages[0]!.role).toBe("user");
	});

	test("persona is a static label: the request differs from the anonymous one only by that label", () => {
		const input = { sliceTurns: [slice1], headTurns: [], priorSegments: [], targetTokens: 400 };
		const anonymous = buildL1FoldRequest(input);
		const named = buildL1FoldRequest({ ...input, personaName: "Vega" });
		expect(named.messages).toEqual(anonymous.messages);
		expect(named.systemPrompt[0]!.replace(' You are known in this session as "Vega".', "")).toBe(anonymous.systemPrompt[0]!);
		expect(anonymous.systemPrompt[0]).toContain("first-person");
	});

	test("estimatedInputTokens covers system framing plus every message", () => {
		const request = buildL1FoldRequest({ sliceTurns: [slice1, slice2], headTurns: [head], priorSegments: [priorSegment], targetTokens: 800 });
		const system = request.systemPrompt.join("");
		const body = request.messages[0]!.content as string;
		expect(request.estimatedInputTokens).toBeGreaterThanOrEqual(estimateTokensFromText(system) + estimateTokensFromText(body));
		const longer = buildL1FoldRequest({ sliceTurns: [slice1, slice2], headTurns: [head, prior], priorSegments: [priorSegment], targetTokens: 800 });
		expect(longer.estimatedInputTokens).toBeGreaterThan(request.estimatedInputTokens);
	});

	test("a custom template replaces the default instruction and fills placeholders", () => {
		const request = buildL1FoldRequest({
			sliceTurns: [slice1, slice2],
			headTurns: [],
			priorSegments: [],
			targetTokens: 321,
			personaName: "Vega",
			customTemplate: "CUSTOM {{personaName}} {{startTurn}}-{{endTurn}} in {{targetTokens}} {{unknown}}",
		});
		const text = requestText(request);
		expect(text).toContain("CUSTOM Vega 3-4 in 321 {{unknown}}");
		expect(text).not.toContain("associative cues");
		expect(text).toContain("SLICE-CANARY-1");
	});

	test("halving request holds only Head turns and the segments being merged", () => {
		const second = segmentOver("L1-002", 1, [slice1], "SECOND-MEMORY I refactored src/fold.ts.");
		const request = buildHalvingFoldRequest({
			segmentsToMerge: [priorSegment, second],
			headTurns: [head],
			targetTokens: 450,
			nextLevel: 2,
		});
		const text = requestText(request);
		expect(text).toContain("PRIOR-MEMORY");
		expect(text).toContain("SECOND-MEMORY");
		expect(text).toContain("HEAD-CANARY");
		expect(text).toContain('<memories_to_merge ids="L1-001, L1-002" turns="2-3">');
		expect(text).toContain("level 2");
		expect(text).toContain("450 tokens");
		expect(text).not.toContain("SLICE-CANARY-2");
		expect(request.estimatedInputTokens).toBeGreaterThanOrEqual(estimateTokensFromText(text) - 1);
	});
});

describe("scout requests", () => {
	const snapshot = buildActiveBranchSnapshot([
		...turnEntries("t1", 0, { user: "where is the port set?", answer: "PORT-18443 is set in config/net.toml" }),
		...turnEntries("t2", 1, { user: "and the salt?", answer: "see notes", toolOutput: `A${"q".repeat(9_000)}Z` }),
	]);

	test("renders exact entry ids with turns and demands strict JSON citations", () => {
		const request = buildScoutRequest({
			query: "Which port did we choose?",
			chunkIndex: 1,
			chunkCount: 3,
			records: snapshot.records,
			turnByEntryId: snapshot.turnByEntryId,
			maxEntryChars: 2_000,
		});
		const body = request.messages[0]!.content as string;
		expect(body).toContain('<chunk index="2" of="3">');
		expect(body).toContain('<entry id="t1d" turn="1" role="assistant"');
		expect(body).toContain("PORT-18443 is set in config/net.toml");
		expect(body).toContain("<question>\nWhich port did we choose?\n</question>");
		expect(request.systemPrompt[0]).toContain('{"findings":[{"entryId":');
		expect(request.systemPrompt[0]).toContain("exact contiguous substring");
		expect(request.truncatedEntryIds).toEqual(["t2c"]);
		expect(body).not.toContain("q".repeat(2_001));
		expect(request.estimatedInputTokens).toBeGreaterThanOrEqual(estimateTokensFromText(request.systemPrompt[0]! + body));
	});

	test("parses strict JSON, tolerates a code fence, counts malformed items, rejects non-JSON", () => {
		const parsed = parseScoutFindings(
			'```json\n{"findings":[{"entryId":"t1d","quote":"PORT-18443","relevance":"the port"},{"entryId":7,"quote":"x"},{"entryId":"t1a","quote":"  "}]}\n```',
		);
		expect(parsed).toEqual({ ok: true, findings: [{ entryId: "t1d", quote: "PORT-18443", relevance: "the port" }], malformed: 2 });
		expect(parseScoutFindings("I found nothing relevant.").ok).toBe(false);
		expect(parseScoutFindings('{"results":[]}').ok).toBe(false);
		expect(parseScoutFindings('{"findings":[').ok).toBe(false);
	});
});

describe("validateSummaryResponse", () => {
	test("accepts complete text-only prose and trims it", () => {
		const result = validateSummaryResponse(reply([{ type: "thinking", thinking: "hm" }, { type: "text", text: "  I mapped the repo.  " }]), "m1");
		expect(result).toEqual({ ok: true, summary: "I mapped the repo." });
	});

	test("reports the served model only when it differs from the requested id", () => {
		const routed = validateSummaryResponse(reply([{ type: "text", text: "I did it." }], { model: "m1-20261101" }), "m1");
		expect(routed).toEqual({ ok: true, summary: "I did it.", servedModel: "m1-20261101" });
		const upstream = validateSummaryResponse(reply([{ type: "text", text: "I did it." }], { upstreamModel: "other" }), "m1");
		expect(upstream).toEqual({ ok: true, summary: "I did it.", servedModel: "other" });
	});

	test.each(["length", "toolUse", "error", "aborted"] as const)("rejects stopReason %s", stopReason => {
		const result = validateSummaryResponse(reply([{ type: "text", text: "I was cut o" }], { stopReason }), "m1");
		expect(result.ok).toBe(false);
	});

	test("rejects tool calls and empty prose", () => {
		const withTool = reply([
			{ type: "text", text: "I will look." },
			{ type: "toolCall", id: "c1", name: "bash", arguments: {} },
		]);
		expect(validateSummaryResponse(withTool, "m1").ok).toBe(false);
		expect(validateSummaryResponse(reply([{ type: "text", text: "   \n" }]), "m1").ok).toBe(false);
		expect(validateSummaryResponse(reply([{ type: "thinking", thinking: "only thoughts" }]), "m1").ok).toBe(false);
	});
});

describe("classifier-cot-extraction omission (Anthropic)", () => {
	test("omitThinking removes [my reasoning] and legend across L1 head/pin/retained/slice, halving, and range summary", () => {
		const turns = turnsOf(
			{ id: "h1", user: "HEAD-Q", answer: "HEAD-A" },
			{ id: "r1", user: "RET-Q", answer: "RET-A" },
			{ id: "s1", user: "SLICE-Q", answer: "SLICE-A" },
		);
		const [head, retained, slice] = turns as [TurnUnit, TurnUnit, TurnUnit];
		const seg1 = segmentOver("L1-001", 1, [retained], "I inspected the module.");
		const seg2 = segmentOver("L1-002", 1, [slice], "I ran the tests.");

		const l1 = buildL1FoldRequest({
			sliceTurns: [slice],
			headTurns: [head],
			priorSegments: [],
			priorRetainedTurns: [retained],
			targetTokens: 400,
			personaName: "Orion",
			omitThinking: true,
		});
		const l1Text = requestText(l1);
		expect(l1Text).not.toContain("[my reasoning]");
		expect(l1Text).not.toContain("weighing options for");
		expect(l1Text).not.toContain("my reasoning");
		expect(l1.systemPrompt[0]).toContain("Blocks labelled [me] and [my tool call:");
		expect(l1Text).toContain("HEAD-A");
		expect(l1Text).toContain("RET-A");
		expect(l1Text).toContain("SLICE-A");

		const halve = buildHalvingFoldRequest({
			segmentsToMerge: [seg1, seg2],
			headTurns: [head],
			targetTokens: 200,
			nextLevel: 2,
			omitThinking: true,
		});
		const halveText = requestText(halve);
		expect(halveText).not.toContain("[my reasoning]");
		expect(halveText).not.toContain("weighing options for h1");
		expect(halveText).not.toContain("and reasoning");

		const merge = buildRangeSummaryRequest({
			anchorPin: head,
			items: [{ kind: "turn", turn: slice }],
			targetTokens: 300,
			omitThinking: true,
		});
		const mergeText = requestText(merge);
		expect(mergeText).not.toContain("[my reasoning]");
		expect(mergeText).not.toContain("weighing options for");
		expect(merge.systemPrompt[0]).toContain("Blocks labelled [me] and [my tool call:");
	});

	test("strips closed, nested, and unclosed leading <think> tags while leaving mid-prose mentions intact", () => {
		expect(stripLeadingThinkTags("<think>secret cot</think>\nVisible answer mentions <think> tag.")).toBe(
			"Visible answer mentions <think> tag.",
		);
		expect(stripLeadingThinkTags("<think>outer <think>inner</think> leaked outer</think>\nVisible")).toBe("Visible");
		expect(stripLeadingThinkTags("<thinking>outer <think>inner</think> outer</thinking>  <antml:thinking>b</antml:thinking>\nVisible")).toBe(
			"Visible",
		);
		// Interrupted / unclosed leading reasoning fails closed to empty string.
		expect(stripLeadingThinkTags("<think>interrupted private reasoning without closing")).toBe("");
		expect(stripLeadingThinkTags("<think>outer <think>inner</think> unclosed outer")).toBe("");
		expect(stripLeadingThinkTags("<think>closed</think>\n<thinking>unclosed tail")).toBe("");
	});

	test("strips a <think> preamble split at every position (including tag delimiters) to exact Visible answer across summary, transcript, and retrieval", () => {
		const samples = [
			"<think>private</think>Visible answer",
			"<think>private</think>\nVisible answer",
			"<think>outer <think>inner</think> outer</think>Visible answer",
		];
		for (const full of samples) {
			for (let split = 1; split < full.length; split++) {
				const splitMsg = {
					role: "assistant",
					content: [
						{ type: "text", text: full.slice(0, split) },
						{ type: "text", text: full.slice(split) },
					],
					stopReason: "stop",
					model: "claude-haiku-5-5",
					timestamp: T0 + 1_000,
				};
				// 1. Summary boundary (`assistantText` and `validateSummaryResponse`).
				expect(assistantText(splitMsg as unknown as AssistantMessage)).toBe("Visible answer");
				const validated = validateSummaryResponse(splitMsg as unknown as AssistantMessage, "claude-haiku-5-5");
				expect(validated).toEqual({ ok: true, summary: "Visible answer" });

				// 2. Quoted transcript boundary (`renderTurnAsQuotedTranscript`).
				const snap = buildActiveBranchSnapshot(
					[
						{ type: "message", id: "u1", timestamp: iso(T0), message: { role: "user", content: "hi", timestamp: T0 } },
						{ type: "message", id: "a1", timestamp: iso(T0 + 1_000), message: splitMsg },
					] as unknown as Parameters<typeof buildActiveBranchSnapshot>[0],
				);
				const rendered = renderTurnAsQuotedTranscript(snap.turns[0]!, 4_000, 0);
				expect(rendered).toContain("[me]\nVisible answer");
				expect(rendered).not.toContain("private");
				expect(rendered).not.toContain("inner");
				expect(rendered).not.toContain("<think");

				// 3. Retrieval projection boundary (`projectRecordText`).
				const assistantRec = snap.records.find(r => r.entryId === "a1")!;
				expect(projectRecordText(assistantRec, true)).toBe("Visible answer");
			}
		}
	});

	test("preserves canonical newline separators between untouched text blocks in retrieval and transcript projection", () => {
		const multiBlockMsg = {
			role: "assistant",
			content: [
				{ type: "text", text: "Build passed." },
				{ type: "text", text: "Tests passed." },
			],
			stopReason: "stop",
			model: "claude-haiku-5-5",
			timestamp: T0 + 1_000,
		};
		const snap = buildActiveBranchSnapshot(
			[
				{ type: "message", id: "u1", timestamp: iso(T0), message: { role: "user", content: "status?", timestamp: T0 } },
				{ type: "message", id: "a1", timestamp: iso(T0 + 1_000), message: multiBlockMsg },
			] as unknown as Parameters<typeof buildActiveBranchSnapshot>[0],
		);
		const assistantRec = snap.records.find(r => r.entryId === "a1")!;
		expect(projectRecordText(assistantRec, false)).toBe("Build passed.\nTests passed.");
		expect(projectRecordText(assistantRec, true)).toBe("Build passed.\nTests passed.");
		const rendered = renderTurnAsQuotedTranscript(snap.turns[0]!, 4_000, 0);
		expect(rendered).toContain("[me]\nBuild passed.\nTests passed.");
	});

	test("stripSnapcompactThinking matches @oh-my-pi/snapcompact textWithoutThinking across raw, █-normalized, and dimmed tool output", () => {
		const samples = [
			"Legend: `¶user:`, `¶think:`, `¶ai:`, and `¶call:` open user, assistant reasoning, assistant, and tool.\n¶user: hi\n¶think: secret\n¶ai: hello",
			"¶user:hi\u2588¶think:private thought\u2588¶ai:done",
			"¶user:hi\u2588¶think:private\u2588¶note: still inside thought\u2588¶ai:done",
			"¶user:hi\u2588¶think:trailing private",
			"¶call:bash\u2588<out>\u2588\u000e¶think: literal dimmed tool output must stay\u000f\u2588</out>\u2588¶think:real private cot\u2588¶ai:visible",
		];
		for (const sample of samples) {
			expect(stripSnapcompactThinking(sample)).toBe(textWithoutThinking(sample));
		}
		expect(stripSnapcompactThinking(samples[1]!)).toBe("¶user:hi\u2588¶ai:done");
		expect(stripSnapcompactThinking(samples[4]!)).toContain("literal dimmed tool output must stay");
		expect(stripSnapcompactThinking(samples[4]!)).not.toContain("real private cot");
	});

	test("drops API refusals, neutralizes assistant_stop_error placeholders, and scrubs snapcompact/legacy refused tool results", () => {
		const snap = buildActiveBranchSnapshot(
			[
				{ type: "message", id: "u1", timestamp: iso(T0), message: { role: "user", content: "check it", timestamp: T0 } },
				{
					type: "custom_message",
					id: "it1",
					timestamp: iso(T0 + 500),
					customType: INTERRUPTED_THINKING_CUSTOM_TYPE,
					content: "DEMOTED-INTERRUPTED-COT-SECRET",
					display: false,
				},
				{
					type: "message",
					id: "a1",
					timestamp: iso(T0 + 1000),
					message: {
						role: "assistant",
						content: [
							{ type: "text", text: "PARTIAL-REFUSED-TEXT" },
							{ type: "toolCall", id: "tc1", name: "bash", arguments: { command: "ls" } },
						],
						stopReason: "error",
						errorMessage: "Refusal (reasoning_extraction): This request was blocked as it seems to violate Terms of Service",
						stopDetails: { type: "refusal", category: "reasoning_extraction" },
						timestamp: T0 + 1000,
					},
				},
				{
					type: "message",
					id: "tr1",
					timestamp: iso(T0 + 1100),
					message: {
						role: "toolResult",
						toolCallId: "tc1",
						toolName: "bash",
						content: [
							{
								type: "text",
								text: "Tool call was not executed because the provider stream ended with an error before the tool could run: Refusal (reasoning_extraction): blocked by Terms of Service",
							},
						],
						details: { __synthetic: true, source: "assistant_stop_error", upstreamError: "Refusal (reasoning_extraction)" },
						isError: true,
						timestamp: T0 + 1100,
					},
				},
				{
					type: "message",
					id: "tr2",
					timestamp: iso(T0 + 1200),
					message: {
						role: "toolResult",
						toolCallId: "tc2",
						toolName: "autobio_fold",
						content: [
							{
								type: "text",
								text: 'Fold error: summary response ended with stopReason "error": Refusal (reasoning_extraction): This request was blocked as it seems to violate Anthropic\'s Terms of Service',
							},
						],
						isError: true,
						timestamp: T0 + 1200,
					},
				},
				{
					type: "message",
					id: "a2",
					timestamp: iso(T0 + 1300),
					message: {
						role: "assistant",
						content: [
							{ type: "text", text: "<thinking>CODEX-INBAND-COT</thinking>\nREAL-VISIBLE-ANSWER" },
							{ type: "text", text: "<think>SECOND-BLOCK-UNCLOSED-COT" },
						],
						stopReason: "stop",
						timestamp: T0 + 1300,
					},
				},
				{
					type: "branch_summary",
					id: "bs1",
					timestamp: iso(T0 + 1500),
					fromId: "u1",
					summary: "¶user: earlier\u2588¶think: SNAPCOMPACT-COT-SECRET\u2588¶ai: SUMMARY-KEPT",
				},
			] as unknown as Parameters<typeof buildActiveBranchSnapshot>[0],
		);
		const rendered = snap.turns.map(t => renderTurnAsQuotedTranscript(t, 4_000, 0)).join("\n\n");
		expect(rendered).not.toContain("DEMOTED-INTERRUPTED-COT-SECRET");
		expect(rendered).not.toContain("PARTIAL-REFUSED-TEXT");
		expect(rendered).not.toContain("CODEX-INBAND-COT");
		expect(rendered).not.toContain("SECOND-BLOCK-UNCLOSED-COT");
		expect(rendered).not.toContain("reasoning_extraction");
		expect(rendered).not.toContain("Terms of Service");
		expect(rendered).not.toContain("SNAPCOMPACT-COT-SECRET");
		expect(rendered).toContain(PROVIDER_ERROR_NOT_EXECUTED_TEXT);
		expect(rendered).toContain("REAL-VISIBLE-ANSWER");
		expect(rendered).toContain("SUMMARY-KEPT");
	});

	test("validateSummaryResponse strips inline <think> tags, rejects thought-only replies, and returns safe modelReason on refusals", () => {
		const withThink = {
			role: "assistant",
			content: [
				{ type: "text", text: "<think>outer <think>inner</think> leaked</think>\nFirst-person memory." },
				{ type: "text", text: " <thinking>extra</thinking> Continued." },
			],
			stopReason: "stop",
			model: "claude-haiku-5-5",
		} as unknown as AssistantMessage;
		const okRes = validateSummaryResponse(withThink, "claude-haiku-5-5");
		expect(okRes.ok).toBe(true);
		if (okRes.ok) {
			expect(okRes.summary).toBe("First-person memory. Continued.");
		}

		const thoughtOnly = {
			role: "assistant",
			content: [{ type: "text", text: "<think>unclosed private reasoning" }],
			stopReason: "stop",
			model: "claude-haiku-5-5",
		} as unknown as AssistantMessage;
		expect(validateSummaryResponse(thoughtOnly, "claude-haiku-5-5")).toEqual({
			ok: false,
			reason: "summary response contained no prose",
		});

		const refusal = {
			role: "assistant",
			content: [],
			stopReason: "error",
			errorMessage: "Refusal (reasoning_extraction): This request was blocked as it seems to violate Anthropic's Terms of Service",
			stopDetails: { type: "refusal", category: "reasoning_extraction" },
			model: "claude-haiku-5-5",
		} as unknown as AssistantMessage;
		const refRes = validateSummaryResponse(refusal, "claude-haiku-5-5");
		expect(refRes.ok).toBe(false);
		if (!refRes.ok) {
			expect(refRes.providerRefusal).toBe(true);
			expect(refRes.reason).toContain("reasoning_extraction");
			expect(refRes.modelReason).toBeDefined();
			expect(refRes.modelReason!).not.toContain("reasoning_extraction");
			expect(refRes.modelReason!).not.toContain("Terms of Service");
		}
	});
});
