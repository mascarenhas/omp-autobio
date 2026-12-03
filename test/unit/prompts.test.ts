import { describe, expect, test } from "bun:test";
import type { AssistantMessage } from "@oh-my-pi/pi-ai";
import { buildActiveBranchSnapshot, estimateTokensFromText } from "../../src/branch.ts";
import {
	buildHalvingFoldRequest,
	buildL1FoldRequest,
	buildScoutRequest,
	type FoldRequest,
	parseScoutFindings,
	renderTurnAsQuotedTranscript,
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
