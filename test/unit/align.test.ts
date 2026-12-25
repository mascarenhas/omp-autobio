import { describe, expect, test } from "bun:test";
import { type AgentMessage, filterProviderReplayMessages } from "@oh-my-pi/pi-agent-core";
import type { Model } from "@oh-my-pi/pi-ai";
import { convertAnthropicMessages } from "@oh-my-pi/pi-ai/providers/anthropic";
import { convertMessages as convertGoogleMessages } from "@oh-my-pi/pi-ai/providers/google-shared";
import { convertMessages as convertCompletionsMessages } from "@oh-my-pi/pi-ai/providers/openai-completions";
import { buildTransformedCodexRequestBody } from "@oh-my-pi/pi-ai/providers/openai-codex-responses";
import { buildResponsesInput } from "@oh-my-pi/pi-ai/providers/openai-shared";
import {
	isPerCallContextMessage,
	setContextHistoryIndex,
	setStreamingPartialJson,
} from "@oh-my-pi/pi-ai/utils/block-symbols";
import { getBundledModels } from "@oh-my-pi/pi-catalog/models";
import { convertToLlm } from "@oh-my-pi/pi-coding-agent";
import { compileContextView, estimateMemorySegmentTokens, renderMemorySegmentText } from "../../src/align.ts";
import { type BranchEntryLike, buildActiveBranchSnapshot, createEmptyAutobioState, findOpenLoopAssistantIndices } from "../../src/branch.ts";
import type { AutobioStateV1, FoldSegment } from "../../src/types.ts";

const T0 = Date.UTC(2026, 11, 1, 12, 0, 0);
const at = (second: number) => T0 + second * 1000;
const iso = (second: number) => new Date(at(second)).toISOString();

type Entry = BranchEntryLike & Record<string, unknown>;

function user(id: string, second: number, content: string): Entry {
	return { type: "message", id, timestamp: iso(second), message: { role: "user", content, timestamp: at(second) } };
}

function assistant(id: string, second: number, content: unknown[], extra: Record<string, unknown> = {}): Entry {
	return {
		type: "message",
		id,
		timestamp: iso(second),
		message: {
			role: "assistant",
			content,
			api: "anthropic-messages",
			provider: "anthropic",
			model: "claude",
			stopReason: "stop",
			timestamp: at(second),
			...extra,
		},
	};
}

function toolResult(id: string, second: number, toolCallId: string, value: string): Entry {
	return {
		type: "message",
		id,
		timestamp: iso(second),
		message: {
			role: "toolResult",
			toolCallId,
			toolName: "bash",
			content: [{ type: "text", text: value }],
			isError: false,
			timestamp: at(second),
		},
	};
}

function customMessage(id: string, second: number, customType: string, content: string): Entry {
	return { type: "custom_message", id, timestamp: iso(second), customType, content, display: true };
}

const text = (value: string) => ({ type: "text", text: value });
const call = (id: string, extra: Record<string, unknown> = {}) => ({
	type: "toolCall",
	id,
	name: "bash",
	arguments: { command: "ls" },
	...extra,
});
const signedThinking = (value: string) => ({ type: "thinking", thinking: value, thinkingSignature: `sig-${value}` });
const redacted = { type: "redactedThinking", data: "opaque" };

/** The request the host would build from `branch`: one cloned message per replayed entry. */
function requestFor(branch: Entry[]): AgentMessage[] {
	const messages: unknown[] = [];
	for (const entry of branch) {
		if (entry.type === "message") messages.push(structuredClone(entry.message));
		else if (entry.type === "custom_message") {
			messages.push({
				role: "custom",
				customType: entry.customType,
				content: entry.content,
				display: true,
				...(entry.attribution !== undefined ? { attribution: entry.attribution } : {}),
				timestamp: Date.parse(entry.timestamp),
			});
		}
	}
	return messages as AgentMessage[];
}

function segment(id: string, startEntryId: string, endEntryId: string, patch: Partial<FoldSegment> = {}): FoldSegment {
	return {
		id,
		level: 1,
		startEntryId,
		endEntryId,
		startTurn: 1,
		endTurn: 2,
		startTimestamp: at(0),
		endTimestamp: at(25),
		rawTokens: 4_000,
		summaryTokens: 120,
		toolsUsed: ["bash", "read"],
		authoredByModel: "anthropic/claude",
		summary: `I worked through ${id}.`,
		createdAt: at(100),
		...patch,
	};
}

function stateWith(patch: Partial<AutobioStateV1>): AutobioStateV1 {
	return { ...createEmptyAutobioState(), ...patch };
}

/**
 * turn 1: u1 a1(thinking, call c1) t1 a1b | turn 2: u2 a2 | turn 3: u3 a3 | turn 4: u4 a4(call c4) t4
 * Every assistant carries signed and redacted thinking.
 */
function conversation(): Entry[] {
	return [
		user("u1", 10, "first question"),
		assistant("a1", 11, [signedThinking("t1"), text("looking"), call("c1")], { stopReason: "toolUse" }),
		toolResult("t1", 12, "c1", "listing"),
		assistant("a1b", 13, [signedThinking("t1b"), redacted, text("first answer")]),
		user("u2", 20, "second question"),
		assistant("a2", 21, [signedThinking("t2"), text("second answer")]),
		user("u3", 30, "third question"),
		assistant("a3", 31, [signedThinking("t3"), redacted, text("third answer")]),
		user("u4", 40, "fourth question"),
		assistant("a4", 41, [signedThinking("t4"), text("on it"), call("c4")], { stopReason: "toolUse" }),
		toolResult("t4", 42, "c4", "result"),
	];
}

const roles = (messages: AgentMessage[] | undefined) => messages?.map(message => message.role);
const blockTypes = (message: AgentMessage | undefined) =>
	message && message.role === "assistant" ? message.content.map(block => block.type) : undefined;

describe("memory segment rendering", () => {
	test("labels the block with provenance and leaves the summary verbatim", () => {
		const rendered = renderMemorySegmentText(
			segment("L1-001", "u1", "a2", {
				startTurn: 5,
				endTurn: 14,
				startTimestamp: Date.UTC(2026, 11, 1, 23, 59),
				endTimestamp: Date.UTC(2026, 11, 2, 0, 1),
				toolsUsed: ["bash", "read", "edit"],
				summary: "  I chased the flaky test.\n\nThen I fixed `retry()`.  ",
			}),
		);
		expect(rendered.split("\n")[0]).toBe(
			"[Autobiographical Memory L1-001 · L1 · turns 5–14 · 2026-12-01..2026-12-02 · tools: bash, read, edit]",
		);
		expect(rendered).toContain("autobio_search / autobio_read / autobio_scout");
		expect(rendered).toEndWith("\n\nI chased the flaky test.\n\nThen I fixed `retry()`.");
	});

	test("collapses single-turn and single-day spans and omits an empty tool list", () => {
		const rendered = renderMemorySegmentText(
			segment("L2-003", "u1", "a1", { level: 2, startTurn: 7, endTurn: 7, startTimestamp: at(0), endTimestamp: at(5), toolsUsed: [] }),
		);
		expect(rendered.split("\n")[0]).toBe("[Autobiographical Memory L2-003 · L2 · turn 7 · 2026-12-01]");
	});

	test("estimates grow with the summary and include the framing", () => {
		const short = segment("L1-001", "u1", "a1", { summary: "x".repeat(400) });
		const long = segment("L1-001", "u1", "a1", { summary: "x".repeat(4_000) });
		expect(estimateMemorySegmentTokens(short)).toBeGreaterThan(100);
		expect(estimateMemorySegmentTokens(long) - estimateMemorySegmentTokens(short)).toBe(900);
	});
});

describe("compileContextView: folding", () => {
	test("leaves the request alone when there is nothing folded and no prefix change", () => {
		const branch = conversation();
		const result = compileContextView({ messages: requestFor(branch), snapshot: buildActiveBranchSnapshot(branch) });
		expect(result).toEqual({ changed: false, replacedSegmentIds: [], scrubbedAssistants: 0 });
	});

	test("replaces each folded span with one per-call user memory block and passes the rest by reference", () => {
		const branch = conversation();
		const messages = requestFor(branch);
		const state = stateWith({
			segments: [segment("L1-001", "u1", "a1b"), segment("L1-002", "u2", "a2")],
			nextSeq: 3,
			commitLeafEntryId: "t4",
			prefixGeneration: 1,
		});
		const result = compileContextView({ messages, snapshot: buildActiveBranchSnapshot(branch), state });

		expect(result.changed).toBe(true);
		expect(result.failOpenReason).toBeUndefined();
		expect(result.replacedSegmentIds).toEqual(["L1-001", "L1-002"]);
		expect(roles(result.messages)).toEqual(["user", "user", "user", "assistant", "user", "assistant", "toolResult"]);

		const [first, second] = result.messages!;
		expect(first).toMatchObject({ role: "user", content: renderMemorySegmentText(state.segments[0]!), timestamp: at(25) });
		expect(Object.keys(first!).sort()).toEqual(["content", "role", "timestamp"]);
		expect(second!.role === "user" && second!.content).toBe(renderMemorySegmentText(state.segments[1]!));
		expect(isPerCallContextMessage(first as never)).toBe(true);
		expect(isPerCallContextMessage(second as never)).toBe(true);

		// The open turn (u4 a4 t4) is the very objects that came in.
		expect(result.messages!.slice(4)).toEqual(messages.slice(8));
		for (let i = 0; i < 3; i++) expect(result.messages![4 + i]).toBe(messages[8 + i]!);
		expect(messages).toHaveLength(11);
	});

	test("keeps synthetic and in-flight messages exactly where they were", () => {
		const branch = conversation();
		const messages = requestFor(branch);
		const pin = { role: "custom", customType: "wiki-memory-pin", content: "pinned", display: false, timestamp: at(1) };
		const notes = { role: "custom", customType: "experimental_context_notes", content: "notes", display: false, timestamp: at(15) };
		const reminder = { role: "developer", content: "date reminder", synthetic: true, timestamp: at(35) };
		const inFlight = { ...structuredClone(branch[9]!.message as object), timestamp: at(50), content: [text("streaming")] };
		const request = [
			pin,
			...messages.slice(0, 2),
			notes,
			...messages.slice(2, 8),
			reminder,
			...messages.slice(8),
			inFlight,
		] as AgentMessage[];

		const state = stateWith({ segments: [segment("L1-001", "u1", "a2")], nextSeq: 2, commitLeafEntryId: "t4" });
		const result = compileContextView({ messages: request, snapshot: buildActiveBranchSnapshot(branch), state });

		expect(result.replacedSegmentIds).toEqual(["L1-001"]);
		const compiled = result.messages!;
		expect(compiled[0]).toBe(pin as AgentMessage);
		expect(compiled[1]!.role === "user" && compiled[1]!.content).toStartWith("[Autobiographical Memory L1-001");
		expect(compiled[2]).toBe(notes as AgentMessage);
		expect(roles(compiled.slice(3))).toEqual(["user", "assistant", "developer", "user", "assistant", "toolResult", "assistant"]);
		expect(compiled[5]).toBe(reminder as AgentMessage);
		expect(compiled.at(-1)).toBe(inFlight as AgentMessage);
	});

	test("matches a turn whose dangling tool call the host stripped, and drops empty aborted turns inside a span", () => {
		const branch: Entry[] = [
			user("u1", 10, "first"),
			assistant("a1", 11, [signedThinking("t"), call("lost"), text("trying")]),
			assistant("e1", 12, [], { stopReason: "aborted" }),
			user("u2", 20, "second"),
			assistant("a2", 21, [text("answer")]),
			user("u3", 30, "third"),
		];
		const messages = requestFor(branch);
		// The host removes the unanswered call and neutralizes the turn's thinking.
		Object.assign(messages[1]!, { content: [{ type: "thinking", thinking: "t" }, text("trying")] });

		const state = stateWith({ segments: [segment("L1-001", "u1", "a2")], nextSeq: 2, commitLeafEntryId: "u3" });
		const result = compileContextView({ messages, snapshot: buildActiveBranchSnapshot(branch), state });
		expect(result.failOpenReason).toBeUndefined();
		expect(roles(result.messages)).toEqual(["user", "user"]);
		expect(result.messages![1]).toBe(messages[5]!);
	});

	test("folds persisted custom messages together with their turn", () => {
		const branch: Entry[] = [
			customMessage("note", 5, "session-note", "persisted note"),
			user("u1", 10, "first"),
			assistant("a1", 11, [text("answer")]),
			user("u2", 20, "second"),
		];
		const messages = requestFor(branch);
		const state = stateWith({ segments: [segment("L1-001", "note", "a1")], nextSeq: 2, commitLeafEntryId: "u2" });
		const result = compileContextView({ messages, snapshot: buildActiveBranchSnapshot(branch), state });
		expect(roles(result.messages)).toEqual(["user", "user"]);
		expect(result.messages![1]).toBe(messages[3]!);
	});

	test("a custom message an earlier handler marked model-excluded keeps its segment unfolded", () => {
		const branch: Entry[] = [
			user("u1", 10, "first"),
			customMessage("note", 11, "session-note", "the detail the other extension hides"),
			assistant("a1", 12, [text("answer")]),
			user("u2", 20, "second"),
		];
		const snapshot = buildActiveBranchSnapshot(branch);
		const state = stateWith({
			segments: [segment("L1-001", "u1", "a1", { summary: "I noted the detail the other extension hides." })],
			nextSeq: 2,
			commitLeafEntryId: "u2",
		});
		const messages = requestFor(branch);
		expect(compileContextView({ messages, snapshot, state }).replacedSegmentIds).toEqual(["L1-001"]);

		// Same content, but flagged for the host to drop before the provider sees it.
		Object.assign(messages[1]!, { excludeFromContext: true });
		const result = compileContextView({ messages, snapshot, state });
		expect(result.changed).toBe(false);
		expect(result.messages).toBeUndefined();
		expect(result.failOpenReason).toContain("entry note (custom) is missing");
	});

	test("fails open when a segment's span cannot be proven", () => {
		const branch = conversation();
		const snapshot = buildActiveBranchSnapshot(branch);
		const state = stateWith({ segments: [segment("L1-001", "u1", "a2")], nextSeq: 2, commitLeafEntryId: "t4" });

		// A tool result the branch does not know sits inside the span.
		const withStranger = requestFor(branch);
		withStranger.splice(3, 0, { ...structuredClone(withStranger[2]!), timestamp: at(12.5) } as AgentMessage);
		const stranger = compileContextView({ messages: withStranger, snapshot, state });
		expect(stranger.changed).toBe(false);
		expect(stranger.messages).toBeUndefined();
		expect(stranger.failOpenReason).toContain("L1-001");

		// The request was rewritten upstream: an entry's content no longer matches, right at the span edge.
		const rewritten = requestFor(branch);
		Object.assign(rewritten[5]!, { content: [text("something else entirely")] });
		const edge = compileContextView({ messages: rewritten, snapshot, state });
		expect(edge.messages).toBeUndefined();
		expect(edge.failOpenReason).toContain("L1-001");

		// A request that does not carry the folded history at all (e.g. a side request with only the tail).
		const tailOnly = compileContextView({ messages: requestFor(branch).slice(8), snapshot, state });
		expect(tailOnly.messages).toBeUndefined();
		expect(tailOnly.failOpenReason).toContain("entry u1 (user) is missing");
	});

	describe("failed replies the host leaves out of a rebuilt context", () => {
		const branch: Entry[] = [
			user("u1", 10, "first"),
			assistant("p1", 11, [text("PARTIAL")], { stopReason: "aborted" }),
			user("u2", 20, "second"),
			assistant("f2", 21, [call("cf")], { stopReason: "error" }),
			toolResult("r2", 22, "cf", "NOT-EXECUTED"),
			user("u3", 30, "third"),
			assistant("a3", 31, [text("answer")]),
			user("u4", 40, "fourth"),
		];
		const without = (...ids: string[]) => branch.filter(entry => !ids.includes(entry.id));
		/** Compiles what the host sends for `hostEntries` after an earlier `context` handler edited it. */
		const compile = (hostEntries: Entry[], edit: (messages: AgentMessage[]) => void = () => {}, journal = branch) => {
			const messages = requestFor(hostEntries);
			// `ExtensionRunner.emitContext` numbers every message before the first handler runs.
			for (const [index, message] of messages.entries()) setContextHistoryIndex(message, index);
			edit(messages);
			const state = stateWith({ segments: [segment("L1-001", "u1", "r2")], nextSeq: 2, commitLeafEntryId: "u4" });
			return compileContextView({ messages, snapshot: buildActiveBranchSnapshot(journal), state });
		};

		test("fold when the host dropped them, and when it still sends them", () => {
			for (const hostEntries of [without("p1", "f2", "r2"), without("p1"), branch]) {
				const result = compile(hostEntries);
				expect(result.failOpenReason).toBeUndefined();
				expect(roles(result.messages)).toEqual(["user", "user", "assistant", "user"]);
			}
			// A handler's edits elsewhere say nothing about the missing replies.
			const elsewhere = compile(without("p1", "f2", "r2"), messages => {
				messages.splice(0, 0, { role: "user", content: "injected", timestamp: 1 });
				messages.splice(-2, 1);
			});
			expect(elsewhere.replacedSegmentIds).toEqual(["L1-001"]);
		});

		const note = customMessage("n1", 12, "interrupted-thinking", "what I was thinking");
		const withNote = [...branch.slice(0, 2), note, ...branch.slice(2)];
		const cases: [string, Entry[], (messages: AgentMessage[]) => void][] = [
			["excluded", branch, m => Object.assign(m[1]!, { excludeFromContext: true })],
			["redacted in place", branch, m => Object.assign(m[1]!, { content: [text("[redacted]")] })],
			["turned into another role", branch, m => Object.assign(m[1]!, { role: "user", content: "[redacted]", timestamp: 1 })],
			["replaced by a new message", branch, m => m.splice(1, 1, { role: "user", content: "[redacted]", timestamp: 1 })],
			["deleted", branch, m => m.splice(1, 1)],
			["deleted beside the note that made the host keep it", withNote, m => m.splice(1, 1)],
		];
		test.each(cases)("fail open when an earlier handler left the reply %s", (_what, journal, edit) => {
			const result = compile(journal, edit, journal);
			expect(result.messages).toBeUndefined();
			expect(result.failOpenReason).toContain("entry p1 (assistant)");
		});

		test("fail open when a handler touched only a failed call's result, or the request carries no numbering", () => {
			for (const edit of [
				(m: AgentMessage[]) => void m.splice(4, 1),
				(m: AgentMessage[]) => void Object.assign(m[4]!, { content: [text("[redacted]")] }),
			]) {
				expect(compile(branch, edit).failOpenReason).toContain("entry r2 (toolResult)");
			}
			const unnumbered = compile(without("p1", "f2", "r2"), m => m.splice(0, m.length, ...structuredClone(m)));
			expect(unnumbered.failOpenReason).toContain("entry p1 (assistant)");
		});

		test("fail open when the reply missing from the host's own request had succeeded", () => {
			const succeeded = branch.map(entry => (entry.id === "p1" ? assistant("p1", 11, [text("complete")]) : entry));
			const result = compile(succeeded.filter(entry => entry.id !== "p1"), undefined, succeeded);
			expect(result.failOpenReason).toContain("entry p1 (assistant)");
		});
	});

	test("never reintroduces history an earlier context handler removed", () => {
		const branch = conversation();
		const snapshot = buildActiveBranchSnapshot(branch);
		const state = stateWith({ segments: [segment("L1-001", "u2", "a2")], nextSeq: 2, commitLeafEntryId: "t4" });

		// Another extension dropped the user message of the folded turn; its summary would bring it back.
		const trimmed = requestFor(branch);
		trimmed.splice(4, 1);
		const result = compileContextView({ messages: trimmed, snapshot, state });
		expect(result.changed).toBe(false);
		expect(result.messages).toBeUndefined();
		expect(result.failOpenReason).toContain("entry u2 (user) is missing");

		// Dropping the whole folded turn is the same omission.
		const withoutTurn = requestFor(branch);
		withoutTurn.splice(4, 2);
		expect(compileContextView({ messages: withoutTurn, snapshot, state }).failOpenReason).toContain("L1-001");
	});

	test("treats a changed image or a changed tool call as a different message", () => {
		const image = (data: string, mimeType = "image/png") => ({ type: "image", data, mimeType });
		const branch: Entry[] = [
			{
				type: "message",
				id: "u1",
				timestamp: iso(10),
				message: { role: "user", content: [text("look"), image("AAAA")], timestamp: at(10) },
			},
			assistant("a1", 11, [text("running"), call("c1")], { stopReason: "toolUse" }),
			toolResult("t1", 12, "c1", "ok"),
			assistant("a1b", 13, [text("done")]),
			user("u2", 20, "next"),
		];
		const snapshot = buildActiveBranchSnapshot(branch);
		const state = stateWith({ segments: [segment("L1-001", "u1", "a1b")], nextSeq: 2, commitLeafEntryId: "u2" });
		const compile = (mutate: (messages: AgentMessage[]) => void) => {
			const messages = requestFor(branch);
			mutate(messages);
			return compileContextView({ messages, snapshot, state });
		};
		const setContent = (message: AgentMessage | undefined, content: unknown[]) => {
			Object.assign(message!, { content });
		};

		expect(compile(() => {}).replacedSegmentIds).toEqual(["L1-001"]);
		expect(compile(m => setContent(m[0], [text("look"), image("BBBB")])).failOpenReason).toContain("entry u1");
		expect(compile(m => setContent(m[0], [text("look"), image("AAAA", "image/jpeg")])).failOpenReason).toContain("entry u1");
		expect(compile(m => setContent(m[1], [text("running"), { ...call("c1"), name: "write" }])).failOpenReason).toContain(
			"entry a1",
		);
		expect(
			compile(m => setContent(m[1], [text("running"), { ...call("c1"), arguments: { command: "rm -rf /" } }])).failOpenReason,
		).toContain("entry a1");
		// An answered tool call cannot simply vanish from the live turn either.
		expect(compile(m => setContent(m[1], [text("running")])).failOpenReason).toContain("entry a1");

		// Key order is not a difference.
		const reordered: Entry[] = structuredClone(branch);
		Object.assign(reordered[1]!.message as object, {
			content: [text("running"), { type: "toolCall", id: "c1", name: "bash", arguments: { cwd: "/tmp", command: "ls" } }],
		});
		const liveReordered = requestFor(reordered);
		setContent(liveReordered[1], [
			text("running"),
			{ type: "toolCall", id: "c1", name: "bash", arguments: { command: "ls", cwd: "/tmp" } },
		]);
		const sameCall = compileContextView({ messages: liveReordered, snapshot: buildActiveBranchSnapshot(reordered), state });
		expect(sameCall.replacedSegmentIds).toEqual(["L1-001"]);
	});

	test("accepts the turns the host itself leaves out of a rebuilt context", () => {
		const branch: Entry[] = [
			user("u1", 10, "first"),
			// Only a call whose result is not on this branch: the host drops the whole turn.
			assistant("gone", 11, [redacted, call("lost")], { stopReason: "toolUse" }),
			user("u1b", 12, "never mind"),
			assistant("a1", 13, [text("ok")]),
			user("u2", 20, "second"),
		];
		const messages = requestFor(branch);
		const retried = { ...structuredClone(messages[3]!), timestamp: at(12.5), retryRecovery: { kind: "retry" } };
		// Live: the dangling turn is absent, and a superseded retry attempt is still in memory.
		const live = [messages[0]!, messages[2]!, retried as AgentMessage, messages[3]!, messages[4]!];
		for (const [index, message] of live.entries()) setContextHistoryIndex(message, index);

		const state = stateWith({ segments: [segment("L1-001", "u1", "a1")], nextSeq: 2, commitLeafEntryId: "u2" });
		const result = compileContextView({ messages: live, snapshot: buildActiveBranchSnapshot(branch), state });
		expect(result.failOpenReason).toBeUndefined();
		expect(roles(result.messages)).toEqual(["user", "user"]);
		expect(result.messages![1]).toBe(messages[4]!);
	});

	test("fails open when the published state does not belong to this branch", () => {
		const branch = conversation();
		const state = stateWith({ segments: [segment("L1-001", "u1", "gone")], nextSeq: 2 });
		const result = compileContextView({ messages: requestFor(branch), snapshot: buildActiveBranchSnapshot(branch), state });
		expect(result.messages).toBeUndefined();
		expect(result.failOpenReason).toContain("does not match");
	});

	test("uses the state persisted on the branch when none is passed", () => {
		const persisted = stateWith({ segments: [segment("L1-001", "u1", "a1b")], nextSeq: 2, commitLeafEntryId: "st" });
		const branch = [...conversation(), { type: "custom", id: "st", timestamp: iso(60), customType: "omp-autobio:state", data: persisted }];
		const result = compileContextView({ messages: requestFor(branch), snapshot: buildActiveBranchSnapshot(branch) });
		expect(result.replacedSegmentIds).toEqual(["L1-001"]);
	});
});

describe("compileContextView: generation-boundary scrubbing", () => {
	test("a system-prompt change scrubs every earlier assistant even before the first fold", () => {
		const branch = conversation();
		const messages = requestFor(branch);
		// The Head changed while a3 was the leaf; u4 and its tool loop came after.
		const state = stateWith({ prefixCommitLeafEntryId: "a3", prefixGeneration: 1, lastSystemPromptDigest: "d1" });
		const result = compileContextView({ messages, snapshot: buildActiveBranchSnapshot(branch), state });

		expect(result.changed).toBe(true);
		expect(result.replacedSegmentIds).toEqual([]);
		expect(result.scrubbedAssistants).toBe(4);
		const compiled = result.messages!;
		expect(roles(compiled)).toEqual(roles(messages));
		expect(blockTypes(compiled[1])).toEqual(["text", "toolCall"]);
		expect(blockTypes(compiled[3])).toEqual(["text"]);
		expect(blockTypes(compiled[5])).toEqual(["text"]);
		expect(blockTypes(compiled[7])).toEqual(["text"]);
		// Tool pairing and everything non-assistant is untouched.
		expect(compiled[2]).toBe(messages[2]!);
		expect(compiled[0]).toBe(messages[0]!);
		// Post-change turn keeps its signed thinking, by reference.
		expect(compiled[9]).toBe(messages[9]!);
		expect(blockTypes(compiled[9])).toEqual(["thinking", "text", "toolCall"]);
		// The request that came in was not mutated.
		expect(blockTypes(messages[1])).toEqual(["thinking", "text", "toolCall"]);
	});

	test("never scrubs the open tool loop of the newest turn, even when it predates the boundary", () => {
		const branch = conversation();
		const messages = requestFor(branch);
		const state = stateWith({ prefixCommitLeafEntryId: "t4", prefixGeneration: 1 });
		const result = compileContextView({ messages, snapshot: buildActiveBranchSnapshot(branch), state });
		expect(result.scrubbedAssistants).toBe(4);
		expect(result.messages![9]).toBe(messages[9]!);
	});

	test("a prompt that is not persisted yet closes the previous turn, and the view holds through its tool loop", () => {
		const branch = [...conversation(), assistant("a4b", 43, [signedThinking("t4b"), text("fourth answer")])];
		const state = stateWith({ prefixCommitLeafEntryId: "a4b", prefixGeneration: 1 });
		const prompt = { role: "user", content: "fifth question", timestamp: at(50) } as AgentMessage;

		// Request 1 of the prompt: it is in the live array but not on the branch.
		const first = compileContextView({
			messages: [...requestFor(branch), prompt],
			snapshot: buildActiveBranchSnapshot(branch),
			state,
		});
		expect(first.scrubbedAssistants).toBe(6);
		expect(blockTypes(first.messages![9])).toEqual(["text", "toolCall"]);
		expect(blockTypes(first.messages![11])).toEqual(["text"]);
		expect(first.messages!.at(-1)).toBe(prompt);

		// Request 2: prompt and first reply are persisted and the loop is open. Same prefix, new turn intact.
		const later = [
			...branch,
			user("u5", 50, "fifth question"),
			assistant("a5", 51, [signedThinking("t5"), call("c5")], { stopReason: "toolUse" }),
			toolResult("t5", 52, "c5", "out"),
		];
		const second = compileContextView({ messages: requestFor(later), snapshot: buildActiveBranchSnapshot(later), state });
		expect(second.scrubbedAssistants).toBe(6);
		expect(second.messages!.slice(0, 13)).toEqual(first.messages!);
		expect(blockTypes(second.messages![13])).toEqual(["thinking", "toolCall"]);
	});

	test("a fold scrubs pre-fold Tail assistants but neither the locked Head nor post-fold turns", () => {
		const branch = [
			...conversation(),
			assistant("a4b", 43, [signedThinking("t4b"), text("fourth answer")]),
			user("u5", 50, "fifth question"),
			assistant("a5", 51, [signedThinking("t5"), text("fifth answer")]),
			user("u6", 60, "sixth question"),
		];
		const messages = requestFor(branch);
		// Head = turn 1, Middle = turn 2, fold committed while a4b was the leaf.
		const state = stateWith({
			headEndEntryId: "a1b",
			segments: [segment("L1-001", "u2", "a2")],
			nextSeq: 2,
			commitLeafEntryId: "a4b",
			prefixGeneration: 1,
		});
		const result = compileContextView({ messages, snapshot: buildActiveBranchSnapshot(branch), state });
		const compiled = result.messages!;

		expect(roles(compiled)).toEqual([
			"user", "assistant", "toolResult", "assistant", // locked Head
			"user", // memory block
			"user", "assistant", // turn 3
			"user", "assistant", "toolResult", "assistant", // turn 4
			"user", "assistant", // turn 5
			"user",
		]);
		// Head: prefix unchanged by a Middle fold.
		expect(compiled[1]).toBe(messages[1]!);
		expect(compiled[3]).toBe(messages[3]!);
		// Pre-fold Tail: a3, a4, a4b.
		expect(blockTypes(compiled[6])).toEqual(["text"]);
		expect(blockTypes(compiled[8])).toEqual(["text", "toolCall"]);
		expect(blockTypes(compiled[10])).toEqual(["text"]);
		// Post-fold Tail.
		expect(compiled[12]).toBe(messages[13]!);
		expect(result.scrubbedAssistants).toBe(3);
	});

	test("a later system-prompt change also reaches the locked Head", () => {
		const branch = [...conversation(), user("u5", 50, "fifth question")];
		const state = stateWith({
			headEndEntryId: "a1b",
			segments: [segment("L1-001", "u2", "a2")],
			nextSeq: 2,
			commitLeafEntryId: "a3",
			prefixCommitLeafEntryId: "t4",
			prefixGeneration: 2,
		});
		const result = compileContextView({ messages: requestFor(branch), snapshot: buildActiveBranchSnapshot(branch), state });
		expect(blockTypes(result.messages![1])).toEqual(["text", "toolCall"]);
		expect(blockTypes(result.messages![3])).toEqual(["text"]);
		// a3, a4 and both Head assistants.
		expect(result.scrubbedAssistants).toBe(4);
	});

	test("removes a turn that held nothing but bound reasoning", () => {
		const branch: Entry[] = [
			user("u1", 10, "think about it"),
			assistant("a1", 11, [signedThinking("only"), redacted]),
			user("u2", 20, "and?"),
		];
		const state = stateWith({ prefixCommitLeafEntryId: "a1", prefixGeneration: 1 });
		const result = compileContextView({ messages: requestFor(branch), snapshot: buildActiveBranchSnapshot(branch), state });
		expect(roles(result.messages)).toEqual(["user", "user"]);
		expect(result.scrubbedAssistants).toBe(1);
	});

	test("custom message open-loop semantics: mid-loop agent asides preserve the open loop; post-stop wakes and user-attributed prompts close it", () => {
		const custom = (customType: string, attribution: string, ts = 50) =>
			({ role: "custom", customType, content: "wake or note", display: true, attribution, timestamp: at(ts) }) as AgentMessage;

		// 1. Mid-tool-loop (`u4 -> a4(toolUse) -> t4(toolResult)`): agent-attributed asides/nudges/pins directly after
		//    toolResult stay inside the open loop (Anthropic upgrades them to `system`), so a4 keeps its signed thinking.
		const openBranch = conversation();
		const openState = stateWith({ prefixCommitLeafEntryId: "t4", prefixGeneration: 1 });
		const openSnapshot = buildActiveBranchSnapshot(openBranch);
		for (const aside of [
			custom("skill-prompt", "agent"),
			custom("mid-run-todo-nudge", "agent"),
			custom("autobio-nudge", "agent"),
			custom("autobio-pin", "agent"),
			custom("swarm-wake", "agent"),
		]) {
			const result = compileContextView({ messages: [...requestFor(openBranch), aside], snapshot: openSnapshot, state: openState });
			expect(result.scrubbedAssistants).toBe(4);
			expect(blockTypes(result.messages![9])).toEqual(["thinking", "text", "toolCall"]);
		}
		// User-attributed prompts and `irc:incoming` emit as wire `user` even after toolResult -> close the open loop.
		for (const prompt of [custom("skill-prompt", "user"), custom("collab-prompt", "user"), custom("autobio-resume", "user"), custom("irc:incoming", "agent")]) {
			const result = compileContextView({ messages: [...requestFor(openBranch), prompt], snapshot: openSnapshot, state: openState });
			expect(result.scrubbedAssistants).toBe(5);
			expect(blockTypes(result.messages![9])).toEqual(["text", "toolCall"]);
		}

		// 2. After a completed assistant (`a4b`, stopReason !== "toolUse"): agent-attributed wakes (`swarm-wake`,
		//    `async-result`, `advisor`) open a brand-new turn (wire `user` on Anthropic/Gemini, new input on Responses)
		//    and close the previous turn so pre-change reasoning on a4 and a4b is scrubbed.
		const closedBranch = [...conversation(), assistant("a4b", 43, [signedThinking("t4b"), text("fourth answer")])];
		const closedState = stateWith({ prefixCommitLeafEntryId: "a4b", prefixGeneration: 1 });
		const closedSnapshot = buildActiveBranchSnapshot(closedBranch);
		for (const wake of [
			custom("skill-prompt", "user"),
			custom("collab-prompt", "user"),
			custom("swarm-wake", "agent"),
			custom("async-result", "agent"),
			custom("advisor", "agent"),
		]) {
			const result = compileContextView({ messages: [...requestFor(closedBranch), wake], snapshot: closedSnapshot, state: closedState });
			expect(result.scrubbedAssistants).toBe(6);
			expect(blockTypes(result.messages![9])).toEqual(["text", "toolCall"]);
			expect(blockTypes(result.messages![11])).toEqual(["text"]);
		}
	});

	test("is provider-aware: Responses loses both carriers of server reasoning, chat-completions reasoning stays", () => {
		const responsesPayload = {
			type: "openaiResponsesHistory",
			provider: "openai",
			dt: true,
			items: [{ type: "reasoning", id: "rs_1", encrypted_content: "x" }],
		};
		const branch: Entry[] = [
			user("u1", 10, "q1"),
			assistant("a1", 11, [{ type: "thinking", thinking: "summary", thinkingSignature: '{"type":"reasoning","id":"rs_1"}' }, text("r1"), call("c1")], {
				api: "openai-responses",
				provider: "openai",
				providerPayload: responsesPayload,
			}),
			toolResult("t1", 12, "c1", "out"),
			assistant("a1b", 13, [text("floor")], {
				api: "openai-codex-responses",
				provider: "openai-codex",
				providerPayload: { ...responsesPayload, provider: "openai-codex", encryptedReasoningFloor: true },
			}),
			user("u2", 20, "q2"),
			assistant("a2", 21, [{ type: "thinking", thinking: "plain reasoning", thinkingSignature: "reasoning_content" }, text("r2"), call("c2")], {
				api: "openai-completions",
				provider: "deepseek",
			}),
			toolResult("t2", 22, "c2", "out"),
			user("u3", 30, "q3"),
		];
		const messages = requestFor(branch);
		const state = stateWith({ prefixCommitLeafEntryId: "t2", prefixGeneration: 1 });
		const result = compileContextView({ messages, snapshot: buildActiveBranchSnapshot(branch), state });
		const compiled = result.messages!;

		expect(result.scrubbedAssistants).toBe(2);
		expect(compiled[1]).toMatchObject({ content: [{ type: "thinking", thinking: "summary" }, text("r1"), call("c1")] });
		expect(JSON.stringify(compiled[1])).not.toContain("rs_1");
		expect("providerPayload" in compiled[1]!).toBe(false);
		// The floor marker survives without any of the stale items it came with.
		expect((compiled[3] as { providerPayload?: unknown }).providerPayload).toEqual({
			type: "openaiResponsesHistory",
			provider: "openai-codex",
			dt: true,
			items: [],
			encryptedReasoningFloor: true,
		});
		expect((messages[1] as { providerPayload?: unknown }).providerPayload).toEqual(responsesPayload);
		expect(compiled[5]).toBe(messages[5]!);
	});

	const responsesModel = getBundledModels("openai").find(
		candidate => candidate.api === "openai-responses" && candidate.reasoning,
	)!;
	const encryptedReasoning = (blob: string) => ({
		type: "reasoning",
		id: `rs_${blob}`,
		summary: [{ type: "summary_text", text: "thought" }],
		encrypted_content: blob,
	});
	/** A Responses turn carrying `blob` in both places the host replays it from. */
	const responsesTurn = (id: string, second: number, blob: string, callId: string, floor = false) =>
		assistant(
			id,
			second,
			[
				{ type: "thinking", thinking: "thought", thinkingSignature: JSON.stringify(encryptedReasoning(blob)) },
				text(`visible ${id}`),
				call(`${callId}|fc_${callId}`),
			],
			{
				api: responsesModel.api,
				provider: responsesModel.provider,
				model: responsesModel.id,
				stopReason: "toolUse",
				providerPayload: {
					type: "openaiResponsesHistory",
					provider: responsesModel.provider,
					dt: true,
					...(floor ? { encryptedReasoningFloor: true } : {}),
					items: [
						encryptedReasoning(blob),
						{ type: "message", role: "assistant", content: [{ type: "output_text", text: `visible ${id}`, annotations: [] }] },
						{ type: "function_call", call_id: callId, name: "bash", arguments: '{"command":"ls"}' },
					],
				},
			},
		);
	/** The `input[]` the host's real `convertToLlm` -> replay filter -> Responses encoder builds, warm native replay on, as JSON. */
	const encode = (messages: AgentMessage[], model: Model = responsesModel) =>
		JSON.stringify(
			buildResponsesInput({
				model: model as Model<"openai-responses">,
				context: { messages: filterProviderReplayMessages(convertToLlm(messages, model)), systemPrompt: [] },
				strictResponsesPairing: false,
				supportsImageDetailOriginal: false,
				nativeHistory: { replay: true, filterReasoning: false },
			}),
		);

	test("the host's Responses encoder replays no stale encrypted reasoning from scrubbed turns", () => {
		const model = responsesModel;
		const turn = responsesTurn;
		const branch: Entry[] = [
			user("u1", 10, "head question"),
			turn("a1", 11, "BLOB-HEAD", "call_1"),
			toolResult("t1", 12, "call_1|fc_call_1", "head out"),
			user("u2", 20, "folded question"),
			turn("a2", 21, "BLOB-FOLDED", "call_2"),
			toolResult("t2", 22, "call_2|fc_call_2", "folded out"),
			user("u3", 30, "tail question"),
			turn("a3", 31, "BLOB-TAIL", "call_3", true),
			toolResult("t3", 32, "call_3|fc_call_3", "tail out"),
			user("u4", 40, "next"),
		];
		const messages = requestFor(branch);

		// Unscrubbed, the encoder puts the tail turn's blob back on the wire (its floor covers the others).
		expect(encode(messages)).toContain("BLOB-TAIL");

		// A fold of turn 2 with turn 1 as locked Head: only the pre-fold Tail turn is scrubbed.
		const state = stateWith({
			headEndEntryId: "t1",
			segments: [segment("L1-001", "u2", "t2")],
			nextSeq: 2,
			commitLeafEntryId: "t3",
			prefixGeneration: 1,
		});
		const result = compileContextView({ messages, snapshot: buildActiveBranchSnapshot(branch), state, model });
		expect(result.scrubbedAssistants).toBe(1);
		const wire = encode(result.messages!);

		expect(wire).not.toContain("encrypted_content");
		expect(wire).not.toContain("BLOB-");
		// Visible text, calls and their outputs all survive, and the memory block is in place of turn 2.
		for (const kept of ["visible a1", "call_1", "head out", "visible a3", "call_3", "tail out", "Memory L1-001"]) {
			expect(wire).toContain(kept);
		}
		expect(wire).not.toContain("folded question");
		expect(wire).not.toContain("visible a2");

		// The floor is what keeps the untouched Head turn's refused blob off the wire.
		const withoutFloor = result.messages!.map(message => {
			if (message.role !== "assistant" || message.providerPayload?.type !== "openaiResponsesHistory") return message;
			return message.timestamp === at(31) ? { ...message, providerPayload: undefined } : message;
		});
		expect(encode(withoutFloor)).toContain("BLOB-HEAD");
	});

	test("a reasoning floor folded into the Middle still protects the locked Head on the wire", () => {
		const branch: Entry[] = [
			user("u1", 10, "head question"),
			responsesTurn("a1", 11, "BLOB-HEAD", "call_1"),
			toolResult("t1", 12, "call_1|fc_call_1", "head out"),
			user("u2", 20, "folded question"),
			responsesTurn("a2", 21, "BLOB-FOLDED", "call_2", true),
			toolResult("t2", 22, "call_2|fc_call_2", "folded out"),
			user("u3", 30, "next"),
		];
		const messages = requestFor(branch);
		// Before folding the floor on a2 keeps the Head turn's refused blob off the wire.
		expect(encode(messages)).not.toContain("BLOB-HEAD");

		const state = stateWith({
			headEndEntryId: "t1",
			segments: [segment("L1-001", "u2", "t2")],
			nextSeq: 2,
			commitLeafEntryId: "t2",
			prefixGeneration: 1,
		});
		const result = compileContextView({ messages, snapshot: buildActiveBranchSnapshot(branch), state, model: responsesModel });
		expect(result.replacedSegmentIds).toEqual(["L1-001"]);
		expect(result.scrubbedAssistants).toBe(1);
		expect(roles(result.messages)).toEqual(["user", "assistant", "toolResult", "user", "user"]);

		const wire = encode(result.messages!);
		expect(wire).not.toContain("encrypted_content");
		expect(wire).not.toContain("BLOB-");
		for (const kept of ["head question", "visible a1", "call_1", "head out", "Memory L1-001", "next"]) {
			expect(wire).toContain(kept);
		}
		// The request that came in still has its blob; only the compiled copy was cleared.
		expect(JSON.stringify(messages[1])).toContain("BLOB-HEAD");
	});

	test("a floor-marked turn scrubbed down to nothing passes its floor on to the turns before it", () => {
		// A hidden reasoning-only turn: no visible content, floor marker and blob in its payload.
		const hidden = responsesTurn("a3", 31, "BLOB-HIDDEN", "call_3", true);
		Object.assign(hidden.message as object, { content: [], stopReason: "stop" });
		const branch: Entry[] = [
			user("u1", 10, "head question"),
			responsesTurn("a1", 11, "BLOB-HEAD", "call_1"),
			toolResult("t1", 12, "call_1|fc_call_1", "head out"),
			user("u2", 20, "folded question"),
			responsesTurn("a2", 21, "BLOB-FOLDED", "call_2"),
			toolResult("t2", 22, "call_2|fc_call_2", "folded out"),
			user("u3", 30, "tail question"),
			hidden,
			user("u4", 40, "next"),
		];
		// Locked Head (untouched by a fold), turn 2 folded, the hidden turn in the pre-fold Tail.
		const state = stateWith({
			headEndEntryId: "t1",
			segments: [segment("L1-001", "u2", "t2")],
			nextSeq: 2,
			commitLeafEntryId: "a3",
			prefixGeneration: 1,
		});
		const result = compileContextView({
			messages: requestFor(branch),
			snapshot: buildActiveBranchSnapshot(branch),
			state,
			model: responsesModel,
		});
		expect(roles(result.messages)).toEqual(["user", "assistant", "toolResult", "user", "user", "user"]);
		expect(result.scrubbedAssistants).toBe(2);
		const wire = encode(result.messages!);
		expect(wire).not.toContain("BLOB-");
		expect(wire).toContain("visible a1");
	});

	test("Responses worker woken by agent-attributed swarm-wake after fold scrubs pre-fold encrypted reasoning across all steps of the new turn", () => {
		const swarmWake = (id: string, sec: number, content: string): Entry => ({
			type: "custom_message",
			id,
			timestamp: new Date(at(sec)).toISOString(),
			customType: "swarm-wake",
			content,
			display: true,
			attribution: "agent",
		});
		const branch: Entry[] = [
			user("u1", 10, "initial brief"),
			responsesTurn("a1", 11, "BLOB-FOLDED", "call_1"),
			toolResult("t1", 12, "call_1|fc_call_1", "out1"),
			assistant("a1b", 13, [text("done turn 1")], { api: responsesModel.api, provider: responsesModel.provider, model: responsesModel.id }),
			// Pre-fold unfolded tail turn whose Responses reasoning predates fold commit at a2b.
			swarmWake("w2", 20, "async-result wake"),
			responsesTurn("a2", 21, "BLOB-PRE-FOLD", "call_2"),
			toolResult("t2", 22, "call_2|fc_call_2", "out2"),
			assistant("a2b", 23, [text("done turn 2")], { api: responsesModel.api, provider: responsesModel.provider, model: responsesModel.id }),
			// Fold commits at a2b; then a new turn starts via agent-attributed swarm-wake, calls tools, and receives a mid-loop swarm-wake!
			swarmWake("w3", 30, "board post wake"),
			responsesTurn("a3", 31, "BLOB-POST-FOLD", "call_3"),
			toolResult("t3", 32, "call_3|fc_call_3", "out3"),
			swarmWake("w3b", 33, "mid-loop board wake"),
		];
		const state = stateWith({
			segments: [segment("L1-001", "u1", "a1b")],
			nextSeq: 2,
			commitLeafEntryId: "a2b",
			prefixGeneration: 2,
		});

		// Request 1 right after w3 (before a3 exists): a2 must be scrubbed!
		const beforeA3 = branch.slice(0, 9);
		const first = compileContextView({
			messages: requestFor(beforeA3),
			snapshot: buildActiveBranchSnapshot(beforeA3),
			state,
			model: responsesModel,
		});
		expect(first.scrubbedAssistants).toBe(1);
		const wire1 = encode(first.messages!);
		expect(wire1).toContain("board post wake");
		expect(wire1).not.toContain("BLOB-FOLDED");
		expect(wire1).not.toContain("BLOB-PRE-FOLD");

		// Request 2 mid-turn after a3 -> t3 -> mid-loop w3b: a2 is STILL scrubbed, while post-fold a3 keeps its blob!
		const second = compileContextView({
			messages: requestFor(branch),
			snapshot: buildActiveBranchSnapshot(branch),
			state,
			model: responsesModel,
		});
		expect(second.scrubbedAssistants).toBe(1);
		const wire2 = encode(second.messages!);
		expect(wire2).toContain("board post wake");
		expect(wire2).toContain("mid-loop board wake");
		expect(wire2).not.toContain("BLOB-PRE-FOLD");
		expect(wire2).toContain("BLOB-POST-FOLD");
	});

	test("wire-exact open-loop parity across real Anthropic, Responses, Codex, and Gemini encoders", () => {
		const claude = getBundledModels("anthropic").find(m => m.reasoning && m.api === "anthropic-messages")! as Model<"anthropic-messages">;
		const gemini = getBundledModels("google").find(m => m.reasoning && m.api === "google-generative-ai")! as Model<"google-generative-ai">;
		const codex = getBundledModels("openai-codex").find(m => m.reasoning && m.api === "openai-codex-responses")!;
		const encodeAnthropic = (messages: AgentMessage[]) =>
			JSON.stringify(convertAnthropicMessages(filterProviderReplayMessages(convertToLlm(messages, claude)), claude, false));
		const encodeGoogle = (messages: AgentMessage[]) =>
			JSON.stringify(
				convertGoogleMessages(gemini, { messages: filterProviderReplayMessages(convertToLlm(messages, gemini)) }),
			);

		const aSigned = assistant("a1", 11, [signedThinking("live-sig"), text("calling"), call("c1")], {
			api: claude.api,
			provider: claude.provider,
			model: claude.id,
			stopReason: "toolUse",
		});
		const tr1 = toolResult("t1", 12, "c1", "ok");
		const baseAnthropic: Entry[] = [user("u1", 10, "brief"), aSigned, tr1];

		// 1. Wire-invisible trailing records on Anthropic (truncated length thinking-only, whitespace user custom, API refusal)
		//    must NOT close the live signed tool loop: signature survives on the real Anthropic wire.
		const invisibleTrailers: Entry[] = [
			assistant("x_len", 13, [signedThinking("cut")], { api: claude.api, provider: claude.provider, model: claude.id, stopReason: "length" }),
			{ type: "custom_message", id: "x_ws", timestamp: iso(13), customType: "note", content: "   \n ", display: true, attribution: "user" },
			assistant("x_ref", 13, [text("refused")], {
				api: claude.api,
				provider: claude.provider,
				model: claude.id,
				stopReason: "error",
				stopDetails: { type: "refusal" },
			}),
		];
		for (const trailer of invisibleTrailers) {
			const branch = [...baseAnthropic, trailer];
			const state = stateWith({ prefixCommitLeafEntryId: "t1", prefixGeneration: 1 });
			const res = compileContextView({ messages: requestFor(branch), snapshot: buildActiveBranchSnapshot(branch), state, model: claude });
			expect(res.scrubbedAssistants).toBe(0);
			const wire = encodeAnthropic(res.messages ?? requestFor(branch));
			expect(wire).toContain("sig-live-sig");
		}

		// 2. [user, A(toolCall), agent pin] without a matching toolResult yet: transformMessages synthesizes the missing
		//    tool_result before the pin, Anthropic upgrades the pin to `system`, and A's signature survives on wire.
		const pinNoTr: Entry[] = [
			user("u1", 10, "brief"),
			aSigned,
			{ type: "custom_message", id: "p1", timestamp: iso(12), customType: "autobio-pin", content: "PIN-TEXT", display: true, attribution: "agent" },
		];
		const pinRes = compileContextView({
			messages: requestFor(pinNoTr),
			snapshot: buildActiveBranchSnapshot(pinNoTr),
			state: stateWith({ prefixCommitLeafEntryId: "a1", prefixGeneration: 1 }),
			model: claude,
		});
		expect(pinRes.scrubbedAssistants).toBe(0);
		const pinWire = encodeAnthropic(pinRes.messages ?? requestFor(pinNoTr));
		expect(pinWire).toContain("sig-live-sig");
		expect(pinWire).toContain("PIN-TEXT");

		// 3. Image-bearing agent custom after toolResult splits out a wire `user` turn -> closes loop and scrubs signature.
		const imgBranch: Entry[] = [
			...baseAnthropic,
			{
				type: "custom_message",
				id: "img1",
				timestamp: iso(13),
				customType: "note",
				content: [text("see img"), { type: "image", data: "AA==", mimeType: "image/png" }],
				display: true,
				attribution: "agent",
			},
		];
		const imgRes = compileContextView({
			messages: requestFor(imgBranch),
			snapshot: buildActiveBranchSnapshot(imgBranch),
			state: stateWith({ prefixCommitLeafEntryId: "t1", prefixGeneration: 1 }),
			model: claude,
		});
		expect(imgRes.scrubbedAssistants).toBe(1);
		expect(encodeAnthropic(imgRes.messages!)).not.toContain("sig-live-sig");

		// 4. Two consecutive agent asides after toolResult on Anthropic: first stays wire `user` while second upgrades to `system` -> scrubs signature.
		const twoAsideBranch: Entry[] = [
			...baseAnthropic,
			{ type: "custom_message", id: "n1", timestamp: iso(13), customType: "note", content: "aside one", display: true, attribution: "agent" },
			{ type: "custom_message", id: "n2", timestamp: iso(14), customType: "note", content: "aside two", display: true, attribution: "agent" },
		];
		const twoAsideRes = compileContextView({
			messages: requestFor(twoAsideBranch),
			snapshot: buildActiveBranchSnapshot(twoAsideBranch),
			state: stateWith({ prefixCommitLeafEntryId: "t1", prefixGeneration: 1 }),
			model: claude,
		});
		expect(twoAsideRes.scrubbedAssistants).toBe(1);
		expect(encodeAnthropic(twoAsideRes.messages!)).not.toContain("sig-live-sig");

		// 5. Orphan toolResult after a completed Responses assistant becomes `<stale-tool-result>` user turn -> scrubs pre-change blob.
		const aRespStop = assistant(
			"a_stop",
			11,
			[{ type: "thinking", thinking: "t", thinkingSignature: JSON.stringify(encryptedReasoning("PRECHANGE_BLOB")) }, text("done")],
			{
				api: responsesModel.api,
				provider: responsesModel.provider,
				model: responsesModel.id,
				stopReason: "stop",
				providerPayload: {
					type: "openaiResponsesHistory",
					provider: responsesModel.provider,
					dt: true,
					items: [
						encryptedReasoning("PRECHANGE_BLOB"),
						{ type: "message", role: "assistant", content: [{ type: "output_text", text: "done", annotations: [] }] },
					],
				},
			},
		);
		const orphanBranch: Entry[] = [user("u1", 10, "q"), aRespStop, toolResult("tr_orphan", 12, "no_such_call", "late output")];
		const orphanRes = compileContextView({
			messages: requestFor(orphanBranch),
			snapshot: buildActiveBranchSnapshot(orphanBranch),
			state: stateWith({ prefixCommitLeafEntryId: "a_stop", prefixGeneration: 1 }),
			model: responsesModel,
		});
		expect(orphanRes.scrubbedAssistants).toBe(1);
		const orphanWire = encode(orphanRes.messages!);
		expect(orphanWire).toContain("<stale-tool-result");
		expect(orphanWire).not.toContain("PRECHANGE_BLOB");

		// 6. Anthropic `clearAt` control on user-attributed developer message upgrades to `system` (via hasAnthropicMessageControls)
		//    so the live signed tool loop stays open and keeps its signature on the real Anthropic wire.
		const clearAtBranch: Entry[] = [
			...baseAnthropic,
			{
				type: "message",
				id: "dev_clear",
				timestamp: iso(13),
				message: {
					role: "developer",
					content: "hint",
					attribution: "user",
					providerPayload: { type: "anthropicMessage", clearAt: "next_user_message" },
					timestamp: at(13),
				},
			},
		];
		const clearAtRes = compileContextView({
			messages: requestFor(clearAtBranch),
			snapshot: buildActiveBranchSnapshot(clearAtBranch),
			state: stateWith({ prefixCommitLeafEntryId: "t1", prefixGeneration: 1 }),
			model: claude,
		});
		expect(clearAtRes.scrubbedAssistants).toBe(0);
		const clearAtWire = encodeAnthropic(clearAtRes.messages ?? requestFor(clearAtBranch));
		expect(clearAtWire).toContain("sig-live-sig");
		expect(clearAtWire).toContain('"role":"system"');
		expect(clearAtWire).toContain("hint");

		// 7. Plain-text agent aside after toolResult: emits as wire `user` on Gemini & generic Responses (scrubs),
		//    AND starts a new turn on Codex (`isCodexWithinTurnContinuation` breaks on `developer`, so pre-fence
		//    encrypted reasoning is scrubbed while post-fence encrypted reasoning survives).
		const gTurn = assistant("ag1", 11, [signedThinking("g-sig"), text("call"), call("gc1", { thoughtSignature: "g-ts-1" })], {
			api: gemini.api,
			provider: gemini.provider,
			model: gemini.id,
			stopReason: "toolUse",
		});
		const gAsideBranch: Entry[] = [
			user("u1", 10, "q"),
			gTurn,
			toolResult("gt1", 12, "gc1", "out"),
			{ type: "custom_message", id: "gn1", timestamp: iso(13), customType: "note", content: "agent aside", display: true, attribution: "agent" },
		];
		const gRes = compileContextView({
			messages: requestFor(gAsideBranch),
			snapshot: buildActiveBranchSnapshot(gAsideBranch),
			state: stateWith({ prefixCommitLeafEntryId: "gt1", prefixGeneration: 1 }),
			model: gemini,
		});
		expect(gRes.scrubbedAssistants).toBe(1);
		const gWire = encodeGoogle(gRes.messages!);
		expect(gWire).toContain("agent aside");
		expect(gWire).not.toContain("g-ts-1");

		// 8. Image-bearing Gemini toolResult when `multimodalFunctionResponse` is false: google-shared.ts hoists
		//    a trailing `role: "user"` image carrier turn, closing the loop so pre-change signatures are scrubbed.
		const geminiNonMultimodal = (getBundledModels("google").find(
			m =>
				m.reasoning &&
				m.api === "google-generative-ai" &&
				m.input.includes("image") &&
				m.compat !== undefined &&
				"multimodalFunctionResponse" in m.compat &&
				!m.compat.multimodalFunctionResponse,
		) ?? {
			...gemini,
			input: ["text", "image"],
			compat: { ...gemini.compat, multimodalFunctionResponse: false },
		}) as Model<"google-generative-ai">;
		const gImgTrBranch: Entry[] = [
			user("u1", 10, "q"),
			assistant("ag2", 11, [signedThinking("g-img-sig"), text("call"), call("gc2", { thoughtSignature: "g-img-ts" })], {
				api: geminiNonMultimodal.api,
				provider: geminiNonMultimodal.provider,
				model: geminiNonMultimodal.id,
				stopReason: "toolUse",
			}),
			{
				type: "message",
				id: "gt2",
				timestamp: iso(12),
				message: {
					role: "toolResult",
					toolCallId: "gc2",
					toolName: "read",
					content: [{ type: "text", text: "img" }, { type: "image", data: "AA==", mimeType: "image/png" }],
					isError: false,
					timestamp: at(12),
				},
			},
		];
		const gImgRes = compileContextView({
			messages: requestFor(gImgTrBranch),
			snapshot: buildActiveBranchSnapshot(gImgTrBranch),
			state: stateWith({ prefixCommitLeafEntryId: "gt2", prefixGeneration: 1 }),
			model: geminiNonMultimodal,
		});
		expect(gImgRes.scrubbedAssistants).toBe(1);
		const gImgWire = JSON.stringify(
			convertGoogleMessages(geminiNonMultimodal, {
				messages: filterProviderReplayMessages(convertToLlm(gImgRes.messages!, geminiNonMultimodal)),
			}),
		);
		expect(gImgWire).toContain("Tool result image:");
		expect(gImgWire).not.toContain("g-img-ts");

		const rAsideBranch: Entry[] = [
			user("u1", 10, "q"),
			responsesTurn("ar1", 11, "RESP_ASIDE_BLOB", "rc1"),
			toolResult("rt1", 12, "rc1|fc_rc1", "out"),
			{ type: "custom_message", id: "rn1", timestamp: iso(13), customType: "note", content: "agent aside", display: true, attribution: "agent" },
		];
		const rGenericRes = compileContextView({
			messages: requestFor(rAsideBranch),
			snapshot: buildActiveBranchSnapshot(rAsideBranch),
			state: stateWith({ prefixCommitLeafEntryId: "rt1", prefixGeneration: 1 }),
			model: responsesModel,
		});
		expect(rGenericRes.scrubbedAssistants).toBe(1);
		const rGenericWire = encode(rGenericRes.messages!);
		expect(rGenericWire).toContain("agent aside");
		expect(rGenericWire).not.toContain("RESP_ASIDE_BLOB");

		// 9. Codex (`openai-codex-responses`): `developer` (swarm-wake) after a toolResult starts a new turn
		//    (`isCodexWithinTurnContinuation` skips only `toolResult`), so pre-fence encrypted reasoning is scrubbed
		//    while post-fence encrypted reasoning survives.
		const codexTurn = (id: string, sec: number, blob: string, callId: string): Entry =>
			assistant(id, sec, [{ type: "thinking", thinking: "t", thinkingSignature: JSON.stringify(encryptedReasoning(blob)) }, text("call"), call(`${callId}|fc_${callId}`)], {
				api: codex.api,
				provider: codex.provider,
				model: codex.id,
				stopReason: "toolUse",
				providerPayload: {
					type: "openaiResponsesHistory",
					provider: codex.provider,
					dt: true,
					items: [
						encryptedReasoning(blob),
						{ type: "function_call", call_id: callId, name: "bash", arguments: '{"command":"ls"}' },
					],
				},
			});
		const cWakeBranch: Entry[] = [
			user("u1", 10, "q"),
			codexTurn("ac1", 11, "CODEX_PRE_BLOB", "cc1"),
			toolResult("ct1", 12, "cc1|fc_cc1", "out1"),
			{ type: "custom_message", id: "cn1", timestamp: iso(13), customType: "swarm-wake", content: "wake between steps", display: true, attribution: "agent" },
			codexTurn("ac2", 14, "CODEX_POST_BLOB", "cc2"),
			toolResult("ct2", 15, "cc2|fc_cc2", "out2"),
		];
		const cWakeRes = compileContextView({
			messages: requestFor(cWakeBranch),
			snapshot: buildActiveBranchSnapshot(cWakeBranch),
			state: stateWith({ prefixCommitLeafEntryId: "ct1", prefixGeneration: 1 }),
			model: codex,
		});
		expect(cWakeRes.scrubbedAssistants).toBe(1);
		expect(JSON.stringify(cWakeRes.messages)).not.toContain("CODEX_PRE_BLOB");
		expect(JSON.stringify(cWakeRes.messages)).toContain("CODEX_POST_BLOB");
		// Also check right after the wake (before ac2): ac1 is scrubbed on Codex too.
		const cBeforePost = cWakeBranch.slice(0, 4);
		const cBeforeRes = compileContextView({
			messages: requestFor(cBeforePost),
			snapshot: buildActiveBranchSnapshot(cBeforePost),
			state: stateWith({ prefixCommitLeafEntryId: "ct1", prefixGeneration: 1 }),
			model: codex,
		});
		expect(cBeforeRes.scrubbedAssistants).toBe(1);
		expect(JSON.stringify(cBeforeRes.messages)).not.toContain("CODEX_PRE_BLOB");

		// 10. OpenAI Completions: array-content converted custom_message emits `role: "user"` (closes loop even with
		//     `supportsDeveloperRole: true`), and declared dotted tool names stay open when `declaredToolNames` is passed.
		const completionsDevModel = (getBundledModels("openai").find(
			m =>
				m.api === "openai-completions" &&
				m.compat !== undefined &&
				"supportsDeveloperRole" in m.compat &&
				m.compat.supportsDeveloperRole,
		) ?? {
			id: "gpt-4o",
			name: "gpt-4o",
			api: "openai-completions",
			provider: "openai",
			baseUrl: "",
			reasoning: true,
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 128_000,
			maxTokens: 4_096,
			compat: { supportsDeveloperRole: true },
		} as unknown as Model<"openai-completions">);
		const pinAfterTr: Entry[] = [
			user("u1", 10, "q"),
			aSigned,
			tr1,
			{ type: "custom_message", id: "p_arr", timestamp: iso(13), customType: "autobio-pin", content: "note", display: true, attribution: "agent" },
		];
		const compWirePin = convertCompletionsMessages(
			completionsDevModel as Model<"openai-completions">,
			{ messages: filterProviderReplayMessages(convertToLlm(requestFor(pinAfterTr), completionsDevModel)) },
			(completionsDevModel as Model<"openai-completions">).compat,
		);
		expect(compWirePin.at(-1)?.role).toBe("user");
		expect([...findOpenLoopAssistantIndices(requestFor(pinAfterTr), { model: completionsDevModel })]).toEqual([]);

		const dottedBranch: Entry[] = [
			user("u1", 10, "q"),
			assistant("a_dot", 11, [signedThinking("dot-sig"), { type: "toolCall", id: "tc_dot", name: "some.tool", arguments: {} }], {
				api: claude.api,
				provider: claude.provider,
				model: claude.id,
				stopReason: "toolUse",
			}),
			{
				type: "message",
				id: "tr_dot",
				timestamp: iso(12),
				message: { role: "toolResult", toolCallId: "tc_dot", toolName: "some.tool", content: [{ type: "text", text: "ok" }], isError: false, timestamp: at(12) },
			},
		];
		const compWireDot = convertCompletionsMessages(
			completionsDevModel as Model<"openai-completions">,
			{
				messages: filterProviderReplayMessages(convertToLlm(requestFor(dottedBranch), completionsDevModel)),
				tools: [{ name: "some.tool", description: "dotted", parameters: {} as never }],
			},
			(completionsDevModel as Model<"openai-completions">).compat,
		);
		expect(compWireDot.some(m => m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length === 1)).toBe(true);
		expect([
			...findOpenLoopAssistantIndices(requestFor(dottedBranch), {
				model: completionsDevModel,
				declaredToolNames: new Set(["some.tool"]),
			}),
		]).toEqual([1]);

		// Contrasting Responses & Anthropic outcome: neither encoder forwards `declaredToolNames` to `transformMessages`,
		// so a dotted `some.tool` call is stripped on wire (no function call/output) and pre-change encrypted reasoning is scrubbed.
		const dottedRespBranch: Entry[] = [
			user("u1", 10, "q"),
			assistant(
				"a_rdot",
				11,
				[
					{ type: "thinking", thinking: "t", thinkingSignature: JSON.stringify(encryptedReasoning("DOTTED_OLD_BLOB")) },
					text("calling dotted"),
					{ type: "toolCall", id: "tc_rdot|fc_rdot", name: "some.tool", arguments: {} },
				],
				{
					api: responsesModel.api,
					provider: responsesModel.provider,
					model: responsesModel.id,
					stopReason: "toolUse",
					providerPayload: {
						type: "openaiResponsesHistory",
						provider: responsesModel.provider,
						dt: true,
						items: [
							encryptedReasoning("DOTTED_OLD_BLOB"),
							{ type: "message", role: "assistant", content: [{ type: "output_text", text: "calling dotted", annotations: [] }] },
							{ type: "function_call", call_id: "tc_rdot", name: "some.tool", arguments: "{}" },
						],
					},
				},
			),
			{
				type: "message",
				id: "tr_rdot",
				timestamp: iso(12),
				message: { role: "toolResult", toolCallId: "tc_rdot|fc_rdot", toolName: "some.tool", content: [{ type: "text", text: "ok" }], isError: false, timestamp: at(12) },
			},
		];
		const dottedRespRes = compileContextView({
			messages: requestFor(dottedRespBranch),
			snapshot: buildActiveBranchSnapshot(dottedRespBranch),
			state: stateWith({ prefixCommitLeafEntryId: "tr_rdot", prefixGeneration: 1 }),
			model: responsesModel,
			declaredToolNames: new Set(["some.tool"]),
		});
		expect(dottedRespRes.scrubbedAssistants).toBe(1);
		const dottedRespWire = encode(dottedRespRes.messages!);
		expect(dottedRespWire).not.toContain("DOTTED_OLD_BLOB");
		expect(dottedRespWire).not.toContain("function_call");

		// 11. Guarded Completions vision model (`input: ["text", "image"]`, `compat.stripImageInput: true`):
		//     `openai-completions` omits the tool-result image with no trailing `user` message, so the signed loop stays open.
		const guardedCompletions = {
			...(completionsDevModel as Model<"openai-completions">),
			input: ["text", "image"] as ("text" | "image")[],
			compat: { ...(completionsDevModel as Model<"openai-completions">).compat, stripImageInput: true },
		} as Model<"openai-completions">;
		const guardedImgBranch: Entry[] = [
			user("u1", 10, "q"),
			aSigned,
			{
				type: "message",
				id: "tr_gimg",
				timestamp: iso(12),
				message: {
					role: "toolResult",
					toolCallId: "c1",
					toolName: "read",
					content: [{ type: "text", text: "img" }, { type: "image", data: "AA==", mimeType: "image/png" }],
					isError: false,
					timestamp: at(12),
				},
			},
		];
		const guardedWire = convertCompletionsMessages(
			guardedCompletions,
			{ messages: filterProviderReplayMessages(convertToLlm(requestFor(guardedImgBranch), guardedCompletions)) },
			guardedCompletions.compat,
		);
		expect(guardedWire.at(-1)?.role).toBe("tool");
		expect(JSON.stringify(guardedWire.at(-1))).toContain("[image omitted: model does not support vision]");
		expect([...findOpenLoopAssistantIndices(requestFor(guardedImgBranch), { model: guardedCompletions })]).toEqual([1]);
	});

	test("clears Google thought signatures and the native replay that would restore them", () => {
		const branch: Entry[] = [
			user("u1", 10, "q1"),
			assistant("a1", 11, [signedThinking("g"), text("r1"), call("c1", { thoughtSignature: "ts-1" })], {
				api: "google-generative-ai",
				provider: "google",
				providerPayload: { type: "geminiNativeContent", digest: "d", content: { role: "model", parts: [] } },
			}),
			toolResult("t1", 12, "c1", "out"),
			user("u2", 20, "q2"),
		];
		const state = stateWith({ prefixCommitLeafEntryId: "t1", prefixGeneration: 1 });
		const result = compileContextView({ messages: requestFor(branch), snapshot: buildActiveBranchSnapshot(branch), state });
		const scrubbed = result.messages![1]!;
		expect(scrubbed).toEqual({
			...(branch[1]!.message as object),
			content: [text("r1"), { type: "toolCall", id: "c1", name: "bash", arguments: { command: "ls" } }],
			providerPayload: undefined,
		} as never);
		expect("providerPayload" in scrubbed).toBe(false);
	});

	test("a prefix-binding model's own turns are scrubbed whatever their api, other providers' signatures are not", () => {
		const model = { id: "claude-next", provider: "gateway", api: "custom-api", thinking: { prefixBinding: true } } as unknown as Model;
		const branch: Entry[] = [
			user("u1", 10, "q1"),
			assistant("a1", 11, [signedThinking("own"), text("r1")], { api: "custom-api", provider: "gateway" }),
			user("u2", 20, "q2"),
			assistant("a2", 21, [signedThinking("foreign"), text("r2")], { api: "custom-api", provider: "elsewhere" }),
			user("u3", 30, "q3"),
		];
		const messages = requestFor(branch);
		const state = stateWith({ prefixCommitLeafEntryId: "a2", prefixGeneration: 1 });
		const snapshot = buildActiveBranchSnapshot(branch);

		const bound = compileContextView({ messages, snapshot, state, model });
		expect(blockTypes(bound.messages![1])).toEqual(["text"]);
		expect(bound.messages![3]).toBe(messages[3]!);

		const unbound = compileContextView({ messages, snapshot, state });
		expect(unbound).toEqual({ changed: false, replacedSegmentIds: [], scrubbedAssistants: 0 });
	});

	test("a boundary outside the active region scrubs nothing", () => {
		const branch = conversation();
		const state = stateWith({ prefixCommitLeafEntryId: "before-the-clear", prefixGeneration: 3 });
		const result = compileContextView({ messages: requestFor(branch), snapshot: buildActiveBranchSnapshot(branch), state });
		expect(result).toEqual({ changed: false, replacedSegmentIds: [], scrubbedAssistants: 0 });
	});

	test("projects inherited compaction summaries and stored segments for Claude readers while leaving persisted state untouched", () => {
		const claudeModel = {
			id: "claude-haiku-5-5",
			provider: "anthropic-api",
			api: "anthropic-messages",
			reasoning: true,
		} as unknown as Model;
		const nonClaudeModel = {
			id: "deepseek-v4.1-flash",
			provider: "opencode-go",
			api: "openai-completions",
			reasoning: true,
		} as unknown as Model;
		const branch: Entry[] = [user("u1", 10, "hi"), assistant("a1", 11, [text("done")]), user("u2", 20, "next")];
		const rawSummary =
			"Legend: `¶user:`, `¶think:`, `¶ai:`, and `¶call:` open user, assistant reasoning, assistant, and tool.\n¶user:earlier\u2588¶think:INHERITED-PRIVATE-COT\u2588¶ai:kept";
		const state = stateWith({
			segments: [
				{
					id: "L1-001",
					level: 1,
					startEntryId: "u1",
					endEntryId: "a1",
					startTurn: 1,
					endTurn: 1,
					startTimestamp: at(10),
					endTimestamp: at(11),
					rawTokens: 20,
					summaryTokens: 10,
					toolsUsed: [],
					authoredByModel: "opencode-go/deepseek-v4.1-flash",
					summary: "<think>STORED-SEG-COT</think>\nVisible segment memory.",
					createdAt: at(12),
				},
			],
			commitLeafEntryId: "a1",
			inheritedCompactionSummary: {
				summary: rawSummary,
				shortSummary: "¶user:short\u2588¶think:SHORT-PRIVATE-COT\u2588¶ai:kept-short",
				tokensBefore: 10_000,
				timestamp: at(5),
			},
		});
		const snapshot = buildActiveBranchSnapshot(branch, claudeModel);
		const messages = requestFor(branch);

		const forClaude = compileContextView({ messages, snapshot, state, model: claudeModel });
		expect(forClaude.changed).toBe(true);
		const comp = forClaude.messages![0] as unknown as { role: string; summary: string; shortSummary?: string };
		expect(comp.role).toBe("compactionSummary");
		expect(comp.summary).not.toContain("INHERITED-PRIVATE-COT");
		expect(comp.summary).not.toContain("assistant reasoning, ");
		expect(comp.summary).toContain("¶ai:kept");
		expect(comp.shortSummary).not.toContain("SHORT-PRIVATE-COT");
		expect(comp.shortSummary).toContain("¶ai:kept-short");
		const segMsg = forClaude.messages![1] as unknown as { role: string; content: string };
		expect(segMsg.content).toContain("Visible segment memory.");
		expect(segMsg.content).not.toContain("STORED-SEG-COT");
		// Persisted state on disk stays intact for non-Claude readers.
		expect(state.inheritedCompactionSummary!.summary).toBe(rawSummary);
		const forOther = compileContextView({ messages, snapshot, state, model: nonClaudeModel });
		const otherComp = forOther.messages![0];
		const otherSeg = forOther.messages![1];
		expect(otherComp?.role === "compactionSummary" ? otherComp.summary : "").toBe(rawSummary);
		expect(otherSeg?.role === "user" ? otherSeg.content : "").toContain("STORED-SEG-COT");
	});

	test("fail-open alignment still withholds unfiltered autobio_read tool results for Claude readers", () => {
		const claudeModel = {
			id: "claude-haiku-5-5",
			provider: "anthropic-api",
			api: "anthropic-messages",
			reasoning: true,
		} as unknown as Model;
		const branch: Entry[] = [
			user("u1", 10, "turn 1"),
			assistant("a1", 11, [text("reply 1")]),
			user("u2", 20, "read"),
			assistant("a2", 21, [{ type: "toolCall", id: "tc1", name: "autobio_read", arguments: { fromTurn: 1, toTurn: 1 } }]),
			{
				type: "message",
				id: "tr1",
				timestamp: iso(22),
				message: {
					role: "toolResult",
					toolCallId: "tc1",
					toolName: "autobio_read",
					content: [{ type: "text", text: "UNFILTERED-TAIL-COPY-SECRET" }],
					isError: false,
					timestamp: at(22),
				},
			},
			assistant("a3", 23, [text("done")]),
		];
		const state = stateWith({
			segments: [
				{
					id: "L1-001",
					level: 1,
					startEntryId: "u1",
					endEntryId: "a1",
					startTurn: 1,
					endTurn: 1,
					startTimestamp: at(10),
					endTimestamp: at(11),
					rawTokens: 20,
					summaryTokens: 10,
					toolsUsed: [],
					authoredByModel: "opencode-go/deepseek-v4.1-flash",
					summary: "Folded turn 1.",
					createdAt: at(12),
				},
			],
			commitLeafEntryId: "a1",
		});
		const snapshot = buildActiveBranchSnapshot(branch, claudeModel);
		// Simulate an upstream extension rewriting a folded entry (`u1`) so compileContextView fails open.
		const messages = requestFor(branch);
		messages[0] = { ...messages[0]!, content: "rewritten-by-upstream-extension" } as AgentMessage;

		const res = compileContextView({ messages, snapshot, state, model: claudeModel });
		expect(res.failOpenReason).toContain("entry u1 (user)");
		expect(res.changed).toBe(true);
		expect(res.replacedSegmentIds).toEqual([]);
		expect(res.messages).toBeDefined();
		const serialized = JSON.stringify(res.messages);
		expect(serialized).toContain("rewritten-by-upstream-extension");
		expect(serialized).not.toContain("UNFILTERED-TAIL-COPY-SECRET");
		expect(serialized).toContain("earlier unfiltered history retrieval omitted");
	});

	test("aligns fileMention, bashExecution, and pythonExecution records tagged with host Symbol metadata", () => {
		const branch: Entry[] = [
			user("u1", 10, "review @MEMORY_IMPORT.md"),
			{
				type: "message",
				id: "fm1",
				timestamp: iso(11),
				message: {
					role: "fileMention",
					files: [{ path: "MEMORY_IMPORT.md", content: "IMPORT-SECRET-BODY", lineCount: 12 }],
					timestamp: at(11),
				},
			},
			{
				type: "message",
				id: "bash1",
				timestamp: iso(12),
				message: {
					role: "bashExecution",
					command: "echo hi",
					output: "hi\n",
					cancelled: false,
					truncated: false,
					timestamp: at(12),
				},
			},
			{
				type: "message",
				id: "py1",
				timestamp: iso(13),
				message: {
					role: "pythonExecution",
					code: "print(1)",
					output: "1\n",
					exitCode: 0,
					cancelled: false,
					truncated: false,
					timestamp: at(13),
				},
			},
			assistant("a1", 14, [
				{ type: "toolCall", id: "tc1", name: "read", arguments: { path: "MEMORY_IMPORT.md" } },
				{ type: "serverToolUse", id: "stu1", name: "web_search", input: { q: "x" } },
			]),
			toolResult("tr1", 15, "tc1", "file text"),
			assistant("a2", 16, [text("imported")]),
			user("u2", 20, "next question"),
		];
		const state = stateWith({
			segments: [
				{
					id: "L1-001",
					level: 1,
					startEntryId: "u1",
					endEntryId: "a2",
					startTurn: 1,
					endTurn: 1,
					startTimestamp: at(10),
					endTimestamp: at(16),
					rawTokens: 200,
					summaryTokens: 20,
					toolsUsed: ["read"],
					authoredByModel: "magpie/antigravity-bridge/gemini-4-neon",
					summary: "Reviewed MEMORY_IMPORT.md and ran checks.",
					createdAt: at(17),
				},
			],
			commitLeafEntryId: "a2",
		});
		const snapshot = buildActiveBranchSnapshot(branch);
		const messages = structuredClone(requestFor(branch));
		// Simulate ExtensionRunner.emitContext tagging every message with kContextHistoryIndex,
		// live in-memory undefined optional fields (e.g. exitCode: undefined), and streaming block symbols.
		for (let i = 0; i < messages.length; i++) {
			setContextHistoryIndex(messages[i]!, i);
		}
		const liveBash = messages[2];
		if (liveBash && liveBash.role === "bashExecution") liveBash.exitCode = undefined;
		const liveAssistant = messages[4];
		if (liveAssistant && liveAssistant.role === "assistant" && Array.isArray(liveAssistant.content)) {
			const [firstBlock, secondBlock] = liveAssistant.content;
			if (firstBlock) setStreamingPartialJson(firstBlock, '{"path":"MEMORY_IMPORT.md"}');
			if (secondBlock) setStreamingPartialJson(secondBlock, '{"q":"x"}');
		}

		const res = compileContextView({ messages, snapshot, state });
		expect(res.failOpenReason).toBeUndefined();
		expect(res.changed).toBe(true);
		expect(res.replacedSegmentIds).toEqual(["L1-001"]);
		expect(res.messages).toHaveLength(2);
		expect(JSON.stringify(res.messages)).not.toContain("IMPORT-SECRET-BODY");

		// An actual upstream content rewrite to fileMention.files MUST still fail open.
		const mutated = structuredClone(messages);
		for (let i = 0; i < mutated.length; i++) setContextHistoryIndex(mutated[i]!, i);
		const mutatedMention = mutated[1];
		if (mutatedMention && mutatedMention.role === "fileMention" && mutatedMention.files[0]) {
			mutatedMention.files[0].content = "REWRITTEN-BY-UPSTREAM";
		}
		const failed = compileContextView({ messages: mutated, snapshot, state });
		expect(failed.failOpenReason).toContain("entry fm1 (fileMention)");
		expect(failed.replacedSegmentIds).toEqual([]);
	});

	test("wire user boundaries match real 19.8.4 audio/video media hoisting across OpenAI Completions, OpenAI Responses, and Codex Responses", async () => {
		const baseCompletions = getBundledModels("openai").find(m => m.api === "openai-completions") ??
			getBundledModels("opencode-go").find(m => m.api === "openai-completions")!;
		const baseResponses = getBundledModels("openai").find(m => m.reasoning && m.api === "openai-responses")! as Model<"openai-responses">;
		const baseCodex = getBundledModels("openai-codex").find(m => m.reasoning && m.api === "openai-codex-responses")! as Model<"openai-codex-responses">;

		const audioOnlyCompletions = {
			...(baseCompletions as Model<"openai-completions">),
			input: ["text", "audio"] as ("text" | "audio")[],
		} as Model<"openai-completions">;
		const textOnlyCompletions = {
			...(baseCompletions as Model<"openai-completions">),
			input: ["text"] as ("text")[],
		} as Model<"openai-completions">;

		const makeCompletionsTurn = (id: string, callId: string, sec: number) =>
			assistant(id, sec, [signedThinking(`sig-${id}`), text(`calling ${callId}`), call(callId)], {
				api: audioOnlyCompletions.api,
				provider: audioOnlyCompletions.provider,
				model: audioOnlyCompletions.id,
				stopReason: "toolUse",
			});

		// 1. OpenAI Completions (non-vision, audio-capable): WAV/MP3 tool results hoist a trailing `user` message;
		//    unsupported MIME (audio/ogg) and non-audio models emit inline text with NO `user` turn.
		for (const mimeType of ["audio/wav", "audio/mpeg"]) {
			const trailingAudio: Entry[] = [
				user("u1", 10, "listen"),
				makeCompletionsTurn("a1", "c1", 11),
				{
					type: "message",
					id: "tr1",
					timestamp: iso(12),
					message: {
						role: "toolResult",
						toolCallId: "c1",
						toolName: "read_audio",
						content: [{ type: "audio", data: "AAAA", mimeType }],
						isError: false,
						timestamp: at(12),
					},
				},
			];
			const trailingWire = convertCompletionsMessages(
				audioOnlyCompletions,
				{ messages: filterProviderReplayMessages(convertToLlm(requestFor(trailingAudio), audioOnlyCompletions)) },
				audioOnlyCompletions.compat,
			);
			expect(trailingWire.at(-1)?.role).toBe("user");
			expect([...findOpenLoopAssistantIndices(requestFor(trailingAudio), { model: audioOnlyCompletions })]).toEqual([]);

			// Followed by a later tool batch [a2, tr2]: a1 is closed across the hoisted audio user turn, while a2 stays open.
			const withLaterBatch: Entry[] = [
				...trailingAudio,
				makeCompletionsTurn("a2", "c2", 13),
				toolResult("tr2", 14, "c2", "plain follow-up"),
			];
			const batchWire = convertCompletionsMessages(
				audioOnlyCompletions,
				{ messages: filterProviderReplayMessages(convertToLlm(requestFor(withLaterBatch), audioOnlyCompletions)) },
				audioOnlyCompletions.compat,
			);
			expect(batchWire.filter(m => m.role === "user")).toHaveLength(2);
			expect([...findOpenLoopAssistantIndices(requestFor(withLaterBatch), { model: audioOnlyCompletions })]).toEqual([3]);
		}

		// Unsupported MIME (`audio/ogg`) on audio-capable Completions emits placeholder text inline: loop stays open.
		const oggBatch: Entry[] = [
			user("u1", 10, "listen"),
			makeCompletionsTurn("a1", "c1", 11),
			{
				type: "message",
				id: "tr1",
				timestamp: iso(12),
				message: {
					role: "toolResult",
					toolCallId: "c1",
					toolName: "read_audio",
					content: [{ type: "audio", data: "AAAA", mimeType: "audio/ogg" }],
					isError: false,
					timestamp: at(12),
				},
			},
			makeCompletionsTurn("a2", "c2", 13),
			toolResult("tr2", 14, "c2", "plain follow-up"),
		];
		const oggWire = convertCompletionsMessages(
			audioOnlyCompletions,
			{ messages: filterProviderReplayMessages(convertToLlm(requestFor(oggBatch), audioOnlyCompletions)) },
			audioOnlyCompletions.compat,
		);
		expect(oggWire.filter(m => m.role === "user")).toHaveLength(1);
		expect([...findOpenLoopAssistantIndices(requestFor(oggBatch), { model: audioOnlyCompletions })]).toEqual([3, 1]);

		// Non-audio Completions model with WAV emits placeholder text inline: loop stays open.
		const nonAudioWav: Entry[] = [
			user("u1", 10, "listen"),
			makeCompletionsTurn("a1", "c1", 11),
			{
				type: "message",
				id: "tr1",
				timestamp: iso(12),
				message: {
					role: "toolResult",
					toolCallId: "c1",
					toolName: "read_audio",
					content: [{ type: "audio", data: "AAAA", mimeType: "audio/wav" }],
					isError: false,
					timestamp: at(12),
				},
			},
		];
		const nonAudioWire = convertCompletionsMessages(
			textOnlyCompletions,
			{ messages: filterProviderReplayMessages(convertToLlm(requestFor(nonAudioWav), textOnlyCompletions)) },
			textOnlyCompletions.compat,
		);
		expect(nonAudioWire.at(-1)?.role).toBe("tool");
		expect([...findOpenLoopAssistantIndices(requestFor(nonAudioWav), { model: textOnlyCompletions })]).toEqual([1]);

		// 2. OpenAI Responses & Codex Responses: audio (when `input` includes `"audio"`) and video (when
		//    `compat.supportsVideoRead: true`) hoist a `{ role: "user" }` input item after the tool batch,
		//    scrubbing pre-change encrypted reasoning on `a1` across a later tool batch `[a2, tr2]`.
		const encryptedItem = (blob: string) => ({
			type: "reasoning",
			id: `rs_${blob}`,
			encrypted_content: blob,
			summary: [{ type: "summary_text", text: "reasoned" }],
		});
		const makeResponsesAssistant = (
			id: string,
			callId: string,
			blob: string,
			sec: number,
			m: Model<"openai-responses" | "openai-codex-responses">,
		) =>
			assistant(
				id,
				sec,
				[
					{ type: "thinking", thinking: "t", thinkingSignature: JSON.stringify(encryptedItem(blob)) },
					text(`call ${callId}`),
					{ type: "toolCall", id: `${callId}|fc_${callId}`, name: "read", arguments: { path: "x" } },
				],
				{
					api: m.api,
					provider: m.provider,
					model: m.id,
					stopReason: "toolUse",
					providerPayload: {
						type: "openaiResponsesHistory",
						provider: m.provider,
						dt: true,
						items: [
							encryptedItem(blob),
							{ type: "message", role: "assistant", content: [{ type: "output_text", text: `call ${callId}`, annotations: [] }] },
							{ type: "function_call", call_id: callId, name: "read", arguments: '{"path":"x"}' },
						],
					},
				},
			);

		const audioResponses = {
			...baseResponses,
			input: ["text", "image", "audio"] as ("text" | "image" | "audio")[],
		} as Model<"openai-responses">;
		const noAudioResponses = {
			...baseResponses,
			input: ["text", "image"] as ("text" | "image")[],
		} as Model<"openai-responses">;
		const videoResponses = {
			...baseResponses,
			compat: { ...baseResponses.compat, supportsVideoRead: true },
		} as Model<"openai-responses">;
		const noVideoResponses = {
			...baseResponses,
			compat: { ...baseResponses.compat, supportsVideoRead: false },
		} as Model<"openai-responses">;

		const respAudioBatch: Entry[] = [
			user("u1", 10, "inspect audio"),
			makeResponsesAssistant("a1", "tc1", "PRECHANGE_AUDIO_BLOB", 11, audioResponses),
			{
				type: "message",
				id: "tr1",
				timestamp: iso(12),
				message: {
					role: "toolResult",
					toolCallId: "tc1|fc_tc1",
					toolName: "read_audio",
					content: [{ type: "audio", data: "AAAA", mimeType: "audio/ogg" }],
					isError: false,
					timestamp: at(12),
				},
			},
			makeResponsesAssistant("a2", "tc2", "LIVE_FOLLOWUP_BLOB", 13, audioResponses),
			{
				type: "message",
				id: "tr2",
				timestamp: iso(14),
				message: {
					role: "toolResult",
					toolCallId: "tc2|fc_tc2",
					toolName: "read",
					content: [{ type: "text", text: "done" }],
					isError: false,
					timestamp: at(14),
				},
			},
		];
		const respAudioWire = buildResponsesInput({
			model: audioResponses,
			context: { messages: filterProviderReplayMessages(convertToLlm(requestFor(respAudioBatch), audioResponses)) },
			strictResponsesPairing: false,
			supportsImageDetailOriginal: false,
		});
		expect(respAudioWire.filter(item => "role" in item && item.role === "user")).toHaveLength(2);
		expect([...findOpenLoopAssistantIndices(requestFor(respAudioBatch), { model: audioResponses })]).toEqual([3]);
		// Pre-change `a1` is scrubbed while post-boundary `a2` keeps its live encrypted reasoning.
		const respAudioCompiled = compileContextView({
			messages: requestFor(respAudioBatch),
			snapshot: buildActiveBranchSnapshot(respAudioBatch),
			state: stateWith({ prefixCommitLeafEntryId: "tr1", prefixGeneration: 1 }),
			model: audioResponses,
		});
		expect(respAudioCompiled.scrubbedAssistants).toBe(1);
		const respAudioOut = JSON.stringify(
			buildResponsesInput({
				model: audioResponses,
				context: { messages: filterProviderReplayMessages(convertToLlm(respAudioCompiled.messages!, audioResponses)) },
				strictResponsesPairing: false,
				supportsImageDetailOriginal: false,
			}),
		);
		expect(respAudioOut).not.toContain("PRECHANGE_AUDIO_BLOB");
		expect(respAudioOut).toContain("LIVE_FOLLOWUP_BLOB");

		// Without audio support on Responses, audio emits inline placeholder text (no hoisted user turn): both a1 and a2 stay open.
		const respNoAudioWire = buildResponsesInput({
			model: noAudioResponses,
			context: { messages: filterProviderReplayMessages(convertToLlm(requestFor(respAudioBatch), noAudioResponses)) },
			strictResponsesPairing: false,
			supportsImageDetailOriginal: false,
		});
		expect(respNoAudioWire.filter(item => "role" in item && item.role === "user")).toHaveLength(1);
		expect([...findOpenLoopAssistantIndices(requestFor(respAudioBatch), { model: noAudioResponses })]).toEqual([3, 1]);

		// Responses video_read capability: supported hoists a user turn; unsupported falls back inline.
		const respVideoBatch: Entry[] = [
			user("u1", 10, "inspect video"),
			makeResponsesAssistant("a1", "tc1", "PRECHANGE_VIDEO_BLOB", 11, videoResponses),
			{
				type: "message",
				id: "tr1",
				timestamp: iso(12),
				message: {
					role: "toolResult",
					toolCallId: "tc1|fc_tc1",
					toolName: "read_video",
					content: [{ type: "video", videoId: "vid-1", sourcePath: "/tmp/clip.mp4", mimeType: "video/mp4" }],
					isError: false,
					timestamp: at(12),
				},
			},
			makeResponsesAssistant("a2", "tc2", "LIVE_VIDEO_FOLLOWUP", 13, videoResponses),
			{
				type: "message",
				id: "tr2",
				timestamp: iso(14),
				message: {
					role: "toolResult",
					toolCallId: "tc2|fc_tc2",
					toolName: "read",
					content: [{ type: "text", text: "done" }],
					isError: false,
					timestamp: at(14),
				},
			},
		];
		const respVideoWire = buildResponsesInput({
			model: videoResponses,
			context: { messages: filterProviderReplayMessages(convertToLlm(requestFor(respVideoBatch), videoResponses)) },
			strictResponsesPairing: false,
			supportsImageDetailOriginal: false,
		});
		expect(respVideoWire.filter(item => "role" in item && item.role === "user")).toHaveLength(2);
		expect([...findOpenLoopAssistantIndices(requestFor(respVideoBatch), { model: videoResponses })]).toEqual([3]);

		const respNoVideoWire = buildResponsesInput({
			model: noVideoResponses,
			context: { messages: filterProviderReplayMessages(convertToLlm(requestFor(respVideoBatch), noVideoResponses)) },
			strictResponsesPairing: false,
			supportsImageDetailOriginal: false,
		});
		expect(respNoVideoWire.filter(item => "role" in item && item.role === "user")).toHaveLength(1);
		expect([...findOpenLoopAssistantIndices(requestFor(respVideoBatch), { model: noVideoResponses })]).toEqual([3, 1]);

		// Codex Responses audio hoisting verified against the real Codex request body builder.
		const audioCodex = {
			...baseCodex,
			input: ["text", "image", "audio"] as ("text" | "image" | "audio")[],
		} as Model<"openai-codex-responses">;
		const codexAudioTrailing: Entry[] = [
			user("u1", 10, "codex audio"),
			makeResponsesAssistant("a1", "tc1", "CODEX_AUDIO_BLOB", 11, audioCodex),
			{
				type: "message",
				id: "tr1",
				timestamp: iso(12),
				message: {
					role: "toolResult",
					toolCallId: "tc1|fc_tc1",
					toolName: "read_audio",
					content: [{ type: "audio", data: "AAAA", mimeType: "audio/wav" }],
					isError: false,
					timestamp: at(12),
				},
			},
		];
		const codexBody = await buildTransformedCodexRequestBody(
			audioCodex,
			{ messages: filterProviderReplayMessages(convertToLlm(requestFor(codexAudioTrailing), audioCodex)) },
			undefined,
		);
		const codexInput = Array.isArray(codexBody.input) ? codexBody.input : [];
		expect(codexInput.filter(item => typeof item === "object" && item !== null && "role" in item && item.role === "user")).toHaveLength(2);
		expect([...findOpenLoopAssistantIndices(requestFor(codexAudioTrailing), { model: audioCodex })]).toEqual([]);
	});

	describe("interrupted-thinking timestamp skew alignment (omp 19.8.14)", () => {
		const interruptedEntry = (
			id: string,
			interruptedAt: number,
			entryTimestampMs: number,
			content: string,
			detailsOverride?: unknown,
		): Entry => ({
			type: "custom_message",
			id,
			timestamp: new Date(entryTimestampMs).toISOString(),
			customType: "interrupted-thinking",
			content,
			display: false,
			attribution: "agent",
			details:
				detailsOverride !== undefined
					? detailsOverride
					: { interruptedAt, provider: "anthropic", model: "claude", blockCount: 1 },
		});

		const liveInterrupted = (
			timestamp: number,
			content: string,
			interruptedAt?: unknown,
		): AgentMessage =>
			({
				role: "custom",
				customType: "interrupted-thinking",
				content,
				display: false,
				attribution: "agent",
				...(interruptedAt !== undefined
					? { details: { interruptedAt, provider: "anthropic", model: "claude", blockCount: 1 } }
					: {}),
				timestamp,
			}) as unknown as AgentMessage;

		test("aligns live interrupted-thinking with 26 ms skew between details.interruptedAt and persisted entry.timestamp, as well as reloaded entry.timestamp", () => {
			const interruptedAt = at(11);
			const persistedAt = interruptedAt + 26;
			const noteText = "<interrupted-thinking>Partial reasoning before user interrupt.</interrupted-thinking>";
			const branch: Entry[] = [
				user("u1", 10, "investigate cache bug"),
				assistant("a1", 11, [{ type: "thinking", thinking: "Partial reasoning before user interrupt." }], {
					stopReason: "aborted",
					errorMessage: "Request was aborted",
				}),
				interruptedEntry("it1", interruptedAt, persistedAt, noteText),
				user("u2", 20, "continue after interrupt"),
				assistant("a2", 21, [text("Continuing now.")]),
				user("u3", 30, "tail turn"),
				assistant("a3", 31, [text("Tail reply.")]),
			];
			const snapshot = buildActiveBranchSnapshot(branch);
			const state = stateWith({
				segments: [segment("L1-001", "u1", "a2")],
				nextSeq: 2,
				commitLeafEntryId: "a3",
			});

			// 1. Live in-process request: omp stamped `timestamp: interruptedAt` on agent.state.messages while
			//    `sessionManager.appendCustomMessageEntry` wrote `entry.timestamp` 26 ms later.
			const liveMessages = requestFor(branch);
			liveMessages[2] = liveInterrupted(interruptedAt, noteText, interruptedAt);
			const liveResult = compileContextView({ messages: liveMessages, snapshot, state });
			expect(liveResult.failOpenReason).toBeUndefined();
			expect(liveResult.changed).toBe(true);
			expect(liveResult.replacedSegmentIds).toEqual(["L1-001"]);
			expect(liveResult.messages?.map(m => m.role)).toEqual(["user", "user", "assistant"]);
			expect(JSON.stringify(liveResult.messages)).not.toContain("Partial reasoning before user interrupt.");

			// 2. Reloaded/resumed request: buildSessionContext stamps `timestamp: Date.parse(entry.timestamp)`
			//    while keeping `details.interruptedAt`.
			const reloadedMessages = requestFor(branch);
			reloadedMessages[2] = liveInterrupted(persistedAt, noteText, interruptedAt);
			const reloadedResult = compileContextView({ messages: reloadedMessages, snapshot, state });
			expect(reloadedResult.failOpenReason).toBeUndefined();
			expect(reloadedResult.changed).toBe(true);
			expect(reloadedResult.replacedSegmentIds).toEqual(["L1-001"]);
		});

		test("disambiguates repeated interrupted-thinking notes (including identical content and touching timestamps) without false matches", () => {
			const noteText = "<interrupted-thinking>Same partial reasoning text.</interrupted-thinking>";
			// Deliberately make note 2's interruptedAt equal note 1's persisted entry.timestamp!
			const t1Interrupted = at(11);
			const t1Persisted = t1Interrupted + 26;
			const t2Interrupted = t1Persisted;
			const t2Persisted = t2Interrupted + 26;
			const branch: Entry[] = [
				user("u1", 10, "first attempt"),
				assistant("a1", 11, [{ type: "thinking", thinking: "Same partial reasoning text." }], {
					stopReason: "aborted",
					errorMessage: "Request was aborted",
				}),
				interruptedEntry("it1", t1Interrupted, t1Persisted, noteText),
				user("u2", 12, "second attempt"),
				assistant("a2", 13, [{ type: "thinking", thinking: "Same partial reasoning text." }], {
					stopReason: "aborted",
					errorMessage: "Request was aborted",
				}),
				interruptedEntry("it2", t2Interrupted, t2Persisted, noteText),
				user("u3", 20, "continue after both interrupts"),
				assistant("a3", 21, [text("Recovered reply.")]),
				user("u4", 30, "tail turn"),
				assistant("a4", 31, [text("Tail reply.")]),
			];
			const snapshot = buildActiveBranchSnapshot(branch);
			const state = stateWith({
				segments: [segment("L1-001", "u1", "a3")],
				nextSeq: 2,
				commitLeafEntryId: "a4",
			});

			// Both live skewed notes present -> clean monotonic alignment.
			const bothLive = requestFor(branch);
			bothLive[2] = liveInterrupted(t1Interrupted, noteText, t1Interrupted);
			bothLive[5] = liveInterrupted(t2Interrupted, noteText, t2Interrupted);
			const bothResult = compileContextView({ messages: bothLive, snapshot, state });
			expect(bothResult.failOpenReason).toBeUndefined();
			expect(bothResult.changed).toBe(true);
			expect(bothResult.replacedSegmentIds).toEqual(["L1-001"]);
			expect(bothResult.messages?.map(m => m.role)).toEqual(["user", "user", "assistant"]);

			// Delete note 1 upstream while note 2's live timestamp happens to equal note 1's entry.timestamp:
			// record `it1` MUST NOT falsely match live message `it2` because `details.interruptedAt` differs.
			const missingFirst = [...bothLive];
			missingFirst.splice(2, 1);
			const missingFirstResult = compileContextView({ messages: missingFirst, snapshot, state });
			expect(missingFirstResult.messages).toBeUndefined();
			expect(missingFirstResult.failOpenReason).toContain("entry it1 (custom)");
		});

		test("fails open when interrupted-thinking is missing, rewritten, has wrong customType, or carries non-finite interruptedAt; other customTypes stay exact", () => {
			const interruptedAt = at(11);
			const persistedAt = interruptedAt + 26;
			const noteText = "<interrupted-thinking>Original thinking body.</interrupted-thinking>";
			const branch: Entry[] = [
				user("u1", 10, "prompt"),
				assistant("a1", 11, [{ type: "thinking", thinking: "Original thinking body." }], {
					stopReason: "aborted",
					errorMessage: "Request was aborted",
				}),
				interruptedEntry("it1", interruptedAt, persistedAt, noteText),
				user("u2", 20, "resume"),
				assistant("a2", 21, [text("resumed")]),
				user("u3", 30, "tail"),
				assistant("a3", 31, [text("done")]),
			];
			const snapshot = buildActiveBranchSnapshot(branch);
			const state = stateWith({
				segments: [segment("L1-001", "u1", "a2")],
				nextSeq: 2,
				commitLeafEntryId: "a3",
			});

			// Missing entry fails open.
			const missing = requestFor(branch);
			missing.splice(2, 1);
			expect(compileContextView({ messages: missing, snapshot, state }).failOpenReason).toContain("entry it1 (custom)");

			// Rewritten content fails open even when interruptedAt matches.
			const rewritten = requestFor(branch);
			rewritten[2] = liveInterrupted(interruptedAt, "<interrupted-thinking>Tampered.</interrupted-thinking>", interruptedAt);
			expect(compileContextView({ messages: rewritten, snapshot, state }).failOpenReason).toContain("entry it1 (custom)");

			// Wrong customType fails open.
			const wrongType = requestFor(branch);
			wrongType[2] = { ...liveInterrupted(interruptedAt, noteText, interruptedAt), customType: "other-note" } as unknown as AgentMessage;
			expect(compileContextView({ messages: wrongType, snapshot, state }).failOpenReason).toContain("entry it1 (custom)");

			// Non-finite details.interruptedAt does not enable skewed timestamp matching.
			const badDetailsBranch = branch.map(entry =>
				entry.id === "it1" ? interruptedEntry("it1", interruptedAt, persistedAt, noteText, { interruptedAt: Number.NaN }) : entry,
			);
			const badSnapshot = buildActiveBranchSnapshot(badDetailsBranch);
			const skewedForBad = requestFor(badDetailsBranch);
			skewedForBad[2] = liveInterrupted(interruptedAt, noteText, interruptedAt);
			expect(compileContextView({ messages: skewedForBad, snapshot: badSnapshot, state }).failOpenReason).toContain("entry it1 (custom)");

			// Unrelated customType carrying details.interruptedAt stays strictly exact on entry.timestamp.
			const otherCustomBranch: Entry[] = [
				user("u1", 10, "prompt"),
				{
					type: "custom_message",
					id: "c1",
					timestamp: new Date(persistedAt).toISOString(),
					customType: "unrelated-custom",
					content: "payload",
					display: true,
					details: { interruptedAt },
				},
				assistant("a1", 12, [text("ack")]),
				user("u2", 20, "tail"),
				assistant("a2", 21, [text("done")]),
			];
			const otherSnapshot = buildActiveBranchSnapshot(otherCustomBranch);
			const otherState = stateWith({
				segments: [segment("L1-001", "u1", "a1")],
				nextSeq: 2,
				commitLeafEntryId: "a2",
			});
			const otherMessages = requestFor(otherCustomBranch);
			otherMessages[1] = {
				role: "custom",
				customType: "unrelated-custom",
				content: "payload",
				display: true,
				details: { interruptedAt },
				timestamp: interruptedAt,
			} as unknown as AgentMessage;
			expect(compileContextView({ messages: otherMessages, snapshot: otherSnapshot, state: otherState }).failOpenReason).toContain(
				"entry c1 (custom)",
			);
		});
	});
});
