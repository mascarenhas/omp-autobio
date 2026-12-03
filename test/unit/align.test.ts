import { describe, expect, test } from "bun:test";
import type { AgentMessage } from "@oh-my-pi/pi-agent-core";
import type { Model } from "@oh-my-pi/pi-ai";
import { buildResponsesInput } from "@oh-my-pi/pi-ai/providers/openai-shared";
import { isPerCallContextMessage } from "@oh-my-pi/pi-ai/utils/block-symbols";
import { getBundledModels } from "@oh-my-pi/pi-catalog/models";
import { compileContextView, estimateMemorySegmentTokens, renderMemorySegmentText } from "../../src/align.ts";
import { type BranchEntryLike, buildActiveBranchSnapshot, createEmptyAutobioState } from "../../src/branch.ts";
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

	test("a custom prompt the user wrote closes the previous turn; agent-sent custom messages do not", () => {
		const branch = [...conversation(), assistant("a4b", 43, [signedThinking("t4b"), text("fourth answer")])];
		const state = stateWith({ prefixCommitLeafEntryId: "a4b", prefixGeneration: 1 });
		const snapshot = buildActiveBranchSnapshot(branch);
		const custom = (customType: string, attribution: string) =>
			({ role: "custom", customType, content: "/skill:review", display: true, attribution, timestamp: at(50) }) as AgentMessage;

		for (const prompt of [custom("skill-prompt", "user"), custom("collab-prompt", "user")]) {
			const result = compileContextView({ messages: [...requestFor(branch), prompt], snapshot, state });
			expect(result.scrubbedAssistants).toBe(6);
			expect(blockTypes(result.messages![11])).toEqual(["text"]);
		}
		// An agent-attributed skill load or a reminder is part of the running turn (a4, a4b follow u4).
		for (const note of [custom("skill-prompt", "agent"), custom("advisor-note", "user")]) {
			const result = compileContextView({ messages: [...requestFor(branch), note], snapshot, state });
			expect(result.scrubbedAssistants).toBe(4);
			expect(blockTypes(result.messages![11])).toEqual(["thinking", "text"]);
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
	/** The `input[]` the host's real Responses encoder builds, warm native replay on, as JSON. */
	const encode = (messages: AgentMessage[]) =>
		JSON.stringify(
			buildResponsesInput({
				model: responsesModel,
				context: { messages, systemPrompt: [] } as never,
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
});
