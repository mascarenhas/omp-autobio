import { describe, expect, test } from "bun:test";
import type { Model } from "@oh-my-pi/pi-ai";
import {
	type BranchEntryLike,
	buildActiveBranchSnapshot,
	computeNonFoldableTokens,
	countTokensExact,
	createEmptyAutobioState,
	estimateMessageTokens,
	estimateTokensFromText,
	estimateTokensFromUnknown,
	findSegmentForEntry,
	isValidAutobioState,
	measureCompiledContext,
	partitionBranchForFold,
} from "../../src/branch.ts";
import { computeEffectiveBudgets, DEFAULT_PROFILE_CONFIG } from "../../src/config.ts";
import { compileContextView } from "../../src/align.ts";
import { AUTOBIO_PIN_CUSTOM_TYPE, CONFIG_ENTRY_TYPE, STATE_ENTRY_TYPE } from "../../src/env.ts";
import { renderTurnAsQuotedTranscript } from "../../src/prompts.ts";
import { readBranchPage, searchBranchRecords } from "../../src/retrieval.ts";
import type { AutobioStateV1, EffectiveBudgets, FoldSegment } from "../../src/types.ts";

const T0 = Date.UTC(2026, 11, 1, 12, 0, 0);
const at = (second: number) => T0 + second * 1000;
const iso = (second: number) => new Date(at(second)).toISOString();

type Entry = BranchEntryLike & Record<string, unknown>;

function user(id: string, second: number, text: string): Entry {
	return { type: "message", id, timestamp: iso(second), message: { role: "user", content: text, timestamp: at(second) } };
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

function toolResult(id: string, second: number, toolCallId: string, text: string): Entry {
	return {
		type: "message",
		id,
		timestamp: iso(second),
		message: {
			role: "toolResult",
			toolCallId,
			toolName: "bash",
			content: [{ type: "text", text }],
			isError: false,
			timestamp: at(second),
		},
	};
}

function customMessage(id: string, second: number, customType: string, content: string, extra = {}): Entry {
	return { type: "custom_message", id, timestamp: iso(second), customType, content, display: true, ...extra };
}

function custom(id: string, second: number, customType: string, data: unknown): Entry {
	return { type: "custom", id, timestamp: iso(second), customType, data };
}

const text = (value: string) => ({ type: "text", text: value });
const call = (id: string, name: string, args: Record<string, unknown> = {}) => ({
	type: "toolCall",
	id,
	name,
	arguments: args,
});

function segment(id: string, startEntryId: string, endEntryId: string, summaryTokens = 100): FoldSegment {
	return {
		id,
		level: 1,
		startEntryId,
		endEntryId,
		startTurn: 1,
		endTurn: 1,
		startTimestamp: at(0),
		endTimestamp: at(1),
		rawTokens: 1_000,
		summaryTokens,
		toolsUsed: [],
		authoredByModel: "anthropic/claude",
		summary: "I remember.",
		createdAt: at(100),
	};
}

function stateWith(patch: Partial<AutobioStateV1>): AutobioStateV1 {
	return { ...createEmptyAutobioState(), ...patch };
}

function budgets(patch: Partial<EffectiveBudgets>): EffectiveBudgets {
	return { ...computeEffectiveBudgets({ ...DEFAULT_PROFILE_CONFIG }, 1_000_000, 0), ...patch };
}

/** Four plain turns: u1 a1 | u2 a2 | u3 a3 | u4 a4. */
function fourTurns(): Entry[] {
	return [1, 2, 3, 4].flatMap(n => [
		user(`u${n}`, n * 10, `question ${n} ${"x".repeat(400)}`),
		assistant(`a${n}`, n * 10 + 1, [text(`answer ${n} ${"y".repeat(400)}`)]),
	]);
}

describe("token estimation", () => {
	test("exact counts use the model's own tokenizer and expose what chars/4 hides", () => {
		const dense = "…—“”‘’¿¡§¶†‡•".repeat(64);
		const exact = countTokensExact(dense);
		expect(exact).toBeGreaterThan(estimateTokensFromText(dense) * 2);
		expect(countTokensExact("")).toBe(0);

		const prose = "The quick brown fox jumps over the lazy dog. ".repeat(40);
		expect(countTokensExact(prose)).toBeGreaterThan(prose.length / 8);
		expect(countTokensExact(prose)).toBeLessThan(prose.length / 3);

		const claude = { id: "claude", provider: "anthropic", api: "anthropic-messages", tokenizer: "claude-v5" };
		expect(countTokensExact(dense, claude as never)).not.toBe(exact);
		expect(countTokensExact(dense, claude as never)).toBe(countTokensExact(dense, { ...claude, id: "other" } as never));
	});

	test("scales with text length and tolerates arbitrary values", () => {
		expect(estimateTokensFromText("")).toBe(0);
		expect(estimateTokensFromText("x".repeat(400))).toBe(100);
		expect(estimateTokensFromUnknown(undefined)).toBe(0);
		expect(estimateTokensFromUnknown({ a: "x".repeat(40) })).toBeGreaterThan(10);
		const cyclic: Record<string, unknown> = {};
		cyclic.self = cyclic;
		expect(estimateTokensFromUnknown(cyclic)).toBe(0);
	});

	test("counts what the model reads, not image bytes or signatures", () => {
		const small = estimateMessageTokens({ role: "user", content: [{ type: "image", data: "A".repeat(10) }] });
		const huge = estimateMessageTokens({ role: "user", content: [{ type: "image", data: "A".repeat(4_000_000) }] });
		expect(huge).toBe(small);

		const signed = estimateMessageTokens({
			role: "assistant",
			content: [{ type: "thinking", thinking: "hm", thinkingSignature: "s".repeat(8_000) }, text("ok")],
		});
		expect(signed).toBeLessThan(20);

		const withCall = estimateMessageTokens({ role: "assistant", content: [call("c1", "bash", { cmd: "y".repeat(800) })] });
		expect(withCall).toBeGreaterThan(200);
	});
});

describe("active boundary", () => {
	test("fences everything at the newest /clear, including earlier autobio state and config", () => {
		const branch: Entry[] = [
			user("u0", 1, "before"),
			assistant("a0", 2, [text("before")]),
			custom("cfg0", 3, CONFIG_ENTRY_TYPE, { version: 1, enabled: true }),
			custom("st0", 4, STATE_ENTRY_TYPE, stateWith({ segments: [segment("L1-001", "u0", "a0")], nextSeq: 2 })),
			{ type: "reset_boundary", id: "r1", timestamp: iso(5) },
			user("u1", 6, "between"),
			{ type: "reset_boundary", id: "r2", timestamp: iso(7) },
			user("u2", 8, "after"),
			assistant("a2", 9, [text("after")]),
		];
		const snapshot = buildActiveBranchSnapshot(branch);

		expect(snapshot.activeStartIndex).toBe(7);
		expect(snapshot.boundaryReason).toBe("reset_boundary");
		expect(snapshot.boundaryEntryId).toBe("r2");
		expect(snapshot.records.map(record => record.entryId)).toEqual(["u2", "a2"]);
		expect(snapshot.entryIndexById.has("u0")).toBe(false);
		expect(snapshot.state).toEqual(createEmptyAutobioState());
		expect(snapshot.sessionConfigEntry).toBeUndefined();
		expect(snapshot.leafEntryId).toBe("a2");
	});

	test("starts at the retained region of a native compaction that follows the last /clear", () => {
		const compaction = { type: "compaction", id: "c1", timestamp: iso(40), summary: "s", firstKeptEntryId: "u2", tokensBefore: 9 };
		const branch: Entry[] = [
			{ type: "reset_boundary", id: "r1", timestamp: iso(0) },
			custom("cfg", 1, CONFIG_ENTRY_TYPE, { version: 1, enabled: true }),
			...fourTurns().slice(0, 4),
			compaction,
			user("u3", 50, "post"),
		];
		const snapshot = buildActiveBranchSnapshot(branch);

		expect(snapshot.boundaryReason).toBe("native_compaction");
		expect(snapshot.boundaryEntryId).toBe("c1");
		expect(snapshot.records.map(record => record.entryId)).toEqual(["u2", "a2", "u3"]);
		// Enabling autobio before a native compaction still counts; only /clear forgets it.
		expect(snapshot.sessionConfigEntry).toEqual({ version: 1, enabled: true });
	});

	test("a remote compaction that replays provider history, or one whose kept entry is gone, starts after it", () => {
		const turns = fourTurns().slice(0, 4);
		const remote = {
			type: "compaction",
			id: "c1",
			timestamp: iso(40),
			summary: "s",
			firstKeptEntryId: "u2",
			tokensBefore: 9,
			preserveData: { openaiRemoteCompaction: { provider: "openai", replacementHistory: [] } },
		};
		const afterRemote = buildActiveBranchSnapshot([...turns, remote, user("u3", 50, "post")]);
		expect(afterRemote.records.map(record => record.entryId)).toEqual(["u3"]);

		const dangling = { type: "compaction", id: "c2", timestamp: iso(40), summary: "s", firstKeptEntryId: "nope", tokensBefore: 9 };
		const afterDangling = buildActiveBranchSnapshot([...turns, dangling, user("u3", 50, "post")]);
		expect(afterDangling.records.map(record => record.entryId)).toEqual(["u3"]);
		expect(afterDangling.activeStartIndex).toBe(5);
	});

	test("a /clear after a compaction wins over it", () => {
		const branch: Entry[] = [
			...fourTurns().slice(0, 2),
			{ type: "compaction", id: "c1", timestamp: iso(20), summary: "s", firstKeptEntryId: "u1", tokensBefore: 9 },
			{ type: "reset_boundary", id: "r1", timestamp: iso(21) },
			user("u9", 30, "fresh"),
		];
		const snapshot = buildActiveBranchSnapshot(branch);
		expect(snapshot.boundaryReason).toBe("reset_boundary");
		expect(snapshot.records.map(record => record.entryId)).toEqual(["u9"]);
	});

	test("an empty branch yields an empty snapshot", () => {
		const snapshot = buildActiveBranchSnapshot([]);
		expect(snapshot.records).toEqual([]);
		expect(snapshot.turns).toEqual([]);
		expect(snapshot.leafEntryId).toBeNull();
		expect(snapshot.boundaryReason).toBeUndefined();
	});
});

describe("records", () => {
	test("skip what the model never sees and keep everything else in branch order", () => {
		const branch: Entry[] = [
			user("u1", 1, "hello"),
			customMessage("x1", 2, "bang-bash", "secret output", { excludeFromContext: true }),
			customMessage("x2", 3, "plan-mode-context", "hidden plan"),
			assistant("e1", 4, [], { stopReason: "error", errorMessage: "overloaded" }),
			assistant("e2", 5, [text("   ")], { stopReason: "aborted" }),
			assistant("e3", 6, [text("partial")], { stopReason: "error", retryRecovery: { kind: "retry" } }),
			assistant("a1", 7, [text("partial but real")], { stopReason: "aborted" }),
			customMessage("x3", 8, "wiki-note", "visible note"),
			{ type: "model_change", id: "m1", timestamp: iso(9), model: "anthropic/claude" },
			{ type: "branch_summary", id: "b1", timestamp: iso(10), fromId: "zz", summary: "explored a dead end" },
			{ type: "branch_summary", id: "b2", timestamp: iso(11), fromId: "zz", summary: "rewound" },
			customMessage("x4", 12, "rewind-report", "rewound"),
			{ type: "message", id: "h1", timestamp: iso(13), message: { role: "custom", customType: "t", content: "x", excludeFromContext: true, timestamp: at(13) } },
		];
		const snapshot = buildActiveBranchSnapshot(branch);

		expect(snapshot.records.map(record => [record.entryId, record.entryType, record.role])).toEqual([
			["u1", "message", "user"],
			["a1", "message", "assistant"],
			["x3", "custom_message", "custom"],
			["b1", "branch_summary", "branchSummary"],
			["x4", "custom_message", "custom"],
		]);
		expect(snapshot.records.map(record => record.plainText).join("|")).not.toContain("secret output");
		// Non-message entries are still addressable, e.g. as a generation-boundary leaf.
		expect(snapshot.entryIndexById.get("m1")).toBe(8);
		expect(snapshot.entryIndexById.get("x1")).toBe(1);
		expect(snapshot.leafEntryId).toBe("h1");
	});

	test("carry searchable text for prose, tool calls with arguments and tool results, and timestamps for alignment", () => {
		const snapshot = buildActiveBranchSnapshot([
			user("u1", 1, "run the tests"),
			assistant("a1", 2, [
				{ type: "thinking", thinking: "private reasoning", thinkingSignature: "sig" },
				text("Running them."),
				call("c1", "bash", { command: "bun test --bail" }),
			]),
			toolResult("t1", 3, "c1", "3 pass, 0 fail"),
			customMessage("x1", 4, "note", "remember the flaky one"),
		]);
		const [u1, a1, t1, x1] = snapshot.records;

		expect(u1!.plainText).toBe("run the tests");
		expect(a1!.plainText).toBe('Running them.\n[tool_call bash] {"command":"bun test --bail"}');
		expect(a1!.toolsUsed).toEqual(["bash"]);
		expect(t1!.plainText).toBe("3 pass, 0 fail");
		expect(x1!.plainText).toBe("remember the flaky one");
		expect(x1!.customType).toBe("note");
		expect(snapshot.records.map(record => record.timestamp)).toEqual([at(1), at(2), at(3), at(4)]);
		expect(snapshot.records.map(record => record.branchIndex)).toEqual([0, 1, 2, 3]);
		expect(a1!.estimatedTokens).toBeGreaterThan(0);
	});
});

describe("turn units", () => {
	test("bundle each prompt with its whole tool loop and never split a tool call from its result", () => {
		const snapshot = buildActiveBranchSnapshot([
			customMessage("pin", 0, "wiki-memory-pin", "pinned context"),
			user("u1", 1, "first"),
			assistant("a1", 2, [call("c1", "read"), call("c2", "grep")]),
			toolResult("t1", 3, "c1", "file"),
			customMessage("mid", 4, "advisor-note", "arrived between parallel results"),
			toolResult("t2", 5, "c2", "matches"),
			assistant("a2", 6, [text("done")]),
			user("u2", 7, "second"),
			user("u2b", 8, "and another thing"),
			assistant("a3", 9, [call("c3", "bash")]),
			toolResult("t3", 10, "c3", "ok"),
			user("u3", 11, "steer"),
		]);

		expect(snapshot.turns.map(turn => turn.entryIds)).toEqual([
			["pin", "u1", "a1", "t1", "mid", "t2", "a2"],
			["u2", "u2b", "a3", "t3"],
			["u3"],
		]);
		expect(snapshot.turns.map(turn => turn.turn)).toEqual([1, 2, 3]);
		const first = snapshot.turns[0]!;
		expect(first.startEntryId).toBe("pin");
		expect(first.endEntryId).toBe("a2");
		expect(first.startTimestamp).toBe(at(0));
		expect(first.endTimestamp).toBe(at(6));
		expect(first.toolsUsed).toEqual(["read", "grep"]);
		expect(first.estimatedTokens).toBe(first.entries.reduce((sum, record) => sum + record.estimatedTokens, 0));
		expect(snapshot.turnByEntryId.get("t2")).toBe(1);
		expect(snapshot.turnByEntryId.get("u3")).toBe(3);
	});

	test("a tool call whose result is not on the branch does not hold the turn open forever", () => {
		const snapshot = buildActiveBranchSnapshot([
			user("u1", 1, "first"),
			assistant("a1", 2, [text("trying"), call("lost", "bash")]),
			user("u2", 3, "never mind"),
			assistant("a2", 4, [text("ok")]),
			user("u3", 5, "next"),
		]);
		expect(snapshot.turns.map(turn => turn.entryIds)).toEqual([["u1", "a1"], ["u2", "a2"], ["u3"]]);
	});
});

describe("state and config recovery", () => {
	const turns = fourTurns();

	test("recovers the newest state whose segments are all on the branch", () => {
		const older = stateWith({ segments: [segment("L1-001", "u1", "a1")], nextSeq: 2, commitLeafEntryId: "a2" });
		const newer = stateWith({
			segments: [segment("L1-001", "u1", "a1"), segment("L1-002", "u2", "a2")],
			nextSeq: 3,
			commitLeafEntryId: "a3",
		});
		const branch = [...turns.slice(0, 4), custom("s1", 25, STATE_ENTRY_TYPE, older), ...turns.slice(4, 6), custom("s2", 35, STATE_ENTRY_TYPE, newer), ...turns.slice(6)];
		expect(buildActiveBranchSnapshot(branch).state).toEqual(newer);
	});

	test("a rewind recovers the newest earlier state that is still valid, or starts empty", () => {
		const older = stateWith({ segments: [segment("L1-001", "u1", "a1")], nextSeq: 2 });
		// After rewinding to a2 and continuing, the fold of turn 3 lives on the abandoned branch.
		const rewound = [...turns.slice(0, 4), custom("s1", 25, STATE_ENTRY_TYPE, older), user("u9", 60, "new direction")];
		expect(buildActiveBranchSnapshot(rewound).state).toEqual(older);

		// A state naming entries this branch never had is unusable here.
		const foreign = stateWith({ segments: [segment("L1-001", "u1", "a1"), segment("L1-002", "u7", "a7")], nextSeq: 3 });
		const withForeign = [...turns.slice(0, 4), custom("s1", 25, STATE_ENTRY_TYPE, older), custom("s2", 26, STATE_ENTRY_TYPE, foreign)];
		expect(buildActiveBranchSnapshot(withForeign).state).toEqual(older);

		const onlyForeign = [...turns.slice(0, 2), custom("s2", 26, STATE_ENTRY_TYPE, foreign)];
		expect(buildActiveBranchSnapshot(onlyForeign).state).toEqual(createEmptyAutobioState());
	});

	test("an explicit empty state supersedes earlier folds", () => {
		const older = stateWith({ segments: [segment("L1-001", "u1", "a1")], nextSeq: 2 });
		const branch = [...turns, custom("s1", 50, STATE_ENTRY_TYPE, older), custom("s2", 51, STATE_ENTRY_TYPE, createEmptyAutobioState())];
		expect(buildActiveBranchSnapshot(branch).state.segments).toEqual([]);
	});

	test("rejects states with overlapping, reversed or Head-overlapping segments", () => {
		const { entryIndexById } = buildActiveBranchSnapshot(turns);
		const valid = stateWith({ headEndEntryId: "a1", segments: [segment("L1-001", "u2", "a2"), segment("L1-002", "u3", "a3")] });
		expect(isValidAutobioState(valid, entryIndexById)).toBe(true);
		expect(isValidAutobioState(createEmptyAutobioState(), entryIndexById)).toBe(true);

		const invalid: unknown[] = [
			stateWith({ segments: [segment("L1-001", "u1", "a2"), segment("L1-002", "u2", "a3")] }),
			stateWith({ segments: [segment("L1-001", "a2", "u2")] }),
			stateWith({ segments: [segment("L1-002", "u3", "a3"), segment("L1-001", "u1", "a1")] }),
			stateWith({ headEndEntryId: "a2", segments: [segment("L1-001", "u2", "a2")] }),
			stateWith({ headEndEntryId: "gone" }),
			{ ...createEmptyAutobioState(), version: 2 },
			{ version: 1 },
			null,
			"state",
		];
		for (const state of invalid) expect(isValidAutobioState(state, entryIndexById)).toBe(false);
	});

	test("a snapshot missing any field a consumer reads is skipped in favour of the previous valid one", () => {
		const good = stateWith({ segments: [segment("L1-001", "u1", "a1")], nextSeq: 2 });
		const { toolsUsed: _dropped, ...withoutTools } = segment("L1-002", "u2", "a2");
		const { entryIndexById } = buildActiveBranchSnapshot(turns);
		const malformed: unknown[] = [
			{ ...good, segments: [good.segments[0], withoutTools] },
			{ ...good, segments: [{ ...good.segments[0], toolsUsed: ["bash", 7] }] },
			{ ...good, segments: [{ ...good.segments[0], endTimestamp: "yesterday" }] },
			{ ...good, segments: [{ ...good.segments[0], childIds: "L1-000" }] },
			{ ...good, stats: { ...good.stats, foldCount: undefined } },
			{ ...good, commitLeafEntryId: 12 },
			{ ...good, prefixCommitLeafEntryId: {} },
			{ ...good, lastRolloverNote: { text: "note" } },
			{ ...good, nextSeq: Number.NaN },
		];
		for (const state of malformed) {
			expect(isValidAutobioState(state, entryIndexById)).toBe(false);
			const branch = [...turns, custom("s1", 50, STATE_ENTRY_TYPE, good), custom("s2", 51, STATE_ENTRY_TYPE, state)];
			expect(buildActiveBranchSnapshot(branch).state).toEqual(good);
		}
	});

	test("a boundary that would cut a turn unit in two invalidates the state", () => {
		const loop: Entry[] = [
			user("u1", 1, "first"),
			assistant("a1", 2, [call("c1", "bash")]),
			toolResult("t1", 3, "c1", "ok"),
			assistant("a1b", 4, [text("done")]),
			user("u2", 5, "second"),
			assistant("a2", 6, [text("answer")]),
			user("u3", 7, "third"),
		];
		const snapshot = buildActiveBranchSnapshot(loop);
		const whole = stateWith({ segments: [segment("L1-001", "u1", "a1b")], nextSeq: 2 });
		const cutsAfterCall = stateWith({ segments: [segment("L1-001", "u1", "a1")], nextSeq: 2 });
		const startsAtResult = stateWith({ segments: [segment("L1-001", "t1", "a2")], nextSeq: 2 });
		const headCutsLoop = stateWith({ headEndEntryId: "t1", segments: [segment("L1-001", "u2", "a2")], nextSeq: 2 });

		expect(isValidAutobioState(whole, snapshot.entryIndexById, snapshot.turns)).toBe(true);
		for (const state of [cutsAfterCall, startsAtResult, headCutsLoop]) {
			expect(isValidAutobioState(state, snapshot.entryIndexById, snapshot.turns)).toBe(false);
			const branch = [...loop, custom("s1", 50, STATE_ENTRY_TYPE, whole), custom("s2", 51, STATE_ENTRY_TYPE, state)];
			expect(buildActiveBranchSnapshot(branch).state).toEqual(whole);
		}
	});

	test("recovers the newest well-formed session config entry", () => {
		const branch = [
			custom("c1", 1, CONFIG_ENTRY_TYPE, { version: 1, enabled: true, agentProfile: { name: "vega", path: "/a/vega.md" } }),
			...turns,
			custom("c2", 90, CONFIG_ENTRY_TYPE, { version: 1, enabled: true, agentProfile: null, overrides: { tailTokens: 5 } }),
			custom("c3", 91, CONFIG_ENTRY_TYPE, { version: 1, agentProfile: "vega" }),
			custom("c4", 92, CONFIG_ENTRY_TYPE, { enabled: false }),
		];
		expect(buildActiveBranchSnapshot(branch).sessionConfigEntry).toEqual({
			version: 1,
			enabled: true,
			agentProfile: null,
			overrides: { tailTokens: 5 },
		});
	});
});

describe("partitionBranchForFold", () => {
	const snapshot = buildActiveBranchSnapshot(fourTurns());
	const turnTokens = snapshot.turns[0]!.estimatedTokens;

	test("locks no Head when the Head conversation target is 0, and keeps the newest turns as Tail", () => {
		const plan = partitionBranchForFold(snapshot, budgets({ headConvTargetTokens: 0, tailTargetTokens: turnTokens * 2 }));
		expect(plan.headEndEntryId).toBeNull();
		expect(plan.headTurns).toEqual([]);
		expect(plan.unfoldedMiddleTurns.map(turn => turn.turn)).toEqual([1, 2]);
		expect(plan.tailTurns.map(turn => turn.turn)).toEqual([3, 4]);
		expect(plan.tailTokens).toBe(turnTokens * 2);
		expect(plan.unfoldedMiddleTokens).toBe(turnTokens * 2);
		expect(plan.totalMessageTokens).toBe(turnTokens * 4);
	});

	test("always keeps the newest turn verbatim, even over the Tail target", () => {
		const plan = partitionBranchForFold(snapshot, budgets({ tailTargetTokens: 0 }));
		expect(plan.tailTurns.map(turn => turn.turn)).toEqual([4]);
		expect(plan.unfoldedMiddleTurns.map(turn => turn.turn)).toEqual([1, 2, 3]);
	});

	test("before the first fold, proposes the longest Head prefix that fits and stops short of the Tail", () => {
		const fits = partitionBranchForFold(
			snapshot,
			budgets({ headConvTargetTokens: turnTokens + 1, tailTargetTokens: turnTokens }),
		);
		expect(fits.headEndEntryId).toBe("a1");
		expect(fits.headTurns.map(turn => turn.turn)).toEqual([1]);
		expect(fits.unfoldedMiddleTurns.map(turn => turn.turn)).toEqual([2, 3]);
		expect(fits.headTokens).toBe(turnTokens);

		const greedy = partitionBranchForFold(
			snapshot,
			budgets({ headConvTargetTokens: turnTokens * 10, tailTargetTokens: turnTokens * 3 }),
		);
		expect(greedy.headTurns.map(turn => turn.turn)).toEqual([1]);
		expect(greedy.tailTurns.map(turn => turn.turn)).toEqual([2, 3, 4]);
		expect(greedy.unfoldedMiddleTurns).toEqual([]);
	});

	test("continues after existing segments and a locked Head, whatever the current Head target", () => {
		const state = stateWith({
			headEndEntryId: "a1",
			segments: [segment("L1-001", "u2", "a2", 77)],
			nextSeq: 2,
		});
		const plan = partitionBranchForFold(snapshot, budgets({ headConvTargetTokens: 0, tailTargetTokens: 0 }), state);
		expect(plan.headEndEntryId).toBe("a1");
		expect(plan.headTurns.map(turn => turn.turn)).toEqual([1]);
		expect(plan.existingSegments).toBe(state.segments);
		expect(plan.middleSegmentTokens).toBe(77);
		expect(plan.unfoldedMiddleTurns.map(turn => turn.turn)).toEqual([3]);
		expect(plan.tailTurns.map(turn => turn.turn)).toEqual([4]);
		expect(plan.totalMessageTokens).toBe(turnTokens * 3 + 77);
	});

	test("never proposes a new Head once the first fold has happened without one", () => {
		const state = stateWith({ segments: [segment("L1-001", "u1", "a1")], nextSeq: 2 });
		const plan = partitionBranchForFold(snapshot, budgets({ headConvTargetTokens: turnTokens * 10, tailTargetTokens: 0 }), state);
		expect(plan.headEndEntryId).toBeNull();
		expect(plan.headTurns).toEqual([]);
		expect(plan.unfoldedMiddleTurns.map(turn => turn.turn)).toEqual([2, 3]);
	});

	test("the Tail never reaches back into folded turns", () => {
		const state = stateWith({ segments: [segment("L1-001", "u1", "a3")], nextSeq: 2 });
		const plan = partitionBranchForFold(snapshot, budgets({ tailTargetTokens: turnTokens * 100 }), state);
		expect(plan.tailTurns.map(turn => turn.turn)).toEqual([4]);
		expect(plan.unfoldedMiddleTurns).toEqual([]);
	});
});

test("findSegmentForEntry maps an entry to the segment that folded it", () => {
	const { entryIndexById } = buildActiveBranchSnapshot(fourTurns());
	const segments = [segment("L1-001", "u1", "a2"), segment("L1-002", "u3", "a3")];
	expect(findSegmentForEntry(segments, "a1", entryIndexById)?.id).toBe("L1-001");
	expect(findSegmentForEntry(segments, "u3", entryIndexById)?.id).toBe("L1-002");
	expect(findSegmentForEntry(segments, "u4", entryIndexById)).toBeUndefined();
	expect(findSegmentForEntry(segments, "unknown", entryIndexById)).toBeUndefined();
});

describe("measureCompiledContext (provider-anchored + tokenizer accounting)", () => {
	const claudeModel = {
		id: "claude-opus-5-5",
		name: "claude-opus-5-5",
		provider: "anthropic",
		api: "anthropic-messages",
		tokenizer: "claude-v5",
		contextWindow: 1_000_000,
		maxTokens: 16_000,
	} as unknown as Model;
	const otherModel = {
		id: "gpt-6.2-astra",
		name: "gpt-6.2-astra",
		provider: "openai-codex",
		api: "openai-codex-responses",
		tokenizer: "o200k",
		contextWindow: 400_000,
		maxTokens: 16_000,
	} as unknown as Model;
	const fixed = { total: 20_000, systemPromptTokens: 18_000, toolSchemaTokens: 2_000 };

	function usage(input: number, output: number, cacheRead = 0, cacheWrite = 0, extra: Record<string, unknown> = {}) {
		return {
			input,
			output,
			cacheRead,
			cacheWrite,
			totalTokens: input + output + cacheRead + cacheWrite,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			...extra,
		};
	}

	test("anchors to post-rewrite provider prompt tokens and adds the anchor assistant plus trailing messages", () => {
		const branch: Entry[] = [
			user("u1", 10, "first question"),
			assistant("a1", 11, [text("first answer")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(10_000, 300, 400_000, 100_000),
			}),
			user("u2", 12, "second question ".repeat(50)),
		];
		const snapshot = buildActiveBranchSnapshot(branch, claudeModel);
		const plan = partitionBranchForFold(snapshot, budgets({ fixedOverheadTokens: fixed.total }));
		const measured = measureCompiledContext(snapshot, plan, fixed, claudeModel);

		const a1Tok = snapshot.records[1]!.estimatedTokens;
		const u2Tok = snapshot.records[2]!.estimatedTokens;
		expect(measured.tokenSource).toBe("provider-anchored");
		expect(measured.anchorEntryId).toBe("a1");
		// Prompt-only fields (10k + 400k + 100k = 510k) exclude a1 itself, so next-request total adds a1 + u2.
		expect(measured.compiledTokens).toBe(510_000 + a1Tok + u2Tok);
		expect(measured.localCompiledTokens).toBe(fixed.total + plan.totalMessageTokens);
	});

	test("does not double-count anchor assistant when usage.contextTokens already covers the turn", () => {
		const branch: Entry[] = [
			user("u1", 10, "first question"),
			assistant("a1", 11, [text("verbose answer ".repeat(80))], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(0, 500, 0, 0, { contextTokens: 120_000 }),
			}),
			user("u2", 12, "follow-up"),
		];
		const snapshot = buildActiveBranchSnapshot(branch, claudeModel);
		const plan = partitionBranchForFold(snapshot, budgets({ fixedOverheadTokens: fixed.total }));
		const measured = measureCompiledContext(snapshot, plan, fixed, claudeModel);

		expect(measured.tokenSource).toBe("provider-anchored");
		expect(measured.compiledTokens).toBe(120_000 + snapshot.records[2]!.estimatedTokens);
	});

	test("invalidates pre-fold and pre-Head-change anchors, then re-anchors on the first post-rewrite reply", () => {
		const preFoldBranch: Entry[] = [
			user("u1", 10, "turn one ".repeat(60)),
			assistant("a1", 11, [text("reply one ".repeat(60))], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(500_000, 400),
			}),
			user("u2", 20, "turn two"),
			assistant("a2", 21, [text("reply two")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(512_000, 400),
			}),
			custom(
				"st1",
				22,
				STATE_ENTRY_TYPE,
				stateWith({
					segments: [segment("L1-001", "u1", "a1", 120)],
					nextSeq: 2,
					commitLeafEntryId: "a2",
					prefixGeneration: 1,
				}),
			),
		];
		const postFoldSnap = buildActiveBranchSnapshot(preFoldBranch, claudeModel);
		const postFoldPlan = partitionBranchForFold(postFoldSnap, budgets({ fixedOverheadTokens: fixed.total }));
		const unanchored = measureCompiledContext(postFoldSnap, postFoldPlan, fixed, claudeModel);
		// a2 predates commitLeafEntryId === "a2", so the pre-fold 512k anchor MUST NOT leak into post-fold occupancy.
		expect(unanchored.tokenSource).toBe("tokenizer");
		expect(unanchored.compiledTokens).toBe(unanchored.localCompiledTokens);
		expect(unanchored.compiledTokens).toBeLessThan(30_000);

		// Once a post-fold reply arrives after st1, anchoring snaps to its real post-fold provider prompt count.
		const reanchoredBranch: Entry[] = [
			...preFoldBranch,
			user("u3", 30, "turn three"),
			assistant("a3", 31, [text("reply three")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(28_500, 200),
			}),
		];
		const snap3 = buildActiveBranchSnapshot(reanchoredBranch, claudeModel);
		const plan3 = partitionBranchForFold(snap3, budgets({ fixedOverheadTokens: fixed.total }));
		const reanchored = measureCompiledContext(snap3, plan3, fixed, claudeModel);
		expect(reanchored.tokenSource).toBe("provider-anchored");
		expect(reanchored.anchorEntryId).toBe("a3");
		expect(reanchored.compiledTokens).toBe(28_500 + snap3.records.at(-1)!.estimatedTokens);
	});

	test("rejects anchors from another model, implausibly tiny proxy stubs, and pre-prune turns; applies rewrite/fixed deltas", () => {
		const branch: Entry[] = [
			user("u1", 10, "hello"),
			assistant("a1", 11, [text("reply")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(80_000, 100),
				contextSnapshot: { promptTokens: 80_000, nonMessageTokens: 20_000, historyRewriteTokensRemoved: 5_000 },
			}),
		];
		const snap = buildActiveBranchSnapshot(branch, claudeModel);
		const plan = partitionBranchForFold(snap, budgets({ fixedOverheadTokens: fixed.total }));

		// Switching models disqualifies the old model's anchor.
		const switched = measureCompiledContext(snap, plan, fixed, otherModel);
		expect(switched.tokenSource).toBe("tokenizer");

		// Same model honors historyRewriteTokensRemoved (-5k) and in-session fixedOverheadAtAnchor delta (+3k).
		const withDelta = measureCompiledContext(snap, plan, { ...fixed, total: 23_000 }, claudeModel, {
			fixedOverheadAtAnchor: id => (id === "a1" ? 20_000 : undefined),
		});
		expect(withDelta.tokenSource).toBe("provider-anchored");
		expect(withDelta.compiledTokens).toBe(80_000 - 5_000 + 3_000 + snap.records[1]!.estimatedTokens);

		// Implausibly tiny proxy stub (e.g. input: 1 against an 18k system prompt) is rejected safely.
		const bogusBranch: Entry[] = [
			user("u1", 10, "hello"),
			assistant("a1", 11, [text("reply")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(1, 1),
			}),
		];
		const bogusSnap = buildActiveBranchSnapshot(bogusBranch, claudeModel);
		const bogusPlan = partitionBranchForFold(bogusSnap, budgets({ fixedOverheadTokens: fixed.total }));
		expect(measureCompiledContext(bogusSnap, bogusPlan, fixed, claudeModel).tokenSource).toBe("tokenizer");

		// In-place tool-result prune newer than the anchor invalidates it.
		const prunedBranch: Entry[] = [
			user("u1", 10, "hello"),
			{
				type: "message",
				id: "tr1",
				timestamp: iso(10),
				message: {
					role: "toolResult",
					toolCallId: "c1",
					toolName: "bash",
					content: [text("trimmed")],
					isError: false,
					timestamp: at(10),
					prunedAt: at(50),
				},
			},
			assistant("a1", 11, [text("reply")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(80_000, 100),
			}),
		];
		const prunedSnap = buildActiveBranchSnapshot(prunedBranch, claudeModel);
		const prunedPlan = partitionBranchForFold(prunedSnap, budgets({ fixedOverheadTokens: fixed.total }));
		expect(measureCompiledContext(prunedSnap, prunedPlan, fixed, claudeModel).tokenSource).toBe("tokenizer");
	});

	test("projects pre-change Responses & thinking-only scrubbing accurately, preserves custom_message attribution, and reprices segments", () => {
		const responsesModel = {
			id: "gpt-6.2-astra",
			name: "gpt-6.2-astra",
			provider: "openai-codex",
			api: "openai-codex-responses",
			tokenizer: "o200k",
			contextWindow: 400_000,
			maxTokens: 16_000,
		} as unknown as Model;
		const branch: Entry[] = [
			user("u1", 10, "turn one"),
			assistant(
				"a1",
				11,
				[
					{ type: "thinking", thinking: "deep thought", thinkingSignature: "sig-encrypted-blob" },
					text("visible reply"),
				],
				{
					provider: "openai-codex",
					model: "gpt-6.2-astra",
					api: "openai-codex-responses",
					usage: usage(20_000, 20_100, 0, 0, { reasoningTokens: 20_000 }),
					providerPayload: {
						type: "openaiResponsesHistory",
						provider: "openai-codex",
						dt: true,
						items: [
							{ type: "reasoning", encrypted_content: "enc-xyz" },
							{ type: "message", role: "assistant", content: [{ type: "output_text", text: "visible reply" }] },
						],
					},
				},
			),
			// Thinking-only signed turn that scrubPreChangeAssistant drops completely (0 tokens).
			assistant("a1b", 12, [{ type: "thinking", thinking: "signed only", thinkingSignature: "sig-claude" }], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
			}),
			// User-attributed skill-prompt closes the open loop so a1/a1b are pre-change outside the open loop.
			{
				type: "custom_message",
				id: "cm1",
				timestamp: iso(15),
				customType: "skill-prompt",
				content: "skill prompt closing open loop",
				attribution: "user",
			} as Entry,
			assistant("a2", 16, [text("after skill")], {
				provider: "openai-codex",
				model: "gpt-6.2-astra",
				api: "openai-codex-responses",
			}),
			custom(
				"st1",
				20,
				STATE_ENTRY_TYPE,
				stateWith({
					segments: [],
					nextSeq: 1,
					prefixCommitLeafEntryId: "a1b",
					prefixGeneration: 1,
				}),
			),
		];
		const snap = buildActiveBranchSnapshot(branch, responsesModel);
		// attribution is preserved on custom_message replay so open-loop detection matches align.ts.
		const cmRecord = snap.records.find(r => r.entryId === "cm1")!;
		expect((cmRecord.message as Record<string, unknown>).attribution).toBe("user");

		const plan = partitionBranchForFold(snap, budgets({ fixedOverheadTokens: fixed.total }), snap.state, responsesModel);
		const measured = measureCompiledContext(snap, plan, fixed, responsesModel);
		// Stripping Responses payload drops the 20,000 replayed reasoningTokens, and thinking-only a1b drops to 0.
		expect(measured.scrubbedPreChangeTokens).toBeGreaterThanOrEqual(20_000);
		expect(measured.localCompiledTokens).toBeLessThan(fixed.total + plan.totalMessageTokens - 20_000);

		// Repricing persisted segments uses active-model rendering instead of stale stored summaryTokens.
		const staleSeg = segment("L1-001", "u1", "a1b", 9_999);
		const repricedPlan = partitionBranchForFold(
			snap,
			budgets({ fixedOverheadTokens: fixed.total }),
			stateWith({ segments: [staleSeg], nextSeq: 2, commitLeafEntryId: "a2", prefixGeneration: 1 }),
			responsesModel,
		);
		expect(repricedPlan.middleSegmentTokens).toBeLessThan(200);
		expect(staleSeg.summaryTokens).toBe(9_999);
	});

	test("fences pre-compaction anchors, includes compaction summary tokens, reconciles cross-restart contextSnapshot, and rejects multi-attempt usage", () => {
		const compactedBranch: Entry[] = [
			user("u0", 1, "old prompt"),
			assistant("a0", 2, [text("kept pre-compaction reply")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(450_000, 200),
			}),
			{
				type: "compaction",
				id: "cmp1",
				timestamp: iso(10),
				firstKeptEntryId: "a0",
				summary: "Compacted earlier history summary. ".repeat(40),
				tokensBefore: 450_000,
			} as Entry,
			user("u1", 11, "after compaction"),
		];
		const cmpSnap = buildActiveBranchSnapshot(compactedBranch, claudeModel);
		expect(cmpSnap.compactionIndex).toBe(2);
		expect(cmpSnap.compactionSummaryTokens).toBeGreaterThan(100);
		const cmpPlan = partitionBranchForFold(cmpSnap, budgets({ fixedOverheadTokens: fixed.total }), cmpSnap.state, claudeModel);
		const cmpMeasured = measureCompiledContext(cmpSnap, cmpPlan, fixed, claudeModel);
		// Pre-compaction kept assistant a0 (branchIndex 1 < compactionIndex 2) MUST NOT anchor!
		expect(cmpMeasured.tokenSource).toBe("tokenizer");
		expect(cmpMeasured.localCompiledTokens).toBe(fixed.total + cmpSnap.compactionSummaryTokens + cmpPlan.totalMessageTokens);

		// Cross-restart reconciliation via persisted contextSnapshot (when in-memory fixedOverheadAtAnchor is absent).
		const restartBranch: Entry[] = [
			user("u1", 10, "hi"),
			assistant("a1", 11, [text("ok")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(80_000, 100),
				contextSnapshot: { promptTokens: 80_000, nonMessageTokens: 20_000, toolSchemaTokens: 2_000 },
			}),
		];
		const rSnap = buildActiveBranchSnapshot(restartBranch, claudeModel);
		const rPlan = partitionBranchForFold(rSnap, budgets({ fixedOverheadTokens: 26_000 }), rSnap.state, claudeModel);
		// Tools grew by +4k (2k -> 6k), system prompt grew by +2k (18k -> 20k) => +6k delta applied even without in-memory map!
		const rMeasured = measureCompiledContext(
			rSnap,
			rPlan,
			{ total: 26_000, systemPromptTokens: 20_000, toolSchemaTokens: 6_000 },
			claudeModel,
		);
		expect(rMeasured.tokenSource).toBe("provider-anchored");
		expect(rMeasured.compiledTokens).toBe(80_000 + 6_000 + rSnap.records[1]!.estimatedTokens);

		// Multi-attempt thinking-loop aggregate usage (exceeding contextWindow OR unsigned cut prefix on signed API) is rejected.
		const loopBranch: Entry[] = [
			user("u1", 10, "think hard"),
			assistant(
				"a1",
				11,
				[
					{ type: "thinking", thinking: "abandoned loop prefix" },
					{ type: "thinking", thinking: "continuation thought", thinkingSignature: "sig-2" },
					text("answer"),
				],
				{
					provider: "anthropic",
					model: "claude-opus-5-5",
					api: "anthropic-messages",
					usage: usage(160_000, 400),
				},
			),
		];
		const loopSnap = buildActiveBranchSnapshot(loopBranch, claudeModel);
		const loopPlan = partitionBranchForFold(loopSnap, budgets({ fixedOverheadTokens: fixed.total }), loopSnap.state, claudeModel);
		expect(measureCompiledContext(loopSnap, loopPlan, fixed, claudeModel).tokenSource).toBe("tokenizer");

		// Exceeding contextWindow (> 1M) without contextTokens is also rejected as aggregate billing.
		const overWindowBranch: Entry[] = [
			user("u1", 10, "huge"),
			assistant("a1", 11, [text("done")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(1_200_000, 200),
			}),
		];
		const owSnap = buildActiveBranchSnapshot(overWindowBranch, claudeModel);
		const owPlan = partitionBranchForFold(owSnap, budgets({ fixedOverheadTokens: fixed.total }), owSnap.state, claudeModel);
		expect(measureCompiledContext(owSnap, owPlan, fixed, claudeModel).tokenSource).toBe("tokenizer");
	});

	test("prices native snapcompact archive blocks and retained user prompts inside compactionSummaryTokens", () => {
		const archiveText = "Archived detailed engineering summary line. ".repeat(80);
		const priorUser = "User prompt before compaction that must be retained in full. ".repeat(30);
		const snapBranch: Entry[] = [
			user("u0", 1, priorUser),
			assistant("a0", 2, [text("old reply")]),
			{
				type: "compaction",
				id: "cmp-snap",
				timestamp: iso(10),
				firstKeptEntryId: "u1",
				summary: "Short lead-in.",
				tokensBefore: 100_000,
				method: "snapcompact",
				preserveData: {
					snapcompact: {
						textHead: archiveText,
						textTail: "",
						images: [],
					},
				},
			} as Entry,
			user("u1", 11, "after snapcompact"),
		];
		const plainOnly: Entry[] = [
			user("u0", 1, priorUser),
			assistant("a0", 2, [text("old reply")]),
			{
				type: "compaction",
				id: "cmp-plain",
				timestamp: iso(10),
				firstKeptEntryId: "u1",
				summary: "Short lead-in.",
				tokensBefore: 100_000,
			} as Entry,
			user("u1", 11, "after plain"),
		];
		const snapShot = buildActiveBranchSnapshot(snapBranch, claudeModel);
		const plainShot = buildActiveBranchSnapshot(plainOnly, claudeModel);
		// Snapcompact archive + retained prompts MUST price substantially higher than the bare lead-in summary alone.
		expect(snapShot.compactionSummaryTokens).toBeGreaterThan(plainShot.compactionSummaryTokens + 100);
	});

	test("resolves blob-backed snapcompact image frames via resolveFrameData and skips unreadable remote compaction after model switch", () => {
		const png800x600 = "iVBORw0KGgoAAAANSUhEUgAAAyAAAAJYCAIAAAAAAAAA";
		const blobRef = "blob:sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
		const blobBranch: Entry[] = [
			user("u0", 1, "old prompt"),
			assistant("a0", 2, [text("old reply")]),
			{
				type: "compaction",
				id: "cmp-blob",
				timestamp: iso(10),
				firstKeptEntryId: "u1",
				summary: "Short lead-in.",
				tokensBefore: 100_000,
				method: "snapcompact",
				preserveData: {
					snapcompact: {
						frames: [{ data: blobRef, mimeType: "image/png", cols: 120, rows: 60, chars: 4800 }],
						totalChars: 4800,
						truncatedChars: 0,
						textHead: "short head",
					},
				},
			} as Entry,
			user("u1", 11, "after blob snapcompact"),
		];
		const unresolved = buildActiveBranchSnapshot(blobBranch, claudeModel);
		const resolved = buildActiveBranchSnapshot(blobBranch, claudeModel, {
			resolveFrameData: data => (data === blobRef ? { bytes: 4000, read: () => png800x600 } : undefined),
		});
		expect(resolved.compactionSummaryTokens).toBeGreaterThan(unresolved.compactionSummaryTokens);

		// OpenAI remote compaction is unreadable by Claude after a model switch: Claude must re-expand raw history.
		const remoteBranch: Entry[] = [
			user("u0", 1, "pre-compaction prompt"),
			assistant("a0", 2, [text("pre-compaction reply")]),
			{
				type: "compaction",
				id: "cmp-remote",
				timestamp: iso(10),
				firstKeptEntryId: "u1",
				summary: "[remote compaction placeholder]",
				tokensBefore: 100_000,
				preserveData: {
					openaiRemoteCompaction: {
						provider: "openai",
						replacementHistory: [{ type: "compaction", encrypted_content: "enc-remote-payload" }],
						compactionItem: { type: "compaction", encrypted_content: "enc-remote-payload" },
					},
				},
			} as Entry,
			user("u1", 11, "post-compaction prompt"),
		];
		const openaiModel = {
			id: "gpt-6.2-astra",
			name: "gpt-6.2-astra",
			provider: "openai",
			api: "openai-responses",
			tokenizer: "o200k",
			contextWindow: 400_000,
			maxTokens: 16_000,
		} as unknown as Model;
		const asClaude = buildActiveBranchSnapshot(remoteBranch, claudeModel);
		expect(asClaude.compactionIndex).toBe(-1);
		expect(asClaude.compactionSummaryTokens).toBe(0);
		expect(asClaude.records.map(r => r.entryId)).toEqual(["u0", "a0", "u1"]);

		const asOpenAI = buildActiveBranchSnapshot(remoteBranch, openaiModel);
		expect(asOpenAI.compactionIndex).toBe(2);
		expect(asOpenAI.boundaryReason).toBe("native_compaction");
		expect(asOpenAI.records.map(r => r.entryId)).toEqual(["u1"]);

		// Anthropic native compaction with `firstKeptEntryId: ""` and `providerReplayThroughEntryId`:
		// messages appended between snapshot (`a0`) and compaction commit (`cmp-anth`) MUST remain visible.
		const anthropicBranch: Entry[] = [
			user("u0", 1, "compacted prompt"),
			assistant("a0", 2, [text("compacted reply")]),
			user("u_mid", 5, "arrived after snapshot before compaction commit"),
			assistant("a_mid", 6, [text("mid reply")]),
			{
				type: "compaction",
				id: "cmp-anth",
				timestamp: iso(10),
				firstKeptEntryId: "",
				providerReplayThroughEntryId: "a0",
				summary: "Anthropic server summary.",
				tokensBefore: 100_000,
				preserveData: {
					anthropicCompaction: {
						provider: "anthropic",
						content: "Anthropic server summary.",
					},
				},
			} as Entry,
			user("u1", 11, "after commit"),
		];
		const asAnthropic = buildActiveBranchSnapshot(anthropicBranch, claudeModel);
		expect(asAnthropic.compactionIndex).toBe(4);
		expect(asAnthropic.records.map(r => r.entryId)).toEqual(["u_mid", "a_mid", "u1"]);
	});

	test("headStatus validates anchor-time floor, applies signed cross-restart deltas, and fails closed on newly scrubbed pre-anchor reasoning", () => {
		const baseState = (lastHeadTokens: number | null, lastHeadModelKey: string | null = "anthropic/claude-opus-5-5"): Entry => ({
			type: "custom",
			id: "st1",
			parentId: "u1",
			timestamp: new Date(10).toISOString(),
			customType: STATE_ENTRY_TYPE,
			data: {
				version: 1,
				headEndEntryId: null,
				segments: [],
				nextSeq: 1,
				commitLeafEntryId: null,
				prefixCommitLeafEntryId: null,
				lastSystemPromptDigest: "digest-1",
				lastHeadTokens,
				lastHeadModelKey,
				prefixGeneration: 1,
				stats: { foldCount: 0, halvingCount: 0, lastFoldAt: 0, lastFoldTokensBefore: 0, lastFoldTokensAfter: 0 },
			},
		});

		const withSnap: Entry[] = [
			user("u1", 10, "turn one"),
			baseState(2_000),
			assistant("a1", 11, [text("ok")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(450_932, 400),
				contextSnapshot: { promptTokens: 450_932, nonMessageTokens: 26_628, toolSchemaTokens: 1_988 },
			}),
		];
		const snap = buildActiveBranchSnapshot(withSnap, claudeModel);
		const upgradedFixed = { total: 26_670, systemPromptTokens: 24_682, toolSchemaTokens: 1_988 };
		const plan = partitionBranchForFold(snap, budgets({ fixedOverheadTokens: upgradedFixed.total }), snap.state, claudeModel);

		// Cross-restart Head kernel/profile upgrade (+42 tok): stays provider-anchored via persisted lastHeadTokens + contextSnapshot.
		const upgraded = measureCompiledContext(snap, plan, upgradedFixed, claudeModel, {
			headStatus: "changed",
			liveHeadTokens: 2_042,
		});
		expect(upgraded.tokenSource).toBe("provider-anchored");
		expect(upgraded.compiledTokens).toBe(450_932 + 42 + snap.records[1]!.estimatedTokens);

		// Cross-restart Head shrink (-1,500 tok): applies exact signed negative delta (not clamped to 0!).
		const shrunkRestartFixed = { total: 25_128, systemPromptTokens: 23_140, toolSchemaTokens: 1_988 };
		const shrunkRestart = measureCompiledContext(snap, plan, shrunkRestartFixed, claudeModel, {
			headStatus: "changed",
			liveHeadTokens: 500,
		});
		expect(shrunkRestart.tokenSource).toBe("provider-anchored");
		expect(shrunkRestart.compiledTokens).toBe(450_932 - 1_500 + snap.records[1]!.estimatedTokens);

		// Without persisted lastHeadTokens across restart, headStatus: "changed" fails closed instead of clamping shrink to 0.
		const noPersistedHead = buildActiveBranchSnapshot([withSnap[0]!, withSnap[2]!], claudeModel);
		const noHeadPlan = partitionBranchForFold(
			noPersistedHead,
			budgets({ fixedOverheadTokens: shrunkRestartFixed.total }),
			noPersistedHead.state,
			claudeModel,
		);
		expect(
			measureCompiledContext(noPersistedHead, noHeadPlan, shrunkRestartFixed, claudeModel, {
				headStatus: "changed",
				liveHeadTokens: 500,
			}).tokenSource,
		).toBe("tokenizer");

		// In-session Head shrink (-500 tok) with fixedOverheadAtAnchor applies exact signed delta.
		const shrunkFixed = { total: 26_128, systemPromptTokens: 24_140, toolSchemaTokens: 1_988 };
		const shrunk = measureCompiledContext(snap, plan, shrunkFixed, claudeModel, {
			headStatus: "changed",
			fixedOverheadAtAnchor: id => (id === "a1" ? { total: 26_628, systemPromptTokens: 24_640, toolSchemaTokens: 1_988 } : undefined),
		});
		expect(shrunk.tokenSource).toBe("provider-anchored");
		expect(shrunk.compiledTokens).toBe(450_932 - 500 + snap.records[1]!.estimatedTokens);

		// BLOCKING regression: invalid uncached-only 8k report from a 40k historical Head MUST fail the anchor-time
		// 20k floor even after the current Head shrinks to 4k (never validated against the smaller 4k current floor!).
		const invalidShrinkEntries: Entry[] = [
			user("u1", 10, "hi"),
			baseState(36_000),
			assistant("a1", 11, [text("ok")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(8_000, 50),
				contextSnapshot: { promptTokens: 8_000, nonMessageTokens: 40_000, toolSchemaTokens: 0 },
			}),
		];
		const invSnap = buildActiveBranchSnapshot(invalidShrinkEntries, claudeModel);
		const tinyCurrentFixed = { total: 4_000, systemPromptTokens: 4_000, toolSchemaTokens: 0 };
		const invPlan = partitionBranchForFold(invSnap, budgets({ fixedOverheadTokens: tinyCurrentFixed.total }), invSnap.state, claudeModel);
		expect(
			measureCompiledContext(invSnap, invPlan, tinyCurrentFixed, claudeModel, {
				headStatus: "changed",
				fixedOverheadAtAnchor: id => (id === "a1" ? { total: 40_000, systemPromptTokens: 40_000, toolSchemaTokens: 0 } : undefined),
			}).tokenSource,
		).toBe("tokenizer");
		expect(
			measureCompiledContext(invSnap, invPlan, tinyCurrentFixed, claudeModel, {
				headStatus: "changed",
				liveHeadTokens: 0,
			}).tokenSource,
		).toBe("tokenizer");

		// Attaching a large profile (+30k) does not falsely reject a valid pre-attach 12k anchor against the new Head floor.
		const preAttach: Entry[] = [
			user("u1", 10, "hi"),
			baseState(1_000),
			assistant("a1", 11, [text("ok")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(12_000, 50),
				contextSnapshot: { promptTokens: 12_000, nonMessageTokens: 10_000, toolSchemaTokens: 1_000 },
			}),
		];
		const paSnap = buildActiveBranchSnapshot(preAttach, claudeModel);
		const bigProfileFixed = { total: 40_000, systemPromptTokens: 39_000, toolSchemaTokens: 1_000 };
		const paPlan = partitionBranchForFold(paSnap, budgets({ fixedOverheadTokens: bigProfileFixed.total }), paSnap.state, claudeModel);
		const attached = measureCompiledContext(paSnap, paPlan, bigProfileFixed, claudeModel, {
			headStatus: "changed",
			liveHeadTokens: 31_000,
		});
		expect(attached.tokenSource).toBe("provider-anchored");
		expect(attached.compiledTokens).toBe(12_000 + 30_000 + paSnap.records[1]!.estimatedTokens);

		// Newly scrubbed signed thinking on an earlier assistant (`a1`) disqualifies `a2` (whose `providerBase` baked
		// `a1`'s signed thinking in). Because `a1` is prompt-only, walking back to `a1` keeps a clean `providerBase`
		// and projects `a1` scrubbed in `postAnchorTokens`.
		const signedEntries: Entry[] = [
			user("u1", 10, "turn one"),
			baseState(1_000),
			assistant("a1", 11, [{ type: "thinking", thinking: "deep thought ".repeat(60), thinkingSignature: "sig-1" }, text("first")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(10_000, 200),
				contextSnapshot: { promptTokens: 10_000, nonMessageTokens: 10_000, toolSchemaTokens: 1_000 },
			}),
			user("u2", 12, "turn two"),
			assistant("a2", 13, [text("second")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(12_000, 50),
				contextSnapshot: { promptTokens: 12_000, nonMessageTokens: 10_000, toolSchemaTokens: 1_000 },
			}),
		];
		const signedSnap = buildActiveBranchSnapshot(signedEntries, claudeModel);
		const signedPlan = partitionBranchForFold(signedSnap, budgets({ fixedOverheadTokens: 10_200 }), signedSnap.state, claudeModel);
		const signedMeasured = measureCompiledContext(signedSnap, signedPlan, { total: 10_200, systemPromptTokens: 9_200, toolSchemaTokens: 1_000 }, claudeModel, {
			headStatus: "changed",
			liveHeadTokens: 1_200,
		});
		expect(signedMeasured.tokenSource).toBe("provider-anchored");
		expect(signedMeasured.anchorEntryId).toBe("a1");
		expect(signedMeasured.scrubbedPreChangeTokens).toBeGreaterThan(0);
		const rawTailFromA1 =
			signedSnap.records[1]!.estimatedTokens + signedSnap.records[2]!.estimatedTokens + signedSnap.records[3]!.estimatedTokens;
		expect(signedMeasured.compiledTokens).toBeLessThan(10_000 + 200 + rawTailFromA1);

		// When `a1` itself baked its signed thinking into `usage.contextTokens` (so `tailStart = i + 1`), NEITHER `a2`
		// NOR `a1` can isolate the newly scrubbed reasoning -> fails closed to local tokenizer projection.
		const bakedSignedEntries: Entry[] = [
			user("u1", 10, "turn one"),
			baseState(1_000),
			assistant("a1", 11, [{ type: "thinking", thinking: "deep thought ".repeat(60), thinkingSignature: "sig-1" }, text("first")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: { ...usage(10_000, 200), contextTokens: 10_200 },
				contextSnapshot: { promptTokens: 10_200, nonMessageTokens: 10_000, toolSchemaTokens: 1_000 },
			}),
			user("u2", 12, "turn two"),
			assistant("a2", 13, [text("second")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(12_000, 50),
				contextSnapshot: { promptTokens: 12_000, nonMessageTokens: 10_000, toolSchemaTokens: 1_000 },
			}),
		];
		const bakedSnap = buildActiveBranchSnapshot(bakedSignedEntries, claudeModel);
		const bakedPlan = partitionBranchForFold(bakedSnap, budgets({ fixedOverheadTokens: 10_200 }), bakedSnap.state, claudeModel);
		const bakedMeasured = measureCompiledContext(bakedSnap, bakedPlan, { total: 10_200, systemPromptTokens: 9_200, toolSchemaTokens: 1_000 }, claudeModel, {
			headStatus: "changed",
			liveHeadTokens: 1_200,
		});
		expect(bakedMeasured.tokenSource).toBe("tokenizer");
		expect(bakedMeasured.scrubbedPreChangeTokens).toBeGreaterThan(0);
		// If ONLY the prompt-only anchor itself (not an earlier turn baked into providerBase) carries newly scrubbed
		// signed thinking, the anchor stays valid and post-anchor replay uses the projected scrubbed token count.
		const anchorOnlySigned: Entry[] = [
			user("u1", 10, "turn one"),
			baseState(1_000),
			assistant("a1", 11, [{ type: "thinking", thinking: "deep thought ".repeat(60), thinkingSignature: "sig-1" }, text("first")], {
				provider: "anthropic",
				model: "claude-opus-5-5",
				api: "anthropic-messages",
				usage: usage(10_000, 200),
				contextSnapshot: { promptTokens: 10_000, nonMessageTokens: 10_000, toolSchemaTokens: 1_000 },
			}),
		];
		const aoSnap = buildActiveBranchSnapshot(anchorOnlySigned, claudeModel);
		const aoPlan = partitionBranchForFold(aoSnap, budgets({ fixedOverheadTokens: 10_200 }), aoSnap.state, claudeModel);
		const aoMeasured = measureCompiledContext(aoSnap, aoPlan, { total: 10_200, systemPromptTokens: 9_200, toolSchemaTokens: 1_000 }, claudeModel, {
			headStatus: "changed",
			liveHeadTokens: 1_200,
		});
		expect(aoMeasured.tokenSource).toBe("provider-anchored");
		expect(aoMeasured.scrubbedPreChangeTokens).toBeGreaterThan(0);
		expect(aoMeasured.compiledTokens).toBeLessThan(10_000 + 200 + aoSnap.records[1]!.estimatedTokens);

		// Prior turns run while Autobio was inactive ("inactive-prior") ALWAYS fail closed even with contextSnapshot.
		expect(measureCompiledContext(snap, plan, upgradedFixed, claudeModel, { headStatus: "inactive-prior" }).tokenSource).toBe("tokenizer");
	});
});

describe("pinned fold barriers (autobio-pin)", () => {
	function pin(id: string, second: number, content: string, label?: string, attribution: "agent" | "user" = "agent"): Entry {
		return {
			type: "custom_message",
			id,
			timestamp: iso(second),
			customType: AUTOBIO_PIN_CUSTOM_TYPE,
			content,
			display: true,
			attribution,
			...(label ? { details: { label } } : {}),
		};
	}

	test("groups autobio-pin as a standalone pinned TurnUnit without infecting neighboring turns and splits unfoldedMiddleRuns", () => {
		const entries: Entry[] = [
			user("u1", 1, "turn one ".repeat(60)),
			assistant("a1", 2, [{ type: "text", text: "reply one" }]),
			pin("p1", 3, "FORK-IDENTITY: worker alpha", "fork:alpha"),
			user("u2", 4, "turn two ".repeat(60)),
			assistant("a2", 5, [{ type: "text", text: "reply two" }]),
			user("u3", 6, "turn three ".repeat(60)),
			assistant("a3", 7, [{ type: "text", text: "reply three" }]),
		];
		const snap = buildActiveBranchSnapshot(entries);
		expect(snap.turns).toHaveLength(4);
		expect(snap.turns[0]!.pinned).toBeUndefined();
		expect(snap.turns[1]!.pinned).toBe(true);
		expect(snap.turns[1]!.pinLabel).toBe("fork:alpha");
		expect(snap.turns[1]!.entryIds).toEqual(["p1"]);
		expect(snap.turns[2]!.pinned).toBeUndefined();
		expect(snap.turns[3]!.pinned).toBeUndefined();

		const plan = partitionBranchForFold(
			snap,
			computeEffectiveBudgets({ ...DEFAULT_PROFILE_CONFIG, enabled: true, budgetTokens: 10_000, tailTokens: 160 }, 10_000, 1_000, snap.turns[1]!.estimatedTokens),
		);
		expect(plan.pinnedTurns.map(t => t.startEntryId)).toEqual(["p1"]);
		expect(plan.pinnedTokens).toBe(snap.turns[1]!.estimatedTokens);
		expect(plan.unfoldedMiddleRuns.map(run => run.map(t => t.startEntryId))).toEqual([["u1"], ["u2"]]);
		expect(plan.tailTurns.map(t => t.startEntryId)).toEqual(["u3"]);
		expect(plan.totalMessageTokens).toBe(
			plan.headTokens + plan.middleSegmentTokens + plan.pinnedTokens + plan.retainedVerbatimTokens + plan.unfoldedMiddleTokens + plan.tailTokens,
		);
	});

	test("isValidAutobioState rejects any segment overlapping or spanning a pinned turn", () => {
		const entries: Entry[] = [
			user("u1", 1, "turn one"),
			assistant("a1", 2, [{ type: "text", text: "reply one" }]),
			pin("p1", 3, "FORK-IDENTITY"),
			user("u2", 4, "turn two"),
			assistant("a2", 5, [{ type: "text", text: "reply two" }]),
		];
		const snap = buildActiveBranchSnapshot(entries);
		const spanning: AutobioStateV1 = {
			...createEmptyAutobioState(),
			nextSeq: 2,
			segments: [
				{
					id: "L1-001",
					level: 1,
					startEntryId: "u1",
					endEntryId: "a2",
					startTurn: 1,
					endTurn: 3,
					startTimestamp: at(1),
					endTimestamp: at(5),
					rawTokens: 200,
					summaryTokens: 50,
					toolsUsed: [],
					authoredByModel: "anthropic/claude",
					summary: "bad span across pin",
					createdAt: at(6),
				},
			],
		};
		expect(isValidAutobioState(spanning, snap.entryIndexById, snap.turns)).toBe(false);

		const separate: AutobioStateV1 = {
			...createEmptyAutobioState(),
			nextSeq: 3,
			segments: [
				{ ...spanning.segments[0]!, id: "L1-001", startEntryId: "u1", endEntryId: "a1", startTurn: 1, endTurn: 1 },
				{ ...spanning.segments[0]!, id: "L1-002", startEntryId: "u2", endEntryId: "a2", startTurn: 3, endTurn: 3 },
			],
		};
		expect(isValidAutobioState(separate, snap.entryIndexById, snap.turns)).toBe(true);
	});

	test("computeEffectiveBudgets deducts pinnedTokens from messageAllowance", () => {
		const withoutPin = computeEffectiveBudgets({ ...DEFAULT_PROFILE_CONFIG, enabled: true, budgetTokens: 20_000, tailTokens: 4_000 }, 20_000, 2_000, 0);
		const withPin = computeEffectiveBudgets({ ...DEFAULT_PROFILE_CONFIG, enabled: true, budgetTokens: 20_000, tailTokens: 4_000 }, 20_000, 2_000, 3_000);
		expect(withPin.middleBudgetTokens).toBeLessThan(withoutPin.middleBudgetTokens);
	});

	test("computeNonFoldableTokens reserves both pinned turns and retained pre-pin verbatim gaps behind folded segments", () => {
		const entries: Entry[] = [
			user("u1", 1, "tiny pre-pin gap"),
			assistant("a1", 2, [{ type: "text", text: "ok" }]),
			pin("p1", 3, "FORK-IDENTITY: alpha", "fork:alpha"),
			user("u2", 4, "post-pin work ".repeat(40)),
			assistant("a2", 5, [{ type: "text", text: "done" }]),
			user("u3", 6, "tail turn"),
			assistant("a3", 7, [{ type: "text", text: "tail reply" }]),
		];
		const snap = buildActiveBranchSnapshot(entries);
		const stateWithPostSeg: AutobioStateV1 = {
			...createEmptyAutobioState(),
			nextSeq: 2,
			segments: [
				{
					id: "L1-001",
					level: 1,
					startEntryId: "u2",
					endEntryId: "a2",
					startTurn: 3,
					endTurn: 3,
					startTimestamp: at(4),
					endTimestamp: at(5),
					rawTokens: 200,
					summaryTokens: 40,
					toolsUsed: [],
					authoredByModel: "anthropic/claude",
					summary: "post-pin summary",
					createdAt: at(6),
				},
			],
		};
		expect(computeNonFoldableTokens(snap, stateWithPostSeg)).toBe(
			snap.turns[0]!.estimatedTokens + snap.turns[1]!.estimatedTokens,
		);
	});

	test("mid-exchange pin attributes scrubbed assistant reasoning to scrubbedPinnedTokens without closing an open tool loop", () => {
		const claude = {
			id: "claude-opus-5-5",
			provider: "anthropic",
			api: "anthropic-messages",
			contextWindow: 200_000,
			maxTokens: 8_192,
			thinking: { prefixBinding: true },
		} as unknown as Model;
		const signedThinking = {
			type: "thinking",
			thinking: "deep signed reasoning ".repeat(80),
			thinkingSignature: "sig_abc123",
		};
		const entries: Entry[] = [
			user("u1", 1, "start"),
			assistant("a1", 2, [signedThinking, { type: "toolCall", id: "tc1", name: "read", arguments: {} }], {
				api: "anthropic-messages",
				provider: "anthropic",
				stopReason: "toolUse",
			}),
			pin("p1", 3, "MID-EXCHANGE-PIN", "fork:mid"),
			{
				type: "message",
				id: "tr1",
				timestamp: iso(4),
				message: { role: "toolResult", toolCallId: "tc1", toolName: "read", content: [{ type: "text", text: "ok" }], isError: false, timestamp: at(4) },
			},
			assistant("a2", 5, [{ type: "text", text: "done" }], { api: "anthropic-messages", provider: "anthropic" }),
			user("u2", 6, "later turn"),
			assistant("a3", 7, [{ type: "text", text: "later reply" }], { api: "anthropic-messages", provider: "anthropic" }),
		];
		const state: AutobioStateV1 = {
			...createEmptyAutobioState(),
			prefixGeneration: 1,
			prefixCommitLeafEntryId: "a2",
			lastSystemPromptDigest: "d1",
		};
		const snap = buildActiveBranchSnapshot([...entries, { type: "custom", id: "st1", timestamp: iso(8), customType: STATE_ENTRY_TYPE, data: state }], claude);
		const budgets = computeEffectiveBudgets({ ...DEFAULT_PROFILE_CONFIG, enabled: true, budgetTokens: 100_000 }, 100_000, 1_000, computeNonFoldableTokens(snap));
		const plan = partitionBranchForFold(snap, budgets, snap.state, claude);
		const measured = measureCompiledContext(snap, plan, { total: 1_000, systemPromptTokens: 900, toolSchemaTokens: 100 }, claude);
		expect(measured.scrubbedPinnedTokens).toBeGreaterThan(0);
		expect(measured.scrubbedVerbatimTokens).toBe(0);
		expect(measured.scrubbedHeadTokens).toBe(0);

		// When the exchange is STILL OPEN (no closing user turn after the pin), a1 stays exempt from scrubbing.
		const openEntries = entries.slice(0, 4);
		const openState: AutobioStateV1 = {
			...createEmptyAutobioState(),
			prefixGeneration: 1,
			prefixCommitLeafEntryId: "tr1",
			lastSystemPromptDigest: "d1",
		};
		const openSnap = buildActiveBranchSnapshot([...openEntries, { type: "custom", id: "st2", timestamp: iso(5), customType: STATE_ENTRY_TYPE, data: openState }], claude);
		const openPlan = partitionBranchForFold(openSnap, budgets, openSnap.state, claude);
		const openMeasured = measureCompiledContext(openSnap, openPlan, { total: 1_000, systemPromptTokens: 900, toolSchemaTokens: 100 }, claude);
		expect(openMeasured.scrubbedPreChangeTokens).toBe(0);

		// By contrast, a user-attributed custom message stays wire `user` after `transformMessages` pulls `tr1`
		// ahead of it, closing the open loop so pre-change signed thinking is scrubbed.
		const userPinEntries = [entries[0]!, entries[1]!, pin("p1", 3, "USER-PIN", "fork:mid", "user"), entries[3]!];
		const userPinSnap = buildActiveBranchSnapshot([...userPinEntries, { type: "custom", id: "st3", timestamp: iso(5), customType: STATE_ENTRY_TYPE, data: openState }], claude);
		const userPinPlan = partitionBranchForFold(userPinSnap, budgets, userPinSnap.state, claude);
		const userPinMeasured = measureCompiledContext(userPinSnap, userPinPlan, { total: 1_000, systemPromptTokens: 900, toolSchemaTokens: 100 }, claude);
		expect(userPinMeasured.scrubbedPinnedTokens).toBeGreaterThan(0);
	});

	test("compiled token accounting uses reader-projected size for withheld unfiltered retrieval results without altering raw archive", () => {
		const claude = {
			id: "claude-haiku-5-5",
			provider: "anthropic-api",
			api: "anthropic-messages",
			reasoning: true,
			contextWindow: 100_000,
			maxTokens: 128_000,
		} as unknown as Model;
		const nonClaude = {
			id: "deepseek-v4.1-flash",
			provider: "opencode-go",
			api: "openai-completions",
			reasoning: true,
			contextWindow: 100_000,
			maxTokens: 32_000,
		} as unknown as Model;
		const hugePayload = "historical log line alpha beta gamma delta epsilon zeta ".repeat(1_500);
		const entries: Entry[] = [
			user("u1", 1, "read huge history"),
			assistant("a1", 2, [{ type: "toolCall", id: "tc1", name: "autobio_read", arguments: { fromTurn: 1, toTurn: 1 } }]),
			{
				type: "message",
				id: "tr1",
				timestamp: iso(3),
				message: {
					role: "toolResult",
					toolCallId: "tc1",
					toolName: "autobio_read",
					content: [{ type: "text", text: hugePayload }],
					isError: false,
					timestamp: at(3),
				},
			},
			assistant("a2", 4, [{ type: "text", text: "done" }]),
		];

		const fixed = { total: 1_000, systemPromptTokens: 900, toolSchemaTokens: 100 };
		const budgets = computeEffectiveBudgets({ ...DEFAULT_PROFILE_CONFIG, enabled: true, budgetTokens: 20_000 }, 20_000, 1_000);

		// 1. Built for Claude directly: snapshot prices the withheld notice, while raw `plainText` stays untouched.
		const claudeSnap = buildActiveBranchSnapshot(entries, claude);
		const trRec = claudeSnap.records.find(r => r.entryId === "tr1")!;
		expect(trRec.plainText).toBe(hugePayload);
		expect(trRec.estimatedTokens).toBeLessThan(200);
		const claudePlan = partitionBranchForFold(claudeSnap, budgets, claudeSnap.state, claude);
		const claudeMeasured = measureCompiledContext(claudeSnap, claudePlan, fixed, claude);
		expect(claudeMeasured.compiledTokens).toBeLessThan(2_000);

		// 2. Built without model (e.g. generic snapshot) then measured for Claude: `measureCompiledContext` also subtracts the withheld excess.
		const rawSnap = buildActiveBranchSnapshot(entries);
		expect(rawSnap.records.find(r => r.entryId === "tr1")!.estimatedTokens).toBeGreaterThan(10_000);
		const rawPlan = partitionBranchForFold(rawSnap, budgets, rawSnap.state, claude);
		const measuredFromRaw = measureCompiledContext(rawSnap, rawPlan, fixed, claude);
		expect(measuredFromRaw.compiledTokens).toBeLessThan(2_000);

		// 3. Non-Claude reader still counts the full unfiltered payload.
		const otherSnap = buildActiveBranchSnapshot(entries, nonClaude);
		const otherPlan = partitionBranchForFold(otherSnap, budgets, otherSnap.state, nonClaude);
		const otherMeasured = measureCompiledContext(otherSnap, otherPlan, fixed, nonClaude);
		expect(otherMeasured.compiledTokens).toBeGreaterThan(10_000);
	});

	test("live-delegation preserves validated details.conversation in folding, retrieval, and token accounting while ignoring display-only live-transcript entries", () => {
		const longSpokenConstraint = "Use release A, never release B, and keep the fallback flag off. ".repeat(12);
		const entriesWithVoice: Entry[] = [
			// Display-only journal row written by omp Live (`session-context.ts:700-710`): never sent to LLM, never indexed.
			{
				type: "custom",
				id: "lt1",
				timestamp: iso(1),
				customType: "live-transcript",
				data: { role: "user", text: "DISPLAY-ONLY-TRANSCRIPT-MARKER" },
			},
			{
				type: "custom_message",
				id: "ld1",
				timestamp: iso(2),
				customType: "live-delegation",
				content: "go ahead",
				display: true,
				attribution: "user",
				details: {
					delegationId: "del-1",
					conversation: [
						{ role: "user", text: longSpokenConstraint.trim() },
						{ role: "assistant", text: "Understood, I will stick to release A only." },
						// Malformed entries must be skipped, matching host `liveDelegationConversation`.
						{ role: "system", text: "MALFORMED-ROLE-SKIP" },
						{ role: "user", text: 12345 },
					],
					whileBusy: true,
				},
			},
			assistant("a1", 3, [{ type: "text", text: "Deployed release A." }]),
		];
		const entriesWithoutVoice: Entry[] = [
			{
				type: "custom_message",
				id: "ld1",
				timestamp: iso(2),
				customType: "live-delegation",
				content: "go ahead",
				display: true,
				attribution: "user",
			},
			assistant("a1", 3, [{ type: "text", text: "Deployed release A." }]),
		];

		const snapWith = buildActiveBranchSnapshot(entriesWithVoice);
		const snapWithout = buildActiveBranchSnapshot(entriesWithoutVoice);

		// Display-only `live-transcript` must not enter branch records or retrieval.
		expect(snapWith.records.map(r => r.entryId)).toEqual(["ld1", "a1"]);
		const ldRecord = snapWith.records[0]!;
		const ldBareRecord = snapWithout.records[0]!;

		// Validated spoken turns appear in plainText, fold rendering, search, and read; malformed entries do not.
		expect(ldRecord.plainText).toContain("Use release A, never release B");
		expect(ldRecord.plainText).toContain("You (spoken): Understood, I will stick to release A only.");
		expect(ldRecord.plainText).toContain("go ahead");
		expect(ldRecord.plainText).not.toContain("MALFORMED-ROLE-SKIP");
		expect(ldRecord.plainText).not.toContain("DISPLAY-ONLY-TRANSCRIPT-MARKER");

		const quoted = renderTurnAsQuotedTranscript(snapWith.turns[0]!);
		expect(quoted).toContain("Use release A, never release B");
		expect(quoted).toContain("go ahead");

		const searchHits = searchBranchRecords(snapWith, { query: "never release B" });
		expect(searchHits.hits.map(h => h.entryId)).toEqual(["ld1"]);
		const page = readBranchPage(snapWith, { fromEntryId: "ld1", toEntryId: "ld1" });
		expect(page.text).toContain("Use release A, never release B");

		// Token accounting prices the expanded spoken conversation, strictly above the bare request.
		expect(ldRecord.estimatedTokens).toBeGreaterThan(ldBareRecord.estimatedTokens + 100);

		// Live alignment stays intact because `record.message.content` remains the raw request string `"go ahead"`.
		const liveMessages = [
			{
				role: "custom" as const,
				customType: "live-delegation",
				content: "go ahead",
				display: true,
				attribution: "user" as const,
				details: { delegationId: "del-1", conversation: [{ role: "user", text: longSpokenConstraint.trim() }] },
				timestamp: at(2),
			},
			entriesWithVoice[2]!.message as never,
		];
		const stateWithSeg: AutobioStateV1 = {
			...createEmptyAutobioState(),
			segments: [
				{
					id: "L1-001",
					level: 1,
					startEntryId: "ld1",
					endEntryId: "a1",
					startTurn: 1,
					endTurn: 1,
					startTimestamp: at(2),
					endTimestamp: at(3),
					rawTokens: ldRecord.estimatedTokens + 20,
					summaryTokens: 15,
					toolsUsed: [],
					authoredByModel: "test/model",
					summary: "Used release A per spoken instruction.",
					createdAt: at(4),
				},
			],
			nextSeq: 2,
			commitLeafEntryId: "a1",
		};
		const compiled = compileContextView({ messages: liveMessages, snapshot: snapWith, state: stateWithSeg });
		expect(compiled.failOpenReason).toBeUndefined();
		expect(compiled.changed).toBe(true);
		expect(compiled.replacedSegmentIds).toEqual(["L1-001"]);
	});
});
