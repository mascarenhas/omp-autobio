import { describe, expect, test } from "bun:test";
import {
	type BranchEntryLike,
	buildActiveBranchSnapshot,
	countTokensExact,
	createEmptyAutobioState,
	estimateMessageTokens,
	estimateTokensFromText,
	estimateTokensFromUnknown,
	findSegmentForEntry,
	isValidAutobioState,
	partitionBranchForFold,
} from "../../src/branch.ts";
import { computeEffectiveBudgets, DEFAULT_PROFILE_CONFIG } from "../../src/config.ts";
import { CONFIG_ENTRY_TYPE, STATE_ENTRY_TYPE } from "../../src/env.ts";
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
