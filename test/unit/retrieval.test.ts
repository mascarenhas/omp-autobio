import { describe, expect, test } from "bun:test";
import type { AssistantMessage, Context, Model, SimpleStreamOptions } from "@oh-my-pi/pi-ai";
import { type BranchEntryLike, buildActiveBranchSnapshot, createEmptyAutobioState } from "../../src/branch.ts";
import { STATE_ENTRY_TYPE } from "../../src/env.ts";
import type { CompleteFn } from "../../src/fold.ts";
import {
	formatTimelineReport,
	type ReadPageResult,
	readBranchPage,
	runParallelMemoryScouts,
	type ScoutOptions,
	searchBranchRecords,
	searchBranchRecordsAsync,
} from "../../src/retrieval.ts";
import type { ActiveBranchSnapshot, AutobioStateV1, EffectiveBudgets } from "../../src/types.ts";

const T0 = 1_796_000_000_000;
const MODEL = { id: "scout-1", provider: "test", api: "openai-completions", maxTokens: 8_000, contextWindow: 100_000 } as unknown as Model;

interface TurnSpec {
	id: string;
	user: string;
	answer: string;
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
		message("a", { role: "user", content: spec.user }),
		message("b", {
			role: "assistant",
			content: [{ type: "toolCall", id: callId, name: "bash", arguments: { command: `grep ${spec.id}` } }],
			stopReason: "toolUse",
		}),
		message("c", {
			role: "toolResult",
			toolCallId: callId,
			toolName: "bash",
			content: [{ type: "text", text: spec.toolOutput ?? `output ${spec.id}` }],
			isError: false,
		}),
		message("d", { role: "assistant", content: [{ type: "text", text: spec.answer }], stopReason: "stop" }),
	];
}

const GIANT = Array.from({ length: 3_000 }, (_, index) => `row-${String(index).padStart(5, "0")}`).join("\n");

/** Pre-`/clear` history, an excluded message, three live turns, and a state folding turn 1 into `L1-001`. */
function fixture(): ActiveBranchSnapshot {
	const state: AutobioStateV1 = {
		...createEmptyAutobioState(),
		nextSeq: 2,
		segments: [
			{
				id: "L1-001",
				level: 1,
				startEntryId: "t1a",
				endEntryId: "t1d",
				startTurn: 1,
				endTurn: 1,
				startTimestamp: T0 + 60_000,
				endTimestamp: T0 + 60_000,
				rawTokens: 900,
				summaryTokens: 120,
				toolsUsed: ["bash"],
				authoredByModel: "test/m1",
				summary: "I located the lease epoch.",
				createdAt: T0,
			},
		],
		stats: { foldCount: 1, halvingCount: 0, lastFoldAt: T0, lastFoldTokensBefore: 5_000, lastFoldTokensAfter: 4_200 },
	};
	return buildActiveBranchSnapshot([
		...turnEntries({ id: "x0", user: "PRECLEAR-CANARY the old plan", answer: "noted" }, 0),
		{ type: "reset_boundary", id: "rb", timestamp: new Date(T0).toISOString() },
		...turnEntries(
			{ id: "t1", user: "Where is the lease epoch kept?", toolOutput: "LEASE-EPOCH-442 in src/lease.ts", answer: "The Lease epoch\n   is   442, kept in src/lease.ts." },
			1,
		),
		{
			type: "message",
			id: "ex1",
			timestamp: new Date(T0).toISOString(),
			message: { role: "user", content: "EXCLUDED-CANARY hidden note", excludeFromContext: true, timestamp: T0 },
		} as BranchEntryLike,
		...turnEntries({ id: "t2", user: "Which port?", toolOutput: GIANT, answer: "PORT-18443 was chosen for the gateway." }, 2),
		...turnEntries({ id: "t3", user: "And the cache?", answer: "CACHE-EPOCH-9912 is the tail needle." }, 3),
		{ type: "custom", id: "s0", timestamp: new Date(T0).toISOString(), customType: STATE_ENTRY_TYPE, data: state } as BranchEntryLike,
	]);
}

describe("searchBranchRecords", () => {
	const snapshot = fixture();

	test("finds literal text case-insensitively with entry, turn, role and covering segment", () => {
		const result = searchBranchRecords(snapshot, { query: "lease epoch" });
		expect(result.error).toBeUndefined();
		expect(result.hits.map(hit => [hit.entryId, hit.turn, hit.role, hit.segmentId])).toEqual([
			["t1a", 1, "user", "L1-001"],
			["t1d", 1, "assistant", "L1-001"],
		]);
		expect(result.totalMatches).toBe(2);
		expect(result.truncated).toBe(false);
		expect(searchBranchRecords(snapshot, { query: "Lease epoch", caseSensitive: true }).hits.map(hit => hit.entryId)).toEqual(["t1d"]);
	});

	test("treats a literal query as text, not as a pattern", () => {
		expect(searchBranchRecords(snapshot, { query: "src/lease.ts." }).hits.map(hit => hit.entryId)).toEqual(["t1d"]);
		expect(searchBranchRecords(snapshot, { query: ".*" }).hits).toEqual([]);
	});

	test("filters by role and turn range; unfolded entries carry no segment", () => {
		const port = searchBranchRecords(snapshot, { query: "PORT-18443" });
		expect(port.hits).toHaveLength(1);
		expect(port.hits[0]).toMatchObject({ entryId: "t2d", turn: 2, matchOffset: 0, matchCount: 1 });
		expect(port.hits[0]!.segmentId).toBeUndefined();
		expect(searchBranchRecords(snapshot, { query: "lease", role: "toolResult" }).hits.map(hit => hit.entryId)).toEqual(["t1c"]);
		expect(searchBranchRecords(snapshot, { query: "lease", fromTurn: 2 }).hits).toEqual([]);
		expect(searchBranchRecords(snapshot, { query: "epoch", fromTurn: 3, toTurn: 3 }).hits.map(hit => hit.entryId)).toEqual(["t3d"]);
	});

	test("never runs a regex on the calling thread", () => {
		const result = searchBranchRecords(snapshot, { query: "PORT-\\d+", regex: true });
		expect(result.error).toContain("searchBranchRecordsAsync");
		expect(result.hits).toEqual([]);
	});

	test("sees only the fenced region: nothing before /clear and nothing excluded from context", () => {
		expect(searchBranchRecords(snapshot, { query: "PRECLEAR-CANARY" }).hits).toEqual([]);
		expect(searchBranchRecords(snapshot, { query: "EXCLUDED-CANARY" }).hits).toEqual([]);
	});

	test("returns a bounded snippet around the first match with its exact offset", () => {
		const result = searchBranchRecords(snapshot, { query: "row-01500", snippetChars: 80 });
		expect(result.hits).toHaveLength(1);
		const hit = result.hits[0]!;
		expect(hit.entryId).toBe("t2c");
		expect(hit.matchOffset).toBe(GIANT.indexOf("row-01500"));
		expect(hit.snippet).toContain("row-01500");
		expect(hit.snippet.length).toBeLessThanOrEqual(82);
	});

	test("caps hits at the limit and says so", () => {
		const result = searchBranchRecords(snapshot, { query: "t", limit: 2 });
		expect(result.hits).toHaveLength(2);
		expect(result.totalMatches).toBeGreaterThan(2);
		expect(result.truncated).toBe(true);
	});

});

// These tests run a real worker thread against the real regex engine: fake timers cannot advance a thread
// that is busy inside a match attempt, so the waits below are on the platform clock by necessity.
describe("searchBranchRecordsAsync", () => {
	const snapshot = fixture();

	/**
	 * Waits until a stopped regex worker has finished unwinding, so regex scans are accepted again. The module
	 * exposes no event for that; polling the public function is the only observable signal.
	 */
	async function untilRegexScansAccepted(): Promise<void> {
		for (let attempt = 0; attempt < 400; attempt++) {
			const probe = await searchBranchRecordsAsync(snapshot, snapshot.state, "PORT", { regex: true });
			if (!probe.error?.includes("another regex search")) return;
			await Bun.sleep(25);
		}
		throw new Error("the stopped regex worker never finished unwinding");
	}

	test("scans regex queries in a worker with the same result shape as an inline literal scan", async () => {
		const regex = await searchBranchRecordsAsync(snapshot, snapshot.state, "PORT-\\d+", { regex: true });
		expect(regex.error).toBeUndefined();
		expect(regex.hits).toHaveLength(1);
		expect(regex.hits[0]).toMatchObject({ entryId: "t2d", turn: 2, matchOffset: 0, matchCount: 1 });
		expect(regex.hits[0]!.segmentId).toBeUndefined();
		expect(await searchBranchRecordsAsync(snapshot, snapshot.state, "PORT-18443")).toEqual(regex);
		expect(await searchBranchRecordsAsync(snapshot, snapshot.state, "lease epoch")).toEqual(searchBranchRecords(snapshot, { query: "lease epoch" }));

		const scoped = await searchBranchRecordsAsync(snapshot, snapshot.state, "row-0150\\d", { regex: true, role: "toolResult", fromTurn: 2, toTurn: 2, snippetChars: 60 });
		expect(scoped.hits).toHaveLength(1);
		expect(scoped.hits[0]).toMatchObject({ entryId: "t2c", matchOffset: GIANT.indexOf("row-01500"), matchCount: 10 });
		expect(scoped.hits[0]!.snippet.length).toBeLessThanOrEqual(62);
	});

	test("takes segment ids from the state it is given", async () => {
		const published = await searchBranchRecordsAsync(snapshot, snapshot.state, "LEASE-EPOCH-\\d+", { regex: true });
		expect(published.hits.map(hit => [hit.entryId, hit.segmentId])).toEqual([["t1c", "L1-001"]]);
		const unfolded = await searchBranchRecordsAsync(snapshot, createEmptyAutobioState(), "LEASE-EPOCH-\\d+", { regex: true });
		expect(unfolded.hits.map(hit => [hit.entryId, hit.segmentId])).toEqual([["t1c", undefined]]);
	});

	test.each([
		["nested quantifiers", "(a+)+$"],
		["nested quantifiers through an inner group", "((row-\\d+)\\n)*x"],
		["backreferences", "(row)-\\1"],
		["a syntax error", "([a-z"],
		["an over-long pattern", "a".repeat(600)],
	])("rejects a regex with %s before any scan", async (_label, query) => {
		const result = await searchBranchRecordsAsync(snapshot, snapshot.state, query, { regex: true });
		expect(result.error).toBeString();
		expect(result.error).not.toContain("stopped after");
		expect(result.hits).toEqual([]);
	});

	test("a pattern the screen cannot see through still returns within the bound", async () => {
		const tricky = buildActiveBranchSnapshot(turnEntries({ id: "r1", user: `${"a".repeat(40)}b`, answer: "ok" }, 0));
		const started = performance.now();
		const result = await searchBranchRecordsAsync(tricky, tricky.state, "(a|a)+$", { regex: true });
		expect(performance.now() - started).toBeLessThan(2_500);
		expect(result.hits).toEqual([]);
		await untilRegexScansAccepted();
	});

	test("stops a runaway regex at its timeout while the calling thread keeps running, then recovers", async () => {
		// `.*.*.*x` is cubic in the run of non-matching characters: roughly half a second for 350 of them.
		const slow = buildActiveBranchSnapshot(turnEntries({ id: "r1", user: "a".repeat(350), answer: "ok" }, 0));
		let ticks = 0;
		const ticker = setInterval(() => ticks++, 5);
		const started = performance.now();
		const result = await searchBranchRecordsAsync(slow, slow.state, ".*.*.*x", { regex: true, regexTimeoutMs: 50 });
		const elapsed = performance.now() - started;
		clearInterval(ticker);
		expect(result.error).toContain("stopped after 50 ms");
		expect(result.hits).toEqual([]);
		expect(elapsed).toBeLessThan(400);
		// A thread held by the regex would not have run a single timer callback.
		expect(ticks).toBeGreaterThanOrEqual(3);

		// The stopped worker is still finishing its match attempt: no second regex scan starts meanwhile.
		const refused = await searchBranchRecordsAsync(snapshot, snapshot.state, "PORT-\\d+", { regex: true });
		expect(refused.error).toContain("another regex search is still running, or still unwinding");
		expect((await searchBranchRecordsAsync(snapshot, snapshot.state, "PORT-18443")).hits).toHaveLength(1);

		await untilRegexScansAccepted();
		expect((await searchBranchRecordsAsync(snapshot, snapshot.state, "PORT-\\d+", { regex: true })).hits).toHaveLength(1);
	});

	test("holds one worker slot: a concurrent regex search is refused without starting a second worker", async () => {
		const slow = buildActiveBranchSnapshot(turnEntries({ id: "r1", user: "a".repeat(350), answer: "ok" }, 0));
		const RealWorker = globalThis.Worker;
		let started = 0;
		globalThis.Worker = class extends RealWorker {
			constructor(url: string | URL, options?: WorkerOptions) {
				super(url, options);
				started++;
			}
		};
		try {
			const [first, second] = await Promise.all([
				searchBranchRecordsAsync(slow, slow.state, ".*.*.*x", { regex: true, regexTimeoutMs: 50 }),
				searchBranchRecordsAsync(slow, slow.state, ".*.*.*x", { regex: true, regexTimeoutMs: 50 }),
			]);
			expect(first.error).toContain("stopped after 50 ms");
			expect(second.error).toContain("another regex search");
			expect(started).toBe(1);

			// Back-to-back scans that end on their own never collide: each returns after its worker has exited.
			await untilRegexScansAccepted();
			const startedBefore = started;
			for (let round = 0; round < 3; round++) {
				expect((await searchBranchRecordsAsync(snapshot, snapshot.state, "PORT-\\d+", { regex: true })).hits).toHaveLength(1);
			}
			expect(started).toBe(startedBefore + 3);
		} finally {
			globalThis.Worker = RealWorker;
		}
	});

	test("honours an abort signal before and during a regex scan", async () => {
		const before = await searchBranchRecordsAsync(snapshot, snapshot.state, "PORT", { regex: true, signal: AbortSignal.abort() });
		expect(before.error).toBe("search aborted");

		const slow = buildActiveBranchSnapshot(turnEntries({ id: "r1", user: "a".repeat(350), answer: "ok" }, 0));
		const abort = new AbortController();
		setTimeout(() => abort.abort(), 30);
		const started = performance.now();
		const during = await searchBranchRecordsAsync(slow, slow.state, ".*.*.*x", { regex: true, signal: abort.signal });
		expect(during.error).toBe("search aborted");
		expect(performance.now() - started).toBeLessThan(400);
		await untilRegexScansAccepted();
	});
});

describe("readBranchPage", () => {
	const snapshot = fixture();

	function readAll(options: Parameters<typeof readBranchPage>[1]): ReadPageResult[] {
		const pages: ReadPageResult[] = [];
		let cursor: string | undefined;
		do {
			const page = readBranchPage(snapshot, { ...options, cursor });
			expect(page.error).toBeUndefined();
			pages.push(page);
			cursor = page.nextCursor;
		} while (cursor !== undefined && pages.length < 50);
		return pages;
	}

	test("pages through a giant entry with an intra-entry cursor and loses nothing", () => {
		const pages = readAll({ fromEntryId: "t2c", toEntryId: "t2c" });
		expect(pages.length).toBeGreaterThan(2);
		let rebuilt = "";
		for (const page of pages) {
			expect(page.text.length).toBeLessThanOrEqual(12_000);
			expect(page.entries).toHaveLength(1);
			const entry = page.entries[0]!;
			expect(entry).toMatchObject({ entryId: "t2c", turn: 2, role: "toolResult", totalChars: GIANT.length, startOffset: rebuilt.length });
			const slice = GIANT.slice(entry.startOffset, entry.endOffset);
			expect(page.text).toContain(slice);
			rebuilt += slice;
		}
		expect(rebuilt).toBe(GIANT);
		expect(pages[0]!.nextCursor).toMatch(/^\d+:[1-9]\d*$/);
		expect(pages[0]!.done).toBe(false);
		expect(pages.at(-1)!.done).toBe(true);
		expect(pages.at(-1)!.nextCursor).toBeUndefined();
	});

	test("caps a page at 40_000 characters however much is asked for", () => {
		const page = readBranchPage(snapshot, { fromEntryId: "t2c", maxChars: 1_000_000 });
		expect(page.text.length).toBeLessThanOrEqual(40_000);
		expect(page.text.length).toBeGreaterThan(30_000);
		expect(page.done).toBe(true);
	});

	test("selects by segment, by turn range and by entry range", () => {
		const bySegment = readAll({ segmentId: "L1-001" }).flatMap(page => page.entries.map(entry => entry.entryId));
		expect(bySegment).toEqual(["t1a", "t1b", "t1c", "t1d"]);
		const byTurn = readAll({ fromTurn: 3, toTurn: 3 }).flatMap(page => page.entries.map(entry => entry.entryId));
		expect(byTurn).toEqual(["t3a", "t3b", "t3c", "t3d"]);
		const byEntry = readBranchPage(snapshot, { fromEntryId: "t1c", toEntryId: "t1d" });
		expect(byEntry.entries.map(entry => entry.entryId)).toEqual(["t1c", "t1d"]);
		expect(byEntry.text).toContain("LEASE-EPOCH-442 in src/lease.ts");
		expect(byEntry.text).toContain("[t1d] turn 1 · assistant");
		expect(byEntry.done).toBe(true);
	});

	test("never reads outside the fenced region", () => {
		const text = readAll({ maxChars: 40_000 })
			.map(page => page.text)
			.join("\n");
		expect(text).toContain("CACHE-EPOCH-9912");
		expect(text).not.toContain("PRECLEAR-CANARY");
		expect(text).not.toContain("EXCLUDED-CANARY");
		expect(readBranchPage(snapshot, { fromEntryId: "x0a" }).error).toBeString();
	});

	test("does not split a surrogate pair across pages", () => {
		const emoji = buildActiveBranchSnapshot(turnEntries({ id: "e1", user: "🙂".repeat(900), answer: "ok" }, 0));
		let cursor: string | undefined;
		let rebuilt = "";
		do {
			const page = readBranchPage(emoji, { fromEntryId: "e1a", toEntryId: "e1a", cursor, maxChars: 500 });
			const entry = page.entries[0]!;
			const slice = "🙂".repeat(900).slice(entry.startOffset, entry.endOffset);
			expect(slice.length % 2).toBe(0);
			rebuilt += slice;
			cursor = page.nextCursor;
		} while (cursor !== undefined);
		expect(rebuilt).toBe("🙂".repeat(900));
	});

	test("reports unusable selections and cursors as errors", () => {
		expect(readBranchPage(snapshot, { segmentId: "L9-999" }).error).toContain("L9-999");
		expect(readBranchPage(snapshot, { fromEntryId: "nope" }).error).toContain("nope");
		expect(readBranchPage(snapshot, { cursor: "abc" }).error).toContain("cursor");
		expect(readBranchPage(snapshot, { segmentId: "L1-001", cursor: "9:0" }).error).toContain("outside");
		expect(readBranchPage(snapshot, { fromTurn: 3, toTurn: 2 }).error).toBeString();
	});
});

describe("formatTimelineReport", () => {
	test("maps Head, folded Middle, unfolded Middle and Tail", () => {
		const budgets: EffectiveBudgets = {
			windowTokens: 100_000,
			effectiveBudget: 100_000,
			fixedOverheadTokens: 9_000,
			headConvTargetTokens: 0,
			tailTargetTokens: 0,
			middleBudgetTokens: 20_000,
			softThresholdTokens: 70_000,
			autoThresholdTokens: 80_000,
			hardThresholdTokens: 90_000,
			targetTokens: 55_000,
		};
		const report = formatTimelineReport(fixture(), { budgets });
		expect(report).toContain("starts after reset_boundary rb");
		expect(report).toContain("L1-001 · L1 · turns 1–1");
		expect(report).toContain("1 segment(s), 120 tok of 20000 budget");
		expect(report).toMatch(/Unfolded Middle[^\n]*turn 2 /);
		expect(report).toMatch(/## Tail \(verbatim\)\nturn 3 /);
		expect(report).not.toContain("PRECLEAR-CANARY");
	});
});

describe("runParallelMemoryScouts", () => {
	interface ScoutCall {
		context: Context;
		options: SimpleStreamOptions;
		body: string;
	}

	function reply(text: string, extra: Partial<AssistantMessage> = {}): AssistantMessage {
		return { role: "assistant", content: [{ type: "text", text }], model: "scout-1", stopReason: "stop", timestamp: 0, ...extra } as AssistantMessage;
	}

	function scoutHarness(
		respond: (call: ScoutCall, index: number) => AssistantMessage | Promise<AssistantMessage>,
		/** Runs once a request is handed to the provider layer, before its dispatch gate. */
		onHandOver?: (index: number) => void,
	) {
		const calls: ScoutCall[] = [];
		// Mirrors the host: `beforeDispatch` runs last, and a throw there means nothing is sent.
		const completeFn: CompleteFn = async (_model, context, options) => {
			const call: ScoutCall = { context, options: options ?? {}, body: String(context.messages[0]!.content) };
			calls.push(call);
			onHandOver?.(calls.length - 1);
			options?.beforeDispatch?.();
			harness.dispatched++;
			return respond(call, calls.length - 1);
		};
		const options: ScoutOptions = { query: "Where is the lease epoch?", model: MODEL, apiKey: "scout-key", sessionId: "sess", isSecretsEnabled: () => false, completeFn };
		const harness = { calls, options, dispatched: 0 };
		return harness;
	}

	const none = '{"findings":[]}';

	test("fails closed when host secret obfuscation is on or the scout transport is unsupported", async () => {
		const h = scoutHarness(() => reply(none));
		const secrets = await runParallelMemoryScouts(fixture(), { ...h.options, isSecretsEnabled: () => true });
		expect(secrets.status).toBe("blocked");
		const cursor = await runParallelMemoryScouts(fixture(), { ...h.options, model: { ...MODEL, api: "cursor-agent", provider: "cursor" } as unknown as Model });
		expect(cursor.status).toBe("blocked");
		expect(h.calls).toHaveLength(0);
	});

	test("runs at most 8 tool-less scouts over disjoint chunks that together cover every entry once", async () => {
		const h = scoutHarness(() => reply(none));
		const snapshot = fixture();
		const report = await runParallelMemoryScouts(snapshot, { ...h.options, maxScouts: 20, maxEntryChars: 400 });
		expect(report.status).toBe("ok");
		expect(h.calls.length).toBeGreaterThan(1);
		expect(h.calls.length).toBeLessThanOrEqual(8);
		expect(report.scoutsRun).toBe(h.calls.length);
		const seen = h.calls.flatMap(call => [...call.body.matchAll(/<entry id="([^"]+)"/g)].map(match => match[1]));
		expect(seen.toSorted()).toEqual(snapshot.records.map(record => record.entryId).toSorted());
		expect(report.coverage).toEqual({ recordsTotal: 12, recordsScanned: 12, truncatedEntries: 1 });
		expect(report.reason).toContain("elided");
		for (const call of h.calls) {
			expect(call.context.tools).toEqual([]);
			expect(call.options.apiKey).toBe("scout-key");
			expect(call.options.sessionId).toStartWith("sess:autobio-scout:");
			expect(call.body).not.toContain("PRECLEAR-CANARY");
			expect(call.body).not.toContain("EXCLUDED-CANARY");
		}
		expect(new Set(h.calls.map(call => call.options.sessionId)).size).toBe(h.calls.length);
	});

	test("keeps only findings whose entry is in the scout's chunk and whose quote is verbatim", async () => {
		const h = scoutHarness(call =>
			call.body.includes('<entry id="t1d"')
				? reply(
						`Here you go:\n${JSON.stringify({
							findings: [
								{ entryId: "t1d", quote: "The Lease epoch is 442, kept in src/lease.ts.", relevance: " states the value " },
								{ entryId: "t1d", quote: "The Lease epoch\nis 442, kept in src/lease.ts.", relevance: "duplicate" },
								{ entryId: "t1d", quote: "The lease epoch is 443", relevance: "fabricated quote" },
								{ entryId: "t3d", quote: "CACHE-EPOCH-9912 is the tail needle.", relevance: "real text, but not this scout's chunk" },
								{ entryId: "zz9", quote: "LEASE-EPOCH-442", relevance: "invented id" },
								{ entryId: "t1c" },
							],
						})}`,
					)
				: reply(none),
		);
		const report = await runParallelMemoryScouts(fixture(), { ...h.options, maxScouts: 2 });
		expect(h.calls).toHaveLength(2);
		expect(h.calls.find(call => call.body.includes('<entry id="t1d"'))!.body).not.toContain('<entry id="t3d"');
		expect(report.status).toBe("ok");
		expect(report.findings).toEqual([
			{
				entryId: "t1d",
				turn: 1,
				timestamp: T0 + 60_000,
				role: "assistant",
				segmentId: "L1-001",
				quote: "The Lease epoch is 442, kept in src/lease.ts.",
				relevance: "states the value",
				chunkIndex: 0,
			},
		]);
		expect(report.droppedUnverified).toBe(4);
		expect(report.chunks[0]).toMatchObject({ status: "ok", findings: 1, droppedUnverified: 4, fromTurn: 1 });
	});

	test("reports a failed scout as partial coverage and keeps the others' findings", async () => {
		const h = scoutHarness(call => {
			if (call.body.includes('<entry id="t1d"')) throw new Error("503 overloaded");
			return reply(JSON.stringify({ findings: [{ entryId: "t3d", quote: "CACHE-EPOCH-9912", relevance: "tail needle" }] }));
		});
		const report = await runParallelMemoryScouts(fixture(), { ...h.options, maxScouts: 2 });
		expect(report.status).toBe("partial");
		expect(report.scoutsRun).toBe(2);
		expect(report.scoutsFailed).toBe(1);
		expect(report.chunks[0]).toMatchObject({ status: "error", error: "503 overloaded" });
		expect(report.findings.map(finding => finding.entryId)).toEqual(["t3d"]);
		expect(report.coverage.recordsScanned).toBeLessThan(report.coverage.recordsTotal);
		expect(report.reason).toContain("1 of 2 scout(s) failed");
	});

	test("counts unparseable and truncated replies as failed scouts", async () => {
		const h = scoutHarness((_call, index) => (index === 0 ? reply("I think it is in turn 1.") : reply('{"findings":[', { stopReason: "length" })));
		const report = await runParallelMemoryScouts(fixture(), { ...h.options, maxScouts: 2 });
		expect(report.status).toBe("error");
		expect(report.scoutsFailed).toBe(2);
		expect(report.findings).toEqual([]);
		expect(report.coverage.recordsScanned).toBe(0);
	});

	test("times a slow scout out and reports it", async () => {
		const h = scoutHarness(call => {
			const { promise, reject } = Promise.withResolvers<AssistantMessage>();
			call.options.signal!.addEventListener("abort", () => reject(new Error("aborted")));
			return promise;
		});
		const report = await runParallelMemoryScouts(fixture(), { ...h.options, maxScouts: 1, timeoutMs: 20 });
		expect(report.status).toBe("error");
		expect(report.chunks[0]!.status).toBe("timeout");
	});

	test("leaves entries unscanned, and says so, when the range exceeds the chunk bound", async () => {
		const h = scoutHarness(() => reply(none));
		const report = await runParallelMemoryScouts(fixture(), { ...h.options, maxScouts: 2, maxChunkChars: 300 });
		expect(report.status).toBe("partial");
		expect(h.calls).toHaveLength(2);
		expect(report.coverage.recordsScanned).toBeLessThan(report.coverage.recordsTotal);
		expect(report.reason).toContain("not scanned");
	});

	test("restricts scouts to the requested segment", async () => {
		const h = scoutHarness(() => reply(none));
		const report = await runParallelMemoryScouts(fixture(), { ...h.options, segmentId: "L1-001" });
		expect(report.coverage.recordsTotal).toBe(4);
		expect(h.calls.map(call => call.body).join("\n")).not.toContain("PORT-18443");
	});

	test("cancels every scout and returns no finding when secret obfuscation is turned on mid-flight", async () => {
		let secrets = false;
		const h = scoutHarness(() => {
			// The policy flips while the first scout's request is out; its reply cites real history.
			secrets = true;
			return reply(JSON.stringify({ findings: [{ entryId: "t1c", quote: "LEASE-EPOCH-442", relevance: "the value" }] }));
		});
		const report = await runParallelMemoryScouts(fixture(), { ...h.options, maxScouts: 2, isSecretsEnabled: () => secrets });
		expect(report.status).toBe("blocked");
		expect(report.reason).toContain("secrets.enabled");
		expect(report.findings).toEqual([]);
		// The second scout was never handed to the provider, and the first one's signal was cancelled.
		expect(h.calls).toHaveLength(1);
		expect(h.calls[0]!.options.signal!.aborted).toBe(true);
	});

	test("refuses at the dispatch gate when the policy flips after a request was handed over", async () => {
		let secrets = false;
		const h = scoutHarness(
			() => reply(none),
			() => {
				secrets = true;
			},
		);
		const report = await runParallelMemoryScouts(fixture(), { ...h.options, maxScouts: 2, isSecretsEnabled: () => secrets });
		expect(report.status).toBe("blocked");
		expect(report.findings).toEqual([]);
		expect(h.calls).toHaveLength(1);
		expect(h.dispatched).toBe(0);
	});

	test("grants reasoning headroom and sets disableReasoning on reasoning scout models", async () => {
		const reasoningScout = {
			id: "scout-r",
			provider: "opencode-go",
			api: "openai-completions",
			reasoning: true,
			contextWindow: 1_000_000,
			maxTokens: 32_000,
			thinking: { mode: "effort", efforts: ["low", "high"] },
		} as unknown as Model;
		const h = scoutHarness(() => reply(none));
		const report = await runParallelMemoryScouts(fixture(), { ...h.options, model: reasoningScout, maxScouts: 1 });
		expect(report.status).toBe("ok");
		expect(h.calls[0]!.options.disableReasoning).toBe(true);
		expect(h.calls[0]!.options.maxTokens!).toBeGreaterThan(10_000);
	});

	test("applies active readerModel CoT policy across search, read, and non-Claude scouts, and drops hidden or cross-gap quotes", async () => {
		const claudeReader = {
			id: "claude-opus-5-5",
			provider: "anthropic",
			api: "anthropic-messages",
			reasoning: true,
			contextWindow: 1_000_000,
			maxTokens: 128_000,
		} as unknown as Model;
		const deepseekScout = {
			id: "deepseek-v4.1-flash",
			provider: "opencode-go",
			api: "openai-completions",
			reasoning: true,
			contextWindow: 1_000_000,
			maxTokens: 32_000,
		} as unknown as Model;
		const iso = new Date(T0).toISOString();
		const snap = buildActiveBranchSnapshot(
			[
				{ type: "message", id: "u1", timestamp: iso, message: { role: "user", content: "Find needle", timestamp: T0 } },
				{
					type: "custom_message",
					id: "it1",
					timestamp: iso,
					customType: "interrupted-thinking",
					content: "INTERRUPTED-COT-LEAK",
					display: false,
				},
				{
					type: "message",
					id: "a1",
					timestamp: iso,
					message: {
						role: "assistant",
						content: [
							{ type: "text", text: "BLOCK-ONE-VISIBLE" },
							{ type: "text", text: "<think>SECOND-BLOCK-COT-LEAK</think>\nVERIFIED-NEEDLE-77" },
						],
						stopReason: "stop",
						timestamp: T0 + 1_000,
					},
				},
				{
					type: "branch_summary",
					id: "bs1",
					timestamp: iso,
					fromId: "u1",
					summary: "¶user: alpha\u2588¶think:SNAP-COT-LEAK\u2588¶ai: omega",
				},
				{
					type: "message",
					id: "a_refused",
					timestamp: iso,
					message: {
						role: "assistant",
						content: [{ type: "text", text: "REFUSED-PARTIAL-LEAK" }],
						stopReason: "error",
						errorMessage: "Refusal (reasoning_extraction): blocked by Terms of Service",
						stopDetails: { type: "refusal", category: "reasoning_extraction" },
						timestamp: T0 + 2_000,
					},
				},
			] as unknown as Parameters<typeof buildActiveBranchSnapshot>[0],
		);

		// 1. autobio_search with omitThinking hides interrupted-thinking, multi-block <think>, ¶think:, and refusals.
		for (const secret of ["INTERRUPTED-COT-LEAK", "SECOND-BLOCK-COT-LEAK", "SNAP-COT-LEAK", "REFUSED-PARTIAL-LEAK"]) {
			expect(searchBranchRecords(snap, { query: secret, omitThinking: true }).hits).toHaveLength(0);
			const rx = await searchBranchRecordsAsync(snap, snap.state, secret, { regex: true, omitThinking: true });
			expect(rx.hits).toHaveLength(0);
		}
		const visHit = searchBranchRecords(snap, { query: "VERIFIED-NEEDLE-77", omitThinking: true });
		expect(visHit.hits).toHaveLength(1);
		expect(visHit.hits[0]!.snippet).toContain("VERIFIED-NEEDLE-77");
		expect(visHit.hits[0]!.snippet).not.toContain("SECOND-BLOCK-COT-LEAK");

		// 2. autobio_read with omitThinking skips omitted entries cleanly (including trailing refused entry -> done=true).
		const page = readBranchPage(snap, { fromTurn: 1, toTurn: 10, omitThinking: true });
		expect(page.done).toBe(true);
		expect(page.nextCursor).toBeUndefined();
		expect(page.text).toContain("BLOCK-ONE-VISIBLE");
		expect(page.text).toContain("VERIFIED-NEEDLE-77");
		expect(page.text).not.toContain("INTERRUPTED-COT-LEAK");
		expect(page.text).not.toContain("SECOND-BLOCK-COT-LEAK");
		expect(page.text).not.toContain("SNAP-COT-LEAK");
		expect(page.text).not.toContain("REFUSED-PARTIAL-LEAK");

		// 3. Non-Claude scout serving a Claude readerModel MUST still omit hidden content and drop hidden or cross-gap quotes.
		const h = scoutHarness(() =>
			reply(
				JSON.stringify({
					findings: [
						{ entryId: "a1", quote: "SECOND-BLOCK-COT-LEAK", relevance: "hidden cot must be dropped" },
						{ entryId: "bs1", quote: "alpha\u2588¶ai: omega", relevance: "cross-gap stitched quote must be dropped" },
						{ entryId: "a1", quote: "VERIFIED-NEEDLE-77", relevance: "exact visible needle" },
					],
				}),
			),
		);
		const report = await runParallelMemoryScouts(snap, {
			...h.options,
			model: deepseekScout,
			readerModel: claudeReader,
			maxScouts: 1,
		});
		expect(report.status).toBe("ok");
		expect(report.coverage.recordsTotal).toBe(3);
		expect(report.coverage.recordsScanned).toBe(3);
		expect(report.droppedUnverified).toBe(2);
		expect(report.findings).toHaveLength(1);
		expect(report.findings[0]!.quote).toBe("VERIFIED-NEEDLE-77");
		const body = String(h.calls[0]!.context.messages[0]!.content);
		expect(body).not.toContain("INTERRUPTED-COT-LEAK");
		expect(body).not.toContain("SECOND-BLOCK-COT-LEAK");
		expect(body).not.toContain("SNAP-COT-LEAK");
		expect(body).not.toContain("REFUSED-PARTIAL-LEAK");
		expect(body).toContain("VERIFIED-NEEDLE-77");
	});
});
