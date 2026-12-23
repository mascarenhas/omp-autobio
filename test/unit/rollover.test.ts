import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, symlinkSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentMessage } from "@oh-my-pi/pi-agent-core";
import type { Api, AssistantMessage, Model } from "@oh-my-pi/pi-ai";
import { setContextHistoryIndex } from "@oh-my-pi/pi-ai/utils/block-symbols";
import { loadSessionFile } from "@oh-my-pi/pi-coding-agent/session/session-loader";
import { buildSessionContext, getRestorableSessionModels } from "@oh-my-pi/pi-coding-agent/session/session-context";
import { lastModelChangeRole, SessionManager } from "@oh-my-pi/pi-coding-agent/session/session-manager";
import type { SessionEntry } from "@oh-my-pi/pi-coding-agent/session/session-entries";
import { getLatestTodoPhasesFromEntries, USER_TODO_EDIT_CUSTOM_TYPE } from "@oh-my-pi/pi-coding-agent/tools/todo";
import { compileContextView } from "../../src/align.ts";
import { ArchiveCache, buildRetrievalSnapshot, formatMissingArchivesWarning } from "../../src/archive.ts";
import {
	type BranchEntryLike,
	buildActiveBranchSnapshot,
	createEmptyAutobioState,
	isValidAutobioState,
} from "../../src/branch.ts";
import { DEFAULT_PROFILE_CONFIG } from "../../src/config.ts";
import { AUTOBIO_PIN_CUSTOM_TYPE, CONFIG_ENTRY_TYPE, STATE_ENTRY_TYPE } from "../../src/env.ts";
import { SingleFlightFoldController } from "../../src/fold.ts";
import { runRangeSummary } from "../../src/merge.ts";
import { formatTimelineReport, readBranchPage, runParallelMemoryScouts, searchBranchRecords } from "../../src/retrieval.ts";
import { artifactsDirForSessionFile, buildRolledOverSession, cleanupUnadoptedRollover, writeRolledOverSessionFile } from "../../src/rollover.ts";
import type { AutobioStateV1, FoldSegment } from "../../src/types.ts";

const MODEL = {
	id: "claude-sonnet-4-5",
	name: "Claude Sonnet 4.5",
	api: "anthropic-messages",
	provider: "anthropic",
	baseUrl: "https://example.invalid",
	reasoning: true,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 200_000,
	maxTokens: 16_384,
} as unknown as Model<Api>;

const tempDirs: string[] = [];
function makeTmpDir(): string {
	const dir = mkdtempSync(join(tmpdir(), "omp-autobio-rollover-"));
	tempDirs.push(dir);
	return dir;
}

/**
 * A real host session in `dir`. Never `SessionManager.create`: it has no `suppressBreadcrumb`, so it would
 * overwrite the developer's own `omp --continue` breadcrumb for this terminal.
 */
function openEmptySession(dir: string): Promise<SessionManager> {
	const file = join(dir, "2026-12-22T00-00-00-000Z_source.jsonl");
	writeSessionJsonl(file, "source", dir, []);
	return SessionManager.open(file, undefined, undefined, {
		throwIfMissing: true,
		initialCwd: dir,
		suppressBreadcrumb: true,
	});
}

afterEach(() => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop()!;
		try {
			rmSync(dir, { recursive: true, force: true });
		} catch {}
	}
});

function makeTurnEntries(
	turnNum: number,
	userText: string,
	assistantText: string,
	options: { signedThinking?: string; costTotal?: number } = {},
): Array<Record<string, unknown> & BranchEntryLike> {
	const baseTs = Date.UTC(2026, 11, 6, 0, turnNum, 0);
	const uId = `u${turnNum}`;
	const aId = `a${turnNum}`;
	const content: Array<Record<string, unknown>> = [];
	if (options.signedThinking) {
		content.push({
			type: "thinking",
			thinking: options.signedThinking,
			thinkingSignature: `sig-${turnNum}`,
		});
	}
	content.push({ type: "text", text: assistantText });
	const cost = options.costTotal ?? 0.0123;
	return [
		{
			type: "message",
			id: uId,
			parentId: null,
			timestamp: new Date(baseTs).toISOString(),
			message: { role: "user", content: userText, timestamp: baseTs },
		},
		{
			type: "message",
			id: aId,
			parentId: uId,
			timestamp: new Date(baseTs + 1000).toISOString(),
			message: {
				role: "assistant",
				content,
				api: MODEL.api,
				provider: MODEL.provider,
				model: MODEL.id,
				usage: {
					input: 500,
					output: 120,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 620,
					cost: { input: cost / 2, output: cost / 2, cacheRead: 0, cacheWrite: 0, total: cost },
				},
				stopReason: "stop",
				timestamp: baseTs + 1000,
			},
		},
	];
}

function linkLinear(entries: Array<Record<string, unknown> & BranchEntryLike>): Array<Record<string, unknown> & BranchEntryLike> {
	let prev: string | null = null;
	return entries.map(entry => {
		const copy = { ...entry, parentId: prev };
		prev = entry.id;
		return copy;
	});
}

function writeSessionJsonl(
	filePath: string,
	sessionId: string,
	cwd: string,
	entries: readonly (Record<string, unknown> & BranchEntryLike)[],
	parentSession?: string,
): void {
	const header = {
		type: "session",
		version: 3,
		id: sessionId,
		timestamp: "2026-12-06T00:00:00.000Z",
		cwd,
		title: "Rollover Test Session",
		...(parentSession ? { parentSession } : {}),
	};
	const lines = [JSON.stringify(header), ...entries.map(e => JSON.stringify(e))];
	writeFileSync(filePath, `${lines.join("\n")}\n`, "utf8");
}

function fakeAssistant(text: string): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		api: MODEL.api,
		provider: MODEL.provider,
		model: MODEL.id,
		usage: { input: 100, output: 40, cacheRead: 0, cacheWrite: 0, totalTokens: 140, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
		stopReason: "stop",
		timestamp: Date.now(),
	};
}

function makeSegment(id: string, level: number, startEntryId: string, endEntryId: string, startTurn: number, endTurn: number, summary: string): FoldSegment {
	return {
		id,
		level,
		startEntryId,
		endEntryId,
		startTurn,
		endTurn,
		startTimestamp: Date.UTC(2026, 11, 6, 0, startTurn, 0),
		endTimestamp: Date.UTC(2026, 11, 6, 0, endTurn, 1),
		rawTokens: 900,
		summaryTokens: 90,
		toolsUsed: ["read"],
		authoredByModel: `${MODEL.provider}/${MODEL.id}`,
		summary,
		createdAt: Date.UTC(2026, 11, 6, 1, 0, 0),
	};
}

describe("rollover & archiveChain", () => {
	test("single rollover archives folded spans, keeps Tail with zeroed cost and scrubbed thinking, and preserves global turn numbers", async () => {
		const dir = makeTmpDir();
		const s1File = join(dir, "2026-12-06T00-00-00-000Z_session-1.jsonl");
		const entries = linkLinear([
			{
				type: "model_change",
				id: "mc1",
				parentId: null,
				timestamp: "2026-12-06T00:00:01.000Z",
				provider: MODEL.provider,
				modelId: MODEL.id,
			},
			{
				type: "thinking_level_change",
				id: "tl1",
				parentId: null,
				timestamp: "2026-12-06T00:00:02.000Z",
				thinkingLevel: "high",
			},
			{
				type: "custom",
				id: "cfg1",
				parentId: null,
				timestamp: "2026-12-06T00:00:03.000Z",
				customType: CONFIG_ENTRY_TYPE,
				data: { version: 1, enabled: true, agentProfile: { name: "orion", path: "/tmp/orion.md" } },
			},
			...makeTurnEntries(1, "Alpha turn with NEEDLE-S1-T1.", "Ack alpha."),
			...makeTurnEntries(2, "Beta turn with NEEDLE-S1-T2.", "Ack beta."),
			...makeTurnEntries(3, "Gamma turn with NEEDLE-S1-T3.", "Ack gamma."),
			...makeTurnEntries(4, "Delta turn with NEEDLE-S1-T4.", "Ack delta."),
			...makeTurnEntries(5, "Tail turn 5.", "Reply 5.", { signedThinking: "Pre-rollover signed thought", costTotal: 0.42 }),
			...makeTurnEntries(6, "Tail turn 6.", "Reply 6.", { costTotal: 0.31 }),
		]);

		const state1: AutobioStateV1 = {
			...createEmptyAutobioState(),
			segments: [
				makeSegment("L1-001", 1, "u1", "a2", 1, 2, "I handled alpha and beta."),
				makeSegment("L1-002", 1, "u3", "a4", 3, 4, "I handled gamma and delta."),
			],
			nextSeq: 3,
			commitLeafEntryId: "a6",
			prefixCommitLeafEntryId: "a4",
			prefixGeneration: 2,
			stats: { foldCount: 2, halvingCount: 0, lastFoldAt: 1000, lastFoldTokensBefore: 5000, lastFoldTokensAfter: 1200 },
		};
		const s1Branch = linkLinear([
			...entries,
			{
				type: "custom",
				id: "st1",
				parentId: null,
				timestamp: "2026-12-06T00:10:00.000Z",
				customType: STATE_ENTRY_TYPE,
				data: state1,
			},
		]);
		writeSessionJsonl(s1File, "session-1", dir, s1Branch);
		const s1BeforeBytes = readFileSync(s1File);

		const snap1 = buildActiveBranchSnapshot(s1Branch, MODEL);
		const built = buildRolledOverSession({
			sessionId: "session-1",
			sessionFile: s1File,
			cwd: dir,
			title: "Rollover Test Session",
			branch: s1Branch,
			snapshot: snap1,
			now: () => Date.UTC(2026, 11, 6, 2, 0, 0),
		});
		const sizes = writeRolledOverSessionFile(built);

		// Source file untouched; new file is owner-only 0600 and much smaller.
		expect(readFileSync(s1File).equals(s1BeforeBytes)).toBe(true);
		expect(statSync(built.newSessionFile).mode & 0o777).toBe(0o600);
		expect(sizes.newBytes).toBeLessThan(sizes.oldBytes);
		expect(built.header.parentSession).toBe(s1File);
		expect(built.header.inheritedThroughEntryId).toBe("a6");
		expect(built.stats.newlyArchivedTurns).toBe(4);
		expect(built.stats.keptTurnCount).toBe(2);
		expect(built.stats.archiveCount).toBe(1);

		// Reload the written JSONL via omp's real loadSessionFile!
		const loaded = await loadSessionFile(built.newSessionFile, undefined, { throwIfMissing: true });
		const s2Entries = loaded.entries.filter(e => (e.type as string) !== "session" && (e.type as string) !== "title") as unknown as BranchEntryLike[];
		const snap2 = buildActiveBranchSnapshot(s2Entries, MODEL);

		expect(snap2.sessionConfigEntry?.agentProfile?.name).toBe("orion");
		expect(snap2.turns.map(t => t.turn)).toEqual([5, 6]);
		expect(snap2.state.prefixGeneration).toBe(3);
		expect(snap2.state.anchorFenceEntryId).toBe("a6");
		expect(snap2.state.prefixCommitLeafEntryId).toBe("a6");
		expect(snap2.state.segments.length).toBe(2);
		expect(snap2.state.segments.every(s => s.archived === true && typeof s.anchorEntryId === "string")).toBe(true);
		expect(snap2.state.archiveChain).toEqual([
			{
				sessionId: "session-1",
				sessionFile: s1File,
				leafEntryId: "st1",
				activeStartEntryId: "mc1",
				spans: [{ startEntryId: "u1", endEntryId: "a4", startTurn: 1, endTurn: 4 }],
				rolledAt: Date.UTC(2026, 11, 6, 2, 0, 0),
			},
		]);

		// Copied Tail messages have zeroed billing cost.
		const a5Record = snap2.records.find(r => r.entryId === "a5")!;
		expect(((a5Record.message as AssistantMessage).usage.cost as { total: number }).total).toBe(0);

		// compileContextView emits both archived memory blocks before Tail and scrubs pre-rollover signed thinking!
		const reqMsgs = snap2.records.map(r => r.message as AgentMessage);
		const compiled = compileContextView({ messages: reqMsgs, snapshot: snap2, model: MODEL });
		expect(compiled.changed).toBe(true);
		expect(compiled.replacedSegmentIds).toEqual(["L1-001", "L1-002"]);
		expect(compiled.scrubbedAssistants).toBe(1);
		expect(compiled.messages!.length).toBe(6); // 2 memory blocks + 4 Tail messages
		expect(String((compiled.messages![0] as { content: unknown }).content)).toContain("L1-001");
		expect(String((compiled.messages![1] as { content: unknown }).content)).toContain("L1-002");
		const scrubbedA5 = compiled.messages![3] as AssistantMessage;
		expect(scrubbedA5.content.some(b => b.type === "thinking")).toBe(false);

		// Retrieval seamlessly spans S1 archive + S2 live Tail.
		const cache = new ArchiveCache();
		const { snapshot: fullSnap, missingArchives } = await buildRetrievalSnapshot(snap2, cache, {}, { liveSessionFile: built.newSessionFile });
		expect(missingArchives).toEqual([]);
		expect(fullSnap.turns.map(t => t.turn)).toEqual([1, 2, 3, 4, 5, 6]);

		const searchRes = searchBranchRecords(fullSnap, { query: "NEEDLE-S1-T3" });
		expect(searchRes.hits).toHaveLength(1);
		expect(searchRes.hits[0]!.entryId).toBe("u3");
		expect(searchRes.hits[0]!.turn).toBe(3);
		expect(searchRes.hits[0]!.segmentId).toBe("L1-002");

		const readRes = readBranchPage(fullSnap, { segmentId: "L1-001" });
		expect(readRes.error).toBeUndefined();
		expect(readRes.text).toContain("NEEDLE-S1-T1");
		expect(readRes.text).toContain("NEEDLE-S1-T2");
		expect(readRes.text).not.toContain("NEEDLE-S1-T3");

		// Timeline displays archived segments + archive chain clearly.
		const timeline = formatTimelineReport(snap2, { model: MODEL });
		expect(timeline).toContain("4 archived turns across 1 rolled-over session(s)");
		expect(timeline).toContain("Archive chain: session-1 (turns 1–4)");
		expect(timeline).toContain("entries u1..a2 (archived)");
	});

	test("preserves locked Head, pinned fold barriers, inherited native compaction summary, and merge range over archived post-pin segments", async () => {
		const dir = makeTmpDir();
		const s1File = join(dir, "2026-12-06T00-00-00-000Z_session-pin.jsonl");
		const compactionEntry: Record<string, unknown> & BranchEntryLike = {
			type: "compaction",
			id: "cmp0",
			parentId: null,
			timestamp: "2026-12-06T00:00:00.500Z",
			summary: "Earlier pre-autobio native summary.",
			firstKeptEntryId: "u1",
			tokensBefore: 12000,
		};
		const pinEntry: Record<string, unknown> & BranchEntryLike = {
			type: "custom_message",
			id: "pin5",
			parentId: null,
			timestamp: "2026-12-06T00:05:00.000Z",
			customType: AUTOBIO_PIN_CUSTOM_TYPE,
			content: "Fork branch marker: explorer",
			display: true,
			details: { label: "fork:explorer" },
		};
		const baseEntries = linkLinear([
			...makeTurnEntries(0, "Pre-compaction turn 0.", "Pre-compaction reply 0."),
			...makeTurnEntries(1, "Locked head turn 1.", "Head reply 1."),
			compactionEntry,
			...makeTurnEntries(2, "Pre-pin folded turn 2: PREPIN-222.", "Pre-pin reply 2."),
			...makeTurnEntries(3, "Pre-pin folded turn 3: PREPIN-333.", "Pre-pin reply 3."),
			pinEntry, // Turn 4 (pinned)
			...makeTurnEntries(5, "Post-pin folded turn 5: POSTPIN-555.", "Post-pin reply 5."),
			...makeTurnEntries(6, "Post-pin folded turn 6: POSTPIN-666.", "Post-pin reply 6."),
			...makeTurnEntries(7, "Tail turn 7.", "Tail reply 7."),
		]);
		const state1: AutobioStateV1 = {
			...createEmptyAutobioState(),
			headEndEntryId: "a1",
			segments: [
				makeSegment("L1-001", 1, "u2", "a3", 2, 3, "Pre-pin work summary."),
				makeSegment("L1-002", 1, "u5", "a6", 5, 6, "Post-pin fork discovery summary."),
			],
			nextSeq: 3,
			commitLeafEntryId: "a7",
			prefixGeneration: 1,
		};
		const s1Branch = linkLinear([
			...baseEntries,
			{
				type: "custom",
				id: "st1",
				parentId: null,
				timestamp: "2026-12-06T00:10:00.000Z",
				customType: STATE_ENTRY_TYPE,
				data: state1,
			},
		]);
		writeSessionJsonl(s1File, "session-pin", dir, s1Branch);

		const snap1 = buildActiveBranchSnapshot(s1Branch, MODEL);
		expect(snap1.turns.map(t => t.turn)).toEqual([1, 2, 3, 4, 5, 6, 7]);

		const built = buildRolledOverSession({
			sessionId: "session-pin",
			sessionFile: s1File,
			cwd: dir,
			branch: s1Branch,
			snapshot: snap1,
		});
		writeRolledOverSessionFile(built);

		const snap2 = buildActiveBranchSnapshot(built.entries as unknown as BranchEntryLike[], MODEL);
		expect(snap2.state.headEndEntryId).toBe("a1");
		expect(snap2.state.inheritedCompactionSummary?.summary).toBe("Earlier pre-autobio native summary.");
		expect(snap2.compactionSummaryTokens).toBeGreaterThan(0);
		expect(snap2.turns.map(t => t.turn)).toEqual([1, 4, 7]);
		expect(snap2.archiveAnchors?.length).toBe(2);
		expect(snap2.state.archiveChain?.[0]?.spans).toEqual([
			{ startEntryId: "u2", endEntryId: "a3", startTurn: 2, endTurn: 3 },
			{ startEntryId: "u5", endEntryId: "a6", startTurn: 5, endTurn: 6 },
		]);

		// Compiled request order: compactionSummary -> Head (turn 1) -> L1-001 -> pin (turn 4) -> L1-002 -> Tail (turn 7).
		const compiled = compileContextView({
			messages: snap2.records.map(r => r.message as AgentMessage),
			snapshot: snap2,
			model: MODEL,
		});
		expect(compiled.changed).toBe(true);
		const rolesAndTags = compiled.messages!.map(m => {
			if (m.role === "compactionSummary") return "compactionSummary";
			const rawContent = "content" in m ? m.content : "";
			const txt =
				typeof rawContent === "string"
					? rawContent
					: Array.isArray(rawContent)
						? rawContent.map((b: unknown) => (b && typeof b === "object" && "text" in b ? String((b as { text: unknown }).text) : "")).join("")
						: "";
			if (txt.includes("L1-001")) return "L1-001";
			if (txt.includes("L1-002")) return "L1-002";
			if (txt.includes("Fork branch marker")) return "pin";
			if (txt.includes("Locked head")) return "head-u";
			if (txt.includes("Head reply")) return "head-a";
			if (txt.includes("Tail turn 7")) return "tail-u";
			if (txt.includes("Tail reply 7")) return "tail-a";
			return m.role;
		});
		expect(rolesAndTags).toEqual(["compactionSummary", "head-u", "head-a", "L1-001", "pin", "L1-002", "tail-u", "tail-a"]);

		// runRangeSummary from pin5..a7 includes archived post-pin L1-002 + Tail turn 7.
		const mergeRes = await runRangeSummary({
			sessionId: built.newSessionId,
			sessionGeneration: 1,
			getSessionGeneration: () => 1,
			getModel: () => MODEL,
			getSnapshot: () => snap2,
			config: DEFAULT_PROFILE_CONFIG,
			budgets: {
				windowTokens: 200_000,
				effectiveBudget: 20_000,
				fixedOverheadTokens: 1_000,
				headConvTargetTokens: 0,
				middleBudgetTokens: 8_000,
				tailTargetTokens: 1_000,
				targetTokens: 9_000,
				softThresholdTokens: 10_000,
				autoThresholdTokens: 15_000,
				hardThresholdTokens: 17_000,
			},
			isSecretsEnabled: () => false,
			getApiKeyResolver: () => "test-key",
			options: { fromEntryId: "pin5", toEntryId: "a7", budgetTokens: 500 },
			completeFn: async () => fakeAssistant("I explored the fork and verified post-pin work."),
		});
		expect(mergeRes.status).toBe("ok");
		if (mergeRes.status === "ok") {
			expect(mergeRes.segmentIdsIncluded).toEqual(["L1-002"]);
			expect(mergeRes.verbatimTurnsIncluded).toBe(1);
		}
	});

	test("multi-hop rollover (S1 -> S2 -> S3) + Stage 2 halving across archived & live segments + lazy/fail-explicit archive retrieval", async () => {
		const dir = makeTmpDir();
		// --- Session 1: turns 1..4 folded into L1-001, turns 5..6 verbatim Tail ---
		const s1File = join(dir, "2026-12-06T00-00-00-000Z_s1.jsonl");
		const s1Base = linkLinear([
			...makeTurnEntries(1, "S1 turn 1 with S1-ALPHA-101.", "S1 reply 1."),
			...makeTurnEntries(2, "S1 turn 2 with S1-BETA-202.", "S1 reply 2."),
			...makeTurnEntries(3, "S1 turn 3.", "S1 reply 3."),
			...makeTurnEntries(4, "S1 turn 4.", "S1 reply 4."),
			...makeTurnEntries(5, `S1 Tail turn 5 with S2-GAMMA-505. ${"detail ".repeat(35)}`, `S1 reply 5. ${"note ".repeat(30)}`),
			...makeTurnEntries(6, `S1 Tail turn 6. ${"detail ".repeat(35)}`, `S1 reply 6. ${"note ".repeat(30)}`),
		]);
		const s1State: AutobioStateV1 = {
			...createEmptyAutobioState(),
			segments: [makeSegment("L1-001", 1, "u1", "a4", 1, 4, "S1 memory covering turns 1-4.".repeat(12))],
			nextSeq: 2,
			commitLeafEntryId: "a6",
			prefixGeneration: 1,
		};
		const s1Branch = linkLinear([
			...s1Base,
			{ type: "custom", id: "st-s1", parentId: null, timestamp: "2026-12-06T00:10:00.000Z", customType: STATE_ENTRY_TYPE, data: s1State },
		]);
		writeSessionJsonl(s1File, "s1", dir, s1Branch);

		const roll1 = buildRolledOverSession({
			sessionId: "s1",
			sessionFile: s1File,
			cwd: dir,
			branch: s1Branch,
			snapshot: buildActiveBranchSnapshot(s1Branch, MODEL),
			now: () => Date.UTC(2026, 11, 6, 1, 0, 0),
		});
		writeRolledOverSessionFile(roll1);

		// --- Session 2: append turns 7..10, fold turns 5..8 into live L1-002, then halve L1-001 (archived) + L1-002 (live) -> hybrid L2-003 ---
		const s2Extra = [
			...makeTurnEntries(7, `S2 turn 7 with S2-DELTA-707. ${"detail ".repeat(35)}`, `S2 reply 7. ${"note ".repeat(30)}`),
			...makeTurnEntries(8, `S2 turn 8. ${"detail ".repeat(35)}`, `S2 reply 8. ${"note ".repeat(30)}`),
			...makeTurnEntries(9, `S2 Tail turn 9 with S3-EPSILON-909. ${"detail ".repeat(35)}`, `S2 reply 9. ${"note ".repeat(30)}`),
			...makeTurnEntries(10, `S2 Tail turn 10. ${"detail ".repeat(35)}`, `S2 reply 10. ${"note ".repeat(30)}`),
		];
		const s2BranchBeforeFold = linkLinear([...(roll1.entries as unknown as Array<Record<string, unknown> & BranchEntryLike>), ...s2Extra]);
		const snap2Pre = buildActiveBranchSnapshot(s2BranchBeforeFold, MODEL);
		expect(snap2Pre.turns.map(t => t.turn)).toEqual([5, 6, 7, 8, 9, 10]);

		// Force a fold that folds turns 5..8 into L1-002 AND immediately triggers Stage 2 halving with tight middleBudgetTokens!
		const foldCtrl = new SingleFlightFoldController();
		const foldRes = await foldCtrl.runImmediate({
			sessionId: roll1.newSessionId,
			sessionGeneration: 1,
			getSessionGeneration: () => 1,
			getSnapshot: () => snap2Pre,
			getModel: () => MODEL,
			getApiKeyResolver: () => "test-key",
			isSecretsEnabled: () => false,
			config: { ...DEFAULT_PROFILE_CONFIG, minSummaryTokens: 20, maxHalvingSteps: 2 },
			budgets: {
				windowTokens: 200_000,
				effectiveBudget: 20_000,
				fixedOverheadTokens: 1_000,
				headConvTargetTokens: 0,
				middleBudgetTokens: 80, // tiny so L1-001 (archived) + L1-002 (live) halve together!
				tailTargetTokens: 260, // keeps turns 9..10 verbatim while folding turns 5..8 into L1-002
				softThresholdTokens: 100,
				autoThresholdTokens: 150,
				hardThresholdTokens: 180,
				targetTokens: 140,
			},
			completeFn: async () => fakeAssistant("Concise unified memory."),
		});
		expect(foldRes.status).toBe("folded");
		expect(foldRes.state).toBeDefined();
		const s2HybridState = foldRes.state!;
		expect(s2HybridState.segments).toHaveLength(1);
		const hybridSeg = s2HybridState.segments[0]!;
		expect(hybridSeg.level).toBe(2);
		expect(hybridSeg.archived).toBeUndefined();
		expect(hybridSeg.archivedStartEntryId).toBe("u1");
		expect(hybridSeg.startEntryId).toBe("u5");
		expect(hybridSeg.endEntryId).toBe("a8");
		expect(hybridSeg.startTurn).toBe(1);
		expect(hybridSeg.endTurn).toBe(8);
		expect(isValidAutobioState(s2HybridState, snap2Pre.entryIndexById, snap2Pre.turns)).toBe(true);

		const s2Branch = linkLinear([
			...s2BranchBeforeFold,
			{ type: "custom", id: "st-s2", parentId: null, timestamp: "2026-12-06T01:30:00.000Z", customType: STATE_ENTRY_TYPE, data: s2HybridState },
		]);
		writeSessionJsonl(roll1.newSessionFile, roll1.newSessionId, dir, s2Branch, s1File);
		const snap2Hybrid = buildActiveBranchSnapshot(s2Branch, MODEL);

		// Hybrid segment retrieval on S2 loads S1 + combines with S2 live turns!
		const cache = new ArchiveCache();
		const hybridRet = await buildRetrievalSnapshot(snap2Hybrid, cache, { segmentId: hybridSeg.id }, { liveSessionFile: roll1.newSessionFile });
		expect(hybridRet.missingArchives).toEqual([]);
		const hybridPage = readBranchPage(hybridRet.snapshot, { segmentId: hybridSeg.id });
		expect(hybridPage.text).toContain("S1-ALPHA-101");
		expect(hybridPage.text).toContain("S2-GAMMA-505");
		expect(hybridPage.text).toContain("S2-DELTA-707");

		// --- Session 3: second rollover archives S2's live span 5..8 while preserving S1's span 1..4 ---
		const roll2 = buildRolledOverSession({
			sessionId: roll1.newSessionId,
			sessionFile: roll1.newSessionFile,
			cwd: dir,
			branch: s2Branch,
			snapshot: snap2Hybrid,
			now: () => Date.UTC(2026, 11, 6, 2, 0, 0),
		});
		writeRolledOverSessionFile(roll2);
		const snap3 = buildActiveBranchSnapshot(roll2.entries as unknown as BranchEntryLike[], MODEL);

		expect(snap3.turns.map(t => t.turn)).toEqual([9, 10]);
		expect(snap3.state.archiveChain).toHaveLength(2);
		expect(snap3.state.archiveChain![0]!.spans).toEqual([{ startEntryId: "u1", endEntryId: "a4", startTurn: 1, endTurn: 4 }]);
		expect(snap3.state.archiveChain![1]!.spans).toEqual([{ startEntryId: "u5", endEntryId: "a8", startTurn: 5, endTurn: 8 }]);
		expect(snap3.state.segments[0]!.archived).toBe(true);
		expect(snap3.state.segments[0]!.startEntryId).toBe("u1");
		expect(snap3.state.segments[0]!.endEntryId).toBe("a8");
		expect(snap3.state.segments[0]!.archivedStartEntryId).toBeUndefined();

		// Retrieval on S3 spans S1 + S2 + S3 seamlessly (search, read, and scouts)!
		const fullS3 = await buildRetrievalSnapshot(snap3, cache, {}, { liveSessionFile: roll2.newSessionFile });
		expect(fullS3.missingArchives).toEqual([]);
		expect(fullS3.snapshot.turns.map(t => t.turn)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
		expect(searchBranchRecords(fullS3.snapshot, { query: "S1-BETA-202" }).hits[0]?.turn).toBe(2);
		expect(searchBranchRecords(fullS3.snapshot, { query: "S2-DELTA-707" }).hits[0]?.turn).toBe(7);
		expect(searchBranchRecords(fullS3.snapshot, { query: "S3-EPSILON-909" }).hits[0]?.turn).toBe(9);

		const scoutReport = await runParallelMemoryScouts(fullS3.snapshot, {
			query: "Find S1-ALPHA-101",
			model: MODEL,
			apiKey: "test-key",
			sessionId: roll2.newSessionId,
			isSecretsEnabled: () => false,
			maxScouts: 2,
			fromTurn: 1,
			toTurn: 4,
			completeFn: async () =>
				fakeAssistant(
					JSON.stringify({
						findings: [{ entryId: "u1", quote: "S1 turn 1 with S1-ALPHA-101.", relevance: "exact hit" }],
					}),
				),
		});
		expect(scoutReport.status).toBe("ok");
		expect(scoutReport.findings).toHaveLength(1);
		expect(scoutReport.findings[0]!.entryId).toBe("u1");

		// Lazy loading & fail-explicit missing archive: delete S1 file, clear cache.
		unlinkSync(s1File);
		cache.clear();

		// Querying live turns 9..10 does NOT touch S1 and reports zero missing archives!
		const liveOnly = await buildRetrievalSnapshot(snap3, cache, { fromTurn: 9, toTurn: 10 }, { liveSessionFile: roll2.newSessionFile });
		expect(liveOnly.missingArchives).toEqual([]);
		expect(liveOnly.snapshot).toBe(snap3);

		// Querying across all turns reports S1 explicitly as missing while still returning S2 + S3!
		const degraded = await buildRetrievalSnapshot(snap3, cache, {}, { liveSessionFile: roll2.newSessionFile });
		expect(degraded.missingArchives).toHaveLength(1);
		expect(degraded.missingArchives[0]!.sessionId).toBe("s1");
		expect(formatMissingArchivesWarning(degraded.missingArchives)).toContain("turns 1–4");
		expect(searchBranchRecords(degraded.snapshot, { query: "S2-DELTA-707" }).hits).toHaveLength(1);
		expect(searchBranchRecords(degraded.snapshot, { query: "S3-EPSILON-909" }).hits).toHaveLength(1);
	});

	test("hybrid L2 range disclosure fence in merge.ts: explicit range starting at live u3 does not disclose archived turns 1-2", async () => {
		const dir = makeTmpDir();
		const s1File = join(dir, "2026-12-06T00-00-00-000Z_fence-s1.jsonl");
		const s1Base = linkLinear([
			...makeTurnEntries(1, "SECRET-PRE-RANGE-TURN-1.", "Reply 1."),
			...makeTurnEntries(2, "SECRET-PRE-RANGE-TURN-2.", "Reply 2."),
			...makeTurnEntries(3, `Tail turn 3. ${"detail ".repeat(35)}`, `Reply 3. ${"note ".repeat(30)}`),
			...makeTurnEntries(4, `Tail turn 4. ${"detail ".repeat(35)}`, `Reply 4. ${"note ".repeat(30)}`),
		]);
		const s1State: AutobioStateV1 = {
			...createEmptyAutobioState(),
			segments: [makeSegment("L1-001", 1, "u1", "a2", 1, 2, "SECRET-ARCHIVED-SUMMARY of turns 1-2. ".repeat(14))],
			nextSeq: 2,
			commitLeafEntryId: "a4",
			prefixGeneration: 1,
		};
		const s1Branch = linkLinear([
			...s1Base,
			{ type: "custom", id: "st-f1", parentId: null, timestamp: "2026-12-06T00:10:00.000Z", customType: STATE_ENTRY_TYPE, data: s1State },
		]);
		writeSessionJsonl(s1File, "fence-s1", dir, s1Branch);
		const roll1 = buildRolledOverSession({
			sessionId: "fence-s1",
			sessionFile: s1File,
			cwd: dir,
			branch: s1Branch,
			snapshot: buildActiveBranchSnapshot(s1Branch, MODEL),
		});
		writeRolledOverSessionFile(roll1);
		const s2Extra = [
			...makeTurnEntries(5, `Live turn 5. ${"detail ".repeat(35)}`, `Reply 5. ${"note ".repeat(30)}`),
			...makeTurnEntries(6, `Live turn 6. ${"detail ".repeat(35)}`, `Reply 6. ${"note ".repeat(30)}`),
			...makeTurnEntries(7, `Live turn 7. ${"detail ".repeat(35)}`, `Reply 7. ${"note ".repeat(30)}`),
			...makeTurnEntries(8, `Live turn 8. ${"detail ".repeat(35)}`, `Reply 8. ${"note ".repeat(30)}`),
		];
		const s2Pre = linkLinear([...(roll1.entries as unknown as Array<Record<string, unknown> & BranchEntryLike>), ...s2Extra]);
		const snap2Pre = buildActiveBranchSnapshot(s2Pre, MODEL);
		const foldRes = await new SingleFlightFoldController().runImmediate({
			sessionId: roll1.newSessionId,
			sessionGeneration: 1,
			getSessionGeneration: () => 1,
			getSnapshot: () => snap2Pre,
			getModel: () => MODEL,
			getApiKeyResolver: () => "test-key",
			isSecretsEnabled: () => false,
			config: { ...DEFAULT_PROFILE_CONFIG, minSummaryTokens: 20, maxHalvingSteps: 2 },
			budgets: {
				windowTokens: 200_000,
				effectiveBudget: 20_000,
				fixedOverheadTokens: 1_000,
				headConvTargetTokens: 0,
				middleBudgetTokens: 80,
				tailTargetTokens: 260,
				targetTokens: 140,
				softThresholdTokens: 100,
				autoThresholdTokens: 150,
				hardThresholdTokens: 180,
			},
			completeFn: async () => fakeAssistant("HYBRID-L2-WITH-SECRET-PRE-RANGE-TURN-1."),
		});
		expect(foldRes.status).toBe("folded");
		const s2Branch = linkLinear([
			...s2Pre,
			{ type: "custom", id: "st-f2", parentId: null, timestamp: "2026-12-06T01:30:00.000Z", customType: STATE_ENTRY_TYPE, data: foldRes.state! },
		]);
		const snap2 = buildActiveBranchSnapshot(s2Branch, MODEL);
		expect(snap2.state.segments[0]!.archivedStartEntryId).toBe("u1");
		expect(snap2.state.segments[0]!.startEntryId).toBe("u3");

		const seenPrompts: string[] = [];
		const clippedRes = await runRangeSummary({
			sessionId: roll1.newSessionId,
			sessionGeneration: 1,
			getSessionGeneration: () => 1,
			getModel: () => MODEL,
			getSnapshot: () => snap2,
			config: DEFAULT_PROFILE_CONFIG,
			budgets: {
				windowTokens: 200_000,
				effectiveBudget: 20_000,
				fixedOverheadTokens: 1_000,
				headConvTargetTokens: 0,
				middleBudgetTokens: 8_000,
				tailTargetTokens: 1_000,
				targetTokens: 9_000,
				softThresholdTokens: 10_000,
				autoThresholdTokens: 15_000,
				hardThresholdTokens: 17_000,
			},
			isSecretsEnabled: () => false,
			getApiKeyResolver: () => "test-key",
			options: { fromEntryId: "u3", toEntryId: "a8", budgetTokens: 500 },
			completeFn: async (_m, ctx) => {
				seenPrompts.push(JSON.stringify(ctx.messages));
				return fakeAssistant("Clipped live summary.");
			},
		});
		expect(clippedRes.status).toBe("ok");
		if (clippedRes.status === "ok") {
			expect(clippedRes.segmentIdsIncluded).toEqual([]);
			expect(clippedRes.verbatimTurnsIncluded).toBe(6);
		}
		expect(seenPrompts.join("\n")).not.toContain("HYBRID-L2-WITH-SECRET-PRE-RANGE-TURN-1");

		const anchorId = snap2.archiveAnchors![0]!.entryId;
		const fullRes = await runRangeSummary({
			sessionId: roll1.newSessionId,
			sessionGeneration: 1,
			getSessionGeneration: () => 1,
			getModel: () => MODEL,
			getSnapshot: () => snap2,
			config: DEFAULT_PROFILE_CONFIG,
			budgets: {
				windowTokens: 200_000,
				effectiveBudget: 20_000,
				fixedOverheadTokens: 1_000,
				headConvTargetTokens: 0,
				middleBudgetTokens: 8_000,
				tailTargetTokens: 1_000,
				targetTokens: 9_000,
				softThresholdTokens: 10_000,
				autoThresholdTokens: 15_000,
				hardThresholdTokens: 17_000,
			},
			isSecretsEnabled: () => false,
			getApiKeyResolver: () => "test-key",
			options: { fromEntryId: anchorId, toEntryId: "a8", budgetTokens: 500 },
			completeFn: async () => fakeAssistant("Full hybrid summary."),
		});
		expect(fullRes.status).toBe("ok");
		if (fullRes.status === "ok") {
			expect(fullRes.segmentIdsIncluded).toEqual([snap2.state.segments[0]!.id]);
		}
	});

	test("refuses opaque native compaction, preserves settings/sampling/post-tail todo/billing/non-swarm artifacts, and preserves anchors after --drop-archived", async () => {
		const dir = makeTmpDir();
		const s1File = join(dir, "2026-12-06T00-00-00-000Z_opaque.jsonl");
		const opaqueCompaction = linkLinear([
			{
				type: "compaction",
				id: "cmp-opaque",
				parentId: null,
				timestamp: "2026-12-06T00:00:01.000Z",
				summary: "Remote summary",
				firstKeptEntryId: "u1",
				tokensBefore: 10000,
				preserveData: { snapcompact: { frames: [{ id: "f1" }] } },
			},
			...makeTurnEntries(1, "Turn 1", "Reply 1"),
		]);
		expect(() =>
			buildRolledOverSession({
				sessionId: "opaque",
				sessionFile: s1File,
				cwd: dir,
				branch: opaqueCompaction,
				snapshot: buildActiveBranchSnapshot(opaqueCompaction, MODEL),
			}),
		).toThrow(/snapcompact|replay payloads/i);

		const sRichFile = join(dir, "2026-12-06T00-00-00-000Z_rich.jsonl");
		const richArts = artifactsDirForSessionFile(sRichFile)!;
		mkdirSync(join(richArts, "local"), { recursive: true });
		mkdirSync(join(richArts, "swarm"), { recursive: true });
		writeFileSync(join(richArts, "local", "1.log"), "spill-log-payload\n", "utf8");
		writeFileSync(join(richArts, "swarm", "owner.lock"), "", "utf8");

		const richBranch = linkLinear([
			{ type: "model_change", id: "mc-def", parentId: null, timestamp: "2026-12-06T00:00:01.000Z", model: "anthropic/claude-sonnet-4-5", role: "default" },
			{ type: "model_change", id: "mc-smol", parentId: null, timestamp: "2026-12-06T00:00:02.000Z", model: "opencode-go/deepseek-v4.1-flash", role: "smol" },
			{ type: "thinking_level_change", id: "tl-orig", parentId: null, timestamp: "2026-12-06T00:00:03.000Z", thinkingLevel: "high", configured: "high" },
			{ type: "reset_boundary", id: "rb0", parentId: null, timestamp: "2026-12-06T00:00:04.000Z" },
			...makeTurnEntries(1, "Folded turn 1.", "Ack 1."),
			{
				type: "message",
				id: "u2",
				parentId: null,
				timestamp: "2026-12-06T00:02:00.000Z",
				message: { role: "user", content: "Tail turn 2 with billing & todos.", timestamp: Date.UTC(2026, 11, 6, 0, 2, 0) },
			},
			{
				type: "message",
				id: "a2",
				parentId: null,
				timestamp: "2026-12-06T00:02:01.000Z",
				message: {
					role: "assistant",
					content: [
						{ type: "toolCall", id: "tc-todo", name: "todo", arguments: {} },
						{ type: "toolCall", id: "tc-bash", name: "bash", arguments: {} },
						{ type: "toolCall", id: "tc-task", name: "task", arguments: {} },
					],
					api: MODEL.api,
					provider: MODEL.provider,
					model: MODEL.id,
					usage: {
						input: 200,
						output: 50,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 250,
						cost: { input: 0.1, output: 0.2, cacheRead: 0, cacheWrite: 0, total: 0.3 },
						credits: 4.5,
						premiumRequests: 2,
						aiu: 100,
						aiuMissing: true,
					},
					stopReason: "toolUse",
					timestamp: Date.UTC(2026, 11, 6, 0, 2, 1),
				},
			},
			{
				type: "message",
				id: "tr-todo",
				parentId: null,
				timestamp: "2026-12-06T00:02:02.000Z",
				message: {
					role: "toolResult",
					toolCallId: "tc-todo",
					toolName: "todo",
					content: [{ type: "text", text: "ok" }],
					details: { phases: [{ id: "p1", name: "Phase 1", tasks: [{ id: "task-1", content: "Stale item", status: "pending" }] }] },
					isError: false,
					timestamp: Date.UTC(2026, 11, 6, 0, 2, 2),
				},
			},
			{
				type: "message",
				id: "tr-bash",
				parentId: null,
				timestamp: "2026-12-06T00:02:03.000Z",
				message: {
					role: "toolResult",
					toolCallId: "tc-bash",
					toolName: "bash",
					content: [{ type: "text", text: "ok" }],
					details: { usage: { cost: { total: 99 } }, results: [{ usage: { cost: { total: 88 } } }] },
					isError: false,
					timestamp: Date.UTC(2026, 11, 6, 0, 2, 3),
				},
			},
			{
				type: "message",
				id: "tr-task",
				parentId: null,
				timestamp: "2026-12-06T00:02:04.000Z",
				message: {
					role: "toolResult",
					toolCallId: "tc-task",
					toolName: "task",
					content: [{ type: "text", text: "done" }],
					details: {
						usage: { cost: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, total: 2 }, credits: 3, premiumRequests: 1, aiuMissing: true },
						results: [{ usage: { cost: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, total: 2 }, credits: 1 } }],
					},
					isError: false,
					timestamp: Date.UTC(2026, 11, 6, 0, 2, 4),
				},
			},
			{ type: "custom", id: "todo-clear", parentId: null, timestamp: "2026-12-06T00:02:05.000Z", customType: USER_TODO_EDIT_CUSTOM_TYPE, data: { phases: [] } },
			{
				type: "custom",
				id: "st-rich",
				parentId: null,
				timestamp: "2026-12-06T00:02:06.000Z",
				customType: STATE_ENTRY_TYPE,
				data: {
					...createEmptyAutobioState(),
					segments: [makeSegment("L1-001", 1, "u1", "a1", 1, 1, "Turn 1 folded.")],
					nextSeq: 2,
					commitLeafEntryId: "tr-task",
					prefixGeneration: 1,
				},
			},
		]);
		writeSessionJsonl(sRichFile, "rich", dir, richBranch);
		const builtRich = buildRolledOverSession({
			sessionId: "rich",
			sessionFile: sRichFile,
			cwd: dir,
			branch: richBranch,
			snapshot: buildActiveBranchSnapshot(richBranch, MODEL),
			samplingOverrides: { temperature: 0.25 },
		});
		const written = writeRolledOverSessionFile(builtRich);

		const modelEntries = builtRich.entries.filter(e => e.type === "model_change");
		expect(modelEntries.map(e => `${e.role}:${e.model}`)).toEqual([
			"default:anthropic/claude-sonnet-4-5",
			"smol:opencode-go/deepseek-v4.1-flash",
		]);
		expect(builtRich.entries.some(e => e.type === "sampling_change" && (e.sampling as { temperature?: number })?.temperature === 0.25)).toBe(true);
		expect(getLatestTodoPhasesFromEntries(builtRich.entries as unknown as Parameters<typeof getLatestTodoPhasesFromEntries>[0])).toEqual([]);

		const copiedA2 = (builtRich.entries.find(e => e.id === "a2")!.message as Record<string, unknown>).usage as Record<string, unknown>;
		expect((copiedA2.cost as { total: number }).total).toBe(0);
		expect(copiedA2.credits).toBeUndefined();
		expect(copiedA2.premiumRequests).toBeUndefined();
		expect(copiedA2.aiu).toBeUndefined();
		expect(copiedA2.aiuMissing).toBeUndefined();
		const copiedBashDetails = (builtRich.entries.find(e => e.id === "tr-bash")!.message as Record<string, unknown>).details as {
			usage: { cost: { total: number } };
		};
		expect(copiedBashDetails.usage.cost.total).toBe(99);
		const copiedTaskDetails = (builtRich.entries.find(e => e.id === "tr-task")!.message as Record<string, unknown>).details as {
			usage: { cost: { total: number }; credits?: number; aiuMissing?: boolean };
			results: Array<{ usage: { cost: { total: number }; credits?: number } }>;
		};
		expect(copiedTaskDetails.usage.cost.total).toBe(0);
		expect(copiedTaskDetails.usage.credits).toBeUndefined();
		expect(copiedTaskDetails.usage.aiuMissing).toBeUndefined();
		expect(copiedTaskDetails.results[0]!.usage.cost.total).toBe(0);
		expect(copiedTaskDetails.results[0]!.usage.credits).toBeUndefined();

		const dstArts = artifactsDirForSessionFile(builtRich.newSessionFile)!;
		expect(existsSync(join(dstArts, "local", "1.log"))).toBe(true);
		expect(existsSync(join(dstArts, "swarm"))).toBe(false);
		cleanupUnadoptedRollover(builtRich.newSessionFile, written.copiedArtifactsDir);
		expect(existsSync(builtRich.newSessionFile)).toBe(false);
		expect(existsSync(dstArts)).toBe(false);

		const droppedBranch = linkLinear([
			...(builtRich.entries as unknown as Array<Record<string, unknown> & BranchEntryLike>),
			{
				type: "custom",
				id: "st-dropped",
				parentId: null,
				timestamp: "2026-12-06T00:05:00.000Z",
				customType: STATE_ENTRY_TYPE,
				data: { ...builtRich.state, segments: [], prefixGeneration: builtRich.state.prefixGeneration + 1 },
			},
		]);
		const reRolled = buildRolledOverSession({
			sessionId: builtRich.newSessionId,
			sessionFile: builtRich.newSessionFile,
			cwd: dir,
			branch: droppedBranch,
			snapshot: buildActiveBranchSnapshot(droppedBranch, MODEL),
		});
		const reSnap = buildActiveBranchSnapshot(reRolled.entries as unknown as BranchEntryLike[], MODEL);
		expect(reSnap.turns.map(t => t.turn)).toEqual([2]);
		expect(reSnap.state.archiveChain).toHaveLength(1);
	});

	test("archive security & integrity: rejects unauthorized paths, symlinks, mismatched header IDs, malformed records; loads archived middle for live Head..Tail endpoints", async () => {
		const dir = makeTmpDir();
		const s1File = join(dir, "2026-12-06T00-00-00-000Z_sec-s1.jsonl");
		const s1Branch = linkLinear([
			...makeTurnEntries(1, "Head turn 1.", "Head reply 1."),
			...makeTurnEntries(2, "Archived middle turn 2: MIDDLE-SECRET-2.", "Reply 2."),
			...makeTurnEntries(3, "Tail turn 3.", "Tail reply 3."),
			{
				type: "custom",
				id: "st-sec1",
				parentId: null,
				timestamp: "2026-12-06T00:10:00.000Z",
				customType: STATE_ENTRY_TYPE,
				data: {
					...createEmptyAutobioState(),
					headEndEntryId: "a1",
					segments: [makeSegment("L1-001", 1, "u2", "a2", 2, 2, "Archived middle.")],
					nextSeq: 2,
					commitLeafEntryId: "a3",
					prefixGeneration: 1,
				},
			},
		]);
		writeSessionJsonl(s1File, "sec-s1", dir, s1Branch);
		const roll = buildRolledOverSession({
			sessionId: "sec-s1",
			sessionFile: s1File,
			cwd: dir,
			branch: s1Branch,
			snapshot: buildActiveBranchSnapshot(s1Branch, MODEL),
		});
		writeRolledOverSessionFile(roll);
		const snap2 = buildActiveBranchSnapshot(roll.entries as unknown as BranchEntryLike[], MODEL);

		const cache = new ArchiveCache();
		const headToTail = await buildRetrievalSnapshot(
			snap2,
			cache,
			{ fromEntryId: "u1", toEntryId: "a3" },
			{ liveSessionFile: roll.newSessionFile },
		);
		expect(headToTail.missingArchives).toEqual([]);
		expect(readBranchPage(headToTail.snapshot, { fromEntryId: "u1", toEntryId: "a3" }).text).toContain("MIDDLE-SECRET-2");

		const toTailOnly = await buildRetrievalSnapshot(
			snap2,
			cache,
			{ toEntryId: "a3" },
			{ liveSessionFile: roll.newSessionFile },
		);
		expect(toTailOnly.missingArchives).toEqual([]);
		expect(readBranchPage(toTailOnly.snapshot, { toEntryId: "a3" }).text).toContain("MIDDLE-SECRET-2");

		const foreignFile = join(dir, "2026-12-06T00-00-00-000Z_foreign.jsonl");
		writeSessionJsonl(foreignFile, "sec-s1", dir, s1Branch);
		const forgedSnap = {
			...snap2,
			state: {
				...snap2.state,
				archiveChain: [{ ...snap2.state.archiveChain![0]!, sessionFile: foreignFile }],
			},
		};
		cache.clear();
		const forgedRes = await buildRetrievalSnapshot(forgedSnap, cache, {}, { liveSessionFile: roll.newSessionFile });
		expect(forgedRes.missingArchives).toHaveLength(1);
		expect(forgedRes.missingArchives[0]!.reason).toContain("trusted parentSession lineage");

		writeSessionJsonl(s1File, "impostor-session-id", dir, s1Branch);
		cache.clear();
		const wrongIdRes = await buildRetrievalSnapshot(snap2, cache, {}, { liveSessionFile: roll.newSessionFile });
		expect(wrongIdRes.missingArchives).toHaveLength(1);
		expect(wrongIdRes.missingArchives[0]!.reason).toContain("mismatch");

		writeSessionJsonl(s1File, "sec-s1", dir, s1Branch);
		writeFileSync(s1File, `${readFileSync(s1File, "utf8")}{not-valid-json\n`, "utf8");
		cache.clear();
		const corruptRes = await buildRetrievalSnapshot(snap2, cache, {}, { liveSessionFile: roll.newSessionFile });
		expect(corruptRes.missingArchives).toHaveLength(1);
		expect(corruptRes.missingArchives[0]!.reason).toContain("malformed");

		unlinkSync(s1File);
		symlinkSync(foreignFile, s1File);
		cache.clear();
		const symRes = await buildRetrievalSnapshot(snap2, cache, {}, { liveSessionFile: roll.newSessionFile });
		expect(symRes.missingArchives).toHaveLength(1);
		expect(symRes.missingArchives[0]!.reason).toContain("symlink");
	});

	test("rejects notes-backed experimental-context-rollover compaction and absent/nonstring firstKeptEntryId", () => {
		const dir = makeTmpDir();
		const f = join(dir, "2026-12-06T00-00-00-000Z_notes.jsonl");
		const notesBranch = linkLinear([
			...makeTurnEntries(1, "Original pre-cut user request.", "Reply 1."),
			{
				type: "compaction",
				id: "cmp-notes",
				parentId: null,
				timestamp: "2026-12-06T00:02:00.000Z",
				summary: "Notes summary.",
				firstKeptEntryId: "u2",
				tokensBefore: 10000,
				details: { kind: "experimental-context-rollover" },
			},
			...makeTurnEntries(2, "Turn 2.", "Reply 2."),
		]);
		expect(() =>
			buildRolledOverSession({
				sessionId: "notes",
				sessionFile: f,
				cwd: dir,
				branch: notesBranch,
				snapshot: buildActiveBranchSnapshot(notesBranch, MODEL),
			}),
		).toThrow(/notes-backed|rollover requests/i);

		const noFirstKept = linkLinear([
			...makeTurnEntries(1, "Turn 1.", "Reply 1."),
			{
				type: "compaction",
				id: "cmp-no-fk",
				parentId: null,
				timestamp: "2026-12-06T00:02:00.000Z",
				summary: "Summary without firstKeptEntryId.",
				tokensBefore: 8000,
			},
			...makeTurnEntries(2, "Turn 2.", "Reply 2."),
		]);
		expect(() =>
			buildRolledOverSession({
				sessionId: "no-fk",
				sessionFile: f,
				cwd: dir,
				branch: noFirstKept,
				snapshot: buildActiveBranchSnapshot(noFirstKept, MODEL),
			}),
		).toThrow(/valid firstKeptEntryId/i);
	});

	test("reset-state --drop-archived gap: refolding across summaryless anchor splits Stage 1 & Stage 2 runs and preserves contiguous spans on reroll", async () => {
		const dir = makeTmpDir();
		const s1File = join(dir, "2026-12-06T00-00-00-000Z_gap-s1.jsonl");
		const s1Branch = linkLinear([
			...makeTurnEntries(1, `Turn 1 GAP-NEEDLE-1. ${"detail ".repeat(35)}`, `Reply 1. ${"note ".repeat(30)}`),
			...makeTurnEntries(2, `Turn 2 GAP-NEEDLE-2. ${"detail ".repeat(35)}`, `Reply 2. ${"note ".repeat(30)}`),
			...makeTurnEntries(3, `Turn 3 GAP-NEEDLE-3. ${"detail ".repeat(35)}`, `Reply 3. ${"note ".repeat(30)}`),
			...makeTurnEntries(4, `Turn 4 GAP-NEEDLE-4. ${"detail ".repeat(35)}`, `Reply 4. ${"note ".repeat(30)}`),
			{
				type: "custom",
				id: "st-gap1",
				parentId: null,
				timestamp: "2026-12-06T00:10:00.000Z",
				customType: STATE_ENTRY_TYPE,
				data: {
					...createEmptyAutobioState(),
					headEndEntryId: "a1",
					segments: [makeSegment("L1-001", 1, "u2", "a3", 2, 3, "Archived turns 2-3.")],
					nextSeq: 2,
					commitLeafEntryId: "a4",
					prefixGeneration: 1,
				},
			},
		]);
		writeSessionJsonl(s1File, "gap-s1", dir, s1Branch);

		// Roll 1: keeps turn 1 (Head) and turn 4 (Tail), archives turns 2-3 into S1.
		const roll1 = buildRolledOverSession({
			sessionId: "gap-s1",
			sessionFile: s1File,
			cwd: dir,
			branch: s1Branch,
			snapshot: buildActiveBranchSnapshot(s1Branch, MODEL),
			now: () => Date.UTC(2026, 11, 6, 1, 0, 0),
		});
		writeRolledOverSessionFile(roll1);

		// Drop archived segments (segments: [], headEndEntryId: null), append new Tail turns 5-6, and refold with no Head!
		const s2BeforeFold = linkLinear([
			...(roll1.entries as unknown as Array<Record<string, unknown> & BranchEntryLike>),
			{
				type: "custom",
				id: "st-drop",
				parentId: null,
				timestamp: "2026-12-06T01:05:00.000Z",
				customType: STATE_ENTRY_TYPE,
				data: {
					...roll1.state,
					headEndEntryId: null,
					segments: [],
					prefixGeneration: roll1.state.prefixGeneration + 1,
				},
			},
			...makeTurnEntries(5, `Turn 5 Tail. ${"detail ".repeat(35)}`, `Reply 5. ${"note ".repeat(30)}`),
			...makeTurnEntries(6, `Turn 6 Tail. ${"detail ".repeat(35)}`, `Reply 6. ${"note ".repeat(30)}`),
		]);
		const snap2Pre = buildActiveBranchSnapshot(s2BeforeFold, MODEL);
		expect(snap2Pre.turns.map(t => t.turn)).toEqual([1, 4, 5, 6]);

		const foldRes = await new SingleFlightFoldController().runImmediate({
			sessionId: roll1.newSessionId,
			sessionGeneration: 1,
			getSessionGeneration: () => 1,
			getSnapshot: () => snap2Pre,
			getModel: () => MODEL,
			getApiKeyResolver: () => "test-key",
			isSecretsEnabled: () => false,
			config: { ...DEFAULT_PROFILE_CONFIG, minSummaryTokens: 20, maxHalvingSteps: 2 },
			budgets: {
				windowTokens: 200_000,
				effectiveBudget: 20_000,
				fixedOverheadTokens: 1_000,
				headConvTargetTokens: 0,
				middleBudgetTokens: 80, // tight enough that Stage 2 WOULD try merging [1..1] + [4..4] if not split!
				tailTargetTokens: 260,
				targetTokens: 140,
				softThresholdTokens: 100,
				autoThresholdTokens: 150,
				hardThresholdTokens: 180,
			},
			completeFn: async () => fakeAssistant("Concise single-turn summary."),
		});
		expect(foldRes.status).toBe("folded");
		const s2State = foldRes.state!;
		// Stage 1 and Stage 2 MUST keep turn 1 and turn 4 in separate segments across the unrepresented gap 2-3!
		expect(s2State.segments.map(s => [s.startTurn, s.endTurn])).toEqual([[1, 1], [4, 4]]);

		const s2Branch = linkLinear([
			...s2BeforeFold,
			{ type: "custom", id: "st-gap2", parentId: null, timestamp: "2026-12-06T01:20:00.000Z", customType: STATE_ENTRY_TYPE, data: s2State },
		]);
		writeSessionJsonl(roll1.newSessionFile, roll1.newSessionId, dir, s2Branch, s1File);

		// Roll 2: emits TWO contiguous archive spans on S2 ([1..1] and [4..4]), keeping S1 ([2..3]) intact.
		const roll2 = buildRolledOverSession({
			sessionId: roll1.newSessionId,
			sessionFile: roll1.newSessionFile,
			cwd: dir,
			branch: s2Branch,
			snapshot: buildActiveBranchSnapshot(s2Branch, MODEL),
			now: () => Date.UTC(2026, 11, 6, 2, 0, 0),
		});
		writeRolledOverSessionFile(roll2);
		const snap3 = buildActiveBranchSnapshot(roll2.entries as unknown as BranchEntryLike[], MODEL);
		expect(snap3.turns.map(t => t.turn)).toEqual([5, 6]);
		expect(snap3.state.archiveChain![1]!.spans).toEqual([
			{ startEntryId: "u1", endEntryId: "a1", startTurn: 1, endTurn: 1 },
			{ startEntryId: "u4", endEntryId: "a4", startTurn: 4, endTurn: 4 },
		]);

		// Read turns 1 and 4 (and 2-3) on S3 with ZERO missing-archive warnings!
		const cache = new ArchiveCache();
		const full = await buildRetrievalSnapshot(snap3, cache, {}, { liveSessionFile: roll2.newSessionFile });
		expect(full.missingArchives).toEqual([]);
		expect(full.snapshot.turns.map(t => t.turn)).toEqual([1, 2, 3, 4, 5, 6]);
		expect(readBranchPage(full.snapshot, { fromTurn: 1, toTurn: 1 }).text).toContain("GAP-NEEDLE-1");
		expect(readBranchPage(full.snapshot, { fromTurn: 4, toTurn: 4 }).text).toContain("GAP-NEEDLE-4");
	});

	test("session-ID parentSession (/fork and forkFrom) authorizes inherited archiveChain and rejects symlink rollover sources", async () => {
		const dir = makeTmpDir();
		const bucketA = join(dir, "bucket-a");
		const bucketB = join(dir, "bucket-b");
		mkdirSync(bucketA, { recursive: true });
		mkdirSync(bucketB, { recursive: true });

		const s1File = join(bucketA, "2026-12-06T00-00-00-000Z_id-s1.jsonl");
		const s1Branch = linkLinear([
			...makeTurnEntries(1, "Turn 1 FORK-LINEAGE-NEEDLE.", "Reply 1."),
			...makeTurnEntries(2, "Tail turn 2.", "Reply 2."),
			{
				type: "custom",
				id: "st-id1",
				parentId: null,
				timestamp: "2026-12-06T00:05:00.000Z",
				customType: STATE_ENTRY_TYPE,
				data: {
					...createEmptyAutobioState(),
					segments: [makeSegment("L1-001", 1, "u1", "a1", 1, 1, "Archived turn 1.")],
					nextSeq: 2,
					commitLeafEntryId: "a2",
					prefixGeneration: 1,
				},
			},
		]);
		writeSessionJsonl(s1File, "id-s1", dir, s1Branch);

		// Symlinked source file MUST be rejected before rollover!
		const symSource = join(bucketA, "2026-12-06T00-00-00-000Z_sym-s1.jsonl");
		symlinkSync(s1File, symSource);
		expect(() =>
			buildRolledOverSession({
				sessionId: "id-s1",
				sessionFile: symSource,
				cwd: dir,
				branch: s1Branch,
				snapshot: buildActiveBranchSnapshot(s1Branch, MODEL),
			}),
		).toThrow(/symlink/i);

		// Rollover S1 -> S2 (writes canonical path parentSession = s1File).
		const roll = buildRolledOverSession({
			sessionId: "id-s1",
			sessionFile: s1File,
			cwd: dir,
			branch: s1Branch,
			snapshot: buildActiveBranchSnapshot(s1Branch, MODEL),
		});
		writeRolledOverSessionFile(roll);

		// Simulate ordinary omp /fork or forkFrom in ANOTHER project bucket: header.parentSession is BARE SESSION ID!
		const forkedFile = join(bucketB, "2026-12-06T01-00-00-000Z_forked-s2.jsonl");
		writeSessionJsonl(forkedFile, "forked-s2", dir, roll.entries as unknown as Array<Record<string, unknown> & BranchEntryLike>, roll.newSessionId);

		const forkSnap = buildActiveBranchSnapshot(roll.entries as unknown as BranchEntryLike[], MODEL);
		const cache = new ArchiveCache();
		const ret = await buildRetrievalSnapshot(forkSnap, cache, {}, { liveSessionFile: forkedFile, sessionsRoot: dir });
		expect(ret.missingArchives).toEqual([]);
		expect(searchBranchRecords(ret.snapshot, { query: "FORK-LINEAGE-NEEDLE" }).hits).toHaveLength(1);
	});

	test("model_change carryover preserves last-occurrence role order and exact host getRestorableSessionModels parity", () => {
		const dir = makeTmpDir();
		const checkParity = (name: string, modelEntries: Array<Record<string, unknown> & BranchEntryLike>) => {
			const f = join(dir, `2026-12-06T00-00-00-000Z_${name}.jsonl`);
			const branch = linkLinear([
				...modelEntries,
				...makeTurnEntries(1, "Turn 1.", "Reply 1."),
				...makeTurnEntries(2, "Turn 2.", "Reply 2."),
				{
					type: "custom",
					id: `st-${name}`,
					parentId: null,
					timestamp: "2026-12-06T00:05:00.000Z",
					customType: STATE_ENTRY_TYPE,
					data: {
						...createEmptyAutobioState(),
						segments: [makeSegment("L1-001", 1, "u1", "a1", 1, 1, "Turn 1 folded.")],
						nextSeq: 2,
						commitLeafEntryId: "a2",
						prefixGeneration: 1,
					},
				},
			]);
			writeSessionJsonl(f, name, dir, branch);
			const built = buildRolledOverSession({
				sessionId: name,
				sessionFile: f,
				cwd: dir,
				branch,
				snapshot: buildActiveBranchSnapshot(branch, MODEL),
			});
			const srcEntries = branch as unknown as SessionEntry[];
			const dstEntries = built.entries as unknown as SessionEntry[];
			const srcCtx = buildSessionContext(srcEntries);
			const dstCtx = buildSessionContext(dstEntries);
			const srcModels = getRestorableSessionModels(srcCtx.models, lastModelChangeRole(srcEntries));
			const dstModels = getRestorableSessionModels(dstCtx.models, lastModelChangeRole(dstEntries));
			expect(dstModels).toEqual(srcModels);
			return dstModels;
		};

		// default=A -> temporary=B -> default=C must restore ["C"], NOT ["B", "C"]!
		expect(
			checkParity("def-temp-def", [
				{ type: "model_change", id: "m1", parentId: null, timestamp: "2026-12-06T00:00:01.000Z", model: "anthropic/claude-a", role: "default" },
				{ type: "model_change", id: "m2", parentId: null, timestamp: "2026-12-06T00:00:02.000Z", model: "openai/gpt-b", role: "temporary" },
				{ type: "model_change", id: "m3", parentId: null, timestamp: "2026-12-06T00:00:03.000Z", model: "anthropic/claude-c", role: "default" },
			]),
		).toEqual(["anthropic/claude-c"]);

		// default=A -> temporary=B -> fallback=X must restore ["A"] (fallback->default semantics), NOT ["B", "A"]!
		expect(
			checkParity("def-temp-fb", [
				{ type: "model_change", id: "m1", parentId: null, timestamp: "2026-12-06T00:00:01.000Z", model: "anthropic/claude-a", role: "default" },
				{ type: "model_change", id: "m2", parentId: null, timestamp: "2026-12-06T00:00:02.000Z", model: "openai/gpt-b", role: "temporary" },
				{ type: "model_change", id: "m3", parentId: null, timestamp: "2026-12-06T00:00:03.000Z", model: "openai/gpt-x", role: "fallback", resolvedModelIsFallback: true },
			]),
		).toEqual(["anthropic/claude-a"]);

		// default=A -> temporary=B must restore ["B", "A"]!
		expect(
			checkParity("def-temp", [
				{ type: "model_change", id: "m1", parentId: null, timestamp: "2026-12-06T00:00:01.000Z", model: "anthropic/claude-a", role: "default" },
				{ type: "model_change", id: "m2", parentId: null, timestamp: "2026-12-06T00:00:02.000Z", model: "openai/gpt-b", role: "temporary" },
			]),
		).toEqual(["openai/gpt-b", "anthropic/claude-a"]);
	});

	test("unlockHead after rollover keeps S1 archived memories intact and subsequent rollover archives Turn 1 in S2 with full retrieval", async () => {
		const dir = makeTmpDir();
		const s1File = join(dir, "2026-12-06T00-00-00-000Z_s1-unlock.jsonl");
		const s1Branch = linkLinear([
			...makeTurnEntries(1, `Locked head turn 1 NEEDLE-LOCKED-H1. ${"detail ".repeat(40)}`, `Reply 1. ${"note ".repeat(30)}`),
			...makeTurnEntries(2, `Middle turn 2 NEEDLE-MID-T2. ${"detail ".repeat(40)}`, `Reply 2. ${"note ".repeat(30)}`),
			...makeTurnEntries(3, `Middle turn 3 NEEDLE-MID-T3. ${"detail ".repeat(40)}`, `Reply 3. ${"note ".repeat(30)}`),
			...makeTurnEntries(4, "Tail turn 4 NEEDLE-TAIL-T4.", "Reply 4."),
			{
				type: "custom",
				id: "st1",
				parentId: null,
				timestamp: "2026-12-06T00:10:00.000Z",
				customType: STATE_ENTRY_TYPE,
				data: {
					...createEmptyAutobioState(),
					headEndEntryId: "a1",
					segments: [
						{
							id: "L1-001",
							level: 1,
							startEntryId: "u2",
							endEntryId: "a3",
							startTurn: 2,
							endTurn: 3,
							startTimestamp: 2,
							endTimestamp: 3,
							rawTokens: 900,
							summaryTokens: 60,
							toolsUsed: [],
							authoredByModel: "test/m1",
							summary: "Existing archived memory of turns 2 and 3.",
							createdAt: 100,
						},
					],
					nextSeq: 2,
					commitLeafEntryId: "a3",
					prefixGeneration: 1,
				},
			},
		]);
		writeSessionJsonl(s1File, "s1-unlock", dir, s1Branch);

		// Roll S1 -> S2: Turn 1 stays locked verbatim in S2, L1-001 becomes archived in S1.
		const roll1 = buildRolledOverSession({
			sessionId: "s1-unlock",
			sessionFile: s1File,
			cwd: dir,
			branch: s1Branch,
			snapshot: buildActiveBranchSnapshot(s1Branch, MODEL),
		});
		writeRolledOverSessionFile(roll1);
		const s2Entries = roll1.entries as unknown as BranchEntryLike[];
		const snap2Pre = buildActiveBranchSnapshot(s2Entries, MODEL);
		expect(snap2Pre.state.headEndEntryId).toBe("a1");
		expect(snap2Pre.state.segments.map(s => [s.id, Boolean(s.archived), s.startTurn, s.endTurn])).toEqual([
			["L1-001", true, 2, 3],
		]);

		// Unlock Head on S2: folds ONLY Turn 1 into live L1-002 ahead of archived L1-001.
		const unlockRes = await new SingleFlightFoldController().runImmediate({
			sessionId: roll1.newSessionId,
			sessionGeneration: 1,
			getSessionGeneration: () => 1,
			getSnapshot: () => snap2Pre,
			getModel: () => MODEL,
			getApiKeyResolver: () => "test-key",
			isSecretsEnabled: () => false,
			config: { ...DEFAULT_PROFILE_CONFIG, minSummaryTokens: 20 },
			budgets: {
				windowTokens: 200_000,
				effectiveBudget: 20_000,
				fixedOverheadTokens: 1_000,
				headConvTargetTokens: 0,
				middleBudgetTokens: 8_000,
				tailTargetTokens: 1_000,
				targetTokens: 9_000,
				softThresholdTokens: 10_000,
				autoThresholdTokens: 15_000,
				hardThresholdTokens: 17_000,
			},
			completeFn: async () => fakeAssistant("Unlocked memory of turn 1 (H1)."),
			unlockHead: true,
		});
		expect(unlockRes.status).toBe("folded");
		const s2Unlocked = linkLinear([
			...(roll1.entries as unknown as Array<Record<string, unknown> & BranchEntryLike>),
			{
				type: "custom",
				id: "st-unlock",
				parentId: null,
				timestamp: "2026-12-06T00:20:00.000Z",
				customType: STATE_ENTRY_TYPE,
				data: unlockRes.state!,
			},
		]);
		writeSessionJsonl(roll1.newSessionFile, roll1.newSessionId, dir, s2Unlocked, s1File);
		const snap2Unlocked = buildActiveBranchSnapshot(s2Unlocked, MODEL);
		expect(snap2Unlocked.state.headEndEntryId).toBeNull();
		expect(snap2Unlocked.state.segments.map(s => [s.id, Boolean(s.archived), s.startTurn, s.endTurn])).toEqual([
			["L1-002", false, 1, 1],
			["L1-001", true, 2, 3],
		]);

		// Roll S2 -> S3: archives Turn 1 in S2 and merges the anchor cleanly with S1 (turns 1..3).
		const roll2 = buildRolledOverSession({
			sessionId: roll1.newSessionId,
			sessionFile: roll1.newSessionFile,
			cwd: dir,
			branch: s2Unlocked,
			snapshot: snap2Unlocked,
		});
		writeRolledOverSessionFile(roll2);
		const snap3 = buildActiveBranchSnapshot(roll2.entries as unknown as BranchEntryLike[], MODEL);
		expect(snap3.state.headEndEntryId).toBeNull();
		expect(snap3.state.segments.map(s => [s.id, Boolean(s.archived), s.startTurn, s.endTurn])).toEqual([
			["L1-002", true, 1, 1],
			["L1-001", true, 2, 3],
		]);
		expect(snap3.turns.map(t => t.turn)).toEqual([4]);

		// Retrieval on S3 seamlessly spans S2 (turn 1), S1 (turns 2-3), and live S3 (turn 4) in order.
		const cache = new ArchiveCache();
		const unified = await buildRetrievalSnapshot(snap3, cache, {}, { liveSessionFile: roll2.newSessionFile, sessionsRoot: dir });
		expect(unified.missingArchives).toEqual([]);
		expect(unified.snapshot.turns.map(t => t.turn)).toEqual([1, 2, 3, 4]);
		const hit1 = searchBranchRecords(unified.snapshot, { query: "NEEDLE-LOCKED-H1" });
		const hit2 = searchBranchRecords(unified.snapshot, { query: "NEEDLE-MID-T2" });
		expect(hit1.hits[0]?.turn).toBe(1);
		expect(hit1.hits[0]?.segmentId).toBe("L1-002");
		expect(hit2.hits[0]?.turn).toBe(2);
		expect(hit2.hits[0]?.segmentId).toBe("L1-001");
	});

	test("unlockHead ahead of a hybrid archived+live segment prevents Stage 2 from merging across the archive boundary and keeps autobio_read intact", async () => {
		const dir = makeTmpDir();
		const s1File = join(dir, "2026-12-06T00-00-00-000Z_s1-hybrid-head.jsonl");
		const s1Branch = linkLinear([
			...makeTurnEntries(1, `Locked head turn 1 NEEDLE-HYB-H1. ${"detail ".repeat(40)}`, `Reply 1. ${"note ".repeat(30)}`),
			...makeTurnEntries(2, `Archived turn 2 NEEDLE-HYB-ARCH-T2. ${"detail ".repeat(40)}`, `Reply 2. ${"note ".repeat(30)}`),
			...makeTurnEntries(3, `Archived turn 3 NEEDLE-HYB-ARCH-T3. ${"detail ".repeat(40)}`, `Reply 3. ${"note ".repeat(30)}`),
			...makeTurnEntries(4, `Live turn 4 NEEDLE-HYB-LIVE-T4. ${"detail ".repeat(40)}`, `Reply 4. ${"note ".repeat(30)}`),
			{
				type: "custom",
				id: "st1",
				parentId: null,
				timestamp: "2026-12-06T00:10:00.000Z",
				customType: STATE_ENTRY_TYPE,
				data: {
					...createEmptyAutobioState(),
					headEndEntryId: "a1",
					segments: [
						{
							id: "L1-001",
							level: 1,
							startEntryId: "u2",
							endEntryId: "a3",
							startTurn: 2,
							endTurn: 3,
							startTimestamp: 2,
							endTimestamp: 3,
							rawTokens: 900,
							summaryTokens: 120,
							toolsUsed: [],
							authoredByModel: "test/m1",
							summary: `Archived memory of turns 2 and 3. ${"archived ".repeat(45)}`,
							createdAt: 100,
						},
					],
					nextSeq: 2,
					commitLeafEntryId: "a3",
					prefixGeneration: 1,
				},
			},
		]);
		writeSessionJsonl(s1File, "s1-hybrid-head", dir, s1Branch);

		// Roll S1 -> S2: Turn 1 stays locked in Head, L1-001 becomes archived, Turn 4 stays live.
		const roll1 = buildRolledOverSession({
			sessionId: "s1-hybrid-head",
			sessionFile: s1File,
			cwd: dir,
			branch: s1Branch,
			snapshot: buildActiveBranchSnapshot(s1Branch, MODEL),
		});
		writeRolledOverSessionFile(roll1);

		// Append live turns 5–6 in S2 and run a fold that creates a hybrid segment L2-003 (archivedStartEntryId="u2", startEntryId="u4", endEntryId="a5").
		const s2WithLive = linkLinear([
			...(roll1.entries as unknown as Array<Record<string, unknown> & BranchEntryLike>),
			...makeTurnEntries(5, `Live turn 5 NEEDLE-HYB-LIVE-T5. ${"detail ".repeat(40)}`, `Reply 5. ${"note ".repeat(30)}`),
			...makeTurnEntries(6, "Tail turn 6.", "Reply 6."),
		]);
		const snap2Pre = buildActiveBranchSnapshot(s2WithLive, MODEL);
		const hybridFold = await new SingleFlightFoldController().runImmediate({
			sessionId: roll1.newSessionId,
			sessionGeneration: 1,
			getSessionGeneration: () => 1,
			getSnapshot: () => snap2Pre,
			getModel: () => MODEL,
			getApiKeyResolver: () => "test-key",
			isSecretsEnabled: () => false,
			config: { ...DEFAULT_PROFILE_CONFIG, minSummaryTokens: 20, maxHalvingSteps: 2 },
			budgets: {
				windowTokens: 200_000,
				effectiveBudget: 20_000,
				fixedOverheadTokens: 1_000,
				headConvTargetTokens: 0,
				middleBudgetTokens: 80,
				tailTargetTokens: 100,
				targetTokens: 140,
				softThresholdTokens: 100,
				autoThresholdTokens: 150,
				hardThresholdTokens: 180,
			},
			completeFn: async () => fakeAssistant(`Hybrid summary of turns 2-5. ${"hybrid ".repeat(40)}`),
		});
		expect(hybridFold.status).toBe("folded");
		const s2Hybrid = linkLinear([
			...s2WithLive,
			{ type: "custom", id: "st-hyb", parentId: null, timestamp: "2026-12-06T00:20:00.000Z", customType: STATE_ENTRY_TYPE, data: hybridFold.state! },
		]);
		const snap2Hybrid = buildActiveBranchSnapshot(s2Hybrid, MODEL);
		expect(snap2Hybrid.state.headEndEntryId).toBe("a1");
		const hybridSeg = snap2Hybrid.state.segments[0]!;
		expect(hybridSeg.archived).toBeUndefined();
		expect(hybridSeg.archivedStartEntryId).toBe("u2");
		expect(hybridSeg.startEntryId).toBe("u4");

		// Unlock Head ahead of the hybrid segment -> prepends live L1-004 (turn 1) before hybrid L2-003 (turns 2-5).
		const unlockRes = await new SingleFlightFoldController().runImmediate({
			sessionId: roll1.newSessionId,
			sessionGeneration: 1,
			getSessionGeneration: () => 1,
			getSnapshot: () => snap2Hybrid,
			getModel: () => MODEL,
			getApiKeyResolver: () => "test-key",
			isSecretsEnabled: () => false,
			config: { ...DEFAULT_PROFILE_CONFIG, minSummaryTokens: 20 },
			budgets: {
				windowTokens: 200_000,
				effectiveBudget: 20_000,
				fixedOverheadTokens: 1_000,
				headConvTargetTokens: 0,
				middleBudgetTokens: 8_000,
				tailTargetTokens: 100,
				targetTokens: 9_000,
				softThresholdTokens: 10_000,
				autoThresholdTokens: 15_000,
				hardThresholdTokens: 17_000,
			},
			completeFn: async () => fakeAssistant(`Unlocked live head turn 1. ${"head ".repeat(35)}`),
			unlockHead: true,
		});
		expect(unlockRes.status).toBe("folded");
		const s2Unlocked = linkLinear([
			...s2Hybrid,
			{ type: "custom", id: "st-hyb-unlock", parentId: null, timestamp: "2026-12-06T00:25:00.000Z", customType: STATE_ENTRY_TYPE, data: unlockRes.state! },
		]);
		writeSessionJsonl(roll1.newSessionFile, roll1.newSessionId, dir, s2Unlocked, s1File);
		const snap2Unlocked = buildActiveBranchSnapshot(s2Unlocked, MODEL);
		expect(snap2Unlocked.state.segments.map(s => [s.id, s.startTurn, s.endTurn, s.archivedStartEntryId ?? null])).toEqual([
			[unlockRes.addedSegments![0]!.id, 1, 1, null],
			[hybridSeg.id, 2, 5, "u2"],
		]);

		// Now run a subsequent Stage 2 halving fold with tight Middle budget:
		// Stage 2 MUST NOT merge live head segment (turn 1) with hybrid segment (turns 2-5, archivedStartEntryId="u2").
		const halveAfterUnlock = await new SingleFlightFoldController().runImmediate({
			sessionId: roll1.newSessionId,
			sessionGeneration: 1,
			getSessionGeneration: () => 1,
			getSnapshot: () => snap2Unlocked,
			getModel: () => MODEL,
			getApiKeyResolver: () => "test-key",
			isSecretsEnabled: () => false,
			config: { ...DEFAULT_PROFILE_CONFIG, minSummaryTokens: 20, maxHalvingSteps: 3 },
			budgets: {
				windowTokens: 200_000,
				effectiveBudget: 20_000,
				fixedOverheadTokens: 1_000,
				headConvTargetTokens: 0,
				middleBudgetTokens: 50,
				tailTargetTokens: 100,
				targetTokens: 140,
				softThresholdTokens: 100,
				autoThresholdTokens: 150,
				hardThresholdTokens: 180,
			},
			completeFn: async (_m, ctx) => {
				const body = String(ctx.messages[0]?.content ?? "");
				// Verify no halving call ever combines both live head turn 1 and hybrid turns 2-5.
				expect(body.includes("Unlocked live head turn 1") && body.includes("Hybrid summary of turns 2-5")).toBe(false);
				return fakeAssistant("Condensed single run.");
			},
		});
		expect(halveAfterUnlock.status).toBe("folded");
		const s2Halved = linkLinear([
			...s2Unlocked,
			{ type: "custom", id: "st-hyb-halved", parentId: null, timestamp: "2026-12-06T00:30:00.000Z", customType: STATE_ENTRY_TYPE, data: halveAfterUnlock.state! },
		]);
		writeSessionJsonl(roll1.newSessionFile, roll1.newSessionId, dir, s2Halved, s1File);
		const snap2Halved = buildActiveBranchSnapshot(s2Halved, MODEL);
		// Live turn 1 segment and hybrid turns 2-5 segment remain distinct; hybrid keeps archivedStartEntryId="u2".
		expect(snap2Halved.state.segments).toHaveLength(2);
		expect(snap2Halved.state.segments[0]!.startTurn).toBe(1);
		expect(snap2Halved.state.segments[0]!.endTurn).toBe(1);
		const survivingHybrid = snap2Halved.state.segments[1]!;
		expect(survivingHybrid.startTurn).toBe(2);
		expect(survivingHybrid.endTurn).toBe(5);
		expect(survivingHybrid.archivedStartEntryId).toBe("u2");

		// Verbatim retrieval by segmentId on the surviving hybrid segment still loads archived S1 turns 2-3!
		const cache = new ArchiveCache();
		const retrieval = await buildRetrievalSnapshot(
			snap2Halved,
			cache,
			{ segmentId: survivingHybrid.id },
			{ liveSessionFile: roll1.newSessionFile, sessionsRoot: dir },
		);
		expect(retrieval.missingArchives).toEqual([]);
		const page = readBranchPage(retrieval.snapshot, { segmentId: survivingHybrid.id, maxChars: 20_000 });
		expect(page.text).toContain("NEEDLE-HYB-ARCH-T2");
		expect(page.text).toContain("NEEDLE-HYB-ARCH-T3");
		expect(page.text).toContain("NEEDLE-HYB-LIVE-T4");
		expect(page.text).toContain("NEEDLE-HYB-LIVE-T5");
	});

	test("v0.3.6 (omp 19.8.4 parity): rollover carries model_preset and does not promote fallback-hop thinking to a saved choice", async () => {
		const dir = makeTmpDir();
		const s1File = join(dir, "2026-12-19T00-00-00-000Z_s1-preset.jsonl");
		const seg1: FoldSegment = {
			id: "L1-001",
			level: 1,
			startEntryId: "u1",
			endEntryId: "a1",
			startTurn: 1,
			endTurn: 1,
			startTimestamp: Date.UTC(2026, 11, 6, 0, 1, 0),
			endTimestamp: Date.UTC(2026, 11, 6, 0, 1, 1),
			rawTokens: 200,
			summaryTokens: 40,
			toolsUsed: [],
			authoredByModel: `${MODEL.provider}/${MODEL.id}`,
			summary: "Memory of turn 1.",
			createdAt: Date.UTC(2026, 11, 6, 0, 2, 0),
		};
		const state1: AutobioStateV1 = {
			...createEmptyAutobioState(),
			segments: [seg1],
			nextSeq: 2,
			commitLeafEntryId: "a1",
			prefixCommitLeafEntryId: "a1",
			prefixGeneration: 1,
		};
		const branch1 = linkLinear([
			{ type: "model_change", id: "mc1", parentId: null, timestamp: "2026-12-19T00:00:01.000Z", model: "anthropic/claude-sonnet-4-5", role: "default" },
			{
				type: "model_preset",
				id: "mp1",
				parentId: null,
				timestamp: "2026-12-19T00:00:01.500Z",
				preset: "deep-work",
				roles: { default: "anthropic/claude-sonnet-4-5:high" },
			},
			// Retry-fallback hop with its own thinking_level_change and NO prior saved thinking choice:
			{
				type: "model_change",
				id: "mc-fb",
				parentId: null,
				timestamp: "2026-12-19T00:00:02.000Z",
				model: "openai/gpt-5",
				role: "fallback",
				resolvedModelIsFallback: true,
			},
			{
				type: "thinking_level_change",
				id: "tc-fb",
				parentId: null,
				timestamp: "2026-12-19T00:00:02.100Z",
				thinkingLevel: "high",
				configured: "high",
			},
			...makeTurnEntries(1, "Turn 1 folded", "Answer 1"),
			{ type: "custom", id: "st1", parentId: null, timestamp: "2026-12-19T00:00:05.000Z", customType: STATE_ENTRY_TYPE, data: state1 },
			...makeTurnEntries(2, "Turn 2 tail", "Answer 2"),
		]);
		writeSessionJsonl(s1File, "s1-preset", dir, branch1);

		const snap1 = buildActiveBranchSnapshot(branch1, MODEL);
		const rolled = buildRolledOverSession({
			sessionId: "s1-preset",
			sessionFile: s1File,
			cwd: dir,
			branch: branch1,
			snapshot: snap1,
		});
		writeRolledOverSessionFile(rolled);

		const origCtx = buildSessionContext(branch1 as unknown as SessionEntry[], branch1.at(-1)!.id);
		const rolledCtx = buildSessionContext(rolled.entries as unknown as SessionEntry[], rolled.entries.at(-1)!.id);
		expect(origCtx.hasSavedThinkingEntry).toBe(false);
		expect(origCtx.configuredThinkingLevel).toBeUndefined();
		expect(rolledCtx.hasSavedThinkingEntry).toBe(false);
		expect(rolledCtx.configuredThinkingLevel).toBeUndefined();
		expect(rolled.entries.some(e => e.type === "thinking_level_change")).toBe(false);

		const reopened = await SessionManager.open(rolled.newSessionFile, undefined, undefined, {
			throwIfMissing: true,
			initialCwd: dir,
			suppressBreadcrumb: true,
		});
		try {
			expect(reopened.getModelPreset()).toEqual({
				preset: "deep-work",
				roles: { default: "anthropic/claude-sonnet-4-5:high" },
			});
		} finally {
			await reopened.close();
		}
	});

	test("v0.3.7 (omp 19.8.11 parity): host prunes keep folded memories applied, originals retrievable, and survive rollover", async () => {
		const dir = makeTmpDir();
		const sm = await openEmptySession(dir);
		const readTurn = (n: number, original: string): { user: string; result: string; reply: string } => {
			const [question, answer] = makeTurnEntries(n, `Turn ${n}`, `Answer ${n}`);
			const reply = answer!.message as unknown as AssistantMessage;
			const ts = reply.timestamp;
			const user = sm.appendMessage(question!.message as never);
			sm.appendMessage({
				...reply,
				content: [{ type: "toolCall", id: `call-${n}`, name: "read", arguments: { path: "NOTES.md" } }],
				stopReason: "toolUse",
			});
			const result = sm.appendMessage({
				role: "toolResult",
				toolCallId: `call-${n}`,
				toolName: "read",
				content: [{ type: "text", text: original }],
				isError: false,
				timestamp: ts + 1,
			});
			return { user, result, reply: sm.appendMessage({ ...reply, timestamp: ts + 2 }) };
		};
		const original1 = `ORIGINAL-ONE ${"first draft ".repeat(200)}`;
		const original2 = `ORIGINAL-TWO ${"second draft ".repeat(200)}`;
		const t1 = readTurn(1, original1);
		const t2 = readTurn(2, original2);
		// One host pass (`SessionMaintenance.#pruneStaleToolResults`) pruning a turn that gets folded and one that is kept.
		await sm.appendShakeDelta({
			at: Date.now(),
			ops: [
				{ kind: "prune", entryId: t1.result, toolCallId: "call-1", notice: "[pruned one]" },
				{ kind: "prune", entryId: t2.result, toolCallId: "call-2", notice: "[pruned two]" },
			],
		});
		const segment: FoldSegment = {
			id: "L1-001",
			level: 1,
			startEntryId: t1.user,
			endEntryId: t1.reply,
			startTurn: 1,
			endTurn: 1,
			startTimestamp: Date.UTC(2026, 11, 6, 0, 1, 0),
			endTimestamp: Date.UTC(2026, 11, 6, 0, 1, 1),
			rawTokens: 800,
			summaryTokens: 40,
			toolsUsed: ["read"],
			authoredByModel: `${MODEL.provider}/${MODEL.id}`,
			summary: "Memory of turn 1.",
			createdAt: Date.UTC(2026, 11, 6, 0, 2, 0),
		};
		sm.appendCustomEntry(STATE_ENTRY_TYPE, {
			...createEmptyAutobioState(),
			segments: [segment],
			nextSeq: 2,
			commitLeafEntryId: t2.reply,
			prefixGeneration: 1,
		});
		await sm.flush();

		const branch = sm.getBranch() as unknown as BranchEntryLike[];
		const snapshot = buildActiveBranchSnapshot(branch, MODEL, {
			modelBranch: sm.getModelBranchView() as unknown as BranchEntryLike[],
		});
		const compiled = compileContextView({ messages: sm.buildSessionContext().messages, snapshot, model: MODEL });
		expect(compiled.failOpenReason).toBeUndefined();
		expect(compiled.replacedSegmentIds).toEqual(["L1-001"]);
		expect(JSON.stringify(compiled.messages)).toContain("[pruned two]");
		expect(JSON.stringify(compiled.messages)).not.toContain("ORIGINAL-");
		// Occupancy is priced as sent; retrieval reads the journal original, whichever reader policy applies.
		const pruned = snapshot.records.find(r => r.entryId === t1.result)!;
		expect(pruned.estimatedTokens).toBeLessThan(50);
		for (const omitThinking of [false, true]) {
			expect(readBranchPage(snapshot, { segmentId: "L1-001", maxChars: 20_000, omitThinking }).text).toContain("ORIGINAL-ONE");
		}

		const rolled = buildRolledOverSession({
			sessionId: sm.getSessionId(),
			sessionFile: sm.getSessionFile()!,
			cwd: dir,
			branch,
			snapshot,
		});
		writeRolledOverSessionFile(rolled);
		await sm.close();
		const reopened = await SessionManager.open(rolled.newSessionFile, undefined, undefined, {
			throwIfMissing: true,
			initialCwd: dir,
			suppressBreadcrumb: true,
		});
		try {
			const sent = JSON.stringify(reopened.buildSessionContext().messages);
			expect(sent).toContain("[pruned two]");
			expect(sent).not.toContain("ORIGINAL-TWO");
			const kept = reopened.getBranch();
			expect(JSON.stringify(kept)).toContain("ORIGINAL-TWO");
			// The op for the archived turn has no target in the successor and is not carried.
			expect(JSON.stringify(kept)).not.toContain("[pruned one]");
			const archived = await buildRetrievalSnapshot(
				buildActiveBranchSnapshot(kept as unknown as BranchEntryLike[], MODEL),
				new ArchiveCache(),
				{ segmentId: "L1-001" },
				{ liveSessionFile: rolled.newSessionFile },
			);
			for (const omitThinking of [false, true]) {
				expect(readBranchPage(archived.snapshot, { segmentId: "L1-001", maxChars: 20_000, omitThinking }).text).toContain("ORIGINAL-ONE");
			}
		} finally {
			await reopened.close();
		}
	});

	test("v0.3.7: `/shake thinking` keeps turn numbering, folded memories and archives intact around interrupted turns", async () => {
		const dir = makeTmpDir();
		const sm = await openEmptySession(dir);
		let n = 0;
		const append = (message: Record<string, unknown>): string =>
			sm.appendMessage({ ...message, timestamp: Date.UTC(2026, 11, 6, 1, 0, n++) } as never);
		const assistantFields = makeTurnEntries(1, "", "")[1]!.message as Record<string, unknown>;
		const interrupted = (label: string, visible: string) => {
			const user = append({ role: "user", content: `Q-${label}` });
			const thinking = { type: "thinking", thinking: `REASONING-${label}` };
			const content = visible ? [thinking, { type: "text", text: visible }] : [thinking];
			const reply = append({ ...assistantFields, content, stopReason: "aborted" });
			const note = sm.appendCustomMessageEntry("interrupted-thinking", `NOTE-${label}`, false, undefined, "agent");
			return { user, reply, note };
		};
		const plain = (label: string) => ({
			user: append({ role: "user", content: `Q-${label}` }),
			reply: append({ ...assistantFields, content: [{ type: "text", text: `A-${label}` }] }),
		});
		const folded = [interrupted("1", "PARTIAL-1"), interrupted("2", "")];
		const lastFolded = plain("3");
		const kept = [interrupted("4", "PARTIAL-4"), interrupted("5", "")];
		plain("6");
		const turnsOf = (snapshot: ReturnType<typeof buildActiveBranchSnapshot>) => snapshot.turns.map(t => [t.turn, t.startEntryId]);
		const viewOf = (m: SessionManager) =>
			buildActiveBranchSnapshot(m.getBranch() as unknown as BranchEntryLike[], MODEL, {
				modelBranch: m.getModelBranchView() as unknown as BranchEntryLike[],
			});
		const before = turnsOf(viewOf(sm));
		expect(before.map(([turn]) => turn)).toEqual([1, 2, 3, 4, 5, 6]);
		// What `SessionMaintenance.shake("thinking")` records for each interrupted turn.
		await sm.appendShakeDelta({
			at: Date.now(),
			ops: [...folded, ...kept].flatMap(t => [
				{ kind: "thinking" as const, entryId: t.reply },
				{ kind: "suppressNote" as const, entryId: t.note },
			]),
		});
		const shaken = viewOf(sm);
		expect(turnsOf(shaken)).toEqual(before);
		for (const id of [folded[0]!.note, folded[1]!.reply]) expect(shaken.records.find(r => r.entryId === id)!.estimatedTokens).toBe(0);

		const segment = (id: string, startEntryId: string, endEntryId: string, startTurn: number, endTurn: number): FoldSegment => ({
			id,
			level: 1,
			startEntryId,
			endEntryId,
			startTurn,
			endTurn,
			startTimestamp: Date.UTC(2026, 11, 6, 1, 0, 0),
			endTimestamp: Date.UTC(2026, 11, 6, 1, 0, 30),
			rawTokens: 100,
			summaryTokens: 10,
			toolsUsed: [],
			authoredByModel: `${MODEL.provider}/${MODEL.id}`,
			summary: `Memory ${id}.`,
			createdAt: Date.UTC(2026, 11, 6, 2, 0, 0),
		});
		const firstFold = {
			...createEmptyAutobioState(),
			segments: [segment("L1-001", folded[0]!.user, lastFolded.reply, 1, 3)],
			nextSeq: 2,
			commitLeafEntryId: sm.getLeafId(),
			prefixGeneration: 1,
		};
		sm.appendCustomEntry(STATE_ENTRY_TYPE, firstFold);
		await sm.flush();
		const snapshot = viewOf(sm);
		const compiled = compileContextView({ messages: sm.buildSessionContext().messages, snapshot, model: MODEL });
		expect(compiled.failOpenReason).toBeUndefined();
		expect(compiled.replacedSegmentIds).toEqual(["L1-001"]);
		expect(JSON.stringify(compiled.messages)).toContain("PARTIAL-4");
		expect(JSON.stringify(compiled.messages)).not.toMatch(/PARTIAL-1|NOTE-|REASONING-/);

		const rolled = buildRolledOverSession({
			sessionId: sm.getSessionId(),
			sessionFile: sm.getSessionFile()!,
			cwd: dir,
			branch: sm.getBranch() as unknown as BranchEntryLike[],
			snapshot,
		});
		writeRolledOverSessionFile(rolled);
		await sm.close();
		const reopened = await SessionManager.open(rolled.newSessionFile, undefined, undefined, {
			throwIfMissing: true,
			initialCwd: dir,
			suppressBreadcrumb: true,
		});
		try {
			// The host keeps an aborted reply only next to its note, so both the note and its suppression must be carried.
			const sent = JSON.stringify(reopened.buildSessionContext().messages);
			expect(sent).toContain("PARTIAL-4");
			expect(sent).not.toMatch(/NOTE-|REASONING-/);
			const successor = viewOf(reopened);
			expect(turnsOf(successor)).toEqual(before.slice(3));
			const archived = await buildRetrievalSnapshot(successor, new ArchiveCache(), { segmentId: "L1-001" }, { liveSessionFile: rolled.newSessionFile });
			expect(archived.missingArchives).toEqual([]);
			expect(readBranchPage(archived.snapshot, { segmentId: "L1-001", maxChars: 20_000 }).text).toMatch(/PARTIAL-1[\s\S]*NOTE-1[\s\S]*NOTE-2/);
			// A later fold over the carried interrupted turns still applies (a note opens the turn after its reply).
			const later = {
				...successor.state,
				segments: [...successor.state.segments, segment("L1-002", kept[0]!.user, kept[1]!.reply, 4, 5)],
				nextSeq: 3,
			};
			const refolded = compileContextView({ messages: reopened.buildSessionContext().messages, snapshot: successor, state: later, model: MODEL });
			expect(refolded.failOpenReason).toBeUndefined();
			expect(refolded.replacedSegmentIds).toEqual(["L1-001", "L1-002"]);
			expect(JSON.stringify(refolded.messages)).not.toContain("PARTIAL-4");
		} finally {
			await reopened.close();
		}
	});

	test("v0.3.7: a fold over failed replies still applies once the host rebuilds the context without them", async () => {
		const sm = await openEmptySession(makeTmpDir());
		const reply = makeTurnEntries(1, "", "")[1]!.message as unknown as AssistantMessage;
		let ts = reply.timestamp;
		const ask = (content: string) => sm.appendMessage({ role: "user", content, timestamp: ts++ });
		const first = ask("Q1");
		sm.appendMessage({ ...reply, content: [{ type: "text", text: "PARTIAL" }], stopReason: "aborted", timestamp: ts++ });
		ask("Q2");
		sm.appendMessage({
			...reply,
			content: [{ type: "toolCall", id: "call-failed", name: "read", arguments: {} }],
			stopReason: "error",
			errorMessage: "connection lost",
			timestamp: ts++,
		});
		const result = sm.appendMessage({
			role: "toolResult",
			toolCallId: "call-failed",
			toolName: "read",
			content: [{ type: "text", text: "not executed" }],
			isError: true,
			timestamp: ts++,
		});
		ask("Q3");
		const commitLeafEntryId = sm.appendMessage({ ...reply, content: [{ type: "text", text: "done" }], timestamp: ts++ });
		const segment: FoldSegment = {
			id: "L1-001",
			level: 1,
			startEntryId: first,
			endEntryId: result,
			startTurn: 1,
			endTurn: 2,
			startTimestamp: 1,
			endTimestamp: 2,
			rawTokens: 100,
			summaryTokens: 10,
			toolsUsed: ["read"],
			authoredByModel: `${MODEL.provider}/${MODEL.id}`,
			summary: "Memory of two failed turns.",
			createdAt: 3,
		};
		const state = { ...createEmptyAutobioState(), segments: [segment], nextSeq: 2, commitLeafEntryId, prefixGeneration: 1 };
		const snapshot = buildActiveBranchSnapshot(sm.getBranch() as unknown as BranchEntryLike[], MODEL);
		const messages = sm.buildSessionContext().messages;
		expect(messages.map(message => message.role)).toEqual(["user", "user", "user", "assistant"]);
		// As `ExtensionRunner.emitContext` does before the first `context` handler.
		for (const [index, message] of messages.entries()) setContextHistoryIndex(message, index);
		const compiled = compileContextView({ messages, snapshot, state, model: MODEL });
		expect(compiled.failOpenReason).toBeUndefined();
		expect(compiled.messages!.map(message => message.role)).toEqual(["user", "user", "assistant"]);
		// A successful reply missing from the request is still someone else's rewrite, never the host's.
		const tampered = compileContextView({
			messages: messages.slice(0, -1),
			snapshot,
			state: { ...state, segments: [{ ...segment, endEntryId: commitLeafEntryId, endTurn: 3 }] },
			model: MODEL,
		});
		expect(tampered.failOpenReason).toContain("is missing from this request");
		await sm.close();
	});

	test("v0.3.7: archived turns keep their text and the reader policy that applied to them live", async () => {
		const dir = makeTmpDir();
		const sm = await openEmptySession(dir);
		const [question, answer] = makeTurnEntries(1, "Turn 1", "Answer 1");
		const reply = answer!.message as unknown as AssistantMessage;
		const user = sm.appendMessage(question!.message as never);
		const calls = ["read", "autobio_search"].map(name => ({ type: "toolCall" as const, id: `call-${name}`, name, arguments: {} }));
		sm.appendMessage({ ...reply, content: calls, stopReason: "toolUse" });
		for (const [toolName, text] of [["read", "FILE-BODY"], ["autobio_search", "QUOTED-REASONING"]] as const) {
			sm.appendMessage({
				role: "toolResult",
				toolCallId: `call-${toolName}`,
				toolName,
				content: [{ type: "text", text }],
				isError: false,
				timestamp: reply.timestamp + 1,
			});
		}
		const refused = sm.appendMessage({
			...reply,
			content: [{ type: "text", text: "REFUSED-TEXT" }],
			stopReason: "error",
			errorMessage: "Refusal (reasoning_extraction)",
			timestamp: reply.timestamp + 2,
		});
		for (const entry of makeTurnEntries(2, "Turn 2", "Answer 2")) sm.appendMessage(entry.message as never);
		sm.appendCustomEntry(STATE_ENTRY_TYPE, {
			...createEmptyAutobioState(),
			segments: [
				{
					id: "L1-001",
					level: 1,
					startEntryId: user,
					endEntryId: refused,
					startTurn: 1,
					endTurn: 1,
					startTimestamp: 1,
					endTimestamp: 2,
					rawTokens: 100,
					summaryTokens: 10,
					toolsUsed: ["read"],
					authoredByModel: `${MODEL.provider}/${MODEL.id}`,
					summary: "Memory of turn 1.",
					createdAt: 3,
				},
			],
			nextSeq: 2,
			commitLeafEntryId: sm.getLeafId(),
			prefixGeneration: 1,
		});
		await sm.flush();
		const branch = sm.getBranch() as unknown as BranchEntryLike[];
		const live = buildActiveBranchSnapshot(branch, MODEL);
		const rolled = buildRolledOverSession({
			sessionId: sm.getSessionId(),
			sessionFile: sm.getSessionFile()!,
			cwd: dir,
			branch,
			snapshot: live,
		});
		writeRolledOverSessionFile(rolled);
		await sm.close();
		const archived = await buildRetrievalSnapshot(
			buildActiveBranchSnapshot(rolled.entries as unknown as BranchEntryLike[], MODEL),
			new ArchiveCache(),
			{ segmentId: "L1-001" },
			{ liveSessionFile: rolled.newSessionFile },
		);
		expect(archived.missingArchives).toEqual([]);
		for (const omitThinking of [false, true]) {
			const read = (s: typeof live) => readBranchPage(s, { segmentId: "L1-001", maxChars: 20_000, omitThinking }).text;
			const text = read(archived.snapshot);
			expect(text).toBe(read(live));
			expect(text).toContain("FILE-BODY");
			expect(text.includes("QUOTED-REASONING")).toBe(!omitThinking);
			expect(text.includes("REFUSED-TEXT")).toBe(!omitThinking);
		}
	});

	test("v0.3.7 (omp 19.8.11 parity): rollover keeps role edits recorded on no preset (`preset: null` with roles)", async () => {
		const dir = makeTmpDir();
		const sm = await openEmptySession(dir);
		for (const entry of makeTurnEntries(1, "Turn 1", "Answer 1")) sm.appendMessage(entry.message as never);
		sm.appendModelPreset({ roles: { smol: "anthropic/claude-haiku-5-5" } });
		await sm.flush();
		const branch = sm.getBranch() as unknown as BranchEntryLike[];
		const rolled = buildRolledOverSession({
			sessionId: sm.getSessionId(),
			sessionFile: sm.getSessionFile()!,
			cwd: dir,
			branch,
			snapshot: buildActiveBranchSnapshot(branch, MODEL),
		});
		writeRolledOverSessionFile(rolled);
		await sm.close();
		const reopened = await SessionManager.open(rolled.newSessionFile, undefined, undefined, {
			throwIfMissing: true,
			initialCwd: dir,
			suppressBreadcrumb: true,
		});
		try {
			expect(reopened.getModelPreset()).toEqual({ roles: { smol: "anthropic/claude-haiku-5-5" } });
		} finally {
			await reopened.close();
		}
	});

	test("v0.3.6: clearing sampling overrides off-branch after a first rollover does not resurrect them on a second rollover", async () => {
		const dir = makeTmpDir();
		const s1File = join(dir, "2026-12-19T00-10-00-000Z_s1-sampling.jsonl");
		const seg1: FoldSegment = {
			id: "L1-001",
			level: 1,
			startEntryId: "u1",
			endEntryId: "a1",
			startTurn: 1,
			endTurn: 1,
			startTimestamp: Date.UTC(2026, 11, 6, 0, 1, 0),
			endTimestamp: Date.UTC(2026, 11, 6, 0, 1, 1),
			rawTokens: 200,
			summaryTokens: 40,
			toolsUsed: [],
			authoredByModel: `${MODEL.provider}/${MODEL.id}`,
			summary: "Memory of turn 1.",
			createdAt: Date.UTC(2026, 11, 6, 0, 2, 0),
		};
		const state1: AutobioStateV1 = {
			...createEmptyAutobioState(),
			segments: [seg1],
			nextSeq: 2,
			commitLeafEntryId: "a1",
			prefixCommitLeafEntryId: "a1",
			prefixGeneration: 1,
		};
		const branch1 = linkLinear([
			...makeTurnEntries(1, "Turn 1 folded", "Answer 1"),
			{ type: "custom", id: "st1", parentId: null, timestamp: "2026-12-19T00:10:05.000Z", customType: STATE_ENTRY_TYPE, data: state1 },
			...makeTurnEntries(2, "Turn 2 tail", "Answer 2"),
		]);
		writeSessionJsonl(s1File, "s1-sampling", dir, branch1);

		// First rollover writes `{ temperature: 0.2 }` directly onto S2's branch.
		const roll1 = buildRolledOverSession({
			sessionId: "s1-sampling",
			sessionFile: s1File,
			cwd: dir,
			branch: branch1,
			snapshot: buildActiveBranchSnapshot(branch1, MODEL),
			samplingOverrides: { temperature: 0.2 },
		});
		writeRolledOverSessionFile(roll1);

		// Open S2 with real host SessionManager and clear the last sampling override off-branch (`{}`),
		// mirroring `AgentSession.setSamplingOverride("temperature", undefined)`.
		const sm2 = await SessionManager.open(roll1.newSessionFile, undefined, undefined, {
			throwIfMissing: true,
			initialCwd: dir,
			suppressBreadcrumb: true,
		});
		let roll2File: string;
		try {
			expect(sm2.getSamplingOverrides()).toEqual({ temperature: 0.2 });
			sm2.appendSamplingChange({});
			await sm2.flush();
			expect(sm2.getSamplingOverrides()).toEqual({});
			// Confirm the stale `sampling_change` is STILL on S2's branch while the `{}` clear sits off-branch.
			const s2Branch = sm2.getBranch() as unknown as BranchEntryLike[];
			expect(s2Branch.some(e => e.type === "sampling_change")).toBe(true);

			const roll2 = buildRolledOverSession({
				sessionId: sm2.getSessionId(),
				sessionFile: roll1.newSessionFile,
				cwd: dir,
				branch: s2Branch,
				snapshot: buildActiveBranchSnapshot(s2Branch, MODEL),
				samplingOverrides: sm2.getSamplingOverrides(),
			});
			writeRolledOverSessionFile(roll2);
			roll2File = roll2.newSessionFile;
			expect(roll2.entries.some(e => e.type === "sampling_change")).toBe(false);
		} finally {
			await sm2.close();
		}

		// Reopening S3 must NOT resurrect `temperature: 0.2`.
		const sm3 = await SessionManager.open(roll2File, undefined, undefined, {
			throwIfMissing: true,
			initialCwd: dir,
			suppressBreadcrumb: true,
		});
		try {
			expect(sm3.getSamplingOverrides()).toBeUndefined();
		} finally {
			await sm3.close();
		}
	});
});
