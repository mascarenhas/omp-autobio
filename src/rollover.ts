// `/autobio roll`: archive folded history into the existing immutable session file and create a
// lean successor session carrying the bound config, compiled memory segments, archiveChain,
// turn-numbering anchors, session settings/todos, non-swarm artifacts, and verbatim Tail.

import { randomBytes } from "node:crypto";
import {
	cpSync,
	existsSync,
	lstatSync,
	mkdirSync,
	readdirSync,
	realpathSync,
	renameSync,
	rmSync,
	statSync,
	unlinkSync,
	writeFileSync,
} from "node:fs";
import { dirname, join, resolve } from "node:path";
import { CURRENT_SESSION_VERSION, type SessionHeader, type SessionTitleSource } from "@oh-my-pi/pi-coding-agent/session/session-entries";
import { mintSessionId } from "@oh-my-pi/pi-coding-agent/session/session-manager";
import { serializeTitleSlot } from "@oh-my-pi/pi-coding-agent/session/session-title-slot";
import { SHAKE_DELTA_TYPE } from "@oh-my-pi/pi-coding-agent/session/shake-delta";
import { getLatestTodoPhasesFromEntries, USER_TODO_EDIT_CUSTOM_TYPE } from "@oh-my-pi/pi-coding-agent/tools/todo";
import {
	type BranchEntryLike,
	buildActiveBranchSnapshot,
	countArchivedTurns,
	isRecord,
	segmentBranchStart,
} from "./branch.ts";
import { ARCHIVE_ANCHOR_ENTRY_TYPE, CONFIG_ENTRY_TYPE, STATE_ENTRY_TYPE } from "./env.ts";
import type {
	ActiveBranchSnapshot,
	ArchiveAnchorRecord,
	AutobioArchiveEntry,
	AutobioArchiveSpan,
	AutobioSessionConfigEntry,
	AutobioStateV1,
	FoldSegment,
	InheritedCompactionSummary,
	TurnUnit,
} from "./types.ts";

export interface RolloverSourceSession {
	sessionId: string;
	sessionFile: string;
	cwd: string;
	title?: string;
	titleSource?: SessionTitleSource;
	additionalDirectories?: string[];
	branch: readonly BranchEntryLike[];
	snapshot: ActiveBranchSnapshot;
	/** Journal-wide sampling overrides from `SessionManager.getSamplingOverrides()` (which may sit off-branch). */
	samplingOverrides?: unknown;
	/** Optional override for session-local config entry (defaults to `snapshot.sessionConfigEntry`). */
	sessionConfigEntry?: AutobioSessionConfigEntry;
	now?: () => number;
}

export interface BuiltRolloverSession {
	newSessionId: string;
	newSessionFile: string;
	header: SessionHeader;
	entries: Array<Record<string, unknown> & { id: string; parentId: string | null; type: string; timestamp: string }>;
	state: AutobioStateV1;
	serialized: string;
	stats: {
		oldEntryCount: number;
		newEntryCount: number;
		keptTurnCount: number;
		newlyArchivedTurns: number;
		totalArchivedTurns: number;
		archiveCount: number;
		segmentCount: number;
		droppedEntryCount: number;
	};
}

function fileSafeTimestamp(iso: string): string {
	return iso.replace(/[:.]/g, "-");
}

function generateUniqueId(used: Set<string>): string {
	for (let attempt = 0; attempt < 64; attempt++) {
		const id = randomBytes(4).toString("hex");
		if (!used.has(id)) {
			used.add(id);
			return id;
		}
	}
	throw new Error("failed to allocate a unique session entry ID");
}

/** Exact parity with `SessionManager` `resetUsageCost` (`session-manager.ts:509-516`). */
function zeroUsageBilling(usage: unknown): void {
	if (!isRecord(usage)) return;
	usage.cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 };
	delete usage.credits;
	delete usage.premiumRequests;
	delete usage.aiu;
	delete usage.aiuMissing;
}

function isTaskToolDetails(details: unknown): details is Record<string, unknown> & { results: unknown[] } {
	return isRecord(details) && Array.isArray(details.results);
}

/** Exact parity with `SessionManager` `resetTaskResultBilling` (`session-manager.ts:519-543`). */
function resetTaskBillingInDetails(details: unknown): void {
	if (!isTaskToolDetails(details)) return;
	if (isRecord(details.usage)) zeroUsageBilling(details.usage);
	for (const item of details.results) {
		if (!isRecord(item)) continue;
		if (isRecord(item.usage)) zeroUsageBilling(item.usage);
		if (isRecord(item.extractedToolData) && Array.isArray(item.extractedToolData.task)) {
			for (const sub of item.extractedToolData.task) resetTaskBillingInDetails(sub);
		}
	}
	if (Array.isArray(details.progress)) {
		for (const item of details.progress) {
			if (!isRecord(item)) continue;
			if (typeof item.cost === "number") item.cost = 0;
			resetTaskBillingInDetails(item.inflightTaskDetails);
			if (isRecord(item.extractedToolData) && Array.isArray(item.extractedToolData.task)) {
				for (const sub of item.extractedToolData.task) resetTaskBillingInDetails(sub);
			}
		}
	}
}

/** Deep-clones a raw persisted entry and zeros inherited billing attribution (mirroring `SessionManager.forkFrom`). */
function cloneEntryWithResetCost(raw: BranchEntryLike): Record<string, unknown> {
	const copy = structuredClone(raw) as unknown as Record<string, unknown>;
	delete copy.activeLeafId;
	if (copy.type === "message" && isRecord(copy.message)) {
		zeroUsageBilling(copy.message.usage);
		if (copy.message.role === "toolResult" && copy.message.toolName === "task") {
			resetTaskBillingInDetails(copy.message.details);
		}
	}
	return copy;
}

/**
 * Extracts effective host runtime settings scanning the ENTIRE branch (matching `buildSessionContext`
 * `session-context.ts:462-511`, which crosses `/clear` boundaries) plus journal-wide sampling overrides.
 */
function extractCarriedSettingsEntries(
	branch: readonly BranchEntryLike[],
	samplingOverrides: unknown,
): Array<Record<string, unknown>> {
	const modelByRole = new Map<string, Record<string, unknown>>();
	let lastRawModelRole: string | undefined;
	let lastFallbackEntry: Record<string, unknown> | undefined;
	let inferredDefaultModel: string | undefined;
	let hasExplicitDefaultModel = false;
	let lastThinkingChange: Record<string, unknown> | undefined;
	let preFallbackThinking: Record<string, unknown> | undefined;
	let thinkingFromFallbackHop = false;
	let hasSavedThinkingEntry = false;
	let lastServiceTierChange: Record<string, unknown> | undefined;
	let lastModelPreset: Record<string, unknown> | undefined;
	let lastModeChange: Record<string, unknown> | undefined;
	let branchSamplingChange: Record<string, unknown> | undefined;

	let previous: Record<string, unknown> | undefined;
	for (const entry of branch) {
		const raw = entry as unknown as Record<string, unknown>;
		if (raw.type === "thinking_level_change") {
			lastThinkingChange = raw;
			thinkingFromFallbackHop = previous?.type === "model_change" && previous.resolvedModelIsFallback === true;
			if (!thinkingFromFallbackHop) hasSavedThinkingEntry = true;
		} else if (raw.type === "model_change") {
			if (raw.resolvedModelIsFallback !== true) {
				preFallbackThinking = undefined;
			} else if (!preFallbackThinking && hasSavedThinkingEntry && lastThinkingChange) {
				preFallbackThinking = lastThinkingChange;
			}
			const role = typeof raw.role === "string" && raw.role.length > 0 ? raw.role : "default";
			lastRawModelRole = role;
			if (role === "default" && raw.resolvedModelIsFallback !== true) {
				hasExplicitDefaultModel = true;
			}
			// Preserve per-role model selections in LAST-OCCURRENCE order (`delete` then `set` so Map
			// iteration reflects the newest active role for `getRestorableSessionModels`); drop
			// ephemeral retry-fallback hops while recording `lastRawModelRole` for fallback→default restore.
			if (raw.resolvedModelIsFallback !== true && role !== "fallback") {
				modelByRole.delete(role);
				modelByRole.set(role, raw);
			} else if (role === "fallback") {
				lastFallbackEntry = raw;
			}
		} else if (raw.type === "message" && isRecord(raw.message) && raw.message.role === "assistant") {
			if (
				!hasExplicitDefaultModel &&
				typeof raw.message.provider === "string" &&
				typeof raw.message.model === "string" &&
				raw.message.model !== "<synthetic>"
			) {
				inferredDefaultModel = `${raw.message.provider}/${raw.message.model}`;
			}
		} else if (raw.type === "service_tier_change") {
			lastServiceTierChange = raw;
		} else if (raw.type === "model_preset") {
			if (raw.preset === null || typeof raw.preset === "string") lastModelPreset = raw;
		} else if (raw.type === "mode_change") {
			lastModeChange = raw.mode === "plan_paused" || raw.mode === "none" ? undefined : raw;
		} else if (raw.type === "sampling_change") {
			branchSamplingChange = raw;
		}
		previous = raw;
	}

	// Match host `buildSessionContext` (omp 19.8.4 `session-context.ts:524-585`): a thinking change
	// written solely by a retry-fallback hop is never a saved choice (`hasSavedThinkingEntry === false`).
	const effectiveThinking =
		preFallbackThinking && thinkingFromFallbackHop
			? preFallbackThinking
			: hasSavedThinkingEntry
				? lastThinkingChange
				: undefined;
	const out: Array<Record<string, unknown>> = [];
	const pushClone = (raw: Record<string, unknown> | undefined): void => {
		if (!raw) return;
		const copy = structuredClone(raw);
		delete copy.activeLeafId;
		out.push(copy);
	};
	// Match host `getRestorableSessionModels(models, lastModelChangeRole)` fallback→default semantics:
	// when the source branch ended on an ephemeral `fallback` hop, restoring must prefer `default`
	// (not an earlier `temporary` role).
	if (lastRawModelRole === "fallback") {
		const def = modelByRole.get("default");
		if (def) {
			modelByRole.delete("default");
			modelByRole.set("default", def);
		} else if (inferredDefaultModel) {
			modelByRole.set("default", { type: "model_change", model: inferredDefaultModel, role: "default" });
		} else if (lastFallbackEntry) {
			modelByRole.set("fallback", lastFallbackEntry);
		}
	}
	for (const modelEntry of modelByRole.values()) pushClone(modelEntry);
	pushClone(effectiveThinking);
	pushClone(lastServiceTierChange);
	pushClone(lastModelPreset);
	pushClone(lastModeChange);
	if (samplingOverrides !== undefined) {
		if (isRecord(samplingOverrides) && Object.keys(samplingOverrides).length > 0) {
			out.push({
				type: "sampling_change",
				sampling: structuredClone(samplingOverrides),
			});
		}
		// An authoritative empty `{}` snapshot from `SessionManager.getSamplingOverrides()` means the
		// user cleared sampling overrides off-branch (`agent-session.ts:9391-9401`); never fall back to
		// an older `sampling_change` left on the branch from a prior rollover.
	} else {
		pushClone(branchSamplingChange);
	}
	return out;
}

/**
 * The host's branch-local model-view edits (`/shake`, stale-result prunes) that still target a copied
 * turn. Copied turns keep their journal originals, so without these the successor would send the
 * unpruned results again. `marker` is dropped: it reports savings of the whole source pass.
 */
function carriedShakeDeltas(
	branch: readonly BranchEntryLike[],
	copiedEntryIds: ReadonlySet<string>,
): Array<Record<string, unknown>> {
	const out: Array<Record<string, unknown>> = [];
	for (const entry of branch) {
		const raw = entry as unknown as Record<string, unknown>;
		if (raw.type !== "custom" || raw.customType !== SHAKE_DELTA_TYPE || !isRecord(raw.data)) continue;
		const { at, ops, anchor } = raw.data;
		if (!Array.isArray(ops)) continue;
		// An exchange edit rewrites the call and its result together; turn units never part the two.
		const kept = ops.filter(op => isRecord(op) && copiedEntryIds.has(String(op.entryId)));
		if (kept.length === 0) continue;
		const keepsAnchor = isRecord(anchor) && copiedEntryIds.has(String(anchor.entryId));
		out.push({
			type: "custom",
			customType: SHAKE_DELTA_TYPE,
			timestamp: raw.timestamp,
			data: structuredClone({ at, ops: kept, ...(keepsAnchor ? { anchor } : {}) }),
		});
	}
	return out;
}

/**
 * Validates and extracts a pre-Autobio native compaction summary.
 * Refuses rollover BEFORE writing anything when the compaction carries opaque host replay data
 * (OpenAI remote replacement history, Anthropic signed compaction payload, snapcompact archive
 * frames / retained user prompts, or a missing `firstKeptEntryId` boundary) that cannot be
 * represented losslessly without the original native compaction entry.
 */
function extractInheritedCompactionSummary(
	branch: readonly BranchEntryLike[],
	snapshot: ActiveBranchSnapshot,
): InheritedCompactionSummary | undefined {
	if (snapshot.compactionIndex >= 0) {
		const raw = branch[snapshot.compactionIndex] as unknown as Record<string, unknown> | undefined;
		if (!raw || typeof raw.summary !== "string" || raw.summary.length === 0) {
			throw new Error("cannot roll over across a native compaction without a text summary");
		}
		const hasPreserveData = isRecord(raw.preserveData) && Object.keys(raw.preserveData).length > 0;
		const isNotesBackedRollover =
			isRecord(raw.details) && raw.details.kind === "experimental-context-rollover";
		const hasRemoteReplay =
			raw.providerPayload !== undefined ||
			(typeof raw.providerReplayThroughEntryId === "string" && raw.providerReplayThroughEntryId.length > 0) ||
			raw.firstKeptEntryId === "" ||
			raw.method === "snapcompact" ||
			raw.method === "remote";
		if (hasPreserveData || hasRemoteReplay || isNotesBackedRollover) {
			throw new Error(
				"cannot roll over losslessly across a pre-Autobio native compaction carrying snapcompact frames, notes-backed rollover requests, retained prompts, or provider replay payloads",
			);
		}
		if (typeof raw.firstKeptEntryId !== "string" || raw.firstKeptEntryId.length === 0) {
			throw new Error("cannot roll over across a native compaction without a valid firstKeptEntryId boundary");
		}
		const foundKept = branch
			.slice(0, snapshot.compactionIndex)
			.some(entry => entry.id === raw.firstKeptEntryId);
		if (!foundKept) {
			throw new Error(
				`cannot roll over across a native compaction whose firstKeptEntryId "${raw.firstKeptEntryId}" is missing from the branch`,
			);
		}
		const ts =
			typeof raw.timestamp === "string"
				? Date.parse(raw.timestamp)
				: typeof raw.timestamp === "number"
					? raw.timestamp
					: Date.now();
		const tokensBefore =
			typeof raw.tokensBefore === "number" && Number.isFinite(raw.tokensBefore) && raw.tokensBefore >= 0
				? raw.tokensBefore
				: 0;
		return {
			summary: raw.summary,
			tokensBefore,
			timestamp: Number.isFinite(ts) ? ts : Date.now(),
			...(typeof raw.shortSummary === "string" ? { shortSummary: raw.shortSummary } : {}),
			...(typeof raw.warning === "string" ? { warning: raw.warning } : {}),
			...(typeof raw.method === "string" ? { method: raw.method } : {}),
			...(typeof raw.tokensAfter === "number" && Number.isFinite(raw.tokensAfter) ? { tokensAfter: raw.tokensAfter } : {}),
		};
	}
	return snapshot.state.inheritedCompactionSummary ? { ...snapshot.state.inheritedCompactionSummary } : undefined;
}

type TimelineItem =
	| { kind: "anchor"; sortIdx: number; sortSub: 0; sortTurn: number; anchor: ArchiveAnchorRecord }
	| { kind: "segment"; sortIdx: number; sortSub: 1; sortTurn: number; segment: FoldSegment }
	| { kind: "turn"; sortIdx: number; sortSub: 2; sortTurn: number; turn: TurnUnit };

/**
 * Rollover builder: verifies/canonicalizes the source path (refusing symlinks), constructs the
 * complete lean successor session header, entries, and `AutobioStateV1` without writing to disk,
 * and self-validates the resulting branch with `buildActiveBranchSnapshot` before returning.
 */
export function buildRolledOverSession(source: RolloverSourceSession): BuiltRolloverSession {
	const { branch, snapshot } = source;
	const state = snapshot.state;
	const nowMs = (source.now ?? Date.now)();
	const timestamp = new Date(nowMs).toISOString();
	const newSessionId = mintSessionId();
	const resolvedSource = resolve(source.sessionFile);
	let oldSessionFile = resolvedSource;
	if (existsSync(resolvedSource)) {
		const st = lstatSync(resolvedSource);
		if (st.isSymbolicLink() || !st.isFile()) {
			throw new Error("cannot roll over: source session path must be a regular file (not a symlink)");
		}
		oldSessionFile = realpathSync(resolvedSource);
	}
	const newSessionFile = join(dirname(oldSessionFile), `${fileSafeTimestamp(timestamp)}_${newSessionId}.jsonl`);
	// Validate native compaction representability BEFORE building any successor entries.
	const inheritedCompactionSummary = extractInheritedCompactionSummary(branch, snapshot);

	const { entryIndexById, turns } = snapshot;
	const indexOf = (id: string) => entryIndexById.get(id) ?? -1;

	// Identify which live turns on the active branch are already covered by a live (non-archived) segment.
	const liveCoveredTurns = new Set<number>();
	const liveTurnsForSegment = new Map<FoldSegment, TurnUnit[]>();
	for (const seg of state.segments) {
		if (seg.archived) continue;
		const sStart = indexOf(seg.startEntryId);
		const sEnd = indexOf(seg.endEntryId);
		const covered: TurnUnit[] = [];
		for (let i = 0; i < turns.length; i++) {
			const turn = turns[i]!;
			const tStart = indexOf(turn.startEntryId);
			const tEnd = indexOf(turn.endEntryId);
			if (tStart >= sStart && tEnd <= sEnd) {
				liveCoveredTurns.add(i);
				covered.push(turn);
			}
		}
		liveTurnsForSegment.set(seg, covered);
	}

	const keptTurns: TurnUnit[] = [];
	const items: TimelineItem[] = [];
	// Carry existing archive anchors independently of `state.segments` so even after
	// `/autobio reset-state --drop-archived`, global turn numbering stays exact on future rollovers.
	for (const anchor of snapshot.archiveAnchors ?? []) {
		items.push({
			kind: "anchor",
			sortIdx: anchor.branchIndex,
			sortSub: 0,
			sortTurn: anchor.startTurn ?? 0,
			anchor,
		});
	}
	for (const seg of state.segments) {
		items.push({
			kind: "segment",
			sortIdx: segmentBranchStart(seg, entryIndexById),
			sortSub: 1,
			sortTurn: seg.startTurn,
			segment: seg,
		});
	}
	for (let i = 0; i < turns.length; i++) {
		if (liveCoveredTurns.has(i)) continue;
		const turn = turns[i]!;
		keptTurns.push(turn);
		items.push({
			kind: "turn",
			sortIdx: indexOf(turn.startEntryId),
			sortSub: 2,
			sortTurn: turn.turn,
			turn,
		});
	}
	items.sort((a, b) => a.sortIdx - b.sortIdx || a.sortSub - b.sortSub || a.sortTurn - b.sortTurn);

	// Reserve all kept entry IDs and all referenced archive entry IDs so newly generated IDs never collide.
	const usedIds = new Set<string>();
	for (const turn of keptTurns) {
		for (const id of turn.entryIds) usedIds.add(id);
	}
	for (const seg of state.segments) {
		usedIds.add(seg.startEntryId);
		usedIds.add(seg.endEntryId);
		if (seg.archivedStartEntryId) usedIds.add(seg.archivedStartEntryId);
	}
	if (state.archiveChain) {
		for (const arch of state.archiveChain) {
			for (const span of arch.spans) {
				usedIds.add(span.startEntryId);
				usedIds.add(span.endEntryId);
			}
		}
	}

	const newEntries: Array<Record<string, unknown> & { id: string; parentId: string | null; type: string; timestamp: string }> = [];
	let parentId: string | null = null;
	const appendNew = (raw: Record<string, unknown>, preserveId?: string): string => {
		const id = preserveId ?? generateUniqueId(usedIds);
		const entryTs = typeof raw.timestamp === "string" && raw.timestamp.length > 0 ? raw.timestamp : timestamp;
		const entry = {
			...raw,
			id,
			parentId,
			type: String(raw.type),
			timestamp: entryTs,
		};
		newEntries.push(entry);
		parentId = id;
		return id;
	};

	// 1. Carried effective host settings (full-branch per-role model defaults, thinking, service tier, mode, sampling).
	for (const meta of extractCarriedSettingsEntries(branch, source.samplingOverrides)) {
		appendNew(meta);
	}

	// 2. Carried session-local autobio config entry (preserves profile ref, enabled, overrides, profileReadOnly).
	const sessionConfig = source.sessionConfigEntry ?? snapshot.sessionConfigEntry;
	if (sessionConfig) {
		appendNew({
			type: "custom",
			customType: CONFIG_ENTRY_TYPE,
			data: structuredClone(sessionConfig),
			timestamp,
		});
	}

	// 3. Interleaved archive-anchors and kept verbatim turns in exact chronological order.
	const newSegments: FoldSegment[] = [];
	const newlyArchivedSpans: AutobioArchiveSpan[] = [];
	let pendingAnchors: ArchiveAnchorRecord[] = [];
	let pendingSegs: FoldSegment[] = [];
	const copiedEntryIds = new Set<string>();
	let lastCopiedEntryId: string | null = null;
	let lastSpanEndBranchIdx = -1;

	const flushPendingArchiveBlock = (): void => {
		if (pendingAnchors.length === 0 && pendingSegs.length === 0) return;

		let skippedTurns = 0;
		let minStartTurn = Number.POSITIVE_INFINITY;
		let maxEndTurn = 0;

		for (const anchor of pendingAnchors) {
			skippedTurns += anchor.skippedTurns;
			if (anchor.startTurn !== undefined) minStartTurn = Math.min(minStartTurn, anchor.startTurn);
			if (anchor.endTurn !== undefined) maxEndTurn = Math.max(maxEndTurn, anchor.endTurn);
		}
		for (const seg of pendingSegs) {
			minStartTurn = Math.min(minStartTurn, seg.startTurn);
			maxEndTurn = Math.max(maxEndTurn, seg.endTurn);
			if (!seg.archived) {
				const segLiveTurns = liveTurnsForSegment.get(seg) ?? [];
				skippedTurns += segLiveTurns.length;
			}
		}

		// Fallback if a synthetic test branch had archived segments with an anchor outside `snapshot.archiveAnchors`.
		if (skippedTurns === 0 && pendingSegs.length > 0) {
			for (const seg of pendingSegs) skippedTurns += seg.endTurn - seg.startTurn + 1;
		}

		const anchorId = appendNew({
			type: "custom",
			customType: ARCHIVE_ANCHOR_ENTRY_TYPE,
			data: {
				version: 1,
				skippedTurns,
				...(Number.isFinite(minStartTurn) && maxEndTurn >= minStartTurn
					? { startTurn: minStartTurn, endTurn: maxEndTurn }
					: {}),
			},
			timestamp,
		});

		for (const seg of pendingSegs) {
			const archivedSeg: FoldSegment = {
				...seg,
				startEntryId: seg.archivedStartEntryId ?? seg.startEntryId,
				archived: true,
				anchorEntryId: anchorId,
			};
			delete archivedSeg.archivedStartEntryId;
			newSegments.push(archivedSeg);

			if (!seg.archived) {
				const segLiveTurns = liveTurnsForSegment.get(seg) ?? [];
				// Emit archive spans strictly from maximal contiguous runs of actual live turns so
				// no span ever claims unrepresented turns across a gap (e.g. after `--drop-archived`).
				let runStart = 0;
				while (runStart < segLiveTurns.length) {
					let runEnd = runStart;
					while (
						runEnd + 1 < segLiveTurns.length &&
						segLiveTurns[runEnd + 1]!.turn === segLiveTurns[runEnd]!.turn + 1
					) {
						runEnd++;
					}
					const firstTurn = segLiveTurns[runStart]!;
					const lastTurn = segLiveTurns[runEnd]!;
					const runStartIdx = indexOf(firstTurn.startEntryId);
					const runEndIdx = indexOf(lastTurn.endEntryId);
					const prevSpan = newlyArchivedSpans[newlyArchivedSpans.length - 1];
					const hasKeptBetween =
						prevSpan !== undefined &&
						keptTurns.some(kt => {
							const ktStart = indexOf(kt.startEntryId);
							return ktStart > lastSpanEndBranchIdx && ktStart < runStartIdx;
						});
					if (prevSpan && !hasKeptBetween && firstTurn.turn === prevSpan.endTurn + 1) {
						prevSpan.endEntryId = lastTurn.endEntryId;
						prevSpan.endTurn = lastTurn.turn;
					} else {
						newlyArchivedSpans.push({
							startEntryId: firstTurn.startEntryId,
							endEntryId: lastTurn.endEntryId,
							startTurn: firstTurn.turn,
							endTurn: lastTurn.turn,
						});
					}
					lastSpanEndBranchIdx = runEndIdx;
					runStart = runEnd + 1;
				}
			}
		}

		pendingAnchors = [];
		pendingSegs = [];
	};

	for (const item of items) {
		if (item.kind === "anchor") {
			pendingAnchors.push(item.anchor);
		} else if (item.kind === "segment") {
			pendingSegs.push(item.segment);
		} else {
			flushPendingArchiveBlock();
			for (const record of item.turn.entries) {
				const raw = branch[record.branchIndex];
				if (!raw) throw new Error(`missing source branch entry at index ${record.branchIndex} (${record.entryId})`);
				const copied = cloneEntryWithResetCost(raw);
				const copiedId = appendNew(copied, record.entryId);
				copiedEntryIds.add(copiedId);
				lastCopiedEntryId = copiedId;
			}
		}
	}
	flushPendingArchiveBlock();
	// Deltas only edit entries before them, so they follow every copied turn, in source order.
	for (const delta of carriedShakeDeltas(branch, copiedEntryIds)) appendNew(delta);

	// 4. Canonical final todo snapshot appended AFTER copied turns so older Tail todo toolResults
	// never shadow a later manual edit or clear (`getLatestTodoPhasesFromEntries` scans backward).
	try {
		const sourcePhases = getLatestTodoPhasesFromEntries(
			branch as unknown as Parameters<typeof getLatestTodoPhasesFromEntries>[0],
		);
		const copiedPhases = getLatestTodoPhasesFromEntries(
			newEntries as unknown as Parameters<typeof getLatestTodoPhasesFromEntries>[0],
		);
		if (JSON.stringify(sourcePhases) !== JSON.stringify(copiedPhases)) {
			appendNew({
				type: "custom",
				customType: USER_TODO_EDIT_CUSTOM_TYPE,
				data: { phases: structuredClone(sourcePhases) },
				timestamp,
			});
		}
	} catch {
		// Synthetic test entries without full SessionEntry shape omit todo carryover.
	}

	const newArchiveChain: AutobioArchiveEntry[] = [...(state.archiveChain ?? [])];
	if (newlyArchivedSpans.length > 0 && snapshot.leafEntryId) {
		const activeStartEntryId = branch[snapshot.activeStartIndex]?.id;
		newArchiveChain.push({
			sessionId: source.sessionId,
			sessionFile: oldSessionFile,
			leafEntryId: snapshot.leafEntryId,
			...(activeStartEntryId ? { activeStartEntryId } : {}),
			spans: newlyArchivedSpans,
			rolledAt: nowMs,
		});
	}

	const seedLeafId = parentId;

	// Fencing: prefixCommitLeafEntryId and anchorFenceEntryId are set to the rollover seed leaf so:
	// (1) pre-rollover signed thinking / Responses encrypted blobs in copied Tail assistants are scrubbed,
	// (2) S2 never trusts pre-rollover trimmed provider usage anchors from S1 until S2 gets its own reply.
	const newState: AutobioStateV1 = {
		version: 1,
		headEndEntryId: state.headEndEntryId && copiedEntryIds.has(state.headEndEntryId) ? state.headEndEntryId : null,
		segments: newSegments,
		nextSeq: state.nextSeq,
		commitLeafEntryId: lastCopiedEntryId,
		prefixCommitLeafEntryId: lastCopiedEntryId,
		anchorFenceEntryId: lastCopiedEntryId,
		lastSystemPromptDigest: state.lastSystemPromptDigest ?? null,
		...(state.lastHeadTokens !== undefined ? { lastHeadTokens: state.lastHeadTokens } : {}),
		...(state.lastHeadModelKey !== undefined ? { lastHeadModelKey: state.lastHeadModelKey } : {}),
		...(newArchiveChain.length > 0 ? { archiveChain: newArchiveChain } : {}),
		...(inheritedCompactionSummary ? { inheritedCompactionSummary } : {}),
		prefixGeneration: state.prefixGeneration + 1,
		...(state.lastRolloverNote && seedLeafId
			? { lastRolloverNote: { ...state.lastRolloverNote, afterEntryId: seedLeafId } }
			: {}),
		stats: { ...state.stats },
	};

	appendNew({
		type: "custom",
		customType: STATE_ENTRY_TYPE,
		data: newState,
		timestamp,
	});

	// Self-verify the built branch before writing anything to disk.
	const validated = buildActiveBranchSnapshot(newEntries as unknown as BranchEntryLike[]);
	if (
		validated.state.segments.length !== newState.segments.length ||
		validated.state.prefixGeneration !== newState.prefixGeneration
	) {
		throw new Error("internal rollover validation failed: generated state did not rehydrate on the rolled-over branch");
	}
	if (validated.turns.length !== keptTurns.length) {
		throw new Error(`internal rollover validation failed: expected ${keptTurns.length} kept turns, got ${validated.turns.length}`);
	}
	for (let i = 0; i < keptTurns.length; i++) {
		if (validated.turns[i]!.turn !== keptTurns[i]!.turn) {
			throw new Error(
				`internal rollover validation failed: turn numbering drift at index ${i} (expected turn ${keptTurns[i]!.turn}, got ${validated.turns[i]!.turn})`,
			);
		}
	}

	const header: SessionHeader = {
		type: "session",
		version: CURRENT_SESSION_VERSION,
		id: newSessionId,
		timestamp,
		cwd: resolve(source.cwd),
		...(source.title ? { title: source.title } : {}),
		...(source.titleSource ? { titleSource: source.titleSource } : {}),
		parentSession: oldSessionFile,
		...(source.additionalDirectories && source.additionalDirectories.length > 0
			? { additionalDirectories: [...source.additionalDirectories] }
			: {}),
		...(lastCopiedEntryId ? { inheritedThroughEntryId: lastCopiedEntryId } : {}),
	};

	const titleSlot = serializeTitleSlot({
		...(source.title ? { title: source.title } : {}),
		...(source.titleSource ? { source: source.titleSource } : {}),
		updatedAt: timestamp,
	});
	const lines = [JSON.stringify(header), ...newEntries.map(entry => JSON.stringify(entry))];
	const serialized = `${titleSlot}${lines.join("\n")}\n`;

	const newlyArchivedTurns = newlyArchivedSpans.reduce((sum, span) => sum + (span.endTurn - span.startTurn + 1), 0);
	const totalArchivedTurns = countArchivedTurns(newArchiveChain);

	return {
		newSessionId,
		newSessionFile,
		header,
		entries: newEntries,
		state: newState,
		serialized,
		stats: {
			oldEntryCount: branch.length,
			newEntryCount: newEntries.length,
			keptTurnCount: keptTurns.length,
			newlyArchivedTurns,
			totalArchivedTurns,
			archiveCount: newArchiveChain.length,
			segmentCount: newSegments.length,
			droppedEntryCount: Math.max(0, branch.length - newEntries.length),
		},
	};
}

/** Artifacts directory path matching `SessionManager.getArtifactsDir` (`sessionFile.slice(0, -6)`). */
export function artifactsDirForSessionFile(sessionFile: string): string | undefined {
	return sessionFile.endsWith(".jsonl") ? sessionFile.slice(0, -".jsonl".length) : undefined;
}

/**
 * Copies session artifacts (`local://` spill logs, saved `.md` artifacts, etc.) from the source
 * session's artifact directory to the rolled-over successor using host non-overwriting copy
 * semantics, deliberately excluding `swarm/` (which carries session-bound `owner.lock` / roster
 * state; `omp-agy-swarm` discovers prior swarm generations via `parentSession` lineage instead).
 * Returns the created destination artifacts directory path if any entries were copied.
 */
export function copyRolloverArtifacts(sourceSessionFile: string, destinationSessionFile: string): string | undefined {
	let realSource = sourceSessionFile;
	try {
		realSource = realpathSync(sourceSessionFile);
	} catch {}
	const srcDir = artifactsDirForSessionFile(realSource);
	const dstDir = artifactsDirForSessionFile(destinationSessionFile);
	if (!srcDir || !dstDir || resolve(srcDir) === resolve(dstDir)) return undefined;
	if (!existsSync(srcDir)) return undefined;
	let st: ReturnType<typeof statSync>;
	try {
		st = statSync(srcDir);
	} catch {
		return undefined;
	}
	if (!st.isDirectory()) return undefined;
	const entries = readdirSync(srcDir).filter(name => name !== "swarm");
	if (entries.length === 0) return undefined;
	const createdDst = !existsSync(dstDir);
	try {
		mkdirSync(dstDir, { recursive: true, mode: 0o700 });
		for (const name of entries) {
			cpSync(join(srcDir, name), join(dstDir, name), {
				recursive: true,
				force: false,
				errorOnExist: false,
			});
		}
		return createdDst ? dstDir : undefined;
	} catch (error) {
		if (createdDst) {
			try {
				rmSync(dstDir, { recursive: true, force: true });
			} catch {}
		}
		throw error;
	}
}

/** Atomically writes the rolled-over session file beside the source session with owner-only `0600` permissions. */
export function writeRolledOverSessionFile(built: BuiltRolloverSession): { oldBytes: number; newBytes: number; copiedArtifactsDir?: string } {
	const tmpFile = `${built.newSessionFile}.tmp.${process.pid}.${randomBytes(4).toString("hex")}`;
	try {
		writeFileSync(tmpFile, built.serialized, { encoding: "utf8", mode: 0o600 });
		renameSync(tmpFile, built.newSessionFile);
	} catch (error) {
		try {
			unlinkSync(tmpFile);
		} catch {}
		throw error;
	}
	let copiedArtifactsDir: string | undefined;
	if (built.header.parentSession) {
		try {
			copiedArtifactsDir = copyRolloverArtifacts(built.header.parentSession, built.newSessionFile);
		} catch (error) {
			try {
				unlinkSync(built.newSessionFile);
			} catch {}
			throw error;
		}
	}
	let oldBytes = 0;
	try {
		if (built.header.parentSession) oldBytes = statSync(built.header.parentSession).size;
	} catch {}
	const newBytes = Buffer.byteLength(built.serialized, "utf8");
	return { oldBytes, newBytes, ...(copiedArtifactsDir ? { copiedArtifactsDir } : {}) };
}

/** Removes an unadopted rollover session file and any newly created artifacts directory. */
export function cleanupUnadoptedRollover(sessionFile: string, copiedArtifactsDir?: string): void {
	try {
		unlinkSync(sessionFile);
	} catch {}
	if (copiedArtifactsDir) {
		try {
			rmSync(copiedArtifactsDir, { recursive: true, force: true });
		} catch {}
	}
}
