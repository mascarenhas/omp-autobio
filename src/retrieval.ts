import { type ApiKey, type AssistantMessage, completeSimple, type Model } from "@oh-my-pi/pi-ai";
import {
	countArchivedTurns,
	estimateMemorySegmentTokens,
	findSegmentForEntry,
	isProviderRefusalErrorText,
	partitionBranchForFold,
	projectRecordText,
} from "./branch.ts";
import { checkTransportSupport, formatModelKey, omitsQuotedThinking, sideCallReasoningOptions, sideCallWireMaxTokens } from "./config.ts";
import type { CompleteFn } from "./fold.ts";
import {
	assistantText,
	buildScoutRequest,
	countRequestTokensExact,
	DEFAULT_SCOUT_MAX_ENTRY_CHARS,
	parseScoutFindings,
} from "./prompts.ts";
import type {
	ActiveBranchSnapshot,
	AutobioStateV1,
	BranchMessageRecord,
	EffectiveBudgets,
	FoldSegment,
	RuntimeStatusSnapshot,
	TurnUnit,
} from "./types.ts";

// All functions here read only the fenced `snapshot.records` / `snapshot.turns` (after `/clear` and native
// compaction boundaries, without `excludeFromContext` entries). `record.plainText` is the canonical entry text
// for search offsets, read cursors and scout quote verification.

// ───────────────────────────── shared range resolution ─────────────────────────────

interface RecordRangeOptions {
	segmentId?: string;
	fromEntryId?: string;
	toEntryId?: string;
	/** 1-based, inclusive. */
	fromTurn?: number;
	/** 1-based, inclusive. */
	toTurn?: number;
}

/** First record index whose `branchIndex` is `>= branchIndex` (records are in branch order). */
function lowerBound(records: BranchMessageRecord[], branchIndex: number): number {
	let low = 0;
	let high = records.length;
	while (low < high) {
		const mid = (low + high) >>> 1;
		if (records[mid]!.branchIndex < branchIndex) low = mid + 1;
		else high = mid;
	}
	return low;
}

/** Inclusive record index range selected by the options (their intersection), or why it cannot be resolved. */
function resolveRecordRange(
	snapshot: ActiveBranchSnapshot,
	range: RecordRangeOptions,
): { start: number; end: number } | { error: string } {
	const { records, entryIndexById } = snapshot;
	let startBranch = 0;
	let endBranch = Number.MAX_SAFE_INTEGER;
	const narrow = (label: string, fromId: string | undefined, toId: string | undefined): string | undefined => {
		for (const [id, isStart] of [
			[fromId, true],
			[toId, false],
		] as const) {
			if (id === undefined) continue;
			const index = entryIndexById.get(id);
			if (index === undefined) return `${label}: entry "${id}" is not in the active branch region`;
			if (isStart) startBranch = Math.max(startBranch, index);
			else endBranch = Math.min(endBranch, index);
		}
		return undefined;
	};
	if (range.segmentId !== undefined) {
		const segment = snapshot.state.segments.find(candidate => candidate.id === range.segmentId);
		if (!segment) return { error: `unknown segment "${range.segmentId}"` };
		const rawStartId = segment.archivedStartEntryId ?? segment.startEntryId;
		const rawEndId = segment.endEntryId;
		if (entryIndexById.has(rawStartId) && entryIndexById.has(rawEndId)) {
			const error = narrow(`segment ${segment.id}`, rawStartId, rawEndId);
			if (error) return { error };
		} else {
			// Partial archive fallback: narrow by global turn span if one endpoint sits in an unavailable archive.
			const segFromTurn = snapshot.turns.find(turn => turn.turn >= segment.startTurn && turn.turn <= segment.endTurn);
			const segToTurn = snapshot.turns.findLast(turn => turn.turn >= segment.startTurn && turn.turn <= segment.endTurn);
			if (!segFromTurn || !segToTurn) {
				return { error: `segment ${segment.id} (turns ${segment.startTurn}–${segment.endTurn}): archived raw entries are unavailable` };
			}
			const error = narrow(`segment ${segment.id}`, segFromTurn.startEntryId, segToTurn.endEntryId);
			if (error) return { error };
		}
	}
	const entryError = narrow("range", range.fromEntryId, range.toEntryId);
	if (entryError) return { error: entryError };
	let fromTurn: TurnUnit | undefined;
	let toTurn: TurnUnit | undefined;
	if (range.fromTurn !== undefined) {
		const wanted = range.fromTurn;
		fromTurn = snapshot.turns.find(turn => turn.turn >= wanted);
		if (!fromTurn) return { error: `no turn at or after ${wanted} (the active region has ${snapshot.turns.length} turns)` };
	}
	if (range.toTurn !== undefined) {
		const wanted = range.toTurn;
		toTurn = snapshot.turns.findLast(turn => turn.turn <= wanted);
		if (!toTurn) return { error: `no turn at or before ${wanted}` };
	}
	const turnError = narrow("turn range", fromTurn?.startEntryId, toTurn?.endEntryId);
	if (turnError) return { error: turnError };
	const start = lowerBound(records, startBranch);
	const end = endBranch === Number.MAX_SAFE_INTEGER ? records.length - 1 : lowerBound(records, endBranch + 1) - 1;
	return start > end ? { error: "the requested range contains no entries" } : { start, end };
}

function isoSeconds(timestamp: number): string {
	if (!Number.isFinite(timestamp) || Math.abs(timestamp) > 8.64e15) return "unknown time";
	return `${new Date(timestamp).toISOString().slice(0, 19)}Z`;
}

// ───────────────────────────── timeline ─────────────────────────────

export interface TimelineOptions {
	/** Enables the Head / unfolded Middle / Tail split and budget lines. */
	budgets?: EffectiveBudgets;
	/** Live runtime status (profile, transport, suppression telemetry). */
	status?: RuntimeStatusSnapshot;
	/** Active model, used to price persisted Middle segments in the active model's token units. */
	model?: Model;
}

function describeTurns(turns: TurnUnit[]): string {
	if (turns.length === 0) return "none";
	const runs: TurnUnit[][] = [];
	for (const turn of turns) {
		const prevRun = runs[runs.length - 1];
		if (prevRun && prevRun[prevRun.length - 1]!.turn + 1 === turn.turn) prevRun.push(turn);
		else runs.push([turn]);
	}
	let tokens = 0;
	for (const turn of turns) tokens += turn.estimatedTokens;
	if (runs.length === 1) {
		const first = turns[0]!;
		const last = turns[turns.length - 1]!;
		const span = first.turn === last.turn ? `turn ${first.turn}` : `turns ${first.turn}–${last.turn}`;
		return `${span} (${turns.length} turn${turns.length === 1 ? "" : "s"}, ~${tokens} tok, entries ${first.startEntryId}..${last.endEntryId})`;
	}
	const runLabels = runs.map(run => {
		const a = run[0]!;
		const b = run[run.length - 1]!;
		const span = a.turn === b.turn ? `${a.turn}` : `${a.turn}–${b.turn}`;
		return `${span} [${a.startEntryId}..${b.endEntryId}]`;
	});
	return `turns ${runLabels.join(", ")} (${turns.length} turns, ~${tokens} tok)`;
}

function describeSegment(segment: FoldSegment, model?: Model): string {
	const tok = model ? estimateMemorySegmentTokens(segment, model) : segment.summaryTokens;
	const parts = [
		segment.id,
		`L${segment.level}`,
		`turns ${segment.startTurn}–${segment.endTurn}`,
		`${isoSeconds(segment.startTimestamp).slice(0, 10)}..${isoSeconds(segment.endTimestamp).slice(0, 10)}`,
		`${tok} tok (raw ~${segment.rawTokens})`,
		`entries ${segment.archivedStartEntryId ?? segment.startEntryId}..${segment.endEntryId}${segment.archived ? " (archived)" : ""}`,
	];
	if (segment.toolsUsed.length > 0) parts.push(`tools: ${segment.toolsUsed.join(", ")}`);
	if (segment.childIds?.length) parts.push(`merged from ${segment.childIds.join(", ")}`);
	return parts.join(" · ");
}

/** Map of Foundation Head, folded Middle, unfolded Middle and Tail, with budget and suppression status. */
export function formatTimelineReport(snapshot: ActiveBranchSnapshot, options: TimelineOptions = {}): string {
	const { budgets, status, model } = options;
	const { state, turns, records } = snapshot;
	const lines: string[] = ["# Autobio timeline"];
	const archivedTurns = countArchivedTurns(state.archiveChain);
	const archivedNote =
		archivedTurns > 0 && state.archiveChain
			? ` (+ ${archivedTurns} archived turns across ${state.archiveChain.length} rolled-over session(s))`
			: "";
	let region = `Active region: ${records.length} live entries in ${turns.length} live turns${archivedNote}`;
	if (snapshot.boundaryReason) {
		region += ` (starts after ${snapshot.boundaryReason}${snapshot.boundaryEntryId ? ` ${snapshot.boundaryEntryId}` : ""})`;
	}
	lines.push(region);
	if (state.archiveChain && state.archiveChain.length > 0) {
		const chainItems = state.archiveChain.map(a => {
			const first = a.spans[0]!.startTurn;
			const last = a.spans[a.spans.length - 1]!.endTurn;
			const spanLabel = first === last ? `turn ${first}` : `turns ${first}–${last}`;
			return `${a.sessionId} (${spanLabel})`;
		});
		lines.push(`Archive chain: ${chainItems.join(" → ")}`);
	}
	if (budgets) {
		lines.push(
			`Budget: window ${budgets.windowTokens} · effective ${budgets.effectiveBudget} · fixed overhead ${budgets.fixedOverheadTokens} · ` +
				`Middle budget ${budgets.middleBudgetTokens} · Tail target ${budgets.tailTargetTokens} · ` +
				`thresholds soft ${budgets.softThresholdTokens} / auto ${budgets.autoThresholdTokens} / hard ${budgets.hardThresholdTokens}`,
		);
	}

	lines.push("", "## Foundation Head (verbatim, cache-stable)");
	if (status) {
		const profile = status.agentProfile;
		const profileText = profile
			? `profile "${profile.name}" (${profile.pendingCreation ? "pending creation" : profile.loaded ? `~${profile.tokens} tok` : "not loaded"}${profile.readOnly ? ", read-only" : ""}, ${profile.path})`
			: "no bound profile";
		lines.push(`System prompt + tools + core identity: ~${status.headTokens} tok · ${profileText}`);
	}
	const plan = budgets ? partitionBranchForFold(snapshot, budgets, state, model) : undefined;
	const scrubbedHeadTok = status?.scrubbedHeadTokens ?? 0;
	if (plan) {
		const headScrubNote =
			scrubbedHeadTok > 0
				? ` (post-scrub ~${Math.max(0, plan.headTokens - scrubbedHeadTok)} tok, -${scrubbedHeadTok} scrubbed)`
				: "";
		lines.push(`Locked opening turns: ${describeTurns(plan.headTurns)}${headScrubNote}`);
	} else {
		lines.push(`Locked opening turns: ${state.headEndEntryId ? `through entry ${state.headEndEntryId}` : "none"}`);
	}
	let middleTokens = 0;
	let rawTokens = 0;
	for (const segment of state.segments) {
		middleTokens += model ? estimateMemorySegmentTokens(segment, model) : segment.summaryTokens;
		rawTokens += segment.rawTokens;
	}
	const budgetNote = budgets ? ` of ${budgets.middleBudgetTokens} budget` : "";
	lines.push(
		"",
		`## Middle (autobiographical memories): ${state.segments.length} segment(s), ${middleTokens} tok${budgetNote}, replacing ~${rawTokens} raw tok`,
	);
	for (const segment of state.segments) lines.push(`- ${describeSegment(segment, model)}`);
	if (plan) {
		const scrubbedPinnedTok = status?.scrubbedPinnedTokens ?? 0;
		if (plan.pinnedTurns.length > 0) {
			const postScrubPinned = Math.max(0, plan.pinnedTokens - scrubbedPinnedTok);
			const pinScrubNote = scrubbedPinnedTok > 0 ? ` (post-scrub ~${postScrubPinned} tok, -${scrubbedPinnedTok} scrubbed)` : "";
			lines.push("", `## Pinned markers (verbatim, fold barriers): ${plan.pinnedTurns.length} marker(s), ~${postScrubPinned} tok${pinScrubNote}`);
			for (const pin of plan.pinnedTurns) {
				const label = pin.pinLabel ? ` · ${pin.pinLabel}` : "";
				lines.push(`- turn ${pin.turn}${label} · entry ${pin.startEntryId} · ~${pin.estimatedTokens} tok`);
			}
		}
		if (plan.retainedVerbatimTurns.length > 0) {
			lines.push(`Retained verbatim (too small to fold before pin): ${describeTurns(plan.retainedVerbatimTurns)}`);
		}
		lines.push(`Unfolded Middle (verbatim, next to fold): ${describeTurns(plan.unfoldedMiddleTurns)}`);
		lines.push("", "## Tail (verbatim)", describeTurns(plan.tailTurns));
	} else {
		const lastSegment = state.segments.at(-1);
		const verbatim = lastSegment ? turns.filter(turn => turn.turn > lastSegment.endTurn) : turns;
		lines.push("", "## Unfolded Middle + Tail (verbatim)", describeTurns(verbatim));
	}

	lines.push("", "## Status");
	if (plan && budgets) {
		const localCompiled = status?.localCompiledTokens ?? budgets.fixedOverheadTokens + plan.totalMessageTokens;
		const compiled = status?.compiledTokens ?? localCompiled;
		const percent = budgets.effectiveBudget > 0 ? Math.round((compiled / budgets.effectiveBudget) * 100) : 0;
		const headTok = status?.headTokens ?? budgets.fixedOverheadTokens + Math.max(0, plan.headTokens - scrubbedHeadTok);
		const scrubbedPinnedTok = status?.scrubbedPinnedTokens ?? 0;
		const pinnedTok = status?.pinnedTokens ?? Math.max(0, plan.pinnedTokens - scrubbedPinnedTok);
		const scrubbedVerbatimTok = status?.scrubbedVerbatimTokens ?? 0;
		const residual = compiled - headTok - pinnedTok - middleTokens - snapshot.compactionSummaryTokens;
		const rawVerbatim = plan.unfoldedMiddleTokens + plan.tailTokens + plan.retainedVerbatimTokens;
		const staticParts = [
			"Head",
			...(snapshot.compactionSummaryTokens > 0 ? ["Compaction"] : []),
			...(pinnedTok > 0 ? ["Pinned"] : []),
			"Middle",
		];
		const staticLabel = staticParts.join("+");
		const detailSuffix =
			status?.tokenSource === "provider-anchored"
				? residual < 0
					? `; provider total is ${Math.abs(residual)} tok below local ${staticLabel} estimate`
					: residual !== rawVerbatim
						? `; wire-implied verbatim ~${residual} tok`
						: ""
				: scrubbedVerbatimTok > 0
					? `; post-scrub verbatim ~${Math.max(0, residual)} tok (-${scrubbedVerbatimTok} scrubbed)`
					: scrubbedHeadTok + scrubbedPinnedTok > 0
						? `; -${scrubbedHeadTok + scrubbedPinnedTok} pre-change reasoning tok scrubbed`
						: "";
		const detail =
			status?.tokenSource === "provider-anchored"
				? `${compiled} tok of ${budgets.effectiveBudget} (${percent}%, provider-anchored; tokenizer est ~${localCompiled} tok${detailSuffix})`
				: `~${compiled} tok of ${budgets.effectiveBudget} (${percent}%, tokenizer estimate${detailSuffix})`;
		if (snapshot.compactionSummaryTokens > 0) {
			lines.push(`Prior native compaction summary: ~${snapshot.compactionSummaryTokens} tok`);
		}
		lines.push(`Compiled context: ${detail}`);
	}
	const { stats } = state;
	const lastFoldWire = stats.lastFoldWireTokensBefore !== undefined ? `; provider-anchored ~${stats.lastFoldWireTokensBefore}` : "";
	lines.push(
		stats.lastFoldAt > 0
			? `Folds: ${stats.foldCount} L1 pass(es), ${stats.halvingCount} halving merge(s); last ${isoSeconds(stats.lastFoldAt)} (local msg ~${stats.lastFoldTokensBefore} → ~${stats.lastFoldTokensAfter} tok${lastFoldWire}); prefix generation ${state.prefixGeneration}`
			: "Folds: none yet",
	);
	if (status?.stagedFold) {
		const staged = status.stagedFold;
		const ids = staged.segmentIds.length ? ` (${staged.segmentIds.join(", ")})` : "";
		const stagedWire = staged.wireTokensBefore !== undefined ? `; provider-anchored ~${staged.wireTokensBefore}` : "";
		const size =
			staged.tokensBefore !== undefined && staged.tokensAfter !== undefined
				? `, local msg ~${staged.tokensBefore} → ~${staged.tokensAfter} tok${stagedWire}`
				: "";
		const summary =
			staged.halvingSteps > 0 && staged.netSegmentDelta <= 0
				? `${staged.halvingSteps} halving merge(s), net ${staged.netSegmentDelta} segment(s)`
				: `+${staged.addedSegmentCount} segment(s)${staged.halvingSteps > 0 ? `, ${staged.halvingSteps} halving merge(s)` : ""}`;
		lines.push(
			`Staged fold (publishes at turn end, or sooner at the hard threshold): ${summary}${ids}${size} — end your turn to apply`,
		);
	}
	if (state.lastRolloverNote) {
		lines.push(`Rollover note (${isoSeconds(state.lastRolloverNote.createdAt)}): ${state.lastRolloverNote.text}`);
	}
	if (status) {
		const flags = [
			status.active ? "active" : `inactive${status.inactiveReason ? ` (${status.inactiveReason})` : ""}`,
			`model ${status.modelId ?? "none"}`,
			status.transport.supported ? "transport ok" : `transport unsupported: ${status.transport.reason ?? "unknown"}`,
		];
		if (status.secretsPaused) flags.push("secrets-paused (fold and scout fail closed)");
		if (status.foldingInFlight) flags.push("folding in flight");
		else if (status.stagedFold) flags.push("staged fold ready (publishes at turn end)");
		if (status.unfitReason) flags.push(`unfit: ${status.unfitReason}`);
		if (status.lastError) {
			const candidate = status.lastErrorForModel ?? status.lastError;
			const shownError = isProviderRefusalErrorText(candidate)
				? "fold request was refused by the provider (see /autobio status for details)"
				: candidate;
			flags.push(`last error: ${shownError}`);
		}
		if (status.lastFailOpenReason) flags.push(`fail-open: ${status.lastFailOpenReason}`);
		lines.push(`Runtime: ${flags.join(" · ")}`);
		const suppression = status.suppression;
		lines.push(
			`Suppression: ${suppression.settingsOverridden.length} host setting(s) overridden · ${suppression.suppressedCompactions} compaction(s) vetoed · ${suppression.scrubbedProviderPayloads} provider payload(s) scrubbed`,
		);
	}
	return lines.join("\n");
}

// ───────────────────────────── search ─────────────────────────────

export interface SearchOptions {
	query: string;
	/** Treat `query` as a regular expression (default: literal text). Regex needs `searchBranchRecordsAsync`. */
	regex?: boolean;
	caseSensitive?: boolean;
	role?: string | string[];
	fromTurn?: number;
	toTurn?: number;
	/** Max hits returned (default 20, cap 100). */
	limit?: number;
	/** Approximate snippet size around the first match (default 240, cap 1_000). */
	snippetChars?: number;
	/** Apply reader CoT-extraction projection (omit interrupted-thinking, inline `<think>`, snapcompact `¶think:`, refusals). */
	omitThinking?: boolean;
}

export interface AsyncSearchOptions extends Omit<SearchOptions, "query"> {
	signal?: AbortSignal;
	/** Hard limit for one regex scan, after which its worker is terminated (default and maximum 1_500 ms). */
	regexTimeoutMs?: number;
}

export interface SearchHit {
	entryId: string;
	turn: number;
	timestamp: number;
	role: string;
	/** Folded segment covering this entry, if any. */
	segmentId?: string;
	snippet: string;
	/** Character offset of the first match in the entry text (usable as an `autobio_read` cursor offset). */
	matchOffset: number;
	matchCount: number;
}

export interface SearchResult {
	/** Chronological, at most `limit`. */
	hits: SearchHit[];
	/** Number of matching entries found (may exceed `hits.length`). */
	totalMatches: number;
	/** True when hits were cut at `limit`. */
	truncated: boolean;
	error?: string;
}

const MAX_PATTERN_CHARS = 500;
const REGEX_TIMEOUT_MS = 1_500;

/**
 * Heuristic screen for catastrophic backtracking: rejects an unbounded quantifier applied to a group that
 * itself contains an unbounded quantifier (`(a+)+`, `(\w*)*`, `((x+)y)*`). It only spares a worker for the
 * obvious cases; the worker timeout is what bounds the rest.
 */
function hasNestedQuantifier(source: string): boolean {
	const openGroups: boolean[] = [];
	let inClass = false;
	let closedGroupQuantified = false;
	for (let i = 0; i < source.length; i++) {
		const char = source[i]!;
		const previousGroupQuantified = closedGroupQuantified;
		closedGroupQuantified = false;
		if (char === "\\") {
			i++;
		} else if (inClass) {
			inClass = char !== "]";
		} else if (char === "[") {
			inClass = true;
		} else if (char === "(") {
			openGroups.push(false);
		} else if (char === ")") {
			closedGroupQuantified = openGroups.pop() ?? false;
			if (closedGroupQuantified && openGroups.length > 0) openGroups[openGroups.length - 1] = true;
		} else if (char === "*" || char === "+" || (char === "{" && /^\{\d+,\}/.test(source.slice(i, i + 12)))) {
			if (previousGroupQuantified) return true;
			if (openGroups.length > 0) openGroups[openGroups.length - 1] = true;
		}
	}
	return false;
}

/**
 * Scans texts with one pattern; returns `index, firstOffset, firstLength, matchCount` flattened, one group per
 * matching text. It must stay self-contained (no outer references): its source is also the regex worker's body.
 */
function scanTexts(source: string, flags: string, texts: string[]): number[] {
	const pattern = new RegExp(source, flags);
	const found: number[] = [];
	for (let index = 0; index < texts.length; index++) {
		const text = texts[index] ?? "";
		let offset = -1;
		let length = 0;
		let count = 0;
		pattern.lastIndex = 0;
		for (let match = pattern.exec(text); match; match = pattern.exec(text)) {
			if (match[0].length === 0) {
				pattern.lastIndex++;
				continue;
			}
			if (count === 0) {
				offset = match.index;
				length = match[0].length;
			}
			count++;
		}
		if (count > 0) found.push(index, offset, length, count);
	}
	return found;
}

const REGEX_WORKER_SOURCE = `const scan = ${scanTexts.toString()};
self.onmessage = event => self.postMessage(scan(event.data.source, event.data.flags, event.data.texts));`;

let regexWorkerUrl: string | undefined;
/**
 * The single regex worker slot: taken synchronously before a worker is constructed and released only when
 * that worker's thread has really exited (`close`), or when construction throws. `Worker.terminate()` cannot
 * interrupt a regex already running in the engine — the thread keeps a core busy until the match attempt
 * ends — so a stopped worker holds the slot while it unwinds, and no second one can be started beside it.
 */
let regexWorkerSlotTaken = false;

/** Runs `scanTexts` off the calling thread, bounded by `timeoutMs` and `signal`; one scan at a time. */
function scanInWorker(
	source: string,
	flags: string,
	texts: string[],
	timeoutMs: number,
	signal: AbortSignal | undefined,
): Promise<number[] | { error: string }> {
	if (regexWorkerSlotTaken) {
		return Promise.resolve({
			error: "another regex search is still running, or still unwinding after it was stopped; retry shortly or use a literal query",
		});
	}
	regexWorkerSlotTaken = true;
	let worker: Worker;
	try {
		regexWorkerUrl ??= URL.createObjectURL(new Blob([REGEX_WORKER_SOURCE], { type: "application/javascript" }));
		worker = new Worker(regexWorkerUrl);
	} catch (error) {
		regexWorkerSlotTaken = false;
		return Promise.resolve({ error: `regex search is unavailable here: ${error instanceof Error ? error.message : String(error)}` });
	}
	const { promise, resolve } = Promise.withResolvers<number[] | { error: string }>();
	let outcome: number[] | { error: string } | undefined;
	let delivered = false;
	const deliver = (): void => {
		if (delivered || outcome === undefined) return;
		delivered = true;
		clearTimeout(timer);
		signal?.removeEventListener("abort", onAbort);
		resolve(outcome);
	};
	/** Records the first outcome and asks the worker to exit; later outcomes are ignored. */
	const stop = (result: number[] | { error: string }): void => {
		if (outcome !== undefined) return;
		outcome = result;
		worker.terminate();
	};
	// A scan that ended on its own is delivered once its thread has exited, so the slot is free again by the
	// time the caller continues. A scan cut short is delivered at once: its thread may run on for a while.
	worker.addEventListener(
		"close",
		() => {
			regexWorkerSlotTaken = false;
			stop({ error: "regex search worker exited before answering" });
			deliver();
		},
		{ once: true },
	);
	const onAbort = (): void => {
		stop({ error: "search aborted" });
		deliver();
	};
	const timer = setTimeout(() => {
		stop({ error: `regex search stopped after ${timeoutMs} ms (the pattern backtracks too much on this history); simplify it or use a literal query` });
		deliver();
	}, timeoutMs);
	signal?.addEventListener("abort", onAbort, { once: true });
	worker.onmessage = event => stop(event.data);
	worker.onerror = event => stop({ error: `regex search worker failed: ${event.message}` });
	worker.postMessage({ source, flags, texts });
	return promise;
}

interface PreparedSearch {
	source: string;
	flags: string;
	/** Records passing the role and turn filters, with their texts in the same order. */
	candidates: BranchMessageRecord[];
	texts: string[];
	limit: number;
	snippetChars: number;
}

function failedSearch(error: string): SearchResult {
	return { hits: [], totalMatches: 0, truncated: false, error };
}

/** Validates the query, screens and compiles a regex without running it, and selects the records to scan. */
function prepareSearch(snapshot: ActiveBranchSnapshot, options: SearchOptions): PreparedSearch | { error: string } {
	const { query } = options;
	if (!query) return { error: "empty query" };
	const flags = options.caseSensitive ? "g" : "gi";
	let source = query;
	if (options.regex) {
		if (query.length > MAX_PATTERN_CHARS) return { error: `regex longer than ${MAX_PATTERN_CHARS} characters` };
		if (/\\[1-9]|\\k</.test(query)) return { error: "regex backreferences are not supported" };
		if (hasNestedQuantifier(query)) {
			return { error: "regex has a quantified group containing another quantifier (catastrophic backtracking risk); simplify it" };
		}
		try {
			new RegExp(query, flags);
		} catch (error) {
			return { error: `invalid regex: ${error instanceof Error ? error.message : String(error)}` };
		}
	} else {
		source = query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
	}
	const roles = options.role === undefined ? undefined : new Set([options.role].flat());
	const fromTurn = options.fromTurn ?? 1;
	const toTurn = options.toTurn ?? Number.MAX_SAFE_INTEGER;
	const omitThinking = options.omitThinking === true;
	const candidates: BranchMessageRecord[] = [];
	const texts: string[] = [];
	for (const record of snapshot.records) {
		if (roles && !roles.has(record.role)) continue;
		const turn = snapshot.turnByEntryId.get(record.entryId) ?? 0;
		if (turn < fromTurn || turn > toTurn) continue;
		const visible = projectRecordText(record, omitThinking);
		if (!visible) continue;
		candidates.push(record);
		texts.push(visible);
	}
	return {
		source,
		flags,
		candidates,
		texts,
		limit: Math.min(Math.max(Math.trunc(options.limit ?? 20), 1), 100),
		snippetChars: Math.min(Math.max(Math.trunc(options.snippetChars ?? 240), 40), 1_000),
	};
}

function buildSearchResult(
	snapshot: ActiveBranchSnapshot,
	segments: FoldSegment[],
	prepared: PreparedSearch,
	found: number[],
): SearchResult {
	const { candidates, texts, limit, snippetChars } = prepared;
	const totalMatches = found.length / 4;
	const hits: SearchHit[] = [];
	for (let i = 0; i < found.length && hits.length < limit; i += 4) {
		const candidateIdx = found[i]!;
		const record = candidates[candidateIdx]!;
		const matchOffset = found[i + 1]!;
		const matchLength = found[i + 2]!;
		const text = texts[candidateIdx]!;
		const context = Math.floor(Math.max(0, snippetChars - matchLength) / 2);
		const start = Math.max(0, matchOffset - context);
		const end = Math.min(text.length, matchOffset + Math.min(matchLength, snippetChars) + context);
		const segment = findSegmentForEntry(segments, record.entryId, snapshot.entryIndexById, snapshot.turnByEntryId);
		hits.push({
			entryId: record.entryId,
			turn: snapshot.turnByEntryId.get(record.entryId) ?? 0,
			timestamp: record.timestamp,
			role: record.role,
			...(segment ? { segmentId: segment.id } : {}),
			snippet: `${start > 0 ? "…" : ""}${text.slice(start, end).replace(/\s+/g, " ")}${end < text.length ? "…" : ""}`,
			matchOffset,
			matchCount: found[i + 3]!,
		});
	}
	return { hits, totalMatches, truncated: totalMatches > hits.length };
}

/**
 * Literal full-text search over the fenced raw records, on the calling thread (linear in the text scanned).
 * Regex queries are refused here: a user-supplied pattern is never executed on the calling thread.
 */
export function searchBranchRecords(snapshot: ActiveBranchSnapshot, options: SearchOptions): SearchResult {
	if (options.regex) return failedSearch("regex queries run off-thread: use searchBranchRecordsAsync");
	const prepared = prepareSearch(snapshot, options);
	if ("error" in prepared) return failedSearch(prepared.error);
	return buildSearchResult(snapshot, snapshot.state.segments, prepared, scanTexts(prepared.source, prepared.flags, prepared.texts));
}

/**
 * Full-text / regex search over the fenced raw records that never holds the calling thread on a pattern.
 * Literal queries scan inline; regex queries scan in a worker that is terminated at `regexTimeoutMs` or on
 * `signal`, in which case the result is an error with no hits. `state` supplies the segments used for `segmentId`.
 */
export async function searchBranchRecordsAsync(
	snapshot: ActiveBranchSnapshot,
	state: AutobioStateV1,
	query: string,
	options: AsyncSearchOptions = {},
): Promise<SearchResult> {
	const prepared = prepareSearch(snapshot, { ...options, query });
	if ("error" in prepared) return failedSearch(prepared.error);
	if (options.signal?.aborted) return failedSearch("search aborted");
	const { source, flags, texts } = prepared;
	if (!options.regex) return buildSearchResult(snapshot, state.segments, prepared, scanTexts(source, flags, texts));
	const timeoutMs = Math.min(Math.max(Math.trunc(options.regexTimeoutMs ?? REGEX_TIMEOUT_MS), 1), REGEX_TIMEOUT_MS);
	const found = await scanInWorker(source, flags, texts, timeoutMs, options.signal);
	return Array.isArray(found) ? buildSearchResult(snapshot, state.segments, prepared, found) : failedSearch(found.error);
}

// ───────────────────────────── paginated verbatim read ─────────────────────────────

export interface ReadOptions extends RecordRangeOptions {
	/** `"idx:offset"` from a previous page's `nextCursor`: record index and character offset inside that entry. */
	cursor?: string;
	/** Page size in characters, headers included (default 12_000, cap 40_000). */
	maxChars?: number;
	/** Apply reader CoT-extraction projection (omit interrupted-thinking, inline `<think>`, snapcompact `¶think:`, refusals). */
	omitThinking?: boolean;
}

export interface ReadPageEntry {
	entryId: string;
	turn: number;
	role: string;
	timestamp: number;
	/** Character range of this entry's text contained in the page (end exclusive). */
	startOffset: number;
	endOffset: number;
	totalChars: number;
}

export interface ReadPageResult {
	text: string;
	entries: ReadPageEntry[];
	/** Present while more of the range remains; pass it back together with the same range options. */
	nextCursor?: string;
	done: boolean;
	error?: string;
}

const DEFAULT_READ_CHARS = 12_000;
const MAX_READ_CHARS = 40_000;
const MIN_READ_CHARS = 400;
/** A page that already has content stops rather than start an entry with less room than this. */
const MIN_ENTRY_BODY_CHARS = 200;

/**
 * Verbatim paginated read of raw entries by segment, entry range or turn range. The cursor carries an
 * intra-entry character offset, so an entry larger than a page is read across several pages without loss.
 */
export function readBranchPage(snapshot: ActiveBranchSnapshot, options: ReadOptions = {}): ReadPageResult {
	const failed = (error: string): ReadPageResult => ({ text: "", entries: [], done: true, error });
	const range = resolveRecordRange(snapshot, options);
	if ("error" in range) return failed(range.error);
	const { records } = snapshot;
	const omitThinking = options.omitThinking === true;
	let index = range.start;
	let offset = 0;
	if (options.cursor !== undefined) {
		const parsed = /^(\d+):(\d+)$/.exec(options.cursor);
		if (!parsed) return failed(`invalid cursor "${options.cursor}" (expected "idx:offset")`);
		index = Number(parsed[1]);
		offset = Number(parsed[2]);
		if (index < range.start || index > range.end) return failed(`cursor "${options.cursor}" is outside the requested range`);
		const cursorText = projectRecordText(records[index]!, omitThinking) ?? "";
		if (offset > cursorText.length) return failed(`cursor "${options.cursor}" is past the end of its entry`);
	}
	const maxChars = Math.min(Math.max(Math.trunc(options.maxChars ?? DEFAULT_READ_CHARS), MIN_READ_CHARS), MAX_READ_CHARS);
	const parts: string[] = [];
	const entries: ReadPageEntry[] = [];
	let remaining = maxChars;

	while (index <= range.end) {
		const record = records[index]!;
		const text = projectRecordText(record, omitThinking) ?? "";
		const totalChars = text.length;
		if (offset >= totalChars) {
			index++;
			offset = 0;
			continue;
		}
		const turn = snapshot.turnByEntryId.get(record.entryId) ?? 0;
		const headerPrefix = `--- [${record.entryId}] turn ${turn} · ${record.role} · ${isoSeconds(record.timestamp)} · chars `;
		// Longest possible header for this entry: both offsets printed with as many digits as `totalChars`.
		const headerRoom = headerPrefix.length + String(totalChars).length * 3 + " of  ---\n\n".length + 1;
		const room = remaining - headerRoom;
		if (parts.length > 0 && room < Math.min(MIN_ENTRY_BODY_CHARS, totalChars - offset)) break;
		let end = Math.min(totalChars, offset + Math.max(room, 1));
		// Never split a surrogate pair across pages.
		if (end < totalChars && (text.charCodeAt(end - 1) & 0xfc00) === 0xd800) end += end - 1 > offset ? -1 : 1;
		parts.push(`${headerPrefix}${offset}–${end} of ${totalChars} ---\n${text.slice(offset, end)}`);
		entries.push({
			entryId: record.entryId,
			turn,
			role: record.role,
			timestamp: record.timestamp,
			startOffset: offset,
			endOffset: end,
			totalChars,
		});
		remaining -= headerRoom + (end - offset);
		if (end < totalChars) {
			offset = end;
			break;
		}
		index++;
		offset = 0;
	}
	// Entries with nothing left to read do not keep the range open.
	while (index <= range.end && offset >= (projectRecordText(records[index]!, omitThinking) ?? "").length) {
		index++;
		offset = 0;
	}
	const done = index > range.end;
	return { text: parts.join("\n\n"), entries, done, ...(done ? {} : { nextCursor: `${index}:${offset}` }) };
}

// ───────────────────────────── parallel scouts ─────────────────────────────

export interface ScoutOptions {
	query: string;
	/** Scout model (`scoutModel`, `@smol`, or the active model). */
	model: Model;
	/** Active session model that will receive the scout findings (its CoT-extraction policy also governs what may be returned). */
	readerModel?: Model;
	/** Explicitly force CoT-extraction omission even if neither `model` nor `readerModel` sets the flag. */
	omitThinking?: boolean;
	apiKey?: ApiKey;
	/** Owning session ID; each scout gets a unique side `sessionId` derived from it. */
	sessionId: string;
	isSecretsEnabled: () => boolean;
	/** Parallel scouts / chunks (default 4, hard cap 8). */
	maxScouts?: number;
	segmentId?: string;
	fromTurn?: number;
	toTurn?: number;
	signal?: AbortSignal;
	completeFn?: CompleteFn;
	/** Per-scout timeout (default 120_000 ms). */
	timeoutMs?: number;
	/** Hard bound on one chunk's rendered size (default: half the scout model's window, at most 240_000 chars). */
	maxChunkChars?: number;
	/** Per-entry text bound inside a chunk (default 8_000 chars). */
	maxEntryChars?: number;
}

export interface ScoutFinding {
	entryId: string;
	turn: number;
	timestamp: number;
	role: string;
	segmentId?: string;
	/** Verified verbatim (whitespace-normalized) against the entry text. */
	quote: string;
	relevance: string;
	chunkIndex: number;
}

export interface ScoutChunkReport {
	index: number;
	records: number;
	fromTurn: number;
	toTurn: number;
	startEntryId: string;
	endEntryId: string;
	status: "ok" | "error" | "timeout" | "aborted";
	error?: string;
	findings: number;
	droppedUnverified: number;
}

export interface ScoutReport {
	/** `ok`: every chunk answered and every record was scanned. `partial`: some chunk failed or records were left unscanned. */
	status: "ok" | "partial" | "blocked" | "error";
	reason?: string;
	findings: ScoutFinding[];
	scoutsRun: number;
	scoutsFailed: number;
	/** Findings discarded because the entryId was not in the scout's chunk or the quote was not verbatim (or malformed). */
	droppedUnverified: number;
	chunks: ScoutChunkReport[];
	coverage: {
		/** Non-empty records in the requested range. */
		recordsTotal: number;
		/** Records actually shown to a scout that answered. */
		recordsScanned: number;
		/** Scanned records whose text was elided to `maxEntryChars`. */
		truncatedEntries: number;
	};
	modelKey: string;
}

const DEFAULT_SCOUTS = 4;
const MAX_SCOUTS = 8;
const DEFAULT_SCOUT_TIMEOUT_MS = 120_000;
const MAX_SCOUT_CHUNK_CHARS = 240_000;
const SCOUT_OUTPUT_TOKENS = 3_000;
/** Extra wire output headroom on reasoning scout models whose thinking shares `maxTokens` with the JSON reply. */
const SCOUT_REASONING_HEADROOM_TOKENS = 8_192;
/** Rendered `<entry …>` wrapper allowance per record when sizing chunks. */
const SCOUT_ENTRY_OVERHEAD_CHARS = 120;

function normalizeQuoteText(text: string): string {
	return text.replace(/\s+/g, " ").trim();
}

interface ScoutChunkOutcome {
	report: ScoutChunkReport;
	findings: ScoutFinding[];
	truncatedEntries: number;
}

const SCOUT_SECRETS_REASON =
	"secrets.enabled is on: scouts would send raw history outside the host's secret obfuscation; use autobio_search / autobio_read instead";

/**
 * Parallel read-only trawl of raw history by a cheap model. Fails closed when host secret obfuscation is on,
 * at entry or at any point while scouts run: the policy is re-read before each request, at its dispatch and
 * when it returns, and once it is on every scout is cancelled and no finding is returned.
 * Every finding is verified: its `entryId` must belong to the scout's own chunk and its quote must occur
 * verbatim (modulo whitespace) in that entry; anything else is dropped and counted. Failed or timed-out
 * scouts and unscanned records are reported, never hidden.
 */
export async function runParallelMemoryScouts(snapshot: ActiveBranchSnapshot, options: ScoutOptions): Promise<ScoutReport> {
	const { model } = options;
	const modelKey = formatModelKey(model);
	const empty = (status: ScoutReport["status"], reason: string, recordsTotal = 0): ScoutReport => ({
		status,
		reason,
		findings: [],
		scoutsRun: 0,
		scoutsFailed: 0,
		droppedUnverified: 0,
		chunks: [],
		coverage: { recordsTotal, recordsScanned: 0, truncatedEntries: 0 },
		modelKey,
	});
	if (options.isSecretsEnabled()) return empty("blocked", SCOUT_SECRETS_REASON);
	const transport = checkTransportSupport(model);
	if (!transport.supported) return empty("blocked", transport.reason ?? `transport of ${modelKey} is not supported`);
	const query = options.query.trim();
	if (!query) return empty("error", "empty scout query");
	const range = resolveRecordRange(snapshot, options);
	if ("error" in range) return empty("error", range.error);

	const scoutCount = Math.min(Math.max(Math.trunc(options.maxScouts ?? DEFAULT_SCOUTS), 1), MAX_SCOUTS);
	const maxEntryChars = options.maxEntryChars ?? DEFAULT_SCOUT_MAX_ENTRY_CHARS;
	const windowTokens = model.contextWindow && model.contextWindow > 0 ? model.contextWindow : 64_000;
	// ~3 chars per token is a deliberately conservative sizing; the per-chunk preflight below is authoritative.
	const hardChunkChars = options.maxChunkChars ?? Math.min(MAX_SCOUT_CHUNK_CHARS, Math.floor(windowTokens * 0.5 * 3));

	const omitThinking =
		options.omitThinking === true ||
		omitsQuotedThinking(model) ||
		(options.readerModel !== undefined && omitsQuotedThinking(options.readerModel));
	let recordsTotal = 0;
	let totalChars = 0;
	for (let i = range.start; i <= range.end; i++) {
		const text = projectRecordText(snapshot.records[i]!, omitThinking);
		if (!text) continue;
		recordsTotal++;
		totalChars += Math.min(text.length, maxEntryChars) + SCOUT_ENTRY_OVERHEAD_CHARS;
	}
	if (recordsTotal === 0) return empty("ok", "no text entries in the requested range");

	// Contiguous chunks balanced around total/N, each within the hard bound; what does not fit stays unscanned.
	const softChunkChars = Math.min(hardChunkChars, Math.ceil(totalChars / scoutCount));
	const chunks: BranchMessageRecord[][] = [];
	let current: BranchMessageRecord[] = [];
	let currentChars = 0;
	for (let i = range.start; i <= range.end; i++) {
		const record = snapshot.records[i]!;
		const text = projectRecordText(record, omitThinking);
		if (!text) continue;
		const size = Math.min(text.length, maxEntryChars) + SCOUT_ENTRY_OVERHEAD_CHARS;
		const isLastChunk = chunks.length === scoutCount - 1;
		if (current.length > 0 && (currentChars + size > hardChunkChars || (!isLastChunk && currentChars >= softChunkChars))) {
			chunks.push(current);
			current = [];
			currentChars = 0;
			if (chunks.length === scoutCount) break;
		}
		current.push(record);
		currentChars += size;
	}
	if (current.length > 0 && chunks.length < scoutCount) chunks.push(current);

	const completeFn = options.completeFn ?? completeSimple;
	const timeoutMs = options.timeoutMs ?? DEFAULT_SCOUT_TIMEOUT_MS;
	const runId = crypto.randomUUID().slice(0, 8);
	const requestLimit = Math.floor(windowTokens * 0.9);
	const policyStop = new AbortController();
	/** Re-reads the live policy; once secrets are on, every scout still running is cancelled. */
	const secretsTripped = (): boolean => {
		if (policyStop.signal.aborted) return true;
		if (!options.isSecretsEnabled()) return false;
		policyStop.abort();
		return true;
	};

	const runScout = async (records: BranchMessageRecord[], index: number): Promise<ScoutChunkOutcome> => {
		const first = records[0]!;
		const last = records.at(-1)!;
		const report: ScoutChunkReport = {
			index,
			records: records.length,
			fromTurn: snapshot.turnByEntryId.get(first.entryId) ?? 0,
			toTurn: snapshot.turnByEntryId.get(last.entryId) ?? 0,
			startEntryId: first.entryId,
			endEntryId: last.entryId,
			status: "ok",
			findings: 0,
			droppedUnverified: 0,
		};
		const failed = (status: ScoutChunkReport["status"], error: string): ScoutChunkOutcome => {
			report.status = status;
			report.error = error;
			return { report, findings: [], truncatedEntries: 0 };
		};
		const request = buildScoutRequest({
			query,
			chunkIndex: index,
			chunkCount: chunks.length,
			records,
			turnByEntryId: snapshot.turnByEntryId,
			maxEntryChars,
			omitThinking,
		});
		const inputTokens = countRequestTokensExact(request, model);
		if (inputTokens + SCOUT_OUTPUT_TOKENS > requestLimit) {
			return failed("error", `chunk (${inputTokens} tokens) does not fit the scout model window (${windowTokens}); narrow the range or raise maxScouts`);
		}
		const timeout = AbortSignal.timeout(timeoutMs);
		const signal = AbortSignal.any(options.signal ? [options.signal, timeout, policyStop.signal] : [timeout, policyStop.signal]);
		const interrupted = (): ScoutChunkOutcome => {
			if (policyStop.signal.aborted) return failed("aborted", "scout stopped: secrets.enabled was turned on");
			return options.signal?.aborted ? failed("aborted", "scout aborted") : failed("timeout", `scout timed out after ${timeoutMs} ms`);
		};
		if (secretsTripped()) return interrupted();
		let response: AssistantMessage;
		const maxTokens = sideCallWireMaxTokens(model, SCOUT_OUTPUT_TOKENS, inputTokens, requestLimit, SCOUT_REASONING_HEADROOM_TOKENS);
		try {
			response = await completeFn(
				model,
				{ systemPrompt: request.systemPrompt, messages: request.messages, tools: [] },
				{
					apiKey: options.apiKey,
					sessionId: `${options.sessionId}:autobio-scout:${runId}:${index}`,
					maxTokens,
					...sideCallReasoningOptions(model),
					signal,
					// Last gate before bytes leave the process: provider-slot and credential waits can outlive the check above.
					beforeDispatch: () => {
						if (secretsTripped()) throw new Error(SCOUT_SECRETS_REASON);
					},
				},
			);
		} catch (error) {
			return signal.aborted ? interrupted() : failed("error", error instanceof Error ? error.message : String(error));
		}
		if (secretsTripped()) return interrupted();
		if (response.stopReason === "aborted") return interrupted();
		if (response.stopReason !== "stop") {
			return failed("error", `scout reply ended with stopReason "${response.stopReason}"${response.errorMessage ? `: ${response.errorMessage}` : ""}`);
		}
		if (response.content.some(block => block.type === "toolCall")) return failed("error", "scout reply contained tool calls");
		const parsed = parseScoutFindings(assistantText(response));
		if (!parsed.ok) return failed("error", parsed.reason);

		const recordById = new Map(records.map(record => [record.entryId, record]));
		const normalizedVisible = new Map<string, string>();
		const normalizedRaw = new Map<string, string>();
		const seen = new Set<string>();
		const findings: ScoutFinding[] = [];
		report.droppedUnverified = parsed.malformed;
		for (const raw of parsed.findings) {
			const record = recordById.get(raw.entryId);
			const quote = normalizeQuoteText(raw.quote);
			let visibleHaystack = record && normalizedVisible.get(record.entryId);
			let rawHaystack = record && normalizedRaw.get(record.entryId);
			if (record && visibleHaystack === undefined) {
				visibleHaystack = normalizeQuoteText(projectRecordText(record, omitThinking) ?? "");
				normalizedVisible.set(record.entryId, visibleHaystack);
			}
			if (record && rawHaystack === undefined) {
				rawHaystack = normalizeQuoteText(record.plainText);
				normalizedRaw.set(record.entryId, rawHaystack);
			}
			if (!record || !quote || !visibleHaystack?.includes(quote) || !rawHaystack?.includes(quote)) {
				report.droppedUnverified++;
				continue;
			}
			const key = `${record.entryId}\u0000${quote}`;
			if (seen.has(key)) continue;
			seen.add(key);
			const segment = findSegmentForEntry(snapshot.state.segments, record.entryId, snapshot.entryIndexById);
			findings.push({
				entryId: record.entryId,
				turn: snapshot.turnByEntryId.get(record.entryId) ?? 0,
				timestamp: record.timestamp,
				role: record.role,
				...(segment ? { segmentId: segment.id } : {}),
				quote,
				relevance: raw.relevance.trim(),
				chunkIndex: index,
			});
		}
		report.findings = findings.length;
		return { report, findings, truncatedEntries: request.truncatedEntryIds.length };
	};

	const outcomes = await Promise.all(chunks.map(runScout));
	if (secretsTripped()) return empty("blocked", SCOUT_SECRETS_REASON, recordsTotal);
	const report: ScoutReport = {
		status: "ok",
		findings: [],
		scoutsRun: outcomes.length,
		scoutsFailed: 0,
		droppedUnverified: 0,
		chunks: [],
		coverage: { recordsTotal, recordsScanned: 0, truncatedEntries: 0 },
		modelKey,
	};
	for (const outcome of outcomes) {
		report.chunks.push(outcome.report);
		report.droppedUnverified += outcome.report.droppedUnverified;
		if (outcome.report.status !== "ok") {
			report.scoutsFailed++;
			continue;
		}
		report.coverage.recordsScanned += outcome.report.records;
		report.coverage.truncatedEntries += outcome.truncatedEntries;
		for (const finding of outcome.findings) report.findings.push(finding);
	}
	const caveats: string[] = [];
	if (report.scoutsFailed > 0) caveats.push(`${report.scoutsFailed} of ${report.scoutsRun} scout(s) failed`);
	const unscanned = recordsTotal - report.coverage.recordsScanned;
	if (unscanned > 0) caveats.push(`${unscanned} of ${recordsTotal} entries were not scanned`);
	if (report.coverage.truncatedEntries > 0) {
		caveats.push(`${report.coverage.truncatedEntries} long entr${report.coverage.truncatedEntries === 1 ? "y was" : "ies were"} shown to scouts with the middle elided`);
	}
	if (caveats.length > 0) report.reason = caveats.join("; ");
	if (report.scoutsFailed === report.scoutsRun) report.status = "error";
	else if (report.scoutsFailed > 0 || unscanned > 0) report.status = "partial";
	return report;
}
