// Read-only range summarization (merge) authored by the active session model in first person.
// Compresses a pinned fork (or arbitrary branch range [fromEntryId..toEntryId]) into a single
// self-contained memory targeting `budgetTokens` without mutating the source session's state.

import {
	type ApiKey,
	type AssistantMessage,
	completeSimple,
	type Model,
	type SimpleStreamOptions,
} from "@oh-my-pi/pi-ai";
import { countTokensExact, estimateMemorySegmentTokens, isPinnedRecord, isProviderRefusalErrorText, segmentBranchEnd, segmentBranchStart } from "./branch.ts";
import { checkTransportSupport, formatModelKey, omitsQuotedThinking, sideCallReasoningOptions, sideCallWireMaxTokens } from "./config.ts";
import { FOLD_REASONING_HEADROOM_TOKENS, PREFLIGHT_RATIO, SECRETS_BLOCKED_REASON, type CompleteFn } from "./fold.ts";
import {
	buildRangeSummaryRequest,
	countRequestTokensExact,
	DEFAULT_MAX_THINKING_CHARS,
	DEFAULT_MAX_TOOL_RESULT_CHARS,
	type FoldRequest,
	type RangeSummaryItem,
	renderTurnAsQuotedTranscript,
	turnRenderLadder,
	validateSummaryResponse,
} from "./prompts.ts";
import type {
	ActiveBranchSnapshot,
	AutobioProfileConfig,
	BranchMessageRecord,
	EffectiveBudgets,
	FoldSegment,
	SummarizeRangeOptions,
	SummarizeRangeResult,
	SummarizeRangeUsage,
	TurnUnit,
} from "./types.ts";

export interface RangeSummaryDeps {
	sessionId: string;
	sessionGeneration: number;
	getSessionGeneration: () => number;
	getModel: () => Model | undefined;
	getSnapshot: () => ActiveBranchSnapshot;
	config: AutobioProfileConfig;
	budgets: EffectiveBudgets;
	isSecretsEnabled: () => boolean;
	getApiKeyResolver: (model: Model, sessionId: string) => ApiKey | undefined;
	options: SummarizeRangeOptions;
	completeFn?: CompleteFn;
	personaName?: string;
	reasoning?: SimpleStreamOptions["reasoning"];
}

export const MIN_RANGE_SUMMARY_TOKENS = 100;
const MAX_REDUCE_DEPTH = 4;

function errorMessage(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

interface ResolvedRange {
	fromEntryId: string;
	toEntryId: string;
	lastIncludedEntryId: string;
	anchorPin?: TurnUnit;
	workItems: RangeSummaryItem[];
	segmentIdsIncluded: string[];
	verbatimTurnsIncluded: number;
	startTurn: number;
	endTurn: number;
}

function makeTurnFragment(entries: BranchMessageRecord[], turnNumber: number, pinned?: boolean): TurnUnit {
	const first = entries[0]!;
	const last = entries[entries.length - 1]!;
	const toolsUsed: string[] = [];
	let estimatedTokens = 0;
	let pinLabel: string | undefined;
	for (const record of entries) {
		estimatedTokens += record.estimatedTokens;
		for (const tool of record.toolsUsed) if (!toolsUsed.includes(tool)) toolsUsed.push(tool);
		if (!pinLabel && record.pinLabel) pinLabel = record.pinLabel;
	}
	return {
		turn: turnNumber,
		entryIds: entries.map(record => record.entryId),
		startEntryId: first.entryId,
		endEntryId: last.entryId,
		startTimestamp: first.timestamp,
		endTimestamp: last.timestamp,
		estimatedTokens,
		toolsUsed,
		...(pinned ? { pinned: true } : {}),
		...(pinLabel ? { pinLabel } : {}),
		entries,
	};
}

function resolveRangeItems(
	snapshot: ActiveBranchSnapshot,
	fromEntryId: string | undefined,
	toEntryId: string | undefined,
): { ok: true; range: ResolvedRange } | { ok: false; status: "empty" | "error"; reason: string } {
	const { turns, records, state, entryIndexById, leafEntryId } = snapshot;
	const indexOf = (id: string) => entryIndexById.get(id) ?? -1;

	let fromIdx: number;
	let resolvedFromId: string | undefined = fromEntryId;
	if (fromEntryId !== undefined) {
		fromIdx = indexOf(fromEntryId);
		if (fromIdx < 0) {
			return { ok: false, status: "error", reason: `start entry "${fromEntryId}" is not on the active branch` };
		}
	} else {
		// Resolve to the actual latest `autobio-pin` record ID so a mid-exchange pin never pulls in pre-pin entries.
		const latestPinRecord = records.findLast(isPinnedRecord);
		if (latestPinRecord) {
			resolvedFromId = latestPinRecord.entryId;
			fromIdx = latestPinRecord.branchIndex;
		} else {
			fromIdx = snapshot.activeStartIndex;
			resolvedFromId = records[0]?.entryId;
		}
	}

	let toIdx: number;
	let resolvedToId: string | undefined = toEntryId ?? leafEntryId ?? undefined;
	if (toEntryId !== undefined) {
		toIdx = indexOf(toEntryId);
		if (toIdx < 0) {
			return { ok: false, status: "error", reason: `end entry "${toEntryId}" is not on the active branch` };
		}
	} else if (leafEntryId !== null) {
		toIdx = indexOf(leafEntryId);
	} else {
		return { ok: false, status: "empty", reason: "active branch is empty" };
	}

	if (toIdx < fromIdx || !resolvedFromId || !resolvedToId) {
		return { ok: false, status: "empty", reason: "requested range is empty" };
	}

	// Collect turns overlapping [fromIdx .. toIdx]. Boundary turns will be clipped strictly to [fromIdx .. toIdx]
	// so no entry outside the requested inclusive endpoints is ever disclosed to the provider.
	const selectedTurns: TurnUnit[] = [];
	for (const turn of turns) {
		const tStart = indexOf(turn.startEntryId);
		const tEnd = indexOf(turn.endEntryId);
		if (tEnd < fromIdx) continue;
		if (tStart > toIdx) break;
		selectedTurns.push(turn);
	}
	// Whole segments completely contained within [fromIdx .. toIdx] stand in for their raw turns;
	// partial segments (if caller picked an interior entryId) fall back to clipped raw records cleanly.
	const anchors = snapshot.archiveAnchors ?? [];
	const wholeSegments: Array<{ segment: FoldSegment; startIdx: number; endIdx: number }> = [];
	for (const segment of state.segments) {
		const sStart = segmentBranchStart(segment, entryIndexById);
		const sEnd = segmentBranchEnd(segment, entryIndexById);
		if (sStart < 0 || sEnd < sStart || sEnd > toIdx) continue;
		if (segment.archivedStartEntryId !== undefined) {
			// Hybrid archived+live segment: include only when its archived prefix anchor is ALSO
			// inside [fromIdx .. sStart]; otherwise fall back to clipped live records so turns
			// before `fromEntryId` are never disclosed via the combined summary.
			const prefixAnchor = anchors.find(
				anchor =>
					anchor.branchIndex <= sStart &&
					(anchor.startTurn === undefined || anchor.endTurn === undefined
						? true
						: anchor.startTurn <= segment.startTurn && segment.startTurn <= anchor.endTurn),
			);
			if (!prefixAnchor || prefixAnchor.branchIndex < fromIdx) continue;
		} else if (sStart < fromIdx) {
			continue;
		}
		wholeSegments.push({ segment, startIdx: sStart, endIdx: sEnd });
	}
	if (selectedTurns.length === 0 && wholeSegments.length === 0) {
		return { ok: false, status: "empty", reason: "no conversation turns in the requested range" };
	}

	const items: RangeSummaryItem[] = [];
	const segmentIdsIncluded: string[] = [];
	let verbatimTurnsIncluded = 0;
	let lastIncludedEntryId: string | undefined;
	let segCursor = 0;
	let turnCursor = 0;
	while (turnCursor < selectedTurns.length) {
		const turn = selectedTurns[turnCursor]!;
		const tStart = indexOf(turn.startEntryId);
		while (segCursor < wholeSegments.length && wholeSegments[segCursor]!.segment.archived && wholeSegments[segCursor]!.startIdx < tStart) {
			const archivedSeg = wholeSegments[segCursor]!.segment;
			items.push({ kind: "segment", segment: archivedSeg });
			segmentIdsIncluded.push(archivedSeg.id);
			lastIncludedEntryId = archivedSeg.anchorEntryId ?? archivedSeg.endEntryId;
			segCursor++;
		}
		const segEntry = wholeSegments[segCursor];
		if (segEntry && !segEntry.segment.archived && tStart >= segEntry.startIdx && tStart <= segEntry.endIdx) {
			items.push({ kind: "segment", segment: segEntry.segment });
			segmentIdsIncluded.push(segEntry.segment.id);
			lastIncludedEntryId = segEntry.segment.endEntryId;
			while (
				turnCursor < selectedTurns.length &&
				indexOf(selectedTurns[turnCursor]!.endEntryId) <= segEntry.endIdx
			) {
				turnCursor++;
			}
			segCursor++;
			continue;
		}
		// Clip to strictly in-range records and isolate any pinned records into 1-record pin fragments
		// so mid-exchange pins never swallow surrounding conversation records into `<anchor_marker>`.
		const inRange = turn.entries.filter(record => record.branchIndex >= fromIdx && record.branchIndex <= toIdx);
		let buf: BranchMessageRecord[] = [];
		let turnCounted = false;
		const flushBuf = (): void => {
			if (buf.length === 0) return;
			items.push({ kind: "turn", turn: makeTurnFragment(buf, turn.turn) });
			lastIncludedEntryId = buf[buf.length - 1]!.entryId;
			if (!turnCounted) {
				verbatimTurnsIncluded++;
				turnCounted = true;
			}
			buf = [];
		};
		for (const record of inRange) {
			if (isPinnedRecord(record)) {
				flushBuf();
				items.push({ kind: "pin", turn: makeTurnFragment([record], turn.turn, true) });
				lastIncludedEntryId = record.entryId;
			} else {
				buf.push(record);
			}
		}
		flushBuf();
		turnCursor++;
	}
	while (segCursor < wholeSegments.length) {
		const trailingSeg = wholeSegments[segCursor]!.segment;
		if (trailingSeg.archived) {
			items.push({ kind: "segment", segment: trailingSeg });
			segmentIdsIncluded.push(trailingSeg.id);
			lastIncludedEntryId = trailingSeg.anchorEntryId ?? trailingSeg.endEntryId;
		}
		segCursor++;
	}

	// If the range begins on a pinned marker (e.g. a fork identity marker), promote ONLY that pin record
	// to read-only anchor framing so every map-reduce pass retains the fork's identity while keeping all
	// subsequent in-range conversation records as work items.
	let anchorPin: TurnUnit | undefined;
	let workItems = items;
	if (items[0]?.kind === "pin") {
		anchorPin = items[0].turn;
		workItems = items.slice(1);
	}
	const hasWork = workItems.some(item => item.kind !== "pin");
	if (!hasWork || !lastIncludedEntryId) {
		return {
			ok: false,
			status: "empty",
			reason: "no conversation turns after the anchor to summarize",
		};
	}

	const firstWork = workItems[0]!;
	const lastWork = workItems[workItems.length - 1]!;
	const itemStartTurn = (it: RangeSummaryItem): number =>
		it.kind === "segment" ? it.segment.startTurn : it.kind === "chunk" ? it.startTurn : it.turn.turn;
	const itemEndTurn = (it: RangeSummaryItem): number =>
		it.kind === "segment" ? it.segment.endTurn : it.kind === "chunk" ? it.endTurn : it.turn.turn;

	return {
		ok: true,
		range: {
			fromEntryId: resolvedFromId,
			toEntryId: resolvedToId,
			lastIncludedEntryId,
			anchorPin,
			workItems,
			segmentIdsIncluded,
			verbatimTurnsIncluded,
			startTurn: itemStartTurn(firstWork),
			endTurn: itemEndTurn(lastWork),
		},
	};
}

/**
 * Summarizes `[fromEntryId .. toEntryId]` (default: latest `autobio-pin` to leaf, or full active
 * branch if no pin exists) into one first-person autobiographical memory targeting `budgetTokens`.
 * Strictly read-only on session state; supports single-pass and hierarchical multi-pass reduction.
 */
export async function runRangeSummary(deps: RangeSummaryDeps): Promise<SummarizeRangeResult> {
	if (deps.isSecretsEnabled()) return { status: "blocked", reason: SECRETS_BLOCKED_REASON };
	const capturedModel = deps.getModel();
	if (!capturedModel) return { status: "blocked", reason: "no active model to author the summary" };
	const transport = checkTransportSupport(capturedModel);
	if (!transport.supported) {
		return { status: "blocked", reason: transport.reason ?? `transport of ${formatModelKey(capturedModel)} is not supported` };
	}

	const rawBudget = deps.options.budgetTokens;
	if (typeof rawBudget !== "number" || !Number.isFinite(rawBudget) || rawBudget <= 0) {
		return { status: "error", reason: "budgetTokens must be a positive finite number" };
	}

	const capturedGen = deps.sessionGeneration;
	const { config, budgets, options } = deps;
	const signal = options.signal;
	const completeFn = deps.completeFn ?? completeSimple;
	const personaName = options.personaName ?? deps.personaName ?? config.personaName;
	const modelKey = formatModelKey(capturedModel);
	const requestLimit = Math.floor(budgets.effectiveBudget * PREFLIGHT_RATIO);
	const wireLimit =
		capturedModel.contextWindow && capturedModel.contextWindow > 0
			? Math.floor(capturedModel.contextWindow * PREFLIGHT_RATIO)
			: requestLimit;

	const maxBudgetTokens = Math.max(
		MIN_RANGE_SUMMARY_TOKENS,
		Math.min(
			Math.floor(budgets.effectiveBudget * 0.5),
			capturedModel.maxTokens && capturedModel.maxTokens > 0
				? Math.floor(capturedModel.maxTokens * 0.75)
				: Number.MAX_SAFE_INTEGER,
		),
	);
	const targetTokens = Math.max(MIN_RANGE_SUMMARY_TOKENS, Math.min(Math.floor(rawBudget), maxBudgetTokens));

	const interruption = (): SummarizeRangeResult | undefined => {
		if (deps.isSecretsEnabled()) return { status: "blocked", reason: SECRETS_BLOCKED_REASON };
		if (signal?.aborted) return { status: "aborted", reason: "range summary aborted" };
		if (deps.getSessionGeneration() !== capturedGen) {
			return { status: "aborted", reason: "session changed while summarizing" };
		}
		if (deps.getModel() !== capturedModel) return { status: "aborted", reason: "active model changed while summarizing" };
		return undefined;
	};
	const interruptedAtStart = interruption();
	if (interruptedAtStart) return interruptedAtStart;

	const snapshot = deps.getSnapshot();
	const resolved = resolveRangeItems(snapshot, options.fromEntryId, options.toEntryId);
	if (!resolved.ok) {
		return { status: resolved.status, reason: resolved.reason };
	}
	const { fromEntryId, toEntryId, lastIncludedEntryId, anchorPin, segmentIdsIncluded, verbatimTurnsIncluded, startTurn, endTurn } =
		resolved.range;

	const outputReserve = (tokens: number): number => {
		const wanted = Math.ceil(tokens * 1.35) + 128;
		const cap = capturedModel.maxTokens;
		return cap && cap > 0 ? Math.min(wanted, cap) : wanted;
	};

	const totalUsage: SummarizeRangeUsage = {
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 0,
		costTotal: 0,
	};
	let passes = 0;
	let lastServedModel: string | undefined;

	const callModel = async (
		request: FoldRequest,
		maxTokens: number,
	): Promise<{ ok: true; summary: string } | { ok: false; failure: SummarizeRangeResult }> => {
		const refused = interruption();
		if (refused) return { ok: false, failure: refused };
		let response: AssistantMessage;
		const passId = ++passes;
		try {
			response = await completeFn(
				capturedModel,
				{ systemPrompt: request.systemPrompt, messages: request.messages, tools: [] },
				{
					apiKey: deps.getApiKeyResolver(capturedModel, deps.sessionId),
					sessionId: `${deps.sessionId}:autobio-merge:${passId}`,
					maxTokens,
					signal,
					...sideCallReasoningOptions(capturedModel, deps.reasoning),
					beforeDispatch: () => {
						const blocked = interruption();
						if (blocked) throw new Error(blocked.reason ?? `range summary ${blocked.status}`);
					},
				},
			);
		} catch (error) {
			const interrupted = interruption();
			if (interrupted) return { ok: false, failure: interrupted };
			const msg = errorMessage(error);
			const reason = `range summary failed: ${msg}`;
			return {
				ok: false,
				failure: {
					status: "error",
					reason,
					...(isProviderRefusalErrorText(msg) ? { modelReason: "range summary request was refused by the provider" } : {}),
				},
			};
		}
		if (response.usage) {
			totalUsage.input += response.usage.input ?? 0;
			totalUsage.output += response.usage.output ?? 0;
			totalUsage.cacheRead += response.usage.cacheRead ?? 0;
			totalUsage.cacheWrite += response.usage.cacheWrite ?? 0;
			totalUsage.totalTokens += response.usage.totalTokens ?? 0;
			totalUsage.costTotal += response.usage.cost?.total ?? 0;
			options.onUsage?.(response.usage, capturedModel);
		}
		const interrupted = interruption();
		if (interrupted) return { ok: false, failure: interrupted };
		if (response.stopReason === "aborted") return { ok: false, failure: { status: "aborted", reason: "range summary aborted" } };
		const validated = validateSummaryResponse(response, capturedModel.id);
		if (!validated.ok) {
			return {
				ok: false,
				failure: { status: "error", reason: validated.reason, ...(validated.modelReason ? { modelReason: validated.modelReason } : {}) },
			};
		}
		if (validated.servedModel) lastServedModel = validated.servedModel;
		return { ok: true, summary: validated.summary };
	};

	const omitThinking = omitsQuotedThinking(capturedModel);
	const defaultThinkingChars = omitThinking ? 0 : DEFAULT_MAX_THINKING_CHARS;
	const renderLadder = turnRenderLadder(omitThinking);
	const itemTokens = (item: RangeSummaryItem, maxToolResultChars: number, maxThinkingChars: number): number => {
		switch (item.kind) {
			case "pin":
			case "turn":
				return countTokensExact(renderTurnAsQuotedTranscript(item.turn, maxToolResultChars, maxThinkingChars), capturedModel);
			case "segment":
				return estimateMemorySegmentTokens(item.segment, capturedModel);
			case "chunk":
				return countTokensExact(item.summary, capturedModel);
		}
	};

	const itemStartTurn = (it: RangeSummaryItem): number =>
		it.kind === "segment" ? it.segment.startTurn : it.kind === "chunk" ? it.startTurn : it.turn.turn;
	const itemEndTurn = (it: RangeSummaryItem): number =>
		it.kind === "segment" ? it.segment.endTurn : it.kind === "chunk" ? it.endTurn : it.turn.turn;

	const tryFitDirect = (
		items: readonly RangeSummaryItem[],
		goalTokens: number,
		isFinalPass: boolean,
	): { request: FoldRequest; maxTokens: number } | undefined => {
		const visibleMax = outputReserve(goalTokens);
		// Walk the render ladder only when all items can fit in one pass (default rung first; tighter rungs rescue lone huge turns).
		const rungs = items.length === 1 && items[0]!.kind === "turn" ? renderLadder : renderLadder.slice(0, 1);
		for (const { maxToolResultChars, maxThinkingChars } of rungs) {
			let bodyTokens = 0;
			for (const item of items) bodyTokens += itemTokens(item, maxToolResultChars, maxThinkingChars);
			if (bodyTokens > config.maxInputTokensPerPass) continue;
			const request = buildRangeSummaryRequest({
				items,
				anchorPin,
				targetTokens: goalTokens,
				personaName,
				focus: options.focus,
				isIntermediate: !isFinalPass,
				maxToolResultChars,
				maxThinkingChars,
				omitThinking,
			});
			const inputTokens = countRequestTokensExact(request, capturedModel);
			if (inputTokens + visibleMax <= requestLimit) {
				const maxTokens = sideCallWireMaxTokens(
					capturedModel,
					visibleMax,
					inputTokens,
					wireLimit,
					FOLD_REASONING_HEADROOM_TOKENS,
					deps.reasoning,
				);
				return { request, maxTokens };
			}
		}
		return undefined;
	};

	const fitChunk = (
		items: readonly RangeSummaryItem[],
		offset: number,
	): { request: FoldRequest; count: number; maxTokens: number } | undefined => {
		for (const { maxToolResultChars, maxThinkingChars } of renderLadder) {
			const isDefault =
				maxToolResultChars === DEFAULT_MAX_TOOL_RESULT_CHARS && maxThinkingChars === defaultThinkingChars;
			const maxCount = isDefault ? items.length - offset : 1;
			let count = 0;
			let passTokens = 0;
			while (count < maxCount) {
				const tok = itemTokens(items[offset + count]!, maxToolResultChars, maxThinkingChars);
				if (passTokens + tok > config.maxInputTokensPerPass) break;
				passTokens += tok;
				count++;
			}
			if (count === 0) continue;
			for (;;) {
				const slice = items.slice(offset, offset + count);
				let rawTok = 0;
				for (const item of slice) rawTok += itemTokens(item, maxToolResultChars, maxThinkingChars);
				const chunkTarget = Math.max(
					MIN_RANGE_SUMMARY_TOKENS,
					Math.min(
						config.maxSummaryTokens,
						Math.max(config.minSummaryTokens, Math.floor(rawTok * config.l1CompressionRatio), Math.floor(targetTokens / 2)),
						Math.max(MIN_RANGE_SUMMARY_TOKENS, Math.floor(rawTok / 2)),
					),
				);
				const visibleMax = outputReserve(chunkTarget);
				const request = buildRangeSummaryRequest({
					items: slice,
					anchorPin,
					targetTokens: chunkTarget,
					personaName,
					focus: options.focus,
					isIntermediate: true,
					maxToolResultChars,
					maxThinkingChars,
					omitThinking,
				});
				const inputTokens = countRequestTokensExact(request, capturedModel);
				let excess = inputTokens + visibleMax - requestLimit;
				if (excess <= 0) {
					const maxTokens = sideCallWireMaxTokens(
						capturedModel,
						visibleMax,
						inputTokens,
						wireLimit,
						FOLD_REASONING_HEADROOM_TOKENS,
						deps.reasoning,
					);
					return { request, count, maxTokens };
				}
				if (count === 1) break;
				while (count > 1 && excess > 0) {
					count--;
					excess -= itemTokens(items[offset + count]!, maxToolResultChars, maxThinkingChars);
				}
			}
		}
		return undefined;
	};

	let currentItems = resolved.range.workItems;
	for (let depth = 0; depth <= MAX_REDUCE_DEPTH; depth++) {
		const direct = tryFitDirect(currentItems, targetTokens, true);
		if (direct) {
			const reply = await callModel(direct.request, direct.maxTokens);
			if (!reply.ok) return { ...reply.failure, passes, modelKey, usage: totalUsage };
			const summaryTokens = countTokensExact(reply.summary, capturedModel);
			return {
				status: "ok",
				summary: reply.summary,
				summaryTokens,
				fromEntryId,
				toEntryId,
				lastIncludedEntryId,
				startTurn,
				endTurn,
				segmentIdsIncluded,
				verbatimTurnsIncluded,
				passes,
				modelKey,
				...(lastServedModel ? { servedModel: lastServedModel } : {}),
				usage: totalUsage,
			};
		}
		if (depth === MAX_REDUCE_DEPTH || currentItems.length <= 1) {
			return {
				status: "unfit",
				reason: `range turns ${startTurn}–${endTurn} could not be reduced within ${requestLimit} tokens (90% of ${budgets.effectiveBudget})`,
				fromEntryId,
				toEntryId,
				startTurn,
				endTurn,
				passes,
				modelKey,
				usage: totalUsage,
			};
		}
		// Hierarchical map-reduce pass: condense contiguous chunks, then retry direct synthesis.
		const prevTokens = currentItems.reduce(
			(sum, item) => sum + itemTokens(item, DEFAULT_MAX_TOOL_RESULT_CHARS, defaultThinkingChars),
			0,
		);
		const nextItems: RangeSummaryItem[] = [];
		for (let offset = 0; offset < currentItems.length; ) {
			const chunk = fitChunk(currentItems, offset);
			if (!chunk) {
				return {
					status: "unfit",
					reason: `turn ${itemStartTurn(currentItems[offset]!)} could not fit within ${requestLimit} tokens during range reduction`,
					fromEntryId,
					toEntryId,
					startTurn,
					endTurn,
					passes,
					modelKey,
					usage: totalUsage,
				};
			}
			const reply = await callModel(chunk.request, chunk.maxTokens);
			if (!reply.ok) return { ...reply.failure, passes, modelKey, usage: totalUsage };
			const slice = currentItems.slice(offset, offset + chunk.count);
			nextItems.push({
				kind: "chunk",
				startTurn: itemStartTurn(slice[0]!),
				endTurn: itemEndTurn(slice[slice.length - 1]!),
				summary: reply.summary,
			});
			offset += chunk.count;
		}
		const nextTokens = nextItems.reduce(
			(sum, item) => sum + itemTokens(item, DEFAULT_MAX_TOOL_RESULT_CHARS, defaultThinkingChars),
			0,
		);
		if (nextItems.length >= currentItems.length && nextTokens >= prevTokens) {
			return {
				status: "unfit",
				reason: `hierarchical range reduction stalled at ${nextItems.length} chunk(s) (~${nextTokens} tokens)`,
				fromEntryId,
				toEntryId,
				startTurn,
				endTurn,
				passes,
				modelKey,
				usage: totalUsage,
			};
		}
		currentItems = nextItems;
	}

	return {
		status: "unfit",
		reason: `range turns ${startTurn}–${endTurn} exceeded maximum reduction depth`,
		fromEntryId,
		toEntryId,
		startTurn,
		endTurn,
		passes,
		modelKey,
		usage: totalUsage,
	};
}
