import {
	type ApiKey,
	type AssistantMessage,
	type Context,
	completeSimple,
	type Model,
	type SimpleStreamOptions,
} from "@oh-my-pi/pi-ai";
import { estimateMemorySegmentTokens } from "./align.ts";
import { countTokensExact, isValidAutobioState, partitionBranchForFold } from "./branch.ts";
import { checkTransportSupport, formatModelKey, sideCallReasoningOptions, sideCallWireMaxTokens } from "./config.ts";
import {
	buildHalvingFoldRequest,
	buildL1FoldRequest,
	countRequestTokensExact,
	DEFAULT_MAX_THINKING_CHARS,
	DEFAULT_MAX_TOOL_RESULT_CHARS,
	type FoldRequest,
	renderTurnAsQuotedTranscript,
	validateSummaryResponse,
} from "./prompts.ts";
import type {
	ActiveBranchSnapshot,
	AutobioProfileConfig,
	AutobioStateV1,
	EffectiveBudgets,
	FoldResult,
	FoldSegment,
	StagedFoldSummary,
	TurnUnit,
} from "./types.ts";

export type CompleteFn = (model: Model, context: Context, options?: SimpleStreamOptions) => Promise<AssistantMessage>;

export interface FoldContextDeps {
	/** Owning session ID: keys the API-key resolver and prefixes the unique side `sessionId`. */
	sessionId: string;
	/** Session generation captured by the caller when the fold was requested. */
	sessionGeneration: number;
	/** Live session generation (bumped on switch/tree/branch/clear/disable). */
	getSessionGeneration: () => number;
	/** Live active model; the object captured at start is the only one ever called and is `===`-checked at commit. */
	getModel: () => Model | undefined;
	/** Fresh fenced snapshot of the live branch. `snapshot.state` is the base state and the CAS reference. */
	getSnapshot: () => ActiveBranchSnapshot;
	config: AutobioProfileConfig;
	budgets: EffectiveBudgets;
	/** Live host secret-obfuscation policy; re-read before every request, at dispatch and at commit. */
	isSecretsEnabled: () => boolean;
	getApiKeyResolver: (model: Model, sessionId: string) => ApiKey | undefined;
	signal?: AbortSignal;
	completeFn?: CompleteFn;
	/** Note-to-future-self: recorded as `lastRolloverNote` on the committed state, never sent to the model. */
	note?: string;
	/**
	 * One-shot Tail target for this fold only, clamped to `[0, budgets.tailTargetTokens]`. It moves the
	 * Middle/Tail boundary and nothing else; the newest turn unit always stays verbatim.
	 */
	tailTokens?: number;
	/** Static persona label for the neutral framing; defaults to `config.personaName`. */
	personaName?: string;
	reasoning?: SimpleStreamOptions["reasoning"];
	now?: () => number;
}

/** Share of the effective budget one side request (input + output reserve) may occupy. */
const PREFLIGHT_RATIO = 0.9;
/** Extra wire output headroom on reasoning models whose thinking tokens share `maxTokens` with the summary. */
const FOLD_REASONING_HEADROOM_TOKENS = 12_288;
/** Minimum proportional token reduction required to commit a single-segment (no-merge) re-condensation. */
const SINGLE_SEGMENT_MIN_REDUCTION_RATIO = 0.2;
/**
 * Tool-result and reasoning bounds tried, in order, when a single turn unit does not fit at the default bound.
 * User/assistant prose is never truncated; transient intermediate `[my reasoning]` blocks shrink alongside tool
 * payloads and are omitted on the tightest rescue rungs so multi-tool reasoning turns do not wedge folding.
 */
const TURN_RENDER_LADDER: ReadonlyArray<{ maxToolResultChars: number; maxThinkingChars: number }> = [
	{ maxToolResultChars: DEFAULT_MAX_TOOL_RESULT_CHARS, maxThinkingChars: DEFAULT_MAX_THINKING_CHARS },
	{ maxToolResultChars: 2_000, maxThinkingChars: 1_000 },
	{ maxToolResultChars: 1_000, maxThinkingChars: 500 },
	{ maxToolResultChars: 500, maxThinkingChars: 0 },
	{ maxToolResultChars: 250, maxThinkingChars: 0 },
];
const SECRETS_BLOCKED_REASON =
	"secrets.enabled is on: a fold would send raw history outside the host's secret obfuscation, so folding is paused";

type StepFailure = { status: "unfit" | "error" | "blocked" | "aborted" | "stale"; reason: string };

interface FoldOutcome {
	result: FoldResult;
	/** The state the fold was computed against; set once the fold has read it. */
	baseState?: AutobioStateV1;
}

function errorMessage(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

function mergeToolsUsed(lists: Iterable<{ toolsUsed: string[] }>): string[] {
	const tools = new Set<string>();
	for (const item of lists) for (const tool of item.toolsUsed) tools.add(tool);
	return [...tools].sort();
}

/** Whether two states describe the same fold revision: same sequence, Head end and segment spans. */
function sameFoldRevision(a: AutobioStateV1, b: AutobioStateV1): boolean {
	if (a.nextSeq !== b.nextSeq || a.headEndEntryId !== b.headEndEntryId || a.segments.length !== b.segments.length) {
		return false;
	}
	for (let i = 0; i < a.segments.length; i++) {
		const left = a.segments[i]!;
		const right = b.segments[i]!;
		if (left.id !== right.id || left.startEntryId !== right.startEntryId || left.endEntryId !== right.endEntryId) {
			return false;
		}
	}
	return true;
}

async function executeFold(deps: FoldContextDeps): Promise<FoldOutcome> {
	if (deps.isSecretsEnabled()) return { result: { status: "blocked", reason: SECRETS_BLOCKED_REASON } };
	const capturedModel = deps.getModel();
	if (!capturedModel) return { result: { status: "blocked", reason: "no active model to author the fold" } };
	const transport = checkTransportSupport(capturedModel);
	if (!transport.supported) {
		const reason = transport.reason ?? `transport of ${formatModelKey(capturedModel)} is not supported`;
		return { result: { status: "blocked", reason } };
	}
	const capturedGen = deps.sessionGeneration;
	const { config, budgets, signal } = deps;
	const now = deps.now ?? Date.now;
	const completeFn = deps.completeFn ?? completeSimple;
	const personaName = deps.personaName ?? config.personaName;
	const modelKey = formatModelKey(capturedModel);
	const requestLimit = Math.floor(budgets.effectiveBudget * PREFLIGHT_RATIO);
	const wireLimit =
		capturedModel.contextWindow && capturedModel.contextWindow > 0
			? Math.floor(capturedModel.contextWindow * PREFLIGHT_RATIO)
			: requestLimit;

	/** Why the fold may not go on, read from the live session: policy first, then cancellation, then staleness. */
	const interruption = (): StepFailure | undefined => {
		if (deps.isSecretsEnabled()) return { status: "blocked", reason: SECRETS_BLOCKED_REASON };
		if (signal?.aborted) return { status: "aborted", reason: "fold aborted" };
		if (deps.getSessionGeneration() !== capturedGen) {
			return { status: "stale", reason: "session changed while folding" };
		}
		if (deps.getModel() !== capturedModel) return { status: "stale", reason: "active model changed while folding" };
		return undefined;
	};
	const interruptedAtStart = interruption();
	if (interruptedAtStart) return { result: interruptedAtStart };

	const base = deps.getSnapshot();
	const baseState = base.state;
	const tailOverride = deps.tailTokens;
	const plan = partitionBranchForFold(
		base,
		typeof tailOverride === "number" && Number.isFinite(tailOverride)
			? { ...budgets, tailTargetTokens: Math.max(0, Math.min(Math.floor(tailOverride), budgets.tailTargetTokens)) }
			: budgets,
		baseState,
		capturedModel,
	);
	const turns = plan.unfoldedMiddleTurns;
	const segmentCost = (segment: FoldSegment): number => estimateMemorySegmentTokens(segment, capturedModel);
	const baseMiddleTokens = plan.existingSegments.reduce((sum, segment) => sum + segmentCost(segment), 0);
	let segments = plan.existingSegments;
	let nextSeq = baseState.nextSeq;

	const outputReserve = (targetTokens: number): number => {
		const wanted = Math.ceil(targetTokens * 1.5) + 256;
		const cap = capturedModel.maxTokens;
		return cap && cap > 0 ? Math.min(wanted, cap) : wanted;
	};

	const summarize = async (
		request: FoldRequest,
		maxTokens: number,
	): Promise<{ summary: string; servedModel?: string } | StepFailure> => {
		const refused = interruption();
		if (refused) return refused;
		let response: AssistantMessage;
		try {
			response = await completeFn(
				capturedModel,
				{ systemPrompt: request.systemPrompt, messages: request.messages, tools: [] },
				{
					apiKey: deps.getApiKeyResolver(capturedModel, deps.sessionId),
					sessionId: `${deps.sessionId}:autobio-fold:${nextSeq}`,
					maxTokens,
					signal,
					...sideCallReasoningOptions(capturedModel, deps.reasoning),
					// Last gate before bytes leave the process: provider-slot and credential waits can outlive the check above.
					beforeDispatch: () => {
						if (deps.isSecretsEnabled()) throw new Error(SECRETS_BLOCKED_REASON);
					},
				},
			);
		} catch (error) {
			return interruption() ?? { status: "error", reason: `fold request failed: ${errorMessage(error)}` };
		}
		const interrupted = interruption();
		if (interrupted) return interrupted;
		if (response.stopReason === "aborted") return { status: "aborted", reason: "fold aborted" };
		const validated = validateSummaryResponse(response, capturedModel.id);
		return validated.ok ? validated : { status: "error", reason: validated.reason };
	};

	const defaultBoundTurnTokens = new Map<TurnUnit, number>();
	/** Exact tokens of one turn unit's quoted transcript; counted once per unit at the default bound. */
	const renderedTurnTokens = (turn: TurnUnit, maxToolResultChars: number, maxThinkingChars: number): number => {
		if (maxToolResultChars !== DEFAULT_MAX_TOOL_RESULT_CHARS || maxThinkingChars !== DEFAULT_MAX_THINKING_CHARS) {
			return countTokensExact(renderTurnAsQuotedTranscript(turn, maxToolResultChars, maxThinkingChars), capturedModel);
		}
		let tokens = defaultBoundTurnTokens.get(turn);
		if (tokens === undefined) {
			tokens = countTokensExact(renderTurnAsQuotedTranscript(turn), capturedModel);
			defaultBoundTurnTokens.set(turn, tokens);
		}
		return tokens;
	};

	/**
	 * Largest prefix of `turns[offset..]` whose quoted transcript stays within `maxInputTokensPerPass` and
	 * whose whole request (input + output reserve) stays within the request limit, both by exact token count.
	 */
	const fitL1Slice = (
		offset: number,
	): { request: FoldRequest; sliceTurns: TurnUnit[]; rawTokens: number; maxTokens: number } | StepFailure => {
		let obstacle = "";
		for (const { maxToolResultChars, maxThinkingChars } of TURN_RENDER_LADDER) {
			// Tighter bounds exist only to rescue a lone turn unit; user and assistant prose are never truncated.
			const isDefaultBound =
				maxToolResultChars === DEFAULT_MAX_TOOL_RESULT_CHARS && maxThinkingChars === DEFAULT_MAX_THINKING_CHARS;
			const maxCount = isDefaultBound ? turns.length - offset : 1;
			let count = 0;
			let passTokens = 0;
			while (count < maxCount) {
				const tokens = renderedTurnTokens(turns[offset + count]!, maxToolResultChars, maxThinkingChars);
				if (passTokens + tokens > config.maxInputTokensPerPass) break;
				passTokens += tokens;
				count++;
			}
			if (count === 0) {
				obstacle = `its quoted transcript alone exceeds maxInputTokensPerPass (${config.maxInputTokensPerPass} tokens); raise maxInputTokensPerPass`;
				continue;
			}
			for (;;) {
				const sliceTurns = turns.slice(offset, offset + count);
				let rawTokens = 0;
				for (const turn of sliceTurns) rawTokens += turn.estimatedTokens;
				const proportional = Math.floor(rawTokens * config.l1CompressionRatio);
				const clamped = Math.min(Math.max(proportional, config.minSummaryTokens), config.maxSummaryTokens);
				const targetTokens = Math.max(1, Math.min(clamped, Math.floor(rawTokens / 2)));
				const visibleMax = outputReserve(targetTokens);
				const request = buildL1FoldRequest({
					sliceTurns,
					headTurns: plan.headTurns,
					priorSegments: segments,
					targetTokens,
					personaName,
					customTemplate: config.prompts?.l1,
					maxToolResultChars,
					maxThinkingChars,
				});
				const inputTokens = countRequestTokensExact(request, capturedModel);
				let excess = inputTokens + visibleMax - requestLimit;
				if (excess <= 0) {
					const maxTokens = sideCallWireMaxTokens(capturedModel, visibleMax, inputTokens, wireLimit, FOLD_REASONING_HEADROOM_TOKENS);
					return { request, sliceTurns, rawTokens, maxTokens };
				}
				if (count === 1) break;
				while (count > 1 && excess > 0) {
					count--;
					excess -= renderedTurnTokens(turns[offset + count]!, maxToolResultChars, maxThinkingChars);
				}
			}
			obstacle =
				`with ${plan.headTurns.length} Head turn(s), ${segments.length} earlier segment(s) and the output reserve, the request exceeds ` +
				`${requestLimit} tokens (90% of the ${budgets.effectiveBudget}-token effective budget); raise budgetTokens, switch to a ` +
				"larger-window model, or lower headConversationTokens";
		}
		const turn = turns[offset]!;
		return {
			status: "unfit",
			reason: `turn ${turn.turn} (entry ${turn.startEntryId}, ~${turn.estimatedTokens} raw tokens) cannot be folded even alone with tool results cut to ${TURN_RENDER_LADDER.at(-1)!.maxToolResultChars} chars and reasoning omitted: ${obstacle}`,
		};
	};

	let failure: StepFailure | undefined;
	let l1Passes = 0;
	let foldedRawTokens = 0;
	let foldedTurns = 0;

	// Stage 1: fold the unfolded Middle into the fewest contiguous L1 slices.
	for (let offset = 0; offset < turns.length; ) {
		const fit = fitL1Slice(offset);
		if ("status" in fit) {
			failure = fit;
			break;
		}
		const outcome = await summarize(fit.request, fit.maxTokens);
		if ("status" in outcome) {
			failure = outcome;
			break;
		}
		const first = fit.sliceTurns[0]!;
		const last = fit.sliceTurns.at(-1)!;
		const segment: FoldSegment = {
			id: `L1-${String(nextSeq).padStart(3, "0")}`,
			level: 1,
			startEntryId: first.startEntryId,
			endEntryId: last.endEntryId,
			startTurn: first.turn,
			endTurn: last.turn,
			startTimestamp: first.startTimestamp,
			endTimestamp: last.endTimestamp,
			rawTokens: fit.rawTokens,
			summaryTokens: 0,
			toolsUsed: mergeToolsUsed(fit.sliceTurns),
			authoredByModel: modelKey,
			...(outcome.servedModel ? { servedModel: outcome.servedModel } : {}),
			summary: outcome.summary,
			createdAt: now(),
		};
		segment.summaryTokens = estimateMemorySegmentTokens(segment, capturedModel);
		if (segment.summaryTokens >= fit.rawTokens) {
			failure = {
				status: "error",
				reason: `memory of turns ${first.turn}–${last.turn} (${segment.summaryTokens} tokens) is not smaller than the ${fit.rawTokens} raw tokens it would replace`,
			};
			break;
		}
		segments = [...segments, segment];
		nextSeq++;
		l1Passes++;
		foldedRawTokens += fit.rawTokens;
		foldedTurns += fit.sliceTurns.length;
		offset += fit.sliceTurns.length;
	}

	// Stage 2: stepwise halving of the oldest segments while the compiled Middle exceeds its budget.
	// Always reprice segments under `capturedModel` so resumed v0.1.0 segments or model switches use active units.
	let halvingSteps = 0;
	while (!failure && halvingSteps < config.maxHalvingSteps) {
		const middleTokens = segments.reduce((sum, segment) => sum + segmentCost(segment), 0);
		if (middleTokens <= budgets.middleBudgetTokens) break;
		const minCount = Math.min(2, segments.length);
		let count = 0;
		let selectedTokens = 0;
		while (count < segments.length && (count < minCount || selectedTokens * 2 < middleTokens)) {
			selectedTokens += segmentCost(segments[count]!);
			count++;
		}
		let fit: { request: FoldRequest; maxTokens: number; nextLevel: number } | undefined;
		let atFloor = false;
		for (;;) {
			const targetTokens = Math.max(config.minSummaryTokens, Math.floor(selectedTokens * 0.5));
			if (targetTokens >= selectedTokens) {
				atFloor = true;
				break;
			}
			let nextLevel = 2;
			for (let i = 0; i < count; i++) nextLevel = Math.max(nextLevel, segments[i]!.level + 1);
			const visibleMax = outputReserve(targetTokens);
			const request = buildHalvingFoldRequest({
				segmentsToMerge: segments.slice(0, count),
				headTurns: plan.headTurns,
				targetTokens,
				nextLevel,
				personaName,
				customTemplate: config.prompts?.halve,
			});
			const inputTokens = countRequestTokensExact(request, capturedModel);
			if (inputTokens + visibleMax <= requestLimit) {
				const maxTokens = sideCallWireMaxTokens(capturedModel, visibleMax, inputTokens, wireLimit, FOLD_REASONING_HEADROOM_TOKENS);
				fit = { request, maxTokens, nextLevel };
				break;
			}
			if (count === minCount) break;
			count--;
			selectedTokens -= segmentCost(segments[count]!);
		}
		// The oldest segments are already at the minimum summary size: nothing left to halve.
		if (atFloor) break;
		if (!fit) {
			failure = {
				status: "unfit",
				reason:
					`Middle (${middleTokens} tokens) exceeds its ${budgets.middleBudgetTokens}-token budget, but merging the oldest ` +
					`${count} segment(s) with the Head and output reserve exceeds ${requestLimit} tokens (90% of the effective budget). ` +
					"Raise budgetTokens or switch to a larger-window model.",
			};
			break;
		}
		const outcome = await summarize(fit.request, fit.maxTokens);
		if ("status" in outcome) {
			failure = outcome;
			break;
		}
		const merging = segments.slice(0, count);
		const first = merging[0]!;
		const last = merging.at(-1)!;
		let rawTokens = 0;
		for (const segment of merging) rawTokens += segment.rawTokens;
		const merged: FoldSegment = {
			id: `L${fit.nextLevel}-${String(nextSeq).padStart(3, "0")}`,
			level: fit.nextLevel,
			startEntryId: first.startEntryId,
			endEntryId: last.endEntryId,
			startTurn: first.startTurn,
			endTurn: last.endTurn,
			startTimestamp: first.startTimestamp,
			endTimestamp: last.endTimestamp,
			rawTokens,
			summaryTokens: 0,
			toolsUsed: mergeToolsUsed(merging),
			authoredByModel: modelKey,
			...(outcome.servedModel ? { servedModel: outcome.servedModel } : {}),
			summary: outcome.summary,
			childIds: merging.map(segment => segment.id),
			createdAt: now(),
		};
		merged.summaryTokens = estimateMemorySegmentTokens(merged, capturedModel);
		if (count === 1) {
			const maxAccepted = Math.min(selectedTokens - 1, Math.floor(selectedTokens * (1 - SINGLE_SEGMENT_MIN_REDUCTION_RATIO)));
			if (merged.summaryTokens > maxAccepted) {
				// Single-segment re-condensation hit the model's prose density floor: stop Stage 2 cleanly
				// rather than churning levels on micro-rephrases or discarding valid earlier passes.
				break;
			}
		} else if (merged.summaryTokens >= selectedTokens) {
			failure = {
				status: "error",
				reason: `merged memory ${merged.id} (${merged.summaryTokens} tokens) is not smaller than the ${selectedTokens} tokens of ${merged.childIds!.join(", ")} it would replace`,
			};
			break;
		}
		segments = [merged, ...segments.slice(count)];
		nextSeq++;
		halvingSteps++;
	}

	// The cycle is atomic: a refused, failed, cancelled or stale step discards every pass before it. Only
	// `unfit` is a boundary rather than a failure — what was folded before the unfoldable unit is kept.
	if (failure && failure.status !== "unfit") return { result: failure, baseState };
	if (l1Passes === 0 && halvingSteps === 0) {
		if (failure) return { result: failure, baseState };
		const reason =
			baseMiddleTokens > budgets.middleBudgetTokens
				? `nothing to fold; Middle (${baseMiddleTokens} tokens) is over its ${budgets.middleBudgetTokens}-token budget but cannot be halved further`
				: "nothing to fold and Middle fits its budget";
		return { result: { status: "noop", reason }, baseState };
	}

	// Stage 3: CAS against the live session before proposing the new state.
	const stale = (reason: string): FoldOutcome => ({ result: { status: "stale", reason }, baseState });
	const interruptedAtCommit = interruption();
	if (interruptedAtCommit) return { result: interruptedAtCommit, baseState };
	const live = deps.getSnapshot();
	const liveState = live.state;
	if (!sameFoldRevision(liveState, baseState)) return stale("autobio state changed while folding");
	const leafEntryId = live.leafEntryId;
	if (leafEntryId === null) return stale("live branch is empty");
	const lastCoveredEntryId = segments.at(-1)!.endEntryId;
	for (let i = 0; i < base.records.length; i++) {
		const entryId = base.records[i]!.entryId;
		if (live.records[i]?.entryId !== entryId) return stale("covered history changed while folding");
		if (entryId === lastCoveredEntryId) break;
	}
	const createdAt = now();
	const note = deps.note?.trim();
	const tokensBefore = plan.totalMessageTokens;
	const tokensAfter = tokensBefore - foldedRawTokens - baseMiddleTokens + segments.reduce((sum, segment) => sum + segmentCost(segment), 0);
	const state: AutobioStateV1 = {
		...liveState,
		headEndEntryId: plan.headEndEntryId,
		segments,
		nextSeq,
		commitLeafEntryId: leafEntryId,
		prefixGeneration: liveState.prefixGeneration + 1,
		...(note ? { lastRolloverNote: { text: note, createdAt, afterEntryId: leafEntryId } } : {}),
		stats: {
			foldCount: liveState.stats.foldCount + l1Passes,
			halvingCount: liveState.stats.halvingCount + halvingSteps,
			lastFoldAt: createdAt,
			lastFoldTokensBefore: tokensBefore,
			lastFoldTokensAfter: tokensAfter,
		},
	};
	if (!isValidAutobioState(state, live.entryIndexById, live.turns)) {
		return stale("live branch no longer contains the folded span on turn boundaries, in order");
	}

	const baseSegments = new Set(plan.existingSegments);
	let reason = `folded ${foldedTurns} turn(s) into ${l1Passes} L1 segment(s)`;
	if (halvingSteps > 0) reason += `, ${halvingSteps} halving merge(s)`;
	if (failure) reason += `; stopped at an unfoldable unit: ${failure.reason}`;
	return {
		result: {
			status: "folded",
			reason,
			state,
			addedSegments: segments.filter(segment => !baseSegments.has(segment)),
			halvingSteps,
			tokensBefore,
			tokensAfter,
		},
		baseState,
	};
}

/**
 * Two-stage fold (one-shot L1 + stepwise halving) authored by the exact active model, admitted by exact token
 * count and CAS-validated. Never appends entries: on `folded`, `result.state` is the next state for the caller
 * to persist. The cycle is atomic: `error`, `blocked`, `aborted` and `stale` leave no state, however many
 * passes succeeded first. `unfit` on a later unit keeps the passes before it and says so in `reason`.
 */
export async function runTransactionalFold(deps: FoldContextDeps): Promise<FoldResult> {
	return (await executeFold(deps)).result;
}

interface StagedFold {
	owner: AbortController;
	kind: "background" | "immediate";
	result: FoldResult & { state: AutobioStateV1 };
	sessionGeneration: number;
	model: Model | undefined;
	baseState: AutobioStateV1;
}

export interface LiveFoldView {
	sessionGeneration: number;
	snapshot: ActiveBranchSnapshot;
	/** When given, must be the model object that authored the staged fold. */
	model?: Model;
}

/** Serializes folds for one session: at most one in flight, at most one finished fold staged for publication. */
export class SingleFlightFoldController {
	#abort: AbortController | undefined;
	#inFlightKind: "background" | "immediate" | undefined;
	#current: Promise<void> = Promise.resolve();
	#staged: StagedFold | undefined;

	get inFlight(): boolean {
		return this.#abort !== undefined;
	}

	get inFlightKind(): "background" | "immediate" | undefined {
		return this.#inFlightKind;
	}

	get hasStaged(): boolean {
		return this.#staged !== undefined;
	}

	get stagedKind(): "background" | "immediate" | undefined {
		return this.#staged?.kind;
	}

	/** Read-only summary of a completed fold waiting to publish at the next turn boundary. */
	get stagedSummary(): StagedFoldSummary | undefined {
		const staged = this.#staged;
		if (!staged) return undefined;
		const added = staged.result.addedSegments ?? [];
		return {
			kind: staged.kind,
			addedSegmentCount: added.length,
			netSegmentDelta: staged.result.state.segments.length - staged.baseState.segments.length,
			halvingSteps: staged.result.halvingSteps ?? 0,
			segmentIds: added.map(segment => segment.id),
			tokensBefore: staged.result.tokensBefore,
			tokensAfter: staged.result.tokensAfter,
		};
	}

	/**
	 * Run a fold and return its result (tool / command path). `blocked` when another fold is in flight.
	 * With `stage`, a `folded` result is also staged so the next request boundary publishes it.
	 */
	runImmediate(deps: FoldContextDeps, options?: { stage?: boolean }): Promise<FoldResult> {
		if (this.#abort) return Promise.resolve({ status: "blocked", reason: "another fold is already in flight" });
		const abort = new AbortController();
		const run = this.#run(deps, options?.stage === true, "immediate", abort);
		this.#current = run.then(() => {});
		return run;
	}

	/**
	 * Start a detached fold. Returns false when one is already in flight. A `folded` result is staged before
	 * `onSettled` runs; if `onSettled` throws, only the result staged by this run is dropped.
	 */
	startBackground(deps: FoldContextDeps, onSettled?: (result: FoldResult) => void | Promise<void>): boolean {
		if (this.#abort) return false;
		const abort = new AbortController();
		this.#current = this.#run(deps, true, "background", abort)
			.then(onSettled)
			.catch(() => {
				if (this.#staged?.owner === abort) this.#staged = undefined;
			});
		return true;
	}

	/**
	 * Abort a detached background fold so an explicit caller-initiated fold can supersede it without
	 * touching any staged state or an immediate fold.
	 */
	cancelBackground(): boolean {
		if (!this.#abort || this.#inFlightKind !== "background") return false;
		const abort = this.#abort;
		this.#abort = undefined;
		this.#inFlightKind = undefined;
		abort.abort();
		return true;
	}

	/**
	 * Drop an already-staged background fold so an explicit caller-initiated fold with overrides
	 * can replace it. Never touches an immediate staged fold.
	 */
	dropStagedBackground(): boolean {
		if (this.#staged?.kind !== "background") return false;
		this.#staged = undefined;
		return true;
	}

	/**
	 * Wait until the currently running background fold settles, is cancelled/invalidated, or `signal`
	 * aborts. Racing against the background run's own `AbortSignal` ensures `invalidate()` wakes
	 * waiters immediately even if a provider ignores abort.
	 */
	async waitForBackground(signal?: AbortSignal): Promise<void> {
		if (!this.#abort || this.#inFlightKind !== "background" || signal?.aborted) return;
		const bgSignal = this.#abort.signal;
		const bgDone = this.#current;
		const stop = Promise.withResolvers<void>();
		const onStop = (): void => stop.resolve();
		if (bgSignal.aborted) return;
		bgSignal.addEventListener("abort", onStop, { once: true });
		signal?.addEventListener("abort", onStop, { once: true });
		try {
			await Promise.race([bgDone, stop.promise]);
		} finally {
			bgSignal.removeEventListener("abort", onStop);
			signal?.removeEventListener("abort", onStop);
		}
	}

	/**
	 * Take the staged fold at a request boundary. The staged slot is cleared either way; the result is returned
	 * only if the live state is still the exact revision the fold was computed against and its other CAS
	 * invariants hold. The returned state is re-stamped for this boundary — `commitLeafEntryId` becomes the live
	 * leaf (replies to requests that were in flight when the fold finished are pre-fold) and the system-prompt
	 * prefix fields follow the live state — so persist the returned state, and only that one.
	 */
	takeStagedIfValid(live: LiveFoldView): (FoldResult & { state: AutobioStateV1 }) | undefined {
		const staged = this.#staged;
		if (!staged) return undefined;
		this.#staged = undefined;
		if (live.sessionGeneration !== staged.sessionGeneration) return undefined;
		if (live.model !== undefined && live.model !== staged.model) return undefined;
		const state = staged.result.state;
		const liveState = live.snapshot.state;
		if (!sameFoldRevision(liveState, staged.baseState)) return undefined;
		if (!isValidAutobioState(state, live.snapshot.entryIndexById, live.snapshot.turns)) return undefined;
		return {
			...staged.result,
			state: {
				...state,
				commitLeafEntryId: live.snapshot.leafEntryId ?? state.commitLeafEntryId,
				prefixCommitLeafEntryId: liveState.prefixCommitLeafEntryId,
				lastSystemPromptDigest: liveState.lastSystemPromptDigest,
				lastHeadTokens: liveState.lastHeadTokens,
				lastHeadModelKey: liveState.lastHeadModelKey,
				prefixGeneration: Math.max(state.prefixGeneration, liveState.prefixGeneration + 1),
			},
		};
	}

	/** Abort any in-flight fold and drop any staged result (session switch, branch, clear, model change, disable, secrets on). */
	invalidate(): void {
		this.#abort?.abort();
		this.#abort = undefined;
		this.#inFlightKind = undefined;
		this.#staged = undefined;
	}

	/** Resolves once the most recently started fold (and its `onSettled`) has settled. */
	whenIdle(): Promise<void> {
		return this.#current;
	}

	async #run(deps: FoldContextDeps, stage: boolean, kind: "background" | "immediate", abort: AbortController): Promise<FoldResult> {
		this.#abort = abort;
		this.#inFlightKind = kind;
		const model = deps.getModel();
		let outcome: FoldOutcome;
		try {
			outcome = await executeFold({
				...deps,
				signal: deps.signal ? AbortSignal.any([deps.signal, abort.signal]) : abort.signal,
			});
		} catch (error) {
			outcome = { result: { status: "error", reason: `fold failed: ${errorMessage(error)}` } };
		} finally {
			if (this.#abort === abort) {
				this.#abort = undefined;
				this.#inFlightKind = undefined;
			}
		}
		const { result, baseState } = outcome;
		if (result.status !== "folded" || !result.state || !baseState) return result;
		if (abort.signal.aborted) return { status: "aborted", reason: "fold aborted" };
		if (stage) {
			this.#staged = {
				owner: abort,
				kind,
				result: { ...result, state: result.state },
				sessionGeneration: deps.sessionGeneration,
				model,
				baseState,
			};
		}
		return result;
	}
}
