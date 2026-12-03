import { Tokenizer } from "@oh-my-pi/pi-agent-core";
import type { Api, Model } from "@oh-my-pi/pi-ai";
import { CONFIG_ENTRY_TYPE, STATE_ENTRY_TYPE } from "./env.ts";
import type {
	ActiveBranchSnapshot,
	AutobioSessionConfigEntry,
	AutobioStateV1,
	BranchMessageRecord,
	EffectiveBudgets,
	FoldSegment,
	PartitionPlan,
	TurnUnit,
} from "./types.ts";

/** The package's one object guard: narrows to a record whose fields stay `unknown`. */
export function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The fields of a host `SessionEntry` every entry type carries; the rest is read per type. */
export interface BranchEntryLike {
	type: string;
	id: string;
	timestamp: string;
}

const CHARS_PER_TOKEN = 4;
/** Flat allowance for an image block, whose base64 length says nothing about its token cost. */
const IMAGE_TOKENS = 1_200;
/** Role and framing cost a provider adds around each message. */
const MESSAGE_OVERHEAD_TOKENS = 4;

/** Custom messages the host persists but never sends to the model (`buildSessionContext`). */
const HOST_HIDDEN_CUSTOM_TYPES: Record<string, true> = {
	"prewalk-plan": true,
	"vibe-mode-context": true,
	"plan-mode-context": true,
};
const REWIND_REPORT_CUSTOM_TYPE = "rewind-report";
const OPENAI_REMOTE_COMPACTION_PRESERVE_KEY = "openaiRemoteCompaction";

/** Display-grade estimate (UTF-16 length / 4). Dense text can cost several times this; never gate on it. */
export function estimateTokensFromText(text: string): number {
	return Math.ceil(text.length / CHARS_PER_TOKEN);
}

/** One host tokenizer per catalog tokenizer family; text counts depend on nothing else of the model. */
const tokenizers = new Map<string, Tokenizer>();

/**
 * Token count of `text` under `model`'s own tokenizer, as the host counts it (o200k when the model
 * names none). Use this wherever a count admits or refuses something. Exact for every family but
 * Gemini 4, where the host itself only has a calibrated estimate.
 */
export function countTokensExact(text: string, model?: Model<Api>): number {
	const family = model?.tokenizer ?? "";
	let tokenizer = tokenizers.get(family);
	if (!tokenizer) {
		tokenizer = new Tokenizer(model);
		tokenizers.set(family, tokenizer);
	}
	return tokenizer.countTokens(text, "strict");
}

export function estimateTokensFromUnknown(value: unknown): number {
	if (value === undefined || value === null) return 0;
	if (typeof value === "string") return estimateTokensFromText(value);
	try {
		return estimateTokensFromText(JSON.stringify(value) ?? "");
	} catch {
		return 0;
	}
}

function jsonLength(value: unknown): number {
	try {
		return JSON.stringify(value)?.length ?? 0;
	} catch {
		return 0;
	}
}

/** Characters the provider is billed for in one content value, with images converted at a flat rate. */
function contentChars(content: unknown): number {
	if (typeof content === "string") return content.length;
	if (!Array.isArray(content)) return 0;
	let chars = 0;
	for (const block of content) {
		if (!isRecord(block)) continue;
		switch (block.type) {
			case "text":
				if (typeof block.text === "string") chars += block.text.length;
				break;
			case "thinking":
				if (typeof block.thinking === "string") chars += block.thinking.length;
				break;
			case "redactedThinking":
				if (typeof block.data === "string") chars += block.data.length;
				break;
			case "toolCall":
				chars += (typeof block.name === "string" ? block.name.length : 0) + jsonLength(block.arguments);
				break;
			case "image":
				chars += IMAGE_TOKENS * CHARS_PER_TOKEN;
				break;
			default:
				chars += jsonLength(block);
		}
	}
	return chars;
}

/** Token estimate of one agent message as it reaches the model (opaque signatures and metadata excluded). */
export function estimateMessageTokens(message: unknown): number {
	if (!isRecord(message)) return estimateTokensFromUnknown(message);
	let chars: number;
	if (message.role === "branchSummary" || message.role === "compactionSummary") {
		chars = typeof message.summary === "string" ? message.summary.length : 0;
	} else if (typeof message.content === "string" || Array.isArray(message.content)) {
		chars = contentChars(message.content);
	} else {
		chars = jsonLength(message);
	}
	return Math.ceil(chars / CHARS_PER_TOKEN) + MESSAGE_OVERHEAD_TOKENS;
}

/** Searchable text of one message: prose, tool calls as `[tool_call name] {args}`, tool results; no thinking. */
function extractPlainText(message: Record<string, unknown>): string {
	if (message.role === "branchSummary" || message.role === "compactionSummary") {
		return typeof message.summary === "string" ? message.summary : "";
	}
	const content = message.content;
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return JSON.stringify(message) ?? "";
	const parts: string[] = [];
	for (const block of content) {
		if (!isRecord(block)) continue;
		if (block.type === "text" && typeof block.text === "string") {
			parts.push(block.text);
		} else if (block.type === "toolCall") {
			parts.push(`[tool_call ${String(block.name)}] ${JSON.stringify(block.arguments ?? {})}`);
		} else if (block.type === "image") {
			parts.push("[image]");
		}
	}
	return parts.join("\n");
}

function toolCallNames(message: Record<string, unknown>): string[] {
	if (message.role !== "assistant" || !Array.isArray(message.content)) return [];
	const names: string[] = [];
	for (const block of message.content) {
		if (isRecord(block) && block.type === "toolCall" && typeof block.name === "string" && !names.includes(block.name)) {
			names.push(block.name);
		}
	}
	return names;
}

/** An errored or aborted assistant turn that produced nothing the model would see again. */
export function isEmptyFailedAssistant(message: Record<string, unknown>): boolean {
	if (message.stopReason !== "error" && message.stopReason !== "aborted") return false;
	if (!Array.isArray(message.content)) return true;
	return !message.content.some(block => {
		if (!isRecord(block)) return false;
		switch (block.type) {
			case "text":
				return typeof block.text === "string" && block.text.trim().length > 0;
			case "thinking":
				return (
					(typeof block.thinking === "string" && block.thinking.trim().length > 0) ||
					(typeof block.thinkingSignature === "string" && block.thinkingSignature.trim().length > 0)
				);
			case "redactedThinking":
				return typeof block.data === "string" && block.data.trim().length > 0;
			case "fallback":
				return false;
			default:
				return true;
		}
	});
}

function entryTime(entry: BranchEntryLike): number {
	const time = Date.parse(entry.timestamp);
	return Number.isFinite(time) ? time : 0;
}

/** The model-visible message an entry replays as, shaped like the host rebuilds it; undefined when it replays as none. */
function entryMessage(
	entry: BranchEntryLike,
	next: BranchEntryLike | undefined,
): Pick<BranchMessageRecord, "entryType" | "role" | "customType" | "message" | "timestamp"> | undefined {
	const fields = entry as unknown as Record<string, unknown>;
	if (entry.type === "message") {
		const message = fields.message;
		if (!isRecord(message) || typeof message.role !== "string" || message.excludeFromContext === true) return undefined;
		if (message.role === "assistant" && (message.retryRecovery || isEmptyFailedAssistant(message))) return undefined;
		return {
			entryType: "message",
			role: message.role,
			customType: typeof message.customType === "string" ? message.customType : undefined,
			message,
			timestamp: typeof message.timestamp === "number" ? message.timestamp : entryTime(entry),
		};
	}
	if (entry.type === "custom_message") {
		const customType = typeof fields.customType === "string" ? fields.customType : "";
		if (fields.excludeFromContext === true || Object.hasOwn(HOST_HIDDEN_CUSTOM_TYPES, customType)) return undefined;
		if (typeof fields.content !== "string" && !Array.isArray(fields.content)) return undefined;
		const timestamp = entryTime(entry);
		return {
			entryType: "custom_message",
			role: "custom",
			customType,
			message: { role: "custom", customType, content: fields.content, display: fields.display, timestamp },
			timestamp,
		};
	}
	if (entry.type === "branch_summary") {
		if (typeof fields.summary !== "string" || fields.summary.length === 0) return undefined;
		// A rewind persists its report twice; the model sees only the rewind-report message that follows.
		const nextFields = next as unknown as Record<string, unknown> | undefined;
		if (nextFields?.type === "custom_message" && nextFields.customType === REWIND_REPORT_CUSTOM_TYPE) return undefined;
		const timestamp = entryTime(entry);
		return {
			entryType: "branch_summary",
			role: "branchSummary",
			message: { role: "branchSummary", summary: fields.summary, fromId: fields.fromId, timestamp },
			timestamp,
		};
	}
	return undefined;
}

export function createEmptyAutobioState(): AutobioStateV1 {
	return {
		version: 1,
		headEndEntryId: null,
		segments: [],
		nextSeq: 1,
		commitLeafEntryId: null,
		prefixCommitLeafEntryId: null,
		lastSystemPromptDigest: null,
		prefixGeneration: 0,
		stats: { foldCount: 0, halvingCount: 0, lastFoldAt: 0, lastFoldTokensBefore: 0, lastFoldTokensAfter: 0 },
	};
}

const SEGMENT_STRING_FIELDS = ["id", "startEntryId", "endEntryId", "authoredByModel", "summary"] as const;
const SEGMENT_NUMBER_FIELDS = [
	"level",
	"startTurn",
	"endTurn",
	"startTimestamp",
	"endTimestamp",
	"rawTokens",
	"summaryTokens",
	"createdAt",
] as const;
const STATS_FIELDS = ["foldCount", "halvingCount", "lastFoldAt", "lastFoldTokensBefore", "lastFoldTokensAfter"] as const;

function isFiniteNumber(value: unknown): value is number {
	return typeof value === "number" && Number.isFinite(value);
}

function isStringList(value: unknown): value is string[] {
	return Array.isArray(value) && value.every(item => typeof item === "string");
}

function isWellFormedSegment(segment: unknown): segment is FoldSegment {
	return (
		isRecord(segment) &&
		SEGMENT_STRING_FIELDS.every(field => typeof segment[field] === "string") &&
		SEGMENT_NUMBER_FIELDS.every(field => isFiniteNumber(segment[field])) &&
		isStringList(segment.toolsUsed) &&
		(segment.servedModel === undefined || typeof segment.servedModel === "string") &&
		(segment.childIds === undefined || isStringList(segment.childIds))
	);
}

/**
 * Whether `state` is a complete v1 snapshot (every field a consumer reads has its declared type)
 * whose locked Head end and segment boundaries sit on the active branch in strictly increasing
 * order. A rewind past any of them invalidates it. With `turns`, a boundary that would cut a turn
 * unit in two (and so could part a tool call from its result) invalidates it as well.
 */
export function isValidAutobioState(
	state: unknown,
	entryIndexById: ReadonlyMap<string, number>,
	turns?: readonly TurnUnit[],
): state is AutobioStateV1 {
	if (!isRecord(state) || state.version !== 1) return false;
	if (!isFiniteNumber(state.nextSeq) || !isFiniteNumber(state.prefixGeneration)) return false;
	const stats = state.stats;
	if (!isRecord(stats) || !STATS_FIELDS.every(field => isFiniteNumber(stats[field]))) return false;
	for (const field of ["headEndEntryId", "commitLeafEntryId"]) {
		if (state[field] !== null && typeof state[field] !== "string") return false;
	}
	for (const field of ["prefixCommitLeafEntryId", "lastSystemPromptDigest"]) {
		if (state[field] !== undefined && state[field] !== null && typeof state[field] !== "string") return false;
	}
	const note = state.lastRolloverNote;
	if (note !== undefined) {
		if (!isRecord(note) || typeof note.text !== "string" || typeof note.afterEntryId !== "string") return false;
		if (!isFiniteNumber(note.createdAt)) return false;
	}
	if (!Array.isArray(state.segments) || !state.segments.every(isWellFormedSegment)) return false;

	// Boundaries are visited in branch order, so one forward pass over the turns suffices.
	let turnCursor = 0;
	const splitsTurn = (index: number, opensSpan: boolean): boolean => {
		if (!turns) return false;
		while (turnCursor < turns.length && (entryIndexById.get(turns[turnCursor]!.endEntryId) ?? -1) < index) {
			turnCursor++;
		}
		const turn = turns[turnCursor];
		if (!turn) return false;
		const first = entryIndexById.get(turn.startEntryId) ?? -1;
		const last = entryIndexById.get(turn.endEntryId) ?? -1;
		return opensSpan ? first < index : first <= index && index < last;
	};

	let previous = -1;
	if (typeof state.headEndEntryId === "string") {
		const headEnd = entryIndexById.get(state.headEndEntryId);
		if (headEnd === undefined || splitsTurn(headEnd, false)) return false;
		previous = headEnd;
	}
	for (const segment of state.segments) {
		const start = entryIndexById.get(segment.startEntryId);
		const end = entryIndexById.get(segment.endEntryId);
		if (start === undefined || end === undefined || start <= previous || end < start) return false;
		if (splitsTurn(start, true) || splitsTurn(end, false)) return false;
		previous = end;
	}
	return true;
}

function isValidSessionConfigEntry(data: unknown): data is AutobioSessionConfigEntry {
	if (!isRecord(data) || data.version !== 1) return false;
	if (data.enabled !== undefined && typeof data.enabled !== "boolean") return false;
	if (data.overrides !== undefined && !isRecord(data.overrides)) return false;
	const profile = data.agentProfile;
	if (profile !== undefined && profile !== null) {
		if (!isRecord(profile) || typeof profile.name !== "string" || typeof profile.path !== "string") return false;
	}
	return true;
}

/** Index where the model-visible region of `branch` begins, mirroring the host's `/clear` and compaction rules. */
function findActiveStart(
	branch: readonly BranchEntryLike[],
): Pick<ActiveBranchSnapshot, "activeStartIndex" | "boundaryReason" | "boundaryEntryId"> & { resetIndex: number } {
	let resetIndex = -1;
	let compactionIndex = -1;
	for (let i = 0; i < branch.length; i++) {
		const type = branch[i]!.type;
		if (type === "reset_boundary") resetIndex = i;
		else if (type === "compaction") compactionIndex = i;
	}
	// The later of the two wins: a `/clear` after a compaction elides the compaction and its kept tail too.
	if (resetIndex > compactionIndex) {
		return {
			activeStartIndex: resetIndex + 1,
			boundaryReason: "reset_boundary",
			boundaryEntryId: branch[resetIndex]!.id,
			resetIndex,
		};
	}
	if (compactionIndex < 0) return { activeStartIndex: 0, resetIndex };
	const compaction = branch[compactionIndex] as unknown as Record<string, unknown> & BranchEntryLike;
	let activeStartIndex = compactionIndex + 1;
	// A remote compaction replays provider items in place of the kept turns, so those never reach the context.
	const replacesKeptTurns =
		isRecord(compaction.preserveData) && isRecord(compaction.preserveData[OPENAI_REMOTE_COMPACTION_PRESERVE_KEY]);
	if (!replacesKeptTurns && typeof compaction.firstKeptEntryId === "string" && compaction.firstKeptEntryId) {
		for (let i = resetIndex + 1; i < compactionIndex; i++) {
			if (branch[i]!.id === compaction.firstKeptEntryId) {
				activeStartIndex = i;
				break;
			}
		}
	}
	return { activeStartIndex, boundaryReason: "native_compaction", boundaryEntryId: compaction.id, resetIndex };
}

/**
 * Groups records into atomic turn units: prompt-side records (user, custom, summaries) followed by
 * the assistant and tool-result records answering them. A unit closes only once it holds a reply and
 * every tool call in it has its result, so a `toolCall`/`toolResult` pair never straddles a boundary.
 * A call whose result is not on the branch at all (rewound away, aborted) holds nothing open.
 */
function groupTurnUnits(records: readonly BranchMessageRecord[]): TurnUnit[] {
	const turns: TurnUnit[] = [];
	let current: BranchMessageRecord[] = [];
	let hasReply = false;
	const pendingToolCalls = new Set<string>();
	const answeredToolCalls = new Set<string>();
	for (const { role, message } of records) {
		if (role === "toolResult" && isRecord(message) && typeof message.toolCallId === "string") {
			answeredToolCalls.add(message.toolCallId);
		}
	}

	const flush = () => {
		if (current.length === 0) return;
		const first = current[0]!;
		const last = current[current.length - 1]!;
		const toolsUsed: string[] = [];
		let estimatedTokens = 0;
		for (const record of current) {
			estimatedTokens += record.estimatedTokens;
			for (const tool of record.toolsUsed) if (!toolsUsed.includes(tool)) toolsUsed.push(tool);
		}
		turns.push({
			turn: turns.length + 1,
			entryIds: current.map(record => record.entryId),
			startEntryId: first.entryId,
			endEntryId: last.entryId,
			startTimestamp: first.timestamp,
			endTimestamp: last.timestamp,
			estimatedTokens,
			toolsUsed,
			entries: current,
		});
		current = [];
		hasReply = false;
		pendingToolCalls.clear();
	};

	for (const record of records) {
		const message = record.message as Record<string, unknown>;
		if (record.role === "assistant") {
			hasReply = true;
			if (Array.isArray(message.content)) {
				for (const block of message.content) {
					if (isRecord(block) && block.type === "toolCall" && typeof block.id === "string") {
						if (answeredToolCalls.has(block.id)) pendingToolCalls.add(block.id);
					}
				}
			}
		} else if (record.role === "toolResult") {
			hasReply = true;
			if (typeof message.toolCallId === "string") pendingToolCalls.delete(message.toolCallId);
		} else if (hasReply && pendingToolCalls.size === 0) {
			flush();
		}
		current.push(record);
	}
	flush();
	return turns;
}

/**
 * Projects the raw branch (root to leaf) onto the region the model can see: fenced after the newest
 * `/clear` or at the retained region of a later native compaction, without entries the host never
 * sends, grouped into turn units, with the newest autobio state and session config still valid there.
 */
export function buildActiveBranchSnapshot(branch: readonly BranchEntryLike[]): ActiveBranchSnapshot {
	const { activeStartIndex, boundaryReason, boundaryEntryId, resetIndex } = findActiveStart(branch);
	const entryIndexById = new Map<string, number>();
	const records: BranchMessageRecord[] = [];
	for (let i = activeStartIndex; i < branch.length; i++) {
		const entry = branch[i]!;
		entryIndexById.set(entry.id, i);
		const replay = entryMessage(entry, branch[i + 1]);
		if (!replay) continue;
		const message = replay.message as Record<string, unknown>;
		records.push({
			entryId: entry.id,
			branchIndex: i,
			...replay,
			estimatedTokens: estimateMessageTokens(message),
			toolsUsed: toolCallNames(message),
			plainText: extractPlainText(message),
		});
	}

	const turns = groupTurnUnits(records);
	const turnByEntryId = new Map<string, number>();
	for (const turn of turns) {
		for (const entryId of turn.entryIds) turnByEntryId.set(entryId, turn.turn);
	}

	let state: AutobioStateV1 | undefined;
	let sessionConfigEntry: AutobioSessionConfigEntry | undefined;
	// Session config survives a native compaction but not a `/clear`; state must lie inside the active region.
	for (let i = branch.length - 1; i > resetIndex && !(state && sessionConfigEntry); i--) {
		const entry = branch[i] as unknown as Record<string, unknown>;
		if (entry.type !== "custom") continue;
		if (!state && i >= activeStartIndex && entry.customType === STATE_ENTRY_TYPE) {
			if (isValidAutobioState(entry.data, entryIndexById, turns)) state = entry.data;
		} else if (!sessionConfigEntry && entry.customType === CONFIG_ENTRY_TYPE) {
			if (isValidSessionConfigEntry(entry.data)) sessionConfigEntry = entry.data;
		}
	}

	return {
		activeStartIndex,
		boundaryReason,
		boundaryEntryId,
		entryIndexById,
		leafEntryId: branch.length > 0 ? branch[branch.length - 1]!.id : null,
		records,
		turns,
		turnByEntryId,
		state: state ?? createEmptyAutobioState(),
		sessionConfigEntry,
	};
}

/**
 * Splits the active turns into locked Head, folded Middle, unfolded Middle and verbatim Tail.
 * The Tail is the newest suffix fitting its target (always at least the newest turn). The Head is
 * whatever `state` already locked; before the first fold it is the longest prefix fitting
 * `headConvTargetTokens` that stops short of the Tail, and null when that target is 0.
 */
export function partitionBranchForFold(
	snapshot: ActiveBranchSnapshot,
	budgets: EffectiveBudgets,
	state: AutobioStateV1 = snapshot.state,
): PartitionPlan {
	const { turns, entryIndexById } = snapshot;
	const indexOf = (entryId: string) => entryIndexById.get(entryId) ?? -1;
	const lastSegment = state.segments[state.segments.length - 1];
	const foldedEndIndex = lastSegment ? indexOf(lastSegment.endEntryId) : -1;
	const lockedHeadEndIndex = state.headEndEntryId === null ? -1 : indexOf(state.headEndEntryId);
	const coveredEndIndex = Math.max(foldedEndIndex, lockedHeadEndIndex);

	// First turn not yet covered by the locked Head or a segment.
	let firstFree = 0;
	while (firstFree < turns.length && indexOf(turns[firstFree]!.endEntryId) <= coveredEndIndex) firstFree++;

	let tailStart = turns.length;
	let tailTokens = 0;
	while (tailStart > firstFree) {
		const candidate = turns[tailStart - 1]!;
		if (tailStart < turns.length && tailTokens + candidate.estimatedTokens > budgets.tailTargetTokens) break;
		tailTokens += candidate.estimatedTokens;
		tailStart--;
	}

	let headEndEntryId = state.headEndEntryId;
	let headCount = 0;
	if (headEndEntryId !== null) {
		while (headCount < turns.length && indexOf(turns[headCount]!.endEntryId) <= lockedHeadEndIndex) headCount++;
	} else if (state.segments.length === 0 && budgets.headConvTargetTokens > 0) {
		let tokens = 0;
		while (headCount < tailStart && tokens + turns[headCount]!.estimatedTokens <= budgets.headConvTargetTokens) {
			tokens += turns[headCount]!.estimatedTokens;
			headCount++;
		}
		if (headCount > 0) headEndEntryId = turns[headCount - 1]!.endEntryId;
	}

	const headTurns = turns.slice(0, headCount);
	const unfoldedMiddleTurns = turns.slice(Math.max(firstFree, headCount), tailStart);
	const tailTurns = turns.slice(tailStart);
	const sumTokens = (units: readonly TurnUnit[]) => units.reduce((sum, unit) => sum + unit.estimatedTokens, 0);
	const headTokens = sumTokens(headTurns);
	const middleSegmentTokens = state.segments.reduce((sum, segment) => sum + segment.summaryTokens, 0);
	const unfoldedMiddleTokens = sumTokens(unfoldedMiddleTurns);
	return {
		headTurns,
		headEndEntryId,
		existingSegments: state.segments,
		unfoldedMiddleTurns,
		tailTurns,
		headTokens,
		middleSegmentTokens,
		unfoldedMiddleTokens,
		tailTokens,
		totalMessageTokens: headTokens + middleSegmentTokens + unfoldedMiddleTokens + tailTokens,
	};
}

/** The segment whose folded span contains `entryId`, if any. */
export function findSegmentForEntry(
	segments: readonly FoldSegment[],
	entryId: string,
	entryIndexById: ReadonlyMap<string, number>,
): FoldSegment | undefined {
	const index = entryIndexById.get(entryId);
	if (index === undefined) return undefined;
	return segments.find(segment => {
		const start = entryIndexById.get(segment.startEntryId);
		const end = entryIndexById.get(segment.endEntryId);
		return start !== undefined && end !== undefined && start <= index && index <= end;
	});
}
