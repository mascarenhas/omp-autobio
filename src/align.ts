import type { AgentMessage } from "@oh-my-pi/pi-agent-core";
import type { Model, UserMessage } from "@oh-my-pi/pi-ai";
import { getContextHistoryIndex, markPerCallContextMessage } from "@oh-my-pi/pi-ai/utils/block-symbols";
import {
	carriesReasoningFloor,
	dropEncryptedResponsesReasoning,
	estimateMemorySegmentTokens,
	findOpenLoopAssistantIndices,
	INTERRUPTED_THINKING_CUSTOM_TYPE,
	isEmptyFailedAssistant,
	isRecord,
	isUnfilteredRetrievalToolResult,
	isValidAutobioState,
	omitsQuotedThinking,
	projectToolResultMessage,
	renderMemorySegmentText,
	scrubPreChangeAssistant,
	stripLeadingThinkTags,
	stripSnapcompactThinking,
} from "./branch.ts";
import type { ActiveBranchSnapshot, AutobioStateV1, BranchMessageRecord, FoldSegment } from "./types.ts";

export { estimateMemorySegmentTokens, renderMemorySegmentText };
export interface CompileContextOptions {
	/** `event.messages` of the `context` hook; never mutated. */
	messages: AgentMessage[];
	/** Snapshot of the live branch the request was built from. */
	snapshot: ActiveBranchSnapshot;
	/** The published fold state; defaults to the newest state persisted on the branch. */
	state?: AutobioStateV1;
	/** Active model, for prefix-bound thinking detection. */
	model?: Model;
	/** Active declared tool names for exact `transformMessages` tool-call sanitization parity. */
	declaredToolNames?: ReadonlySet<string>;
}

export interface CompileContextResult {
	/** The compiled view, or undefined when the request must go out as it is. */
	messages?: AgentMessage[];
	changed: boolean;
	replacedSegmentIds: string[];
	scrubbedAssistants: number;
	/** Why a view that should have been compiled was not (the request is left untouched). */
	failOpenReason?: string;
}

/**
 * JSON-level structural equality: compares arrays, primitives, and enumerable string-keyed properties
 * (treating omitted keys and explicit `undefined` identically, matching JSONL serialization).
 * Intentionally ignores Symbol-keyed runtime metadata attached by the host (such as
 * `ExtensionRunner.emitContext`'s `kContextHistoryIndex` or streaming block symbols), which causes
 * `Bun.deepEquals` to reject live copies of persisted `fileMention`/`bashExecution` records.
 */
function sameJsonValue(a: unknown, b: unknown): boolean {
	if (a === b) return true;
	if (typeof a === "number" && typeof b === "number") return Number.isNaN(a) && Number.isNaN(b);
	if (a === null || b === null || typeof a !== "object" || typeof b !== "object") return false;
	if (a instanceof Date || b instanceof Date) {
		return a instanceof Date && b instanceof Date && a.getTime() === b.getTime();
	}
	if (ArrayBuffer.isView(a) || ArrayBuffer.isView(b)) return Bun.deepEquals(a, b);
	if (Array.isArray(a) || Array.isArray(b)) {
		if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
		for (let i = 0; i < a.length; i++) {
			if (!sameJsonValue(a[i], b[i])) return false;
		}
		return true;
	}
	const left = a as Record<string, unknown>;
	const right = b as Record<string, unknown>;
	let leftDefined = 0;
	for (const key of Object.keys(left)) {
		const leftValue = left[key];
		if (leftValue === undefined) continue;
		leftDefined++;
		if (!Object.hasOwn(right, key) || !sameJsonValue(leftValue, right[key])) return false;
	}
	let rightDefined = 0;
	for (const key of Object.keys(right)) {
		if (right[key] !== undefined) rightDefined++;
	}
	return leftDefined === rightDefined;
}

/** Same block: text by its text, an image by its bytes, a tool call by what it invokes, anything else structurally. */
function sameBlock(a: unknown, b: unknown): boolean {
	if (!isRecord(a) || !isRecord(b) || a.type !== b.type) return false;
	switch (a.type) {
		case "text":
			return a.text === b.text;
		case "image":
			return a.mimeType === b.mimeType && a.data === b.data;
		case "toolCall":
			return a.id === b.id && a.name === b.name && sameJsonValue(a.arguments, b.arguments);
		default:
			return sameJsonValue(a, b);
	}
}

function sameContent(a: unknown, b: unknown): boolean {
	if (typeof a === "string" && typeof b === "string") return a === b;
	const left = typeof a === "string" ? [{ type: "text", text: a }] : a;
	const right = typeof b === "string" ? [{ type: "text", text: b }] : b;
	if (!Array.isArray(left) || !Array.isArray(right) || left.length !== right.length) return false;
	for (let i = 0; i < left.length; i++) {
		if (!sameBlock(left[i], right[i])) return false;
	}
	return true;
}

function isReasoningBlock(block: unknown): boolean {
	return isRecord(block) && (block.type === "thinking" || block.type === "redactedThinking");
}

/** A tool call the host strips when it rebuilds the context: its result is nowhere on the branch. */
function isDanglingCall(block: unknown, answeredToolCalls: ReadonlySet<string>): boolean {
	return isRecord(block) && block.type === "toolCall" && typeof block.id === "string" && !answeredToolCalls.has(block.id);
}

/**
 * Every non-reasoning block equal and in order. The only differences tolerated are the two the
 * host itself makes when it rebuilds a context: reasoning blocks rewritten or removed, and dangling
 * tool calls removed.
 */
function sameAssistantContent(persisted: unknown, live: unknown, answeredToolCalls: ReadonlySet<string>): boolean {
	if (!Array.isArray(persisted) || !Array.isArray(live)) return false;
	let p = 0;
	for (const block of live as unknown[]) {
		if (isReasoningBlock(block)) continue;
		while (
			p < persisted.length &&
			(isReasoningBlock(persisted[p]) ||
				(isDanglingCall(persisted[p], answeredToolCalls) && !sameBlock(persisted[p], block)))
		) {
			p++;
		}
		if (p >= persisted.length || !sameBlock(persisted[p++], block)) return false;
	}
	for (; p < persisted.length; p++) {
		if (!isReasoningBlock(persisted[p]) && !isDanglingCall(persisted[p], answeredToolCalls)) return false;
	}
	return true;
}

/**
 * Finite `details.interruptedAt` carried on a persisted `interrupted-thinking` `custom_message` record.
 * `omp`'s `#demoteInterruptedThinkingOnUserInterrupt` stamps `timestamp: interruptedAt` on the live
 * `CustomMessage` in `agent.state.messages`, while `sessionManager.appendCustomMessageEntry(...)`
 * omits `timestamp` and persists `entry.timestamp` tens of ms later.
 */
function interruptedThinkingTimestamp(record: BranchMessageRecord): number | undefined {
	if (record.entryType !== "custom_message" || record.customType !== INTERRUPTED_THINKING_CUSTOM_TYPE) {
		return undefined;
	}
	const persisted = record.message as Record<string, unknown>;
	const details = isRecord(persisted.details) ? persisted.details : undefined;
	return typeof details?.interruptedAt === "number" && Number.isFinite(details.interruptedAt)
		? details.interruptedAt
		: undefined;
}

/** Whether `live` is provably the request's copy of the persisted `record`. */
function matchesRecord(
	record: BranchMessageRecord,
	live: Record<string, unknown>,
	answeredToolCalls: ReadonlySet<string>,
): boolean {
	// A message marked model-excluded, by a shake or an earlier handler, is one the host is about to drop: not here.
	if (live.excludeFromContext === true) return false;
	if (live.role !== record.role) return false;
	const recordInterruptedAt = interruptedThinkingTimestamp(record);
	if (live.timestamp !== record.timestamp && (recordInterruptedAt === undefined || live.timestamp !== recordInterruptedAt)) {
		return false;
	}
	const persisted = record.message as Record<string, unknown>;
	switch (record.role) {
		case "assistant":
			return sameAssistantContent(persisted.content, live.content, answeredToolCalls);
		case "toolResult":
			return (
				live.toolCallId === persisted.toolCallId &&
				live.toolName === persisted.toolName &&
				sameContent(persisted.content, live.content)
			);
		case "custom":
		case "hookMessage":
			if (live.customType !== persisted.customType || !sameContent(persisted.content, live.content)) return false;
			if (recordInterruptedAt !== undefined && isRecord(live.details) && live.details.interruptedAt !== undefined) {
				return live.details.interruptedAt === recordInterruptedAt;
			}
			return true;
		case "branchSummary":
			return live.summary === persisted.summary;
		default:
			return typeof persisted.content === "string" || Array.isArray(persisted.content)
				? sameContent(persisted.content, live.content)
				: sameJsonValue(persisted, live);
	}
}

/**
 * A record a rebuilt context (resume, `/tree`) may leave out altogether: a failed or aborted reply with the
 * results of its tool calls, or an assistant turn that is empty once its dangling tool calls and redacted
 * thinking are stripped. Pass a span's missing records in order: `failedToolCalls` collects the calls of its
 * missing failed replies.
 */
function isHostElidedRecord(
	record: BranchMessageRecord,
	answeredToolCalls: ReadonlySet<string>,
	failedToolCalls: Set<string>,
): boolean {
	const message = record.message as Record<string, unknown>;
	if (record.role === "toolResult") return failedToolCalls.has(String(message.toolCallId));
	if (record.role !== "assistant") return false;
	const content = message.content;
	if (!Array.isArray(content)) return false;
	if (message.stopReason === "aborted" || message.stopReason === "error") {
		for (const block of content as unknown[]) {
			if (isRecord(block) && block.type === "toolCall") failedToolCalls.add(String(block.id));
		}
		return true;
	}
	let danglingCalls = 0;
	for (const block of content as unknown[]) {
		if (isDanglingCall(block, answeredToolCalls)) danglingCalls++;
		else if (!isRecord(block) || block.type !== "redactedThinking") return false;
	}
	return danglingCalls > 0;
}

/** A live assistant turn that is on the branch but not a record: failed without output, or superseded by a retry. */
function isHostOmittedAssistant(message: Record<string, unknown>): boolean {
	return message.role === "assistant" && (Boolean(message.retryRecovery) || isEmptyFailedAssistant(message));
}


// Pre-change assistant scrubbing (`scrubPreChangeAssistant`, `carriesReasoningFloor`,
// `dropEncryptedResponsesReasoning`) is shared from `./branch.ts` so local token accounting
// matches `compileContextView` identically.

/**
 * Compiles the per-request view: each folded segment's span of persisted messages becomes one
 * labeled `user` memory block, and assistant turns from before a prefix change lose the reasoning
 * state bound to the old prefix.
 *
 * Request messages are aligned to the branch monotonically and by exact identity (role, timestamp,
 * discriminator, content). Anything not on the branch — other extensions' injections, notes,
 * in-flight turns — keeps its position and object identity.
 *
 * A segment is replaced only when every entry it folded is in the request, unchanged and in order
 * (bar turns the host itself provably left out). If an earlier context handler removed or rewrote any of
 * them, putting the summary in would reintroduce what that handler took out, so the whole request
 * is left untouched and `failOpenReason` says why. The same holds for an unrecognized assistant or
 * tool-result message inside a span.
 *
 * Scrubbing never touches the open tool loop (assistants after the request's last user prompt;
 * none when the request ends with one), locked Head turns after the last system-prompt change, or
 * anything after the generation boundaries in `state`.
 */
export function compileContextView(options: CompileContextOptions): CompileContextResult {
	const { messages, snapshot } = options;
	const state = options.state ?? snapshot.state;
	const { records, entryIndexById } = snapshot;
	const segments = state.segments;
	const indexOf = (entryId: string | null | undefined) => (entryId ? (entryIndexById.get(entryId) ?? -1) : -1);
	const prefixCommitIndex = indexOf(state.prefixCommitLeafEntryId);
	const foldCommitIndex = segments.length > 0 ? indexOf(state.commitLeafEntryId) : -1;
	const omitThinking = omitsQuotedThinking(options.model);
	const failOpen = (reason: string): CompileContextResult => {
		if (omitThinking) {
			let scrubbedCount = 0;
			const filtered = messages.map(message => {
				if (isRecord(message) && isUnfilteredRetrievalToolResult(message)) {
					scrubbedCount++;
					return projectToolResultMessage(message, true) as unknown as AgentMessage;
				}
				return message;
			});
			if (scrubbedCount > 0) {
				return { messages: filtered, changed: true, replacedSegmentIds: [], scrubbedAssistants: 0, failOpenReason: reason };
			}
		}
		return { changed: false, replacedSegmentIds: [], scrubbedAssistants: 0, failOpenReason: reason };
	};
	const hasUnfilteredRetrieval =
		omitThinking && messages.some(m => isRecord(m) && isUnfilteredRetrievalToolResult(m));
	const unchanged: CompileContextResult = { changed: false, replacedSegmentIds: [], scrubbedAssistants: 0 };
	if (segments.length === 0 && prefixCommitIndex < 0 && !state.inheritedCompactionSummary && !hasUnfilteredRetrieval) {
		return unchanged;
	}
	if (!isValidAutobioState(state, entryIndexById, snapshot.turns)) {
		return failOpen("fold state does not match the active branch");
	}

	const answeredToolCalls = new Set<string>();
	for (const { role, message } of records) {
		if (role === "toolResult" && isRecord(message) && typeof message.toolCallId === "string") {
			answeredToolCalls.add(message.toolCallId);
		}
	}

	// Monotonic alignment: each record takes the first identical message after the previous match.
	const candidates = new Map<string, number[]>();
	for (let j = 0; j < messages.length; j++) {
		const message: unknown = messages[j];
		if (!isRecord(message)) continue;
		const key = `${String(message.role)}\u0000${String(message.timestamp)}`;
		const list = candidates.get(key);
		if (list) list.push(j);
		else candidates.set(key, [j]);
	}
	/**
	 * Whether the host itself sent nothing for record `r`. It numbers every message before the first
	 * `context` handler runs, so whatever a handler removed, replaced or rewrote still takes up a number
	 * between the record's nearest matched neighbours; only an entry the host never sent leaves none.
	 */
	const isAbsentFromHostRequest = (r: number): boolean => {
		let before = r - 1;
		while (before >= 0 && messageOfRecord[before]! < 0) before--;
		let after = r + 1;
		while (after < records.length && messageOfRecord[after]! < 0) after++;
		if (after >= records.length) return false;
		const previous = before < 0 ? -1 : getContextHistoryIndex(messages[messageOfRecord[before]!]);
		return previous !== undefined && getContextHistoryIndex(messages[messageOfRecord[after]!]) === previous + 1;
	};
	const findNextMatch = (record: BranchMessageRecord, from: number): number => {
		const primary = candidates.get(`${record.role}\u0000${record.timestamp}`);
		const altTimestamp = interruptedThinkingTimestamp(record);
		const alt =
			altTimestamp !== undefined && altTimestamp !== record.timestamp
				? candidates.get(`${record.role}\u0000${altTimestamp}`)
				: undefined;
		if (!primary && !alt) return -1;
		if (!alt) {
			for (const j of primary!) {
				if (j >= from && matchesRecord(record, messages[j] as unknown as Record<string, unknown>, answeredToolCalls)) {
					return j;
				}
			}
			return -1;
		}
		if (!primary) {
			for (const j of alt) {
				if (j >= from && matchesRecord(record, messages[j] as unknown as Record<string, unknown>, answeredToolCalls)) {
					return j;
				}
			}
			return -1;
		}
		// Both lists are strictly ascending and disjoint; merge-scan so monotonic alignment takes the earliest match >= from.
		let pi = 0;
		let ai = 0;
		while (pi < primary.length || ai < alt.length) {
			const pj = pi < primary.length ? primary[pi]! : Number.POSITIVE_INFINITY;
			const aj = ai < alt.length ? alt[ai]! : Number.POSITIVE_INFINITY;
			const j = pj < aj ? (pi++, pj) : (ai++, aj);
			if (j < from) continue;
			if (matchesRecord(record, messages[j] as unknown as Record<string, unknown>, answeredToolCalls)) return j;
		}
		return -1;
	};
	const messageOfRecord = new Int32Array(records.length).fill(-1);
	const recordOfMessage = new Int32Array(messages.length).fill(-1);
	let cursor = 0;
	for (let r = 0; r < records.length; r++) {
		const j = findNextMatch(records[r]!, cursor);
		if (j < 0) continue;
		messageOfRecord[r] = j;
		recordOfMessage[j] = r;
		cursor = j + 1;
	}

	// Per message: the ordered memory blocks emitted right before it (archived or replacing a live span),
	// plus any trailing archived blocks when no matched request message follows their anchor.
	const blocksBefore = new Map<number, FoldSegment[]>();
	const trailingBlocks: FoldSegment[] = [];
	const queueBlock = (idx: number, segment: FoldSegment): void => {
		if (idx >= messages.length) {
			trailingBlocks.push(segment);
			return;
		}
		const list = blocksBefore.get(idx);
		if (list) list.push(segment);
		else blocksBefore.set(idx, [segment]);
	};
	const dropped = new Uint8Array(messages.length);
	const folded = new Uint8Array(records.length);
	let r = 0;
	for (const segment of segments) {
		if (segment.archived) {
			const anchorIndex = indexOf(segment.anchorEntryId);
			if (anchorIndex < 0) {
				return failOpen(`segment ${segment.id}: archive anchor ${segment.anchorEntryId ?? "(missing)"} is not on the active branch`);
			}
			let insertAt = -1;
			for (let k = 0; k < records.length; k++) {
				if (records[k]!.branchIndex > anchorIndex && messageOfRecord[k]! >= 0) {
					insertAt = messageOfRecord[k]!;
					break;
				}
			}
			if (insertAt < 0) {
				let lastPreMsg = -1;
				for (let k = records.length - 1; k >= 0; k--) {
					if (records[k]!.branchIndex < anchorIndex && messageOfRecord[k]! >= 0) {
						lastPreMsg = messageOfRecord[k]!;
						break;
					}
				}
				insertAt = lastPreMsg + 1;
			}
			queueBlock(insertAt, segment);
			continue;
		}
		const startIndex = indexOf(segment.startEntryId);
		const endIndex = indexOf(segment.endEntryId);
		while (r < records.length && records[r]!.branchIndex < startIndex) r++;
		let lo = -1;
		let hi = -1;
		const failedToolCalls = new Set<string>();
		for (; r < records.length && records[r]!.branchIndex <= endIndex; r++) {
			folded[r] = 1;
			const j = messageOfRecord[r]!;
			if (j >= 0) {
				if (lo < 0) lo = j;
				hi = j;
			} else if (
				!records[r]!.suppressed &&
				!(isHostElidedRecord(records[r]!, answeredToolCalls, failedToolCalls) && isAbsentFromHostRequest(r))
			) {
				const { entryId, role } = records[r]!;
				return failOpen(
					`segment ${segment.id}: entry ${entryId} (${role}) is missing from this request or was rewritten upstream`,
				);
			}
		}
		if (lo < 0) return failOpen(`segment ${segment.id}: none of its entries are in this request`);

		// Messages inside the span that are not on the branch stay where they are, unless they are
		// half of a tool exchange: then the span is not what the segment summarized.
		for (let j = lo + 1; j < hi; j++) {
			if (recordOfMessage[j]! >= 0) continue;
			const stranger = messages[j] as unknown as Record<string, unknown>;
			if (isHostOmittedAssistant(stranger)) dropped[j] = 1;
			else if (stranger.role === "assistant" || stranger.role === "toolResult") {
				return failOpen(`segment ${segment.id}: unrecognized ${stranger.role} message inside its span`);
			}
		}
		queueBlock(lo, segment);
	}

	const headEndIndex = indexOf(state.headEndEntryId);
	// The open loop is read off the request, not the branch: the prompt that closes the previous
	// turn reaches the first request before it is persisted, and the exemption must not flip mid-loop.
	const openLoopAssistants = findOpenLoopAssistantIndices(messages, {
		model: options.model,
		isFolded: j => recordOfMessage[j]! >= 0 && folded[recordOfMessage[j]!] === 1,
		declaredToolNames: options.declaredToolNames,
	});

	// What each request message becomes: itself, a scrubbed copy, or nothing.
	const kept: (AgentMessage | undefined)[] = new Array(messages.length);
	let scrubbedAssistants = 0;
	let scrubbedRetrievals = 0;
	for (let j = 0; j < messages.length; j++) {
		const message = messages[j]!;
		const recordIndex = recordOfMessage[j]!;
		if (dropped[j] || (recordIndex >= 0 && folded[recordIndex])) continue;
		if (omitThinking && isRecord(message) && isUnfilteredRetrievalToolResult(message)) {
			kept[j] = projectToolResultMessage(message, true) as unknown as AgentMessage;
			scrubbedRetrievals++;
			continue;
		}
		kept[j] = message;
		if (recordIndex < 0 || message.role !== "assistant") continue;
		const record = records[recordIndex]!;
		const preChange =
			record.branchIndex <= prefixCommitIndex ||
			(record.branchIndex <= foldCommitIndex && record.branchIndex > headEndIndex);
		if (!preChange || openLoopAssistants.has(j)) continue;
		kept[j] = scrubPreChangeAssistant(message, options.model);
		if (kept[j] !== message) scrubbedAssistants++;
	}

	// The host's Responses encoder withholds encrypted reasoning from every turn before the newest
	// floor-marked assistant. When that assistant does not survive (folded into a memory block, or
	// scrubbed away), the turns it protected would replay their refused blobs again: apply the
	// floor to them here instead.
	let floorIndex = messages.length - 1;
	while (floorIndex >= 0 && !carriesReasoningFloor(messages[floorIndex])) floorIndex--;
	if (floorIndex > 0 && !carriesReasoningFloor(kept[floorIndex])) {
		for (let j = 0; j < floorIndex; j++) {
			const message = kept[j];
			if (message?.role !== "assistant") continue;
			const cleared = dropEncryptedResponsesReasoning(message);
			if (cleared === message) continue;
			if (message === messages[j]) scrubbedAssistants++;
			kept[j] = cleared;
		}
	}

	const compiled: AgentMessage[] = [];
	const replacedSegmentIds: string[] = [];
	let prependedCompaction = false;
	if (state.inheritedCompactionSummary && !messages.some(m => isRecord(m) && m.role === "compactionSummary")) {
		const c = state.inheritedCompactionSummary;
		const summary = omitThinking ? stripSnapcompactThinking(stripLeadingThinkTags(c.summary)) : c.summary;
		const shortSummary =
			c.shortSummary !== undefined
				? omitThinking
					? stripSnapcompactThinking(stripLeadingThinkTags(c.shortSummary))
					: c.shortSummary
				: undefined;
		const summaryMsg = {
			role: "compactionSummary" as const,
			summary,
			tokensBefore: c.tokensBefore,
			timestamp: c.timestamp,
			...(shortSummary !== undefined ? { shortSummary } : {}),
			...(c.warning !== undefined ? { warning: c.warning } : {}),
			...(c.method !== undefined ? { method: c.method } : {}),
			...(c.tokensAfter !== undefined ? { tokensAfter: c.tokensAfter } : {}),
		};
		markPerCallContextMessage(summaryMsg);
		compiled.push(summaryMsg);
		prependedCompaction = true;
	}
	const emitSegment = (segment: FoldSegment): void => {
		const block: UserMessage = {
			role: "user",
			content: renderMemorySegmentText(segment, { omitThinking }),
			timestamp: segment.endTimestamp,
		};
		markPerCallContextMessage(block);
		compiled.push(block);
		replacedSegmentIds.push(segment.id);
	};
	for (let j = 0; j < messages.length; j++) {
		const pending = blocksBefore.get(j);
		if (pending) {
			for (const segment of pending) emitSegment(segment);
		}
		const message = kept[j];
		if (message) compiled.push(message);
	}
	for (const segment of trailingBlocks) emitSegment(segment);

	if (replacedSegmentIds.length === 0 && scrubbedAssistants === 0 && scrubbedRetrievals === 0 && !prependedCompaction) {
		return unchanged;
	}
	return { messages: compiled, changed: true, replacedSegmentIds, scrubbedAssistants };
}
