import type { AgentMessage } from "@oh-my-pi/pi-agent-core";
import type { AssistantMessage, Model, OpenAIResponsesHistoryPayload, UserMessage } from "@oh-my-pi/pi-ai";
import { markPerCallContextMessage } from "@oh-my-pi/pi-ai/utils/block-symbols";
import { estimateMessageTokens, isEmptyFailedAssistant, isRecord, isValidAutobioState } from "./branch.ts";
import type { ActiveBranchSnapshot, AutobioStateV1, BranchMessageRecord, FoldSegment } from "./types.ts";

function isoDay(timestamp: number): string | undefined {
	return Number.isFinite(timestamp) && timestamp > 0 ? new Date(timestamp).toISOString().slice(0, 10) : undefined;
}

/**
 * The text a folded segment shows the model: a one-line provenance header, a note on where the
 * verbatim history went, then the summary untouched. Deterministic, so the block is byte-stable
 * across requests.
 */
export function renderMemorySegmentText(segment: FoldSegment): string {
	const header = [`Autobiographical Memory ${segment.id}`, `L${segment.level}`];
	header.push(
		segment.startTurn === segment.endTurn
			? `turn ${segment.startTurn}`
			: `turns ${segment.startTurn}–${segment.endTurn}`,
	);
	const startDay = isoDay(segment.startTimestamp);
	const endDay = isoDay(segment.endTimestamp);
	if (startDay && endDay) header.push(startDay === endDay ? startDay : `${startDay}..${endDay}`);
	if (segment.toolsUsed.length > 0) header.push(`tools: ${segment.toolsUsed.join(", ")}`);
	return `[${header.join(" · ")}]
(First-person recollection authored by your same model; verbatim history remains accessible via autobio_search / autobio_read / autobio_scout.)

${segment.summary.trim()}`;
}

/** Display-grade token cost of the segment as it sits in the compiled context, framing included. */
export function estimateMemorySegmentTokens(segment: FoldSegment): number {
	return estimateMessageTokens({ role: "user", content: renderMemorySegmentText(segment) });
}

export interface CompileContextOptions {
	/** `event.messages` of the `context` hook; never mutated. */
	messages: AgentMessage[];
	/** Snapshot of the live branch the request was built from. */
	snapshot: ActiveBranchSnapshot;
	/** The published fold state; defaults to the newest state persisted on the branch. */
	state?: AutobioStateV1;
	/** Active model, for prefix-bound thinking detection. */
	model?: Model;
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

/** Same block: text by its text, an image by its bytes, a tool call by what it invokes, anything else structurally. */
function sameBlock(a: unknown, b: unknown): boolean {
	if (!isRecord(a) || !isRecord(b) || a.type !== b.type) return false;
	switch (a.type) {
		case "text":
			return a.text === b.text;
		case "image":
			return a.mimeType === b.mimeType && a.data === b.data;
		case "toolCall":
			return a.id === b.id && a.name === b.name && Bun.deepEquals(a.arguments, b.arguments);
		default:
			return Bun.deepEquals(a, b);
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

/** Whether `live` is provably the request's copy of the persisted `record`. */
function matchesRecord(
	record: BranchMessageRecord,
	live: Record<string, unknown>,
	answeredToolCalls: ReadonlySet<string>,
): boolean {
	// A message an earlier handler marked model-excluded is one the host is about to drop: not here.
	if (live.excludeFromContext === true) return false;
	if (live.role !== record.role || live.timestamp !== record.timestamp) return false;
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
			return live.customType === persisted.customType && sameContent(persisted.content, live.content);
		case "branchSummary":
			return live.summary === persisted.summary;
		default:
			return typeof persisted.content === "string" || Array.isArray(persisted.content)
				? sameContent(persisted.content, live.content)
				: Bun.deepEquals(persisted, live);
	}
}

/**
 * A persisted assistant turn the host leaves out of a rebuilt context altogether: stripping its
 * dangling tool calls and redacted thinking leaves nothing.
 */
function isHostElidedRecord(record: BranchMessageRecord, answeredToolCalls: ReadonlySet<string>): boolean {
	if (record.role !== "assistant") return false;
	const content = (record.message as Record<string, unknown>).content;
	if (!Array.isArray(content)) return false;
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

/** Custom messages the host counts as prompts the user wrote (`/skill:` invocations, collab peers). */
const USER_PROMPT_CUSTOM_TYPES: Record<string, true> = { "skill-prompt": true, "collab-prompt": true };

/** A message that starts a new turn of the user's, closing whatever tool loop came before it. */
function closesOpenLoop(message: AgentMessage): boolean {
	if (message.role === "user") return true;
	return (
		message.role === "custom" &&
		!message.excludeFromContext &&
		message.attribution === "user" &&
		Object.hasOwn(USER_PROMPT_CUSTOM_TYPES, message.customType)
	);
}

const SIGNED_THINKING_APIS: Record<string, true> = {
	"anthropic-messages": true,
	"bedrock-converse-stream": true,
	"google-generative-ai": true,
	"google-vertex": true,
	"google-interactions": true,
};
const RESPONSES_APIS: Record<string, true> = {
	"openai-responses": true,
	"openai-codex-responses": true,
	"azure-openai-responses": true,
};

/** `content` whose thinking blocks carry no signature; on Responses that signature embeds the reasoning item. */
function withoutThinkingSignatures(content: AssistantMessage["content"]): AssistantMessage["content"] {
	if (!content.some(block => block.type === "thinking" && block.thinkingSignature !== undefined)) return content;
	return content.map(block => {
		if (block.type !== "thinking" || block.thinkingSignature === undefined) return block;
		const { thinkingSignature: _stale, ...rest } = block;
		return rest;
	});
}

/**
 * A turn from before a prefix change, without the reasoning state that was bound to the old prefix.
 *
 * - Anthropic, Bedrock, Google, and a prefix-binding model's own turns: signed and redacted thinking
 *   go; Google tool-call thought signatures and the native Gemini replay that would restore them go.
 * - Responses family: both carriers of server-issued reasoning go. Thinking blocks lose the
 *   signature that embeds their reasoning item, and the native history payload is dropped so the
 *   turn is rebuilt from its visible content. A payload marking an encrypted-reasoning floor keeps
 *   the marker (earlier turns still must not replay refused blobs) but none of its items.
 * - Chat-completions reasoning is plain text those providers require back; it stays.
 *
 * Returns `message` itself when it carries none of that, and undefined when nothing visible remains.
 */
function scrubPreChangeAssistant(message: AssistantMessage, model: Model | undefined): AssistantMessage | undefined {
	const api: string = message.api;
	const responses = Object.hasOwn(RESPONSES_APIS, api);
	const stripSigned =
		Object.hasOwn(SIGNED_THINKING_APIS, api) ||
		(model?.thinking?.prefixBinding === true && message.provider === model.provider);

	let content = message.content;
	if (stripSigned) {
		const kept = content.filter(
			block => block.type !== "redactedThinking" && !(block.type === "thinking" && block.thinkingSignature),
		);
		if (kept.length !== content.length) content = kept;
	} else if (responses) {
		content = withoutThinkingSignatures(content);
	}
	if (api.startsWith("google-") && content.some(block => block.type === "toolCall" && block.thoughtSignature !== undefined)) {
		content = content.map(block => {
			if (block.type !== "toolCall" || block.thoughtSignature === undefined) return block;
			const { thoughtSignature: _stale, ...rest } = block;
			return rest;
		});
	}

	const payload = message.providerPayload;
	let nextPayload = payload;
	if (payload?.type === "openaiResponsesHistory" && responses) {
		// An item-less incremental payload replays nothing and routes the turn through the host's
		// reasoning-free fallback, while its floor flag keeps protecting the turns before it.
		const floorOnly: OpenAIResponsesHistoryPayload = {
			type: "openaiResponsesHistory",
			provider: payload.provider,
			dt: true,
			items: [],
			encryptedReasoningFloor: true,
		};
		nextPayload = payload.encryptedReasoningFloor === true ? floorOnly : undefined;
	} else if (payload?.type === "geminiNativeContent" && content !== message.content) {
		nextPayload = undefined;
	}

	if (content === message.content && nextPayload === payload) return message;
	// A turn with nothing visible was only ever reasoning for the old prefix. If it carried a
	// floor, the caller re-applies that floor to the turns before it.
	if (content.length === 0) return undefined;
	const scrubbed: AssistantMessage = { ...message, content };
	if (nextPayload === undefined) delete scrubbed.providerPayload;
	else scrubbed.providerPayload = nextPayload;
	return scrubbed;
}

/** Whether the host's Responses encoder reads this turn as the encrypted-reasoning floor. */
function carriesReasoningFloor(message: AgentMessage | undefined): boolean {
	if (message?.role !== "assistant") return false;
	const payload = message.providerPayload;
	return payload?.type === "openaiResponsesHistory" && payload.encryptedReasoningFloor === true;
}

/**
 * What the host's encoder does to a Responses turn that precedes the floor: no reasoning item
 * embedded in a thinking signature, no encrypted reasoning among its native items.
 */
function dropEncryptedResponsesReasoning(message: AssistantMessage): AssistantMessage {
	if (!Object.hasOwn(RESPONSES_APIS, message.api)) return message;
	const content = withoutThinkingSignatures(message.content);
	const payload = message.providerPayload;
	let items: Array<Record<string, unknown>> | undefined;
	if (payload?.type === "openaiResponsesHistory" && Array.isArray(payload.items)) {
		const kept = payload.items.filter(item => !(item.type === "reasoning" && typeof item.encrypted_content === "string"));
		if (kept.length !== payload.items.length) items = kept;
	}
	if (content === message.content && !items) return message;
	const cleared: AssistantMessage = { ...message, content };
	if (payload?.type === "openaiResponsesHistory" && items) cleared.providerPayload = { ...payload, items };
	return cleared;
}

function failOpen(reason: string): CompileContextResult {
	return { changed: false, replacedSegmentIds: [], scrubbedAssistants: 0, failOpenReason: reason };
}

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
 * (bar turns the host itself elides). If an earlier context handler removed or rewrote any of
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
	const unchanged: CompileContextResult = { changed: false, replacedSegmentIds: [], scrubbedAssistants: 0 };
	if (segments.length === 0 && prefixCommitIndex < 0) return unchanged;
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
	const messageOfRecord = new Int32Array(records.length).fill(-1);
	const recordOfMessage = new Int32Array(messages.length).fill(-1);
	let cursor = 0;
	for (let r = 0; r < records.length; r++) {
		const record = records[r]!;
		const list = candidates.get(`${record.role}\u0000${record.timestamp}`);
		if (!list) continue;
		for (const j of list) {
			if (j < cursor) continue;
			if (!matchesRecord(record, messages[j] as unknown as Record<string, unknown>, answeredToolCalls)) continue;
			messageOfRecord[r] = j;
			recordOfMessage[j] = r;
			cursor = j + 1;
			break;
		}
	}

	// Per message: the segment whose block is emitted there, and whether the message itself is dropped.
	const blockAt = new Map<number, FoldSegment>();
	const dropped = new Uint8Array(messages.length);
	const folded = new Uint8Array(records.length);
	let r = 0;
	for (const segment of segments) {
		const startIndex = indexOf(segment.startEntryId);
		const endIndex = indexOf(segment.endEntryId);
		while (r < records.length && records[r]!.branchIndex < startIndex) r++;
		let lo = -1;
		let hi = -1;
		for (; r < records.length && records[r]!.branchIndex <= endIndex; r++) {
			folded[r] = 1;
			const j = messageOfRecord[r]!;
			if (j >= 0) {
				if (lo < 0) lo = j;
				hi = j;
			} else if (!isHostElidedRecord(records[r]!, answeredToolCalls)) {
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
		blockAt.set(lo, segment);
	}

	const headEndIndex = indexOf(state.headEndEntryId);
	// The open loop is read off the request, not the branch: the prompt that closes the previous
	// turn reaches the first request before it is persisted, and the exemption must not flip mid-loop.
	let openLoopStart = messages.length - 1;
	while (openLoopStart >= 0 && !closesOpenLoop(messages[openLoopStart]!)) openLoopStart--;

	// What each request message becomes: itself, a scrubbed copy, or nothing.
	const kept: (AgentMessage | undefined)[] = new Array(messages.length);
	let scrubbedAssistants = 0;
	for (let j = 0; j < messages.length; j++) {
		const message = messages[j]!;
		const recordIndex = recordOfMessage[j]!;
		if (dropped[j] || (recordIndex >= 0 && folded[recordIndex])) continue;
		kept[j] = message;
		if (recordIndex < 0 || message.role !== "assistant") continue;
		const record = records[recordIndex]!;
		const preChange =
			record.branchIndex <= prefixCommitIndex ||
			(record.branchIndex <= foldCommitIndex && record.branchIndex > headEndIndex);
		if (!preChange || j > openLoopStart) continue;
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
	for (let j = 0; j < messages.length; j++) {
		const segment = blockAt.get(j);
		if (segment) {
			const block: UserMessage = {
				role: "user",
				content: renderMemorySegmentText(segment),
				timestamp: segment.endTimestamp,
			};
			markPerCallContextMessage(block);
			compiled.push(block);
			replacedSegmentIds.push(segment.id);
		}
		const message = kept[j];
		if (message) compiled.push(message);
	}

	if (replacedSegmentIds.length === 0 && scrubbedAssistants === 0) return unchanged;
	return { messages: compiled, changed: true, replacedSegmentIds, scrubbedAssistants };
}
