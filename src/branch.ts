import {
	type AgentMessage,
	isProviderRefusalMessage as coreIsProviderRefusalMessage,
	PROVIDER_ERROR_NOT_EXECUTED_TEXT,
	Tokenizer,
	toProviderReplayMessage,
} from "@oh-my-pi/pi-agent-core";
import { calculatePromptTokens, getAnthropicCompactionPayload, isTranscriptUsageAnchor } from "@oh-my-pi/pi-agent-core/compaction";
import {
	type Api,
	type AssistantMessage,
	type Message,
	type Model,
	type OpenAIResponsesHistoryPayload,
	reachesBudgetedHost,
} from "@oh-my-pi/pi-ai";
import { hasAnthropicMessageControls, normalizeToolCallId, transformMessages } from "@oh-my-pi/pi-ai/providers/transform-messages";
import { resolveCatalogPolicy } from "@oh-my-pi/pi-catalog/compat/catalog-policy";
import { resolveInlineImageByteBudget } from "@oh-my-pi/pi-catalog/compat/request-size";
import { convertMessagesForContextView, LIVE_DELEGATION_MESSAGE_TYPE } from "@oh-my-pi/pi-coding-agent/session/messages";
import {
	type BuildSessionContextOptions,
	buildSessionContext,
	getReadableCompactionEntry,
} from "@oh-my-pi/pi-coding-agent/session/session-context";
import { ARCHIVE_ANCHOR_ENTRY_TYPE, AUTOBIO_NUDGE_CUSTOM_TYPE, AUTOBIO_PIN_CUSTOM_TYPE, CONFIG_ENTRY_TYPE, STATE_ENTRY_TYPE } from "./env.ts";

type SessionEntry = Parameters<typeof buildSessionContext>[0][number];

export interface SnapshotBuildOptions {
	/** Live SessionManager's context builder (automatically resolves externalized `blob:sha256:` frames). */
	buildSessionContext?: (options?: BuildSessionContextOptions) => { messages: AgentMessage[] };
	/** Optional frame resolver when building without a live SessionManager instance. */
	resolveFrameData?: BuildSessionContextOptions["resolveFrameData"];
	/** Optional override for snapcompact frame byte budget; defaults to the active model's budget. */
	maxFrameDataBytes?: number;
	/** Retained user-prompt token budget (`compaction.v2RetainedMessageBudget`). */
	retainedMessageTokenBudget?: number;
	/** Explicit source active-region start entry ID (used when reconstructing rolled-over archives). */
	activeStartEntryId?: string;
	/**
	 * `branch` as the model reads it (`SessionManager.getModelBranchView()`): same entries at the same
	 * indices, with the host's branch-local `/shake` and stale-result prune deltas applied. The journal
	 * keeps the originals, so without this view a pruned turn never matches the live request.
	 */
	modelBranch?: readonly BranchEntryLike[];
}
import type {
	ActiveBranchSnapshot,
	ArchiveAnchorRecord,
	AutobioArchiveEntry,
	AutobioArchiveSpan,
	AutobioSessionConfigEntry,
	AutobioStateV1,
	BranchMessageRecord,
	ContextTokenSource,
	EffectiveBudgets,
	FoldSegment,
	InheritedCompactionSummary,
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

/** One host tokenizer per Model object (preserves per-message WeakMap caches and replay rules). */
const tokenizersByModel = new WeakMap<Model<Api>, Tokenizer>();
/** Fallback tokenizer cache by family name for callers that only have a transient model literal. */
const defaultTokenizer = new Tokenizer();

/** Host tokenizer for `model` (o200k when none is given), cached per model identity. */
export function tokenizerForModel(model?: Model<Api>): Tokenizer {
	if (!model) return defaultTokenizer;
	let tokenizer = tokenizersByModel.get(model);
	if (!tokenizer) {
		tokenizer = new Tokenizer(model);
		tokenizersByModel.set(model, tokenizer);
	}
	return tokenizer;
}

/**
 * Token count of `text` under `model`'s own tokenizer, as the host counts it (o200k when the model
 * names none). Use this wherever a count admits or refuses something. Exact for every family but
 * Gemini 4, where the host itself only has a calibrated estimate.
 */
export function countTokensExact(text: string | string[], model?: Model<Api>): number {
	return tokenizerForModel(model).countTokens(text, "strict");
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

interface LiveDelegationTurn {
	role: "user" | "assistant";
	text: string;
}

/** Validated preceding spoken turns carried by a `live-delegation` message (`session/messages.ts:1225-1234`). */
function extractLiveDelegationConversation(details: unknown): LiveDelegationTurn[] {
	if (!isRecord(details) || !Array.isArray(details.conversation)) return [];
	const turns: LiveDelegationTurn[] = [];
	for (const turn of details.conversation) {
		if (!isRecord(turn) || typeof turn.text !== "string") continue;
		if (turn.role !== "user" && turn.role !== "assistant") continue;
		turns.push({ role: turn.role, text: turn.text });
	}
	return turns;
}

function formatLiveDelegationText(request: string, conversation: readonly LiveDelegationTurn[]): string {
	if (conversation.length === 0) return request;
	const lines = conversation.map(turn => `- ${turn.role === "assistant" ? "You (spoken)" : "User"}: ${turn.text}`);
	return `Spoken since the previous request (oldest first; "You (spoken)" is what the voice said for you):\n${lines.join("\n")}\n\n${request}`;
}

/** Legacy chars/4 fallback for non-AgentMessage values or malformed objects that cannot be tokenized natively. */
function estimateMessageTokensChars4(message: Record<string, unknown>): number {
	let chars: number;
	if (message.role === "branchSummary" || message.role === "compactionSummary") {
		chars = typeof message.summary === "string" ? message.summary.length : 0;
	} else if (
		message.role === "custom" &&
		message.customType === LIVE_DELEGATION_MESSAGE_TYPE &&
		typeof message.content === "string"
	) {
		chars = formatLiveDelegationText(message.content, extractLiveDelegationConversation(message.details)).length;
	} else if (typeof message.content === "string" || Array.isArray(message.content)) {
		chars = contentChars(message.content);
	} else {
		chars = jsonLength(message);
	}
	return Math.ceil(chars / CHARS_PER_TOKEN) + MESSAGE_OVERHEAD_TOKENS;
}

/** Known AgentMessage roles that the host's native `Tokenizer.countMessage` handles. */
const TOKENIZABLE_ROLES: Record<string, true> = {
	user: true,
	developer: true,
	assistant: true,
	toolResult: true,
	custom: true,
	hookMessage: true,
	branchSummary: true,
	compactionSummary: true,
	bashExecution: true,
	pythonExecution: true,
	fileMention: true,
};

const ZERO_USAGE = Object.freeze({
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
});

/**
 * Token count of one agent message under `model`'s native host tokenizer (`Tokenizer.countMessage`).
 * When `model` is omitted and `options` is omitted, opaque reasoning signatures are excluded because
 * replay billing depends on the target model; when `model` is given, the model's real replay rules apply.
 */
export function estimateMessageTokens(
	message: unknown,
	model?: Model<Api>,
	options?: { excludeEncryptedReasoning?: boolean },
): number {
	if (!isRecord(message)) return estimateTokensFromUnknown(message);
	if (typeof message.role !== "string" || !Object.hasOwn(TOKENIZABLE_ROLES, message.role)) {
		return estimateMessageTokensChars4(message);
	}
	// Minimal/synthetic assistant fixtures without `usage` would crash Claude's outputFloor read in Tokenizer.
	const normalized =
		message.role === "assistant" && !isRecord(message.usage) ? { ...message, usage: ZERO_USAGE } : message;
	const excludeEncryptedReasoning = options?.excludeEncryptedReasoning ?? (model === undefined);
	try {
		if (
			normalized.role === "custom" &&
			normalized.customType === LIVE_DELEGATION_MESSAGE_TYPE &&
			typeof normalized.content === "string"
		) {
			// Host expands `live-delegation` via `voiceRequestTemplate`, injecting `details.conversation`
			// and `whileBusy` (`session/messages.ts:1337-1346`). Price the expanded LLM form directly.
			const expanded = convertMessagesForContextView([normalized as unknown as AgentMessage], model);
			if (expanded.length > 0) {
				const tok = tokenizerForModel(model);
				let total = 0;
				for (const item of expanded) total += tok.countMessage(item.message, { excludeEncryptedReasoning });
				return total;
			}
		}
		return tokenizerForModel(model).countMessage(normalized as unknown as AgentMessage, { excludeEncryptedReasoning });
	} catch {
		return estimateMessageTokensChars4(message);
	}
}

/** Searchable text of one message: prose, tool calls as `[tool_call name] {args}`, tool results; no thinking. */
export function extractPlainText(message: Record<string, unknown>): string {
	if (message.role === "branchSummary" || message.role === "compactionSummary") {
		return typeof message.summary === "string" ? message.summary : "";
	}
	if (
		message.role === "custom" &&
		message.customType === LIVE_DELEGATION_MESSAGE_TYPE &&
		typeof message.content === "string"
	) {
		return formatLiveDelegationText(message.content, extractLiveDelegationConversation(message.details));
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

export const INTERRUPTED_THINKING_CUSTOM_TYPE = "interrupted-thinking";
export const PROVIDER_REFUSAL_TOOL_ERROR_TEXT =
	"Autobio side request was refused by the provider (see /autobio status for operator diagnostics).";
export const UNFILTERED_RETRIEVAL_OMITTED_TEXT =
	"[earlier unfiltered history retrieval omitted for this model; re-run autobio_search / autobio_read / autobio_scout to inspect with the active reader policy]";
const RETRIEVAL_TOOL_NAMES: Readonly<Record<string, true>> = Object.freeze({
	autobio_search: true,
	autobio_read: true,
	autobio_scout: true,
});
/**
 * Whether quoted history, retrieval outputs, and side-inference transcripts read by `model` must omit
 * assistant reasoning blocks, inline `<think>` preambles, snapcompact `¶think:` sections, and
 * `interrupted-thinking` notes so provider classifiers (such as Anthropic's `reasoning_extraction`) do
 * not refuse the request.
 */
export function omitsQuotedThinking(
	model: Pick<Model, "provider" | "providerType" | "api" | "id" | "requestModelId" | "reasoning"> | null | undefined,
): boolean {
	if (!model) return false;
	if (resolveCatalogPolicy(model).classifierCotExtraction === true) return true;
	return model.provider === "anthropic" || model.provider === "anthropic-api" || model.providerType === "anthropic";
}

const THINK_TAG_NAMES = ["think", "thinking", "antml:thinking"] as const;
const LEADING_THINK_OPEN_RE = /^<(think|thinking|antml:thinking)(?:\s[^<>]*?)?>/i;

function makeTagMatcher(tag: string): RegExp {
	return new RegExp(`<(/?)${tag.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?:\\s[^<>]*?)?>`, "gi");
}

function isPartialOpenThinkTag(tail: string): boolean {
	if (!tail.startsWith("<")) return false;
	const lower = tail.toLowerCase();
	for (const name of THINK_TAG_NAMES) {
		const prefix = `<${name}`;
		if (prefix.startsWith(lower)) return true;
		if (lower.startsWith(prefix)) {
			const next = lower[prefix.length];
			if ((next === undefined || /\s/.test(next)) && !lower.includes(">") && !lower.slice(1).includes("<")) {
				return true;
			}
		}
	}
	return false;
}

type LeadingThinkParse =
	| { status: "none" }
	| { status: "stripped"; remainder: string }
	| { status: "incomplete"; atUnclosedTag: boolean; fallbackRemainder: string };

function parseLeadingThinkPrefix(text: string): LeadingThinkParse {
	let pos = 0;
	const len = text.length;
	let strippedAny = false;
	while (pos < len) {
		let wsEnd = pos;
		while (wsEnd < len && /\s/.test(text[wsEnd]!)) wsEnd++;
		if (wsEnd === len) {
			return strippedAny
				? { status: "stripped", remainder: "" }
				: { status: "incomplete", atUnclosedTag: false, fallbackRemainder: text };
		}
		const tail = text.slice(wsEnd);
		const open = LEADING_THINK_OPEN_RE.exec(tail);
		if (!open || open[0].endsWith("/>")) {
			if (isPartialOpenThinkTag(tail)) {
				return { status: "incomplete", atUnclosedTag: false, fallbackRemainder: pos === 0 ? text : text.slice(pos) };
			}
			return strippedAny ? { status: "stripped", remainder: text.slice(pos) } : { status: "none" };
		}
		const tag = open[1]!.toLowerCase();
		const tagRe = makeTagMatcher(tag);
		tagRe.lastIndex = wsEnd + open[0].length;
		let depth = 1;
		let closedAt = -1;
		for (;;) {
			const match = tagRe.exec(text);
			if (!match) break;
			if (match[0].endsWith("/>")) continue;
			if (match[1] === "/") {
				depth--;
				if (depth === 0) {
					closedAt = tagRe.lastIndex;
					break;
				}
			} else {
				depth++;
			}
		}
		if (closedAt < 0) {
			return { status: "incomplete", atUnclosedTag: true, fallbackRemainder: "" };
		}
		strippedAny = true;
		pos = closedAt;
		while (pos < len && /\s/.test(text[pos]!)) pos++;
	}
	return strippedAny ? { status: "stripped", remainder: "" } : { status: "none" };
}

/**
 * Strip leading `<think>` / `<thinking>` / `<antml:thinking>` preambles across a contiguous run of
 * adjacent assistant text blocks. Handles every split position (including split opening/closing tag
 * delimiters like `["<thi", "nk>..."]` and `["<think>...</thi", "nk>Visible"]`), nested tags, fresh
 * leading tags in later text blocks, and unclosed/interrupted tags (failing closed to `""`) while
 * keeping mid-prose `<think>` mentions untouched.
 */
export function stripLeadingThinkFromTextBlocks(blocks: readonly string[], untouchedSeparator = ""): string {
	let out = "";
	let prevStrippedEmpty = false;
	let prevUntouched = false;
	let i = 0;
	const appendChunk = (chunk: string, wasStripped: boolean, rawStart: string, untouched: boolean): void => {
		let piece = chunk;
		if (out.length === 0 && prevStrippedEmpty) piece = piece.trimStart();
		if (piece.length === 0) return;
		if (out.length > 0) {
			if (untouched && prevUntouched && untouchedSeparator.length > 0) {
				out += untouchedSeparator;
			} else if (wasStripped && !/\s$/.test(out) && !/^\s/.test(piece)) {
				out += rawStart.startsWith(" ") || rawStart.startsWith("\t") ? " " : "\n";
			}
		}
		out += piece;
		prevStrippedEmpty = false;
		prevUntouched = untouched;
	};
	while (i < blocks.length) {
		const startIndex = i;
		let acc = blocks[i]!;
		let parsed = parseLeadingThinkPrefix(acc);
		while (parsed.status === "incomplete" && i + 1 < blocks.length) {
			i++;
			acc += blocks[i]!;
			parsed = parseLeadingThinkPrefix(acc);
		}
		const singleUntouched = i === startIndex && parsed.status === "none";
		if (parsed.status === "none") {
			appendChunk(acc, false, acc, singleUntouched);
		} else if (parsed.status === "stripped") {
			if (parsed.remainder.length > 0) appendChunk(parsed.remainder, true, acc, false);
			else {
				prevStrippedEmpty = true;
				prevUntouched = false;
			}
		} else if (!parsed.atUnclosedTag && parsed.fallbackRemainder.length > 0) {
			const fallbackUntouched = i === startIndex && parsed.fallbackRemainder === acc;
			appendChunk(parsed.fallbackRemainder, parsed.fallbackRemainder !== acc, acc, fallbackUntouched);
		} else if (parsed.atUnclosedTag) {
			prevStrippedEmpty = true;
			prevUntouched = false;
		}
		i++;
	}
	return out;
}

/** Strip leading closed, nested, or unclosed `<think>` / `<thinking>` / `<antml:thinking>` preambles from a single string. */
export function stripLeadingThinkTags(text: string): string {
	return stripLeadingThinkFromTextBlocks([text]);
}
const SNAPCOMPACT_DIM_ON = "\u000e";
const SNAPCOMPACT_DIM_OFF = "\u000f";
const SNAPCOMPACT_NEWLINE_GLYPH = "\u2588";
const SNAPCOMPACT_THINK_LABEL = "¶think:";
const SNAPCOMPACT_SECTION_START = new RegExp(`(?<=^|[\\n${SNAPCOMPACT_NEWLINE_GLYPH}])(?=¶(?:user|think|ai|call):)`);
const SNAPCOMPACT_TRAILING_LINE_BREAKS = new RegExp(`[\\n${SNAPCOMPACT_NEWLINE_GLYPH}]+$`);
const SNAPCOMPACT_LEGEND_REASONING_SCOPE =
	/`¶user:`, `¶think:`, (`¶ai:`, (?:and )?`¶call:`:? (?:open )?user, )assistant reasoning, /g;

/**
 * Exact parity with `@oh-my-pi/snapcompact`'s `textWithoutThinking`: drops `¶think:` sections across both
 * raw (`\n`) and normalized (`█`) archives while respecting dimmed tool-output bodies (`\u000e`..`\u000f`),
 * and removes the reasoning scope from snapcompact legends. Inlined because compiled `omp` does not expose
 * `@oh-my-pi/snapcompact` in its extension virtual-module table.
 */
export function stripSnapcompactThinking(text: string): string {
	if (!text.includes(SNAPCOMPACT_THINK_LABEL)) return text;
	const sections: string[] = [];
	let dimOpen = false;
	for (const piece of text.split(SNAPCOMPACT_SECTION_START)) {
		if (dimOpen) sections[sections.length - 1] += piece;
		else sections.push(piece);
		const on = piece.lastIndexOf(SNAPCOMPACT_DIM_ON);
		const off = piece.lastIndexOf(SNAPCOMPACT_DIM_OFF);
		if (on !== off) dimOpen = on > off;
	}
	const kept = sections.filter(section => !section.startsWith(SNAPCOMPACT_THINK_LABEL));
	let stripped = text;
	if (kept.length !== sections.length) {
		stripped = kept.join("");
		if (sections.at(-1)?.startsWith(SNAPCOMPACT_THINK_LABEL)) {
			stripped = stripped.replace(SNAPCOMPACT_TRAILING_LINE_BREAKS, "");
		}
	}
	return stripped.replace(SNAPCOMPACT_LEGEND_REASONING_SCOPE, "`¶user:`, $1");
}

const PROVIDER_REFUSAL_ERROR_TEXT_RE =
	/(?:^|\b)Refusal\s*[:(]|reasoning_extraction|Terms of Service restrictions on reverse engineering|duplicating model outputs/i;
/** Whether an error string looks like a provider safety/ToS refusal explanation that should not be echoed back to a model. */
export function isProviderRefusalErrorText(text: string): boolean {
	return PROVIDER_REFUSAL_ERROR_TEXT_RE.test(text);
}

/** Whether an assistant message ended in a provider safety/policy refusal that must not be echoed back into later prompts. */
export function isProviderRefusalMessage(message: Record<string, unknown>): boolean {
	if (message.role === "assistant" && coreIsProviderRefusalMessage(message as unknown as AssistantMessage)) return true;
	const details = isRecord(message.stopDetails) ? message.stopDetails : undefined;
	if (
		details?.type === "refusal" ||
		details?.type === "sensitive" ||
		details?.category === "refusal" ||
		details?.category === "reasoning_extraction"
	) {
		return true;
	}
	return (
		message.stopReason === "error" &&
		typeof message.errorMessage === "string" &&
		isProviderRefusalErrorText(message.errorMessage)
	);
}

/**
 * Whether a persisted `toolResult` came from an `autobio_search` / `autobio_read` / `autobio_scout` call
 * that ran without CoT-extraction filtering (e.g. under a non-Claude model before switching to Claude, or
 * before `v0.3.1`). Such results may contain copied `interrupted-thinking`, `<think>`, or `¶think:` text.
 */
export function isUnfilteredRetrievalToolResult(message: Record<string, unknown>): boolean {
	if (message.role !== "toolResult" || message.isError === true) return false;
	if (typeof message.toolName !== "string" || !Object.hasOwn(RETRIEVAL_TOOL_NAMES, message.toolName)) return false;
	const details = isRecord(message.details) ? message.details : undefined;
	return details?.cotFiltered !== true;
}

/**
 * Project a persisted `toolResult` through the host replay policy: neutralizes host-generated
 * `assistant_stop_error` synthetic placeholders (which embed the raw provider refusal explanation)
 * and legacy `autobio_fold`/`autobio_scout` error tool results carrying provider refusal banners.
 * When `omitThinking` is true, also withholds earlier unfiltered `autobio_search`/`read`/`scout`
 * results so switching to a CoT-omitting reader cannot reintroduce filtered history.
 */
export function projectToolResultMessage(message: Record<string, unknown>, omitThinking = false): Record<string, unknown> {
	const replayed = toProviderReplayMessage(message as unknown as Message);
	const projected = isRecord(replayed) ? replayed : message;
	if (
		projected.isError === true &&
		(projected.toolName === "autobio_fold" || projected.toolName === "autobio_scout") &&
		isProviderRefusalErrorText(extractPlainText(projected))
	) {
		return { ...projected, content: [{ type: "text", text: PROVIDER_REFUSAL_TOOL_ERROR_TEXT }] };
	}
	if (omitThinking && isUnfilteredRetrievalToolResult(projected)) {
		return { ...projected, content: [{ type: "text", text: UNFILTERED_RETRIEVAL_OMITTED_TEXT }] };
	}
	return projected;
}

/**
 * Reader-projected plain text of one raw record (used by `autobio_search`, `autobio_read`, and
 * `autobio_scout`). When `omitThinking` is false, returns the verbatim `record.plainText`. When
 * `omitThinking` is true, drops `interrupted-thinking` entries and API-level provider refusals,
 * strips leading/nested/unclosed `<think>` preambles across adjacent assistant text blocks, scrubs
 * snapcompact `¶think:` sections from branch/compaction summaries, neutralizes `assistant_stop_error`
 * and refused `autobio_fold`/`autobio_scout` tool results, and withholds earlier unfiltered retrieval
 * tool results from non-Claude or pre-`v0.3.1` turns.
 */
export function projectRecordText(record: BranchMessageRecord, omitThinking: boolean): string | undefined {
	// `plainText` and `rawMessage` hold the journal original: retrieval is lossless across host prunes.
	if (!omitThinking) return record.plainText.length > 0 ? record.plainText : undefined;
	if (record.filteredText !== undefined) return record.filteredText.length > 0 ? record.filteredText : undefined;
	if (record.entryType === "custom_message" && record.customType === INTERRUPTED_THINKING_CUSTOM_TYPE) {
		return undefined;
	}
	if (record.role === "branchSummary" || record.role === "compactionSummary") {
		const cleaned = stripSnapcompactThinking(stripLeadingThinkTags(record.plainText));
		return cleaned.length > 0 ? cleaned : undefined;
	}
	const message = record.rawMessage ?? record.message;
	if (isRecord(message)) {
		if (message.role === "assistant") {
			if (isProviderRefusalMessage(message)) return undefined;
			const content = message.content;
			if (typeof content === "string") {
				const cleaned = stripLeadingThinkTags(content);
				return cleaned.length > 0 ? cleaned : undefined;
			}
			if (Array.isArray(content)) {
				const parts: string[] = [];
				let textRun: string[] = [];
				const flushTextRun = (): void => {
					if (textRun.length === 0) return;
					const cleaned = stripLeadingThinkFromTextBlocks(textRun, "\n");
					if (cleaned.length > 0) parts.push(cleaned);
					textRun = [];
				};
				for (const block of content) {
					if (!isRecord(block)) continue;
					if (block.type === "text" && typeof block.text === "string") {
						textRun.push(block.text);
					} else if (block.type === "toolCall") {
						flushTextRun();
						parts.push(`[tool_call ${String(block.name)}] ${JSON.stringify(block.arguments ?? {})}`);
					} else if (block.type === "image") {
						flushTextRun();
						parts.push("[image]");
					}
				}
				flushTextRun();
				const joined = parts.join("\n");
				return joined.length > 0 ? joined : undefined;
			}
		} else if (message.role === "toolResult") {
			const text = extractPlainText(projectToolResultMessage(message, true));
			return text.length > 0 ? text : undefined;
		}
	}
	if (record.role === "assistant") {
		const cleaned = stripLeadingThinkTags(record.plainText);
		return cleaned.length > 0 ? cleaned : undefined;
	}
	return record.plainText.length > 0 ? record.plainText : undefined;
}

export { PROVIDER_ERROR_NOT_EXECUTED_TEXT };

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
/** Whether a branch record is a pinned fold-barrier marker (`custom_message` with `customType: "autobio-pin"`). */
export function isPinnedRecord(record: Pick<BranchMessageRecord, "entryType" | "customType">): boolean {
	return record.entryType === "custom_message" && record.customType === AUTOBIO_PIN_CUSTOM_TYPE;
}

function entryMessage(
	entry: BranchEntryLike,
	next: BranchEntryLike | undefined,
): Pick<BranchMessageRecord, "entryType" | "role" | "customType" | "pinLabel" | "message" | "timestamp"> | undefined {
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
		const details = isRecord(fields.details) ? fields.details : undefined;
		const pinLabel =
			customType === AUTOBIO_PIN_CUSTOM_TYPE && typeof details?.label === "string" && details.label.trim()
				? details.label.trim()
				: undefined;
		const liveConversation =
			customType === LIVE_DELEGATION_MESSAGE_TYPE ? extractLiveDelegationConversation(details) : [];
		const liveDetails =
			customType === LIVE_DELEGATION_MESSAGE_TYPE && (liveConversation.length > 0 || details?.whileBusy === true)
				? {
						...(liveConversation.length > 0 ? { conversation: liveConversation } : {}),
						...(details?.whileBusy === true ? { whileBusy: true } : {}),
					}
				: undefined;
		const interruptedDetails =
			customType === INTERRUPTED_THINKING_CUSTOM_TYPE &&
			typeof details?.interruptedAt === "number" &&
			Number.isFinite(details.interruptedAt)
				? { interruptedAt: details.interruptedAt }
				: undefined;
		const messageDetails = liveDetails ?? interruptedDetails;
		return {
			entryType: "custom_message",
			role: "custom",
			customType,
			...(pinLabel ? { pinLabel } : {}),
			message: {
				role: "custom",
				customType,
				content: fields.content,
				display: fields.display,
				...(typeof fields.attribution === "string" ? { attribution: fields.attribution } : {}),
				...(messageDetails ? { details: messageDetails } : {}),
				timestamp,
			},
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

function isPositiveInt(value: unknown): value is number {
	return typeof value === "number" && Number.isInteger(value) && value > 0;
}

export function parseArchiveAnchorData(data: unknown): { skippedTurns: number; startTurn?: number; endTurn?: number } | undefined {
	if (!isRecord(data) || data.version !== 1 || !isPositiveInt(data.skippedTurns)) return undefined;
	if (data.startTurn !== undefined && !isPositiveInt(data.startTurn)) return undefined;
	if (data.endTurn !== undefined && !isPositiveInt(data.endTurn)) return undefined;
	if (data.startTurn !== undefined && data.endTurn !== undefined && data.endTurn < data.startTurn) return undefined;
	return {
		skippedTurns: data.skippedTurns,
		...(data.startTurn !== undefined ? { startTurn: data.startTurn } : {}),
		...(data.endTurn !== undefined ? { endTurn: data.endTurn } : {}),
	};
}

export function isWellFormedArchiveSpan(span: unknown): span is AutobioArchiveSpan {
	return (
		isRecord(span) &&
		typeof span.startEntryId === "string" &&
		span.startEntryId.length > 0 &&
		typeof span.endEntryId === "string" &&
		span.endEntryId.length > 0 &&
		isPositiveInt(span.startTurn) &&
		isPositiveInt(span.endTurn) &&
		span.endTurn >= span.startTurn
	);
}

export function isWellFormedArchiveEntry(entry: unknown): entry is AutobioArchiveEntry {
	if (
		!isRecord(entry) ||
		typeof entry.sessionId !== "string" ||
		entry.sessionId.length === 0 ||
		typeof entry.sessionFile !== "string" ||
		entry.sessionFile.length === 0 ||
		typeof entry.leafEntryId !== "string" ||
		entry.leafEntryId.length === 0 ||
		(entry.activeStartEntryId !== undefined && (typeof entry.activeStartEntryId !== "string" || entry.activeStartEntryId.length === 0)) ||
		!isFiniteNumber(entry.rolledAt) ||
		!Array.isArray(entry.spans) ||
		entry.spans.length === 0
	) {
		return false;
	}
	let prevEndTurn = 0;
	for (const span of entry.spans) {
		if (!isWellFormedArchiveSpan(span) || span.startTurn <= prevEndTurn) return false;
		prevEndTurn = span.endTurn;
	}
	return true;
}

export function isWellFormedInheritedCompactionSummary(value: unknown): value is InheritedCompactionSummary {
	return (
		isRecord(value) &&
		typeof value.summary === "string" &&
		value.summary.length > 0 &&
		isFiniteNumber(value.tokensBefore) &&
		value.tokensBefore >= 0 &&
		isFiniteNumber(value.timestamp) &&
		(value.shortSummary === undefined || typeof value.shortSummary === "string") &&
		(value.warning === undefined || typeof value.warning === "string") &&
		(value.method === undefined || typeof value.method === "string") &&
		(value.tokensAfter === undefined || isFiniteNumber(value.tokensAfter))
	);
}

export function countArchivedTurns(archiveChain: readonly AutobioArchiveEntry[] | undefined): number {
	if (!archiveChain?.length) return 0;
	let total = 0;
	for (const entry of archiveChain) {
		for (const span of entry.spans) total += span.endTurn - span.startTurn + 1;
	}
	return total;
}

/** Live branch index where `segment` begins (`anchorEntryId` when archived, else `startEntryId`). */
export function segmentBranchStart(segment: FoldSegment, entryIndexById: ReadonlyMap<string, number>): number {
	const id = segment.archived ? segment.anchorEntryId : segment.startEntryId;
	return id ? (entryIndexById.get(id) ?? -1) : -1;
}

/** Live branch index where `segment` ends (`anchorEntryId` when archived, else `endEntryId`). */
export function segmentBranchEnd(segment: FoldSegment, entryIndexById: ReadonlyMap<string, number>): number {
	const id = segment.archived ? segment.anchorEntryId : segment.endEntryId;
	return id ? (entryIndexById.get(id) ?? -1) : -1;
}

function isWellFormedSegment(segment: unknown): segment is FoldSegment {
	if (
		!isRecord(segment) ||
		!SEGMENT_STRING_FIELDS.every(field => typeof segment[field] === "string") ||
		!SEGMENT_NUMBER_FIELDS.every(field => isFiniteNumber(segment[field])) ||
		!isStringList(segment.toolsUsed) ||
		(segment.servedModel !== undefined && typeof segment.servedModel !== "string") ||
		(segment.childIds !== undefined && !isStringList(segment.childIds))
	) {
		return false;
	}
	if (segment.archived !== undefined && segment.archived !== true) return false;
	if (segment.archived === true) {
		if (typeof segment.anchorEntryId !== "string" || segment.anchorEntryId.length === 0) return false;
		if (segment.archivedStartEntryId !== undefined) return false;
	} else {
		if (segment.anchorEntryId !== undefined) return false;
		if (segment.archivedStartEntryId !== undefined && (typeof segment.archivedStartEntryId !== "string" || segment.archivedStartEntryId.length === 0)) {
			return false;
		}
	}
	return (segment.startTurn as number) <= (segment.endTurn as number);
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
	if (stats.lastFoldWireTokensBefore !== undefined && (!isFiniteNumber(stats.lastFoldWireTokensBefore) || stats.lastFoldWireTokensBefore < 0)) {
		return false;
	}
	for (const field of ["headEndEntryId", "commitLeafEntryId"]) {
		if (state[field] !== null && typeof state[field] !== "string") return false;
	}
	for (const field of ["prefixCommitLeafEntryId", "anchorFenceEntryId", "lastSystemPromptDigest", "lastHeadModelKey"]) {
		if (state[field] !== undefined && state[field] !== null && typeof state[field] !== "string") return false;
	}
	if (state.lastHeadTokens !== undefined && state.lastHeadTokens !== null) {
		if (!isFiniteNumber(state.lastHeadTokens) || state.lastHeadTokens < 0) return false;
	}
	const note = state.lastRolloverNote;
	if (note !== undefined) {
		if (!isRecord(note) || typeof note.text !== "string" || typeof note.afterEntryId !== "string") return false;
		if (!isFiniteNumber(note.createdAt)) return false;
	}
	if (state.archiveChain !== undefined) {
		if (!Array.isArray(state.archiveChain) || !state.archiveChain.every(isWellFormedArchiveEntry)) return false;
	}
	if (state.inheritedCompactionSummary !== undefined && !isWellFormedInheritedCompactionSummary(state.inheritedCompactionSummary)) {
		return false;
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
	let pinCursor = 0;
	const overlapsPinnedTurn = (start: number, end: number): boolean => {
		if (!turns) return false;
		while (pinCursor < turns.length && (entryIndexById.get(turns[pinCursor]!.endEntryId) ?? -1) < start) {
			pinCursor++;
		}
		for (let k = pinCursor; k < turns.length; k++) {
			const turn = turns[k]!;
			const tStart = entryIndexById.get(turn.startEntryId) ?? -1;
			if (tStart > end) break;
			if (turn.pinned) return true;
		}
		return false;
	};

	let prevArchivedEndTurn = 0;
	let prevWasArchived = false;
	for (const segment of state.segments) {
		if (segment.archived) {
			if (segment.startTurn <= 0) return false;
			const anchor = entryIndexById.get(segment.anchorEntryId!);
			if (anchor === undefined) return false;
			if (prevWasArchived ? anchor < previous : anchor <= previous) return false;
			if (prevWasArchived && anchor === previous && segment.startTurn <= prevArchivedEndTurn) return false;
			if (splitsTurn(anchor, true) || splitsTurn(anchor, false)) return false;
			if (overlapsPinnedTurn(anchor, anchor)) return false;
			previous = anchor;
			prevWasArchived = true;
			prevArchivedEndTurn = segment.endTurn;
		} else {
			const start = entryIndexById.get(segment.startEntryId);
			const end = entryIndexById.get(segment.endEntryId);
			if (start === undefined || end === undefined || start <= previous || end < start) return false;
			if (splitsTurn(start, true) || splitsTurn(end, false)) return false;
			if (overlapsPinnedTurn(start, end)) return false;
			previous = end;
			prevWasArchived = false;
		}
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
	model?: Model<Api>,
): Pick<ActiveBranchSnapshot, "activeStartIndex" | "boundaryReason" | "boundaryEntryId" | "compactionIndex"> & {
	resetIndex: number;
	compactionEntry?: Record<string, unknown> & BranchEntryLike;
} {
	let resetIndex = -1;
	for (let i = 0; i < branch.length; i++) {
		if (branch[i]!.type === "reset_boundary") resetIndex = i;
	}
	// Only consider compactions AFTER the newest `/clear`; filter by `model` readability so an unreadable
	// remote compaction (e.g. after switching models) falls back to the previous readable boundary/history.
	const afterReset = branch.slice(resetIndex + 1);
	const readable = getReadableCompactionEntry(afterReset as unknown as SessionEntry[], model);
	const compactionIndex = readable ? branch.lastIndexOf(readable as unknown as BranchEntryLike) : -1;
	if (compactionIndex < 0) {
		if (resetIndex >= 0) {
			return {
				activeStartIndex: resetIndex + 1,
				boundaryReason: "reset_boundary",
				boundaryEntryId: branch[resetIndex]!.id,
				compactionIndex: -1,
				resetIndex,
			};
		}
		return { activeStartIndex: 0, compactionIndex: -1, resetIndex };
	}
	const compaction = branch[compactionIndex] as unknown as Record<string, unknown> & BranchEntryLike;
	let activeStartIndex = compactionIndex + 1;
	// A remote compaction replays provider items in place of the kept turns, so those never reach the context.
	const replacesKeptTurns =
		isRecord(compaction.preserveData) && isRecord(compaction.preserveData[OPENAI_REMOTE_COMPACTION_PRESERVE_KEY]);
	const hasAnthropicCompaction =
		isRecord(compaction.preserveData) && getAnthropicCompactionPayload(compaction.preserveData) !== undefined;
	if (!replacesKeptTurns && typeof compaction.firstKeptEntryId === "string" && compaction.firstKeptEntryId) {
		for (let i = resetIndex + 1; i < compactionIndex; i++) {
			if (branch[i]!.id === compaction.firstKeptEntryId) {
				activeStartIndex = i;
				break;
			}
		}
	} else if (
		(replacesKeptTurns || (hasAnthropicCompaction && compaction.firstKeptEntryId === "")) &&
		typeof compaction.providerReplayThroughEntryId === "string" &&
		compaction.providerReplayThroughEntryId
	) {
		for (let i = resetIndex + 1; i < compactionIndex; i++) {
			if (branch[i]!.id === compaction.providerReplayThroughEntryId) {
				activeStartIndex = i + 1;
				break;
			}
		}
	}
	return {
		activeStartIndex,
		boundaryReason: "native_compaction",
		boundaryEntryId: compaction.id,
		compactionIndex,
		compactionEntry: compaction,
		resetIndex,
	};
}

/**
 * Groups records into atomic turn units: prompt-side records (user, custom, summaries) followed by
 * the assistant and tool-result records answering them. A unit closes only once it holds a reply and
 * every tool call in it has its result, so a `toolCall`/`toolResult` pair never straddles a boundary.
 * A call whose result is not on the branch at all (rewound away, aborted) holds nothing open.
 */
function groupTurnUnits(
	records: readonly BranchMessageRecord[],
	archiveAnchors: readonly ArchiveAnchorRecord[] = [],
): TurnUnit[] {
	const turns: TurnUnit[] = [];
	let nextTurnNumber = 1;
	let anchorCursor = 0;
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
		let pinned = false;
		let pinLabel: string | undefined;
		for (const record of current) {
			estimatedTokens += record.estimatedTokens;
			for (const tool of record.toolsUsed) if (!toolsUsed.includes(tool)) toolsUsed.push(tool);
			if (isPinnedRecord(record)) {
				pinned = true;
				if (!pinLabel && record.pinLabel) pinLabel = record.pinLabel;
			}
		}
		turns.push({
			turn: nextTurnNumber++,
			entryIds: current.map(record => record.entryId),
			startEntryId: first.entryId,
			endEntryId: last.entryId,
			startTimestamp: first.timestamp,
			endTimestamp: last.timestamp,
			estimatedTokens,
			toolsUsed,
			...(pinned ? { pinned: true } : {}),
			...(pinLabel ? { pinLabel } : {}),
			entries: current,
		});
		current = [];
		hasReply = false;
		pendingToolCalls.clear();
	};

	for (const record of records) {
		while (anchorCursor < archiveAnchors.length && archiveAnchors[anchorCursor]!.branchIndex < record.branchIndex) {
			if (pendingToolCalls.size === 0) flush();
			nextTurnNumber += archiveAnchors[anchorCursor]!.skippedTurns;
			anchorCursor++;
		}
		const message = record.message as Record<string, unknown>;
		if (isPinnedRecord(record)) {
			// A pinned fold-barrier marker stands alone as its own 1-entry TurnUnit whenever no tool call
			// is mid-flight, so subsequent turns fold freely without inheriting the pin's immutability.
			if (pendingToolCalls.size === 0) {
				flush();
				current.push(record);
				flush();
				continue;
			}
			current.push(record);
			continue;
		}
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
		} else if (record.role === "custom" && record.customType === AUTOBIO_NUDGE_CUSTOM_TYPE) {
			// Persisted step-boundary aside stays inside the active open turn unit rather than splitting it.
		} else if (hasReply && pendingToolCalls.size === 0) {
			flush();
		}
		current.push(record);
	}
	flush();
	return turns;
}

/**
 * Prices the host's injected native compaction summary message (including snapcompact archive blocks,
 * resolved blob images under the model's frame budget, retained user prompts, and provider payloads)
 * by delegating to `buildSessionContext` with the same options the host uses.
 */
function estimateCompactionSummaryTokens(
	branch: readonly BranchEntryLike[],
	compactionEntry: (Record<string, unknown> & BranchEntryLike) | undefined,
	model?: Model<Api>,
	options?: SnapshotBuildOptions,
): number {
	if (!compactionEntry) return 0;
	try {
		const inlineBudget = model ? resolveInlineImageByteBudget(model, reachesBudgetedHost(model)) : undefined;
		const maxFrameDataBytes =
			options?.maxFrameDataBytes ?? (inlineBudget === undefined ? undefined : Math.floor(inlineBudget / 2));
		const ctxOptions: BuildSessionContextOptions = {
			...(model ? { model } : {}),
			...(options?.resolveFrameData ? { resolveFrameData: options.resolveFrameData } : {}),
			...(maxFrameDataBytes !== undefined ? { maxFrameDataBytes } : {}),
			...(options?.retainedMessageTokenBudget !== undefined
				? { retainedMessageTokenBudget: options.retainedMessageTokenBudget }
				: {}),
		};
		let built: { messages: AgentMessage[] };
		if (options?.buildSessionContext) {
			built = options.buildSessionContext(ctxOptions);
		} else {
			const linked = branch.map((entry, idx) => {
				const raw = entry as unknown as Record<string, unknown>;
				if ("parentId" in raw) return entry as unknown as SessionEntry;
				return { ...raw, parentId: idx === 0 ? null : branch[idx - 1]!.id } as unknown as SessionEntry;
			});
			built = buildSessionContext(linked, linked.at(-1)?.id ?? null, undefined, ctxOptions);
		}
		const summaryMsg = built.messages.find(msg => msg.role === "compactionSummary");
		if (summaryMsg) return estimateMessageTokens(summaryMsg, model);
	} catch {
		// Minimal or synthetic test entries without full SessionEntry fields fall back below.
	}
	if (typeof compactionEntry.summary === "string" && compactionEntry.summary.length > 0) {
		return estimateMessageTokens(
			{
				role: "compactionSummary",
				summary: compactionEntry.summary,
				tokensBefore: typeof compactionEntry.tokensBefore === "number" ? compactionEntry.tokensBefore : 0,
				timestamp: entryTime(compactionEntry),
			},
			model,
		);
	}
	return 0;
}

export function buildActiveBranchSnapshot(
	branch: readonly BranchEntryLike[],
	model?: Model<Api>,
	options?: SnapshotBuildOptions,
): ActiveBranchSnapshot {
	const detected = findActiveStart(branch, model);
	const explicitStartIndex =
		options?.activeStartEntryId !== undefined
			? branch.findIndex(entry => entry.id === options.activeStartEntryId)
			: -1;
	const activeStartIndex = explicitStartIndex >= 0 ? explicitStartIndex : detected.activeStartIndex;
	const { boundaryReason, boundaryEntryId, compactionIndex, compactionEntry, resetIndex } =
		explicitStartIndex >= 0
			? { boundaryReason: undefined, boundaryEntryId: undefined, compactionIndex: -1, compactionEntry: undefined, resetIndex: explicitStartIndex - 1 }
			: detected;
	let compactionSummaryTokens = estimateCompactionSummaryTokens(branch, compactionEntry, model, options);
	const entryIndexById = new Map<string, number>();
	const records: BranchMessageRecord[] = [];
	const archiveAnchors: ArchiveAnchorRecord[] = [];
	const modelBranch = options?.modelBranch ?? branch;
	for (let i = activeStartIndex; i < branch.length; i++) {
		const entry = branch[i]!;
		entryIndexById.set(entry.id, i);
		const rawEntry = entry as unknown as Record<string, unknown>;
		if (rawEntry.type === "custom" && rawEntry.customType === ARCHIVE_ANCHOR_ENTRY_TYPE) {
			const parsedAnchor = parseArchiveAnchorData(rawEntry.data);
			if (parsedAnchor) {
				archiveAnchors.push({ entryId: entry.id, branchIndex: i, ...parsedAnchor });
			}
			continue;
		}
		// The journal alone decides which entries are records and how they group into turns, so numbering is
		// the same live, rolled over and archived. The model view only changes what a record says and costs.
		const replay = entryMessage(entry, branch[i + 1]);
		if (!replay) continue;
		const original = replay.message as Record<string, unknown>;
		const modelEntry = modelBranch[i]!;
		const projected = modelEntry === entry ? replay : entryMessage(modelEntry, modelBranch[i + 1]);
		const message = (projected?.message ??
			(modelEntry.type === "message"
				? (modelEntry as unknown as Record<string, unknown>).message
				: { ...original, content: "", excludeFromContext: true })) as Record<string, unknown>;
		const pricedMessage =
			model && omitsQuotedThinking(model) && isUnfilteredRetrievalToolResult(message)
				? projectToolResultMessage(message, true)
				: message;
		records.push({
			entryId: entry.id,
			branchIndex: i,
			...replay,
			message,
			...(message === original ? {} : { rawMessage: original }),
			...(projected ? {} : { suppressed: true }),
			estimatedTokens: estimateMessageTokens(pricedMessage, model),
			toolsUsed: toolCallNames(original),
			plainText: extractPlainText(original),
		});
	}
	const turns = groupTurnUnits(records, archiveAnchors);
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
	const resolvedState = state ?? createEmptyAutobioState();
	if (compactionSummaryTokens === 0 && compactionIndex < 0 && resolvedState.inheritedCompactionSummary) {
		const rawSummary = resolvedState.inheritedCompactionSummary.summary;
		const summary = model && omitsQuotedThinking(model) ? stripSnapcompactThinking(stripLeadingThinkTags(rawSummary)) : rawSummary;
		compactionSummaryTokens = estimateMessageTokens(
			{
				role: "compactionSummary",
				summary,
				tokensBefore: resolvedState.inheritedCompactionSummary.tokensBefore,
				timestamp: resolvedState.inheritedCompactionSummary.timestamp,
			},
			model,
		);
	}

	return {
		activeStartIndex,
		boundaryReason,
		boundaryEntryId,
		compactionIndex,
		compactionSummaryTokens,
		entryIndexById,
		leafEntryId: branch.length > 0 ? branch[branch.length - 1]!.id : null,
		records,
		turns,
		turnByEntryId,
		state: resolvedState,
		sessionConfigEntry,
		...(archiveAnchors.length > 0 ? { archiveAnchors } : {}),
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
	model?: Model<Api>,
): PartitionPlan {
	const { turns, entryIndexById } = snapshot;
	const indexOf = (entryId: string) => entryIndexById.get(entryId) ?? -1;
	const lastSegment = state.segments[state.segments.length - 1];
	const foldedEndIndex = lastSegment ? segmentBranchEnd(lastSegment, entryIndexById) : -1;
	const lockedHeadEndIndex = state.headEndEntryId === null ? -1 : indexOf(state.headEndEntryId);
	const coveredEndIndex = Math.max(foldedEndIndex, lockedHeadEndIndex);

	// First turn after both the locked Head and the newest existing segment.
	let firstFree = 0;
	while (firstFree < turns.length && indexOf(turns[firstFree]!.endEntryId) <= coveredEndIndex) firstFree++;

	// Collect the verbatim Tail walking backward from the end, skipping pinned barriers so pins stay in
	// `pinnedTurns` rather than eating Tail budget or trapping pre-pin turns in the Tail forever.
	let tailStart = turns.length;
	let tailTokens = 0;
	let tailCount = 0;
	for (let i = turns.length - 1; i >= firstFree; i--) {
		const candidate = turns[i]!;
		if (candidate.pinned) continue;
		if (tailCount > 0 && tailTokens + candidate.estimatedTokens > budgets.tailTargetTokens) break;
		tailTokens += candidate.estimatedTokens;
		tailCount++;
		tailStart = i;
	}

	let headEndEntryId = state.headEndEntryId;
	let headCount = 0;
	if (headEndEntryId !== null) {
		while (headCount < turns.length && indexOf(turns[headCount]!.endEntryId) <= lockedHeadEndIndex) headCount++;
	} else if (state.segments.length === 0 && budgets.headConvTargetTokens > 0) {
		let tokens = 0;
		while (
			headCount < tailStart &&
			!turns[headCount]!.pinned &&
			tokens + turns[headCount]!.estimatedTokens <= budgets.headConvTargetTokens
		) {
			tokens += turns[headCount]!.estimatedTokens;
			headCount++;
		}
		if (headCount > 0) headEndEntryId = turns[headCount - 1]!.endEntryId;
	}

	const coveredBySegment = new Set<number>();
	let segCursor = 0;
	for (let i = headCount; i < turns.length && segCursor < state.segments.length; i++) {
		const tStart = indexOf(turns[i]!.startEntryId);
		const tEnd = indexOf(turns[i]!.endEntryId);
		while (
			segCursor < state.segments.length &&
			(state.segments[segCursor]!.archived || segmentBranchEnd(state.segments[segCursor]!, entryIndexById) < tStart)
		) {
			segCursor++;
		}
		const seg = state.segments[segCursor];
		if (!seg || seg.archived) break;
		const sStart = indexOf(seg.startEntryId);
		const sEnd = indexOf(seg.endEntryId);
		if (tStart >= sStart && tEnd <= sEnd) coveredBySegment.add(i);
	}

	const headTurns = turns.slice(0, headCount);
	const pinnedTurns: TurnUnit[] = [];
	const retainedVerbatimTurns: TurnUnit[] = [];
	const unfoldedMiddleRuns: TurnUnit[][] = [];
	let activeRun: TurnUnit[] = [];
	const flushRun = (): void => {
		if (activeRun.length > 0) {
			unfoldedMiddleRuns.push(activeRun);
			activeRun = [];
		}
	};
	const tailTurns: TurnUnit[] = [];
	const foldableStart = Math.max(firstFree, headCount);
	for (let i = headCount; i < turns.length; i++) {
		if (coveredBySegment.has(i)) {
			flushRun();
			continue;
		}
		const turn = turns[i]!;
		if (turn.pinned) {
			flushRun();
			pinnedTurns.push(turn);
			continue;
		}
		if (i >= tailStart) {
			flushRun();
			tailTurns.push(turn);
		} else if (i >= foldableStart) {
			// Split Stage 1 runs across unrepresented global-turn gaps (e.g. a summaryless archive
			// anchor left by `reset-state --drop-archived`) so one segment never spans missing turns.
			if (activeRun.length > 0 && turn.turn !== activeRun[activeRun.length - 1]!.turn + 1) {
				flushRun();
			}
			activeRun.push(turn);
		} else {
			flushRun();
			retainedVerbatimTurns.push(turn);
		}
	}
	flushRun();

	const unfoldedMiddleTurns = unfoldedMiddleRuns.flat();
	const sumTokens = (units: readonly TurnUnit[]) => units.reduce((sum, unit) => sum + unit.estimatedTokens, 0);
	const headTokens = sumTokens(headTurns);
	const middleSegmentTokens = state.segments.reduce(
		(sum, segment) => sum + (model ? estimateMemorySegmentTokens(segment, model) : segment.summaryTokens),
		0,
	);
	const pinnedTokens = sumTokens(pinnedTurns);
	const retainedVerbatimTokens = sumTokens(retainedVerbatimTurns);
	const unfoldedMiddleTokens = sumTokens(unfoldedMiddleTurns);
	return {
		headTurns,
		headEndEntryId,
		existingSegments: state.segments,
		pinnedTurns,
		unfoldedMiddleRuns,
		unfoldedMiddleTurns,
		retainedVerbatimTurns,
		tailTurns,
		headTokens,
		middleSegmentTokens,
		pinnedTokens,
		retainedVerbatimTokens,
		unfoldedMiddleTokens,
		tailTokens,
		totalMessageTokens:
			headTokens + middleSegmentTokens + pinnedTokens + retainedVerbatimTokens + unfoldedMiddleTokens + tailTokens,
	};
}

/**
 * Total tokens occupied by non-foldable turns after the locked Head: pinned fold barriers plus any
 * tiny pre-pin verbatim gaps already skipped behind a later folded segment. Reserved alongside Head
 * overhead in `computeEffectiveBudgets` so repeated gaps cannot silently overflow the fold target.
 */
export function computeNonFoldableTokens(snapshot: ActiveBranchSnapshot, state: AutobioStateV1 = snapshot.state): number {
	const { turns, entryIndexById } = snapshot;
	const indexOf = (entryId: string) => entryIndexById.get(entryId) ?? -1;
	const lockedHeadEndIndex = state.headEndEntryId === null ? -1 : indexOf(state.headEndEntryId);
	const lastSegment = state.segments[state.segments.length - 1];
	const foldedEndIndex = lastSegment ? segmentBranchEnd(lastSegment, entryIndexById) : -1;
	let total = 0;
	let segCursor = 0;
	for (const turn of turns) {
		const tStart = indexOf(turn.startEntryId);
		const tEnd = indexOf(turn.endEntryId);
		if (lockedHeadEndIndex >= 0 && tEnd <= lockedHeadEndIndex) continue;
		if (turn.pinned) {
			total += turn.estimatedTokens;
			continue;
		}
		if (foldedEndIndex < 0 || tEnd > foldedEndIndex) continue;
		while (
			segCursor < state.segments.length &&
			(state.segments[segCursor]!.archived || segmentBranchEnd(state.segments[segCursor]!, entryIndexById) < tStart)
		) {
			segCursor++;
		}
		const seg = state.segments[segCursor];
		const covered = seg !== undefined && !seg.archived && tStart >= indexOf(seg.startEntryId) && tEnd <= indexOf(seg.endEntryId);
		if (!covered) total += turn.estimatedTokens;
	}
	return total;
}

export interface FixedOverheadBreakdown {
	total: number;
	systemPromptTokens: number;
	toolSchemaTokens: number;
}

export interface CompiledContextMeasurement {
	/** Authoritative compiled context tokens for the next request (provider-anchored when valid, else tokenizer). */
	compiledTokens: number;
	/** Local tokenizer-only sum of fixed overhead + compiled messages (after pre-change reasoning scrub). */
	localCompiledTokens: number;
	/** Whether `compiledTokens` is anchored to a post-rewrite provider usage report or purely tokenizer-estimated. */
	tokenSource: ContextTokenSource;
	/** Provider-anchored compiled context size, when a valid post-rewrite anchor exists. */
	providerAnchoredTokens?: number;
	/** Entry ID of the anchoring assistant message, when anchored. */
	anchorEntryId?: string;
	/** Total local tokens removed by pre-change reasoning scrubbing across locked Head + pinned + verbatim turns. */
	scrubbedPreChangeTokens: number;
	/** Portion removed from locked Head opening turns (`branchIndex <= headEndIdx`). */
	scrubbedHeadTokens: number;
	/** Portion removed from pinned turns after locked Head (e.g. an assistant inside a mid-exchange pinned turn). */
	scrubbedPinnedTokens: number;
	/** Portion removed from unfolded Middle / Tail / retained verbatim turns. */
	scrubbedVerbatimTokens: number;
}

function isoDay(timestamp: number): string | undefined {
	return Number.isFinite(timestamp) && timestamp > 0 ? new Date(timestamp).toISOString().slice(0, 10) : undefined;
}

/**
 * The text a folded segment shows the model: a one-line provenance header, a note on where the
 * verbatim history went, then the summary untouched. Deterministic, so the block is byte-stable
 * across requests.
 */
export function renderMemorySegmentText(segment: FoldSegment, options?: { omitThinking?: boolean }): string {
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
	const body = options?.omitThinking
		? stripSnapcompactThinking(stripLeadingThinkTags(segment.summary)).trim()
		: segment.summary.trim();
	return `[${header.join(" · ")}]
(First-person recollection authored by your same model; verbatim history remains accessible via autobio_search / autobio_read / autobio_scout.)

${body}`;
}

const segmentTokensByModel = new WeakMap<FoldSegment, WeakMap<Model<Api>, number>>();
const defaultSegmentTokens = new WeakMap<FoldSegment, number>();

/** Token cost of the memory segment as it sits in the compiled context, framing included; cached per segment & model. */
export function estimateMemorySegmentTokens(segment: FoldSegment, model?: Model<Api>): number {
	if (model) {
		const byModel = segmentTokensByModel.get(segment);
		const cached = byModel?.get(model);
		if (cached !== undefined) return cached;
		const tokens = estimateMessageTokens(
			{ role: "user", content: renderMemorySegmentText(segment, { omitThinking: omitsQuotedThinking(model) }), timestamp: 0 },
			model,
		);
		if (byModel) byModel.set(model, tokens);
		else segmentTokensByModel.set(segment, new WeakMap([[model, tokens]]));
		return tokens;
	}
	const cached = defaultSegmentTokens.get(segment);
	if (cached !== undefined) return cached;
	const tokens = estimateMessageTokens({ role: "user", content: renderMemorySegmentText(segment), timestamp: 0 });
	defaultSegmentTokens.set(segment, tokens);
	return tokens;
}

export const SIGNED_THINKING_APIS: Readonly<Record<string, true>> = {
	"anthropic-messages": true,
	"bedrock-converse-stream": true,
	"google-generative-ai": true,
	"google-vertex": true,
	"google-interactions": true,
};
export const RESPONSES_APIS: Readonly<Record<string, true>> = {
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
 * Shared by `compileContextView` (`align.ts`) and `measureCompiledContext` so local token accounting
 * prices the exact projected wire assistant rather than an approximation.
 *
 * Returns `message` itself when it carries none of that, and undefined when nothing visible remains.
 */
export function scrubPreChangeAssistant(
	message: AssistantMessage,
	model: Model<Api> | undefined,
): AssistantMessage | undefined {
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
	const payloadType: string | undefined = payload?.type;
	let nextPayload = payload;
	if (payload?.type === "openaiResponsesHistory" && responses) {
		const floorOnly: OpenAIResponsesHistoryPayload = {
			type: "openaiResponsesHistory",
			provider: payload.provider,
			dt: true,
			items: [],
			encryptedReasoningFloor: true,
		};
		nextPayload = payload.encryptedReasoningFloor === true ? floorOnly : undefined;
	} else if (payloadType === "geminiNativeContent" && content !== message.content) {
		// Legacy transcripts on disk may still carry removed `geminiNativeContent` payloads.
		nextPayload = undefined;
	}

	if (content === message.content && nextPayload === payload) return message;
	if (content.length === 0) return undefined;
	const scrubbed: AssistantMessage = { ...message, content };
	if (nextPayload === undefined) delete scrubbed.providerPayload;
	else scrubbed.providerPayload = nextPayload;
	return scrubbed;
}

/** Whether the host's Responses encoder reads this turn as the encrypted-reasoning floor. */
export function carriesReasoningFloor(message: AgentMessage | undefined): boolean {
	if (message?.role !== "assistant") return false;
	const payload = message.providerPayload;
	return payload?.type === "openaiResponsesHistory" && payload.encryptedReasoningFloor === true;
}

/**
 * What the host's encoder does to a Responses turn that precedes the floor: no reasoning item
 * embedded in a thinking signature, no encrypted reasoning among its native items.
 */
export function dropEncryptedResponsesReasoning(message: AssistantMessage): AssistantMessage {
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

const kOpenLoopSourceIndex = Symbol("omp-autobio.openLoopSourceIndex");

interface TaggedWireMessage {
	[kOpenLoopSourceIndex]?: number;
}

function normalizeModelForWire(
	model: Model<Api> | undefined,
	messages: readonly AgentMessage[],
): Model<Api> {
	if (model && model.compat && Array.isArray(model.input)) return model;
	let fallbackApi: Api = model?.api ?? "anthropic-messages";
	let fallbackProvider = model?.provider ?? "anthropic";
	let fallbackId = model?.id ?? "claude";
	if (!model) {
		for (let i = messages.length - 1; i >= 0; i--) {
			const msg = messages[i];
			if (isRecord(msg) && msg.role === "assistant" && typeof msg.api === "string") {
				fallbackApi = msg.api as Api;
				if (typeof msg.provider === "string") fallbackProvider = msg.provider;
				if (typeof msg.model === "string") fallbackId = msg.model;
				break;
			}
		}
	}
	return {
		id: fallbackId,
		name: fallbackId,
		api: fallbackApi,
		provider: fallbackProvider,
		baseUrl: "",
		reasoning: true,
		input: ["text", "image"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 200_000,
		maxTokens: 8_192,
		...model,
		compat: {
			supportsMidConversationSystem: fallbackApi === "anthropic-messages",
			supportsDeveloperRole: fallbackApi === "openai-completions",
			...(model?.compat ?? {}),
		} as Model<Api>["compat"],
	} as Model<Api>;
}

function isWireVisibleMessage(message: Message): boolean {
	if (message.role === "toolResult") return true;
	if (message.role === "assistant") {
		const payload = isRecord(message.providerPayload) ? message.providerPayload : undefined;
		if (payload?.type === "openaiResponsesHistory" && Array.isArray(payload.items) && payload.items.length > 0) {
			return true;
		}
		if (payload?.type === "anthropicCompaction") return true;
		if (!Array.isArray(message.content) || message.content.length === 0) return false;
		for (const block of message.content) {
			if (!isRecord(block)) continue;
			if (block.type === "text") {
				if (typeof block.text === "string" && block.text.trim().length > 0) return true;
			} else if (block.type === "thinking") {
				if (
					(typeof block.thinking === "string" && block.thinking.trim().length > 0) ||
					(typeof block.thinkingSignature === "string" && block.thinkingSignature.trim().length > 0)
				) {
					return true;
				}
			} else {
				return true;
			}
		}
		return false;
	}
	if (message.role !== "user" && message.role !== "developer") return false;
	const payload = isRecord(message.providerPayload) ? message.providerPayload : undefined;
	if (payload?.type === "openaiResponsesHistory" && Array.isArray(payload.items) && payload.items.length > 0) {
		return true;
	}
	if (hasAnthropicMessageControls(message)) return true;
	if (typeof message.content === "string") return message.content.trim().length > 0;
	if (Array.isArray(message.content)) {
		return message.content.some(
			block => isRecord(block) && (block.type !== "text" || (typeof block.text === "string" && block.text.trim().length > 0)),
		);
	}
	return false;
}

function isGoogleApi(api: Api): boolean {
	return (
		api === "google-generative-ai" ||
		api === "google-gemini-cli" ||
		api === "google-vertex" ||
		api === "google-antigravity"
	);
}

const COMPLETIONS_AUDIO_MIME_TYPES: Readonly<Record<string, true>> = {
	"audio/wav": true,
	"audio/x-wav": true,
	"audio/wave": true,
	"audio/mpeg": true,
	"audio/mp3": true,
};

/**
 * Whether encoding `message` on `model` hoists a synthetic trailing `role: "user"` media carrier
 * after its contiguous `toolResult` batch:
 * - OpenAI Completions (`openai-completions.ts:2731-2765,3205-3284`): images when vision is supported
 *   (`input` includes `"image"` and `compat.stripImageInput !== true`), and WAV/MP3 audio when `input`
 *   includes `"audio"` (even on non-vision models; unsupported MIME types emit inline placeholder text).
 * - OpenAI Responses / Azure Responses / Codex Responses (`openai-shared.ts:2594-2598,3260-3325`;
 *   `openai-codex-responses.ts:4515-4519,4655-4673`): audio when `input` includes `"audio"`, and video
 *   references when `compat.supportsVideoRead === true` (images ride natively inside `function_call_output`).
 * - Gemini (`google-shared.ts:356-408`): images when `input` includes `"image"` and
 *   `compat.multimodalFunctionResponse !== true`.
 */
function toolResultHoistsUserMediaTurn(message: Message, model: Model<Api>): boolean {
	if (message.role !== "toolResult" || !Array.isArray(message.content)) return false;
	const supportsImages = Array.isArray(model.input) && model.input.includes("image");
	const supportsAudio = Array.isArray(model.input) && model.input.includes("audio");
	if (model.api === "openai-completions") {
		const visionSupported =
			supportsImages &&
			!(model.compat !== undefined && "stripImageInput" in model.compat && model.compat.stripImageInput === true);
		for (const block of message.content) {
			if (!isRecord(block)) continue;
			if (visionSupported && block.type === "image") return true;
			if (
				supportsAudio &&
				block.type === "audio" &&
				typeof block.mimeType === "string" &&
				Object.hasOwn(COMPLETIONS_AUDIO_MIME_TYPES, block.mimeType.toLowerCase())
			) {
				return true;
			}
		}
		return false;
	}
	if (Object.hasOwn(RESPONSES_APIS, model.api)) {
		const meta = (message as { providerMetadata?: unknown }).providerMetadata;
		if (isRecord(meta) && (meta.type === "video_metadata" || meta.type === "video_read")) return false;
		const supportsVideoRead =
			model.compat !== undefined && "supportsVideoRead" in model.compat && model.compat.supportsVideoRead === true;
		for (const block of message.content) {
			if (!isRecord(block)) continue;
			if (supportsAudio && block.type === "audio") return true;
			if (supportsVideoRead && block.type === "video") return true;
		}
		return false;
	}
	if (isGoogleApi(model.api)) {
		const multimodal =
			model.compat !== undefined &&
			"multimodalFunctionResponse" in model.compat &&
			model.compat.multimodalFunctionResponse === true;
		if (!supportsImages || multimodal) return false;
		return message.content.some(block => isRecord(block) && block.type === "image");
	}
	return false;
}

/**
 * Returns the exact set of source indices in `messages` belonging to surviving assistants in the
 * currently open wire tool loop. Assistants in this set keep their bound reasoning; assistants NOT
 * in this set belong to closed turns and are eligible for pre-change scrubbing.
 *
 * Runs the host's own conversion, replay-policy filtering, and `transformMessages` repair pass
 * (`convertMessagesForContextView` -> `transformMessages`), drops wire-invisible empty records,
 * expands post-encoding hoisted user media carriers (OpenAI Completions images/WAV/MP3 audio,
 * OpenAI/Azure/Codex Responses audio/video, and Gemini `multimodalFunctionResponse: false` images),
 * and applies the active provider's exact turn-boundary rules:
 * - Anthropic (`anthropic-messages`): mirrors `encodeAnthropicMessages` right-to-left `developer` ->
 *   `system` upgrade (`attribution !== "user" || hasAnthropicMessageControls`, neighbor & content
 *   compatibility, `supportsMidConversationSystem`).
 * - OpenAI Completions (`openai-completions`): only string-content `developer` preserves the
 *   `developer` role when `compat.supportsDeveloperRole` is true; array-content `developer` (including
 *   converted `custom_message`s) emits as wire `user` (`openai-completions.ts:2816–2825,2861–2865`).
 * - Codex (`openai-codex-responses`), Gemini, generic OpenAI Responses, Bedrock, and completions
 *   without `supportsDeveloperRole`: `developer` starts a new turn (`isCodexWithinTurnContinuation`
 *   skips only `toolResult`; Gemini/generic Responses emit `developer` as `user`), closing the loop
 *   unless `foldUserAfterToolResult` merged it into the preceding `toolResult` inside `transformMessages`.
 */
export function findOpenLoopAssistantIndices(
	messages: readonly AgentMessage[],
	options?: {
		model?: Model<Api>;
		isFolded?: (index: number) => boolean;
		declaredToolNames?: ReadonlySet<string>;
	},
): ReadonlySet<number> {
	if (messages.length === 0) return new Set();
	const isFolded = options?.isFolded;
	const prepared: AgentMessage[] = new Array(messages.length);
	for (let i = 0; i < messages.length; i++) {
		const original = messages[i]!;
		if (isFolded?.(i)) {
			const ts = isRecord(original) && typeof original.timestamp === "number" ? original.timestamp : 0;
			prepared[i] = { role: "user", content: "[folded]", timestamp: ts };
		} else {
			prepared[i] = original;
		}
	}
	const effectiveModel = normalizeModelForWire(options?.model, prepared);
	const converted = convertMessagesForContextView(prepared, effectiveModel);
	const tagged: Message[] = converted.map(item =>
		Object.assign({ ...item.message }, { [kOpenLoopSourceIndex]: item.sourceIndex }),
	);
	const normalizeId = effectiveModel.api === "anthropic-messages" ? (id: string) => normalizeToolCallId(id) : undefined;
	const transformed = transformMessages(tagged, effectiveModel, normalizeId, {
		declaredToolNames: effectiveModel.api === "openai-completions" ? options?.declaredToolNames : undefined,
	});
	const wire = transformed.filter(isWireVisibleMessage);
	if (wire.length === 0) return new Set();

	type WireRole = "assistant" | "toolResult" | "user" | "system_aside";
	interface WireSlot {
		role: WireRole;
		msg?: Message;
		sourceIndex?: number;
	}

	const slots: WireSlot[] = [];
	let pendingHoistedToolMedia = false;
	for (const msg of wire) {
		if (msg.role !== "toolResult" && pendingHoistedToolMedia) {
			slots.push({ role: "user" });
			pendingHoistedToolMedia = false;
		}
		if (msg.role === "assistant") {
			const src = (msg as TaggedWireMessage)[kOpenLoopSourceIndex];
			slots.push({ role: "assistant", msg, sourceIndex: src });
		} else if (msg.role === "toolResult") {
			slots.push({ role: "toolResult", msg });
			if (toolResultHoistsUserMediaTurn(msg, effectiveModel)) pendingHoistedToolMedia = true;
		} else {
			slots.push({ role: "user", msg });
		}
	}
	if (pendingHoistedToolMedia) slots.push({ role: "user" });

	if (effectiveModel.api === "anthropic-messages") {
		const slotRoles: Array<"user" | "assistant" | "system"> = slots.map(slot =>
			slot.role === "assistant" ? "assistant" : "user",
		);
		const devCandidates: number[] = [];
		for (let i = 0; i < slots.length; i++) {
			const msg = slots[i]!.msg;
			if (!msg || msg.role !== "developer") continue;
			if (msg.attribution !== "user" || hasAnthropicMessageControls(msg)) devCandidates.push(i);
		}
		if (
			devCandidates.length > 0 &&
			effectiveModel.compat !== undefined &&
			"supportsMidConversationSystem" in effectiveModel.compat &&
			effectiveModel.compat.supportsMidConversationSystem === true
		) {
			for (const idx of devCandidates.toReversed()) {
				const msg = slots[idx]!.msg;
				if (!msg || msg.role !== "developer") continue;
				const payload = msg.providerPayload?.type === "anthropicMessage" ? msg.providerPayload : undefined;
				const followsUser = slotRoles[idx - 1] === "user";
				const lastOrBeforeAssistant = idx + 1 >= slots.length || slotRoles[idx + 1] === "assistant";
				const content = msg.content;
				const systemCompatible =
					typeof content === "string" ||
					(Array.isArray(content) &&
						content.every(block => {
							if (!isRecord(block)) return false;
							const kind: unknown = block.type;
							return kind === "text" || kind === "tool_addition" || kind === "tool_removal";
						}));
				const effortOnly = payload?.effort !== undefined && Array.isArray(content) && content.length === 0;
				if (!((followsUser && lastOrBeforeAssistant && systemCompatible) || effortOnly)) continue;
				slotRoles[idx] = "system";
				slots[idx]!.role = "system_aside";
			}
		}
	} else if (
		effectiveModel.api === "openai-completions" &&
		effectiveModel.compat !== undefined &&
		"supportsDeveloperRole" in effectiveModel.compat &&
		effectiveModel.compat.supportsDeveloperRole === true
	) {
		// openai-completions.ts:2816–2825,2861–2865 only preserves `role: "developer"` for string content;
		// array content (including converted custom messages) is emitted as `role: "user"`.
		for (const slot of slots) {
			if (slot.msg?.role === "developer" && typeof slot.msg.content === "string") {
				slot.role = "system_aside";
			}
		}
	}

	let cursor = slots.length - 1;
	while (cursor >= 0 && slots[cursor]!.role === "system_aside") cursor--;
	if (cursor < 0 || slots[cursor]!.role !== "toolResult") return new Set();

	const open = new Set<number>();
	let sawToolResult = true;
	while (cursor >= 0) {
		const slot = slots[cursor]!;
		if (slot.role === "toolResult") {
			sawToolResult = true;
			cursor--;
			continue;
		}
		if (slot.role === "system_aside") {
			let prev = cursor - 1;
			while (prev >= 0 && slots[prev]!.role === "system_aside") prev--;
			if (prev >= 0 && slots[prev]!.role === "toolResult") {
				sawToolResult = true;
				cursor = prev;
				continue;
			}
			break;
		}
		if (slot.role === "assistant") {
			if (!sawToolResult) break;
			if (typeof slot.sourceIndex === "number") open.add(slot.sourceIndex);
			sawToolResult = false;
			cursor--;
			continue;
		}
		break;
	}
	return open;
}

function matchesAnchorModel(assistant: AssistantMessage, model: Model<Api> | undefined): boolean {
	if (!model) return true;
	return assistant.provider === model.provider && assistant.model === model.id && assistant.api === model.api;
}

/**
 * Detects a thinking-loop cut+continuation reply whose `usage` sums two attempts (`pi-ai/utils/thinking-loop.ts`
 * `foldCut` / `addUsage`) without a single-request `contextTokens` field.
 */
function looksLikeMultiAttemptUsage(
	assistant: AssistantMessage,
	providerBase: number,
	hasContextTokens: boolean,
	model: Model<Api> | undefined,
): boolean {
	if (hasContextTokens) return false;
	// A single accepted prompt cannot exceed the model's own context window; summed spend from two attempts can.
	if (model?.contextWindow && model.contextWindow > 0 && providerBase > model.contextWindow) return true;
	// `foldCut` prepends an unsigned `thinking` block from the cut attempt ahead of the continuation's content.
	if (Object.hasOwn(SIGNED_THINKING_APIS, assistant.api) && Array.isArray(assistant.content) && assistant.content.length >= 2) {
		const first = assistant.content[0];
		const second = assistant.content[1];
		if (
			first?.type === "thinking" &&
			!first.thinkingSignature &&
			second?.type === "thinking" &&
			typeof second.thinkingSignature === "string" &&
			second.thinkingSignature.length > 0
		) {
			return true;
		}
	}
	return false;
}

/**
 * Estimates a projected (post-scrub) assistant message: drops Responses `usage.reasoningTokens`
 * when its payload was stripped, and omits unsigned thinking blocks that a same-model Responses
 * encoder drops on the wire (matching `Tokenizer`'s 19.8.14 native Responses pricing).
 */
function estimateProjectedAssistantTokens(
	original: AssistantMessage,
	projected: AssistantMessage | undefined,
	model: Model<Api> | undefined,
): number {
	if (!projected) return 0;
	const responsesStripped =
		Object.hasOwn(RESPONSES_APIS, original.api) &&
		projected !== original &&
		(projected.providerPayload === undefined ||
			(projected.providerPayload.type === "openaiResponsesHistory" &&
				(!Array.isArray(projected.providerPayload.items) ||
					!projected.providerPayload.items.some(item => item.type === "reasoning" && typeof item.encrypted_content === "string"))));
	if (responsesStripped) {
		const compat: unknown = model?.compat;
		const synthesizesThinking =
			isRecord(compat) &&
			(compat.requiresReasoningContentForAllAssistantTurns === true ||
				(compat.requiresReasoningContentForToolCalls === true &&
					projected.content.some(block => block.type === "toolCall")));
		const dropsUnsignedThinking =
			model !== undefined &&
			Object.hasOwn(RESPONSES_APIS, model.api) &&
			original.api === model.api &&
			original.provider === model.provider &&
			original.model === model.id &&
			!synthesizesThinking;
		const content =
			dropsUnsignedThinking && projected.content.some(block => block.type === "thinking" && !block.thinkingSignature)
				? projected.content.filter(block => !(block.type === "thinking" && !block.thinkingSignature))
				: projected.content;
		let usage = projected.usage;
		if (usage && usage.reasoningTokens) {
			const { reasoningTokens: _dropped, ...restUsage } = usage;
			usage = restUsage;
		}
		if (content !== projected.content || usage !== projected.usage) {
			return estimateMessageTokens({ ...projected, content, usage }, model);
		}
	}
	return estimateMessageTokens(projected, model);
}

export type HeadAnchorStatus = "matched" | "changed" | "inactive-prior";

/**
 * Computes the compiled context token count for the next request, combining:
 * 1. Local model-tokenizer accounting (fixed overhead + native compaction summary + compiled segments
 *    + verbatim turns minus the exact tokens removed by pre-change assistant scrubbing), and
 * 2. Provider-anchored accounting when a settled assistant turn exists STRICTLY AFTER the latest
 *    fold commit, Head/prefix change, anchor fence, native compaction, and folded segment on the
 *    same model/wire (and is not invalidated by a later tool-result prune, multi-attempt thinking-loop
 *    summing, an inactive-to-active transition, or an implausibly tiny proxy report).
 */
function projectPreChangeAssistants(
	records: readonly BranchMessageRecord[],
	folded: ReadonlySet<number>,
	prefixCommitIdx: number,
	foldCommitIdx: number,
	headEndIdx: number,
	openLoopAssistantIndices: ReadonlySet<number>,
	model: Model<Api> | undefined,
): (AgentMessage | undefined)[] {
	const kept: (AgentMessage | undefined)[] = new Array(records.length);
	for (let i = 0; i < records.length; i++) {
		const record = records[i]!;
		if (folded.has(record.branchIndex)) continue;
		const msg = record.message as AgentMessage;
		kept[i] = msg;
		if (record.role !== "assistant") continue;
		const preChange =
			record.branchIndex <= prefixCommitIdx ||
			(record.branchIndex <= foldCommitIdx && record.branchIndex > headEndIdx);
		if (!preChange || openLoopAssistantIndices.has(i)) continue;
		kept[i] = scrubPreChangeAssistant(msg as AssistantMessage, model);
	}
	let floorIndex = records.length - 1;
	while (floorIndex >= 0 && !carriesReasoningFloor(records[floorIndex]!.message as AgentMessage)) floorIndex--;
	if (floorIndex > 0 && !carriesReasoningFloor(kept[floorIndex])) {
		for (let i = 0; i < floorIndex; i++) {
			const msg = kept[i];
			if (msg?.role !== "assistant") continue;
			kept[i] = dropEncryptedResponsesReasoning(msg);
		}
	}
	return kept;
}

function sameProjectedMessage(a: AgentMessage | undefined, b: AgentMessage | undefined): boolean {
	if (a === b) return true;
	if (a === undefined || b === undefined) return false;
	return JSON.stringify(a) === JSON.stringify(b);
}

export function measureCompiledContext(
	snapshot: ActiveBranchSnapshot,
	plan: PartitionPlan,
	fixedOverhead: FixedOverheadBreakdown,
	model?: Model<Api>,
	options?: {
		/** Known final-request fixed overhead when `anchorEntryId` ran (for exact in-session deltas & anchor-time floor). */
		fixedOverheadAtAnchor?: (entryId: string) => FixedOverheadBreakdown | number | undefined;
		/**
		 * Relation between the live Foundation Head and the Head active on recent anchors:
		 * - `"matched"` (default): identical Head digest (or open loop locked to `#appliedHead`).
		 * - `"changed"`: idle with Autobio active where ONLY the Head text changed (profile edit / kernel upgrade);
		 *   keeps a provider anchor only when an exact signed fixed-overhead baseline exists AND no pre-anchor
		 *   assistant carries newly scrubbed reasoning that cannot be isolated from `providerBase`.
		 * - `"inactive-prior"`: prior turns ran without Autobio active (`lastSystemPromptDigest === null`);
		 *   disqualifies all older provider anchors.
		 */
		headStatus?: HeadAnchorStatus;
		/** Token count of the live Foundation Head block under `model` (paired with `state.lastHeadTokens` across restarts). */
		liveHeadTokens?: number;
		/** Upper bound on branchIndex for eligible anchors (excludes unvalidated in-flight replies before `turn_end`). */
		maxAnchorBranchIndex?: number;
		/** Active declared tool names for exact `transformMessages` tool-call sanitization parity. */
		declaredToolNames?: ReadonlySet<string>;
	},
): CompiledContextMeasurement {
	const { records, state, entryIndexById } = snapshot;
	const headStatus: HeadAnchorStatus = options?.headStatus ?? "matched";
	const indexOf = (entryId: string | null | undefined): number => (entryId ? (entryIndexById.get(entryId) ?? -1) : -1);
	const foldCommitIdx = indexOf(state.commitLeafEntryId);
	const prefixCommitIdx = indexOf(state.prefixCommitLeafEntryId);
	const anchorFenceIdx = indexOf(state.anchorFenceEntryId);
	const headEndIdx = indexOf(state.headEndEntryId);
	const displayHeadEndIdx = indexOf(plan.headEndEntryId);
	const lastSegment = state.segments[state.segments.length - 1];
	const lastSegmentEndIdx = lastSegment ? segmentBranchEnd(lastSegment, entryIndexById) : -1;
	const rewriteIdx = Math.max(
		foldCommitIdx,
		prefixCommitIdx,
		anchorFenceIdx,
		lastSegmentEndIdx,
		snapshot.compactionIndex,
	);

	const folded = new Set<number>();
	for (const seg of state.segments) {
		if (seg.archived) continue;
		const lo = indexOf(seg.startEntryId);
		const hi = indexOf(seg.endEntryId);
		if (lo >= 0 && hi >= lo) for (let b = lo; b <= hi; b++) folded.add(b);
	}

	// Exact local pre-change reasoning scrub projection mirroring `compileContextView` (`align.ts`).
	const leafIdx = indexOf(snapshot.leafEntryId);
	const effectivePrefixCommitIdx = headStatus === "changed" ? Math.max(prefixCommitIdx, leafIdx) : prefixCommitIdx;
	const needsAlreadyProjection = prefixCommitIdx >= 0 || foldCommitIdx >= 0 || state.segments.length > 0;
	const openLoopAssistants: ReadonlySet<number> = needsAlreadyProjection
		? findOpenLoopAssistantIndices(
				records.map(r => r.message as AgentMessage),
				{ model, isFolded: idx => folded.has(records[idx]!.branchIndex), declaredToolNames: options?.declaredToolNames },
			)
		: new Set();
	const alreadyKept: (AgentMessage | undefined)[] = needsAlreadyProjection
		? projectPreChangeAssistants(records, folded, prefixCommitIdx, foldCommitIdx, headEndIdx, openLoopAssistants, model)
		: records.map(r => (folded.has(r.branchIndex) ? undefined : (r.message as AgentMessage)));
	const projectedKept: (AgentMessage | undefined)[] =
		headStatus === "changed" && effectivePrefixCommitIdx >= 0
			? projectPreChangeAssistants(records, folded, effectivePrefixCommitIdx, foldCommitIdx, headEndIdx, new Set(), model)
			: alreadyKept;
	const pinnedBranchIndices = new Set<number>();
	for (const pinTurn of plan.pinnedTurns) {
		for (const entry of pinTurn.entries) pinnedBranchIndices.add(entry.branchIndex);
	}

	const omitThinking = omitsQuotedThinking(model);
	let scrubbedPreChangeTokens = 0;
	let scrubbedHeadTokens = 0;
	let scrubbedPinnedTokens = 0;
	let firstNewlyScrubbedIdx = -1;
	for (let i = 0; i < records.length; i++) {
		const record = records[i]!;
		if (folded.has(record.branchIndex)) continue;
		if (record.role === "toolResult" && omitThinking && isRecord(record.message) && isUnfilteredRetrievalToolResult(record.message)) {
			const projectedTokens = estimateMessageTokens(projectToolResultMessage(record.message, true), model);
			if (projectedTokens < record.estimatedTokens) {
				const removed = record.estimatedTokens - projectedTokens;
				scrubbedPreChangeTokens += removed;
				if (displayHeadEndIdx >= 0 && record.branchIndex <= displayHeadEndIdx) scrubbedHeadTokens += removed;
				else if (pinnedBranchIndices.has(record.branchIndex)) scrubbedPinnedTokens += removed;
			}
			continue;
		}
		if (record.role !== "assistant") continue;
		const projected = projectedKept[i] as AssistantMessage | undefined;
		if (headStatus === "changed" && firstNewlyScrubbedIdx < 0 && !sameProjectedMessage(alreadyKept[i], projected)) {
			firstNewlyScrubbedIdx = i;
		}
		if (projected === record.message) continue;
		const projectedTokens = estimateProjectedAssistantTokens(record.message as AssistantMessage, projected, model);
		if (projectedTokens < record.estimatedTokens) {
			const removed = record.estimatedTokens - projectedTokens;
			scrubbedPreChangeTokens += removed;
			if (displayHeadEndIdx >= 0 && record.branchIndex <= displayHeadEndIdx) scrubbedHeadTokens += removed;
			else if (pinnedBranchIndices.has(record.branchIndex)) scrubbedPinnedTokens += removed;
		}
	}
	const scrubbedVerbatimTokens = scrubbedPreChangeTokens - scrubbedHeadTokens - scrubbedPinnedTokens;
	const localCompiledTokens = Math.max(
		0,
		fixedOverhead.total + snapshot.compactionSummaryTokens + plan.totalMessageTokens - scrubbedPreChangeTokens,
	);

	// Find newest tool-result prune timestamp (a prune invalidates earlier provider usage anchors).
	let newestPrunedAt = Number.NEGATIVE_INFINITY;
	for (const record of records) {
		if (record.role === "toolResult" && isRecord(record.message) && typeof record.message.prunedAt === "number") {
			newestPrunedAt = Math.max(newestPrunedAt, record.message.prunedAt);
		}
	}
	if (headStatus === "inactive-prior") {
		return {
			compiledTokens: localCompiledTokens,
			localCompiledTokens,
			tokenSource: "tokenizer",
			scrubbedPreChangeTokens,
			scrubbedHeadTokens,
			scrubbedPinnedTokens,
			scrubbedVerbatimTokens,
		};
	}

	// Exact persisted Head delta across restarts: valid only when `state.lastHeadTokens` was computed by the active model.
	const activeModelKey = model ? `${model.provider}/${model.id}` : undefined;
	const persistedHeadTokens =
		typeof state.lastHeadTokens === "number" &&
		Number.isFinite(state.lastHeadTokens) &&
		state.lastHeadTokens >= 0 &&
		(activeModelKey === undefined || state.lastHeadModelKey === activeModelKey)
			? state.lastHeadTokens
			: undefined;
	const signedHeadDelta =
		headStatus === "changed" && persistedHeadTokens !== undefined && options?.liveHeadTokens !== undefined
			? options.liveHeadTokens - persistedHeadTokens
			: undefined;

	const maxAnchorIdx = options?.maxAnchorBranchIndex;
	for (let i = records.length - 1; i >= 0; i--) {
		const record = records[i]!;
		if (record.branchIndex <= rewriteIdx) break;
		if (maxAnchorIdx !== undefined && record.branchIndex > maxAnchorIdx) continue;
		if (record.role !== "assistant" || !isRecord(record.message)) continue;
		const candidate = record.message as unknown as AgentMessage;
		if (!isTranscriptUsageAnchor(candidate)) continue;
		if (!matchesAnchorModel(candidate, model)) continue;
		if (record.timestamp <= newestPrunedAt) continue;
		const ctxSnap = isRecord(candidate.contextSnapshot) ? candidate.contextSnapshot : undefined;
		const rawAnchorFixed = options?.fixedOverheadAtAnchor?.(record.entryId);
		const anchorFixed: FixedOverheadBreakdown | undefined =
			typeof rawAnchorFixed === "number"
				? {
						total: rawAnchorFixed,
						systemPromptTokens: Math.max(0, rawAnchorFixed - fixedOverhead.toolSchemaTokens),
						toolSchemaTokens: fixedOverhead.toolSchemaTokens,
					}
				: rawAnchorFixed;
		const snapNonMsg =
			typeof ctxSnap?.nonMessageTokens === "number" && Number.isFinite(ctxSnap.nonMessageTokens) && ctxSnap.nonMessageTokens >= 0
				? ctxSnap.nonMessageTokens
				: undefined;
		const snapToolSchemas =
			typeof ctxSnap?.toolSchemaTokens === "number" && Number.isFinite(ctxSnap.toolSchemaTokens) && ctxSnap.toolSchemaTokens >= 0
				? ctxSnap.toolSchemaTokens
				: undefined;
		// When the Head changed, require an exact signed baseline: in-session `anchorFixed`, or cross-restart
		// `contextSnapshot.nonMessageTokens` paired with persisted `state.lastHeadTokens` for the active model.
		if (headStatus === "changed" && anchorFixed === undefined && (snapNonMsg === undefined || signedHeadDelta === undefined)) {
			continue;
		}

		const snapPrompt =
			typeof ctxSnap?.promptTokens === "number" && Number.isFinite(ctxSnap.promptTokens) && ctxSnap.promptTokens > 0
				? ctxSnap.promptTokens
				: undefined;
		const rewriteRemoved =
			typeof ctxSnap?.historyRewriteTokensRemoved === "number" &&
			Number.isFinite(ctxSnap.historyRewriteTokensRemoved) &&
			ctxSnap.historyRewriteTokensRemoved > 0
				? ctxSnap.historyRewriteTokensRemoved
				: 0;
		const usage = candidate.usage;
		const hasContextTokens = typeof usage.contextTokens === "number" && usage.contextTokens > 0;
		const promptFieldsSum = usage.input + usage.cacheRead + usage.cacheWrite;
		const baseRaw = snapPrompt ?? calculatePromptTokens(usage);
		const providerBase = Math.max(0, baseRaw - rewriteRemoved);
		// Conservation floor: validate `providerBase` against the anchor's OWN historical system-prompt size when known
		// (never against a smaller current prompt after a Head shrink, which would admit an uncached-only stub).
		const anchorSysBaseline =
			anchorFixed !== undefined
				? anchorFixed.systemPromptTokens
				: snapNonMsg !== undefined
					? Math.max(0, snapNonMsg - (snapToolSchemas ?? 0))
					: 0;
		const expectedAnchorSys = anchorSysBaseline > 0 ? anchorSysBaseline : fixedOverhead.systemPromptTokens;
		const minPlausiblePrompt = Math.max(1, Math.floor(expectedAnchorSys * 0.5));
		if (providerBase < minPlausiblePrompt) continue;
		if (looksLikeMultiAttemptUsage(candidate, providerBase, hasContextTokens, model)) continue;

		// `input + cacheRead + cacheWrite` counts strictly the prompt sent BEFORE this assistant reply;
		// the next request will replay this assistant record too. `usage.contextTokens` or `totalTokens`
		// fallback already covers the turn's output, so start the local tail after this record.
		const promptOnly = !hasContextTokens && promptFieldsSum > 0;
		const tailStart = promptOnly ? i : i + 1;
		// If an upcoming Head change will newly scrub reasoning from any assistant already baked into `providerBase`
		// (index < tailStart: strictly before `i` for prompt-only usage, or `<= i` when usage includes reply output),
		// its share of `providerBase` cannot be isolated reliably across providers; fail closed to local projection.
		if (headStatus === "changed" && firstNewlyScrubbedIdx >= 0 && firstNewlyScrubbedIdx < tailStart) continue;
		let postAnchorTokens = 0;
		for (let j = tailStart; j < records.length; j++) {
			const rec = records[j]!;
			if (headStatus === "changed" && rec.role === "assistant" && projectedKept[j] !== rec.message) {
				postAnchorTokens += estimateProjectedAssistantTokens(
					rec.message as AssistantMessage,
					projectedKept[j] as AssistantMessage | undefined,
					model,
				);
			} else if (omitThinking && rec.role === "toolResult" && isRecord(rec.message) && isUnfilteredRetrievalToolResult(rec.message)) {
				postAnchorTokens += Math.min(rec.estimatedTokens, estimateMessageTokens(projectToolResultMessage(rec.message, true), model));
			} else {
				postAnchorTokens += rec.estimatedTokens;
			}
		}
		let deltaFixed = 0;
		if (anchorFixed !== undefined) {
			deltaFixed = fixedOverhead.total - anchorFixed.total;
		} else if (snapNonMsg !== undefined) {
			if (signedHeadDelta !== undefined && persistedHeadTokens !== undefined && options?.liveHeadTokens !== undefined) {
				// Exact signed Head delta (growth OR shrink) + host-compatible non-Head system growth & tool schema delta.
				if (snapToolSchemas === undefined) {
					const anchorNonHead = Math.max(0, snapNonMsg - persistedHeadTokens);
					const liveNonHead = Math.max(0, fixedOverhead.total - options.liveHeadTokens);
					deltaFixed = signedHeadDelta + Math.max(0, liveNonHead - anchorNonHead);
				} else {
					const anchorNonHeadSys = Math.max(0, snapNonMsg - snapToolSchemas - persistedHeadTokens);
					const liveNonHeadSys = Math.max(0, fixedOverhead.systemPromptTokens - options.liveHeadTokens);
					deltaFixed =
						signedHeadDelta +
						Math.max(0, liveNonHeadSys - anchorNonHeadSys) +
						(fixedOverhead.toolSchemaTokens - snapToolSchemas);
				}
			} else {
				// Reconcile cross-restart system/tool overhead changes using host's persisted non-message snapshot.
				deltaFixed =
					snapToolSchemas === undefined
						? Math.max(0, fixedOverhead.total - snapNonMsg)
						: Math.max(0, fixedOverhead.systemPromptTokens - Math.max(0, snapNonMsg - snapToolSchemas)) +
							fixedOverhead.toolSchemaTokens -
							snapToolSchemas;
			}
		}
		const providerAnchoredTokens = Math.max(0, providerBase + deltaFixed) + postAnchorTokens;
		return {
			compiledTokens: providerAnchoredTokens,
			localCompiledTokens,
			tokenSource: "provider-anchored",
			providerAnchoredTokens,
			anchorEntryId: record.entryId,
			scrubbedPreChangeTokens,
			scrubbedHeadTokens,
			scrubbedPinnedTokens,
			scrubbedVerbatimTokens,
		};
	}

	return {
		compiledTokens: localCompiledTokens,
		localCompiledTokens,
		tokenSource: "tokenizer",
		scrubbedPreChangeTokens,
		scrubbedHeadTokens,
		scrubbedPinnedTokens,
		scrubbedVerbatimTokens,
	};
}

/** The segment whose folded span contains `entryId`, if any. */
export function findSegmentForEntry(
	segments: readonly FoldSegment[],
	entryId: string,
	entryIndexById: ReadonlyMap<string, number>,
	turnByEntryId?: ReadonlyMap<string, number>,
): FoldSegment | undefined {
	const index = entryIndexById.get(entryId);
	if (index !== undefined) {
		const byIndex = segments.find(segment => {
			const start = entryIndexById.get(segment.archivedStartEntryId ?? segment.startEntryId);
			const end = entryIndexById.get(segment.endEntryId);
			return start !== undefined && end !== undefined && start <= index && index <= end;
		});
		if (byIndex) return byIndex;
	}
	const turn = turnByEntryId?.get(entryId);
	if (turn !== undefined) {
		return segments.find(segment => segment.startTurn <= turn && turn <= segment.endTurn);
	}
	return undefined;
}
