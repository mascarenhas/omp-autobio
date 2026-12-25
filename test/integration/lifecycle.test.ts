// Full hook lifecycle against a fake host that mirrors omp 19.4.2 where its ordering matters:
// - the user message of a prompt is not on the branch yet when the prompt's first `context` fires;
// - `ctx.newSession` emits `session_switch` BEFORE `setup(manager)` runs and resets widgets after it;
// - there is no model-change event, only the live `ctx.model` getter.

import { afterEach, describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import * as zod from "@oh-my-pi/omptype/zod";
import type { AgentMessage } from "@oh-my-pi/pi-agent-core";
import type { AssistantMessage, Context, Model } from "@oh-my-pi/pi-ai";
import { convertToLlm, type ExtensionAPI, type ExtensionCommandContext, type ToolDefinition } from "@oh-my-pi/pi-coding-agent";
import { lookup } from "@oh-my-pi/pi-coding-agent/config/registry";
import { loadSessionFile } from "@oh-my-pi/pi-coding-agent/session/session-loader";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { formatWidgetLine } from "../../src/commands.ts";
import {
	AUTOBIO_PIN_CUSTOM_TYPE,
	CONFIG_ENTRY_TYPE,
	EXTENSION_NAME,
	GET_IDENTITY_EVENT,
	IDENTITY_CHANGED_EVENT,
	STATE_ENTRY_TYPE,
	SUMMARIZE_RANGE_EVENT,
} from "../../src/env.ts";
import type { CompleteFn } from "../../src/fold.ts";
import {
	type AutobioRuntime,
	AutobioRuntimeRegistry,
	GET_IDENTITY_EVENT as INDEX_GET_IDENTITY_EVENT,
	IDENTITY_CHANGED_EVENT as INDEX_IDENTITY_CHANGED_EVENT,
	installAutobio,
} from "../../src/index.ts";
import { SUPPRESSED_SETTING_IDS } from "../../src/suppression.ts";
import { OWNED_TOOL_NAMES } from "../../src/tools.ts";
import type {
	AutobioIdentitySnapshot,
	AutobioSessionConfigEntry,
	AutobioStateV1,
	FoldSegment,
	GetIdentityEventPayload,
	SummarizeRangeEventPayload,
	SummarizeRangeResult,
} from "../../src/types.ts";

const T0 = 1_796_000_000_000;
const BASE_SYSTEM = ["You are a test agent."];
const KERNEL_MARKER = "# Autobiographical Context (omp-autobio)";
const MEMORY_MARKER = "[Autobiographical Memory ";

function model(id: string, provider: string, api: string): Model {
	return { id, name: id, provider, api, contextWindow: 32_000, maxTokens: 2_000 } as unknown as Model;
}
const PERSONA = model("persona", "mock", "openai-completions");
const OTHER = model("other", "mock", "openai-completions");
const SIGNED = model("claude", "anthropic", "anthropic-messages");
const CURSOR = model("composer", "cursor", "cursor-agent");

/** Small budget: a turn of `turnText` is ~410 tokens, the Tail holds one, and two memories overflow the Middle. */
const FOLDING_CONFIG = {
	enabled: true,
	budgetTokens: 6_000,
	tailTokens: 500,
	softThresholdRatio: 0.5,
	autoThresholdRatio: 0.6,
	targetRatio: 0.3,
	minSummaryTokens: 50,
	maxSummaryTokens: 300,
};

interface Entry {
	type: string;
	id: string;
	parentId: string | null;
	timestamp: string;
	customType?: string;
	data?: unknown;
	message?: Record<string, unknown>;
}

interface SessionData {
	entries: Map<string, Entry>;
	leafId: string | null;
	name: string | undefined;
	onDisk: boolean;
}

/** Every session of one "disk", shared by the hosts (processes) that open it. */
interface SessionStore {
	sessions: Map<string, SessionData>;
	nextEntry: number;
	nextSession: number;
	clock: number;
	registry: AutobioRuntimeRegistry;
}

function createStore(): SessionStore {
	return { sessions: new Map(), nextEntry: 0, nextSession: 0, clock: T0, registry: new AutobioRuntimeRegistry() };
}

class FakeSessionManager {
	readonly store: SessionStore;
	sessionId = "";
	filePathOverride: string | undefined;
	headerOverride: Record<string, unknown> | undefined;

	constructor(store: SessionStore, sessionId?: string) {
		this.store = store;
		if (sessionId) this.sessionId = sessionId;
		else this.startNew();
	}

	get data(): SessionData {
		return this.store.sessions.get(this.sessionId)!;
	}

	/** In place, like the host: extensions keep the same manager object across `/new`. */
	startNew(): void {
		this.sessionId = `session-${++this.store.nextSession}`;
		this.store.sessions.set(this.sessionId, { entries: new Map(), leafId: null, name: undefined, onDisk: false });
		this.filePathOverride = undefined;
		this.headerOverride = undefined;
	}

	tick(): number {
		this.store.clock += 1_000;
		return this.store.clock;
	}

	#append(fields: Pick<Entry, "type"> & Partial<Entry>): string {
		const id = `e${++this.store.nextEntry}`;
		this.data.entries.set(id, { ...fields, id, parentId: this.data.leafId, timestamp: new Date(this.tick()).toISOString() });
		this.data.leafId = id;
		return id;
	}

	appendMessage(message: Record<string, unknown>): string {
		return this.#append({ type: "message", message });
	}

	appendCustomEntry(customType: string, data?: unknown): string {
		return this.#append({ type: "custom", customType, data });
	}

	appendCustomMessageEntry(
		customType: string,
		content: unknown,
		display: boolean,
		details?: unknown,
		excludeFromContext?: boolean,
		attribution?: "user" | "agent",
	): string {
		return this.#append({
			type: "custom_message",
			customType,
			content,
			display,
			details,
			...(excludeFromContext ? { excludeFromContext: true } : {}),
			...(attribution ? { attribution } : {}),
		} as unknown as Pick<Entry, "type"> & Partial<Entry>);
	}
	appendBoundary(type: "reset_boundary"): string {
		return this.#append({ type });
	}

	getSessionId(): string {
		return this.sessionId;
	}

	getSessionFile(): string {
		return this.filePathOverride ?? `/sessions/${this.sessionId}.jsonl`;
	}

	getHeader(): Record<string, unknown> | undefined {
		return this.headerOverride;
	}

	getSessionName(): string | undefined {
		return this.data.name;
	}

	/** Loads a real serialized session JSONL file into this FakeSessionManager (mirroring `ctx.switchSession`). */
	async loadFromFile(filePath: string): Promise<void> {
		const loaded = await loadSessionFile(filePath, undefined, { throwIfMissing: true });
		const header = loaded.entries.find(e => e.type === "session") as Record<string, unknown> | undefined;
		const id = typeof header?.id === "string" ? header.id : `session-${++this.store.nextSession}`;
		const entries = new Map<string, Entry>();
		let leafId: string | null = null;
		for (const raw of loaded.entries) {
			if ((raw.type as string) === "session" || (raw.type as string) === "title") continue;
			const entry = raw as unknown as Entry;
			entries.set(entry.id, entry);
			leafId = entry.id;
		}
		this.sessionId = id;
		this.filePathOverride = filePath;
		this.headerOverride = header;
		this.store.sessions.set(id, {
			entries,
			leafId,
			name: typeof header?.title === "string" ? header.title : undefined,
			onDisk: true,
		});
	}

	/** Persists the current in-memory branch to a real `.jsonl` file on disk so `/autobio roll` can archive it. */
	persistToDisk(filePath: string, cwd: string): void {
		const header = {
			type: "session",
			version: 3,
			id: this.sessionId,
			timestamp: new Date(this.store.clock).toISOString(),
			cwd,
			...(this.data.name ? { title: this.data.name } : {}),
		};
		const lines = [JSON.stringify(header), ...this.getBranch().map(e => JSON.stringify(e))];
		writeFileSync(filePath, `${lines.join("\n")}\n`, "utf8");
		this.filePathOverride = filePath;
		this.headerOverride = header;
		this.data.onDisk = true;
	}
	flushHook: (() => void) | undefined;
	async flush(): Promise<void> {
		this.flushHook?.();
	}

	getLeafId(): string | null {
		return this.data.leafId;
	}

	getBranch(): Entry[] {
		const branch: Entry[] = [];
		for (let id = this.data.leafId; id !== null; ) {
			const entry = this.data.entries.get(id)!;
			branch.push(entry);
			id = entry.parentId;
		}
		return branch.reverse();
	}

	async setSessionName(name: string): Promise<boolean> {
		this.data.name = name;
		return true;
	}

	async ensureOnDisk(): Promise<void> {
		this.data.onDisk = true;
	}
}

interface ToolCallSpec {
	name: string;
	args?: Record<string, unknown>;
}

interface ReplySpec {
	text?: string;
	/** Reasoning text; with `signature` it is a provider-signed block. */
	thinking?: string;
	signature?: string;
	tools?: ToolCallSpec[];
	/** Optional custom usage report attached to the persisted assistant message. */
	usage?: Record<string, unknown>;
	/** Explicit stopReason override (e.g. "aborted" or "error"). */
	stopReason?: string;
	/** Simulates an empty aborted/error reply (content: []). */
	empty?: boolean;
	/** Runs right after `context` hook and before the assistant reply lands (simulates mid-stream commands). */
	beforeFinish?: (host: FakeHost) => Promise<void>;
	/** Runs after this reply's `turn_end`, while the agent loop is still open. */
	afterTurn?: (host: FakeHost) => Promise<void>;
}

interface WireRequest {
	system: string[];
	messages: Record<string, unknown>[];
	payload: Record<string, unknown>;
	/** All message content as one string, for substring checks. */
	text: string;
}

interface FoldCall {
	model: Model;
	text: string;
	tools: unknown;
}

interface HostOptions {
	cwd: string;
	env: Record<string, string>;
	store?: SessionStore;
	sessionId?: string;
	model?: Model | undefined;
	settings?: Settings;
	kind?: "main" | "sub";
	agentId?: string;
	/** False models a headless (`-p`) run. */
	hasUI?: boolean;
	/** Explicit registry override; pass `null` to exercise the default process-local registry. */
	registry?: AutobioRuntimeRegistry | null;
}

type Handler = (event: Record<string, unknown>, ctx: ExtensionCommandContext) => unknown;
type Tool = ToolDefinition<ToolDefinition["parameters"], Record<string, unknown>>;

class FakeHost {
	readonly sm: FakeSessionManager;
	readonly settings: Settings;
	readonly runtime: AutobioRuntime;
	readonly cwd: string;
	readonly handlers = new Map<string, Handler[]>();
	readonly tools = new Map<string, Tool>();
	readonly notices: { message: string; type: string }[] = [];
	readonly sentMessages: {
		customType?: string;
		content: string;
		display?: boolean;
		excludeFromContext?: boolean;
		details?: unknown;
		options?: unknown;
	}[] = [];
	readonly widgets = new Map<string, readonly string[]>();
	readonly userMessages: { content: string; options: unknown }[] = [];
	readonly wire: WireRequest[] = [];
	readonly foldCalls: FoldCall[] = [];
	readonly scoutModels: Model[] = [];
	readonly toolResults: { name: string; text: string; isError: boolean }[] = [];
	activeTools = ["read", "bash"];
	model: Model | undefined;
	thinkingLevel: string | undefined;
	kind: "main" | "sub";
	agentId: string;
	hasUI: boolean;
	modeOverride: "tui" | "print" | "json" | "rpc" | undefined;
	/** Active system prompt committed after before_agent_start (mirrors AgentSession.getSystemPrompt()). */
	committedSystemPrompt: string[] = [...BASE_SYSTEM];
	/** Extra blocks simulating a later extension appending after Autobio's before_agent_start handler. */
	postStartSystemBlocks: string[] = [];
	/** Optional earlier context-hook mutator (e.g. redaction extension causing fail-open). */
	preContextMutator: ((messages: Record<string, unknown>[]) => Record<string, unknown>[]) | undefined;
	useRealToolSchemas = false;
	/** What the `@smol` role resolves to. */
	smol: Model | undefined;
	pendingMessages = false;
	idle = true;
	newSessionMode: "ok" | "cancel" | "skip-setup" = "ok";
	switchSessionMode: "ok" | "cancel" | "noop" | "throw-before-commit" | "throw-after-commit" = "ok";
	newSessionCalls = 0;
	/** While set, fold completions wait on it (a slow provider). */
	foldGate: Promise<void> | undefined;
	/** Last AbortSignal passed to a fold/merge side call. */
	lastSideSignal: AbortSignal | undefined;
	/** Optional custom fold summary prose for tests exercising specific compression ratios. */
	foldResponder: ((call: FoldCall) => string) | undefined;
	/** Optional raw side-call completion override (for simulating provider refusals or custom scout replies). */
	completeOverride: CompleteFn | undefined;
	onSettle: ((host: FakeHost) => void) | undefined;
	/** Extra provider payload fields, as a provider adapter would add them. */
	/** Result returned by the last `session_stop` hook (main sessions only, mirroring agent-session.ts). */
	lastSessionStopResult: unknown = undefined;
	payloadExtras: Record<string, unknown> = {};
	#command: ((args: string, ctx: ExtensionCommandContext) => Promise<void>) | undefined;
	#callSeq = 0;
	readonly #eventListeners = new Map<string, Set<(data: unknown) => void>>();
	readonly events = {
		on: (channel: string, handler: (data: unknown) => void) => {
			let set = this.#eventListeners.get(channel);
			if (!set) {
				set = new Set();
				this.#eventListeners.set(channel, set);
			}
			set.add(handler);
			return () => {
				set?.delete(handler);
			};
		},
		emit: (channel: string, data: unknown) => {
			for (const handler of this.#eventListeners.get(channel) ?? []) handler(data);
		},
	};

	constructor(options: HostOptions) {
		this.cwd = options.cwd;
		this.sm = new FakeSessionManager(options.store ?? createStore(), options.sessionId);
		// omp 19.4.2 defaults secrets.enabled to "auto"; tests opt out explicitly unless testing secrets pause.
		this.settings = options.settings ?? Settings.isolated({ "secrets.enabled": "off" });
		this.model = "model" in options ? options.model : PERSONA;
		this.kind = options.kind ?? "main";
		this.agentId = options.agentId ?? (this.kind === "main" ? "Main" : "0-Tan");
		this.hasUI = options.hasUI ?? true;
		// A provider that answers late and ignores cancellation: the worst case for a cancelled fold.
		const complete: CompleteFn = async (requestModel, context, callOptions) => {
			this.lastSideSignal = callOptions?.signal;
			if (this.completeOverride) return this.completeOverride(requestModel, context, callOptions);
			const body = (context as Context).messages.map(message => (typeof message.content === "string" ? message.content : "")).join("\n");
			if (JSON.stringify((context as Context).systemPrompt ?? "").includes("read-only retrieval scout")) {
				this.scoutModels.push(requestModel);
				return this.#assistant({ text: scoutFindings(body) }, requestModel, "stop") as unknown as AssistantMessage;
			}
			const call: FoldCall = { model: requestModel, text: JSON.stringify(context), tools: (context as Context).tools };
			this.foldCalls.push(call);
			if (this.foldGate) await this.foldGate;
			if (callOptions?.signal?.aborted) return this.#assistant({ text: "" }, requestModel, "aborted") as unknown as AssistantMessage;
			return this.#assistant({ text: this.foldResponder ? this.foldResponder(call) : summaryFor(call.text) }, requestModel, "stop") as unknown as AssistantMessage;
		};
		const pi = {
			zod,
			events: this.events,
			on: (event: string, handler: Handler) => {
				this.handlers.set(event, [...(this.handlers.get(event) ?? []), handler]);
			},
			registerTool: (tool: Tool) => {
				this.tools.set(tool.name, tool);
			},
			registerCommand: (_name: string, command: { handler: (args: string, ctx: ExtensionCommandContext) => Promise<void> }) => {
				this.#command = command.handler;
			},
			appendEntry: (customType: string, data?: unknown) => {
				this.sm.appendCustomEntry(customType, data);
			},
			getActiveTools: () => [...this.activeTools],
			setActiveTools: async (names: string[]) => {
				this.activeTools = [...names];
			},
			getAllTools: () => [...this.tools.values()].map(t => ({ name: t.name, description: t.description, parameters: this.useRealToolSchemas ? (t.parameters ?? {}) : {} })),
			sendMessage: (
				message: string | { customType?: string; content?: unknown; display?: boolean; excludeFromContext?: boolean; attribution?: string; details?: unknown },
				sendOptions?: unknown,
			) => {
				const payload = typeof message === "string" ? { content: message } : message;
				const content = typeof payload.content === "string" ? payload.content : JSON.stringify(payload.content ?? "");
				this.sentMessages.push({
					customType: payload.customType,
					content,
					display: payload.display,
					excludeFromContext: payload.excludeFromContext,
					details: payload.details,
					options: sendOptions,
				});
				// Mirror real AgentSession: persist on branch so alignment and branch snapshot tests see it.
				const entry: Record<string, unknown> = {
					type: "custom_message",
					customType: payload.customType ?? "custom-message",
					content,
					display: payload.display ?? true,
					...(payload.attribution ? { attribution: payload.attribution } : {}),
					...(payload.excludeFromContext ? { excludeFromContext: true } : {}),
				};
				const id = `e${++this.sm.store.nextEntry}`;
				this.sm.data.entries.set(id, {
					...entry,
					id,
					parentId: this.sm.data.leafId,
					timestamp: new Date(this.sm.tick()).toISOString(),
				} as Entry);
				this.sm.data.leafId = id;
			},
			sendUserMessage: async (content: string, sendOptions?: unknown) => {
				this.userMessages.push({ content, options: sendOptions });
			},
			setModel: async (next: Model) => {
				this.model = next;
				return true;
			},
			setThinkingLevel: (level: string) => {
				this.thinkingLevel = level;
			},
		} as unknown as ExtensionAPI;
		const registry = options.registry === null ? undefined : (options.registry ?? this.sm.store.registry);
		this.runtime = installAutobio(pi, {
			complete,
			settings: () => this.settings,
			env: options.env,
			now: () => this.sm.store.clock,
			...(registry !== undefined ? { registry } : {}),
		});
	}

	ctx(): ExtensionCommandContext {
		const host = this;
		return {
			ui: {
				notify: (message: string, type = "info") => {
					host.notices.push({ message, type });
				},
				setWidget: (key: string, content: readonly string[] | undefined) => {
					if (content === undefined) host.widgets.delete(key);
					else host.widgets.set(key, content);
				},
			},
			mode: host.modeOverride ?? (host.hasUI ? "tui" : "print"),
			hasUI: host.hasUI,
			cwd: host.cwd,
			sessionManager: host.sm,
			modelRegistry: { resolver: () => "test-key" },
			get model() {
				return host.model;
			},
			models: {
				current: () => host.model,
				resolve: (spec: string) =>
					spec === "@smol" ? host.smol : [PERSONA, OTHER, SIGNED, CURSOR].find(m => `${m.provider}/${m.id}` === spec),
			},
			agent: { kind: host.kind, id: host.agentId, name: host.kind, depth: 0 },
			isIdle: () => host.idle,
			hasPendingMessages: () => host.pendingMessages,
			getSystemPrompt: () => host.committedSystemPrompt,
			getContextUsage: () => undefined,
			// omp 19.4.1: session_switch fires before `setup`, and the TUI clears widgets after it.
			newSession: async (options?: { setup?: (manager: FakeSessionManager) => Promise<void> }) => {
				host.newSessionCalls++;
				if (host.newSessionMode === "cancel") return { cancelled: true };
				const previousSessionFile = host.sm.getSessionFile();
				host.sm.startNew();
				await host.emit("session_switch", { reason: "new", previousSessionFile });
				if (host.newSessionMode === "ok") await options?.setup?.(host.sm);
				host.widgets.clear();
				return { cancelled: false };
			},
			switchSession: async (targetPath: string) => {
				if (host.switchSessionMode === "cancel") return { cancelled: true };
				if (host.switchSessionMode === "throw-before-commit") throw new Error("disk error before switch");
				const previousSessionFile = host.sm.getSessionFile();
				if (host.switchSessionMode === "ok" || host.switchSessionMode === "throw-after-commit") {
					await host.sm.loadFromFile(targetPath);
					await host.emit("session_switch", { reason: "resume", previousSessionFile });
					host.widgets.clear();
					if (host.switchSessionMode === "throw-after-commit") throw new Error("UI transcript reload boom");
				}
				return { cancelled: false };
			},
		} as unknown as ExtensionCommandContext;
	}

	async emit(type: string, event: Record<string, unknown> = {}): Promise<unknown> {
		let result: unknown;
		for (const handler of this.handlers.get(type) ?? []) {
			const returned = await handler({ type, ...event }, this.ctx());
			if (returned !== undefined) result = returned;
		}
		return result;
	}

	async start(): Promise<this> {
		await this.emit("session_start");
		return this;
	}
	async focusAgent(agentId: string | undefined, sessionId: string, previousAgentId?: string): Promise<void> {
		await this.emit("agent_view_changed", { agentId, previousAgentId, sessionId });
	}

	command(args: string): Promise<void> {
		// Mirror omp 19.6.0's `ExtensionRunner.createCommandContext()` which spreads `createContext()`,
		// turning `ctx.model` into a snapshot at command entry while `ctx.models.current()` stays live.
		return this.#command!(args, { ...this.ctx() });
	}

	async callTool(name: string, params: Record<string, unknown>): Promise<{ text: string; isError?: boolean; details?: unknown }> {
		const tool = this.tools.get(name)!;
		const res = await tool.execute(`tc-${++this.#callSeq}`, params as never, undefined, undefined, this.ctx());
		const text = res.content.map(block => (block.type === "text" ? block.text : "")).join("\n");
		return { text, isError: (res as { isError?: boolean }).isError, details: res.details };
	}

	get widget(): string | undefined {
		return this.widgets.get(EXTENSION_NAME)?.[0];
	}

	/** Messages the host would send: every non-excluded message/custom_message entry after the newest `/clear`. */
	#history(): Record<string, unknown>[] {
		const branch = this.sm.getBranch();
		const boundary = branch.findLastIndex(entry => entry.type === "reset_boundary");
		return branch.slice(boundary + 1).flatMap(entry => {
			if (entry.type === "message" && entry.message) return [entry.message];
			if (entry.type === "custom_message") {
				const fields = entry as unknown as Record<string, unknown>;
				if (fields.excludeFromContext === true) return [];
				return [
					{
						role: "custom",
						customType: fields.customType,
						content: fields.content,
						display: fields.display,
						...(typeof fields.attribution === "string" ? { attribution: fields.attribution } : {}),
						timestamp: Date.parse(entry.timestamp),
					},
				];
			}
			return [];
		});
	}

	#assistant(reply: ReplySpec, from: Model, stopReason: string): Record<string, unknown> {
		const content: Record<string, unknown>[] = [];
		if (!reply.empty) {
			if (reply.thinking) {
				content.push({ type: "thinking", thinking: reply.thinking, ...(reply.signature ? { thinkingSignature: reply.signature } : {}) });
			}
			if (reply.text) content.push({ type: "text", text: reply.text });
			for (const call of reply.tools ?? []) {
				content.push({ type: "toolCall", id: `call-${++this.#callSeq}`, name: call.name, arguments: call.args ?? {} });
			}
		}
		return {
			role: "assistant",
			content,
			api: from.api,
			provider: from.provider,
			model: from.id,
			usage: reply.usage ?? { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2 },
			stopReason,
			timestamp: this.sm.tick(),
		};
	}

	async #execute(call: { id: string; name: string; arguments: Record<string, unknown> }): Promise<Record<string, unknown>> {
		const tool = this.tools.get(call.name);
		let result: { content: { type: string; text: string }[]; details?: unknown; isError?: boolean };
		if (!tool) result = { content: [{ type: "text", text: `ran ${call.name}` }] };
		else {
			const schema = tool.parameters as unknown as { parse: (value: unknown) => unknown };
			result = (await tool.execute(call.id, schema.parse(call.arguments) as never, undefined, undefined, this.ctx())) as typeof result;
		}
		const text = result.content.map(part => part.text).join("");
		this.toolResults.push({ name: call.name, text, isError: result.isError === true });
		return {
			role: "toolResult",
			toolCallId: call.id,
			toolName: call.name,
			content: result.content,
			...(result.details !== undefined ? { details: result.details } : {}),
			isError: result.isError === true,
			timestamp: this.sm.tick(),
		};
	}

	/** One user prompt (or hook continuation) through the agent loop: one provider request per scripted reply. */
	async prompt(
		text: string,
		replies: ReplySpec[] = [{ text: "ok" }],
		options?: { stopHookActive?: boolean; continuation?: boolean },
	): Promise<WireRequest[]> {
		const sent: WireRequest[] = [];
		const prepared = (await this.emit("before_agent_start", { reason: "prompt", prompt: text, systemPrompt: BASE_SYSTEM })) as
			| { systemPrompt?: string[] }
			| undefined;
		const system = [...(prepared?.systemPrompt ?? BASE_SYSTEM), ...this.postStartSystemBlocks];
		this.committedSystemPrompt = system;
		this.idle = false;
		await this.emit("agent_start");
		let pendingInput: Record<string, unknown> | undefined = options?.continuation
			? {
					role: "custom",
					customType: "session-stop-continuation",
					content: text,
					display: false,
					attribution: "agent",
					timestamp: this.sm.tick(),
				}
			: {
					role: "user",
					content: [{ type: "text", text }],
					attribution: "user",
					timestamp: this.sm.tick(),
				};
		for (const [turnIndex, reply] of replies.entries()) {
			const rawInput = structuredClone([...this.#history(), ...(pendingInput ? [pendingInput] : [])]);
			const input = this.preContextMutator ? this.preContextMutator(rawInput) : rawInput;
			const contextResult = (await this.emit("context", { messages: input })) as { messages?: Record<string, unknown>[] } | undefined;
			const messages = contextResult?.messages ?? input;
			const rawPayload = { model: this.model?.id, messages, ...this.payloadExtras };
			const payload = ((await this.emit("before_provider_request", { payload: rawPayload })) ?? rawPayload) as Record<string, unknown>;
			sent.push({ system, messages, payload, text: JSON.stringify(messages) });
			// The prompt reaches the session log only once its first request is on its way.
			if (pendingInput) {
				if (options?.continuation) {
					this.sm.appendCustomMessageEntry("session-stop-continuation", text, false, undefined, false, "agent");
				} else {
					this.sm.appendMessage(pendingInput);
				}
			}
			pendingInput = undefined;
			await reply.beforeFinish?.(this);
			const assistant = this.#assistant(reply, this.model!, reply.stopReason ?? (reply.tools?.length ? "toolUse" : "stop"));
			this.sm.appendMessage(assistant);
			const toolResults: Record<string, unknown>[] = [];
			for (const block of assistant.content as { type: string; id: string; name: string; arguments: Record<string, unknown> }[]) {
				if (block.type !== "toolCall") continue;
				const result = await this.#execute(block);
				this.sm.appendMessage(result);
				toolResults.push(result);
			}
			await this.emit("turn_end", { turnIndex, message: assistant, toolResults });
			await reply.afterTurn?.(this);
		}
		// The host awaits `session_stop` before a main run settles (subagents skip `session_stop`,
		// mirroring `agent-session.ts:6832`); `agent_end` is only a notification afterwards.
		this.lastSessionStopResult =
			this.kind === "main"
				? await this.emit("session_stop", {
						messages: [],
						turn_id: replies.length - 1,
						session_id: this.sm.sessionId,
						stop_hook_active: options?.stopHookActive ?? false,
						signal: new AbortController().signal,
					})
				: undefined;
		this.onSettle?.(this);
		// The run is closed (the host is idle again) by the time its end is announced.
		this.idle = true;
		await this.emit("agent_end", { messages: [] });
		this.wire.push(...sent);
		return sent;
	}

	entries(): Entry[] {
		return this.sm.getBranch();
	}

	states(): AutobioStateV1[] {
		return this.entries()
			.filter(entry => entry.customType === STATE_ENTRY_TYPE)
			.map(entry => entry.data as AutobioStateV1);
	}

	segments(): FoldSegment[] {
		return this.runtime.snapshot(this.ctx()).state.segments;
	}

	/** Sends numbered turns until a fold has been published; returns the last turn sent. */
	async turnsUntilFold(firstTurn: number, limit = 20): Promise<number> {
		const before = this.runtime.snapshot(this.ctx()).state.stats.foldCount;
		for (let turn = firstTurn; turn < firstTurn + limit; turn++) {
			await this.prompt(turnText(turn), [{ text: `ok ${turn}` }]);
			await this.runtime.fold.whenIdle();
			if (this.runtime.snapshot(this.ctx()).state.stats.foldCount > before) return turn;
		}
		throw new Error(`no fold within ${limit} turns`);
	}
}

/**
 * ~1600 characters of plain prose that names its turn; `CANARY-Tn` appears on the wire only while
 * turn n is verbatim. Plain prose keeps the exact token count near the chars/4 estimate (~400).
 */
function turnText(turn: number): string {
	const sentences = [`CANARY-T${turn}`];
	for (let i = 0, length = 0; length < 1_580; i++) {
		const sentence = `In step ${i} of turn ${turn} the quiet river carried autumn leaves under the old stone bridge.`;
		sentences.push(sentence);
		length += sentence.length + 1;
	}
	return sentences.join(" ");
}

function canaries(text: string): number[] {
	return [...new Set([...text.matchAll(/CANARY-T(\d+)/g)].map(match => Number(match[1])))].sort((a, b) => a - b);
}

/** The folding model's memory: `MEM-Tn` for every turn it was shown, in non-repeating prose. */
function summaryFor(requestText: string): string {
	const merged = requestText.includes("<memories_to_merge");
	const seen = merged
		? [...new Set([...requestText.matchAll(/MEM-T(\d+)/g)].map(match => Number(match[1])))]
		: canaries(requestText.slice(requestText.indexOf("<span_to_remember")));
	const padding = Array.from({ length: merged ? 40 : 110 }, (_, i) => `recall${i}`).join(" ");
	return `${merged ? "MERGED" : "SPAN"} memory. ${seen.map(turn => `MEM-T${turn}`).join(" ")} ${padding}`;
}

/** A scout's reply: one exact quote of the asked canary from the entry that has it, and one invented quote. */
function scoutFindings(chunk: string): string {
	const wanted = /CANARY-T\d+/.exec(chunk.slice(chunk.indexOf("<question>")))?.[0];
	const findings: { entryId: string; quote: string; relevance: string }[] = [];
	for (const match of chunk.matchAll(/<entry id="([^"]+)"[^>]*>\n([\s\S]*?)\n<\/entry>/g)) {
		const [, entryId, text] = match;
		if (!entryId || !text || !wanted || !text.includes(`${wanted} `)) continue;
		findings.push({ entryId, quote: wanted, relevance: "names the canary" });
		findings.push({ entryId, quote: "words that are not in the entry", relevance: "invented" });
		break;
	}
	return JSON.stringify({ findings });
}

/** Resolves on the next macrotask: by then a prompt that awaits nothing external has finished. */
function nextMacrotask(): Promise<"pending"> {
	const turn = Promise.withResolvers<"pending">();
	setImmediate(() => turn.resolve("pending"));
	return turn.promise;
}

const cleanups: (() => void)[] = [];
afterEach(() => {
	for (const cleanup of cleanups.splice(0)) cleanup();
});

interface Workspace {
	cwd: string;
	agentDir: string;
	env: Record<string, string>;
}

function workspace(config?: Record<string, unknown>): Workspace {
	const root = mkdtempSync(join(tmpdir(), "omp-autobio-int-"));
	cleanups.push(() => rmSync(root, { recursive: true, force: true }));
	const cwd = join(root, "repo");
	const agentDir = join(root, "agent");
	mkdirSync(join(cwd, ".omp"), { recursive: true });
	mkdirSync(join(agentDir, "agents"), { recursive: true });
	if (config) writeFileSync(join(cwd, ".omp", "autobio.json"), JSON.stringify(config));
	return { cwd, agentDir, env: { PI_CODING_AGENT_DIR: agentDir, OMP_AUTOBIO_CONFIG: join(root, "no-global-config.json") } };
}

function writeProfile(ws: Workspace, name: string, body: string, frontmatter = ""): string {
	const path = join(ws.agentDir, "agents", `${name}.md`);
	writeFileSync(path, `---\nname: ${name}\ndescription: ${name} persona\n${frontmatter}---\n${body}\n`);
	return path;
}

function host(ws: Workspace, options: Partial<HostOptions> = {}): Promise<FakeHost> {
	return new FakeHost({ cwd: ws.cwd, env: ws.env, ...options }).start();
}

function ownOverride(settings: Settings, id: string): unknown {
	let value: unknown = settings.overlayLayers().overrides;
	for (const segment of id.split(".")) {
		if (typeof value !== "object" || value === null) return undefined;
		value = (value as Record<string, unknown>)[segment];
	}
	return value;
}

function thinkingBlocks(request: WireRequest): string[] {
	return request.messages.flatMap(message =>
		message.role === "assistant"
			? (message.content as { type: string; thinking?: string }[]).filter(block => block.type === "thinking").map(block => block.thinking ?? "")
			: [],
	);
}

describe("activation gates", () => {
	test("default-off changes nothing: no kernel, no tools, no settings overrides, no compaction veto", async () => {
		const h = await host(workspace());
		const [request] = await h.prompt("hello");
		expect(request!.system).toEqual(BASE_SYSTEM);
		expect(h.activeTools).toEqual(["read", "bash"]);
		expect(SUPPRESSED_SETTING_IDS.filter(id => ownOverride(h.settings, id) !== undefined)).toEqual([]);
		expect(await h.emit("session_before_compact")).toBeUndefined();
		expect(h.states()).toEqual([]);
		expect(h.widget).toBeUndefined();
	});

	test("enabled main session: kernel appended as a new array, owned tools admitted, compaction vetoed", async () => {
		const h = await host(workspace({ enabled: true }));
		expect(h.activeTools).toEqual(["read", "bash", ...OWNED_TOOL_NAMES]);
		const [request] = await h.prompt("hello");
		expect(request!.system).toHaveLength(2);
		expect(request!.system[0]).toBe(BASE_SYSTEM[0]!);
		expect(request!.system[1]).toContain(KERNEL_MARKER);
		expect(BASE_SYSTEM).toHaveLength(1);
		expect(await h.emit("session_before_compact")).toEqual({ cancel: true });
		expect(h.runtime.status(h.ctx()).suppression.suppressedCompactions).toBe(1);
		expect(h.widget).toStartWith("autobio: H ");
	});

	test("a subagent at depth 0 (kind 'sub') stays inactive unless enableInSubagents is set", async () => {
		const sub = await host(workspace({ enabled: true }), { kind: "sub" });
		const [request] = await sub.prompt("hello");
		expect(request!.system).toEqual(BASE_SYSTEM);
		expect(sub.activeTools).toEqual(["read", "bash"]);
		expect(sub.runtime.inactiveReason).toContain("subagent");
		expect(await sub.emit("session_before_compact")).toBeUndefined();

		const allowed = await host(workspace({ enabled: true, enableInSubagents: true }), { kind: "sub" });
		const [allowedRequest] = await allowed.prompt("hello");
		expect(allowedRequest!.system[1]).toContain(KERNEL_MARKER);
	});

	test("a stateful transport is rejected, and a later model switch activates without any model event", async () => {
		const h = await host(workspace({ enabled: true }), { model: CURSOR });
		expect(h.runtime.active).toBe(false);
		expect(h.runtime.inactiveReason).toContain("server-side conversation state");
		const [rejected] = await h.prompt("hello");
		expect(rejected!.system).toEqual(BASE_SYSTEM);
		expect(h.activeTools).toEqual(["read", "bash"]);
		expect(ownOverride(h.settings, "compaction.enabled")).toBeUndefined();
		expect(await h.emit("session_before_compact")).toBeUndefined();
		expect(h.widget).toContain("inactive");

		h.model = PERSONA;
		const [accepted] = await h.prompt("hello again");
		expect(accepted!.system[1]).toContain(KERNEL_MARKER);
		expect(h.activeTools).toEqual(["read", "bash", ...OWNED_TOOL_NAMES]);
		expect(ownOverride(h.settings, "compaction.enabled")).toBe(false);

		h.model = CURSOR;
		const [rejectedAgain] = await h.prompt("and back");
		expect(rejectedAgain!.system).toEqual(BASE_SYSTEM);
		expect(h.activeTools).toEqual(["read", "bash"]);
		expect(ownOverride(h.settings, "compaction.enabled")).toBeUndefined();
	});

	test("owned tools change only on activation transitions and never disturb other tools", async () => {
		const h = await host(workspace({ enabled: true }));
		// The user switches one owned tool off and another tool on mid-session.
		h.activeTools = [...h.activeTools.filter(name => name !== "autobio_scout"), "grep"];
		await h.prompt("hello");
		expect(h.activeTools).not.toContain("autobio_scout");
		await h.command("disable");
		expect(h.activeTools).toEqual(["read", "bash", "grep"]);
		await h.command("enable");
		expect(h.activeTools).toEqual(["read", "bash", "grep", ...OWNED_TOOL_NAMES]);
	});

	test("scoped settings: only our overrides are written, and disable restores the session's own prior override", async () => {
		const settings = Settings.isolated();
		lookup("compaction.enabled")!.override(settings, true);
		const h = await host(workspace({ enabled: true }), { settings });
		for (const id of SUPPRESSED_SETTING_IDS) expect(ownOverride(settings, id)).toBeDefined();
		expect(lookup("compaction.enabled")!.get(settings)).toBe(false);
		expect(lookup("contextPromotion.enabled")!.get(settings)).toBe(false);

		await h.command("disable");
		expect(ownOverride(settings, "compaction.enabled")).toBe(true);
		expect(SUPPRESSED_SETTING_IDS.filter(id => id !== "compaction.enabled" && ownOverride(settings, id) !== undefined)).toEqual([]);
	});

	test("provider payloads lose compression controls only while active", async () => {
		const h = await host(workspace({ enabled: true }));
		h.payloadExtras = { truncation: "auto", context_management: [{ type: "compaction" }], previous_response_id: "resp_1" };
		const [scrubbed] = await h.prompt("hello");
		expect(scrubbed!.payload.truncation).toBe("disabled");
		expect(scrubbed!.payload).not.toHaveProperty("context_management");
		expect(scrubbed!.payload.previous_response_id).toBe("resp_1");
		await h.command("disable");
		const [untouched] = await h.prompt("hello again");
		expect(untouched!.payload.truncation).toBe("auto");
		expect(untouched!.payload).toHaveProperty("context_management");
	});

	test("/clear keeps the session's enablement and profile binding", async () => {
		const ws = workspace();
		writeProfile(ws, "vega", "I am Vega. PROFILE-ONE.");
		const h = await host(ws);
		await h.command("attach vega");
		await h.prompt("hello");
		h.sm.appendBoundary("reset_boundary");
		await h.emit("session_clear");
		expect(h.runtime.active).toBe(true);
		const [request] = await h.prompt("fresh start");
		expect(request!.system[1]).toContain("PROFILE-ONE");
		expect(request!.text).not.toContain("hello");
	});
});

describe("/autobio start", () => {
	test("binds the new session after setup: config, name, tools, suppression, model, thinking level, widget", async () => {
		const ws = workspace();
		writeProfile(ws, "vega", "I am Vega. PROFILE-ONE.", "model: mock/other\nthinking-level: low\n");
		const h = await host(ws);
		await h.prompt("unrelated earlier session");
		const previous = h.sm.sessionId;

		await h.command("start vega");
		expect(h.sm.sessionId).not.toBe(previous);
		expect(h.sm.data.name).toBe("vega");
		expect(h.sm.data.onDisk).toBe(true);
		const config = h.entries().find(entry => entry.customType === CONFIG_ENTRY_TYPE)?.data as AutobioSessionConfigEntry;
		expect(config).toEqual({ version: 1, enabled: true, agentProfile: { name: "vega", path: join(ws.agentDir, "agents", "vega.md") } });
		// session_switch saw an unconfigured session; the command had to rehydrate after setup.
		expect(h.runtime.active).toBe(true);
		expect(h.activeTools).toEqual(["read", "bash", ...OWNED_TOOL_NAMES]);
		expect(ownOverride(h.settings, "compaction.enabled")).toBe(false);
		expect(h.model).toBe(OTHER);
		expect(h.thinkingLevel).toBe("low");
		// The host cleared widgets after setup: the command must have drawn ours again.
		expect(h.widget).toStartWith("autobio[vega]: H ");

		const [request] = await h.prompt("who are you");
		expect(request!.system[1]).toContain("PROFILE-ONE");
		expect(request!.text).not.toContain("unrelated earlier session");
		expect(h.sm.store.sessions.get(previous)!.entries.size).toBeGreaterThan(0);
	});

	test("a cancelled switch applies nothing", async () => {
		const ws = workspace();
		writeProfile(ws, "vega", "I am Vega.", "model: mock/other\n");
		const h = await host(ws);
		const previous = h.sm.sessionId;
		h.newSessionMode = "cancel";
		await h.command("start vega");
		expect(h.sm.sessionId).toBe(previous);
		expect(h.entries()).toEqual([]);
		expect(h.runtime.active).toBe(false);
		expect(h.activeTools).toEqual(["read", "bash"]);
		expect(h.model).toBe(PERSONA);
		expect(h.widget).toBeUndefined();
		expect(h.notices.at(-1)).toEqual({ message: "Session start was cancelled; nothing changed.", type: "warning" });
	});

	test("a host that never ran setup is reported and left unbound", async () => {
		const ws = workspace();
		writeProfile(ws, "vega", "I am Vega.", "model: mock/other\n");
		const h = await host(ws);
		h.newSessionMode = "skip-setup";
		await h.command("start vega");
		expect(h.runtime.active).toBe(false);
		expect(h.activeTools).toEqual(["read", "bash"]);
		expect(h.model).toBe(PERSONA);
		expect(h.notices.at(-1)?.type).toBe("error");
	});

	test("an unknown profile is refused before any session switch; no argument lists profiles", async () => {
		const ws = workspace();
		writeProfile(ws, "vega", "I am Vega.");
		const h = await host(ws);
		await h.command("start nobody");
		expect(h.newSessionCalls).toBe(0);
		expect(h.notices.at(-1)?.type).toBe("error");
		await h.command("start");
		expect(h.newSessionCalls).toBe(0);
		expect(h.sentMessages.at(-1)).toMatchObject({
			customType: "autobio-profiles",
			display: true,
			excludeFromContext: true,
			options: { triggerTurn: false },
		});
		expect(h.sentMessages.at(-1)!.content).toContain("**vega:** vega persona");
	});
});

describe("/autobio migrate and profile curation", () => {
	test("pending binding, followUp prompt, agent write, next-prompt Head refresh, and pre-fold prefix scrubbing", async () => {
		const ws = workspace();
		const h = await host(ws, { model: SIGNED });
		const target = join(ws.cwd, "private", "nova.md");
		// History from before the migration, with provider-signed reasoning.
		await h.prompt("earlier work", [{ thinking: "EARLY-REASONING", signature: "sig-early", text: "done early" }]);
		expect(h.runtime.active).toBe(false);

		await h.command(`migrate nova --path ${target}`);
		expect(h.userMessages).toHaveLength(1);
		expect(h.userMessages[0]!.options).toEqual({ deliverAs: "followUp" });
		expect(h.userMessages[0]!.content).toContain('persistent agent "nova"');
		expect(h.userMessages[0]!.content).toContain(target);
		expect(h.runtime.active).toBe(true);
		expect(h.activeTools).toEqual(["read", "bash", ...OWNED_TOOL_NAMES]);
		expect(ownOverride(h.settings, "compaction.enabled")).toBe(false);
		expect(h.runtime.status(h.ctx()).agentProfile).toMatchObject({ name: "nova", path: target, loaded: false, pendingCreation: true });
		expect(h.widget).toContain("[profile pending]");
		expect(existsSync(target)).toBe(false);

		// The migration turn: the agent writes its profile mid-turn; this prompt's Head does not move.
		const migration = await h.prompt(h.userMessages[0]!.content, [
			{ thinking: "MIGRATION-REASONING", signature: "sig-migrate", tools: [{ name: "autobio_profile", args: { action: "write", body: "I am Nova. NOVA-BODY." } }] },
			{ text: "written" },
		]);
		expect(h.toolResults.at(-1)).toMatchObject({ name: "autobio_profile", isError: false });
		expect(readFileSync(target, "utf8")).toContain("name: nova");
		expect(readFileSync(target, "utf8")).toContain("NOVA-BODY");
		for (const request of migration) {
			expect(request.system[1]).toContain(target);
			expect(request.system[1]).not.toContain("NOVA-BODY");
		}
		// The Head changed when autobio activated: reasoning from before it is gone from the first
		// request on, while the open tool loop of the migration turn keeps its own.
		expect(thinkingBlocks(migration[0]!)).toEqual([]);
		expect(thinkingBlocks(migration[1]!)).toEqual(["MIGRATION-REASONING"]);
		expect(h.widget).not.toContain("[profile pending]");

		const [next] = await h.prompt("who are you now");
		expect(next!.system[1]).toContain("NOVA-BODY");
		// A second Head change before any fold: everything earlier, the migration turn included, is scrubbed.
		expect(thinkingBlocks(next!)).toEqual([]);
		expect(next!.text).toContain("done early");
		const recorded = h.states();
		expect(recorded.map(state => state.prefixGeneration)).toEqual([1, 2]);
		expect(recorded.every(state => state.segments.length === 0)).toBe(true);
		expect(new Set(recorded.map(state => state.lastSystemPromptDigest)).size).toBe(2);

		// An unchanged Head appends no state and scrubs nothing new.
		const [steady] = await h.prompt("steady", [{ thinking: "STEADY-REASONING", signature: "sig-steady", text: "fine" }]);
		expect(steady!.system[1]).toBe(next!.system[1]!);
		const [after] = await h.prompt("after steady");
		expect(thinkingBlocks(after!)).toEqual(["STEADY-REASONING"]);
		expect(h.states()).toHaveLength(2);
	});

	test("refuses to clobber an existing profile unless --overwrite; rejects reserved and malformed names", async () => {
		const ws = workspace();
		const existing = writeProfile(ws, "vega", "I am Vega. ORIGINAL.");
		const h = await host(ws);
		await h.command("migrate vega");
		expect(h.userMessages).toEqual([]);
		expect(h.runtime.active).toBe(false);
		expect(h.notices.at(-1)).toMatchObject({ type: "error" });
		expect(h.notices.at(-1)!.message).toContain("already exists");

		for (const name of ["main", "sub", "../escape"]) {
			await h.command(`migrate ${name}`);
			expect(h.userMessages).toEqual([]);
		}

		await h.command("migrate vega --overwrite");
		expect(h.userMessages).toHaveLength(1);
		expect(h.userMessages[0]!.content).toContain("read it first");
		// Even then the agent cannot overwrite blindly: the tool wants the hash of what it read.
		await h.prompt("write", [{ tools: [{ name: "autobio_profile", args: { action: "write", body: "I am someone else." } }] }, { text: "ok" }]);
		expect(h.toolResults.at(-1)).toMatchObject({ name: "autobio_profile", isError: true });
		expect(readFileSync(existing, "utf8")).toContain("ORIGINAL");
	});

	test("autobio_profile: hash-checked rewrite keeps frontmatter, enforces the 35% ceiling, and never leaves the bound path", async () => {
		const ws = workspace({ enabled: true, agentProfile: "vega", budgetTokens: 6_000 });
		const path = writeProfile(ws, "vega", "I am Vega. PROFILE-ONE.", "color: blue\ntools: read, bash\n");
		const h = await host(ws);
		await h.prompt("read", [{ tools: [{ name: "autobio_profile", args: { action: "read" } }] }, { text: "ok" }]);
		const hash = /contentHash: (\w+)/.exec(h.toolResults.at(-1)!.text)![1]!;

		// 4000 characters that estimate to 1000 tokens but tokenize to 4000: the ceiling counts real tokens.
		await h.prompt("too big", [
			{ tools: [{ name: "autobio_profile", args: { action: "write", body: "§¶†‡".repeat(1_000), expectedHash: hash } }] },
			{ text: "ok" },
		]);
		expect(h.toolResults.at(-1)!.isError).toBe(true);
		expect(h.toolResults.at(-1)!.text).toContain("The body is 4000 tokens; a profile may use at most 2100");
		expect(readFileSync(path, "utf8")).toContain("PROFILE-ONE");

		await h.prompt("stale", [{ tools: [{ name: "autobio_profile", args: { action: "write", body: "I am stale.", expectedHash: "0".repeat(64) } }] }, { text: "ok" }]);
		expect(h.toolResults.at(-1)!.isError).toBe(true);
		expect(readFileSync(path, "utf8")).toContain("PROFILE-ONE");

		await h.prompt("rewrite", [
			{ tools: [{ name: "autobio_profile", args: { action: "write", body: "I am Vega. PROFILE-TWO.", description: "Vega, curated", expectedHash: hash } }] },
			{ text: "ok" },
		]);
		expect(h.toolResults.at(-1)!.isError).toBe(false);
		const written = readFileSync(path, "utf8");
		expect(written).toContain("PROFILE-TWO");
		expect(written).not.toContain("PROFILE-ONE");
		expect(written).toContain("color: blue");
		expect(written).toContain("tools: read, bash");
		expect(written).toContain("description: Vega, curated");

		await h.command("detach");
		await h.prompt("unbound", [{ tools: [{ name: "autobio_profile", args: { action: "read" } }] }, { text: "ok" }]);
		expect(h.toolResults.at(-1)!.isError).toBe(true);
		const [detached] = await h.prompt("who am I");
		expect(detached!.system[1]).toContain(KERNEL_MARKER);
		expect(detached!.system[1]).not.toContain("PROFILE-TWO");
	});

	test("an unparseable file is replaced only under /autobio migrate --overwrite, and is never shown to the agent", async () => {
		const ws = workspace();
		const target = join(ws.cwd, "private", "nova.md");
		mkdirSync(join(ws.cwd, "private"), { recursive: true });
		writeFileSync(target, "PRIVATE-NON-PROFILE-BYTES\nno frontmatter here\n");
		const h = await host(ws);
		await h.command(`migrate nova --path ${target}`);
		expect(h.userMessages).toEqual([]);
		expect(h.notices.at(-1)!.message).toContain("already exists");

		await h.command(`migrate nova --path ${target} --overwrite`);
		expect(h.userMessages).toHaveLength(1);
		expect(h.userMessages[0]!.content).toContain("not a valid agent profile");
		expect(h.userMessages[0]!.content).not.toContain("PRIVATE-NON-PROFILE-BYTES");

		await h.prompt("read it", [{ tools: [{ name: "autobio_profile", args: { action: "read" } }] }, { text: "ok" }]);
		const read = h.toolResults.at(-1)!;
		expect(read.isError).toBe(false);
		expect(read.text).not.toContain("PRIVATE-NON-PROFILE-BYTES");
		expect(read.text).not.toContain("no frontmatter here");
		const hash = /expectedHash (\w{64})/.exec(read.text)![1]!;
		expect(hash).toBe(createHash("sha256").update(readFileSync(target)).digest("hex"));

		await h.prompt("blind write", [{ tools: [{ name: "autobio_profile", args: { action: "write", body: "I am Nova." } }] }, { text: "ok" }]);
		expect(h.toolResults.at(-1)!.isError).toBe(true);
		// Even with the grant active, only the authorized hash is accepted.
		await h.prompt("wrong hash", [
			{ tools: [{ name: "autobio_profile", args: { action: "write", body: "I am Nova.", expectedHash: "0".repeat(64) } }] },
			{ text: "ok" },
		]);
		expect(h.toolResults.at(-1)!.isError).toBe(true);
		expect(readFileSync(target, "utf8")).toContain("PRIVATE-NON-PROFILE-BYTES");

		await h.prompt("write", [
			{ tools: [{ name: "autobio_profile", args: { action: "write", body: "I am Nova. NOVA-BODY.", expectedHash: hash } }] },
			{ text: "ok" },
		]);
		expect(h.toolResults.at(-1)!.isError).toBe(false);
		const written = readFileSync(target, "utf8");
		expect(written).toContain("name: nova");
		expect(written).toContain("NOVA-BODY");
		expect(written).not.toContain("PRIVATE-NON-PROFILE-BYTES");
		const [next] = await h.prompt("who am I");
		expect(next!.system[1]).toContain("NOVA-BODY");
	});

	test("without that authorization an unparseable bound file fails closed, and a rebind revokes it", async () => {
		const ws = workspace();
		const path = writeProfile(ws, "vega", "I am Vega. PROFILE-ONE.");
		const h = await host(ws);
		await h.command("attach vega");
		// The bound file is swapped for something that is not a profile.
		const garbage = "PRIVATE-NON-PROFILE-BYTES\n";
		writeFileSync(path, garbage);
		const hash = createHash("sha256").update(garbage).digest("hex");
		await h.prompt("read and overwrite", [
			{ tools: [{ name: "autobio_profile", args: { action: "read" } }, { name: "autobio_profile", args: { action: "write", body: "I am not Vega.", expectedHash: hash } }] },
			{ text: "ok" },
		]);
		for (const result of h.toolResults.slice(-2)) {
			expect(result.isError).toBe(true);
			expect(result.text).not.toContain("PRIVATE-NON-PROFILE-BYTES");
			expect(result.text).not.toContain(hash);
		}
		expect(readFileSync(path, "utf8")).toBe(garbage);

		// The operator authorizes it, then the session is rebound: the authorization is gone.
		await h.command(`migrate vega --path ${path} --overwrite`);
		await h.command("disable");
		await h.command("enable");
		await h.prompt("try again", [{ tools: [{ name: "autobio_profile", args: { action: "write", body: "I am not Vega.", expectedHash: hash } }] }, { text: "ok" }]);
		expect(h.toolResults.at(-1)!.isError).toBe(true);
		expect(readFileSync(path, "utf8")).toBe(garbage);

		// And once used, it does not cover a second replacement of new garbage at the same path.
		await h.command(`migrate vega --path ${path} --overwrite`);
		await h.prompt("replace", [{ tools: [{ name: "autobio_profile", args: { action: "write", body: "I am Vega again.", expectedHash: hash } }] }, { text: "ok" }]);
		expect(h.toolResults.at(-1)!.isError).toBe(false);
		writeFileSync(path, garbage);
		await h.prompt("replace again", [{ tools: [{ name: "autobio_profile", args: { action: "write", body: "I am someone else.", expectedHash: hash } }] }, { text: "ok" }]);
		expect(h.toolResults.at(-1)!.isError).toBe(true);
		expect(readFileSync(path, "utf8")).toBe(garbage);
	});

	test("an overwrite grant covers exactly the authorized bytes", async () => {
		const ws = workspace();
		const target = join(ws.cwd, "private", "nova.md");
		mkdirSync(join(ws.cwd, "private"), { recursive: true });
		const sha256 = (bytes: Buffer): string => createHash("sha256").update(bytes).digest("hex");
		// Two files that differ in one byte and decode to the same text (both bytes are invalid UTF-8).
		const authorized = Buffer.from([0x2d, 0x2d, 0x2d, 0x0a, 0xff, 0x0a]);
		const swapped = Buffer.from([0x2d, 0x2d, 0x2d, 0x0a, 0xfe, 0x0a]);
		writeFileSync(target, authorized);
		const h = await host(ws);
		await h.command(`migrate nova --path ${target} --overwrite`);
		writeFileSync(target, swapped);

		await h.prompt("replace", [
			{
				tools: [
					{ name: "autobio_profile", args: { action: "read" } },
					{ name: "autobio_profile", args: { action: "write", body: "I am Nova.", expectedHash: sha256(authorized) } },
					{ name: "autobio_profile", args: { action: "write", body: "I am Nova.", expectedHash: sha256(swapped) } },
				],
			},
			{ text: "ok" },
		]);
		for (const result of h.toolResults.slice(-3)) expect(result.isError).toBe(true);
		expect(readFileSync(target).equals(swapped)).toBe(true);

		// Put the authorized bytes back: the same grant applies again, once.
		writeFileSync(target, authorized);
		await h.prompt("replace the authorized file", [
			{ tools: [{ name: "autobio_profile", args: { action: "write", body: "I am Nova. NOVA-BODY.", expectedHash: sha256(authorized) } }] },
			{ text: "ok" },
		]);
		expect(h.toolResults.at(-1)!.isError).toBe(false);
		expect(readFileSync(target, "utf8")).toContain("NOVA-BODY");
	});
});

describe("folding", () => {
	test("auto L1, agent fold with L2 halving, rewind, and resume in a new process, with zero compaction entries", async () => {
		const ws = workspace(FOLDING_CONFIG);
		const h = await host(ws);

		// The turn that crosses the auto threshold folds everything before it in the background.
		const crossing = await h.turnsUntilFold(1);
		const [first] = h.segments();
		expect(h.segments()).toHaveLength(1);
		expect(first).toMatchObject({ id: "L1-001", level: 1, startTurn: 1, endTurn: crossing - 1, authoredByModel: "mock/persona" });
		expect(h.foldCalls).toHaveLength(1);
		expect(h.foldCalls[0]!.model).toBe(PERSONA);
		expect(h.foldCalls[0]!.tools).toEqual([]);
		// Zero hindsight: the fold saw exactly the turns it replaced, and never the Tail.
		expect(canaries(h.foldCalls[0]!.text)).toEqual(Array.from({ length: crossing - 1 }, (_, i) => i + 1));
		expect(h.foldCalls[0]!.text).not.toContain(KERNEL_MARKER);
		// No request of the crossing turn was rewritten by its own fold.
		expect(h.wire.every(request => !request.text.includes(MEMORY_MARKER))).toBe(true);

		const [afterL1] = await h.prompt(turnText(crossing + 1), [{ text: "ok" }]);
		expect(afterL1!.messages[0]!.role).toBe("user");
		expect(afterL1!.text).toContain(`${MEMORY_MARKER}L1-001 · L1 · turns 1–${crossing - 1}`);
		expect(canaries(afterL1!.text)).toEqual([crossing, crossing + 1]);
		const rewindTarget = h.sm.getLeafId()!;

		// The agent folds at a pause. A second memory overflows the Middle budget, so the same cycle halves.
		const loop = await h.prompt(turnText(crossing + 2), [
			{ tools: [{ name: "autobio_fold", args: { force: true, note: "NOTE-TO-SELF pick up the parser" } }] },
			{ text: "folded" },
		]);
		expect(h.toolResults.at(-1)).toMatchObject({ name: "autobio_fold", isError: false });
		expect(h.toolResults.at(-1)!.text).toContain("takes effect when the current turn ends");
		expect(h.toolResults.at(-1)!.text).toContain("NOTE-TO-SELF");
		const agentFolds = h.foldCalls.slice(1);
		expect(agentFolds).toHaveLength(2);
		expect(canaries(agentFolds[0]!.text)).toEqual([crossing, crossing + 1]);
		expect(agentFolds[1]!.text).toContain("<memories_to_merge");
		for (const call of agentFolds) expect(call.text).not.toContain("NOTE-TO-SELF");
		// Deferred: the open tool loop still runs on the view it started with.
		expect(loop[1]!.text).toContain(`${MEMORY_MARKER}L1-001`);
		expect(canaries(loop[1]!.text)).toEqual([crossing, crossing + 1, crossing + 2]);
		// Published at agent_end.
		expect(h.segments().map(s => [s.id, s.level, s.startTurn, s.endTurn])).toEqual([["L2-003", 2, 1, crossing + 1]]);
		expect(h.segments()[0]!.childIds).toEqual(["L1-001", "L1-002"]);
		expect(h.runtime.snapshot(h.ctx()).state.lastRolloverNote?.text).toBe("NOTE-TO-SELF pick up the parser");

		const [afterL2] = await h.prompt(turnText(crossing + 3), [{ text: "ok" }]);
		expect(afterL2!.text).toContain(`${MEMORY_MARKER}L2-003 · L2 · turns 1–${crossing + 1}`);
		expect(afterL2!.text).not.toContain(`${MEMORY_MARKER}L1-`);
		expect(canaries(afterL2!.text)).toEqual([crossing + 2, crossing + 3]);
		expect(afterL2!.text).toContain("NOTE-TO-SELF");

		// Rewind to before the agent fold: the newest state still valid on that branch is L1-001 alone.
		h.sm.data.leafId = rewindTarget;
		await h.emit("session_tree", { newLeafId: rewindTarget, oldLeafId: null });
		expect(h.segments().map(s => s.id)).toEqual(["L1-001"]);
		const [rewound] = await h.prompt("after rewind", [{ text: "ok" }]);
		expect(rewound!.text).toContain(`${MEMORY_MARKER}L1-001`);
		expect(rewound!.text).not.toContain("L2-003");
		expect(canaries(rewound!.text)).toEqual([crossing, crossing + 1]);

		// Resume in a new process: state is recovered from the branch alone.
		const resumed = await host(ws, { store: h.sm.store, sessionId: h.sm.sessionId });
		expect(resumed.segments().map(s => s.id)).toEqual(["L1-001"]);
		const [afterResume] = await resumed.prompt("after resume", [{ text: "ok" }]);
		expect(afterResume!.text).toContain(`${MEMORY_MARKER}L1-001`);
		expect(afterResume!.system[1]).toContain(KERNEL_MARKER);
		expect(canaries(afterResume!.text)).toEqual([crossing, crossing + 1]);

		// The raw log: nothing compacted, every turn still there.
		const all = [...h.sm.data.entries.values()];
		expect(all.filter(entry => entry.type === "compaction")).toEqual([]);
		const rawUsers = all.filter(entry => entry.message?.role === "user").map(entry => JSON.stringify(entry.message));
		for (let turn = 1; turn <= crossing + 3; turn++) expect(rawUsers.some(raw => raw.includes(`CANARY-T${turn} `))).toBe(true);
	});

	test("/autobio fold: soft-threshold gate, --force, immediate activation while idle, inspect and reset-state", async () => {
		const h = await host(workspace(FOLDING_CONFIG));
		for (let turn = 1; turn <= 3; turn++) await h.prompt(turnText(turn), [{ text: "ok" }]);
		await h.command("fold");
		expect(h.foldCalls).toEqual([]);
		expect(h.sentMessages.at(-1)).toMatchObject({ customType: "autobio-fold", display: true, excludeFromContext: true });
		expect(h.sentMessages.at(-1)!.content).toContain("below the soft threshold");

		await h.command("fold --force");
		expect(h.foldCalls).toHaveLength(1);
		expect(h.segments().map(s => [s.id, s.startTurn, s.endTurn])).toEqual([["L1-001", 1, 2]]);
		expect(h.sentMessages.at(-1)!.content).toStartWith("Folded into L1-001 (turns 1–2).");
		expect(h.sentMessages.at(-1)!.content).not.toContain("when the current turn ends");

		await h.command("inspect");
		expect(h.sentMessages.at(-1)).toMatchObject({ customType: "autobio-inspect", display: true, excludeFromContext: true });
		expect(h.sentMessages.at(-1)!.content).toContain("L1-001 · L1 · turns 1–2");
		await h.command("inspect L1-001");
		expect(h.sentMessages.at(-1)!.content).toContain("MEM-T1 MEM-T2");

		await h.command("reset-state");
		expect(h.segments()).toEqual([]);
		const [verbatim] = await h.prompt(turnText(4), [{ text: "ok" }]);
		expect(verbatim!.text).not.toContain(MEMORY_MARKER);
		expect(canaries(verbatim!.text)).toEqual([1, 2, 3, 4]);
		// Segment ids are never reused after a reset.
		await h.command("fold --force");
		expect(h.segments().map(s => s.id)).toEqual(["L1-002"]);
	});

	test("tailTokens folds completed turns the configured Tail would keep, below the soft threshold, never the running turn", async () => {
		// A Tail of 2000 tokens holds four ~410-token turns, and four turns stay far below the soft threshold.
		const h = await host(workspace({ ...FOLDING_CONFIG, budgetTokens: 12_000, tailTokens: 2_000 }));
		for (let turn = 1; turn <= 2; turn++) await h.prompt(turnText(turn), [{ text: `ok ${turn}` }]);
		await h.prompt(turnText(3), [{ tools: [{ name: "autobio_fold", args: { force: true } }] }, { text: "ok 3" }]);
		expect(h.toolResults.at(-1)!.text).toStartWith("Fold noop:");
		expect(h.foldCalls).toEqual([]);

		const loop = await h.prompt(turnText(4), [
			{ tools: [{ name: "autobio_fold", args: { tailTokens: 0, note: "NOTE-TO-SELF after the tight fold" } }] },
			{ text: "ok 4" },
		]);
		expect(h.toolResults.at(-1)).toMatchObject({ name: "autobio_fold", isError: false });
		expect(h.toolResults.at(-1)!.text).toStartWith("Folded into L1-001 (turns 1–3).");
		expect(h.foldCalls).toHaveLength(1);
		// Zero hindsight holds with an empty Tail: the running turn and the note are not in the fold request.
		expect(canaries(h.foldCalls[0]!.text)).toEqual([1, 2, 3]);
		expect(h.foldCalls[0]!.text).not.toContain("NOTE-TO-SELF");
		expect(canaries(loop[1]!.text)).toEqual([1, 2, 3, 4]);
		const [next] = await h.prompt(turnText(5), [{ text: "ok 5" }]);
		expect(next!.text).toContain(`${MEMORY_MARKER}L1-001 · L1 · turns 1–3`);
		expect(canaries(next!.text)).toEqual([4, 5]);
		expect(next!.text).toContain("NOTE-TO-SELF");

		await h.command("fold --tail many");
		expect(h.notices.at(-1)).toMatchObject({ type: "warning" });
		expect(h.notices.at(-1)!.message).toStartWith("usage: /autobio fold");
		expect(h.foldCalls).toHaveLength(1);
		// A value above the configured Tail is clamped to it: nothing lies outside that Tail yet.
		await h.command("fold --tail 999999");
		expect(h.sentMessages.at(-1)!.content).toStartWith("Fold noop:");
		await h.command("fold --tail 0");
		expect(h.segments().map(s => [s.id, s.startTurn, s.endTurn])).toEqual([
			["L1-001", 1, 3],
			["L1-002", 4, 4],
		]);
	});

	describe("a background fold whose provider answers only after the session moved on", () => {
		/** A host over the auto threshold with one fold request held open; `release` lets every held request answer. */
		async function hostWithFoldInFlight(): Promise<{ h: FakeHost; session: string; release: () => Promise<void> }> {
			const h = await host(workspace(FOLDING_CONFIG));
			const gate = Promise.withResolvers<void>();
			h.foldGate = gate.promise;
			for (let turn = 1; h.foldCalls.length === 0; turn++) await h.prompt(turnText(turn), [{ text: "ok" }]);
			expect(h.foldCalls).toHaveLength(1);
			expect(h.widget).toContain("[folding...]");
			return {
				h,
				session: h.sm.sessionId,
				release: async () => {
					gate.resolve();
					await h.runtime.fold.whenIdle();
					// One macrotask later every continuation of an already-replaced fold has run as well.
					await nextMacrotask();
				},
			};
		}

		function foldedStates(h: FakeHost, session: string): AutobioStateV1[] {
			return [...h.sm.store.sessions.get(session)!.entries.values()]
				.filter(entry => entry.customType === STATE_ENTRY_TYPE)
				.map(entry => entry.data as AutobioStateV1)
				.filter(state => state.segments.length > 0);
		}

		test("session switch: the fold is dropped and neither session receives it", async () => {
			const { h, session, release } = await hostWithFoldInFlight();
			h.sm.startNew();
			await h.emit("session_switch", { reason: "new", previousSessionFile: undefined });
			const cancelled = h.runtime.fold.inFlight;
			expect(cancelled).toBe(false);
			await release();
			expect(foldedStates(h, session)).toEqual([]);
			expect(foldedStates(h, h.sm.sessionId)).toEqual([]);
			const [request] = await h.prompt("in the new session", [{ text: "ok" }]);
			expect(request!.text).not.toContain(MEMORY_MARKER);
		});

		test("model change: the old model's memory is discarded and the new model writes its own", async () => {
			const { h, session, release } = await hostWithFoldInFlight();
			h.model = OTHER;
			await h.prompt("on another model", [{ text: "ok" }]);
			// The switch was noticed at the prompt; the turn's end started a fresh fold on the new model.
			expect(h.foldCalls.map(call => call.model)).toEqual([PERSONA, OTHER]);
			await release();
			const folded = foldedStates(h, session);
			expect(folded.length).toBeGreaterThan(0);
			expect(folded.flatMap(state => state.segments.map(segment => segment.authoredByModel))).not.toContain("mock/persona");
			expect(h.segments().map(segment => segment.authoredByModel)).toEqual(["mock/other"]);
		});

		test("reset-state: the fold is dropped and the view stays verbatim", async () => {
			const { h, session, release } = await hostWithFoldInFlight();
			await h.command("reset-state");
			const cancelled = h.runtime.fold.inFlight;
			expect(cancelled).toBe(false);
			await release();
			expect(foldedStates(h, session)).toEqual([]);
			expect(h.segments()).toEqual([]);
		});

		test("secrets.enabled turned on: the fold is aborted at the next hook and never committed", async () => {
			const { h, session, release } = await hostWithFoldInFlight();
			lookup("secrets.enabled")!.override(h.settings, "on");
			await h.prompt("after the policy change", [{ text: "ok" }]);
			const cancelled = h.runtime.fold.inFlight;
			expect(cancelled).toBe(false);
			await release();
			expect(foldedStates(h, session)).toEqual([]);
			expect(h.foldCalls).toHaveLength(1);
			expect(h.widget).toContain("[secrets-paused]");
			const [request] = await h.prompt("still verbatim", [{ text: "ok" }]);
			expect(request!.text).not.toContain(MEMORY_MARKER);
		});
	});

	test("secrets.enabled: the view and suppression stay, folds and scouts fail closed", async () => {
		const settings = Settings.isolated({ "secrets.enabled": "auto" });
		const h = await host(workspace(FOLDING_CONFIG), { settings });
		expect(h.runtime.active).toBe(true);
		for (let turn = 1; turn <= 9; turn++) await h.prompt(turnText(turn), [{ text: "ok" }]);
		await h.runtime.fold.whenIdle();
		expect(h.foldCalls).toEqual([]);
		expect(h.widget).toContain("[secrets-paused]");
		expect(await h.emit("session_before_compact")).toEqual({ cancel: true });

		await h.command("fold --force");
		expect(h.foldCalls).toEqual([]);
		expect(h.sentMessages.at(-1)).toMatchObject({ customType: "autobio-fold", display: true, excludeFromContext: true });
		expect(h.sentMessages.at(-1)!.content).toStartWith("Fold blocked:");
		await h.prompt("use tools", [
			{ tools: [{ name: "autobio_fold", args: { force: true } }, { name: "autobio_scout", args: { query: "where is CANARY-T2" } }, { name: "autobio_search", args: { query: "CANARY-T2" } }] },
			{ text: "ok" },
		]);
		const [fold, scout, search] = h.toolResults.slice(-3);
		expect(fold).toMatchObject({ name: "autobio_fold", isError: true });
		expect(scout).toMatchObject({ name: "autobio_scout", isError: true });
		expect(scout!.text).toContain("secret obfuscation");
		// Deterministic retrieval never leaves the process and keeps working.
		expect(search).toMatchObject({ name: "autobio_search", isError: false });
		expect(search!.text).toContain("turn 2");
		expect(h.foldCalls).toEqual([]);
		expect(h.states().every(state => state.segments.length === 0)).toBe(true);
	});

	test("a giant turn is reported unfit instead of being truncated or sent to the folding model", async () => {
		const h = await host(workspace(FOLDING_CONFIG));
		await h.prompt(`GIANT ${"x".repeat(40_000)}`, [{ text: "ok" }]);
		await h.runtime.fold.whenIdle();
		// Alone it is the Tail: nothing to fold yet, and the status says why the context is over.
		expect(h.foldCalls).toEqual([]);
		expect(h.runtime.unfitReason).toContain("verbatim Tail alone");
		expect(h.widget).toContain("[unfit]");

		await h.prompt(turnText(2), [{ text: "ok" }]);
		await h.runtime.fold.whenIdle();
		// Now it is the oldest unfolded turn, and no fold request can hold it.
		expect(h.foldCalls).toEqual([]);
		expect(h.runtime.unfitReason).toBeDefined();
		expect(h.runtime.status(h.ctx()).unfitReason).toBe(h.runtime.unfitReason);
		expect(h.widget).toContain("[unfit]");
		expect(h.states().every(state => state.segments.length === 0)).toBe(true);
		const [request] = await h.prompt(turnText(3), [{ text: "ok" }]);
		expect(request!.text).toContain("GIANT");
		await h.command("fold --force");
		expect(h.sentMessages.at(-1)).toMatchObject({ customType: "autobio-fold", display: true, excludeFromContext: true });
		expect(h.sentMessages.at(-1)!.content).toStartWith("Fold unfit:");
	});

	test("signed reasoning: pre-fold Tail turns lose it, post-fold tool loops replay it by reference", async () => {
		const h = await host(workspace(FOLDING_CONFIG), { model: SIGNED });
		let turn = 0;
		let folded = false;
		while (!folded) {
			turn++;
			await h.prompt(turnText(turn), [{ thinking: `REASONING-T${turn}`, signature: `sig-${turn}`, text: `ok ${turn}` }]);
			await h.runtime.fold.whenIdle();
			folded = h.segments().length > 0;
		}
		// Turn `turn` is the pre-fold Tail: its signature was issued behind the unfolded prefix.
		const loop = await h.prompt(turnText(turn + 1), [
			{ thinking: "LOOP-REASONING", signature: "sig-loop", tools: [{ name: "bash", args: { command: "make" } }] },
			{ thinking: "LOOP-REASONING-2", signature: "sig-loop-2", tools: [{ name: "bash", args: { command: "make test" } }] },
			{ text: "built" },
		]);
		expect(loop[0]!.text).toContain(MEMORY_MARKER);
		expect(loop[0]!.text).toContain(`ok ${turn}`);
		for (const request of loop) expect(request.text).not.toContain(`REASONING-T${turn}`);
		// The post-fold loop replays its signed blocks exactly as persisted.
		expect(thinkingBlocks(loop[1]!)).toEqual(["LOOP-REASONING"]);
		expect(thinkingBlocks(loop[2]!)).toEqual(["LOOP-REASONING", "LOOP-REASONING-2"]);
		const persisted = h.entries().filter(entry => entry.message?.role === "assistant").map(entry => entry.message!);
		const replayed = loop[2]!.messages.filter(message => message.role === "assistant").slice(-2);
		expect(replayed).toEqual(persisted.slice(-3, -1));
		expect(JSON.stringify(replayed)).toContain("sig-loop-2");
		// Still intact on the next prompt: nothing changed the prefix since.
		const [next] = await h.prompt(turnText(turn + 2), [{ text: "ok" }]);
		expect(thinkingBlocks(next!)).toEqual(["LOOP-REASONING", "LOOP-REASONING-2"]);
		// Same prefix on every request after the fold: the memory block is byte-stable.
		expect(next!.messages[0]).toEqual(loop[0]!.messages[0]!);
	});

	describe("a fold that finishes while one long tool loop is running", () => {
		interface LongLoop {
			h: FakeHost;
			loop: WireRequest[];
			reasoning: string[];
			/** Index of the loop reply after whose turn the fold was first found staged. */
			stagedAfterReply: number;
			/** Whether the unfolded context had reached the hard threshold by the loop's last tool step. */
			crossedHard: boolean;
		}

		/** Three foldable turns, then one autonomous turn of 12 steps that each add ~400 tokens and a tool call. */
		async function longLoop(loopModel: Model, signed: boolean, onStaged?: (h: FakeHost) => void): Promise<LongLoop> {
			const h = await host(workspace(FOLDING_CONFIG), { model: loopModel });
			for (let turn = 1; turn <= 3; turn++) await h.prompt(turnText(turn), [{ text: `ok ${turn}` }]);
			expect(h.foldCalls).toEqual([]);
			let stagedAfterReply = -1;
			let crossedHard = false;
			const steps: ReplySpec[] = Array.from({ length: 12 }, (_, step) => ({
				thinking: `STEP-REASONING-${step}`,
				...(signed ? { signature: `sig-step-${step}` } : {}),
				text: turnText(100 + step),
				tools: [{ name: "bash", args: { command: `step ${step}` } }],
				afterTurn: async running => {
					await running.runtime.fold.whenIdle();
					if (stagedAfterReply < 0 && running.runtime.fold.hasStaged) {
						stagedAfterReply = step;
						onStaged?.(running);
					}
					const measured = running.runtime.measure(running.ctx())!;
					if (running.segments().length === 0 && measured.compiledTokens >= measured.budgets.hardThresholdTokens) crossedHard = true;
				},
			}));
			const loop = await h.prompt("long autonomous work", [...steps, { text: "finished" }]);
			expect(h.foldCalls).toHaveLength(1);
			expect(canaries(h.foldCalls[0]!.text)).toEqual([1, 2, 3]);
			expect(stagedAfterReply).toBeGreaterThanOrEqual(0);
			return { h, loop, reasoning: steps.map((_, step) => `STEP-REASONING-${step}`), stagedAfterReply, crossedHard };
		}

		test("signed loop: the prefix never changes under it, even past the hard threshold; delivers one prefix-stable aside and auto-wakes once published", async () => {
			const { h, loop, reasoning, crossedHard } = await longLoop(SIGNED, true);
			expect(crossedHard).toBe(true);
			for (const request of loop) expect(request.text).not.toContain(MEMORY_MARKER);
			expect(canaries(loop.at(-1)!.text).slice(0, 3)).toEqual([1, 2, 3]);
			expect(thinkingBlocks(loop.at(-1)!)).toEqual(reasoning);
			// Once past hard threshold with a staged fold on a signed model, ONE persisted aside nudge is delivered
			// at a step boundary, and every subsequent request keeps the previous request as an EXACT prefix.
			const nudges = h.sentMessages.filter(m => m.customType === "autobio-nudge");
			expect(nudges).toHaveLength(1);
			expect(nudges[0]).toMatchObject({ customType: "autobio-nudge", display: false, options: { deliverAs: "aside" } });
			expect(loop.some(r => r.text.includes("End your turn now") && r.text.includes("L1-001"))).toBe(true);
			for (let i = 1; i < loop.length; i++) {
				const prev = loop[i - 1]!.messages;
				expect(loop[i]!.messages.slice(0, prev.length)).toEqual(prev);
			}
			// Activated when the loop closed cleanly, and in interactive TUI mode an autobio-resume wake is queued automatically.
			expect(h.segments().map(segment => segment.id)).toEqual(["L1-001"]);
			expect(h.sentMessages.at(-1)).toMatchObject({
				customType: "autobio-resume",
				display: true,
				options: { triggerTurn: true },
			});
			expect(h.sentMessages.at(-1)!.content).toContain("Published staged memory (L1-001)");
			const [next] = await h.prompt("after the loop", [{ text: "ok" }]);
			expect(next!.text).toContain(`${MEMORY_MARKER}L1-001`);
			expect(canaries(next!.text).filter(turn => turn <= 3)).toEqual([]);
			// The loop's signed blocks were issued behind the old prefix: none is replayed behind the new one.
			expect(thinkingBlocks(next!)).toEqual([]);
			expect(next!.text).toContain("CANARY-T100");
		});

		test("empty abort at run end publishes a staged fold without triggering auto-wake even when previous branch reply was stop", async () => {
			const h = await host(workspace({ ...FOLDING_CONFIG, budgetTokens: 20_000, autoThresholdRatio: 0.9, tailTokens: 400 }), { model: SIGNED });
			await h.prompt(turnText(1), [{ text: "ok 1" }]);
			await h.prompt(turnText(2), [{ text: "ok 2" }]);
			// Previous branch reply (turn 2) ended with `stop`. While turn 3 streams, an operator fold stages
			// (`h.idle` is false), then the operator interrupts with an empty aborted reply. Auto-wake MUST check
			// the current run's terminal `turn_end.message.stopReason` ("aborted"), NOT turn 2's replayable `stop`.
			await h.prompt("turn 3 interrupted", [
				{
					empty: true,
					stopReason: "aborted",
					beforeFinish: async fh => {
						await fh.command("fold --force");
						expect(fh.runtime.fold.hasStaged).toBe(true);
					},
				},
			]);
			expect(h.segments().map(segment => segment.id)).toEqual(["L1-001"]);
			expect(h.sentMessages.filter(m => m.customType === "autobio-resume")).toEqual([]);
		});

		test("unsigned chat-completions loop: the fold waits, then activates mid loop before the hard threshold is crossed", async () => {
			const { h, loop, reasoning, stagedAfterReply, crossedHard } = await longLoop(PERSONA, false);
			const firstWithMemory = loop.findIndex(request => request.text.includes(MEMORY_MARKER));
			// The request right after the fold finished still runs on the old view...
			expect(loop[stagedAfterReply + 1]!.text).not.toContain(MEMORY_MARKER);
			expect(firstWithMemory).toBeGreaterThan(stagedAfterReply + 1);
			// ...and the fold activates inside the loop, once the unfolded view has reached the hard threshold.
			expect(crossedHard).toBe(true);
			expect(firstWithMemory).toBeLessThan(loop.length - 1);
			expect(loop[firstWithMemory]!.text.length).toBeLessThan(loop[firstWithMemory - 1]!.text.length);
			for (const request of loop.slice(firstWithMemory)) expect(canaries(request.text).filter(turn => turn <= 3)).toEqual([]);
			// Plain reasoning text is what such a provider wants back: the loop keeps all of it.
			expect(thinkingBlocks(loop.at(-1)!)).toEqual(reasoning);
			expect(h.segments().map(segment => segment.id)).toEqual(["L1-001"]);
		});

		test("secrets.enabled turning on while the fold waits to activate drops it", async () => {
			const { h, loop } = await longLoop(SIGNED, true, staged => {
				lookup("secrets.enabled")!.override(staged.settings, "on");
			});
			for (const request of loop) expect(request.text).not.toContain(MEMORY_MARKER);
			expect(h.runtime.fold.hasStaged).toBe(false);
			expect(h.segments()).toEqual([]);
			expect(h.states().every(state => state.segments.length === 0)).toBe(true);
			expect(h.widget).toContain("[secrets-paused]");
		});
	});

	test("loop-end notices that do not end the conversation's turn never activate a fold", async () => {
		const h = await host(workspace(FOLDING_CONFIG), { model: SIGNED });
		const gate = Promise.withResolvers<void>();
		h.foldGate = gate.promise;
		for (let turn = 1; h.foldCalls.length === 0; turn++) await h.prompt(turnText(turn), [{ text: "ok" }]);
		// The next loop is already streaming when the fold finishes, so it stays staged.
		h.idle = false;
		await h.emit("agent_start");
		gate.resolve();
		await h.runtime.fold.whenIdle();
		expect(h.runtime.fold.hasStaged).toBe(true);
		// A pause the run continues from...
		await h.emit("agent_end", { messages: [], willContinue: true });
		expect(h.runtime.fold.hasStaged).toBe(true);
		// ...and the previous loop's end, delivered late, even if the host looks idle at that instant.
		h.idle = true;
		await h.emit("agent_end", { messages: [] });
		expect(h.runtime.fold.hasStaged).toBe(true);
		expect(h.segments()).toEqual([]);
		// The end of the loop that is actually running activates it.
		await h.emit("turn_end", { turnIndex: 0, message: {}, toolResults: [] });
		await h.emit("agent_end", { messages: [] });
		expect(h.segments().map(segment => segment.id)).toEqual(["L1-001"]);
	});

	test("replies produced while disabled are fenced when autobiographical context is enabled again", async () => {
		const h = await host(workspace({ enabled: true }), { model: SIGNED });
		await h.prompt("one", [{ thinking: "ACTIVE-REASONING", signature: "sig-active", text: "a" }]);
		await h.command("disable");
		const [off] = await h.prompt("two", [{ thinking: "DISABLED-REASONING", signature: "sig-disabled", text: "b" }]);
		expect(off!.system).toEqual(BASE_SYSTEM);
		expect(thinkingBlocks(off!)).toEqual(["ACTIVE-REASONING"]);

		// Same Head digest as before the pause, yet the reply in between never saw that Head.
		await h.command("enable");
		const [on] = await h.prompt("three", [{ text: "c" }]);
		expect(on!.system[1]).toContain(KERNEL_MARKER);
		expect(thinkingBlocks(on!)).toEqual([]);
		expect(on!.text).toContain('"text":"b"');
		expect(h.states().map(state => [state.prefixGeneration, state.lastSystemPromptDigest === null])).toEqual([
			[1, false],
			[1, true],
			[2, false],
		]);

		// Toggling with no prompt in between leaves the prefix alone.
		await h.command("disable");
		await h.command("enable");
		await h.prompt("four", [{ thinking: "LATER-REASONING", signature: "sig-later", text: "d" }]);
		const [five] = await h.prompt("five", [{ text: "e" }]);
		expect(thinkingBlocks(five!)).toEqual(["LATER-REASONING"]);
		expect(h.states()).toHaveLength(3);
	});

	test("a headless run does not settle before the fold it started is published", async () => {
		const h = await host(workspace(FOLDING_CONFIG), { hasUI: false });
		const gate = Promise.withResolvers<void>();
		h.foldGate = gate.promise;
		let segmentsAtSettle: string[] = [];
		h.onSettle = settled => {
			segmentsAtSettle = settled.segments().map(segment => segment.id);
		};
		for (let turn = 1; h.foldCalls.length === 0; turn++) {
			const running = h.prompt(turnText(turn), [{ text: "ok" }]);
			if ((await Promise.race([running, nextMacrotask()])) !== "pending") continue;
			// The run is parked in session_stop on the slow fold; nothing is published yet.
			expect(h.foldCalls).toHaveLength(1);
			expect(h.segments()).toEqual([]);
			gate.resolve();
			await running;
		}
		// Published before the run settled: the process may exit there and the next one resumes behind the fold.
		expect(segmentsAtSettle).toEqual(["L1-001"]);
		expect(h.states().at(-1)!.commitLeafEntryId).toBe(h.entries().at(-2)!.id);
	});

	test("an interactive session never holds a run open for a fold", async () => {
		const h = await host(workspace(FOLDING_CONFIG));
		h.foldGate = Promise.withResolvers<void>().promise;
		for (let turn = 1; h.foldCalls.length === 0; turn++) {
			expect(await Promise.race([h.prompt(turnText(turn), [{ text: "ok" }]), nextMacrotask()])).not.toBe("pending");
		}
		expect(h.widget).toContain("[folding...]");
	});

	test("a batch dequeued mid tool loop keeps the Head of the running prompt", async () => {
		const ws = workspace({ enabled: true, agentProfile: "vega" });
		const path = writeProfile(ws, "vega", "I am Vega. PROFILE-ONE.");
		const h = await host(ws);
		let steered: { systemPrompt?: string[] } | undefined;
		await h.prompt("work", [
			{
				tools: [{ name: "bash" }],
				afterTurn: async running => {
					// The profile changes on disk while the tool loop is open, then a queued message is prepared.
					writeFileSync(path, readFileSync(path, "utf8").replace("PROFILE-ONE", "PROFILE-TWO"));
					steered = (await running.emit("before_agent_start", { reason: "prompt", prompt: "steer", systemPrompt: BASE_SYSTEM })) as typeof steered;
				},
			},
			{ text: "ok" },
		]);
		expect(steered?.systemPrompt?.[1]).toContain("PROFILE-ONE");
		expect(steered?.systemPrompt?.[1]).not.toContain("PROFILE-TWO");
		expect(h.states()).toHaveLength(1);
		const [next] = await h.prompt("next prompt");
		expect(next!.system[1]).toContain("PROFILE-TWO");
		expect(h.states().map(state => state.prefixGeneration)).toEqual([1, 2]);
	});
});

describe("retrieval tools and reports", () => {
	test("autobio_scout runs on scoutModel, else @smol, else the active model, and drops unverifiable quotes", async () => {
		const scout = async (config: Record<string, unknown>, smol: Model | undefined): Promise<FakeHost> => {
			const h = await host(workspace({ enabled: true, ...config }));
			h.smol = smol;
			await h.prompt(turnText(1));
			await h.prompt(turnText(2));
			await h.prompt("look it up", [{ tools: [{ name: "autobio_scout", args: { query: "Where is CANARY-T2 named?", scouts: 1 } }] }, { text: "ok" }]);
			return h;
		};
		const configured = await scout({ scoutModel: "mock/other" }, SIGNED);
		expect(configured.scoutModels).toEqual([OTHER]);
		const result = configured.toolResults.at(-1)!;
		expect(result).toMatchObject({ name: "autobio_scout", isError: false });
		expect(result.text).toContain('"CANARY-T2"');
		expect(result.text).toContain("· turn 2 · user");
		expect(result.text).toContain("1 unverifiable finding(s) dropped");
		expect(result.text).not.toContain("words that are not in the entry");

		expect((await scout({ scoutModel: "missing/model" }, SIGNED)).scoutModels).toEqual([SIGNED]);
		expect((await scout({}, undefined)).scoutModels).toEqual([PERSONA]);
		// A role that resolves to a transport autobio rejects is skipped, not used.
		expect((await scout({}, CURSOR)).scoutModels).toEqual([PERSONA]);
	});

	test("timeline, search and paginated read reach folded history verbatim", async () => {
		const h = await host(workspace(FOLDING_CONFIG));
		for (let turn = 1; turn <= 3; turn++) await h.prompt(turnText(turn), [{ text: `ok ${turn}` }]);
		await h.command("fold --force");
		await h.prompt("recall", [
			{ tools: [{ name: "autobio_timeline" }, { name: "autobio_search", args: { query: "CANARY-T1" } }, { name: "autobio_read", args: { segmentId: "L1-001", maxChars: 500 } }] },
			{ text: "ok" },
		]);
		const [timeline, search, read] = h.toolResults.slice(-3);
		expect(timeline!.text).toContain("L1-001");
		expect(search!.text).toContain("· turn 1 ·");
		expect(search!.text).toContain("· L1-001");
		expect(read!.text).toContain("turn 1 · user");
		expect(read!.text).toContain("CANARY-T1 In step 0 of turn 1");
		const cursor = /pass cursor "([^"]+)"/.exec(read!.text)![1]!;
		await h.prompt("more", [{ tools: [{ name: "autobio_read", args: { segmentId: "L1-001", maxChars: 500, cursor } }] }, { text: "ok" }]);
		const second = h.toolResults.at(-1)!.text;
		// The second page continues inside the same long entry instead of truncating it.
		expect(second).toContain("turn 1 · user");
		expect(second).not.toContain("CANARY-T1 In step 0");
		expect(second).toMatch(/of turn 1 the quiet river/);
	});

	test("/autobio status, config, profile and an unknown subcommand", async () => {
		const ws = workspace({ enabled: true, agentProfile: "vega" });
		writeProfile(ws, "vega", "I am Vega. PROFILE-ONE.");
		const h = await host(ws);
		await h.prompt("hello");
		await h.command("");
		const statusMsg = h.sentMessages.at(-1)!;
		expect(statusMsg).toMatchObject({
			customType: "autobio-status",
			display: true,
			excludeFromContext: true,
			options: { triggerTurn: false },
		});
		expect(statusMsg.content).toContain("**omp-autobio:** active");
		expect(statusMsg.content).toContain("`mock/persona`");
		expect(statusMsg.content).toContain(`vega at ${join(ws.agentDir, "agents", "vega.md")}`);
		expect(statusMsg.content).toContain("11 host setting(s) overridden");
		// A persistent report block must NEVER enter snapshot records or leak into the next model prompt.
		expect(h.runtime.snapshot(h.ctx()).records.every(r => r.customType !== "autobio-status")).toBe(true);
		await h.command("config");
		expect(h.sentMessages.at(-1)).toMatchObject({ customType: "autobio-config", display: true, excludeFromContext: true });
		expect(h.sentMessages.at(-1)!.content).toContain('"enabled": true');
		expect(h.sentMessages.at(-1)!.content).toContain(`workspace:${join(ws.cwd, ".omp", "autobio.json")}`);
		await h.command("profile");
		expect(h.sentMessages.at(-1)).toMatchObject({ customType: "autobio-profile", display: true, excludeFromContext: true });
		expect(h.sentMessages.at(-1)!.content).toContain("I am Vega. PROFILE-ONE.");
		const [afterReports] = await h.prompt("continue after reports", [{ text: "ok" }]);
		expect(afterReports!.text).not.toContain("autobio-status");
		expect(afterReports!.text).not.toContain("11 host setting(s) overridden");
		await h.command("frobnicate");
		expect(h.notices.at(-1)).toMatchObject({ type: "warning" });
		expect(h.notices.at(-1)!.message).toContain('Unknown subcommand "frobnicate"');
	});

	test("explicit autobio_fold with tailTokens/note supersedes an in-flight background auto-fold", async () => {
		const bgGate = Promise.withResolvers<void>();
		const h = await host(workspace(FOLDING_CONFIG));
		h.foldGate = bgGate.promise;
		for (let turn = 1; h.foldCalls.length === 0; turn++) await h.prompt(turnText(turn), [{ text: "ok" }]);
		// Crossing autoThresholdRatio launched a detached background fold blocked on bgGate.
		expect(h.runtime.fold.inFlightKind).toBe("background");
		expect(h.foldCalls).toHaveLength(1);

		// Let the explicit fold complete immediately while the superseded background fold stays hung on bgGate.
		h.foldGate = undefined;
		await h.prompt("natural pause", [
			{ tools: [{ name: "autobio_fold", args: { tailTokens: 0, note: "Next: cache" } }] },
			{ text: "folded cleanly" },
		]);
		const foldResult = h.toolResults.at(-1)!;
		expect(foldResult.isError).toBe(false);
		expect(foldResult.text).toContain("Folded");
		expect(h.states().at(-1)?.lastRolloverNote?.text).toBe("Next: cache");

		// Releasing the stale background fold afterwards must not clobber the committed state or stage a duplicate.
		bgGate.resolve();
		await h.runtime.fold.whenIdle();
		expect(h.runtime.fold.hasStaged).toBe(false);
		expect(h.states().at(-1)?.lastRolloverNote?.text).toBe("Next: cache");
	});

	test("explicit autobio_fold with tailTokens/note supersedes an already-staged background auto-fold without dropping immediate folds", async () => {
		const h = await host(workspace(FOLDING_CONFIG));
		// Trigger a background auto-fold with a distinct marker and hold it open.
		const bgGate = Promise.withResolvers<void>();
		h.foldGate = bgGate.promise;
		h.foldResponder = () => "I remember BG-STAGED-DISCARDED from the background fold.";
		for (let turn = 1; h.foldCalls.length === 0; turn++) await h.prompt(turnText(turn), [{ text: "ok" }]);
		expect(h.runtime.fold.inFlightKind).toBe("background");

		// Release the background fold while idle=false so it stages without auto-publishing on the branch.
		h.idle = false;
		bgGate.resolve();
		await h.runtime.fold.whenIdle();
		expect(h.runtime.fold.stagedKind).toBe("background");
		expect(h.segments()).toHaveLength(0);

		// Call requestFold directly while the background fold is still staged (no before_agent_start in between):
		// this directly exercises dropStagedBackground() and replaces it with the explicit fold.
		const callsBefore = h.foldCalls.length;
		h.foldGate = undefined;
		h.foldResponder = () => "I remember EXPLICIT-OVERRIDE with tail=0 and note.";
		const outcome = await h.runtime.requestFold(h.ctx(), { tailTokens: 0, note: "Next: staged-override" });
		expect(outcome.result.status).toBe("folded");
		expect(outcome.deferred).toBe(true);
		expect(h.foldCalls.length).toBeGreaterThan(callsBefore);
		expect(h.runtime.fold.stagedKind).toBe("immediate");

		// Activate at idle and verify the explicit fold landed while the superseded background fold never did.
		h.idle = true;
		const statesBeforePublish = h.states().length;
		expect(h.runtime.publishStaged(h.ctx())).toBe(true);
		expect(h.states()).toHaveLength(statesBeforePublish + 1);
		expect(h.states().at(-1)!.lastRolloverNote?.text).toBe("Next: staged-override");
		expect(h.segments().map(s => s.summary).join("\n")).toContain("EXPLICIT-OVERRIDE");
		expect(h.segments().map(s => s.summary).join("\n")).not.toContain("BG-STAGED-DISCARDED");
		h.foldResponder = undefined;

		// An already-staged immediate fold is NOT dropped by a second explicit autobio_fold in the same turn.
		await h.prompt(turnText(98), [{ text: "ok" }]);
		await h.prompt(turnText(99), [
			{
				tools: [
					{ name: "autobio_fold", args: { tailTokens: 0, note: "First immediate" } },
					{ name: "autobio_fold", args: { tailTokens: 0, note: "Second immediate" } },
				],
			},
			{ text: "kept first immediate" },
		]);
		expect(h.toolResults.at(-2)?.text).toContain("Folded");
		expect(h.toolResults.at(-1)?.text).toContain("already waiting");
		expect(h.states().at(-1)?.lastRolloverNote?.text).toBe("First immediate");
	});

	test("plain requestFold awaiting a background fold returns stale on session switch or model switch even if provider ignores abort", async () => {
		const neverResolves = new Promise<void>(() => {});
		const h = await host(workspace(FOLDING_CONFIG));
		h.foldGate = neverResolves;
		for (let turn = 1; h.foldCalls.length === 0; turn++) await h.prompt(turnText(turn), [{ text: "ok" }]);
		expect(h.runtime.fold.inFlightKind).toBe("background");
		const callsBefore = h.foldCalls.length;

		// Plain requestFold (no override, no signal — e.g. /autobio fold) waits for the background fold.
		const pending = h.runtime.requestFold(h.ctx(), { force: true });
		await Promise.resolve();

		// Switch session mid-wait: invalidates background fold and must wake waiter immediately with stale,
		// without running a fold on the new session.
		h.sm.startNew();
		await h.emit("session_switch", { reason: "new" });
		const outcome = await pending;
		expect(outcome.result.status).toBe("stale");
		expect(h.foldCalls).toHaveLength(callsBefore);

		// Same check for an active model switch mid-wait (no session_switch event; enter() detects ctx.model change).
		const h2 = await host(workspace(FOLDING_CONFIG));
		const gate2 = Promise.withResolvers<void>();
		h2.foldGate = gate2.promise;
		for (let turn = 1; h2.foldCalls.length === 0; turn++) await h2.prompt(turnText(turn), [{ text: "ok" }]);
		expect(h2.runtime.fold.inFlightKind).toBe("background");
		const calls2 = h2.foldCalls.length;
		const pending2 = h2.runtime.requestFold(h2.ctx(), { force: true });
		await Promise.resolve();
		h2.model = OTHER;
		gate2.resolve();
		const outcome2 = await pending2;
		expect(outcome2.result.status).toBe("stale");
		expect(h2.foldCalls).toHaveLength(calls2);
	});

	test("plain requestFold while idle adopts a background fold activated by onSettled without running a duplicate fold", async () => {
		const bgGate = Promise.withResolvers<void>();
		const h = await host(workspace(FOLDING_CONFIG));
		h.foldGate = bgGate.promise;
		for (let turn = 1; h.foldCalls.length === 0; turn++) await h.prompt(turnText(turn), [{ text: "ok" }]);
		expect(h.runtime.fold.inFlightKind).toBe("background");
		const callsBefore = h.foldCalls.length;

		const pending = h.runtime.requestFold(h.ctx(), { force: true });
		await Promise.resolve();
		bgGate.resolve();
		const outcome = await pending;
		expect(outcome.result.status).toBe("noop");
		expect(outcome.result.reason).toContain("activated");
		expect(h.foldCalls).toHaveLength(callsBefore);
		expect(h.segments().length).toBeGreaterThan(0);
	});

	test("halve-only background auto-fold stops retrying across turns once a single segment hits its density floor", async () => {
		const h = await host(
			workspace({
				...FOLDING_CONFIG,
				budgetTokens: 5_000,
				softThresholdRatio: 0.3,
				autoThresholdRatio: 0.35,
				targetRatio: 0.3,
				tailTokens: 1_500,
				minSummaryTokens: 50,
			}),
		);
		// Always return a ~200-token summary so an initial L1 fold succeeds, then single-segment halving
		// cannot shed >= 20% when the segment exceeds middleBudgetTokens.
		const denseReply = `I kept every concrete detail verbatim. ${"fact ".repeat(140)}`;
		h.foldResponder = () => denseReply;
		// Run turns until an L1 fold commits.
		let turn = 1;
		for (; h.segments().length === 0 && turn <= 6; turn++) await h.prompt(turnText(turn), [{ text: "ok" }]);
		expect(h.segments().length).toBe(1);
		await h.runtime.fold.whenIdle();
		const callsAfterInitial = h.foldCalls.length;

		// Additional tool-only or small turns that leave unfoldedMiddle empty may try halve-only at most once,
		// then stay quiet rather than firing on every turn_end.
		await h.emit("turn_end", { toolResults: [] });
		await h.runtime.fold.whenIdle();
		const callsAfterFirst = h.foldCalls.length;
		await h.emit("turn_end", { toolResults: [] });
		await h.runtime.fold.whenIdle();
		await h.emit("turn_end", { toolResults: [] });
		await h.runtime.fold.whenIdle();
		expect(h.foldCalls.length).toBe(callsAfterFirst);
		expect(callsAfterFirst - callsAfterInitial).toBeLessThanOrEqual(1);
	});

	test("staged-fold visibility: widget, /autobio status, and autobio_timeline expose staged segments until agent_end publishes them", async () => {
		const h = await host(workspace(FOLDING_CONFIG), { model: SIGNED });
		const gate = Promise.withResolvers<void>();
		h.foldGate = gate.promise;
		for (let turn = 1; h.foldCalls.length === 0; turn++) await h.prompt(turnText(turn), [{ text: "ok" }]);
		expect(h.widget).toContain("[folding...]");

		// Keep session busy so the completed fold stages instead of publishing immediately.
		h.idle = false;
		await h.emit("agent_start");
		gate.resolve();
		await h.runtime.fold.whenIdle();
		expect(h.runtime.fold.hasStaged).toBe(true);
		expect(h.widget).toContain("[+1 staged]");
		expect(h.widget).not.toContain("[folding...]");

		await h.command("status");
		const stagedStatus = h.sentMessages.at(-1)!.content;
		expect(stagedStatus).toContain("staged (+1 segment(s): L1-001");
		expect(stagedStatus).toContain("takes effect when the current turn ends");

		const tlTool = h.tools.get("autobio_timeline")!;
		const tl = (await tlTool.execute("t-staged", {}, undefined, undefined, h.ctx())) as { content: { text: string }[] };
		const tlText = tl.content.map(c => c.text).join("");
		expect(tlText).toContain("Staged fold (publishes at turn end, or sooner at the hard threshold): +1 segment(s) (L1-001)");
		expect(tlText).toContain("staged fold ready (publishes at turn end)");

		// Once the active turn ends, staged fold publishes and the staged badge clears.
		h.idle = true;
		await h.emit("turn_end", { turnIndex: 0, message: {}, toolResults: [] });
		await h.emit("agent_end", { messages: [] });
		expect(h.segments().map(s => s.id)).toEqual(["L1-001"]);
		expect(h.widget).toContain("1 seg");
		expect(h.widget).not.toContain("staged");
	});

	test("provider-anchored occupancy drives widget/status/auto-fold trigger and resets across fold publication", async () => {
		const h = await host(workspace({ ...FOLDING_CONFIG, budgetTokens: 10_000, autoThresholdRatio: 0.75, tailTokens: 500 }));
		await h.prompt(turnText(1), [{ text: "ok 1" }]);
		await h.prompt(turnText(2), [{ text: "ok 2" }]);
		// Inject a real provider usage report on the latest assistant showing 8,000 billed prompt tokens
		// (above the 7,500 auto threshold even though local tokenizer count is only ~2k).
		const entries = [...h.sm.data.entries.values()];
		const lastAssistant = entries.findLast(e => e.type === "message" && e.message?.role === "assistant")!;
		lastAssistant.message!.usage = {
			input: 2_000,
			output: 100,
			cacheRead: 6_000,
			cacheWrite: 0,
			totalTokens: 8_100,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		};
		const st = h.runtime.status(h.ctx());
		expect(st.tokenSource).toBe("provider-anchored");
		expect(st.compiledTokens).toBeGreaterThanOrEqual(8_000);
		expect(h.widget).not.toContain("~8k/10k");
		await h.command("status");
		expect(h.sentMessages.at(-1)!.content).toContain("provider-anchored; tokenizer est ~");

		// turn_end sees the provider-anchored 8k >= 7.5k auto threshold and launches the background fold!
		await h.emit("turn_end", { turnIndex: 0, message: {}, toolResults: [] });
		await h.runtime.fold.whenIdle();
		expect(h.foldCalls).toHaveLength(1);
		expect(h.segments().map(s => s.id)).toEqual(["L1-001"]);
		// Right after fold publication, the pre-fold 8k anchor is invalidated and status falls back to tokenizer.
		expect(h.runtime.status(h.ctx()).tokenSource).toBe("tokenizer");
		expect(h.runtime.status(h.ctx()).compiledTokens).toBeLessThan(3_000);
	});

	test("Foundation Head includes turn-end publication guidance, Gemini prunes schemas, and mounted tool commands are excluded", async () => {
		const gemini = {
			id: "gemini-4-neon",
			name: "gemini-4-neon",
			provider: "google",
			api: "google-generative-ai",
			tokenizer: "gemini4",
			contextWindow: 1_000_000,
			maxTokens: 16_000,
		} as unknown as Model;
		const ws = workspace({ enabled: true });
		const hAuto = await host(ws, { model: gemini, settings: Settings.isolated({ "secrets.enabled": "off", inlineToolDescriptors: "auto" }) });
		const hOff = await host(ws, { model: gemini, settings: Settings.isolated({ "secrets.enabled": "off", inlineToolDescriptors: "off" }) });
		hAuto.useRealToolSchemas = true;
		hOff.useRealToolSchemas = true;
		const [req] = await hAuto.prompt("hello", [{ text: "hi" }]);
		expect(req!.system[1]).toContain("end your turn when waiting on background work");
		// Real autobio_* tool schemas have descriptions; Gemini inlineToolDescriptors: "auto" strips them.
		const autoOverhead = hAuto.runtime.measure(hAuto.ctx())!.fixedOverhead;
		const offOverhead = hOff.runtime.measure(hOff.ctx())!.fixedOverhead;
		expect(autoOverhead.toolSchemaTokens).toBeLessThan(offOverhead.toolSchemaTokens);
		// Mounted bash tool commands (both catalog bullets AND inline `## <name>` sections) in systemPrompt[0]
		// are excluded from top-level toolSchemaTokens, while bullets inside a later profile block are NOT.
		hOff.committedSystemPrompt = [
			`${hOff.committedSystemPrompt[0]}\n# Tool Commands\n## autobio_read\n\nread help\n\n## More commands (help on demand)\n- \`autobio_search\` — search raw history\n# Next Section\n`,
			...hOff.committedSystemPrompt.slice(1),
		];
		const withMounted = hOff.runtime.measure(hOff.ctx())!.fixedOverhead;
		expect(withMounted.toolSchemaTokens).toBeLessThan(offOverhead.toolSchemaTokens);
		// A real `before_provider_request` wire payload with `tools` sets exact top-level wire tool schema tokens.
		hOff.payloadExtras = { tools: [{ name: "only_wire_tool", description: "short", input_schema: { type: "object" } }] };
		await hOff.prompt("wire roster probe", [{ text: "ok" }]);
		const fromWire = hOff.runtime.measure(hOff.ctx())!.fixedOverhead;
		expect(fromWire.toolSchemaTokens).toBeLessThan(withMounted.toolSchemaTokens);
		// Codex/Responses custom grammar tools (`format.definition`) MUST be priced in wire tool schema tokens.
		hOff.payloadExtras = {
			tools: [
				{
					type: "custom",
					name: "edit",
					description: "freeform edit",
					format: { type: "grammar", syntax: "lark", definition: "start: /[a-z0-9_]+/ NEWLINE\n".repeat(40) },
				},
			],
		};
		await hOff.prompt("codex grammar probe", [{ text: "ok" }]);
		const fromGrammar = hOff.runtime.measure(hOff.ctx())!.fixedOverhead;
		expect(fromGrammar.toolSchemaTokens).toBeGreaterThan(fromWire.toolSchemaTokens + 80);
		// Transitioning directly from `tools: []` (cached 0) to an unrecognized nonempty wire roster WITHOUT
		// rehydrating MUST clear the stale wire cache and fall back to local schema accounting (> 0).
		hOff.payloadExtras = { tools: [] };
		await hOff.prompt("empty roster probe", [{ text: "ok" }]);
		expect(hOff.runtime.measure(hOff.ctx())!.fixedOverhead.toolSchemaTokens).toBe(0);
		hOff.payloadExtras = { tools: [{ unknownWireFormat: true }] };
		await hOff.prompt("unknown roster probe", [{ text: "ok" }]);
		const fromUnknown = hOff.runtime.measure(hOff.ctx())!.fixedOverhead;
		expect(fromUnknown.toolSchemaTokens).toBeGreaterThan(0);
		// OpenAI Responses `input[*].type === "additional_tools"` carried schemas MUST be counted even when
		// top-level `tools` is `[]` (or omitted, as on Codex) and summed alongside top-level `tools`.
		const carriedTool = {
			type: "function",
			name: "carried_search",
			description: "Search carried via Responses additional_tools developer item. ".repeat(16),
			parameters: {
				type: "object",
				properties: { query: { type: "string", description: "Search query text" } },
				required: ["query"],
			},
		};
		hOff.payloadExtras = {
			tools: [],
			input: [{ type: "additional_tools", role: "developer", tools: [carriedTool] }],
		};
		await hOff.prompt("responses empty top-level + additional_tools probe", [{ text: "ok" }]);
		const fromAdditionalOnly = hOff.runtime.measure(hOff.ctx())!.fixedOverhead;
		expect(fromAdditionalOnly.toolSchemaTokens).toBeGreaterThan(100);
		hOff.payloadExtras = {
			tools: [{ type: "function", name: "base_tool", description: "top-level tool", parameters: { type: "object" } }],
			input: [{ type: "additional_tools", role: "developer", tools: [carriedTool] }],
		};
		await hOff.prompt("responses top-level + additional_tools probe", [{ text: "ok" }]);
		const fromCombined = hOff.runtime.measure(hOff.ctx())!.fixedOverhead;
		expect(fromCombined.toolSchemaTokens).toBeGreaterThan(fromAdditionalOnly.toolSchemaTokens);
		// Codex-style payload omitting top-level `tools` and sending `additional_tools` in `input` (including native `video_read`).
		hOff.payloadExtras = {
			input: [
				{
					type: "additional_tools",
					role: "developer",
					tools: [carriedTool, { type: "video_read", execution: "client" }],
				},
			],
		};
		await hOff.prompt("codex omitted tools + additional_tools probe", [{ text: "ok" }]);
		const fromCodexAdditional = hOff.runtime.measure(hOff.ctx())!.fixedOverhead;
		expect(fromCodexAdditional.toolSchemaTokens).toBeGreaterThanOrEqual(fromAdditionalOnly.toolSchemaTokens);
	});

	test("mid-stream reset-state + disable, mid-turn fold before turn_end, fail-open, and multi-attempt spend all fence persistently", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 20_000, autoThresholdRatio: 0.9, tailTokens: 400 });
		const h = await host(ws);
		await h.prompt(turnText(1), [{ text: "ok 1" }]);
		await h.prompt(turnText(2), [{ text: "ok 2" }]);
		await h.command("fold --force");
		expect(h.segments()).toHaveLength(1);

		// Case 1: Mid-stream reset-state + disable before turn_end -> turn_end STILL fences while disabled!
		// Re-enabling afterwards without sending a prompt MUST NOT anchor restored raw history to stale 1,200 usage.
		await h.prompt("turn 3", [
			{
				text: "reply prepared before reset+disable",
				usage: { input: 1_200, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 1_220, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				beforeFinish: async fh => {
					await fh.command("reset-state");
					await fh.command("disable");
				},
			},
		]);
		await h.command("enable");
		expect(h.runtime.status(h.ctx()).tokenSource).toBe("tokenizer");
		await h.runtime.rehydrate(h.ctx());
		expect(h.runtime.status(h.ctx()).tokenSource).toBe("tokenizer");

		// Case 2: Mid-turn tool call (`autobio_timeline`) BEFORE `turn_end` sees the unvalidated
		// in-flight assistant excluded from measurement after a mid-stream reset-state.
		await h.command("fold --force");
		expect(h.segments()).toHaveLength(1);
		const priorToolResults = h.toolResults.length;
		await h.prompt("turn 4", [
			{
				tools: [{ name: "autobio_timeline" }],
				usage: { input: 1_200, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 1_220, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				beforeFinish: async fh => {
					await fh.command("reset-state");
				},
			},
			{ text: "done" },
		]);
		// Inspect the ACTUAL output produced by `autobio_timeline` during tool execution (BEFORE `turn_end` ran!).
		const midTurnTimeline = h.toolResults[priorToolResults]!;
		expect(midTurnTimeline.name).toBe("autobio_timeline");
		expect(midTurnTimeline.text).toContain("tokenizer estimate)");
		expect(midTurnTimeline.text).not.toContain("provider-anchored");
		// Case 3: Fail-open context hook persists anchorFenceEntryId across rehydrate.
		await h.command("fold --force");
		expect(h.segments()).toHaveLength(1);
		h.preContextMutator = msgs => msgs.slice(1);
		await h.prompt("turn 5", [
			{
				text: "fail-open reply",
				usage: { input: 9_000, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 9_020, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			},
		]);
		h.preContextMutator = undefined;
		expect(h.runtime.status(h.ctx()).tokenSource).toBe("tokenizer");
		await h.runtime.rehydrate(h.ctx());
		expect(h.runtime.status(h.ctx()).tokenSource).toBe("tokenizer");

		// Case 4: Multi-attempt thinking-loop spend BELOW window with NO thinking block (providerAttempts === 2)
		// is fenced persistently because `before_provider_request` fired twice within one turn without contextTokens.
		await h.prompt("turn 6", [
			{
				text: "multi-attempt plain reply",
				usage: { input: 14_000, output: 50, cacheRead: 0, cacheWrite: 0, totalTokens: 14_050, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				beforeFinish: async fh => {
					// Second provider attempt inside the same turn (simulates thinking-loop continuation).
					await fh.emit("before_provider_request", { payload: { model: fh.model?.id, messages: [] } });
				},
			},
		]);
		expect(h.runtime.status(h.ctx()).tokenSource).toBe("tokenizer");
		await h.runtime.rehydrate(h.ctx());
		expect(h.runtime.status(h.ctx()).tokenSource).toBe("tokenizer");

		// Case 5: Disabling mid-tool-loop without another before_agent_start causes the continuation request to run
		// inactive on raw history; context + turn_end MUST still fence that reply so re-enabling with the same Head
		// cannot anchor folded context on raw-history usage.
		await h.prompt("turn 7 seed", [
			{
				text: "seeded",
				usage: { input: 2_500, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 2_520, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			},
		]);
		expect(h.runtime.status(h.ctx()).tokenSource).toBe("provider-anchored");
		// On a signed model, disable mid-tool-loop -> inactive continuation MUST clear lastSystemPromptDigest on disk
		// BEFORE the reply lands (protecting against a crash before turn_end) AND trigger prefix-change reasoning
		// scrubbing when re-enabled with the same Head.
		const wsMidDisable = workspace({ ...FOLDING_CONFIG, budgetTokens: 20_000, autoThresholdRatio: 0.9, tailTokens: 400 });
		const hm = await host(wsMidDisable, { model: SIGNED });
		await hm.prompt(turnText(1), [{ text: "ok 1" }]);
		await hm.prompt(turnText(2), [{ text: "ok 2" }]);
		await hm.command("fold --force");
		expect(hm.segments()).toHaveLength(1);
		await hm.prompt("turn 3 seed", [
			{
				text: "seeded",
				usage: { input: 2_500, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 2_520, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			},
		]);
		expect(hm.runtime.status(hm.ctx()).tokenSource).toBe("provider-anchored");
		let digestBeforeReplyLanded: string | null | undefined = "sentinel";
		await hm.prompt("turn 4 tool loop", [
			{
				tools: [{ name: "autobio_timeline" }],
				usage: { input: 2_600, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 2_620, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				afterTurn: async fh => {
					await fh.command("disable");
				},
			},
			{
				// Second provider request in the same tool loop runs while inactive (no before_agent_start!) on raw history.
				thinking: "inactive raw-history reasoning",
				signature: "sig-inactive-raw",
				text: "inactive tool-loop continuation",
				usage: { input: 19_000, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 19_020, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				beforeFinish: async fh => {
					// Digest MUST already be cleared on disk BEFORE the reply lands or turn_end runs!
					digestBeforeReplyLanded = fh.runtime.snapshot(fh.ctx()).state.lastSystemPromptDigest;
				},
			},
		]);
		expect(digestBeforeReplyLanded).toBeNull();
		await hm.command("enable");
		expect(hm.runtime.status(hm.ctx()).tokenSource).toBe("tokenizer");
		await hm.runtime.rehydrate(hm.ctx());
		expect(hm.runtime.status(hm.ctx()).tokenSource).toBe("tokenizer");
		// Next prompt after re-enable with the SAME Head MUST scrub the inactive continuation's signed reasoning
		// before replaying it under the folded prefix!
		const afterReenableWire = await hm.prompt("turn 5 after re-enable", [{ text: "back on folded view" }]);
		expect(afterReenableWire[0]!.text).not.toContain("sig-inactive-raw");
		expect(afterReenableWire[0]!.text).toContain("Autobiographical Memory L1-001");
	});

	test("final-request fixed overhead avoids double-counting, profile edits reconcile provider anchors, and inactive-prior turns fail closed", async () => {
		const ws = workspace({ enabled: true, agentProfile: "vega" });
		writeProfile(ws, "vega", "Initial Vega identity.");
		const h = await host(ws);
		// Simulate a later before_agent_start extension appending a large system block (~3k tokens).
		const bigBlock = "Extra extension instruction block. ".repeat(400);
		h.postStartSystemBlocks = [bigBlock];
		await h.prompt("turn 1", [
			{
				text: "ok",
				usage: { input: 5_000, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 5_010, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			},
		]);
		const after = h.runtime.measure(h.ctx())!;
		expect(after.tokenSource).toBe("provider-anchored");
		// deltaFixed MUST be 0 (not +3k double-count!) because context hook measured the final merged system prompt.
		const lastRec = after.snapshot.records.at(-1)!;
		expect(after.compiledTokens).toBe(5_000 + lastRec.estimatedTokens);

		// Editing the profile in-session replaces the old Head cleanly (no double-Head) AND preserves the
		// provider anchor with the exact signed Head delta (+delta) via in-memory anchorFixed.
		const beforeEditFixed = after.fixedOverhead.systemPromptTokens;
		writeProfile(ws, "vega", `Updated Vega identity. ${"principle ".repeat(80)}`);
		const afterEdit = h.runtime.measure(h.ctx())!;
		const editDelta = afterEdit.fixedOverhead.systemPromptTokens - beforeEditFixed;
		expect(editDelta).toBeGreaterThan(50);
		expect(editDelta).toBeLessThan(200);
		expect(afterEdit.tokenSource).toBe("provider-anchored");
		expect(afterEdit.compiledTokens).toBe(5_000 + editDelta + lastRec.estimatedTokens);

		// Across restart (rehydrate clears anchorFixed) WITHOUT contextSnapshot, changed Head falls back to tokenizer.
		await h.runtime.rehydrate(h.ctx());
		expect(h.runtime.status(h.ctx()).tokenSource).toBe("tokenizer");

		// Across restart WITH host contextSnapshot.nonMessageTokens (real omp sessions), changed Head stays provider-anchored
		// for BOTH growth AND shrink via persisted state.lastHeadTokens.
		const a1Entry = [...h.sm.data.entries.values()].findLast(e => e.type === "message" && e.message?.role === "assistant")!;
		a1Entry.message!.contextSnapshot = {
			promptTokens: 5_000,
			nonMessageTokens: after.fixedOverhead.total,
			toolSchemaTokens: after.fixedOverhead.toolSchemaTokens,
		};
		await h.runtime.rehydrate(h.ctx());
		const afterRestartGrowth = h.runtime.measure(h.ctx())!;
		expect(afterRestartGrowth.tokenSource).toBe("provider-anchored");
		expect(afterRestartGrowth.compiledTokens).toBe(5_000 + editDelta + lastRec.estimatedTokens);

		// Now shrink the profile across a restart: exact negative delta (not clamped to 0!).
		writeProfile(ws, "vega", "Tiny.");
		await h.runtime.rehydrate(h.ctx());
		const afterRestartShrink = h.runtime.measure(h.ctx())!;
		const shrinkDelta = afterRestartShrink.fixedOverhead.systemPromptTokens - beforeEditFixed;
		expect(shrinkDelta).toBeLessThan(0);
		expect(afterRestartShrink.tokenSource).toBe("provider-anchored");
		expect(afterRestartShrink.compiledTokens).toBe(5_000 + shrinkDelta + lastRec.estimatedTokens);

		// Mid-loop profile shrink MUST NOT alter measure() while the open loop is still locked to #appliedHead.
		writeProfile(ws, "vega", `Large applied profile. ${"tenet ".repeat(300)}`);
		let midLoopFixedBefore = 0;
		let midLoopFixedAfterShrink = 0;
		let midLoopTokensAfterShrink = 0;
		await h.prompt("turn 1b mid-loop profile edit", [
			{
				tools: [{ name: "autobio_timeline" }],
				usage: { input: 6_000, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 6_020, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				afterTurn: async fh => {
					midLoopFixedBefore = fh.runtime.measure(fh.ctx())!.fixedOverhead.systemPromptTokens;
					writeProfile(ws, "vega", "Tiny.");
					const m = fh.runtime.measure(fh.ctx())!;
					midLoopFixedAfterShrink = m.fixedOverhead.systemPromptTokens;
					midLoopTokensAfterShrink = m.compiledTokens;
				},
			},
			{
				text: "finished loop",
				usage: { input: 6_100, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 6_120, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			},
		]);
		expect(midLoopFixedAfterShrink).toBe(midLoopFixedBefore);
		expect(midLoopTokensAfterShrink).toBeGreaterThanOrEqual(6_000);
		// Once the loop finishes (idle), measure() projects the smaller next-prompt Head immediately.
		const postLoop = h.runtime.measure(h.ctx())!;
		expect(postLoop.fixedOverhead.systemPromptTokens).toBeLessThan(midLoopFixedBefore - 200);
		expect(postLoop.tokenSource).toBe("provider-anchored");
		expect(postLoop.compiledTokens).toBeLessThan(6_100);

		// Mid-loop `/autobio detach` command (calls updateSessionConfig -> rehydrate) MUST preserve the applied-Head
		// lock until the open loop closes, then project the smaller detached Head once idle.
		writeProfile(ws, "vega", `Detached test profile. ${"rule ".repeat(350)}`);
		await h.command("attach vega");
		let beforeDetachFixed = 0;
		let afterDetachMidLoopFixed = 0;
		let afterDetachMidLoopTokens = 0;
		await h.prompt("turn 1c mid-loop detach command", [
			{
				tools: [{ name: "autobio_timeline" }],
				usage: { input: 7_000, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 7_020, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				afterTurn: async fh => {
					beforeDetachFixed = fh.runtime.measure(fh.ctx())!.fixedOverhead.systemPromptTokens;
					await fh.command("detach");
					const m = fh.runtime.measure(fh.ctx())!;
					afterDetachMidLoopFixed = m.fixedOverhead.systemPromptTokens;
					afterDetachMidLoopTokens = m.compiledTokens;
				},
			},
			{
				text: "finished detach loop",
				usage: { input: 7_100, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 7_120, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			},
		]);
		expect(afterDetachMidLoopFixed).toBe(beforeDetachFixed);
		expect(afterDetachMidLoopTokens).toBeGreaterThanOrEqual(7_000);
		const postDetachLoop = h.runtime.measure(h.ctx())!;
		expect(postDetachLoop.fixedOverhead.systemPromptTokens).toBeLessThan(beforeDetachFixed - 200);
		expect(postDetachLoop.tokenSource).toBe("provider-anchored");
		expect(postDetachLoop.compiledTokens).toBeLessThan(7_100);
		// Re-attach vega before the disable check below.
		await h.command("attach vega");
		await h.command("disable");
		await h.prompt("turn 2 while disabled", [
			{
				text: "inactive reply",
				usage: { input: 9_000, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 9_010, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			},
		]);
		const a2Entry = [...h.sm.data.entries.values()].findLast(e => e.type === "message" && e.message?.role === "assistant")!;
		a2Entry.message!.contextSnapshot = {
			promptTokens: 9_000,
			nonMessageTokens: after.fixedOverhead.total,
			toolSchemaTokens: after.fixedOverhead.toolSchemaTokens,
		};
		await h.command("enable");
		expect(h.runtime.status(h.ctx()).tokenSource).toBe("tokenizer");
	});

	test("RPC mode honors stderr contract for /autobio reports even with hasUI: true, and halving-only staged folds report condensation", async () => {
		const ws = workspace(FOLDING_CONFIG);
		const h = await host(ws, { hasUI: true });
		h.modeOverride = "rpc";
		const stderrChunks: string[] = [];
		const origWrite = process.stderr.write.bind(process.stderr);
		process.stderr.write = ((chunk: string | Uint8Array) => {
			stderrChunks.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"));
			return true;
		}) as typeof process.stderr.write;
		try {
			const beforeCards = h.sentMessages.length;
			await h.command("status");
			expect(h.sentMessages.length).toBe(beforeCards);
			expect(stderrChunks.join("")).toContain("omp-autobio: active");
		} finally {
			process.stderr.write = origWrite;
		}

		// Halving-only staged fold (net segment delta <= 0) shows [condensed staged] instead of [+1 staged].
		const condensedLine = formatWidgetLine({
			...h.runtime.status(h.ctx()),
			segmentCount: 3,
			stagedFold: {
				kind: "background",
				addedSegmentCount: 1,
				netSegmentDelta: -2,
				halvingSteps: 1,
				segmentIds: ["L2-004"],
				tokensBefore: 4_000,
				tokensAfter: 2_000,
			},
		});
		expect(condensedLine).toContain("[condensed staged]");
		expect(condensedLine).not.toContain("[+1 staged]");
	});

	test("widget, /autobio status, and autobio_timeline reconcile T with provider-anchored wire total when downstream omits tool results", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 600_000, tailTokens: 70_000 });
		const h = await host(ws, { hasUI: true });
		const baseStatus = h.runtime.status(h.ctx());
		// Pure widget check: bridge omits ~243k of raw toolResults -> widget T reconciles to 319k so 27k + 27k + 319k = 373k.
		const bridgedLine = formatWidgetLine({
			...baseStatus,
			budgets: {
				windowTokens: 1_000_000,
				effectiveBudget: 600_000,
				fixedOverheadTokens: 27_000,
				headConvTargetTokens: 0,
				tailTargetTokens: 70_000,
				middleBudgetTokens: 263_000,
				softThresholdTokens: 330_000,
				autoThresholdTokens: 450_000,
				hardThresholdTokens: 510_000,
				targetTokens: 360_000,
			},
			headTokens: 27_000,
			middleTokens: 27_000,
			unfoldedMiddleTokens: 495_000,
			tailTokens: 67_000,
			compiledTokens: 373_000,
			localCompiledTokens: 605_000,
			tokenSource: "provider-anchored",
			segmentCount: 8,
		});
		expect(bridgedLine).toContain("H 27k · M 27k (8 segs) · T 319k · 373k/600k (62%)");
		expect(bridgedLine).not.toContain("T 562k");

		// Native compaction summary C is shown separately in the widget so H + C + M + T reconciles with status/timeline.
		const compactedLine = formatWidgetLine({
			...baseStatus,
			budgets: {
				windowTokens: 1_000_000,
				effectiveBudget: 600_000,
				fixedOverheadTokens: 20_000,
				headConvTargetTokens: 0,
				tailTargetTokens: 70_000,
				middleBudgetTokens: 263_000,
				softThresholdTokens: 330_000,
				autoThresholdTokens: 450_000,
				hardThresholdTokens: 510_000,
				targetTokens: 360_000,
			},
			headTokens: 20_000,
			compactionSummaryTokens: 4_000,
			middleTokens: 10_000,
			unfoldedMiddleTokens: 0,
			tailTokens: 50_000,
			compiledTokens: 64_000,
			localCompiledTokens: 84_000,
			tokenSource: "provider-anchored",
			segmentCount: 2,
		});
		expect(compactedLine).toContain("H 20k · C 4k · M 10k (2 segs) · T 30k · 64k/600k (11%)");

		// Edge case: when local static estimates (H + M) exceed the provider total, disclose T as local rather than
		// clamping to 0 and claiming 20k + 5k + 0 = 22k.
		const discrepancyLine = formatWidgetLine({
			...baseStatus,
			budgets: {
				windowTokens: 1_000_000,
				effectiveBudget: 600_000,
				fixedOverheadTokens: 20_000,
				headConvTargetTokens: 0,
				tailTargetTokens: 70_000,
				middleBudgetTokens: 263_000,
				softThresholdTokens: 330_000,
				autoThresholdTokens: 450_000,
				hardThresholdTokens: 510_000,
				targetTokens: 360_000,
			},
			headTokens: 20_000,
			middleTokens: 5_000,
			unfoldedMiddleTokens: 0,
			tailTokens: 200,
			compiledTokens: 22_000,
			localCompiledTokens: 25_200,
			tokenSource: "provider-anchored",
			segmentCount: 1,
		});
		expect(discrepancyLine).toContain("H 20k · M 5k (1 seg) · T ~200 (local) · 22k/600k");

		// Live host integration: huge raw turn + smaller provider-anchored wire total -> status & timeline show wire-implied verbatim.
		await h.prompt(`big raw turn ${"payload ".repeat(2_500)}`, [
			{
				text: "ok",
				usage: { input: 1_500, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 1_510, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			},
		]);
		const st = h.runtime.status(h.ctx());
		expect(st.tokenSource).toBe("provider-anchored");
		expect(st.compiledTokens).toBeLessThan(st.localCompiledTokens - 1_000);
		expect(h.widget).not.toContain(`T ${Math.round((st.tailTokens + st.unfoldedMiddleTokens) / 1000)}k`);
		await h.command("status");
		const statusText = h.sentMessages.at(-1)!.content;
		expect(statusText).toContain("raw tokens");
		expect(statusText).toContain("wire-implied verbatim ~");
		const tlTool = h.tools.get("autobio_timeline")!;
		const tl = (await tlTool.execute("t-wire", {}, undefined, undefined, h.ctx())) as { content: { text: string }[] };
		expect(tl.content.map(c => c.text).join("")).toContain("wire-implied verbatim ~");

		// Tokenizer post-scrub view: both status and timeline disclose the post-scrub verbatim count and scrubbed delta.
		const wsScrub = workspace({ ...FOLDING_CONFIG, agentProfile: "vega", budgetTokens: 20_000, tailTokens: 400 });
		writeProfile(wsScrub, "vega", "Vega v1.");
		const hs = await host(wsScrub, { hasUI: true, model: SIGNED });
		await hs.prompt("signed turn", [
			{ thinking: "hidden chain ".repeat(80), signature: "sig-a", text: "answered" },
		]);
		writeProfile(wsScrub, "vega", "Vega v2 updated.");
		const stScrub = hs.runtime.status(hs.ctx());
		expect(stScrub.tokenSource).toBe("tokenizer");
		expect(stScrub.scrubbedPreChangeTokens).toBeGreaterThan(0);
		await hs.command("status");
		expect(hs.sentMessages.at(-1)!.content).toContain("post-scrub verbatim ~");
		expect(hs.sentMessages.at(-1)!.content).toContain("pre-change reasoning scrubbed");
		const tlScrub = (await hs.tools.get("autobio_timeline")!.execute("t-scrub", {}, undefined, undefined, hs.ctx())) as {
			content: { text: string }[];
		};
		expect(tlScrub.content.map(c => c.text).join("")).toContain("post-scrub verbatim ~");

		// Locked Head turn scrubbing MUST be charged to H, NEVER subtracted from untouched Tail T.
		const wsHeadScrub = workspace({
			...FOLDING_CONFIG,
			agentProfile: "vega",
			budgetTokens: 20_000,
			headConversationTokens: 1_200,
			tailTokens: 100,
		});
		writeProfile(wsHeadScrub, "vega", "Vega head v1.");
		const hh = await host(wsHeadScrub, { hasUI: true, model: SIGNED });
		await hh.prompt("locked opening turn", [
			{ thinking: "locked head thinking ".repeat(120), signature: "sig-head-only", text: "opening reply" },
		]);
		await hh.prompt(turnText(2), [{ text: "middle reply 1" }]);
		await hh.prompt(turnText(3), [{ text: "middle reply 2" }]);
		await hh.prompt("untouched tail prompt", [{ text: "untouched tail reply" }]);
		await hh.command("fold --force");
		expect(hh.segments()).toHaveLength(1);
		expect(hh.runtime.snapshot(hh.ctx()).state.headEndEntryId).not.toBeNull();
		// Edit profile so the locked opening turn's signed thinking is scrubbed, while the plain tail turn is untouched.
		writeProfile(wsHeadScrub, "vega", "Vega head v2.");
		const mHead = hh.runtime.measure(hh.ctx())!;
		const stHead = hh.runtime.status(hh.ctx());
		expect(stHead.tokenSource).toBe("tokenizer");
		expect(stHead.scrubbedHeadTokens).toBeGreaterThan(200);
		expect(stHead.scrubbedVerbatimTokens).toBe(0);
		// Head reflects post-scrub locked turns; residual equals the EXACT untouched Tail (never reduced by Head scrubbing!).
		expect(stHead.headTokens).toBe(mHead.fixedOverhead.total + mHead.plan.headTokens - stHead.scrubbedHeadTokens!);
		expect(stHead.compiledTokens - stHead.headTokens - stHead.middleTokens).toBe(
			stHead.unfoldedMiddleTokens + stHead.tailTokens,
		);
		await hh.command("status");
		const headStatusText = hh.sentMessages.at(-1)!.content;
		expect(headStatusText).toContain(`-${stHead.scrubbedHeadTokens} pre-change reasoning scrubbed`);
		expect(headStatusText).not.toContain("post-scrub verbatim");
		const tlHead = (await hh.tools.get("autobio_timeline")!.execute("t-head-scrub", {}, undefined, undefined, hh.ctx())) as {
			content: { text: string }[];
		};
		const tlHeadText = tlHead.content.map(c => c.text).join("");
		expect(tlHeadText).toContain(`-${stHead.scrubbedHeadTokens} scrubbed`);
		expect(tlHeadText).not.toContain("post-scrub verbatim");

		// Same invariant BEFORE fold #1 (when state.headEndEntryId is still null, but plan.headEndEntryId already
		// assigns opening turns to Head): scrubbing in the planned Head MUST still charge H, not T!
		const wsPreFoldHead = workspace({
			...FOLDING_CONFIG,
			agentProfile: "vega",
			budgetTokens: 20_000,
			headConversationTokens: 1_200,
			tailTokens: 100,
		});
		writeProfile(wsPreFoldHead, "vega", "Vega pre-fold v1.");
		const hp = await host(wsPreFoldHead, { hasUI: true, model: SIGNED });
		await hp.prompt("planned head turn", [
			{ thinking: "planned head thinking ".repeat(120), signature: "sig-planned-head", text: "planned opening reply" },
		]);
		await hp.prompt("untouched pre-fold tail prompt", [{ text: "untouched pre-fold tail reply" }]);
		expect(hp.runtime.snapshot(hp.ctx()).state.headEndEntryId).toBeNull();
		expect(hp.segments()).toHaveLength(0);
		writeProfile(wsPreFoldHead, "vega", "Vega pre-fold v2.");
		const mPre = hp.runtime.measure(hp.ctx())!;
		const stPre = hp.runtime.status(hp.ctx());
		expect(mPre.plan.headEndEntryId).not.toBeNull();
		expect(stPre.tokenSource).toBe("tokenizer");
		expect(stPre.scrubbedHeadTokens).toBeGreaterThan(200);
		expect(stPre.scrubbedVerbatimTokens).toBe(0);
		expect(stPre.headTokens).toBe(mPre.fixedOverhead.total + mPre.plan.headTokens - stPre.scrubbedHeadTokens!);
		expect(stPre.compiledTokens - stPre.headTokens - stPre.middleTokens).toBe(
			stPre.unfoldedMiddleTokens + stPre.tailTokens,
		);
		await hp.command("status");
		expect(hp.sentMessages.at(-1)!.content).toContain(`-${stPre.scrubbedHeadTokens} pre-change reasoning scrubbed`);
		expect(hp.sentMessages.at(-1)!.content).not.toContain("post-scrub verbatim");
	});
});

describe("v0.2.0: profileReadOnly, inherited Head preservation, autobio-pin, and summarize-range event", () => {
	test("profileReadOnly permits reads, refuses writes, reports read-only in status/timeline, and clears on /autobio attach or detach", async () => {
		const ws = workspace({ enabled: true, agentProfile: "vega", profileReadOnly: true });
		const profilePath = writeProfile(ws, "vega", "PARENT-IDENTITY-ORIGINAL.");
		const h = await host(ws);
		await h.prompt("hello", [{ text: "hi" }]);

		const readRes = await h.callTool("autobio_profile", { action: "read" });
		expect(readRes.isError).toBeFalsy();
		expect(readRes.text).toContain("PARENT-IDENTITY-ORIGINAL.");
		expect(readRes.text).toContain("readOnly: true");

		const writeRes = await h.callTool("autobio_profile", {
			action: "write",
			body: "FORK-MUTATED-IDENTITY.",
			expectedHash: "ignored",
		});
		expect(writeRes.isError).toBe(true);
		expect(writeRes.text).toContain("read-only");
		expect(readFileSync(profilePath, "utf8")).toContain("PARENT-IDENTITY-ORIGINAL.");
		expect(readFileSync(profilePath, "utf8")).not.toContain("FORK-MUTATED-IDENTITY.");

		await h.command("status");
		expect(h.sentMessages.at(-1)!.content).toContain("read-only");
		const tl = await h.callTool("autobio_timeline", {});
		expect(tl.text).toContain("read-only");

		// /autobio attach to a new profile clears profileReadOnly so curation works again.
		const childPath = writeProfile(ws, "forkling", "FORKLING-IDENTITY.");
		await h.command("attach forkling");
		const r2 = await h.callTool("autobio_profile", { action: "read" });
		const hash = /contentHash: ([0-9a-f]+)/.exec(r2.text)![1]!;
		const w2 = await h.callTool("autobio_profile", { action: "write", body: "FORKLING-UPDATED.", expectedHash: hash });
		expect(w2.isError).toBeFalsy();
		expect(readFileSync(childPath, "utf8")).toContain("FORKLING-UPDATED.");
	});

	test("inherited systemPrompt already carrying an identical Autobio Head block keeps exact block order without duplicating or bumping prefixGeneration", async () => {
		const ws = workspace({ enabled: true, agentProfile: "vega" });
		writeProfile(ws, "vega", "SHARED-IDENTITY.");
		const store = createStore();
		const parent = await host(ws, { store, model: SIGNED });
		parent.postStartSystemBlocks = ["TRAILER-FROM-OTHER-EXTENSION"];
		await parent.prompt("parent turn", [{ thinking: "parent reasoning", signature: "sig-parent", text: "parent reply" }]);
		const parentSystem = [...parent.wire.at(-1)!.system];
		const parentPrefixGen = parent.runtime.snapshot(parent.ctx()).state.prefixGeneration;

		// Fork inherits parent's exact wire systemPrompt (which already contains Autobio Head before TRAILER)
		// and marks profileReadOnly: true without rewriting the Head digest.
		const fork = await host(ws, { store, model: SIGNED });
		fork.committedSystemPrompt = [...parentSystem];
		const forkEntry: AutobioSessionConfigEntry = {
			version: 1,
			enabled: true,
			agentProfile: { name: "vega", path: join(ws.agentDir, "agents", "vega.md") },
			overrides: { profileReadOnly: true },
		};
		fork.sm.appendCustomEntry(CONFIG_ENTRY_TYPE, forkEntry);
		await fork.runtime.rehydrate(fork.ctx());

		// Fire before_agent_start with parentSystem directly: should return undefined (no rewrite, no duplication).
		const res = await fork.emit("before_agent_start", { prompt: "fork go", systemPrompt: [...parentSystem] });
		expect(res).toBeUndefined();
		expect(fork.runtime.snapshot(fork.ctx()).state.prefixGeneration).toBe(parentPrefixGen);
		expect(parentSystem.filter(b => b.startsWith(KERNEL_MARKER))).toHaveLength(1);
	});

	test("autobio-pin stays verbatim between pre-pin and post-pin folded segments, shows P in widget/status/timeline, and serves SUMMARIZE_RANGE_EVENT read-only", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 7_500, tailTokens: 450, minSummaryTokens: 100 });
		const h = await host(ws);
		await h.prompt(turnText(1), [{ text: "pre1 done" }]);
		await h.prompt(turnText(2), [{ text: "pre2 done" }]);
		// Append a pinned fork identity marker via custom_message.
		const pinId = `e${++h.sm.store.nextEntry}`;
		h.sm.data.entries.set(pinId, {
			type: "custom_message",
			id: pinId,
			parentId: h.sm.data.leafId,
			timestamp: new Date(h.sm.tick()).toISOString(),
			customType: AUTOBIO_PIN_CUSTOM_TYPE,
			content: "FORK-IDENTITY-PIN: investigate storage bottleneck",
			display: true,
			attribution: "user",
			details: { label: "fork:storage" },
		} as unknown as Entry);
		h.sm.data.leafId = pinId;

		await h.prompt(turnText(3), [{ text: "post1 done" }]);
		await h.prompt(turnText(4), [{ text: "post2 done" }]);
		await h.command("fold --force");

		const segs = h.segments();
		expect(segs).toHaveLength(2);
		expect(h.wire.length).toBeGreaterThan(0);
		await h.prompt("post3 verbatim check", [{ text: "post3 done" }]);
		const latestWire = h.wire.at(-1)!;
		const wireMsgs = latestWire.messages.map(m => JSON.stringify(m));
		const seg1Idx = wireMsgs.findIndex(m => m.includes(`[Autobiographical Memory ${segs[0]!.id}`));
		const pinIdx = wireMsgs.findIndex(m => m.includes("FORK-IDENTITY-PIN: investigate storage bottleneck"));
		const seg2Idx = wireMsgs.findIndex(m => m.includes(`[Autobiographical Memory ${segs[1]!.id}`));
		expect(seg1Idx).toBeGreaterThanOrEqual(0);
		expect(pinIdx).toBeGreaterThan(seg1Idx);
		expect(seg2Idx).toBeGreaterThan(pinIdx);

		const status = h.runtime.status(h.ctx());
		expect(status.pinnedCount).toBe(1);
		expect(status.pinnedTokens).toBeGreaterThan(0);
		expect(formatWidgetLine(status)).toContain(" · P ");
		await h.command("status");
		expect(h.sentMessages.at(-1)!.content).toContain("**Pinned:**");
		const tl = await h.callTool("autobio_timeline", {});
		expect(tl.text).toContain("## Pinned markers");
		expect(tl.text).toContain("fork:storage");

		// Emit SUMMARIZE_RANGE_EVENT over pi.events — strictly read-only, scoped from pin onward.
		const leafBefore = h.sm.getLeafId();
		const segCountBefore = h.segments().length;
		let pending: Promise<SummarizeRangeResult> | undefined;
		const payload: SummarizeRangeEventPayload = {
			version: 1,
			sessionId: h.sm.getSessionId(),
			options: { budgetTokens: 350, focus: "storage bottleneck conclusions" },
			respond: promise => {
				pending = promise;
			},
		};
		h.events.emit(SUMMARIZE_RANGE_EVENT, payload);
		expect(pending).toBeDefined();
		const mergeResult = await pending!;
		expect(mergeResult.status).toBe("ok");
		expect(mergeResult.fromEntryId).toBe(pinId);
		expect(mergeResult.segmentIdsIncluded).toEqual([segs[1]!.id]);
		expect(mergeResult.verbatimTurnsIncluded).toBe(2);
		expect(h.sm.getLeafId()).toBe(leafBefore);
		expect(h.segments().length).toBe(segCountBefore);
		const lastCallText = h.foldCalls.at(-1)!.text;
		expect(lastCallText).toContain("FORK-IDENTITY-PIN: investigate storage bottleneck");
		expect(lastCallText).toContain("post3 verbatim check");
		expect(lastCallText).not.toContain("CANARY-T1");

		// Wrong sessionId is ignored; session_shutdown unsubscribes.
		let wrongSessionPending: Promise<SummarizeRangeResult> | undefined;
		h.events.emit(SUMMARIZE_RANGE_EVENT, {
			version: 1,
			sessionId: "other-session-id",
			options: { budgetTokens: 350 },
			respond: (p: Promise<SummarizeRangeResult>) => {
				wrongSessionPending = p;
			},
		});
		expect(wrongSessionPending).toBeUndefined();

		await h.emit("session_shutdown", {});
		let afterShutdownPending: Promise<SummarizeRangeResult> | undefined;
		h.events.emit(SUMMARIZE_RANGE_EVENT, {
			version: 1,
			sessionId: h.sm.getSessionId(),
			options: { budgetTokens: 350 },
			respond: (p: Promise<SummarizeRangeResult>) => {
				afterShutdownPending = p;
			},
		});
		expect(afterShutdownPending).toBeUndefined();
	});

	test("SUMMARIZE_RANGE_EVENT never publishes or consumes a staged fold (whether ok, invalid-budget, or aborted) and aborts in-flight on shutdown", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 7_500, tailTokens: 450, minSummaryTokens: 100 });
		const h = await host(ws);
		await h.prompt(turnText(1), [{ text: "t1 done" }]);
		await h.prompt(turnText(2), [{ text: "t2 done" }]);
		await h.prompt(turnText(3), [{ text: "t3 done" }]);
		// Stage a fold while streaming so it stays pending when idle until explicitly published on next turn.
		h.idle = false;
		const staged = await h.runtime.requestFold(h.ctx(), { force: true });
		expect(staged.result.status).toBe("folded");
		expect(staged.deferred).toBe(true);
		expect(h.runtime.fold.hasStaged).toBe(true);
		h.idle = true;

		const leafBefore = h.sm.getLeafId();
		const stateBefore = JSON.stringify(h.runtime.snapshot(h.ctx()).state);

		// 1) Invalid budget refused — staged fold and leaf untouched.
		const bad = await h.runtime.summarizeRange(h.ctx(), { budgetTokens: 0 });
		expect(bad.status).toBe("error");
		expect(h.sm.getLeafId()).toBe(leafBefore);
		expect(JSON.stringify(h.runtime.snapshot(h.ctx()).state)).toBe(stateBefore);
		expect(h.runtime.fold.hasStaged).toBe(true);

		// 2) Already-aborted signal refused — staged fold and leaf untouched.
		const preAborted = new AbortController();
		preAborted.abort();
		const aborted = await h.runtime.summarizeRange(h.ctx(), { budgetTokens: 300, signal: preAborted.signal });
		expect(aborted.status).toBe("aborted");
		expect(h.sm.getLeafId()).toBe(leafBefore);
		expect(JSON.stringify(h.runtime.snapshot(h.ctx()).state)).toBe(stateBefore);
		expect(h.runtime.fold.hasStaged).toBe(true);

		// 3) Successful summary — STILL does not publish or consume the staged fold.
		const ok = await h.runtime.summarizeRange(h.ctx(), { budgetTokens: 300 });
		expect(ok.status).toBe("ok");
		expect(h.sm.getLeafId()).toBe(leafBefore);
		expect(JSON.stringify(h.runtime.snapshot(h.ctx()).state)).toBe(stateBefore);
		expect(h.runtime.fold.hasStaged).toBe(true);

		// 4) session_shutdown aborts an in-flight range summary.
		const ws2 = workspace({ ...FOLDING_CONFIG, budgetTokens: 7_500, tailTokens: 450, minSummaryTokens: 100 });
		const h2 = await host(ws2);
		await h2.prompt(turnText(1), [{ text: "done" }]);
		const gate = Promise.withResolvers<void>();
		h2.foldGate = gate.promise;
		const inflight = h2.runtime.summarizeRange(h2.ctx(), { budgetTokens: 300 });
		await nextMacrotask();
		expect(h2.lastSideSignal?.aborted).toBe(false);
		await h2.emit("session_shutdown", {});
		expect(h2.lastSideSignal?.aborted).toBe(true);
		gate.resolve();
		expect((await inflight).status).toBe("aborted");
	});

	test("timeline reports retained pre-pin verbatim turns and disjoint turn ranges accurately", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 7_500, tailTokens: 450, minSummaryTokens: 150 });
		const h = await host(ws);
		await h.prompt("tiny ping", [{ text: "ok" }]);
		const pinId = `e${++h.sm.store.nextEntry}`;
		h.sm.data.entries.set(pinId, {
			type: "custom_message",
			id: pinId,
			parentId: h.sm.data.leafId,
			timestamp: new Date(h.sm.tick()).toISOString(),
			customType: AUTOBIO_PIN_CUSTOM_TYPE,
			content: "PIN-BARRIER",
			display: true,
			attribution: "user",
			details: { label: "fork:gap" },
		} as unknown as Entry);
		h.sm.data.leafId = pinId;
		await h.prompt(turnText(2), [{ text: "post1 done" }]);
		await h.prompt(turnText(3), [{ text: "post2 done" }]);
		await h.command("fold --force");
		const tl = await h.callTool("autobio_timeline", {});
		expect(tl.text).toContain("Retained verbatim (too small to fold before pin): turn 1");
	});

	test("runtime persists dense singleton exhaustion and does not cache auto-halve exhaustion when maxHalvingSteps=1 defers post-pin condensation", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 6_000,
			tailTokens: 350,
			softThresholdRatio: 0.3,
			autoThresholdRatio: 0.35,
			targetRatio: 0.25,
			minSummaryTokens: 120,
			maxHalvingSteps: 1,
		});
		const h = await host(ws);
		// Short setup prompts stay well below autoThreshold so no premature fold fires before seeding.
		await h.prompt("pre setup", [{ text: "pre done" }]);
		const pinId = `e${++h.sm.store.nextEntry}`;
		h.sm.data.entries.set(pinId, {
			type: "custom_message",
			id: pinId,
			parentId: h.sm.data.leafId,
			timestamp: new Date(h.sm.tick()).toISOString(),
			customType: AUTOBIO_PIN_CUSTOM_TYPE,
			content: "PIN-BARRIER",
			display: true,
			attribution: "user",
			details: { label: "fork:halve-defer" },
		} as unknown as Entry);
		h.sm.data.leafId = pinId;
		await h.prompt("post1 setup", [{ text: "post1 done" }]);
		await h.prompt("post2 setup", [{ text: "post2 done" }]);
		await h.prompt("tail setup", [{ text: "tail done" }]);

		// Seed 1 pre-pin dense singleton + 2 post-pin L1 segments over both middleBudgetTokens and autoThresholdTokens.
		const snap = h.runtime.snapshot(h.ctx());
		const [t1, , t3, t4] = snap.turns;
		const denseProse = Array.from({ length: 340 }, (_, i) => `preword${i}`).join(" ");
		const postProseA = Array.from({ length: 340 }, (_, i) => `postA${i}`).join(" ");
		const postProseB = Array.from({ length: 340 }, (_, i) => `postB${i}`).join(" ");
		h.runtime.appendState({
			...snap.state,
			nextSeq: 4,
			segments: [
				{ id: "L1-001", level: 1, startEntryId: t1!.startEntryId, endEntryId: t1!.endEntryId, startTurn: t1!.turn, endTurn: t1!.turn, startTimestamp: t1!.startTimestamp, endTimestamp: t1!.endTimestamp, rawTokens: 900, summaryTokens: 780, toolsUsed: [], authoredByModel: "mock/persona", summary: `DENSE-PRE ${denseProse}`, createdAt: Date.now() },
				{ id: "L1-002", level: 1, startEntryId: t3!.startEntryId, endEntryId: t3!.endEntryId, startTurn: t3!.turn, endTurn: t3!.turn, startTimestamp: t3!.startTimestamp, endTimestamp: t3!.endTimestamp, rawTokens: 900, summaryTokens: 780, toolsUsed: [], authoredByModel: "mock/persona", summary: `POST-A ${postProseA}`, createdAt: Date.now() },
				{ id: "L1-003", level: 1, startEntryId: t4!.startEntryId, endEntryId: t4!.endEntryId, startTurn: t4!.turn, endTurn: t4!.turn, startTimestamp: t4!.startTimestamp, endTimestamp: t4!.endTimestamp, rawTokens: 900, summaryTokens: 780, toolsUsed: [], authoredByModel: "mock/persona", summary: `POST-B ${postProseB}`, createdAt: Date.now() },
			],
		});
		h.foldResponder = call => {
			if (call.text.includes("DENSE-PRE")) return `DENSE-PRE ${denseProse} extra`;
			return "Compact merged post-pin memory covering POST-A and POST-B.";
		};
		const callsBefore = h.foldCalls.length;
		// Background auto-fold #1 (triggered via agent_end): hits dense L1-001, consumes maxHalvingSteps=1, defers (does NOT poison auto-halve cache).
		await h.emit("agent_end", { messages: [] });
		await h.runtime.fold.whenIdle();
		expect(h.foldCalls.length - callsBefore).toBe(1);
		expect(h.foldCalls.at(-1)!.text).toContain("DENSE-PRE");
		expect(h.segments().map(s => s.id)).toEqual(["L1-001", "L1-002", "L1-003"]);

		// Background auto-fold #2 (next agent_end): NOT blocked by auto-halve exhaustion cache, skips dense L1-001, merges [L1-002, L1-003] -> L2-004.
		await h.emit("agent_end", { messages: [] });
		await h.runtime.fold.whenIdle();
		expect(h.foldCalls.length - callsBefore).toBe(2);
		expect(h.foldCalls.at(-1)!.text).toContain("POST-A");

		expect(h.foldCalls.at(-1)!.text).toContain("POST-B");
		expect(h.foldCalls.at(-1)!.text).not.toContain("DENSE-PRE");
		expect(h.segments().map(s => s.id)).toEqual(["L1-001", "L2-004"]);
	});
	test("dropping a staged background L1 that hit density floor does not poison a replacement reusing L1-001", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 8_000,
			tailTokens: 350,
			softThresholdRatio: 0.3,
			autoThresholdRatio: 0.72,
			targetRatio: 0.25,
			minSummaryTokens: 120,
			maxHalvingSteps: 2,
		});
		const h = await host(ws);
		// Turns 1-2 hold ~2,200 raw tokens (below autoThreshold=3,600, above bigProse ~1,600 so Stage 1 accepts L1-001).
		const bigTurn = (base: number) => Array.from({ length: 4 }, (_, i) => turnText(base + i)).join("\n");
		await h.prompt(bigTurn(1), [{ text: "t1 done" }]);
		await h.prompt(bigTurn(5), [{ text: "t2 done" }]);
		expect(h.segments()).toHaveLength(0);

		// Add turn 3 (~1,400 tok) directly so total crosses autoThreshold=3,600 while the turn loop stays open.
		h.sm.appendMessage({
			role: "user",
			content: Array.from({ length: 6 }, (_, i) => turnText(10 + i)).join("\n"),
			timestamp: h.sm.tick(),
		} as never);
		h.sm.appendMessage({
			role: "assistant",
			content: [{ type: "text", text: "working on turn 3" }],
			api: "openai-completions",
			provider: "mock",
			model: "persona",
			usage: { input: 100, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 110, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			stopReason: "toolUse",
			timestamp: h.sm.tick(),
		} as never);

		const bigProse = Array.from({ length: 800 }, (_, i) => `denseword${i}`).join(" ");
		let l1Counter = 0;
		let stage2Calls = 0;
		h.foldResponder = call => {
			if (call.text.includes("<span_to_remember")) {
				l1Counter++;
				// Both the dropped staged L1-001 and the replacement L1-001 exceed middleBudgetTokens on their own.
				return l1Counter === 1 ? `STAGED-V1 ${bigProse}` : `REPLACEMENT-V2 ${bigProse}`;
			}
			stage2Calls++;
			// Background Stage 2 hits density floor on STAGED-V1; replacement Stage 2 succeeds cleanly on REPLACEMENT-V2.
			if (call.text.includes("STAGED-V1")) return `STAGED-V1 ${bigProse} unshrunk`;
			return "Compact replacement L2-002 after single-segment recondensation.";
		};
		h.idle = false;
		await h.emit("agent_start", {});
		await h.emit("turn_end", {
			message: { role: "assistant", content: [], stopReason: "toolUse", timestamp: Date.now() },
			toolResults: [{ role: "toolResult", toolCallId: "tc-1", toolName: "read", content: [], isError: false, timestamp: Date.now() }],
		});
		await h.runtime.fold.whenIdle();
		expect(stage2Calls).toBe(1);
		expect(h.runtime.fold.hasStaged).toBe(true);
		expect(h.runtime.fold.stagedKind).toBe("background");
		expect(h.segments()).toHaveLength(0);

		// Explicit fold with tailTokens override drops the staged background fold and starts from nextSeq=1,
		// reusing ID L1-001 for REPLACEMENT-V2. Stage 2 MUST NOT skip REPLACEMENT-V2!
		h.idle = true;
		await h.emit("turn_end", {
			message: { role: "assistant", content: [], stopReason: "stop", timestamp: Date.now() },
			toolResults: [],
		});
		const rep = await h.runtime.requestFold(h.ctx(), { force: true, tailTokens: 0 });
		expect(rep.result.status).toBe("folded");
		expect(stage2Calls).toBe(2);
		expect(rep.result.halvingSteps).toBe(1);
		expect(rep.result.state!.segments.map(s => s.id)).toEqual(["L2-002"]);
		expect(rep.result.state!.segments[0]!.summary).toContain("Compact replacement L2-002");
	});

	test("maxHalvingSteps=0 caches auto-halve exhaustion so background folds do not spin on over-budget Middle", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 6_000,
			tailTokens: 350,
			softThresholdRatio: 0.3,
			autoThresholdRatio: 0.35,
			targetRatio: 0.25,
			minSummaryTokens: 120,
			maxHalvingSteps: 0,
		});
		const h = await host(ws);
		await h.prompt("t1", [{ text: "ok1" }]);
		await h.prompt("t2", [{ text: "ok2" }]);
		await h.prompt("tail", [{ text: "ok3" }]);
		const snap = h.runtime.snapshot(h.ctx());
		const [t1, t2] = snap.turns;
		const proseA = Array.from({ length: 340 }, (_, i) => `segA${i}`).join(" ");
		const proseB = Array.from({ length: 340 }, (_, i) => `segB${i}`).join(" ");
		h.runtime.appendState({
			...snap.state,
			nextSeq: 3,
			segments: [
				{ id: "L1-001", level: 1, startEntryId: t1!.startEntryId, endEntryId: t1!.endEntryId, startTurn: t1!.turn, endTurn: t1!.turn, startTimestamp: t1!.startTimestamp, endTimestamp: t1!.endTimestamp, rawTokens: 900, summaryTokens: 780, toolsUsed: [], authoredByModel: "mock/persona", summary: proseA, createdAt: Date.now() },
				{ id: "L1-002", level: 1, startEntryId: t2!.startEntryId, endEntryId: t2!.endEntryId, startTurn: t2!.turn, endTurn: t2!.turn, startTimestamp: t2!.startTimestamp, endTimestamp: t2!.endTimestamp, rawTokens: 900, summaryTokens: 780, toolsUsed: [], authoredByModel: "mock/persona", summary: proseB, createdAt: Date.now() },
			],
		});
		const before = h.foldCalls.length;
		let starts = 0;
		const origStart = h.runtime.fold.startBackground.bind(h.runtime.fold);
		h.runtime.fold.startBackground = (...args) => {
			starts++;
			return origStart(...args);
		};
		await h.emit("agent_end", { messages: [] });
		await h.runtime.fold.whenIdle();
		await h.emit("agent_end", { messages: [] });
		await h.runtime.fold.whenIdle();
		expect(starts).toBe(1);
		expect(h.foldCalls.length).toBe(before);
	});
});

describe("v0.2.1: subagent transcript widget routing (agent_view_changed)", () => {
	test("formatWidgetLine labels main, matching swarm workers, forked workers, and profileless subagents cleanly", () => {
		const base = {
			enabled: true,
			active: true,
			transport: { supported: true },
			secretsPaused: false,
			foldingInFlight: false,
			headTokens: 10_000,
			middleTokens: 3_000,
			unfoldedMiddleTokens: 0,
			tailTokens: 5_000,
			compiledTokens: 18_000,
			localCompiledTokens: 18_000,
			tokenSource: "provider-anchored" as const,
			segmentCount: 1,
			budgets: {
				windowTokens: 200_000,
				effectiveBudget: 100_000,
				fixedOverheadTokens: 10_000,
				headConvTargetTokens: 0,
				tailTargetTokens: 10_000,
				middleBudgetTokens: 40_000,
				softThresholdTokens: 55_000,
				autoThresholdTokens: 75_000,
				hardThresholdTokens: 85_000,
				targetTokens: 40_000,
			},
			suppression: { settingsOverridden: [], suppressedCompactions: 0, scrubbedProviderPayloads: 0 },
		};
		const withProfile = (name: string) => ({ ...base, agentProfile: { name, path: `/p/${name}.md`, loaded: true, tokens: 400 } });

		expect(formatWidgetLine(withProfile("orion"))).toStartWith("autobio[orion]: ");
		expect(formatWidgetLine(base)).toStartWith("autobio: ");
		// Standalone swarm worker whose agentId suffix matches its profile name avoids redundant duplication.
		expect(formatWidgetLine(withProfile("archivist"), { agentId: "swarm~archivist" })).toStartWith("autobio[swarm~archivist]: ");
		// Forked swarm worker inheriting parent profile shows both worker id and inherited profile name.
		expect(formatWidgetLine(withProfile("orion"), { agentId: "swarm~explorer" })).toStartWith("autobio[swarm~explorer · orion]: ");
		// Subagent without a profile shows its agentId.
		expect(formatWidgetLine(base, { agentId: "0-Researcher" })).toStartWith("autobio[0-Researcher]: ");
		// /tan fork inheriting a profile shows both.
		expect(formatWidgetLine(withProfile("lyra"), { agentId: "0-Tan" })).toStartWith("autobio[0-Tan · lyra]: ");
	});

	test("enabled main shows viewed autobio worker live stats, ignores main updates while focused, and restores main on return", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 12_000, enableInSubagents: false });
		const orionPath = writeProfile(ws, "orion", "I am Orion, the orchestrator.");
		const workerPath = writeProfile(ws, "archivist", "I am Archivist, a swarm worker.");
		const store = createStore();

		const main = await host(ws, { store });
		await main.runtime.updateSessionConfig(main.ctx(), {
			enabled: true,
			agentProfile: { name: "orion", path: orionPath },
		});
		await main.prompt("hello from orion", [{ text: "main ready" }]);
		expect(main.widget).toStartWith("autobio[orion]: ");
		expect(main.widget).toContain("/12k");

		// Spawn an autobio swarm worker (hasUI: false, distinct budget 6k).
		const worker = await host(ws, { store, kind: "sub", agentId: "swarm~archivist", hasUI: false });
		await worker.runtime.updateSessionConfig(worker.ctx(), {
			enabled: true,
			agentProfile: { name: "archivist", path: workerPath },
			overrides: { enableInSubagents: true, budgetTokens: 6_000, tailTokens: 500, softThresholdRatio: 0.4, autoThresholdRatio: 0.5, targetRatio: 0.3 },
		});
		await worker.prompt(turnText(1), [{ text: "worker turn 1" }]);
		// While Main is still focused, worker activity does not hijack Main's widget.
		expect(main.widget).toStartWith("autobio[orion]: ");
		expect(main.widget).toContain("/12k");

		// Switch view to the autobio worker: widget immediately switches to archivist's stats.
		await main.focusAgent("swarm~archivist", worker.sm.getSessionId());
		expect(main.widget).toStartWith("autobio[swarm~archivist]: ");
		expect(main.widget).toContain("/6k");
		expect(main.widget).toContain("(0 segs)");
		const snapshotBeforeMainTurn = main.widget;

		// Main activity while user is viewing worker MUST NOT overwrite the worker's widget.
		await main.prompt(turnText(1), [{ text: "main background work" }]);
		expect(main.widget).toBe(snapshotBeforeMainTurn);

		// Trigger a live gated fold on the worker while focused: Main's widget shows [folding...],
		// then [+1 staged] while mid-turn, then updates to (1 seg) once published on agent_end!
		const gate = Promise.withResolvers<void>();
		worker.foldGate = gate.promise;
		await worker.prompt(turnText(2), [{ text: "worker turn 2" }]);
		worker.idle = false;
		await worker.emit("agent_start", {});
		await worker.emit("turn_end", {
			message: { role: "assistant", content: [], stopReason: "toolUse", timestamp: Date.now() },
			toolResults: [{ role: "toolResult", toolCallId: "tc-w1", toolName: "read", content: [], isError: false, timestamp: Date.now() }],
		});
		const foldPromise = worker.runtime.requestFold(worker.ctx(), { force: true, tailTokens: 0 });
		await nextMacrotask();
		expect(main.widget).toStartWith("autobio[swarm~archivist]: ");
		expect(main.widget).toContain("[folding...]");

		gate.resolve();
		const outcome = await foldPromise;
		expect(outcome.result.status).toBe("folded");
		expect(outcome.deferred).toBe(true);
		expect(main.widget).toStartWith("autobio[swarm~archivist]: ");
		expect(main.widget).toContain("[+1 staged]");
		expect(main.widget).not.toContain("[folding...]");

		worker.idle = true;
		await worker.emit("turn_end", {
			message: { role: "assistant", content: [], stopReason: "stop", timestamp: Date.now() },
			toolResults: [],
		});
		await worker.emit("agent_end", { messages: [] });
		expect(main.widget).toStartWith("autobio[swarm~archivist]: ");
		expect(main.widget).toContain("(1 seg)");
		expect(main.widget).not.toContain("[+1 staged]");

		// Returning to Main restores Main's own widget immediately (reflecting its updated turns).
		await main.focusAgent(undefined, main.sm.getSessionId(), "swarm~archivist");
		expect(main.widget).toStartWith("autobio[orion]: ");
		expect(main.widget).toContain("/12k");
	});

	test("forked autobio worker shows both worker agentId and inherited read-only profile plus pinned tokens", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 12_000 });
		const orionPath = writeProfile(ws, "orion", "I am Orion.");
		const store = createStore();

		const main = await host(ws, { store });
		await main.runtime.updateSessionConfig(main.ctx(), {
			enabled: true,
			agentProfile: { name: "orion", path: orionPath },
		});
		await main.prompt("trunk turn", [{ text: "ok" }]);

		const fork = await host(ws, { store, kind: "sub", agentId: "swarm~explorer", hasUI: false });
		await fork.runtime.updateSessionConfig(fork.ctx(), {
			enabled: true,
			agentProfile: { name: "orion", path: orionPath },
			overrides: { enableInSubagents: true, profileReadOnly: true, budgetTokens: 8_000 },
		});
		fork.sm.appendCustomMessageEntry(AUTOBIO_PIN_CUSTOM_TYPE, "Fork identity: explorer — verify edge cases.", true, { label: "fork:explorer" });
		await fork.prompt("begin fork task", [{ text: "working" }]);

		await main.focusAgent("swarm~explorer", fork.sm.getSessionId());
		expect(main.widget).toStartWith("autobio[swarm~explorer · orion]: ");
		expect(main.widget).toContain(" · P ");
		expect(main.widget).toContain("/8k");

		await main.focusAgent(undefined, main.sm.getSessionId(), "swarm~explorer");
		expect(main.widget).toStartWith("autobio[orion]: ");
		expect(main.widget).toContain("/12k");
	});

	test("focusing non-autobio subagents (unregistered, disabled, or enableInSubagents=false) clears widget cleanly", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, enabled: true, enableInSubagents: false });
		const lyraPath = writeProfile(ws, "lyra", "I am Lyra.");
		const store = createStore();

		const main = await host(ws, { store });
		await main.runtime.updateSessionConfig(main.ctx(), {
			enabled: true,
			agentProfile: { name: "lyra", path: lyraPath },
		});
		expect(main.widget).toStartWith("autobio[lyra]: ");

		// 1. Unregistered subagent (e.g. autobio:false swarm worker or worker-thread subagent)
		await main.focusAgent("swarm~plain", "unregistered-session-id");
		expect(main.widget).toBeUndefined();

		// 2. Subagent with omp-autobio loaded, inherited global enabled:true, but enableInSubagents:false
		const nativeSub = await host(ws, { store, kind: "sub", agentId: "0-Scout", hasUI: false });
		await main.focusAgent("0-Scout", nativeSub.sm.getSessionId(), "swarm~plain");
		expect(main.widget).toBeUndefined();

		// 3. Subagent explicitly disabled via session config
		const disabledSub = await host(ws, { store, kind: "sub", agentId: "swarm~off", hasUI: false });
		await disabledSub.runtime.updateSessionConfig(disabledSub.ctx(), { enabled: false, overrides: { enableInSubagents: true } });
		await main.focusAgent("swarm~off", disabledSub.sm.getSessionId(), "0-Scout");
		expect(main.widget).toBeUndefined();

		// Returning to Main restores Main's widget
		await main.focusAgent(undefined, main.sm.getSessionId(), "swarm~off");
		expect(main.widget).toStartWith("autobio[lyra]: ");
	});

	test("disabled main still renders live widget when viewing an enabled autobio worker, and clears on return", async () => {
		const ws = workspace({ enabled: false });
		const workerPath = writeProfile(ws, "worker-1", "I am Worker 1.");
		const store = createStore();

		const main = await host(ws, { store });
		expect(main.widget).toBeUndefined();

		const worker = await host(ws, { store, kind: "sub", agentId: "swarm~worker-1", hasUI: false });
		await worker.runtime.updateSessionConfig(worker.ctx(), {
			enabled: true,
			agentProfile: { name: "worker-1", path: workerPath },
			overrides: { enableInSubagents: true, budgetTokens: 9_000 },
		});
		await worker.prompt("task", [{ text: "done" }]);
		expect(main.widget).toBeUndefined();

		await main.focusAgent("swarm~worker-1", worker.sm.getSessionId());
		expect(main.widget).toStartWith("autobio[swarm~worker-1]: ");
		expect(main.widget).toContain("/9k");

		await main.focusAgent(undefined, main.sm.getSessionId(), "swarm~worker-1");
		expect(main.widget).toBeUndefined();
	});

	test("direct subagent-to-subagent focus jump unwatches previous worker so stale worker updates never clobber current view", async () => {
		const ws = workspace({ enabled: false });
		const p1 = writeProfile(ws, "alpha", "I am Alpha.");
		const p2 = writeProfile(ws, "beta", "I am Beta.");
		const store = createStore();

		const main = await host(ws, { store });
		const w1 = await host(ws, { store, kind: "sub", agentId: "swarm~alpha", hasUI: false });
		await w1.runtime.updateSessionConfig(w1.ctx(), {
			enabled: true,
			agentProfile: { name: "alpha", path: p1 },
			overrides: { enableInSubagents: true, budgetTokens: 7_000 },
		});
		const w2 = await host(ws, { store, kind: "sub", agentId: "swarm~beta", hasUI: false });
		await w2.runtime.updateSessionConfig(w2.ctx(), {
			enabled: true,
			agentProfile: { name: "beta", path: p2 },
			overrides: { enableInSubagents: true, budgetTokens: 11_000 },
		});

		await main.focusAgent("swarm~alpha", w1.sm.getSessionId());
		expect(main.widget).toStartWith("autobio[swarm~alpha]: ");
		expect(main.widget).toContain("/7k");

		// Jump directly from alpha -> beta without returning to Main.
		await main.focusAgent("swarm~beta", w2.sm.getSessionId(), "swarm~alpha");
		expect(main.widget).toStartWith("autobio[swarm~beta]: ");
		expect(main.widget).toContain("/11k");

		// Alpha updating now must NOT overwrite Beta's widget.
		await w1.prompt("alpha later turn", [{ text: "ok" }]);
		expect(main.widget).toStartWith("autobio[swarm~beta]: ");
		expect(main.widget).toContain("/11k");

		// Beta updating DOES refresh the widget.
		await w2.prompt(turnText(1), [{ text: "beta reply" }]);
		expect(main.widget).toStartWith("autobio[swarm~beta]: ");
		expect(main.widget).toContain("/11k");
	});

	test("focused subagent shutdown clears widget, while late shutdown of a superseded runtime does not evict a revived worker", async () => {
		const ws = workspace({ enabled: true, budgetTokens: 12_000 });
		const p1 = writeProfile(ws, "w1", "I am W1.");
		const store = createStore();

		const main = await host(ws, { store });
		const w1Old = await host(ws, { store, kind: "sub", agentId: "swarm~w1", hasUI: false });
		await w1Old.runtime.updateSessionConfig(w1Old.ctx(), {
			enabled: true,
			agentProfile: { name: "w1", path: p1 },
			overrides: { enableInSubagents: true, budgetTokens: 6_000 },
		});
		const sid = w1Old.sm.getSessionId();

		await main.focusAgent("swarm~w1", sid);
		expect(main.widget).toStartWith("autobio[swarm~w1]: ");

		// Revive race: a new runtime opens the exact same sessionId before the old runtime finishes shutting down.
		const w1Revived = await host(ws, { store, sessionId: sid, kind: "sub", agentId: "swarm~w1", hasUI: false });
		await w1Old.emit("session_shutdown");
		// Old shutdown must NOT evict the revived runtime or clear Main's widget!
		expect(store.registry.get(sid)).toBe(w1Revived.runtime);
		expect(main.widget).toStartWith("autobio[swarm~w1]: ");

		// Shutting down the active revived runtime clears the widget cleanly.
		await w1Revived.emit("session_shutdown");
		expect(store.registry.get(sid)).toBeUndefined();
		expect(main.widget).toBeUndefined();
	});

	test("main session_switch and session_clear while focused drop subagent watch and restore main widget", async () => {
		const ws = workspace({ enabled: true, budgetTokens: 12_000 });
		const p1 = writeProfile(ws, "worker", "I am Worker.");
		const store = createStore();

		const main = await host(ws, { store });
		const worker = await host(ws, { store, kind: "sub", agentId: "swarm~worker", hasUI: false });
		await worker.runtime.updateSessionConfig(worker.ctx(), {
			enabled: true,
			agentProfile: { name: "worker", path: p1 },
			overrides: { enableInSubagents: true, budgetTokens: 6_000 },
		});

		await main.focusAgent("swarm~worker", worker.sm.getSessionId());
		expect(main.widget).toStartWith("autobio[swarm~worker]: ");

		// /clear resets viewedAgent back to Main.
		main.sm.appendBoundary("reset_boundary");
		await main.emit("session_clear");
		expect(main.widget).toStartWith("autobio: ");
		expect(main.widget).toContain("/12k");
		await worker.prompt("worker after clear", [{ text: "ok" }]);
		expect(main.widget).toStartWith("autobio: ");

		// Re-focus worker, then trigger session_switch on Main.
		await main.focusAgent("swarm~worker", worker.sm.getSessionId());
		expect(main.widget).toStartWith("autobio[swarm~worker]: ");
		main.sm.startNew();
		await main.emit("session_switch", { reason: "new" });
		expect(main.widget).toStartWith("autobio: ");
		expect(main.widget).toContain("/12k");
		await worker.prompt("worker after switch", [{ text: "ok" }]);
		expect(main.widget).toStartWith("autobio: ");
	});

	test("focused subagent transitioning active -> inactive updates main widget even with an inherited Head block", async () => {
		const ws = workspace({ enabled: false });
		const p1 = writeProfile(ws, "w1", "I am W1.");
		const store = createStore();

		const main = await host(ws, { store });
		const worker = await host(ws, { store, kind: "sub", agentId: "swarm~w1", hasUI: false });
		await worker.runtime.updateSessionConfig(worker.ctx(), {
			enabled: true,
			agentProfile: { name: "w1", path: p1 },
			overrides: { enableInSubagents: true, budgetTokens: 6_000 },
		});
		const [firstReq] = await worker.prompt("hello", [{ text: "ok" }]);
		// Simulate an inherited systemPrompt that already contains the Autobio Head block.
		worker.committedSystemPrompt = [...firstReq!.system];

		await main.focusAgent("swarm~w1", worker.sm.getSessionId());
		expect(main.widget).toStartWith("autobio[swarm~w1]: H ");

		// Switch worker to unsupported transport and run before_agent_start.
		worker.model = CURSOR;
		await worker.emit("before_agent_start", { systemPrompt: [...worker.committedSystemPrompt] });
		expect(main.widget).toStartWith("autobio[swarm~w1]: inactive (");
	});

	test("default process-local registry coordinates runtimes without explicit deps.registry and cleans up on shutdown", async () => {
		const ws = workspace({ enabled: false });
		const p1 = writeProfile(ws, "proc-worker", "I am Proc Worker.");
		const mainId = `proc-main-${Date.now()}`;
		const workerId = `proc-worker-${Date.now()}`;
		const store = createStore();
		store.sessions.set(mainId, { entries: new Map(), leafId: null, name: undefined, onDisk: false });
		store.sessions.set(workerId, { entries: new Map(), leafId: null, name: undefined, onDisk: false });

		const main = await host(ws, { store, sessionId: mainId, registry: null });
		const worker = await host(ws, { store, sessionId: workerId, kind: "sub", agentId: "swarm~proc-worker", hasUI: false, registry: null });
		try {
			await worker.runtime.updateSessionConfig(worker.ctx(), {
				enabled: true,
				agentProfile: { name: "proc-worker", path: p1 },
				overrides: { enableInSubagents: true, budgetTokens: 5_000 },
			});
			await main.focusAgent("swarm~proc-worker", workerId);
			expect(main.widget).toStartWith("autobio[swarm~proc-worker]: ");
			expect(main.widget).toContain("/5k");
		} finally {
			await worker.emit("session_shutdown");
			await main.emit("session_shutdown");
		}
		expect(main.widget).toBeUndefined();
	});
});

describe("v0.2.2: widget refresh, raw/wire fold stats, swarm-wake scrubbing, and bridge raw-Middle auto-fold", () => {
	test("/autobio status and autobio_timeline refresh a stale Main widget without clobbering a focused subagent widget", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 10_000, autoThresholdRatio: 0.9, tailTokens: 500 });
		const p1 = writeProfile(ws, "worker-a", "I am Worker A.");
		const store = createStore();
		const main = await host(ws, { store });
		await main.prompt("hello", [{ text: "world" }]);

		// Simulate a stale widget (e.g. dropped TSP update or out-of-band usage mutation).
		const lastAssistant = [...main.sm.data.entries.values()].findLast(e => e.type === "message" && e.message?.role === "assistant")!;
		lastAssistant.message!.usage = {
			input: 2_000,
			output: 100,
			cacheRead: 3_000,
			cacheWrite: 0,
			totalTokens: 5_100,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		};
		expect(main.widget).not.toContain("5k/10k");

		// `/autobio status` repaints Main's widget immediately.
		await main.command("status");
		expect(main.widget).toContain("5k/10k");

		// Mutate again and verify `autobio_timeline` also repaints Main's widget.
		lastAssistant.message!.usage = {
			input: 2_000,
			output: 100,
			cacheRead: 4_000,
			cacheWrite: 0,
			totalTokens: 6_100,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		};
		await main.tools.get("autobio_timeline")!.execute("tl-refresh", {}, undefined, undefined, main.ctx());
		expect(main.widget).toContain("6k/10k");

		// When Main is focused on a subagent, `/autobio status` on Main must NOT clobber the focused subagent widget.
		const worker = await host(ws, { store, kind: "sub", agentId: "swarm~worker-a", hasUI: false });
		await worker.runtime.updateSessionConfig(worker.ctx(), {
			enabled: true,
			agentProfile: { name: "worker-a", path: p1 },
			overrides: { enableInSubagents: true, budgetTokens: 8_000 },
		});
		await main.focusAgent("swarm~worker-a", worker.sm.getSessionId());
		expect(main.widget).toStartWith("autobio[swarm~worker-a]: ");
		await main.command("status");
		expect(main.widget).toStartWith("autobio[swarm~worker-a]: ");
	});

	test("bridge-provider raw-Middle auto-fold triggers when downstream trims wire context, records wireTokensBefore, avoids hard-nudge/thrash", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 10_000,
			softThresholdRatio: 0.55,
			autoThresholdRatio: 0.75,
			hardThresholdRatio: 0.85,
			targetRatio: 0.4,
			tailTokens: 500,
		});
		// With budget=10k, auto=7.5k, target=4k -> rawMiddleAutoFoldFloor = max(800, (7500-4000)*0.5) = 1750.
		const h = await host(ws, { model: SIGNED });
		const trimmedUsage = (promptTokens: number) => ({
			input: promptTokens,
			output: 40,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: promptTokens + 40,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		});

		// Anti-thrash: 1 tiny turn in unfolded Middle (~100 tok) + 1 giant Tail turn (~7,500 tok) trimmed to 3,200 on wire.
		// localCompiledTokens >= 7,500, but unfoldedMiddleTokens < 1,750 -> must NOT trigger auto-fold or hard nudge!
		await h.prompt("short setup turn", [{ text: "ok", usage: trimmedUsage(2_000) }]);
		await h.prompt(`giant tail turn ${"tokenword ".repeat(3_800)}`, [{ text: "ok", usage: trimmedUsage(3_200) }]);
		await h.runtime.fold.whenIdle();
		expect(h.foldCalls).toHaveLength(0);
		expect(h.runtime.unfitReason).toBeUndefined();
		expect(h.runtime.status(h.ctx()).tokenSource).toBe("provider-anchored");

		// Now push the giant turn out of Tail into unfolded Middle with a third short turn (still trimmed to 3,400 on wire,
		// well below soft=5.5k and auto=7.5k!). localCompiledTokens >= 7.5k AND unfoldedMiddleTokens >= 1,750 -> triggers auto-fold!
		await h.prompt("next turn pushing giant turn into unfolded middle", [{ text: "ok", usage: trimmedUsage(3_400) }]);
		await h.runtime.fold.whenIdle();
		expect(h.foldCalls).toHaveLength(1);
		expect(h.segments().map(s => s.id)).toEqual(["L1-001"]);

		// Recorded stats carry BOTH local message tokens and provider-anchored wireTokensBefore; status and timeline distinguish them clearly.
		const lastStats = h.states().at(-1)!.stats;
		expect(lastStats.lastFoldTokensBefore).toBeGreaterThan(5_000);
		expect(lastStats.lastFoldWireTokensBefore).toBeGreaterThanOrEqual(3_400);
		expect(lastStats.lastFoldWireTokensBefore).toBeLessThan(5_000);
		await h.command("status");
		const statusText = h.sentMessages.at(-1)!.content;
		expect(statusText).toContain(`local msg ~${lastStats.lastFoldTokensBefore} → ~${lastStats.lastFoldTokensAfter} tokens; provider-anchored ~${lastStats.lastFoldWireTokensBefore}`);
		const tl = (await h.tools.get("autobio_timeline")!.execute("tl-wire-fold", {}, undefined, undefined, h.ctx())) as {
			content: { text: string }[];
		};
		expect(tl.content.map(c => c.text).join("")).toContain(`local msg ~${lastStats.lastFoldTokensBefore} → ~${lastStats.lastFoldTokensAfter} tok; provider-anchored ~${lastStats.lastFoldWireTokensBefore}`);
	});

	test("manual /autobio fold without --force succeeds when unfolded raw Middle crosses soft threshold behind a trimming bridge", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 10_000,
			softThresholdRatio: 0.55,
			autoThresholdRatio: 0.85,
			hardThresholdRatio: 0.9,
			targetRatio: 0.4,
			tailTokens: 500,
		});
		// rawMiddleAutoFoldFloor = max(800, (8500-4000)*0.5) = 2250.
		const h = await host(ws);
		const trimmedUsage = (promptTokens: number) => ({
			input: promptTokens,
			output: 40,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: promptTokens + 40,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		});
		await h.prompt(`unfolded raw turn ${"alpha beta gamma ".repeat(1_800)}`, [{ text: "ok", usage: trimmedUsage(2_500) }]);
		await h.prompt("tail turn", [{ text: "ok", usage: trimmedUsage(2_600) }]);
		await h.runtime.fold.whenIdle();
		// Wire is 2.6k (< soft 5.5k), local is ~6.5k (>= soft 5.5k, < auto 8.5k), unfolded >= 2.25k -> no auto-fold yet, but manual fold admits without --force!
		expect(h.foldCalls).toHaveLength(0);
		await h.command("fold");
		expect(h.foldCalls).toHaveLength(1);
		const foldCard = h.sentMessages.at(-1)!.content;
		expect(foldCard).toContain("Local messages: ~");
		expect(foldCard).toContain("(provider-anchored ~");
	});

	test("non-bridge 1-token estimator drift does NOT trigger raw-Middle auto-fold or manual soft-fold", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 10_000,
			softThresholdRatio: 0.55,
			autoThresholdRatio: 0.75,
			hardThresholdRatio: 0.85,
			targetRatio: 0.4,
			tailTokens: 500,
		});
		const h = await host(ws);
		// Build ~7.6k local tokens (>= auto 7.5k) with a realistic non-bridge provider-anchored prompt of ~7.45k (< auto 7.5k, <2% drift).
		await h.prompt(`unfolded raw turn ${"alpha beta gamma ".repeat(1_850)}`, [{ text: "ok" }]);
		const beforeTail = h.runtime.measure(h.ctx())!;
		const driftPrompt = Math.min(7_450, beforeTail.localCompiledTokens - 10);
		await h.prompt("short tail", [
			{
				text: "ok",
				usage: { input: driftPrompt, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: driftPrompt + 10, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			},
		]);
		await h.runtime.fold.whenIdle();
		const m = h.runtime.measure(h.ctx())!;
		expect(m.tokenSource).toBe("provider-anchored");
		expect(m.compiledTokens).toBeLessThan(m.budgets.autoThresholdTokens);
		expect(m.localCompiledTokens).toBeGreaterThanOrEqual(m.budgets.autoThresholdTokens);
		expect(h.foldCalls).toHaveLength(0);
	});

	test("#autoExhausted restores unfitReason after temporary dip and invalidates when middleBudgetTokens shrinks", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 4_000,
			softThresholdRatio: 0.5,
			autoThresholdRatio: 0.6,
			hardThresholdRatio: 0.85,
			targetRatio: 0.45,
			tailTokens: 200,
			maxInputTokensPerPass: 300,
		});
		const h = await host(ws);
		const usage = (promptTokens: number) => ({
			input: promptTokens,
			output: 10,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: promptTokens + 10,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		});
		// Oversized unfolded turn (> maxInputTokensPerPass 300) settles as `unfit` and caches `#autoExhausted`.
		await h.prompt(`huge turn ${"unfitword ".repeat(350)}`, [{ text: "ok", usage: usage(1_200) }]);
		await h.prompt("tail", [{ text: "ok", usage: usage(2_600) }]);
		await h.runtime.fold.whenIdle();
		expect(h.foldCalls).toHaveLength(0);
		const firstReason = h.runtime.unfitReason;
		expect(firstReason).toBeDefined();

		// Simulate provider occupancy temporarily dipping below autoThreshold (2,400), clearing unfitReason,
		// then rising back over threshold on the exact same unfolded range -> unfitReason must be restored!
		const lastAssistant = [...h.sm.data.entries.values()].findLast(e => e.type === "message" && e.message?.role === "assistant")!;
		const highUsage = lastAssistant.message!.usage;
		lastAssistant.message!.usage = usage(1_800);
		await h.emit("turn_end", { turnIndex: 2, message: lastAssistant.message, toolResults: [] });
		expect(h.runtime.unfitReason).toBeUndefined();
		lastAssistant.message!.usage = highUsage;
		await h.emit("turn_end", { turnIndex: 3, message: lastAssistant.message, toolResults: [] });
		await h.runtime.fold.whenIdle();
		expect(h.runtime.unfitReason).toBe(firstReason);

		// Now test geometry-change invalidation: when unshrinkable pre-pin residue + in-budget segments settle as `noop`,
		// growing fixed overhead shrinks `budgets.middleBudgetTokens` below `middleSegmentTokens`, which MUST invalidate
		// `#autoExhausted` even though the unfolded residue range and `effectiveBudget` did not change!
		const ws2 = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 8_000,
			softThresholdRatio: 0.5,
			autoThresholdRatio: 0.65,
			hardThresholdRatio: 0.85,
			targetRatio: 0.45,
			tailTokens: 200,
			minSummaryTokens: 120,
		});
		const h2 = await host(ws2);
		// Seed 2 segments (~500 tok each = ~1,000 tok) plus a tiny unshrinkable unfolded pre-pin residue turn (~20 tok).
		await h2.prompt("turn A " + "word ".repeat(300), [{ text: "ok A" }]);
		await h2.prompt("turn B " + "word ".repeat(300), [{ text: "ok B" }]);
		await h2.command("fold --force");
		await h2.prompt("turn C " + "word ".repeat(300), [{ text: "ok C" }]);
		await h2.command("fold --force");
		expect(h2.segments()).toHaveLength(2);
		// Append a tiny pre-pin residue turn + pin + tail so unfoldedMiddleTurns=[tiny] is skipped (< minSummaryTokens)
		// while middleSegmentTokens (~500) fits in middleBudgetTokens (~2,500) -> Stage 1 skips, Stage 2 noop -> cached!
		await h2.prompt("tiny", [{ text: "ok", usage: usage(5_500) }]);
		h2.sm.appendCustomMessageEntry(AUTOBIO_PIN_CUSTOM_TYPE, "PIN-BOUNDARY", true, { label: "pin:test" });
		await h2.prompt("tail after pin", [{ text: "ok", usage: usage(5_500) }]);
		await h2.runtime.fold.whenIdle();
		const callsBeforeGrow = h2.foldCalls.length;
		// Grow committedSystemPrompt by ~4,000 tok so middleBudgetTokens shrinks below current segments -> cache MUST miss and halve!
		h2.committedSystemPrompt = [...h2.committedSystemPrompt, "extra overhead ".repeat(2_200)];
		const last2 = [...h2.sm.data.entries.values()].findLast(e => e.type === "message" && e.message?.role === "assistant")!;
		await h2.emit("turn_end", { turnIndex: 9, message: last2.message, toolResults: [] });
		await h2.runtime.fold.whenIdle();
		expect(h2.foldCalls.length).toBeGreaterThan(callsBeforeGrow);
	});

	test("openLoopSurvivesPrefixChange fails closed when a wire-invisible length assistant trails an open signed tool loop", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 6_000,
			softThresholdRatio: 0.7,
			autoThresholdRatio: 0.85,
			hardThresholdRatio: 0.9,
			targetRatio: 0.4,
			tailTokens: 200,
		});
		const h = await host(ws, { model: SIGNED });
		await h.prompt(turnText(1), [{ text: "done 1" }]);
		await h.prompt(turnText(2), [{ text: "done 2" }]);
		await h.command("fold --force");
		expect(h.segments()).toHaveLength(1);
		await h.prompt(turnText(3), [{ text: "done 3" }]);
		// Build an open signed tool loop followed by a wire-invisible truncated `length` thinking-only assistant,
		// with total compiled tokens above hardThresholdTokens (5,400).
		h.sm.appendMessage({ role: "user", content: `open loop start ${"padding ".repeat(4_800)}`, timestamp: Date.now() });
		h.sm.appendMessage({
			role: "assistant",
			content: [
				{ type: "thinking", thinking: "signed", thinkingSignature: "sig-open" },
				{ type: "toolCall", id: "tc_open", name: "bash", arguments: {} },
			],
			api: SIGNED.api,
			provider: SIGNED.provider,
			model: SIGNED.id,
			stopReason: "toolUse",
			timestamp: Date.now(),
		} as never);
		h.sm.appendMessage({
			role: "toolResult",
			toolCallId: "tc_open",
			toolName: "bash",
			content: [{ type: "text", text: "ok" }],
			isError: false,
			timestamp: Date.now(),
		} as never);
		h.sm.appendMessage({
			role: "assistant",
			content: [{ type: "thinking", thinking: "truncated", thinkingSignature: "sig-cut" }],
			api: SIGNED.api,
			provider: SIGNED.provider,
			model: SIGNED.id,
			stopReason: "length",
			timestamp: Date.now(),
		} as never);
		// Switch to unsigned PERSONA mid-loop BEFORE turn_end stages a background fold under PERSONA:
		// at `context` above hardThresholdTokens, `openLoopSurvivesPrefixChange` MUST return false because
		// the trailing length thinking-only assistant is wire-invisible and SIGNED's tool loop is still open!
		h.model = PERSONA;
		await h.emit("turn_end", {
			turnIndex: 4,
			message: h.sm.getBranch().at(-1)!.message,
			toolResults: [{ role: "toolResult", toolCallId: "tc_open", toolName: "bash", content: [{ type: "text", text: "ok" }], isError: false, timestamp: Date.now() }],
		});
		await h.runtime.fold.whenIdle();
		expect(h.runtime.fold.hasStaged).toBe(true);
		const beforeSeq = h.states().at(-1)!.nextSeq;
		const preMeasured = h.runtime.measure(h.ctx())!;
		expect(preMeasured.compiledTokens).toBeGreaterThanOrEqual(preMeasured.budgets.hardThresholdTokens);
		const liveMessages = h.sm
			.getBranch()
			.filter(e => e.type === "message" && e.message)
			.map(e => e.message!);
		await h.emit("context", { messages: liveMessages });
		expect(h.runtime.fold.hasStaged).toBe(true);
		expect(h.states().at(-1)!.nextSeq).toBe(beforeSeq);
	});

	test("openLoopSurvivesPrefixChange fails closed for a declared dotted tool name on a signed open loop", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 6_000,
			softThresholdRatio: 0.7,
			autoThresholdRatio: 0.85,
			hardThresholdRatio: 0.9,
			targetRatio: 0.4,
			tailTokens: 200,
		});
		const h = await host(ws, { model: SIGNED });
		h.activeTools = [...h.activeTools, "some.tool"];
		await h.prompt(turnText(1), [{ text: "done 1" }]);
		await h.prompt(turnText(2), [{ text: "done 2" }]);
		await h.command("fold --force");
		await h.prompt(turnText(3), [{ text: "done 3" }]);
		h.sm.appendMessage({ role: "user", content: `open loop dotted ${"padding ".repeat(4_800)}`, timestamp: Date.now() });
		h.sm.appendMessage({
			role: "assistant",
			content: [
				{ type: "thinking", thinking: "signed", thinkingSignature: "sig-dot" },
				{ type: "toolCall", id: "tc_dot", name: "some.tool", arguments: {} },
			],
			api: SIGNED.api,
			provider: SIGNED.provider,
			model: SIGNED.id,
			stopReason: "toolUse",
			timestamp: Date.now(),
		} as never);
		h.sm.appendMessage({
			role: "toolResult",
			toolCallId: "tc_dot",
			toolName: "some.tool",
			content: [{ type: "text", text: "ok" }],
			isError: false,
			timestamp: Date.now(),
		} as never);
		h.model = PERSONA;
		await h.emit("turn_end", {
			turnIndex: 4,
			message: h.sm.getBranch().at(-1)!.message,
			toolResults: [{ role: "toolResult", toolCallId: "tc_dot", toolName: "some.tool", content: [{ type: "text", text: "ok" }], isError: false, timestamp: Date.now() }],
		});
		await h.runtime.fold.whenIdle();
		expect(h.runtime.fold.hasStaged).toBe(true);
		const beforeSeq = h.states().at(-1)!.nextSeq;
		const preMeasured = h.runtime.measure(h.ctx())!;
		expect(preMeasured.compiledTokens).toBeGreaterThanOrEqual(preMeasured.budgets.hardThresholdTokens);
		const liveMessages = h.sm
			.getBranch()
			.filter(e => e.type === "message" && e.message)
			.map(e => e.message!);
		await h.emit("context", { messages: liveMessages });
		expect(h.runtime.fold.hasStaged).toBe(true);
		expect(h.states().at(-1)!.nextSeq).toBe(beforeSeq);
	});

	test("openLoopSurvivesPrefixChange fails closed for an image toolResult when Completions compat.stripImageInput is true", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 6_000,
			softThresholdRatio: 0.7,
			autoThresholdRatio: 0.85,
			hardThresholdRatio: 0.9,
			targetRatio: 0.4,
			tailTokens: 200,
		});
		const guardedCompletions = {
			...PERSONA,
			input: ["text", "image"],
			compat: { stripImageInput: true },
		} as unknown as Model;
		const h = await host(ws, { model: SIGNED });
		await h.prompt(turnText(1), [{ text: "done 1" }]);
		await h.prompt(turnText(2), [{ text: "done 2" }]);
		await h.command("fold --force");
		await h.prompt(turnText(3), [{ text: "done 3" }]);
		h.sm.appendMessage({ role: "user", content: `open loop img ${"padding ".repeat(4_800)}`, timestamp: Date.now() });
		h.sm.appendMessage({
			role: "assistant",
			content: [
				{ type: "thinking", thinking: "signed", thinkingSignature: "sig-img" },
				{ type: "toolCall", id: "tc_img", name: "read", arguments: {} },
			],
			api: SIGNED.api,
			provider: SIGNED.provider,
			model: SIGNED.id,
			stopReason: "toolUse",
			timestamp: Date.now(),
		} as never);
		const imgToolResult = {
			role: "toolResult",
			toolCallId: "tc_img",
			toolName: "read",
			content: [{ type: "text", text: "ok" }, { type: "image", data: "AA==", mimeType: "image/png" }],
			isError: false,
			timestamp: Date.now(),
		};
		h.sm.appendMessage(imgToolResult as never);
		h.model = guardedCompletions;
		await h.emit("turn_end", {
			turnIndex: 4,
			message: h.sm.getBranch().at(-1)!.message,
			toolResults: [imgToolResult],
		});
		await h.runtime.fold.whenIdle();
		expect(h.runtime.fold.hasStaged).toBe(true);
		const beforeSeq = h.states().at(-1)!.nextSeq;
		const preMeasured = h.runtime.measure(h.ctx())!;
		expect(preMeasured.compiledTokens).toBeGreaterThanOrEqual(preMeasured.budgets.hardThresholdTokens);
		const liveMessages = h.sm
			.getBranch()
			.filter(e => e.type === "message" && e.message)
			.map(e => e.message!);
		await h.emit("context", { messages: liveMessages });
		expect(h.runtime.fold.hasStaged).toBe(true);
		expect(h.states().at(-1)!.nextSeq).toBe(beforeSeq);
	});
});

describe("v0.2.3: pauseNudgeMode for orchestrated subagents and TUI control", () => {
	async function runSubagentSignedLoop(
		pauseNudgeMode: "auto" | "nudge-only" | "nudge-and-wake" | "off",
		hostOpts: { kind: "main" | "sub"; hasUI: boolean } = { kind: "sub", hasUI: false },
	): Promise<{ h: FakeHost; loop: WireRequest[] }> {
		const ws = workspace({
			...FOLDING_CONFIG,
			enableInSubagents: true,
			pauseNudgeMode,
			budgetTokens: 6_000,
			autoThresholdRatio: 0.55,
			hardThresholdRatio: 0.72,
			targetRatio: 0.4,
			tailTokens: 400,
		});
		const h = await host(ws, { model: SIGNED, kind: hostOpts.kind, hasUI: hostOpts.hasUI });
		for (let t = 1; t <= 3; t++) await h.prompt(turnText(t), [{ text: `reply ${t}` }]);
		const steps: ReplySpec[] = Array.from({ length: 8 }, (_, step) => ({
			thinking: `SUB-REASONING-${step}`,
			signature: `sig-sub-${step}`,
			text: turnText(100 + step),
			tools: [{ name: "bash", args: { command: `step ${step}` } }],
			afterTurn: async running => {
				await running.runtime.fold.whenIdle();
			},
		}));
		const loop = await h.prompt("long worker turn", [...steps, { text: "paused cleanly" }]);
		return { h, loop };
	}

	test("auto mode leaves print/subagent loops untouched (no nudge, no auto-wake) while publishing at turn end", async () => {
		const { h } = await runSubagentSignedLoop("auto", { kind: "sub", hasUI: false });
		expect(h.sentMessages.filter(m => m.customType === "autobio-nudge")).toHaveLength(0);
		expect(h.sentMessages.filter(m => m.customType === "autobio-resume")).toHaveLength(0);
		expect(h.segments().map(s => s.id)).toEqual(["L1-001"]);
	});

	test("nudge-only in print/subagent delivers ONE prefix-stable pause aside without emitting autobio-resume", async () => {
		const { h, loop } = await runSubagentSignedLoop("nudge-only", { kind: "sub", hasUI: false });
		const nudges = h.sentMessages.filter(m => m.customType === "autobio-nudge");
		expect(nudges).toHaveLength(1);
		expect(nudges[0]).toMatchObject({ customType: "autobio-nudge", display: false, options: { deliverAs: "aside" } });
		expect(nudges[0]!.content).toContain("End your turn now");
		expect(nudges[0]!.content).toContain("L1-001");
		expect(nudges[0]!.content).not.toContain("automatically woken");
		// Prefix stayed monotonic across the open signed loop.
		for (let i = 1; i < loop.length; i++) {
			const prev = loop[i - 1]!.messages;
			expect(loop[i]!.messages.slice(0, prev.length)).toEqual(prev);
		}
		// Staged fold published at agent_end, and autobio did NOT emit a competing autobio-resume.
		expect(h.segments().map(s => s.id)).toEqual(["L1-001"]);
		expect(h.sentMessages.filter(m => m.customType === "autobio-resume")).toHaveLength(0);
	});

	test("nudge-and-wake in print/subagent delivers both autobio-nudge and autobio-resume on clean stop", async () => {
		const { h } = await runSubagentSignedLoop("nudge-and-wake", { kind: "sub", hasUI: false });
		const nudges = h.sentMessages.filter(m => m.customType === "autobio-nudge");
		expect(nudges).toHaveLength(1);
		expect(nudges[0]!.content).toContain("automatically woken");
		const resumes = h.sentMessages.filter(m => m.customType === "autobio-resume");
		expect(resumes).toHaveLength(1);
		expect(resumes[0]).toMatchObject({ customType: "autobio-resume", display: true, options: { triggerTurn: true } });
	});

	test("nudge-and-wake in headless print main continues only nudged runs (including a second pause under stop_hook_active) and preserves ordinary final answers", async () => {
		const { h: wakeHost } = await runSubagentSignedLoop("nudge-and-wake", { kind: "main", hasUI: false });
		expect(wakeHost.sentMessages.filter(m => m.customType === "autobio-nudge")).toHaveLength(1);
		expect(wakeHost.segments().map(s => s.id)).toEqual(["L1-001"]);
		expect(wakeHost.lastSessionStopResult).toMatchObject({ continue: true });
		const firstCont = (wakeHost.lastSessionStopResult as { additionalContext?: string }).additionalContext ?? "";
		expect(firstCont).toContain("Published staged memory (L1-001)");
		expect(wakeHost.sentMessages.filter(m => m.customType === "autobio-resume")).toHaveLength(0);

		// Second pause inside the stop-hook-continued run (`stop_hook_active: true`): new tool work stages a
		// fresh fold + fresh same-run pause nudge, so `session_stop` MUST continue again.
		const moreSteps: ReplySpec[] = Array.from({ length: 8 }, (_, step) => ({
			thinking: `SUB2-REASONING-${step}`,
			signature: `sig-sub2-${step}`,
			text: turnText(200 + step),
			tools: [{ name: "bash", args: { command: `phase2 step ${step}` } }],
			afterTurn: async running => {
				await running.runtime.fold.whenIdle();
			},
		}));
		await wakeHost.prompt(firstCont, [...moreSteps, { text: "paused cleanly a second time" }], {
			stopHookActive: true,
			continuation: true,
		});
		expect(wakeHost.sentMessages.filter(m => m.customType === "autobio-nudge")).toHaveLength(2);
		expect(wakeHost.segments().length).toBeGreaterThanOrEqual(2);
		expect(wakeHost.lastSessionStopResult).toMatchObject({ continue: true });
		const secondCont = (wakeHost.lastSessionStopResult as { additionalContext?: string }).additionalContext ?? "";
		expect(secondCont).toContain("Published staged memory");
		expect(wakeHost.sentMessages.filter(m => m.customType === "autobio-resume")).toHaveLength(0);

		// Final answer after the second continuation (no new pause nudge) ends cleanly without continuing.
		await wakeHost.prompt(secondCont, [{ text: '{"status":"ok","report":"final-stdout-answer"}' }], {
			stopHookActive: true,
			continuation: true,
		});
		expect(wakeHost.lastSessionStopResult).toBeUndefined();
		expect(wakeHost.sentMessages.filter(m => m.customType === "autobio-resume")).toHaveLength(0);

		// Ordinary no-nudge final answer that crosses autoThreshold and publishes a fold during `session_stop`
		// MUST NOT trigger a continuation turn (which would overwrite stdout in `-p` mode).
		const noNudgeWs = workspace({
			...FOLDING_CONFIG,
			pauseNudgeMode: "nudge-and-wake",
			budgetTokens: 6_000,
			autoThresholdRatio: 0.55,
			hardThresholdRatio: 0.9,
			targetRatio: 0.4,
			tailTokens: 400,
		});
		const noNudgeHost = await host(noNudgeWs, { model: SIGNED, kind: "main", hasUI: false });
		for (let t = 1; t <= 6; t++) await noNudgeHost.prompt(turnText(t), [{ text: `reply ${t}` }]);
		expect(noNudgeHost.segments()).toHaveLength(0);
		await noNudgeHost.prompt(turnText(7), [{ text: '{"result":"nontrivial-final-json","items":[1,2,3]}' }]);
		expect(noNudgeHost.sentMessages.filter(m => m.customType === "autobio-nudge")).toHaveLength(0);
		expect(noNudgeHost.segments().map(s => s.id)).toEqual(["L1-001"]);
		expect(noNudgeHost.lastSessionStopResult).toBeUndefined();

		const { h: nudgeOnlyHost } = await runSubagentSignedLoop("nudge-only", { kind: "main", hasUI: false });
		expect(nudgeOnlyHost.sentMessages.filter(m => m.customType === "autobio-nudge")).toHaveLength(1);
		expect(nudgeOnlyHost.segments().map(s => s.id)).toEqual(["L1-001"]);
		expect(nudgeOnlyHost.lastSessionStopResult).toBeUndefined();
		expect(nudgeOnlyHost.sentMessages.filter(m => m.customType === "autobio-resume")).toHaveLength(0);
	});

	test("off disables both autobio-nudge and autobio-resume even in interactive TUI main", async () => {
		const { h } = await runSubagentSignedLoop("off", { kind: "main", hasUI: true });
		expect(h.sentMessages.filter(m => m.customType === "autobio-nudge")).toHaveLength(0);
		expect(h.sentMessages.filter(m => m.customType === "autobio-resume")).toHaveLength(0);
		expect(h.segments().map(s => s.id)).toEqual(["L1-001"]);
	});
});

describe("v0.3.0: /autobio roll and archiveChain lifecycle", () => {
	test("/autobio roll guards non-main, disabled, busy, empty-without-force, and cleans up on cancelled switchSession", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 6_000, tailTokens: 400 });
		const sub = await host(ws, { model: PERSONA, kind: "sub", hasUI: true });
		await sub.command("roll");
		expect(sub.notices.at(-1)?.message).toContain("only run in the main session");

		const disabledWs = workspace({ enabled: false });
		const disabled = await host(disabledWs, { model: PERSONA, kind: "main", hasUI: true });
		await disabled.command("roll");
		expect(disabled.notices.at(-1)?.message).toContain("disabled in this session");

		const h = await host(ws, { model: PERSONA, kind: "main", hasUI: true });
		const s1File = join(ws.cwd, "s1.jsonl");
		h.sm.persistToDisk(s1File, ws.cwd);
		h.idle = false;
		await h.command("roll");
		expect(h.notices.at(-1)?.message).toContain("Wait for the current turn");
		h.idle = true;

		// No folded live segments yet -> refuses without --fold or --force.
		await h.prompt("hello before fold", [{ text: "hi" }]);
		h.sm.persistToDisk(s1File, ws.cwd);
		await h.command("roll");
		expect(h.notices.at(-1)?.message).toContain("Nothing to trim yet");

		// Fold turns, then cancel switchSession -> must remove temp rolled-over file and leave session untouched.
		for (let t = 2; t <= 6; t++) await h.prompt(turnText(t), [{ text: `reply ${t}` }]);
		await h.command("fold --force");
		expect(h.segments().length).toBeGreaterThanOrEqual(1);
		h.sm.persistToDisk(s1File, ws.cwd);
		h.switchSessionMode = "cancel";
		await h.command("roll");
		expect(h.notices.at(-1)?.message).toContain("cancelled");
		expect(h.sm.getSessionFile()).toBe(s1File);
	});

	test("/autobio roll --fold rolls over to a lean session, preserves archive retrieval, and reset-state keeps archived segments by default", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 6_000,
			softThresholdRatio: 0.9,
			autoThresholdRatio: 0.95,
			tailTokens: 400,
		});
		const h = await host(ws, { model: PERSONA, kind: "main", hasUI: true });
		const s1File = join(ws.cwd, "2026-12-06T00-00-00-000Z_roll-s1.jsonl");
		await h.prompt("Turn 1 secret: ROLL-INTEGRATION-NEEDLE-1. " + turnText(1), [{ text: "reply 1" }]);
		for (let t = 2; t <= 6; t++) await h.prompt(turnText(t), [{ text: `reply ${t}` }]);
		// Persist S1 right before roll (and ensure S1 on disk has all turns before `--fold` runs? No: `--fold` writes to S1 first;
		// in FakeHost, persist right after fold or roll after manual fold so S1 on disk has the exact leaf!).
		await h.command("fold --force");
		expect(h.segments().length).toBeGreaterThanOrEqual(1);
		h.sm.persistToDisk(s1File, ws.cwd);

		await h.command("roll");
		const s2File = h.sm.getSessionFile();
		expect(s2File).not.toBe(s1File);
		expect(existsSync(s2File)).toBe(true);
		expect(h.sentMessages.at(-1)?.customType).toBe("autobio-roll");
		expect(h.segments().every(s => s.archived === true)).toBe(true);

		// Search & read tools span the archived S1 file seamlessly!
		const searchRes = await h.callTool("autobio_search", { query: "ROLL-INTEGRATION-NEEDLE-1" });
		expect(searchRes.isError).toBeUndefined();
		expect(searchRes.text).toContain("ROLL-INTEGRATION-NEEDLE-1");
		expect(searchRes.text).toContain("turn 1");

		const timelineRes = await h.callTool("autobio_timeline", {});
		expect(timelineRes.text).toContain("Archive chain:");
		expect(timelineRes.text).toContain("(archived)");

		// Next live prompt sends archived memory block + Tail cleanly.
		const wireBefore = h.wire.length;
		await h.prompt("Post-rollover prompt", [{ text: "Post-rollover reply" }]);
		expect(h.wire[wireBefore]!.text).toContain(MEMORY_MARKER);

		// Default reset-state keeps archived segments; --drop-archived drops them while keeping archiveChain searchable.
		const archivedCount = h.segments().length;
		await h.command("reset-state");
		expect(h.segments()).toHaveLength(archivedCount);
		expect(h.notices.at(-1)?.message).toContain(`Kept ${archivedCount} archived segment(s)`);

		await h.command("reset-state --drop-archived");
		expect(h.segments()).toHaveLength(0);
		const searchAfterDrop = await h.callTool("autobio_search", { query: "ROLL-INTEGRATION-NEEDLE-1" });
		expect(searchAfterDrop.text).toContain("ROLL-INTEGRATION-NEEDLE-1");

		// Missing archive warns explicitly rather than failing silently.
		unlinkSync(s1File);
		await h.emit("session_shutdown");
		await h.start();
		const missingRes = await h.callTool("autobio_search", { query: "ROLL-INTEGRATION-NEEDLE-1" });
		expect(missingRes.text).toContain("WARNING: Some archived history could not be loaded");
	});

	test("/autobio roll refuses inactive runtime, preserves active journal if switchSession throws after commit, and aborts if branch moves during flush", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 6_000, tailTokens: 400 });

		const inactiveHost = await host(ws, { model: CURSOR, kind: "main", hasUI: true });
		inactiveHost.sm.persistToDisk(join(ws.cwd, "cursor.jsonl"), ws.cwd);
		await inactiveHost.command("roll --force");
		expect(inactiveHost.notices.at(-1)?.message).toContain("inactive");

		const h = await host(ws, { model: PERSONA, kind: "main", hasUI: true });
		const s1File = join(ws.cwd, "2026-12-06T00-00-00-000Z_fence.jsonl");
		for (let t = 1; t <= 6; t++) await h.prompt(turnText(t), [{ text: `reply ${t}` }]);
		await h.command("fold --force");
		h.sm.persistToDisk(s1File, ws.cwd);
		h.sm.flushHook = () => {
			h.sm.appendMessage({ role: "user", content: "concurrent entry", timestamp: h.sm.tick() });
		};
		await h.command("roll");
		expect(h.notices.at(-1)?.message).toContain("branch moved while flushing");
		expect(h.sm.getSessionFile()).toBe(s1File);
		h.sm.flushHook = undefined;

		h.sm.persistToDisk(s1File, ws.cwd);
		h.switchSessionMode = "throw-after-commit";
		await h.command("roll");
		const adoptedFile = h.sm.getSessionFile();
		expect(adoptedFile).not.toBe(s1File);
		expect(existsSync(adoptedFile)).toBe(true);
		expect(h.notices.at(-1)?.message).toContain("host transcript reload failed");
		expect(h.notices.at(-1)?.message).toContain("active and intact");

		h.switchSessionMode = "throw-before-commit";
		await h.command("roll --force");
		expect(h.sm.getSessionFile()).toBe(adoptedFile);
		expect(h.notices.at(-1)?.message).toContain("disk error before switch");
	});
});

describe("v0.3.1: Anthropic reader policy across retrieval tools and refusal error isolation", () => {
	test("keeps provider refusal text out of autobio_fold and autobio_timeline model outputs while preserving /autobio status diagnostics, and applies Claude reader policy to search/read/scout", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 6_000, tailTokens: 400 });
		let refuseFold = true;
		const h = await host(ws, {
			model: SIGNED,
			kind: "main",
			hasUI: true,
		});
		h.completeOverride = async (requestModel, context) => {
			if (refuseFold) {
				return {
					role: "assistant",
					content: [],
					api: requestModel.api,
					provider: requestModel.provider,
					model: requestModel.id,
					usage: { input: 100, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 100, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
					stopReason: "error",
					errorMessage:
						"Refusal (reasoning_extraction): This request was blocked as it seems to violate Anthropic's Terms of Service restrictions on reverse engineering or duplicating model outputs.",
					stopDetails: { type: "refusal", category: "reasoning_extraction" },
					timestamp: Date.now(),
				} as unknown as AssistantMessage;
			}
			const text = String(context.messages[0]?.content ?? "");
			expect(text).not.toContain("INTERRUPTED-LIVE-SECRET");
			expect(text).not.toContain("BLOCK2-THINK-SECRET");
			return {
				role: "assistant",
				content: [{ type: "text", text: JSON.stringify({ findings: [{ entryId: "e2", quote: "BLOCK2-THINK-SECRET", relevance: "bad" }] }) }],
				api: requestModel.api,
				provider: requestModel.provider,
				model: requestModel.id,
				usage: { input: 50, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 70, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: "stop",
				timestamp: Date.now(),
			} as unknown as AssistantMessage;
		};
		h.smol = OTHER;

		// Add turns including an interrupted-thinking custom message and multi-block assistant <think>.
		await h.prompt(turnText(1), [{ text: "first visible" }]);
		h.sm.appendCustomMessageEntry("interrupted-thinking", "INTERRUPTED-LIVE-SECRET", false);
		await h.prompt(turnText(2), [{ text: "visible-block-1" }, { text: "<think>BLOCK2-THINK-SECRET</think>\nvisible-block-2" }]);

		// 1. Refused autobio_fold tool returns safe model-facing error; operator /autobio status keeps full diagnostic.
		const foldRes = await h.callTool("autobio_fold", { force: true });
		expect(foldRes.isError).toBe(true);
		expect(foldRes.text).toContain("refused by the provider");
		expect(foldRes.text).not.toContain("reasoning_extraction");
		expect(foldRes.text).not.toContain("Terms of Service");

		const timelineRes = await h.callTool("autobio_timeline", {});
		expect(timelineRes.text).toContain("refused by the provider");
		expect(timelineRes.text).not.toContain("reasoning_extraction");
		expect(timelineRes.text).not.toContain("Terms of Service");

		await h.command("status");
		const statusCard = h.sentMessages.at(-1)?.content ?? "";
		expect(statusCard).toContain("reasoning_extraction");

		// 2. Live search, read, and scout (running on non-Claude @smol) enforce Claude's reader policy.
		refuseFold = false;
		const searchHidden = await h.callTool("autobio_search", { query: "INTERRUPTED-LIVE-SECRET" });
		expect(searchHidden.text).toContain("No matches");
		const searchBlock2 = await h.callTool("autobio_search", { query: "BLOCK2-THINK-SECRET" });
		expect(searchBlock2.text).toContain("No matches");
		const readAll = await h.callTool("autobio_read", { fromTurn: 1, toTurn: 5 });
		expect(readAll.text).toContain("visible-block-2");
		expect(readAll.text).not.toContain("INTERRUPTED-LIVE-SECRET");
		expect(readAll.text).not.toContain("BLOCK2-THINK-SECRET");
		const scoutRes = await h.callTool("autobio_scout", { query: "secrets" });
		expect(scoutRes.text).not.toContain("BLOCK2-THINK-SECRET");
		expect(scoutRes.text).toContain("No findings");
	});

	test("retains structured safe refusal on autobio_timeline for category-less refusals without reasoning_extraction keyword", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 6_000, tailTokens: 400 });
		const h = await host(ws, { model: SIGNED, kind: "main", hasUI: true });
		h.completeOverride = async requestModel =>
			({
				role: "assistant",
				content: [],
				api: requestModel.api,
				provider: requestModel.provider,
				model: requestModel.id,
				usage: { input: 100, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 100, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: "error",
				errorMessage: "Output blocked by upstream policy boundary alpha-9.",
				stopDetails: { type: "refusal" },
				timestamp: Date.now(),
			}) as unknown as AssistantMessage;
		await h.prompt(turnText(1), [{ text: "reply 1" }]);
		await h.prompt(turnText(2), [{ text: "reply 2" }]);
		const foldRes = await h.callTool("autobio_fold", { force: true });
		expect(foldRes.isError).toBe(true);
		expect(foldRes.text).toContain("refused by the provider");
		expect(foldRes.text).not.toContain("alpha-9");

		const timelineRes = await h.callTool("autobio_timeline", {});
		expect(timelineRes.text).toContain("refused by the provider");
		expect(timelineRes.text).not.toContain("alpha-9");

		await h.command("status");
		const statusCard = h.sentMessages.at(-1)?.content ?? "";
		expect(statusCard).toContain("alpha-9");
	});

	test("withholds persisted unfiltered autobio_read results after switching from non-Claude to Claude across live context, retrieval, and folds", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 6_000, tailTokens: 400 });
		const h = await host(ws, { model: PERSONA, kind: "main", hasUI: true });

		// Turn 1 under non-Claude PERSONA: interrupted-thinking exists and autobio_read copies it into a persisted toolResult.
		await h.prompt(turnText(1), [{ text: "initial work" }]);
		h.sm.appendCustomMessageEntry("interrupted-thinking", "SWITCH-MODEL-COT-SECRET", false);
		await h.prompt("read raw history", [
			{ tools: [{ name: "autobio_read", args: { fromTurn: 1, toTurn: 5 } }] },
			{ text: "read completed" },
		]);
		// Under PERSONA, the persisted toolResult actually captured the unfiltered interrupted-thinking text.
		expect(h.toolResults.at(-1)?.text).toContain("SWITCH-MODEL-COT-SECRET");

		// Switch active session model to Claude (`SIGNED`) and verify ZERO leakage across all three boundaries:
		h.model = SIGNED;
		await h.emit("model_select", { model: SIGNED, previousModel: PERSONA, source: "set" });

		// (a) Retained live toolResult in `compileContextView` (even before any fold runs!).
		await h.prompt("continue on claude", [{ text: "continued" }]);
		const liveMessages = h.wire.at(-1)?.messages ?? [];
		const readResults1 = liveMessages.filter(m => m.role === "toolResult" && m.toolName === "autobio_read");
		expect(readResults1).toHaveLength(1);
		expect(JSON.stringify(readResults1[0])).not.toContain("SWITCH-MODEL-COT-SECRET");
		expect(JSON.stringify(readResults1[0])).toContain("earlier unfiltered history retrieval omitted");
		// Through real host `convertToLlm` for Claude, the entire wire payload contains zero copies of the secret.
		const llmLive = JSON.stringify(convertToLlm(liveMessages as unknown as AgentMessage[], SIGNED));
		expect(llmLive).not.toContain("SWITCH-MODEL-COT-SECRET");

		// (b) Re-reading / searching persisted history under Claude cannot recover the copy from the old toolResult.
		const searchCopy = await h.callTool("autobio_search", { query: "SWITCH-MODEL-COT-SECRET" });
		expect(searchCopy.text).toContain("No matches");
		const readCopy = await h.callTool("autobio_read", { fromTurn: 1, toTurn: 10 });
		expect(readCopy.text).not.toContain("SWITCH-MODEL-COT-SECRET");
		expect(readCopy.text).toContain("earlier unfiltered history retrieval omitted");

		// (c) A fresh Claude `autobio_read` result IS marked `cotFiltered: true` and stays intact in live context.
		await h.prompt("fresh read on claude", [
			{ tools: [{ name: "autobio_read", args: { fromTurn: 1, toTurn: 1 } }] },
			{ text: "fresh read ok" },
		]);
		await h.prompt("follow up", [{ text: "ok" }]);
		const afterFreshMessages = h.wire.at(-1)?.messages ?? [];
		const readResults2 = afterFreshMessages.filter(m => m.role === "toolResult" && m.toolName === "autobio_read");
		expect(readResults2).toHaveLength(2);
		expect(JSON.stringify(readResults2[0])).toContain("earlier unfiltered history retrieval omitted");
		expect(JSON.stringify(readResults2[1])).toContain("initial work");
		expect(JSON.stringify(readResults2[1])).not.toContain("earlier unfiltered history retrieval omitted");
		const afterFreshLlm = JSON.stringify(convertToLlm(afterFreshMessages as unknown as AgentMessage[], SIGNED));
		expect(afterFreshLlm).not.toContain("SWITCH-MODEL-COT-SECRET");
		// (d) Folding under Claude withholds the old unfiltered retrieval toolResult from the fold prompt too.
		const capturedFoldInputs: string[] = [];
		h.completeOverride = async (requestModel, context) => {
			capturedFoldInputs.push(JSON.stringify(context));
			return {
				role: "assistant",
				content: [{ type: "text", text: "I folded the earlier turns cleanly." }],
				api: requestModel.api,
				provider: requestModel.provider,
				model: requestModel.id,
				usage: { input: 50, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 70, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: "stop",
				timestamp: Date.now(),
			} as unknown as AssistantMessage;
		};
		await h.prompt(turnText(5), [{ text: "more work" }]);
		await h.prompt(turnText(6), [{ text: "even more work" }]);
		const foldOut = await h.callTool("autobio_fold", { force: true, tailTokens: 0 });
		expect(foldOut.isError).toBeFalsy();
		expect(foldOut.text).toContain("Folded into");
		expect(capturedFoldInputs.length).toBeGreaterThan(0);
		for (const input of capturedFoldInputs) {
			expect(input).not.toContain("SWITCH-MODEL-COT-SECRET");
		}
	});

	test("surfaces fail-open state in widget, /autobio status, and autobio_timeline and clears it on clean compile", async () => {
		const ws = workspace({ ...FOLDING_CONFIG, budgetTokens: 6_000, tailTokens: 300 });
		const h = await host(ws, { model: PERSONA, kind: "main", hasUI: true });

		await h.prompt(turnText(1), [{ text: "reply 1" }]);
		await h.prompt(turnText(2), [{ text: "reply 2" }]);
		const foldOut = await h.callTool("autobio_fold", { force: true, tailTokens: 0 });
		expect(foldOut.isError).toBeFalsy();

		// Trigger a real fail-open by mutating the folded user message before the context handler sees it.
		const savedMessages = h.sm
			.getBranch()
			.filter(e => e.type === "message" && e.message)
			.map(e => structuredClone(e.message!));
		const broken = structuredClone(savedMessages);
		broken[0] = { ...(broken[0] as Record<string, unknown>), content: "upstream-rewrote-turn-1" };
		await h.emit("context", { messages: broken });

		expect(h.widgets.get("omp-autobio")?.[0]).toContain("[fail-open]");
		await h.command("status");
		const failStatus = h.sentMessages.at(-1)?.content ?? "";
		expect(failStatus).toContain("Fail-open:");
		expect(failStatus).toContain("L1-001");
		const timeline = await h.callTool("autobio_timeline", {});
		expect(timeline.text).toContain("fail-open:");

		// A subsequent clean compile clears lastFailOpenReason and removes [fail-open] from the widget and status.
		await h.emit("context", { messages: savedMessages });
		expect(h.widgets.get("omp-autobio")?.[0]).not.toContain("[fail-open]");
		await h.command("status");
		const okStatus = h.sentMessages.at(-1)?.content ?? "";
		expect(okStatus).not.toContain("Fail-open:");
	});
});

describe("v0.3.5: /autobio unlock-head lifecycle", () => {
	test("/autobio unlock-head folds only the locked Head, preserves existing segments, updates status/widget, and keeps raw lookup intact", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 20_000,
			autoThresholdRatio: 0.9,
			headConversationTokens: 600,
			tailTokens: 300,
			minSummaryTokens: 40,
			maxSummaryTokens: 200,
		});
		const h = await host(ws, { model: PERSONA, kind: "main", hasUI: true });

		// Turn 1 gets locked in Head (~450 tok <= 600); Turns 2–3 fold into L1-001 while Turn 4 stays in Tail.
		await h.prompt(`TURN1-LOCKED-NEEDLE ${"opening detail ".repeat(140)}`, [{ text: "reply 1" }]);
		await h.prompt(`TURN2-MID-NEEDLE ${turnText(2)}`, [{ text: "reply 2" }]);
		await h.prompt(`TURN3-MID-NEEDLE ${turnText(3)}`, [{ text: "reply 3" }]);
		await h.prompt("turn 4 tail", [{ text: "reply 4" }]);

		const initialFold = await h.callTool("autobio_fold", { force: true, tailTokens: 0 });
		expect(initialFold.isError).toBeFalsy();
		const stateBefore = h.runtime.snapshot(h.ctx()).state;
		expect(stateBefore.headEndEntryId).not.toBeNull();
		expect(stateBefore.segments.map(s => [s.id, s.startTurn, s.endTurn])).toEqual([["L1-001", 2, 3]]);
		const existingSeg = structuredClone(stateBefore.segments[0]!);

		// Reject unexpected arguments cleanly.
		await h.command("unlock-head --force");
		expect(h.notices.at(-1)?.message).toContain("usage: /autobio unlock-head");
		expect(h.runtime.snapshot(h.ctx()).state.headEndEntryId).toBe(stateBefore.headEndEntryId);

		// Unlock Head while headConversationTokens > 0 still configured -> folds Turn 1, preserves L1-001, and notes config.
		await h.command("unlock-head");
		const card = h.sentMessages.at(-1)?.content ?? "";
		expect(card).toContain("Folded into L1-002 (turns 1–1)");
		expect(card).toContain("1 existing segment(s) untouched");
		expect(card).toContain("headConversationTokens is still configured to 600");

		const stateAfter = h.runtime.snapshot(h.ctx()).state;
		expect(stateAfter.headEndEntryId).toBeNull();
		expect(stateAfter.segments).toHaveLength(2);
		expect(stateAfter.segments[0]!.id).toBe("L1-002");
		expect(stateAfter.segments[0]!.startTurn).toBe(1);
		expect(stateAfter.segments[0]!.endTurn).toBe(1);
		expect(stateAfter.segments[1]).toEqual(existingSeg);

		// Second unlock-head is a clean noop.
		await h.command("unlock-head");
		expect(h.sentMessages.at(-1)?.content).toContain("Fold noop: no opening turns are locked");

		// /autobio status shows no locked turns and widget shows 2 segs.
		await h.command("status");
		expect(h.sentMessages.at(-1)?.content).not.toContain("locked turn(s)");
		expect(h.widgets.get("omp-autobio")?.[0]).toContain("2 segs");

		// Next prompt emits [L1-002] BEFORE [L1-001] and replaces raw TURN1-LOCKED-NEEDLE.
		await h.prompt("turn 5 after unlock", [{ text: "reply 5" }]);
		const wire = JSON.stringify(h.wire.at(-1)?.messages ?? []);
		const iUnlocked = wire.indexOf("[Autobiographical Memory L1-002");
		const iExisting = wire.indexOf("[Autobiographical Memory L1-001");
		expect(iUnlocked).toBeGreaterThan(-1);
		expect(iExisting).toBeGreaterThan(iUnlocked);
		expect(wire).not.toContain("TURN1-LOCKED-NEEDLE");

		// Raw history lookup still finds Turn 1 verbatim under L1-002.
		const searched = await h.callTool("autobio_search", { query: "TURN1-LOCKED-NEEDLE" });
		expect(searched.text).toContain("L1-002");
		const read = await h.callTool("autobio_read", { segmentId: "L1-002" });
		expect(read.text).toContain("TURN1-LOCKED-NEEDLE");
	});

	test("/autobio unlock-head publishes an idle staged fold first and ignores a stale staged fold without falsely blocking", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 20_000,
			autoThresholdRatio: 0.9,
			headConversationTokens: 600,
			tailTokens: 300,
			minSummaryTokens: 40,
			maxSummaryTokens: 200,
		});
		const h = await host(ws, { model: PERSONA, kind: "main", hasUI: true });

		await h.prompt(`HEAD-STAGED-NEEDLE ${"opening detail ".repeat(140)}`, [{ text: "reply 1" }]);
		await h.prompt(turnText(2), [{ text: "reply 2" }]);
		await h.prompt(turnText(3), [{ text: "reply 3" }]);
		await h.prompt("tail 4", [{ text: "reply 4" }]);
		await h.callTool("autobio_fold", { force: true, tailTokens: 0 });
		expect(h.runtime.snapshot(h.ctx()).state.headEndEntryId).not.toBeNull();

		// Stage a new fold mid-turn (idle = false), then return to idle and run unlock-head:
		// the staged fold for Turn 4–5 must publish first rather than being dropped or blocking unlock-head.
		await h.prompt(turnText(5), [{ text: "reply 5" }]);
		await h.prompt("tail 6", [{ text: "reply 6" }]);
		h.idle = false;
		const staged = await h.callTool("autobio_fold", { force: true, tailTokens: 0 });
		expect(staged.isError).toBeFalsy();
		expect(h.runtime.fold.hasStaged).toBe(true);
		h.idle = true;

		await h.command("unlock-head");
		const state = h.runtime.snapshot(h.ctx()).state;
		expect(state.headEndEntryId).toBeNull();
		// Published L1-002 (turns 4-5) + newly prepended L1-003 (turn 1) + original L1-001 (turns 2-3).
		expect(state.segments.map(s => [s.id, s.startTurn, s.endTurn])).toEqual([
			["L1-003", 1, 1],
			["L1-001", 2, 3],
			["L1-002", 4, 5],
		]);

		// Genuinely stale staged immediate fold while idle: mutate state revision after staging so
		// `takeStagedIfValid` discards it, then verify `/autobio unlock-head` succeeds instead of falsely blocking.
		const wsStale = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 20_000,
			autoThresholdRatio: 0.9,
			headConversationTokens: 600,
			tailTokens: 300,
			minSummaryTokens: 40,
			maxSummaryTokens: 200,
		});
		const hs = await host(wsStale, { model: PERSONA, kind: "main", hasUI: true });
		await hs.prompt(`HEAD-STALE-NEEDLE ${"opening detail ".repeat(140)}`, [{ text: "reply 1" }]);
		await hs.prompt(turnText(2), [{ text: "reply 2" }]);
		await hs.prompt(turnText(3), [{ text: "reply 3" }]);
		await hs.prompt("tail 4", [{ text: "reply 4" }]);
		await hs.callTool("autobio_fold", { force: true, tailTokens: 0 });
		await hs.prompt(turnText(5), [{ text: "reply 5" }]);
		await hs.prompt("tail 6", [{ text: "reply 6" }]);
		hs.idle = false;
		await hs.callTool("autobio_fold", { force: true, tailTokens: 0 });
		expect(hs.runtime.fold.hasStaged).toBe(true);
		expect(hs.runtime.fold.stagedKind).toBe("immediate");
		// Advance live state revision underneath so the staged immediate fold is genuinely stale.
		const liveSt = hs.runtime.snapshot(hs.ctx()).state;
		hs.runtime.appendState({ ...liveSt, nextSeq: liveSt.nextSeq + 1, prefixGeneration: liveSt.prefixGeneration + 1 });
		hs.idle = true;

		await hs.command("unlock-head");
		const afterStale = hs.runtime.snapshot(hs.ctx()).state;
		expect(afterStale.headEndEntryId).toBeNull();
		expect(afterStale.segments.map(s => [s.startTurn, s.endTurn])).toEqual([
			[1, 1],
			[2, 3],
		]);
		expect(hs.sentMessages.at(-1)?.content).toContain("Folded into");
	});

	test("/autobio unlock-head uses live model CAS across mid-command model switch under createCommandContext snapshot", async () => {
		const ws = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 20_000,
			autoThresholdRatio: 0.9,
			headConversationTokens: 600,
			tailTokens: 300,
			minSummaryTokens: 40,
			maxSummaryTokens: 200,
		});
		const h = await host(ws, { model: PERSONA, kind: "main", hasUI: true });
		await h.prompt(`MODEL-SWITCH-HEAD ${"opening detail ".repeat(140)}`, [{ text: "reply 1" }]);
		await h.prompt(turnText(2), [{ text: "reply 2" }]);
		await h.prompt(turnText(3), [{ text: "reply 3" }]);
		await h.prompt("tail 4", [{ text: "reply 4" }]);
		await h.callTool("autobio_fold", { force: true, tailTokens: 0 });
		const lockedBefore = h.runtime.snapshot(h.ctx()).state.headEndEntryId;
		expect(lockedBefore).not.toBeNull();

		// Switch h.model mid-unlock while FakeHost.command() holds a snapshotted ctx.model (like omp 19.6.0).
		h.completeOverride = async requestModel => {
			h.model = OTHER;
			return {
				role: "assistant",
				content: [{ type: "text", text: "Summary authored by old model." }],
				api: requestModel.api,
				provider: requestModel.provider,
				model: requestModel.id,
				usage: { input: 50, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 70, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: "stop",
				timestamp: Date.now(),
			} as unknown as AssistantMessage;
		};
		await h.command("unlock-head");
		expect(h.sentMessages.at(-1)?.content).toContain("Fold stale: active model changed while folding");
		expect(h.runtime.snapshot(h.ctx()).state.headEndEntryId).toBe(lockedBefore);
	});

	test("/autobio unlock-head does not cancel background fold when no Head is locked, and superseded background callbacks cannot erase unlock errors", async () => {
		// 1. No locked Head + mid-turn background fold in flight -> unlock-head returns noop without cancelling background fold.
		const wsNoHead = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 20_000,
			autoThresholdRatio: 0.9,
			headConversationTokens: 0,
			tailTokens: 300,
			minSummaryTokens: 40,
			maxSummaryTokens: 200,
		});
		const hNoHead = await host(wsNoHead, { model: PERSONA, kind: "main", hasUI: true });
		await hNoHead.prompt(turnText(1), [{ text: "reply 1" }]);
		await hNoHead.prompt(turnText(2), [{ text: "reply 2" }]);
		await hNoHead.prompt("tail 3", [{ text: "reply 3" }]);
		const bgGate1 = Promise.withResolvers<void>();
		let bgAborted1 = false;
		const started1 = hNoHead.runtime.fold.startBackground(
			{
				sessionId: hNoHead.sm.getSessionId(),
				sessionGeneration: 1,
				getSessionGeneration: () => 1,
				getModel: () => hNoHead.model,
				getSnapshot: () => hNoHead.runtime.snapshot(hNoHead.ctx()),
				config: hNoHead.runtime.config,
				budgets: hNoHead.runtime.measure(hNoHead.ctx())!.budgets,
				isSecretsEnabled: () => false,
				getApiKeyResolver: () => "test-key",
				completeFn: async (requestModel, _ctx, opts) => {
					opts?.signal?.addEventListener("abort", () => {
						bgAborted1 = true;
						bgGate1.resolve();
					});
					await bgGate1.promise;
					return {
						role: "assistant",
						content: [{ type: "text", text: "Background fold survived." }],
						api: requestModel.api,
						provider: requestModel.provider,
						model: requestModel.id,
						usage: { input: 50, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 70, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
						stopReason: "stop",
						timestamp: Date.now(),
					} as unknown as AssistantMessage;
				},
			},
		);
		expect(started1).toBe(true);
		hNoHead.idle = false;
		await hNoHead.command("unlock-head");
		expect(hNoHead.sentMessages.at(-1)?.content).toContain("Fold noop: no opening turns are locked");
		expect(bgAborted1).toBe(false);
		expect(hNoHead.runtime.fold.inFlightKind).toBe("background");
		bgGate1.resolve();
		await hNoHead.runtime.fold.whenIdle();
		expect(hNoHead.runtime.fold.hasStaged).toBe(true);
		// Mid-turn unlock-head when no Head is locked also leaves the staged background fold intact.
		await hNoHead.command("unlock-head");
		expect(hNoHead.runtime.fold.hasStaged).toBe(true);

		// 2. Cancelled background fold settling AFTER a superseding unlock-head fails must not erase unlock's lastError.
		const wsErr = workspace({
			...FOLDING_CONFIG,
			budgetTokens: 20_000,
			autoThresholdRatio: 0.9,
			headConversationTokens: 600,
			tailTokens: 300,
			minSummaryTokens: 40,
			maxSummaryTokens: 200,
		});
		const hErr = await host(wsErr, { model: PERSONA, kind: "main", hasUI: true });
		await hErr.prompt(`ERR-HEAD-NEEDLE ${"opening detail ".repeat(140)}`, [{ text: "reply 1" }]);
		await hErr.prompt(turnText(2), [{ text: "reply 2" }]);
		await hErr.prompt(turnText(3), [{ text: "reply 3" }]);
		await hErr.prompt("tail 4", [{ text: "reply 4" }]);
		await hErr.callTool("autobio_fold", { force: true, tailTokens: 0 });
		expect(hErr.runtime.snapshot(hErr.ctx()).state.headEndEntryId).not.toBeNull();

		// Trigger a real background auto-fold that lingers after abort until released manually.
		const lateBgRelease = Promise.withResolvers<void>();
		let callCount = 0;
		hErr.completeOverride = async () => {
			callCount++;
			if (callCount === 1) {
				await lateBgRelease.promise;
				throw new Error("background cancelled late");
			}
			throw new Error("unlock-head provider outage");
		};
		// Force auto-fold by lowering autoThreshold via workspace config and adding a turn.
		writeFileSync(
			join(wsErr.cwd, ".omp", "autobio.json"),
			JSON.stringify({
				...FOLDING_CONFIG,
				budgetTokens: 20_000,
				softThresholdRatio: 0.05,
				autoThresholdRatio: 0.05,
				headConversationTokens: 600,
				tailTokens: 100,
				minSummaryTokens: 40,
				maxSummaryTokens: 200,
			}),
		);
		await hErr.runtime.rehydrate(hErr.ctx());
		await hErr.prompt(turnText(5), [{ text: "reply 5" }]);
		await hErr.prompt(turnText(6), [{ text: "reply 6" }]);
		expect(hErr.runtime.fold.inFlightKind).toBe("background");

		// Supersede with unlock-head, which fails with error and finishes while background promise is still pending.
		await hErr.command("unlock-head");
		expect(hErr.runtime.fold.inFlight).toBe(false);
		expect(hErr.runtime.lastError).toContain("unlock-head provider outage");

		// Now release the cancelled background promise -> its late callback MUST NOT wipe runtime.lastError!
		lateBgRelease.resolve();
		await new Promise(resolve => setTimeout(resolve, 20));
		expect(hErr.runtime.lastError).toContain("unlock-head provider outage");
	});
});

describe("v0.3.8: read-only identity event and synchronous query bus", () => {
	const EXPECTED_KEYS = [
		"active",
		"agentKind",
		"personaName",
		"profileName",
		"profilePath",
		"profileReadOnly",
		"sessionId",
		"version",
	];

	function queryIdentity(
		events: FakeHost["events"],
		sessionId?: string,
	): AutobioIdentitySnapshot | undefined {
		let received: AutobioIdentitySnapshot | undefined;
		const payload: GetIdentityEventPayload = {
			version: 1,
			...(sessionId !== undefined ? { sessionId } : {}),
			respond: identity => {
				received = identity;
			},
		};
		events.emit(GET_IDENTITY_EVENT, payload);
		return received;
	}

	test("emits canonical non-secret identity on startup, answers GET_IDENTITY_EVENT synchronously, tracks attach/detach/migrate/disable/enable/reset-state/switch/shutdown", async () => {
		expect(INDEX_IDENTITY_CHANGED_EVENT).toBe(IDENTITY_CHANGED_EVENT);
		expect(INDEX_GET_IDENTITY_EVENT).toBe(GET_IDENTITY_EVENT);

		const ws = workspace({ enabled: true, agentProfile: "vega-link" });
		const realProfileDir = join(ws.cwd, "real-profiles");
		mkdirSync(realProfileDir, { recursive: true });
		const realVegaPath = join(realProfileDir, "vega-real.md");
		writeFileSync(
			realVegaPath,
			"---\nname: vega-link\ndescription: vega persona\n---\nSECRET-PROFILE-BODY-MUST-NEVER-LEAK.\n",
		);
		const symlinkPath = join(ws.agentDir, "agents", "vega-link.md");
		symlinkSync(realVegaPath, symlinkPath);
		const otherPath = writeProfile(ws, "orion", "ORION-BODY-NEVER-LEAK.");

		const h = new FakeHost({ cwd: ws.cwd, env: ws.env, model: PERSONA, kind: "main" });
		const emitted: AutobioIdentitySnapshot[] = [];
		h.events.on(IDENTITY_CHANGED_EVENT, data => {
			emitted.push(data as AutobioIdentitySnapshot);
		});

		// Before session_start: GET_IDENTITY_EVENT stays silent (no unconfigured/stale reply).
		expect(queryIdentity(h.events)).toBeUndefined();

		// 1. session_start emits canonical realpathSync profilePath and non-secret metadata only.
		await h.start();
		expect(emitted).toHaveLength(1);
		const first = emitted[0]!;
		expect(Object.keys(first).sort()).toEqual(EXPECTED_KEYS);
		expect(first).toEqual({
			version: 1,
			sessionId: h.sm.getSessionId(),
			active: true,
			agentKind: "main",
			profileName: "vega-link",
			profilePath: realpathSync(realVegaPath),
			profileReadOnly: false,
			personaName: "vega-link",
		});
		expect(JSON.stringify(first)).not.toContain("SECRET-PROFILE-BODY-MUST-NEVER-LEAK");

		// 2. Synchronous GET_IDENTITY_EVENT query (for extensions loaded after omp-autobio).
		const queried = queryIdentity(h.events);
		expect(queried).toEqual(first);
		expect(queryIdentity(h.events, h.sm.getSessionId())).toEqual(first);
		expect(queryIdentity(h.events, "other-session-id")).toBeUndefined();

		// Mutating a returned snapshot must not corrupt subsequent responses.
		queried!.profileName = "mutated";
		expect(queryIdentity(h.events)!.profileName).toBe("vega-link");

		// Ordinary prompt turns with unchanged identity must not spam IDENTITY_CHANGED_EVENT.
		const countBeforePrompt = emitted.length;
		await h.prompt("hello", [{ text: "hi" }]);
		expect(emitted).toHaveLength(countBeforePrompt);

		// 3. /autobio attach switches profile and clears profileReadOnly.
		await h.command("attach orion");
		expect(emitted.at(-1)).toEqual({
			version: 1,
			sessionId: h.sm.getSessionId(),
			active: true,
			agentKind: "main",
			profileName: "orion",
			profilePath: realpathSync(otherPath),
			profileReadOnly: false,
			personaName: "orion",
		});
		expect(queryIdentity(h.events)).toEqual(emitted.at(-1));

		// 4. /autobio detach nulls profileName/profilePath/personaName.
		await h.command("detach");
		expect(emitted.at(-1)).toEqual({
			version: 1,
			sessionId: h.sm.getSessionId(),
			active: true,
			agentKind: "main",
			profileName: null,
			profilePath: null,
			profileReadOnly: false,
			personaName: null,
		});

		// 5. /autobio migrate binds a pending (not-yet-existing) profile path canonicalized via existing ancestor.
		await h.command("migrate nova");
		const afterMigrate = emitted.at(-1)!;
		expect(afterMigrate).toEqual({
			version: 1,
			sessionId: h.sm.getSessionId(),
			active: true,
			agentKind: "main",
			profileName: "nova",
			profilePath: join(realpathSync(join(ws.agentDir, "agents")), "nova.md"),
			profileReadOnly: false,
			personaName: "nova",
		});

		// 6. /autobio disable and /autobio enable toggle active.
		await h.command("disable");
		expect(emitted.at(-1)).toMatchObject({
			sessionId: h.sm.getSessionId(),
			active: false,
			profileName: "nova",
		});
		await h.command("enable");
		expect(emitted.at(-1)).toMatchObject({
			sessionId: h.sm.getSessionId(),
			active: true,
			profileName: "nova",
		});

		// 7. /autobio reset-state emits resolved identity.
		const beforeReset = emitted.length;
		await h.command("reset-state");
		expect(emitted).toHaveLength(beforeReset + 1);
		expect(emitted.at(-1)).toMatchObject({
			sessionId: h.sm.getSessionId(),
			active: true,
			profileName: "nova",
		});

		// 8. session_switch updates sessionId and resolves the new session's identity.
		// Before autobio handles session_switch (after the host already swapped SessionManager),
		// GET_IDENTITY_EVENT must stay silent so no caller gets the new sessionId paired with the old profile.
		await h.command("attach orion");
		const oldSessionId = h.sm.getSessionId();
		h.sm.startNew();
		const newSessionId = h.sm.getSessionId();
		expect(newSessionId).not.toBe(oldSessionId);
		expect(queryIdentity(h.events)).toBeUndefined();
		expect(queryIdentity(h.events, newSessionId)).toBeUndefined();
		expect(queryIdentity(h.events, oldSessionId)).toBeUndefined();
		// Even if agent_view_changed calls #bind during the switch gap, #configuredSessionId still guards the query.
		await h.emit("agent_view_changed", { agentId: undefined, sessionId: newSessionId });
		expect(queryIdentity(h.events)).toBeUndefined();
		expect(queryIdentity(h.events, newSessionId)).toBeUndefined();

		await h.emit("session_switch", { reason: "new" });
		expect(emitted.at(-1)).toEqual({
			version: 1,
			sessionId: newSessionId,
			active: true,
			agentKind: "main",
			profileName: "vega-link",
			profilePath: realpathSync(realVegaPath),
			profileReadOnly: false,
			personaName: "vega-link",
		});
		expect(queryIdentity(h.events, oldSessionId)).toBeUndefined();
		expect(queryIdentity(h.events, newSessionId)).toEqual(emitted.at(-1));
		expect(queryIdentity(h.events)).toEqual(emitted.at(-1));

		// 9. session_shutdown emits active: false and unsubscribes GET_IDENTITY_EVENT.
		await h.emit("session_shutdown", {});
		expect(emitted.at(-1)).toEqual({
			version: 1,
			sessionId: newSessionId,
			active: false,
			agentKind: "main",
			profileName: "vega-link",
			profilePath: realpathSync(realVegaPath),
			profileReadOnly: false,
			personaName: "vega-link",
		});
		expect(queryIdentity(h.events)).toBeUndefined();
		expect(queryIdentity(h.events, newSessionId)).toBeUndefined();
	});

	test("reports profileReadOnly: true, custom personaName, and agentKind: \"sub\" accurately", async () => {
		const ws = workspace({
			enabled: true,
			enableInSubagents: true,
			agentProfile: "vega",
			profileReadOnly: true,
			personaName: "fork-worker",
		});
		const vegaPath = writeProfile(ws, "vega", "PARENT-PROFILE-SECRET.");

		const sub = new FakeHost({ cwd: ws.cwd, env: ws.env, model: PERSONA, kind: "sub" });
		const emitted: AutobioIdentitySnapshot[] = [];
		sub.events.on(IDENTITY_CHANGED_EVENT, data => {
			emitted.push(data as AutobioIdentitySnapshot);
		});
		await sub.start();

		expect(emitted).toHaveLength(1);
		expect(emitted[0]).toEqual({
			version: 1,
			sessionId: sub.sm.getSessionId(),
			active: true,
			agentKind: "sub",
			profileName: "vega",
			profilePath: realpathSync(vegaPath),
			profileReadOnly: true,
			personaName: "fork-worker",
		});
		expect(queryIdentity(sub.events)).toEqual(emitted[0]);

		// Attaching a profile clears profileReadOnly to false and emits the updated snapshot.
		const childPath = writeProfile(ws, "child", "CHILD-PROFILE.");
		await sub.command("attach child");
		expect(emitted.at(-1)).toEqual({
			version: 1,
			sessionId: sub.sm.getSessionId(),
			active: true,
			agentKind: "sub",
			profileName: "child",
			profilePath: realpathSync(childPath),
			profileReadOnly: false,
			personaName: "fork-worker",
		});

		// Subagent with enableInSubagents: false reports active: false and agentKind: "sub".
		const wsOff = workspace({ enabled: true, enableInSubagents: false, agentProfile: "vega" });
		writeProfile(wsOff, "vega", "PARENT-PROFILE.");
		const subOff = new FakeHost({ cwd: wsOff.cwd, env: wsOff.env, model: PERSONA, kind: "sub" });
		const offEmitted: AutobioIdentitySnapshot[] = [];
		subOff.events.on(IDENTITY_CHANGED_EVENT, data => {
			offEmitted.push(data as AutobioIdentitySnapshot);
		});
		await subOff.start();
		expect(offEmitted).toHaveLength(1);
		expect(offEmitted[0]).toMatchObject({
			active: false,
			agentKind: "sub",
			profileName: "vega",
			profileReadOnly: false,
		});
	});
});
