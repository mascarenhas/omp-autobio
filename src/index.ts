// omp-autobio extension entrypoint: one AutobioRuntime per bound session (the host rebinds the
// factory into every subagent session, and each gets its own).
//
// Single source of truth is the session branch: fold state and session config live in custom
// entries, and every hook re-reads them through a leaf-keyed snapshot cache. Folds are computed off
// the request path and published between prompts, so no request in flight sees its prefix change
// and a running tool loop keeps the view it started with. The one exception: a loop whose reasoning
// is not bound to its prefix (plain chat-completions) takes a finished fold mid loop when the next
// request would otherwise cross the hard threshold.

import type { AgentMessage } from "@oh-my-pi/pi-agent-core";
import type { Model } from "@oh-my-pi/pi-ai";
import { type ExtensionAPI, type ExtensionContext, type Settings, VERSION } from "@oh-my-pi/pi-coding-agent";
import { shouldInlineToolDescriptors } from "@oh-my-pi/pi-coding-agent/config/inline-tool-descriptors-mode";
import { lookup } from "@oh-my-pi/pi-coding-agent/config/registry";
import { findScopedSettings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { toolSchemaFragments } from "@oh-my-pi/pi-coding-agent/session/context-usage";
import { compileContextView } from "./align.ts";
import { ArchiveCache, buildRetrievalSnapshot, type RetrievalRangeHint, type RetrievalSnapshotResult } from "./archive.ts";
import {
	buildActiveBranchSnapshot,
	type CompiledContextMeasurement,
	computeNonFoldableTokens,
	countArchivedTurns,
	countTokensExact,
	type FixedOverheadBreakdown,
	findOpenLoopAssistantIndices,
	type HeadAnchorStatus,
	isRecord,
	measureCompiledContext,
	partitionBranchForFold,
	type SnapshotBuildOptions,
} from "./branch.ts";
import { formatWidgetLine, registerAutobioCommands } from "./commands.ts";
import {
	checkTransportSupport,
	computeEffectiveBudgets,
	formatModelKey,
	type ResolvedAutobioConfigDetail,
	resolveAutobioConfig,
	shouldFoldUnfoldedRaw,
} from "./config.ts";
import {
	ARCHIVE_ANCHOR_ENTRY_TYPE,
	AUTOBIO_NUDGE_CUSTOM_TYPE,
	AUTOBIO_PIN_CUSTOM_TYPE,
	AUTOBIO_RESUME_CUSTOM_TYPE,
	CONFIG_ENTRY_TYPE,
	EXTENSION_NAME,
	GET_IDENTITY_EVENT,
	IDENTITY_CHANGED_EVENT,
	STATE_ENTRY_TYPE,
	SUMMARIZE_RANGE_EVENT,
	SUPPORTED_HOST,
} from "./env.ts";
import { type CompleteFn, type FoldContextDeps, SingleFlightFoldController } from "./fold.ts";
import { runRangeSummary } from "./merge.ts";
import {
	canonicalizeProfilePath,
	loadAgentProfile,
	renderAutobioHeadBlock,
	resolveAgentDir,
	resolveAgentProfileRef,
} from "./profile.ts";
import {
	applySessionSuppression,
	isSecretsObfuscationEnabled,
	type SettingsSuppressionHandle,
	scrubProviderPayload,
} from "./suppression.ts";
import { registerAutobioTools, syncOwnedTools } from "./tools.ts";
import type {
	ActiveBranchSnapshot,
	AgentProfileRef,
	AutobioIdentitySnapshot,
	AutobioProfileConfig,
	AutobioSessionConfigEntry,
	AutobioStateV1,
	ContextTokenSource,
	EffectiveBudgets,
	FoldResult,
	GetIdentityEventPayload,
	LoadedAgentProfile,
	PartitionPlan,
	RuntimeStatusSnapshot,
	SummarizeRangeEventPayload,
	SummarizeRangeOptions,
	SummarizeRangeResult,
	SuppressionTelemetry,
	TransportSupport,
} from "./types.ts";

export {
	ARCHIVE_ANCHOR_ENTRY_TYPE,
	AUTOBIO_PIN_CUSTOM_TYPE,
	GET_IDENTITY_EVENT,
	IDENTITY_CHANGED_EVENT,
	SUMMARIZE_RANGE_EVENT,
	runRangeSummary,
};
export type {
	AutobioIdentitySnapshot,
	GetIdentityEventPayload,
	SummarizeRangeEventPayload,
	SummarizeRangeOptions,
	SummarizeRangeResult,
};
/** Seams for tests; production uses the host's scoped settings, `process.env` and pi-ai. */
export interface AutobioDeps {
	/** Side-inference completion for folds and scouts (default: pi-ai `completeSimple`). */
	complete?: CompleteFn;
	/** The session's live host settings (default: the handler-scoped instance). */
	settings?: () => Settings | undefined;
	env?: Record<string, string | undefined>;
	now?: () => number;
	/** Process-local registry coordinating Main's UI widget across focused subagents (default: shared per-process). */
	registry?: AutobioRuntimeRegistry;
}

export interface FoldRequestOptions {
	/** Fold even below the soft threshold. */
	force?: boolean;
	/** Note-to-future-self: recorded on the committed state, never sent to the folding model. */
	note?: string;
	/**
	 * Verbatim Tail size for this fold only (clamped to the configured Tail; 0 keeps just the
	 * newest turn). Asking for it is fold intent, so it also folds below the soft threshold.
	 */
	tailTokens?: number;
	signal?: AbortSignal;
}

export interface FoldRequestOutcome {
	result: FoldResult;
	/** True when a `folded` result waits for the end of the running turn before it takes effect. */
	deferred: boolean;
}

export interface Measurement {
	snapshot: ActiveBranchSnapshot;
	budgets: EffectiveBudgets;
	plan: PartitionPlan;
	fixedOverhead: FixedOverheadBreakdown;
	/** Authoritative compiled context tokens for the next request (provider-anchored when valid, else tokenizer). */
	compiledTokens: number;
	/** Local tokenizer-only sum of fixed overhead + compiled messages (after pre-change reasoning scrub). */
	localCompiledTokens: number;
	tokenSource: ContextTokenSource;
	contextMeasurement: CompiledContextMeasurement;
}

/** Pause after a failed automatic fold before the next automatic attempt. */
const AUTO_FOLD_RETRY_MS = 60_000;
/** How long `session_shutdown` waits for a fold in flight (the host caps the handler at 2 s). */
const SHUTDOWN_FOLD_WAIT_MS = 1_500;
/** How long a print or JSON run's `session_stop` waits for the fold it started (the host caps handlers at 30 s). */
const HEADLESS_FOLD_WAIT_MS = 25_000;
/** Flat schema allowance for a tool whose parameter schema cannot be serialized. */
const OPAQUE_TOOL_SCHEMA_TOKENS = 150;
/**
 * APIs whose replayed reasoning is plain text the provider expects back unchanged. Everywhere else
 * (signed or encrypted reasoning, native replay payloads) a tool loop is tied to the prefix it began under.
 */
const UNBOUND_REASONING_APIS: Record<string, true> = { "openai-completions": true };
const HEAD_BLOCK_PREFIX = "# Autobiographical Context (omp-autobio)";

function isAutobioHeadBlock(block: string): boolean {
	return block.startsWith(HEAD_BLOCK_PREFIX);
}

/**
 * Reads the live active model across both event and command contexts. `ExtensionRunner.createCommandContext`
 * spreads `createContext()`, turning the `ctx.model` getter into a snapshot at command entry, whereas
 * `ctx.models.current()` stays bound to the live session model getter across awaits.
 */
function liveModel(ctx: ExtensionContext): Model | undefined {
	return typeof ctx.models?.current === "function" ? ctx.models.current() : ctx.model;
}

/**
 * Inserts or replaces the Autobio Head block in-place so forked sessions inheriting a parent's
 * `systemPrompt` verbatim keep exact block order and byte-identical KV cache prefixes without
 * duplicating the Head block.
 */
function mergeHeadIntoSystemPrompt(
	systemPrompt: readonly string[],
	headBlock: string,
): { systemPrompt: string[]; changed: boolean } {
	const idx = systemPrompt.findIndex(isAutobioHeadBlock);
	if (idx < 0) return { systemPrompt: [...systemPrompt, headBlock], changed: true };
	let changed = systemPrompt[idx] !== headBlock;
	const next: string[] = [];
	for (let i = 0; i < systemPrompt.length; i++) {
		const part = systemPrompt[i]!;
		if (i === idx) next.push(headBlock);
		else if (isAutobioHeadBlock(part)) changed = true;
		else next.push(part);
	}
	return { systemPrompt: next, changed };
}

function collectToolCallNames(messages: readonly AgentMessage[], declaredToolNames?: ReadonlySet<string>): ReadonlySet<string> | undefined {
	const names = new Set<string>(declaredToolNames);
	for (const message of messages) {
		if (message.role !== "assistant" || !Array.isArray(message.content)) continue;
		for (const block of message.content) {
			if (isRecord(block) && block.type === "toolCall" && typeof block.name === "string" && block.name.trim().length > 0) {
				names.add(block.name);
			}
		}
	}
	return names.size > 0 ? names : undefined;
}

/** True when every surviving assistant in the currently open wire tool loop uses an unbound reasoning API. */
function openLoopSurvivesPrefixChange(
	messages: readonly AgentMessage[],
	model: Model | undefined,
	declaredToolNames?: ReadonlySet<string>,
): boolean {
	if (!model || model.thinking?.prefixBinding === true || !Object.hasOwn(UNBOUND_REASONING_APIS, model.api)) return false;
	try {
		// Fail closed if a tool called in the open loop is legal on the wire (e.g. dotted MCP/custom tool name):
		// pass declared tools unioned with called names so transformMessages never drops an active signed tool call.
		const conservativeNames = collectToolCallNames(messages, declaredToolNames);
		const openAssistants = findOpenLoopAssistantIndices(messages, { model, declaredToolNames: conservativeNames });
		for (const index of openAssistants) {
			const message = messages[index];
			if (!message || message.role !== "assistant" || !Object.hasOwn(UNBOUND_REASONING_APIS, message.api)) return false;
		}
		return true;
	} catch {
		return false;
	}
}


interface InFlightRequest {
	sessionId: string;
	generation: number;
	prefixGeneration: number;
	nextSeq: number;
	segmentIds: string;
	failedOpen: boolean;
	fixedOverhead: FixedOverheadBreakdown;
	/** Branch index of the leaf before the in-flight request started (excludes unvalidated replies). */
	leafIndexBeforeRequest: number;
	/** Provider HTTP attempts observed via `before_provider_request` within this turn (>1 => multi-attempt spend). */
	providerAttempts: number;
}
/**
 * Process-local map of active `AutobioRuntime` instances keyed by `sessionId`, plus UI-owning
 * viewers currently focused on a subagent transcript via `agent_view_changed`.
 */
export class AutobioRuntimeRegistry {
	readonly #runtimes = new Map<string, AutobioRuntime>();
	readonly #viewers = new Map<string, Set<AutobioRuntime>>();

	get(sessionId: string): AutobioRuntime | undefined {
		return this.#runtimes.get(sessionId);
	}

	register(sessionId: string, runtime: AutobioRuntime): void {
		this.#runtimes.set(sessionId, runtime);
	}

	unregister(sessionId: string, runtime: AutobioRuntime): void {
		if (this.#runtimes.get(sessionId) !== runtime) return;
		this.#runtimes.delete(sessionId);
		this.notifyViewers(sessionId, runtime);
	}

	watch(sessionId: string, viewer: AutobioRuntime): void {
		let set = this.#viewers.get(sessionId);
		if (!set) {
			set = new Set();
			this.#viewers.set(sessionId, set);
		}
		set.add(viewer);
	}

	unwatch(sessionId: string, viewer: AutobioRuntime): void {
		const set = this.#viewers.get(sessionId);
		if (!set) return;
		set.delete(viewer);
		if (set.size === 0) this.#viewers.delete(sessionId);
	}

	notifyViewers(sessionId: string, exclude?: AutobioRuntime): void {
		const set = this.#viewers.get(sessionId);
		if (!set || set.size === 0) return;
		for (const viewer of [...set]) {
			if (viewer !== exclude) viewer.renderViewedWidget();
		}
	}
}

const PROCESS_RUNTIME_REGISTRY = new AutobioRuntimeRegistry();

function sameIdentitySnapshot(a: AutobioIdentitySnapshot | undefined, b: AutobioIdentitySnapshot): boolean {
	return (
		a !== undefined &&
		a.sessionId === b.sessionId &&
		a.active === b.active &&
		a.agentKind === b.agentKind &&
		a.profileName === b.profileName &&
		a.profilePath === b.profilePath &&
		a.profileReadOnly === b.profileReadOnly &&
		a.personaName === b.personaName
	);
}

let warnedVersion = false;

export class AutobioRuntime {
	readonly pi: ExtensionAPI;
	readonly deps: AutobioDeps;
	readonly fold = new SingleFlightFoldController();
	readonly telemetry: SuppressionTelemetry = { settingsOverridden: [], suppressedCompactions: 0, scrubbedProviderPayloads: 0 };
	resolved: ResolvedAutobioConfigDetail;
	profileRef: AgentProfileRef | null = null;
	transport: TransportSupport = { supported: false, reason: "no active model" };
	active = false;
	inactiveReason: string | undefined = "session not started";
	unfitReason: string | undefined;
	lastError: string | undefined;
	lastErrorForModel: string | undefined;
	lastFailOpenReason: string | undefined;
	#ctx: ExtensionContext | undefined;
	/** The session's settings as last seen inside a handler scope; detached fold work reads it later. */
	#settings: Settings | undefined;
	#model: Model | undefined;
	#configured = false;
	#configuredSessionId: string | undefined;
	#generation = 0;
	#sessionEntry: AutobioSessionConfigEntry | undefined;
	#suppression: SettingsSuppressionHandle | undefined;
	#toolsSynced: boolean | undefined;
	/** A turn with tool results has ended and the agent loop has not: the next request continues it. */
	#loopOpen = false;
	/** Agent loops started in this session; a loop-end notification is acted on only for the loop that last ended a turn. */
	#runId = 0;
	#turnRunId = 0;
	/** Exact `turn_end.message.stopReason` observed for the current run (never inferred from older branch replies). */
	#lastTurnEnd: { runId: number; stopReason: string | undefined } | undefined;
	/** Run ID for which a persistent hard-threshold aside nudge was already delivered (at most once per run). */
	#hardNudgeRunId = -1;
	/** Head block of the last prepared prompt; a batch dequeued mid tool loop keeps it. */
	#appliedHead: string | undefined;
	/** True from `before_agent_start` until the final `turn_end` (`toolResults.length === 0`) or `agent_end`. */
	#runLockedToAppliedHead = false;
	/** One-shot `/autobio migrate --overwrite` authorization to replace one unparseable file at one exact hash. */
	#overwriteGrant: { sessionId: string; path: string; contentHash: string } | undefined;
	#fixedOverheadCache:
		| { model: Model | undefined; systemKey: string; toolsWireKey: string; pruneDescriptions: boolean; value: FixedOverheadBreakdown }
		| undefined;
	/** Exact top-level wire tool schema tokens measured from the latest `before_provider_request` payload. */
	#wireToolCache:
		| { model: Model | undefined; activeToolsKey: string; pruneDescriptions: boolean; tokens: number }
		| undefined;
	/** Snapshot of the compiled view & final fixed overhead prepared in `context` for the in-flight request. */
	#inFlightRequest: InFlightRequest | undefined;
	#lastSettledAssistantId: string | undefined;
	readonly #anchorFixedOverhead = new Map<string, FixedOverheadBreakdown>();
	#autoRetryNotBefore = 0;
	/** Monotonic fold-operation sequence; superseded background callbacks check ownership instead of `fold.inFlight`. */
	#foldOpSeq = 0;
	/** Revision key (and unfit reason, if any) of a background auto-fold that already settled as unfit or non-deferred noop. */
	#autoExhausted: { key: string; unfitReason?: string } | undefined;
	#snapshotCache:
		| { sessionId: string; leafId: string | null; model: Model | undefined; bodyRevision: number | undefined; retainedBudget: number | undefined; snapshot: ActiveBranchSnapshot }
		| undefined;
	readonly #archiveCache = new ArchiveCache();
	#unsubscribeEvents: (() => void) | undefined;
	readonly #activeRangeSummaries = new Set<AbortController>();
	readonly #denseSingleSegments = new Set<string>();
	readonly #warned = new Set<string>();
	readonly #registry: AutobioRuntimeRegistry;
	#registeredSessionId: string | undefined;
	#viewedAgent: { agentId: string; sessionId: string } | undefined;
	#lastEmittedIdentity: AutobioIdentitySnapshot | undefined;

	constructor(pi: ExtensionAPI, deps: AutobioDeps = {}) {
		this.pi = pi;
		this.deps = deps;
		this.#registry = deps.registry ?? PROCESS_RUNTIME_REGISTRY;
		this.resolved = resolveAutobioConfig({ cwd: process.cwd(), env: deps.env });
	}

	get config(): AutobioProfileConfig {
		return this.resolved.config;
	}

	/**
	 * Binds the runtime to the calling handler's context and follows a model switch (19.4.1 has no
	 * model-change event). Returns why autobiographical context is inactive, or undefined when active.
	 */
	enter(ctx: ExtensionContext): string | undefined {
		this.#bind(ctx);
		if (!this.#configured || liveModel(ctx) !== this.#model) {
			this.#reconfigure(ctx);
			this.#emitIdentityChanged(ctx);
		}
		this.#enforceSecretsPolicy();
		return this.active ? undefined : (this.inactiveReason ?? "inactive");
	}

	/** Read-only, non-secret snapshot of this session's effective autobiographical identity. */
	identitySnapshot(ctx: ExtensionContext): AutobioIdentitySnapshot {
		return {
			version: 1,
			sessionId: ctx.sessionManager.getSessionId(),
			active: this.active,
			agentKind: ctx.agent.kind === "main" ? "main" : "sub",
			profileName: this.profileRef?.name ?? null,
			profilePath: this.profileRef ? canonicalizeProfilePath(this.profileRef.path) : null,
			profileReadOnly: this.config.profileReadOnly,
			personaName: this.config.personaName ?? this.profileRef?.name ?? null,
		};
	}

	#emitIdentityChanged(ctx: ExtensionContext, options?: { force?: boolean }): void {
		const snapshot = this.identitySnapshot(ctx);
		if (!options?.force && sameIdentitySnapshot(this.#lastEmittedIdentity, snapshot)) return;
		this.#lastEmittedIdentity = snapshot;
		this.pi.events?.emit(IDENTITY_CHANGED_EVENT, { ...snapshot });
	}

	/** Side inference running or waiting to activate must not outlive the host's secret policy turning on. */
	#enforceSecretsPolicy(): void {
		if (!this.secretsEnabled()) return;
		if (this.fold.inFlight || this.fold.hasStaged) this.fold.invalidate();
		this.#abortRangeSummaries();
	}

	/** Records the operator's `/autobio migrate --overwrite` for the unparseable file at `path` while it has `contentHash`. */
	authorizeMalformedOverwrite(ctx: ExtensionContext, path: string, contentHash: string): void {
		this.#overwriteGrant = { sessionId: ctx.sessionManager.getSessionId(), path, contentHash };
	}

	/** The hash the operator authorized replacing, while the grant still names this session and its bound path. */
	malformedOverwriteHash(ctx: ExtensionContext): string | undefined {
		const grant = this.#overwriteGrant;
		if (!grant || grant.sessionId !== ctx.sessionManager.getSessionId() || grant.path !== this.profileRef?.path) return undefined;
		return grant.contentHash;
	}

	clearMalformedOverwrite(): void {
		this.#overwriteGrant = undefined;
	}

	#bind(ctx: ExtensionContext): void {
		this.#ctx = ctx;
		this.#settings = this.deps.settings?.() ?? findScopedSettings() ?? this.#settings;
		this.#syncRegistration(ctx);
	}

	#syncRegistration(ctx: ExtensionContext): void {
		const sessionId = ctx.sessionManager.getSessionId();
		if (this.#registeredSessionId === sessionId) return;
		if (this.#registeredSessionId !== undefined) this.#registry.unregister(this.#registeredSessionId, this);
		this.#registeredSessionId = sessionId;
		this.#registry.register(sessionId, this);
	}

	#unregisterRuntime(): void {
		if (this.#registeredSessionId === undefined) return;
		const id = this.#registeredSessionId;
		this.#registeredSessionId = undefined;
		this.#registry.unregister(id, this);
	}

	#setViewedAgent(agentId: string, sessionId: string): void {
		if (this.#viewedAgent && this.#viewedAgent.sessionId !== sessionId) {
			this.#registry.unwatch(this.#viewedAgent.sessionId, this);
		}
		this.#viewedAgent = { agentId, sessionId };
		this.#registry.watch(sessionId, this);
	}

	#clearViewedAgent(): void {
		if (!this.#viewedAgent) return;
		const prev = this.#viewedAgent.sessionId;
		this.#viewedAgent = undefined;
		this.#registry.unwatch(prev, this);
	}

	/** Re-reads config, profile binding and state from the branch after any session-identity change. */
	async rehydrate(ctx: ExtensionContext): Promise<void> {
		this.#bind(ctx);
		this.#loopOpen = false;
		this.#runLockedToAppliedHead = false;
		this.#reconfigure(ctx);
		const generation = this.#generation;
		// A new session may start from the host's default tool set: diff against it again.
		this.#toolsSynced = undefined;
		await this.syncTools();
		if (generation !== this.#generation) return;
		this.refreshWidget(ctx);
		this.#emitIdentityChanged(ctx, { force: true });
	}

	/** Appends a session-local config entry (merged over the current one) and applies it. */
	async updateSessionConfig(ctx: ExtensionContext, patch: Partial<AutobioSessionConfigEntry>): Promise<void> {
		// Same-session active→active config changes during a running loop (e.g. `/autobio attach` or `/autobio detach`
		// between tool steps) do not change the host's committed wire system prompt until the next prompt; preserve the
		// applied-Head lock and in-session anchor baselines until the open loop closes.
		const preserveRun =
			this.active && !ctx.isIdle() && this.#runLockedToAppliedHead && this.#appliedHead !== undefined
				? {
						loopOpen: this.#loopOpen,
						appliedHead: this.#appliedHead,
						anchorFixedOverhead: new Map(this.#anchorFixedOverhead),
					}
				: undefined;
		const mergedOverrides = patch.overrides
			? { ...this.#sessionEntry?.overrides, ...patch.overrides }
			: this.#sessionEntry?.overrides;
		const entry: AutobioSessionConfigEntry = {
			...this.#sessionEntry,
			...patch,
			...(mergedOverrides !== undefined ? { overrides: mergedOverrides } : {}),
			version: 1,
		};
		this.pi.appendEntry(CONFIG_ENTRY_TYPE, entry);
		await this.rehydrate(ctx);
		if (preserveRun && this.active) {
			this.#loopOpen = preserveRun.loopOpen;
			this.#appliedHead = preserveRun.appliedHead;
			this.#runLockedToAppliedHead = true;
			for (const [id, overhead] of preserveRun.anchorFixedOverhead) this.#anchorFixedOverhead.set(id, overhead);
			this.refreshWidget(ctx);
		}
	}

	#abortRangeSummaries(): void {
		for (const ac of this.#activeRangeSummaries) ac.abort();
		this.#activeRangeSummaries.clear();
	}

	/** Carries the session's enablement and profile binding across `/clear`, which fences older entries. */
	async onSessionClear(ctx: ExtensionContext): Promise<void> {
		this.#clearViewedAgent();
		this.#abortRangeSummaries();
		const carried = this.#sessionEntry;
		this.#snapshotCache = undefined;
		if (carried && !this.snapshot(ctx).sessionConfigEntry) this.pi.appendEntry(CONFIG_ENTRY_TYPE, carried);
		await this.rehydrate(ctx);
	}

	#reconfigure(ctx: ExtensionContext): void {
		this.#generation++;
		this.fold.invalidate();
		this.#abortRangeSummaries();
		this.#snapshotCache = undefined;
		this.#fixedOverheadCache = undefined;
		this.#wireToolCache = undefined;
		this.#anchorFixedOverhead.clear();
		this.#appliedHead = undefined;
		this.#runLockedToAppliedHead = false;
		this.#lastTurnEnd = undefined;
		this.#hardNudgeRunId = -1;
		// response finishing after the change is fenced instead of anchoring the new view.
		if (this.#inFlightRequest && this.#inFlightRequest.sessionId !== ctx.sessionManager.getSessionId()) {
			this.#inFlightRequest = undefined;
			this.#lastSettledAssistantId = undefined;
		}
		// Rebinding, detaching, clearing, disabling and switching all pass through here.
		this.#overwriteGrant = undefined;
		this.#autoRetryNotBefore = 0;
		this.#autoExhausted = undefined;
		this.#denseSingleSegments.clear();
		this.unfitReason = undefined;
		this.lastError = undefined;
		this.lastErrorForModel = undefined;
		this.lastFailOpenReason = undefined;
		const activeModel = liveModel(ctx);
		this.#configured = true;
		this.#model = activeModel;

		const snapshot = this.snapshot(ctx);
		this.#sessionEntry = snapshot.sessionConfigEntry;
		this.resolved = resolveAutobioConfig({
			cwd: ctx.cwd,
			modelId: activeModel ? formatModelKey(activeModel) : undefined,
			sessionEntry: snapshot.sessionConfigEntry,
			env: this.deps.env,
		});
		for (const warning of this.resolved.warnings) this.#warnOnce(ctx, warning);
		const config = this.resolved.config;

		// A session binding (possibly to a file `/autobio migrate` has yet to create) wins over a configured spec.
		this.profileRef = snapshot.sessionConfigEntry?.agentProfile ?? null;
		if (!this.profileRef && config.agentProfile) {
			this.profileRef = resolveAgentProfileRef(config.agentProfile, ctx.cwd, resolveAgentDir(this.deps.env)) ?? null;
			if (!this.profileRef) this.#warnOnce(ctx, `agent profile "${config.agentProfile}" not found; continuing without a core identity profile`);
		}

		this.transport = checkTransportSupport(activeModel);
		if (!config.enabled) this.inactiveReason = "disabled (enable it with /autobio enable, /autobio start, or configuration)";
		else if (ctx.agent.kind !== "main" && !config.enableInSubagents) this.inactiveReason = "subagent session (enableInSubagents is off)";
		else if (!this.transport.supported) this.inactiveReason = this.transport.reason ?? "unsupported transport";
		else this.inactiveReason = undefined;
		this.active = this.inactiveReason === undefined;
		this.#configuredSessionId = ctx.sessionManager.getSessionId();

		if (this.active) {
			this.#suppression ??= applySessionSuppression(this.#settings);
			this.#suppression.enforce();
			this.telemetry.settingsOverridden = [...this.#suppression.applied];
			if (this.secretsEnabled()) {
				this.#warnOnce(
					ctx,
					'host secret obfuscation is active (secrets.enabled is not "off"): folding and scouts are paused (side inference cannot honor it), while native compaction stays suppressed',
				);
			}
		} else {
			this.#suppression?.restore();
			this.#suppression = undefined;
			this.telemetry.settingsOverridden = [];
		}
	}

	/** Admits or withdraws the owned tools when activation changed; unrelated tools are never touched. */
	async syncTools(): Promise<void> {
		if (this.#toolsSynced === this.active) return;
		this.#toolsSynced = this.active;
		await syncOwnedTools(this.pi, this.active);
	}

	#warnOnce(ctx: ExtensionContext, message: string): void {
		if (this.#warned.has(message)) return;
		this.#warned.add(message);
		const line = `${EXTENSION_NAME}: ${message}`;
		if (ctx.hasUI) ctx.ui.notify(line, "warning");
		else process.stderr.write(`${line}\n`);
	}

	secretsEnabled(): boolean {
		return isSecretsObfuscationEnabled(this.#settings);
	}

	/** Fenced view of the live branch with the newest valid fold state; cached per branch leaf, model, and host body revision. */
	snapshot(ctx: ExtensionContext): ActiveBranchSnapshot {
		const manager = ctx.sessionManager;
		const sessionId = manager.getSessionId();
		const leafId = manager.getLeafId();
		const model = liveModel(ctx);
		const sm = manager as unknown as {
			/** Bumped whenever the host rewrites persisted entries in place; appends move the leaf instead. */
			bodyRevision?: number;
			getModelBranchView?: () => SnapshotBuildOptions["modelBranch"];
			buildSessionContext?: SnapshotBuildOptions["buildSessionContext"];
			resolveFrameData?: SnapshotBuildOptions["resolveFrameData"];
		};
		const bodyRevision = sm.bodyRevision;
		const retainedSetting = this.#settings ? lookup("compaction.v2RetainedMessageBudget")?.get(this.#settings) : undefined;
		const retainedBudget = typeof retainedSetting === "number" && Number.isFinite(retainedSetting) ? retainedSetting : undefined;
		const cached = this.#snapshotCache;
		if (
			cached &&
			cached.sessionId === sessionId &&
			cached.leafId === leafId &&
			cached.model === model &&
			cached.bodyRevision === bodyRevision &&
			cached.retainedBudget === retainedBudget
		) {
			return cached.snapshot;
		}
		const snapshotOptions: SnapshotBuildOptions = {
			...(typeof sm.getModelBranchView === "function" ? { modelBranch: sm.getModelBranchView() } : {}),
			...(typeof sm.buildSessionContext === "function" ? { buildSessionContext: opts => sm.buildSessionContext!(opts) } : {}),
			...(typeof sm.resolveFrameData === "function" ? { resolveFrameData: data => sm.resolveFrameData!(data) } : {}),
			...(retainedBudget !== undefined ? { retainedMessageTokenBudget: retainedBudget } : {}),
		};
		const snapshot = buildActiveBranchSnapshot(manager.getBranch(), model, snapshotOptions);
		this.#snapshotCache = { sessionId, leafId, model, bodyRevision, retainedBudget, snapshot };
		return snapshot;
	}
	/** Unified retrieval view spanning only the lineage-authorized `archiveChain` files overlapping `hint` plus the live branch. */
	async retrievalSnapshot(ctx: ExtensionContext, hint: RetrievalRangeHint = {}): Promise<RetrievalSnapshotResult> {
		return buildRetrievalSnapshot(this.snapshot(ctx), this.#archiveCache, hint, {
			liveSessionFile: ctx.sessionManager.getSessionFile(),
		});
	}

	/** Waits up to `ms` for any currently running fold to finish; returns true if idle, false if still in flight. */
	async awaitInFlightFold(ms = 60_000): Promise<boolean> {
		await this.#awaitFold(ms);
		return !this.fold.inFlight;
	}
	/** The bound profile as it is on disk now; undefined when unbound, not yet written, or unparseable. */
	loadProfile(ctx: ExtensionContext): LoadedAgentProfile | undefined {
		if (!this.profileRef) return undefined;
		try {
			return loadAgentProfile(this.profileRef);
		} catch (error) {
			this.#warnOnce(ctx, `profile ${this.profileRef.path} ignored: ${(error as Error).message}`);
			return undefined;
		}
	}

	/** The Foundation Head block for the next prompt: static kernel plus the profile, or its pending note. */
	#headBlock(ctx: ExtensionContext): { block: string; digest: string } {
		const profile = this.loadProfile(ctx);
		return renderAutobioHeadBlock({ profile, pendingProfileRef: profile ? undefined : (this.profileRef ?? undefined) });
	}

	#prunesToolDescriptions(model: Model | undefined): boolean {
		const setting = this.#settings ? lookup("inlineToolDescriptors")?.get(this.#settings) : undefined;
		const mode = setting === "on" || setting === "off" || setting === "auto" ? setting : "auto";
		return shouldInlineToolDescriptors(mode, model?.id);
	}

	/**
	 * Extracts mounted bash tool command names ONLY from the host's first system prompt block,
	 * strictly inside its `# Tool Commands` section (catalog bullets AND inline `## <name>` sections).
	 * Never scans profile or later extension blocks. Used only before a real wire payload is observed.
	 */
	#mountedToolCommands(systemPrompt: readonly string[], active: ReadonlySet<string>): ReadonlySet<string> | undefined {
		if (!active.has("bash") || systemPrompt.length === 0) return undefined;
		const base = systemPrompt[0] ?? "";
		const start = base.indexOf("\n# Tool Commands\n");
		if (start < 0) return undefined;
		const sectionStart = start + "\n# Tool Commands\n".length;
		const nextH1 = base.indexOf("\n# ", sectionStart);
		const section = nextH1 >= 0 ? base.slice(sectionStart, nextH1) : base.slice(sectionStart);
		const mounted = new Set<string>();
		for (const match of section.matchAll(/^- `([A-Za-z0-9_.-]+)` — /gm)) {
			if (match[1]) mounted.add(match[1]);
		}
		for (const match of section.matchAll(/^## ([A-Za-z0-9_.-]+)\s*$/gm)) {
			if (match[1] && active.has(match[1])) mounted.add(match[1]);
		}
		return mounted.size > 0 ? mounted : undefined;
	}

	/**
	 * Extracts exact serialized tool fragments from a live provider payload (`before_provider_request`),
	 * reflecting both the top-level wire roster and any Responses `input[*].type === "additional_tools"`
	 * developer declarations (no mounted bash commands, with examples & pruning applied).
	 */
	#extractWireToolTokens(payload: unknown, model: Model | undefined): number | undefined {
		if (!isRecord(payload)) return undefined;
		if (model?.toolSchemasInContext === false) return 0;
		let topLevelTools: unknown[] | undefined;
		if (Array.isArray(payload.tools)) topLevelTools = payload.tools;
		else if (isRecord(payload.config) && Array.isArray(payload.config.tools)) topLevelTools = payload.config.tools;
		else if (isRecord(payload.toolConfig) && Array.isArray(payload.toolConfig.tools)) topLevelTools = payload.toolConfig.tools;
		const additionalTools: unknown[] = [];
		let sawAdditionalToolsItem = false;
		if (Array.isArray(payload.input)) {
			for (const item of payload.input) {
				if (isRecord(item) && item.type === "additional_tools" && Array.isArray(item.tools)) {
					sawAdditionalToolsItem = true;
					additionalTools.push(...item.tools);
				}
			}
		}
		if (topLevelTools === undefined && !sawAdditionalToolsItem) return undefined;
		const tools = topLevelTools ? [...topLevelTools, ...additionalTools] : additionalTools;
		if (tools.length === 0) return 0;
		const fragments: string[] = [];
		let recognized = 0;
		const pushJson = (value: unknown): void => {
			if (value === undefined) return;
			try {
				const json = JSON.stringify(value);
				if (json) fragments.push(json);
			} catch {}
		};
		const pushTool = (name: unknown, description: unknown, schema: unknown, extra?: unknown): void => {
			recognized++;
			if (typeof name === "string" && name) fragments.push(name);
			if (typeof description === "string" && description) fragments.push(description);
			pushJson(schema);
			pushJson(extra);
		};
		for (const entry of tools) {
			if (!isRecord(entry)) continue;
			if (isRecord(entry.function)) {
				pushTool(entry.function.name, entry.function.description, entry.function.parameters);
			} else if (isRecord(entry.toolSpec)) {
				const schema = isRecord(entry.toolSpec.inputSchema) ? entry.toolSpec.inputSchema.json : entry.toolSpec.inputSchema;
				pushTool(entry.toolSpec.name, entry.toolSpec.description, schema);
			} else if (Array.isArray(entry.functionDeclarations)) {
				for (const decl of entry.functionDeclarations) {
					if (!isRecord(decl)) continue;
					pushTool(decl.name, decl.description, decl.parametersJsonSchema ?? decl.parameters);
				}
			} else if (typeof entry.name === "string") {
				// Covers Anthropic (`input_schema`), OpenAI Responses (`parameters`), and Codex/Responses custom grammar
				// tools (`{ type: "custom", name, description, format: { type: "grammar", syntax, definition } }`).
				pushTool(entry.name, entry.description, entry.input_schema ?? entry.parameters, entry.format);
			} else if (
				typeof entry.type === "string" &&
				(entry.type === "computer" ||
					entry.type === "video_read" ||
					entry.type === "web_search" ||
					entry.type === "web_search_preview")
			) {
				pushTool(entry.type, undefined, undefined, entry.execution);
			}
		}
		if (recognized === 0) return undefined;
		return fragments.length > 0 ? countTokensExact(fragments, model) : 0;
	}

	#fixedOverhead(systemPrompt: readonly string[], model: Model | undefined): FixedOverheadBreakdown {
		const activeList = this.pi.getActiveTools();
		const activeToolsKey = activeList.join("\u0000");
		const systemKey = systemPrompt.join("\n\n");
		const pruneDescriptions = this.#prunesToolDescriptions(model);
		const wireTools = this.#wireToolCache;
		if (
			wireTools &&
			wireTools.model === model &&
			wireTools.activeToolsKey === activeToolsKey &&
			wireTools.pruneDescriptions === pruneDescriptions
		) {
			const toolsWireKey = `wire:${wireTools.tokens}`;
			const cached = this.#fixedOverheadCache;
			if (
				cached &&
				cached.model === model &&
				cached.systemKey === systemKey &&
				cached.toolsWireKey === toolsWireKey &&
				cached.pruneDescriptions === pruneDescriptions
			) {
				return cached.value;
			}
			const systemPromptTokens = systemKey ? countTokensExact(systemKey, model) : 0;
			const value: FixedOverheadBreakdown = {
				total: systemPromptTokens + wireTools.tokens,
				systemPromptTokens,
				toolSchemaTokens: wireTools.tokens,
			};
			this.#fixedOverheadCache = { model, systemKey, toolsWireKey, pruneDescriptions, value };
			return value;
		}
		const active = new Set(activeList);
		const mountedCommands = this.#mountedToolCommands(systemPrompt, active);
		const fragments: string[] = [];
		let opaqueCount = 0;
		if (model?.toolSchemasInContext !== false) {
			for (const tool of this.pi.getAllTools()) {
				if (!active.has(tool.name) || mountedCommands?.has(tool.name)) continue;
				const rendered = toolSchemaFragments(tool, { pruneDescriptions });
				if (rendered.schemaError) opaqueCount++;
				for (const frag of rendered.fragments) fragments.push(frag);
			}
		}
		const toolsWireKey = `${opaqueCount}\u0000${fragments.join("\u0001")}`;
		const cached = this.#fixedOverheadCache;
		if (
			cached &&
			cached.model === model &&
			cached.systemKey === systemKey &&
			cached.toolsWireKey === toolsWireKey &&
			cached.pruneDescriptions === pruneDescriptions
		) {
			return cached.value;
		}
		const systemPromptTokens = systemKey ? countTokensExact(systemKey, model) : 0;
		const toolSchemaTokens =
			(fragments.length > 0 ? countTokensExact(fragments, model) : 0) + opaqueCount * OPAQUE_TOOL_SCHEMA_TOKENS;
		const value: FixedOverheadBreakdown = {
			total: systemPromptTokens + toolSchemaTokens,
			systemPromptTokens,
			toolSchemaTokens,
		};
		this.#fixedOverheadCache = { model, systemKey, toolsWireKey, pruneDescriptions, value };
		return value;
	}

	/** True while the active run/tool-loop is bound to `#appliedHead` (pending profile edits take effect next prompt). */
	#headLockedToRun(): boolean {
		return this.active && this.#appliedHead !== undefined && this.#runLockedToAppliedHead;
	}

	#resolveFixedOverhead(ctx: ExtensionContext, systemPromptOverride?: readonly string[]): FixedOverheadBreakdown {
		const model = liveModel(ctx);
		if (systemPromptOverride) return this.#fixedOverhead(systemPromptOverride, model);
		const system = ctx.getSystemPrompt();
		if (!this.active) return this.#fixedOverhead(system, model);
		const head = this.#headLockedToRun() ? this.#appliedHead! : this.#headBlock(ctx).block;
		// Replace any stale Autobio Head block in-place (preserving block order) so two Heads are never counted.
		return this.#fixedOverhead(mergeHeadIntoSystemPrompt(system, head).systemPrompt, model);
	}

	#preparedMatchesSnapshot(
		prepared: InFlightRequest,
		sessionId: string,
		snapshot: ActiveBranchSnapshot,
	): boolean {
		const liveSegs = snapshot.state.segments.map(s => s.id).join(",");
		return (
			prepared.sessionId === sessionId &&
			!prepared.failedOpen &&
			prepared.generation === this.#generation &&
			prepared.prefixGeneration === snapshot.state.prefixGeneration &&
			prepared.nextSeq === snapshot.state.nextSeq &&
			prepared.segmentIds === liveSegs
		);
	}

	/** Budget geometry and partition of the live branch; undefined without a model or a usable window. */
	measure(ctx: ExtensionContext): Measurement | undefined {
		const model = liveModel(ctx);
		if (!model) return undefined;
		const windowTokens = model.contextWindow ?? ctx.getContextUsage()?.contextWindow ?? 0;
		if (!(windowTokens > 0) && this.config.budgetTokens === undefined) return undefined;
		const fixedOverhead = this.#resolveFixedOverhead(ctx);
		const snapshot = this.snapshot(ctx);
		const budgets = computeEffectiveBudgets(this.config, windowTokens, fixedOverhead.total, computeNonFoldableTokens(snapshot));
		const plan = partitionBranchForFold(snapshot, budgets, snapshot.state, model);
		const headLockedToRun = this.#headLockedToRun();
		const liveHead = headLockedToRun ? undefined : this.#headBlock(ctx);
		const headStatus: HeadAnchorStatus = !this.active
			? "matched"
			: !snapshot.state.lastSystemPromptDigest
				? "inactive-prior"
				: headLockedToRun || liveHead!.digest === snapshot.state.lastSystemPromptDigest
					? "matched"
					: "changed";
		const liveHeadTokens = headStatus === "changed" && liveHead ? countTokensExact(liveHead.block, model) : undefined;
		// Exclude an unvalidated in-flight assistant reply (already persisted before `turn_end` while its
		// tool runs) if its prepared view was stale, failed open, or spanned multiple provider attempts.
		const inFlight = this.#inFlightRequest;
		const sessionId = ctx.sessionManager.getSessionId();
		const inFlightInvalid =
			inFlight !== undefined &&
			inFlight.sessionId === sessionId &&
			(!this.#preparedMatchesSnapshot(inFlight, sessionId, snapshot) || inFlight.providerAttempts > 1);
		const activeTools = this.pi.getActiveTools();
		const declaredToolNames = activeTools.length > 0 ? new Set(activeTools) : undefined;
		const contextMeasurement = measureCompiledContext(snapshot, plan, fixedOverhead, model, {
			fixedOverheadAtAnchor: entryId => this.#anchorFixedOverhead.get(entryId),
			headStatus,
			...(liveHeadTokens !== undefined ? { liveHeadTokens } : {}),
			...(inFlightInvalid ? { maxAnchorBranchIndex: inFlight.leafIndexBeforeRequest } : {}),
			...(declaredToolNames ? { declaredToolNames } : {}),
		});
		return {
			snapshot,
			budgets,
			plan,
			fixedOverhead,
			compiledTokens: contextMeasurement.compiledTokens,
			localCompiledTokens: contextMeasurement.localCompiledTokens,
			tokenSource: contextMeasurement.tokenSource,
			contextMeasurement,
		};
	}

	status(ctx: ExtensionContext): RuntimeStatusSnapshot {
		const model = liveModel(ctx);
		const measured = this.measure(ctx);
		const profile = this.loadProfile(ctx);
		const fixed = measured?.fixedOverhead.total ?? this.#fixedOverheadCache?.value.total ?? 0;
		const profileTokens = profile ? countTokensExact(profile.body, model) : 0;
		return {
			enabled: this.config.enabled,
			active: this.active,
			inactiveReason: this.inactiveReason,
			agentProfile: this.profileRef
				? {
						name: this.profileRef.name,
						path: this.profileRef.path,
						loaded: profile !== undefined,
						tokens: profileTokens,
						pendingCreation: profile === undefined,
						...(this.config.profileReadOnly ? { readOnly: true } : {}),
					}
				: undefined,
			modelId: model ? formatModelKey(model) : undefined,
			transport: this.transport,
			secretsPaused: this.active && this.secretsEnabled(),
			foldingInFlight: this.fold.inFlight,
			stagedFold: this.fold.stagedSummary,
			unfitReason: this.unfitReason,
			lastError: this.lastError,
			...(this.lastErrorForModel !== undefined ? { lastErrorForModel: this.lastErrorForModel } : {}),
			...(this.lastFailOpenReason !== undefined ? { lastFailOpenReason: this.lastFailOpenReason } : {}),
			budgets: measured?.budgets,
			headTokens: fixed + Math.max(0, (measured?.plan.headTokens ?? 0) - (measured?.contextMeasurement.scrubbedHeadTokens ?? 0)),
			compactionSummaryTokens: measured?.snapshot.compactionSummaryTokens ?? 0,
			pinnedTokens: Math.max(0, (measured?.plan.pinnedTokens ?? 0) - (measured?.contextMeasurement.scrubbedPinnedTokens ?? 0)),
			pinnedCount: measured?.plan.pinnedTurns.length ?? 0,
			middleTokens: measured?.plan.middleSegmentTokens ?? 0,
			unfoldedMiddleTokens: measured?.plan.unfoldedMiddleTokens ?? 0,
			retainedVerbatimTokens: measured?.plan.retainedVerbatimTokens ?? 0,
			tailTokens: measured?.plan.tailTokens ?? 0,
			scrubbedPreChangeTokens: measured?.contextMeasurement.scrubbedPreChangeTokens ?? 0,
			scrubbedHeadTokens: measured?.contextMeasurement.scrubbedHeadTokens ?? 0,
			scrubbedPinnedTokens: measured?.contextMeasurement.scrubbedPinnedTokens ?? 0,
			scrubbedVerbatimTokens: measured?.contextMeasurement.scrubbedVerbatimTokens ?? 0,
			compiledTokens: measured?.compiledTokens ?? 0,
			localCompiledTokens: measured?.localCompiledTokens ?? 0,
			tokenSource: measured?.tokenSource ?? "tokenizer",
			segmentCount: measured?.snapshot.state.segments.length ?? 0,
			...(measured?.snapshot.state.archiveChain?.length
				? {
						archiveCount: measured.snapshot.state.archiveChain.length,
						archivedTurnCount: countArchivedTurns(measured.snapshot.state.archiveChain),
					}
				: {}),
			suppression: { ...this.telemetry, settingsOverridden: [...this.telemetry.settingsOverridden] },
		};
	}

	/**
	 * Returns widget lines when rendered inside another UI-owning session via `agent_view_changed`,
	 * or `undefined` when this runtime is not configured/enabled for subagent autobiographical context.
	 */
	widgetLinesForViewer(viewedAgentId: string, expectedSessionId: string): string[] | undefined {
		const ctx = this.#ctx;
		if (!ctx || !this.#configured) return undefined;
		if (ctx.sessionManager.getSessionId() !== expectedSessionId) return undefined;
		if (!this.config.enabled) return undefined;
		if (ctx.agent.kind !== "main" && !this.config.enableInSubagents) return undefined;
		return [formatWidgetLine(this.status(ctx), { agentId: viewedAgentId })];
	}

	/** Re-renders this runtime's UI widget if it owns a UI (invoked by registry notifications). */
	renderViewedWidget(): void {
		const ctx = this.#ctx;
		if (!ctx?.hasUI) return;
		this.#renderWidget(ctx);
	}

	#renderWidget(ctx: ExtensionContext): void {
		if (!ctx.hasUI) return;
		const viewed = this.#viewedAgent;
		if (viewed) {
			const target = this.#registry.get(viewed.sessionId);
			const lines = target ? target.widgetLinesForViewer(viewed.agentId, viewed.sessionId) : undefined;
			ctx.ui.setWidget(EXTENSION_NAME, lines);
			return;
		}
		ctx.ui.setWidget(EXTENSION_NAME, this.config.enabled ? [formatWidgetLine(this.status(ctx))] : undefined);
	}

	refreshWidget(ctx: ExtensionContext | undefined = this.#ctx): void {
		const live = ctx ?? this.#ctx;
		if (live?.hasUI && !this.#viewedAgent) this.#renderWidget(live);
		const sessionId = this.#registeredSessionId;
		if (sessionId && this.#registry.get(sessionId) === this) this.#registry.notifyViewers(sessionId, this);
	}

	appendState(state: AutobioStateV1): void {
		this.pi.appendEntry(STATE_ENTRY_TYPE, state);
		this.#snapshotCache = undefined;
	}

	/**
	 * Drops live memory segments from the active view; raw history and the profile digest are untouched.
	 * Archived segments from prior rolled-over sessions are kept by default (their raw entries live in
	 * `archiveChain`, not the live transcript) unless `options.dropArchived` is explicitly set.
	 */
	resetState(ctx: ExtensionContext, options: { dropArchived?: boolean } = {}): { dropped: number; keptArchived: number } {
		const live = this.snapshot(ctx).state;
		const keptSegments = options.dropArchived
			? []
			: live.segments.filter(segment => segment.archived === true || segment.archivedStartEntryId !== undefined);
		const dropped = live.segments.length - keptSegments.length;
		this.#generation++;
		this.fold.invalidate();
		this.#abortRangeSummaries();
		this.#denseSingleSegments.clear();
		this.#autoExhausted = undefined;
		this.unfitReason = undefined;
		this.lastError = undefined;
		this.lastErrorForModel = undefined;
		this.lastFailOpenReason = undefined;
		this.appendState({
			version: 1,
			headEndEntryId: keptSegments.length > 0 ? live.headEndEntryId : null,
			segments: keptSegments,
			// Segment ids stay unique across a reset, and every earlier reply predates the new prefix.
			nextSeq: live.nextSeq,
			commitLeafEntryId: null,
			prefixCommitLeafEntryId: ctx.sessionManager.getLeafId(),
			lastSystemPromptDigest: live.lastSystemPromptDigest ?? null,
			lastHeadTokens: live.lastHeadTokens ?? null,
			lastHeadModelKey: live.lastHeadModelKey ?? null,
			...(live.archiveChain?.length ? { archiveChain: live.archiveChain } : {}),
			...(live.inheritedCompactionSummary ? { inheritedCompactionSummary: live.inheritedCompactionSummary } : {}),
			prefixGeneration: live.prefixGeneration + 1,
			stats: { foldCount: 0, halvingCount: 0, lastFoldAt: 0, lastFoldTokensBefore: 0, lastFoldTokensAfter: 0 },
		});
		this.#emitIdentityChanged(ctx, { force: true });
		return { dropped, keptArchived: keptSegments.length };
	}

	/** Activates a staged fold if its CAS invariants still hold. Call only between prompts. */
	publishStaged(ctx: ExtensionContext): boolean {
		this.#enforceSecretsPolicy();
		if (!this.fold.hasStaged) return false;
		const staged = this.fold.takeStagedIfValid({
			sessionGeneration: this.#generation,
			snapshot: this.snapshot(ctx),
			model: liveModel(ctx),
		});
		if (!staged) return false;
		this.appendState(staged.state);
		for (const key of staged.denseSingleSegments ?? []) this.#denseSingleSegments.add(key);
		return true;
	}

	#pauseNudgePolicy(ctx: ExtensionContext): { nudge: boolean; wake: boolean } {
		switch (this.config.pauseNudgeMode) {
			case "off":
				return { nudge: false, wake: false };
			case "nudge-only":
				return { nudge: true, wake: false };
			case "nudge-and-wake":
				return { nudge: true, wake: true };
			case "auto": {
				const interactiveMain = ctx.mode === "tui" && ctx.agent.kind === "main";
				return { nudge: interactiveMain, wake: interactiveMain };
			}
		}
	}

	#canAutoWakeAfterPublish(ctx: ExtensionContext): boolean {
		if (ctx.hasPendingMessages()) return false;
		const cleanStop = this.#lastTurnEnd?.runId === this.#runId && this.#lastTurnEnd.stopReason === "stop";
		if (!cleanStop) return false;
		const lastTurn = this.snapshot(ctx).turns.at(-1);
		const firstCustom = lastTurn?.entries[0]?.customType;
		const idleResumeTurn =
			lastTurn !== undefined &&
			(firstCustom === AUTOBIO_RESUME_CUSTOM_TYPE || firstCustom === "session-stop-continuation") &&
			lastTurn.toolsUsed.length === 0;
		return !idleResumeTurn;
	}

	#foldDeps(ctx: ExtensionContext, measured: Measurement, options: FoldRequestOptions): FoldContextDeps {
		return {
			sessionId: ctx.sessionManager.getSessionId(),
			sessionGeneration: this.#generation,
			getSessionGeneration: () => this.#generation,
			getModel: () => liveModel(ctx),
			getSnapshot: () => this.snapshot(ctx),
			config: this.config,
			budgets: measured.budgets,
			isSecretsEnabled: () => this.secretsEnabled(),
			getApiKeyResolver: (model, sessionId) => ctx.modelRegistry.resolver(model, sessionId),
			signal: options.signal,
			completeFn: this.deps.complete,
			note: options.note,
			tailTokens: options.tailTokens,
			personaName: this.config.personaName ?? this.profileRef?.name,
			exhaustedSingleSegments: this.#denseSingleSegments,
			now: this.deps.now,
			...(measured.tokenSource === "provider-anchored" ? { wireTokensBefore: measured.compiledTokens } : {}),
		};
	}

	#recordFoldOutcome(result: FoldResult): void {
		this.unfitReason = result.status === "unfit" ? result.reason : undefined;
		this.lastError = result.status === "error" ? result.reason : undefined;
		this.lastErrorForModel = result.status === "error" ? (result.modelReason ?? result.reason) : undefined;
	}

	/** Agent- or operator-initiated fold. Runs to completion; the result activates between prompts. */
	async requestFold(ctx: ExtensionContext, options: FoldRequestOptions = {}): Promise<FoldRequestOutcome> {
		const refusal = this.enter(ctx);
		if (refusal) return { result: { status: "blocked", reason: refusal }, deferred: false };
		let measured = this.measure(ctx);
		if (!measured) return { result: { status: "blocked", reason: "no active model or context window" }, deferred: false };
		const explicitOverride = options.tailTokens !== undefined || options.note !== undefined;
		const rawOverSoft = shouldFoldUnfoldedRaw({
			tokenSource: measured.tokenSource,
			compiledTokens: measured.compiledTokens,
			localCompiledTokens: measured.localCompiledTokens,
			unfoldedMiddleTurnsCount: measured.plan.unfoldedMiddleTurns.length,
			unfoldedMiddleTokens: measured.plan.unfoldedMiddleTokens,
			budgets: measured.budgets,
			config: this.config,
			thresholdTokens: measured.budgets.softThresholdTokens,
		});
		const belowSoft =
			!options.force &&
			options.tailTokens === undefined &&
			measured.compiledTokens < measured.budgets.softThresholdTokens &&
			!rawOverSoft;
		if (this.fold.hasStaged) {
			if (explicitOverride && this.fold.stagedKind === "background" && !belowSoft) {
				// Explicit Tail or rollover-note intent supersedes a staged detached auto-fold.
				this.fold.dropStagedBackground();
			} else {
				if (ctx.isIdle() && !this.#loopOpen && this.publishStaged(ctx)) {
					return { result: { status: "noop", reason: "a completed background fold was just activated" }, deferred: false };
				}
				return {
					result: { status: "noop", reason: "a completed fold is already waiting to take effect when the current turn ends" },
					deferred: true,
				};
			}
		}
		if (belowSoft) {
			return {
				result: {
					status: "noop",
					reason: `context is at ~${measured.compiledTokens} of ${measured.budgets.effectiveBudget} tokens, below the soft threshold (${measured.budgets.softThresholdTokens}); pass force to fold anyway`,
				},
				deferred: false,
			};
		}
		if (this.fold.inFlightKind === "background") {
			if (explicitOverride) {
				// Explicit Tail or rollover-note intent supersedes the detached auto-fold.
				this.#foldOpSeq++;
				this.fold.cancelBackground();
			} else {
				const capturedGen = this.#generation;
				const capturedSessionId = ctx.sessionManager.getSessionId();
				const capturedModel = liveModel(ctx);
				const capturedNextSeq = measured.snapshot.state.nextSeq;
				await this.fold.waitForBackground(options.signal);
				if (options.signal?.aborted) return { result: { status: "aborted", reason: "fold aborted" }, deferred: false };
				if (
					this.#generation !== capturedGen ||
					ctx.sessionManager.getSessionId() !== capturedSessionId ||
					liveModel(ctx) !== capturedModel
				) {
					return {
						result: { status: "stale", reason: "session or model changed while waiting for the in-flight fold" },
						deferred: false,
					};
				}
				const recheck = this.enter(ctx);
				if (recheck) return { result: { status: "blocked", reason: recheck }, deferred: false };
				if (this.fold.hasStaged) {
					if (ctx.isIdle() && !this.#loopOpen && this.publishStaged(ctx)) {
						this.refreshWidget(ctx);
						return { result: { status: "noop", reason: "a completed background fold was just activated" }, deferred: false };
					}
					return {
						result: { status: "noop", reason: "a completed fold is already waiting to take effect when the current turn ends" },
						deferred: true,
					};
				}
				if (this.snapshot(ctx).state.nextSeq !== capturedNextSeq) {
					return { result: { status: "noop", reason: "a completed background fold was just activated" }, deferred: false };
				}
				measured = this.measure(ctx);
				if (!measured) return { result: { status: "blocked", reason: "no active model or context window" }, deferred: false };
			}
		}
		if (!this.fold.inFlight) this.#foldOpSeq++;
		const pending = this.fold.runImmediate(this.#foldDeps(ctx, measured, options), { stage: true });
		this.refreshWidget(ctx);
		const result = await pending;
		this.#recordFoldOutcome(result);
		let deferred = false;
		if (result.status === "folded") {
			this.#autoExhausted = undefined;
			deferred = !(ctx.isIdle() && !this.#loopOpen && this.publishStaged(ctx));
		}
		this.refreshWidget(ctx);
		return { result, deferred };
	}

	/**
	 * Operator-initiated surgical Head unlock: folds ONLY the locked opening Head turns into L1
	 * segment(s) prepended ahead of existing memories and clears `headEndEntryId` to `null` without
	 * modifying or dropping existing segments.
	 */
	async requestUnlockHead(ctx: ExtensionContext, options: { signal?: AbortSignal } = {}): Promise<FoldRequestOutcome> {
		const refusal = this.enter(ctx);
		if (refusal) return { result: { status: "blocked", reason: refusal }, deferred: false };
		if (this.fold.hasStaged && ctx.isIdle() && !this.#loopOpen) {
			if (this.publishStaged(ctx)) this.refreshWidget(ctx);
		}
		// Verify unlock eligibility BEFORE dropping or cancelling any mid-turn background fold.
		const measured = this.measure(ctx);
		if (!measured) return { result: { status: "blocked", reason: "no active model or context window" }, deferred: false };
		if (measured.snapshot.state.headEndEntryId === null || measured.plan.headTurns.length === 0) {
			return {
				result: { status: "noop", reason: "no opening turns are locked in the Foundation Head" },
				deferred: false,
			};
		}
		if (this.fold.hasStaged) {
			if (this.fold.stagedKind === "background") {
				this.fold.dropStagedBackground();
			} else {
				return {
					result: {
						status: "blocked",
						reason: "a completed fold is already waiting to take effect when the current turn ends; wait for the turn to finish and retry",
					},
					deferred: false,
				};
			}
		}
		if (this.fold.inFlightKind === "background") {
			this.#foldOpSeq++;
			this.fold.cancelBackground();
		}
		if (!this.fold.inFlight) this.#foldOpSeq++;
		const pending = this.fold.runImmediate(
			{ ...this.#foldDeps(ctx, measured, { signal: options.signal }), unlockHead: true },
			{ stage: true },
		);
		this.refreshWidget(ctx);
		const result = await pending;
		this.#recordFoldOutcome(result);
		let deferred = false;
		if (result.status === "folded") {
			this.#autoExhausted = undefined;
			deferred = !(ctx.isIdle() && !this.#loopOpen && this.publishStaged(ctx));
		}
		this.refreshWidget(ctx);
		return { result, deferred };
	}

	/**
	 * Read-only autobiographical summary of `[fromEntryId..toEntryId]` (default: latest `autobio-pin`
	 * to leaf, or full active branch) compressed to `options.budgetTokens` by the active session model.
	 * Never mutates fold state or transcript; safe for non-destructive fork merges.
	 */
	async summarizeRange(ctx: ExtensionContext, options: SummarizeRangeOptions): Promise<SummarizeRangeResult> {
		if (options.signal?.aborted) return { status: "aborted", reason: "range summary aborted" };
		const refusal = this.enter(ctx);
		if (refusal) return { status: "blocked", reason: refusal };
		const measured = this.measure(ctx);
		if (!measured) return { status: "blocked", reason: "no active model or context window" };
		const ac = new AbortController();
		const onCallerAbort = (): void => ac.abort();
		options.signal?.addEventListener("abort", onCallerAbort, { once: true });
		this.#activeRangeSummaries.add(ac);
		try {
			return await runRangeSummary({
				sessionId: ctx.sessionManager.getSessionId(),
				sessionGeneration: this.#generation,
				getSessionGeneration: () => this.#generation,
				getModel: () => liveModel(ctx),
				getSnapshot: () => this.snapshot(ctx),
				config: this.config,
				budgets: measured.budgets,
				isSecretsEnabled: () => this.secretsEnabled(),
				getApiKeyResolver: (model, sessionId) => ctx.modelRegistry.resolver(model, sessionId),
				options: { ...options, signal: ac.signal },
				completeFn: this.deps.complete,
				personaName: options.personaName ?? this.config.personaName ?? this.profileRef?.name,
			});
		} finally {
			this.#activeRangeSummaries.delete(ac);
			options.signal?.removeEventListener("abort", onCallerAbort);
		}
	}

	#maybeAutoFold(ctx: ExtensionContext): void {
		if (!this.active || this.fold.inFlight || this.fold.hasStaged || this.secretsEnabled()) return;
		const now = (this.deps.now ?? Date.now)();
		if (now < this.#autoRetryNotBefore) return;
		const measured = this.measure(ctx);
		if (!measured) return;
		const { budgets, plan, compiledTokens } = measured;
		const wireOverAuto = compiledTokens >= budgets.autoThresholdTokens;
		const rawOverAuto =
			!wireOverAuto &&
			shouldFoldUnfoldedRaw({
				tokenSource: measured.tokenSource,
				compiledTokens,
				localCompiledTokens: measured.localCompiledTokens,
				unfoldedMiddleTurnsCount: plan.unfoldedMiddleTurns.length,
				unfoldedMiddleTokens: plan.unfoldedMiddleTokens,
				budgets,
				config: this.config,
				thresholdTokens: budgets.autoThresholdTokens,
			});
		if (!wireOverAuto && !rawOverAuto) {
			this.unfitReason = undefined;
			return;
		}
		if (plan.unfoldedMiddleTurns.length === 0 && plan.middleSegmentTokens <= budgets.middleBudgetTokens) {
			// Everything left is the verbatim Tail (at least the newest turn), which is never folded.
			this.unfitReason =
				compiledTokens >= budgets.hardThresholdTokens
					? measured.localCompiledTokens >= budgets.hardThresholdTokens
						? `the verbatim Tail alone holds ~${plan.tailTokens} tokens (context ${compiledTokens} of ${budgets.effectiveBudget}); it folds once newer turns exist, or raise budgetTokens`
						: `nothing eligible left to fold (Tail ~${plan.tailTokens}, context ${compiledTokens} of ${budgets.effectiveBudget}); it folds once newer turns exist, or raise budgetTokens`
					: undefined;
			return;
		}
		const activeModel = liveModel(ctx);
		const geometryKey = activeModel
			? `${measured.snapshot.state.nextSeq}:${formatModelKey(activeModel)}:${budgets.effectiveBudget}:${budgets.middleBudgetTokens}:${budgets.fixedOverheadTokens}:${plan.headTokens}:${plan.pinnedTokens}:${plan.retainedVerbatimTokens}:${plan.middleSegmentTokens}`
			: undefined;
		const autoExhaustedKey =
			geometryKey === undefined
				? undefined
				: plan.unfoldedMiddleTurns.length === 0
					? `halve:${geometryKey}`
					: `unfolded:${geometryKey}:${plan.unfoldedMiddleTurns[0]!.startEntryId}:${plan.unfoldedMiddleTurns.at(-1)!.endEntryId}:${plan.unfoldedMiddleTurns.length}:${plan.unfoldedMiddleTokens}`;
		if (autoExhaustedKey !== undefined && this.#autoExhausted?.key === autoExhaustedKey) {
			if (this.#autoExhausted.unfitReason !== undefined) this.unfitReason = this.#autoExhausted.unfitReason;
			return;
		}
		const generation = this.#generation;
		const opSeq = ++this.#foldOpSeq;
		const started = this.fold.startBackground(this.#foldDeps(ctx, measured, {}), result => {
			if (generation !== this.#generation || opSeq !== this.#foldOpSeq) return;
			this.#recordFoldOutcome(result);
			if (result.status === "folded") this.#autoExhausted = undefined;
			else if (autoExhaustedKey !== undefined && (result.status === "unfit" || (result.status === "noop" && !result.deferred))) {
				this.#autoExhausted = {
					key: autoExhaustedKey,
					...(result.status === "unfit" ? { unfitReason: result.reason } : {}),
				};
			}
			if (result.status === "error") this.#autoRetryNotBefore = (this.deps.now ?? Date.now)() + AUTO_FOLD_RETRY_MS;
			const live = this.#ctx ?? ctx;
			if (result.status === "folded" && live.isIdle() && !this.#loopOpen) this.publishStaged(live);
			this.refreshWidget(live);
		});
		if (started) this.refreshWidget(ctx);
	}

	/** Waits for the fold in flight until `ms` pass or `signal` aborts, without holding the process open past either. */
	async #awaitFold(ms: number, signal?: AbortSignal): Promise<void> {
		if (!this.fold.inFlight || signal?.aborted) return;
		const stop = Promise.withResolvers<void>();
		const onStop = (): void => stop.resolve();
		const timer = setTimeout(onStop, ms);
		signal?.addEventListener("abort", onStop, { once: true });
		await Promise.race([this.fold.whenIdle(), stop.promise]);
		clearTimeout(timer);
		signal?.removeEventListener("abort", onStop);
	}

	install(): void {
		const pi = this.pi;

		pi.on("session_start", (_event, ctx) => this.rehydrate(ctx));
		pi.on("session_switch", (_event, ctx) => {
			this.#clearViewedAgent();
			return this.rehydrate(ctx);
		});
		pi.on("session_tree", (_event, ctx) => this.rehydrate(ctx));
		pi.on("session_branch", (_event, ctx) => this.rehydrate(ctx));
		pi.on("session_clear", (_event, ctx) => this.onSessionClear(ctx));

		pi.on("agent_view_changed", (event, ctx) => {
			this.#bind(ctx);
			if (!ctx.hasUI) return;
			const agentId = event.agentId?.trim();
			if (!agentId) this.#clearViewedAgent();
			else this.#setViewedAgent(agentId, event.sessionId);
			this.#renderWidget(ctx);
		});

		pi.on("session_shutdown", async (_event, ctx) => {
			this.#clearViewedAgent();
			this.#unsubscribeEvents?.();
			this.#unsubscribeEvents = undefined;
			this.#abortRangeSummaries();
			await this.#awaitFold(SHUTDOWN_FOLD_WAIT_MS);
			if (this.active) this.publishStaged(ctx);
			this.#generation++;
			this.fold.invalidate();
			this.#archiveCache.clear();
			this.#suppression?.restore();
			this.#suppression = undefined;
			this.active = false;
			this.inactiveReason = "session shut down";
			this.#configuredSessionId = undefined;
			this.#unregisterRuntime();
			this.#emitIdentityChanged(ctx, { force: true });
		});

		const unsubSummarize = pi.events?.on(SUMMARIZE_RANGE_EVENT, data => {
			if (!isRecord(data) || data.version !== 1 || typeof data.respond !== "function") return;
			const payload = data as unknown as SummarizeRangeEventPayload;
			const ctx = this.#ctx;
			if (!ctx) {
				payload.respond(Promise.resolve({ status: "blocked", reason: "omp-autobio session has not started" }));
				return;
			}
			if (typeof payload.sessionId === "string" && payload.sessionId !== ctx.sessionManager.getSessionId()) return;
			payload.respond(this.summarizeRange(ctx, (payload.options ?? {}) as SummarizeRangeOptions));
		});
		const unsubGetIdentity = pi.events?.on(GET_IDENTITY_EVENT, data => {
			if (!isRecord(data) || data.version !== 1 || typeof data.respond !== "function") return;
			const payload = data as unknown as GetIdentityEventPayload;
			const ctx = this.#ctx;
			if (!ctx || !this.#configured) return;
			const sessionId = ctx.sessionManager.getSessionId();
			if (this.#configuredSessionId !== sessionId) return;
			if (typeof payload.sessionId === "string" && payload.sessionId !== sessionId) return;
			payload.respond(this.identitySnapshot(ctx));
		});
		this.#unsubscribeEvents =
			unsubSummarize || unsubGetIdentity
				? () => {
						unsubSummarize?.();
						unsubGetIdentity?.();
					}
				: undefined;

		pi.on("before_agent_start", async (event, ctx) => {
			// A revive discards the result, and its prompt reuses the prepared policy.
			if (event.reason === "revive") return;
			const wasActive = this.active;
			const inactive = this.enter(ctx);
			if (this.#loopOpen && this.#appliedHead !== undefined && !inactive) {
				// A queued batch dequeued mid tool loop: the open loop keeps the prefix it was generated against.
				const merged = mergeHeadIntoSystemPrompt(event.systemPrompt, this.#appliedHead);
				return merged.changed ? { systemPrompt: merged.systemPrompt } : undefined;
			}
			await this.syncTools();
			if (inactive) {
				this.#runLockedToAppliedHead = false;
				// This prompt goes out without the Head. Record that, so whatever it produces is fenced
				// behind a prefix change when autobiographical context becomes active again.
				const state = this.snapshot(ctx).state;
				if (state.lastSystemPromptDigest) {
					this.appendState({ ...state, lastSystemPromptDigest: null, lastHeadTokens: null, lastHeadModelKey: null });
				}
				if (wasActive) this.refreshWidget(ctx);
				// If an inherited systemPrompt still carried an Autobio Head block (e.g. a fork later disabled), strip it.
				if (event.systemPrompt.some(isAutobioHeadBlock)) {
					return { systemPrompt: event.systemPrompt.filter(block => !isAutobioHeadBlock(block)) };
				}
				return;
			}
			this.#suppression?.enforce();
			this.publishStaged(ctx);
			const head = this.#headBlock(ctx);
			const state = this.snapshot(ctx).state;
			const liveHeadTokens = countTokensExact(head.block, ctx.model);
			const liveHeadModelKey = ctx.model ? formatModelKey(ctx.model) : null;
			if (head.digest !== state.lastSystemPromptDigest) {
				// The Head changed before every earlier reply: all of them now sit behind a new prefix.
				this.appendState({
					...state,
					prefixGeneration: state.prefixGeneration + 1,
					prefixCommitLeafEntryId: ctx.sessionManager.getLeafId(),
					lastSystemPromptDigest: head.digest,
					lastHeadTokens: liveHeadTokens,
					lastHeadModelKey: liveHeadModelKey,
				});
			} else if (
				liveHeadModelKey !== null &&
				(state.lastHeadModelKey !== liveHeadModelKey || state.lastHeadTokens !== liveHeadTokens)
			) {
				// Backfill exact Head token baseline for this model without bumping prefixGeneration.
				this.appendState({
					...state,
					lastHeadTokens: liveHeadTokens,
					lastHeadModelKey: liveHeadModelKey,
				});
			}
			const merged = mergeHeadIntoSystemPrompt(event.systemPrompt, head.block);
			this.#appliedHead = head.block;
			this.#runLockedToAppliedHead = true;
			this.refreshWidget(ctx);
			return merged.changed ? { systemPrompt: merged.systemPrompt } : undefined;
		});

		pi.on("agent_start", () => {
			this.#runId++;
			this.#loopOpen = false;
			this.#lastTurnEnd = undefined;
		});

		pi.on("context", (event, ctx) => {
			const inactive = this.enter(ctx);
			if (inactive) {
				// Even when inactive (e.g. disabled mid-tool-loop without a new before_agent_start), this request
				// bypasses compiled context and sends raw history. Persist the cleared digest/baseline BEFORE the
				// reply lands so: (1) a crash before `turn_end` still fails closed (`inactive-prior`), and (2)
				// re-enabling with the same Head advances `prefixCommitLeafEntryId`, scrubbing signed reasoning
				// produced under the raw-history view before replaying under the folded prefix.
				const snapshot = this.snapshot(ctx);
				const hadAppliedDigest =
					Boolean(snapshot.state.lastSystemPromptDigest) ||
					snapshot.state.lastHeadTokens != null ||
					snapshot.state.lastHeadModelKey != null;
				if (hadAppliedDigest) {
					this.appendState({
						...snapshot.state,
						lastSystemPromptDigest: null,
						lastHeadTokens: null,
						lastHeadModelKey: null,
					});
				}
				if (snapshot.state.segments.length > 0 || hadAppliedDigest) {
					const fresh = hadAppliedDigest ? this.snapshot(ctx) : snapshot;
					const leafIndexBeforeRequest =
						fresh.leafEntryId !== null
							? (fresh.entryIndexById.get(fresh.leafEntryId) ?? fresh.activeStartIndex - 1)
							: fresh.activeStartIndex - 1;
					this.#inFlightRequest = {
						sessionId: ctx.sessionManager.getSessionId(),
						generation: this.#generation,
						prefixGeneration: fresh.state.prefixGeneration,
						nextSeq: fresh.state.nextSeq,
						segmentIds: fresh.state.segments.map(s => s.id).join(","),
						failedOpen: true,
						fixedOverhead: this.#fixedOverhead(ctx.getSystemPrompt(), ctx.model),
						leafIndexBeforeRequest,
						providerAttempts: 0,
					};
				}
				return;
			}
			const activeTools = this.pi.getActiveTools();
			const declaredToolNames = activeTools.length > 0 ? new Set(activeTools) : undefined;
			if (this.fold.hasStaged) {
				let published = false;
				if (!this.#loopOpen) published = this.publishStaged(ctx);
				else if (openLoopSurvivesPrefixChange(event.messages, ctx.model, declaredToolNames)) {
					const measured = this.measure(ctx);
					if (measured && measured.compiledTokens >= measured.budgets.hardThresholdTokens) published = this.publishStaged(ctx);
				}
				if (published) this.refreshWidget(ctx);
			}
			const snapshot = this.snapshot(ctx);
			const compiled = compileContextView({ messages: event.messages, snapshot, model: ctx.model, declaredToolNames });
			const leafIndexBeforeRequest =
				snapshot.leafEntryId !== null
					? (snapshot.entryIndexById.get(snapshot.leafEntryId) ?? snapshot.activeStartIndex - 1)
					: snapshot.activeStartIndex - 1;
			// Record exact request provenance & final committed fixed overhead (after ALL before_agent_start hooks).
			this.#inFlightRequest = {
				sessionId: ctx.sessionManager.getSessionId(),
				generation: this.#generation,
				prefixGeneration: snapshot.state.prefixGeneration,
				nextSeq: snapshot.state.nextSeq,
				segmentIds: snapshot.state.segments.map(s => s.id).join(","),
				failedOpen: compiled.failOpenReason !== undefined,
				fixedOverhead: this.#fixedOverhead(ctx.getSystemPrompt(), ctx.model),
				leafIndexBeforeRequest,
				providerAttempts: 0,
			};
			const prevFailOpen = this.lastFailOpenReason;
			this.lastFailOpenReason = compiled.failOpenReason;
			if (compiled.failOpenReason) this.#warnOnce(ctx, `context view left unchanged: ${compiled.failOpenReason}`);
			if (prevFailOpen !== this.lastFailOpenReason) this.refreshWidget(ctx);
			return compiled.messages ? { messages: compiled.messages } : undefined;
		});

		pi.on("before_provider_request", (event, ctx) => {
			this.#enforceSecretsPolicy();
			const inFlight = this.#inFlightRequest;
			if (inFlight && inFlight.sessionId === ctx.sessionManager.getSessionId()) {
				inFlight.providerAttempts++;
				// Capture exact top-level wire tool schema tokens from the real provider payload (no mounted bash commands).
				const wireTokens = this.#extractWireToolTokens(event.payload, ctx.model);
				if (wireTokens !== undefined) {
					const activeToolsKey = this.pi.getActiveTools().join("\u0000");
					const pruneDescriptions = this.#prunesToolDescriptions(ctx.model);
					this.#wireToolCache = { model: ctx.model, activeToolsKey, pruneDescriptions, tokens: wireTokens };
					this.#fixedOverheadCache = undefined;
					inFlight.fixedOverhead = this.#fixedOverhead(ctx.getSystemPrompt(), ctx.model);
				} else if (this.#wireToolCache !== undefined) {
					// Unrecognized wire payload: clear any cached wire count (e.g. an earlier empty `tools: []`)
					// and fall back to local schema accounting for this request's baseline.
					this.#wireToolCache = undefined;
					this.#fixedOverheadCache = undefined;
					inFlight.fixedOverhead = this.#fixedOverhead(ctx.getSystemPrompt(), ctx.model);
				}
			}
			if (!this.active) return;
			const scrubbed = scrubProviderPayload(event.payload, ctx.model);
			if (!scrubbed.changed) return;
			this.telemetry.scrubbedProviderPayloads++;
			return scrubbed.payload;
		});

		pi.on("session_before_compact", (_event, ctx) => {
			if (this.enter(ctx)) return;
			this.telemetry.suppressedCompactions++;
			if (ctx.hasUI) ctx.ui.notify(`${EXTENSION_NAME}: native compaction is suppressed in this session; use /autobio fold`, "info");
			return { cancel: true };
		});

		pi.on("turn_end", (event, ctx) => {
			this.#turnRunId = this.#runId;
			this.#loopOpen = event.toolResults.length > 0;
			this.#runLockedToAppliedHead = this.#loopOpen;
			const turnMsg = event.message as unknown;
			this.#lastTurnEnd = {
				runId: this.#runId,
				stopReason: isRecord(turnMsg) && typeof turnMsg.stopReason === "string" ? turnMsg.stopReason : undefined,
			};
			const wasActive = this.active;
			const inactive = this.enter(ctx);
			// Settle request provenance BEFORE checking `inactive`: a mid-stream reset + disable MUST still
			// persist `anchorFenceEntryId` so re-enabling later cannot anchor restored raw history to stale usage.
			const prepared = this.#inFlightRequest;
			this.#inFlightRequest = undefined;
			const sessionId = ctx.sessionManager.getSessionId();
			if (prepared !== undefined && prepared.sessionId === sessionId) {
				const snapshot = this.snapshot(ctx);
				const lastAssistant = snapshot.records.findLast(rec => rec.role === "assistant");
				if (lastAssistant && lastAssistant.entryId !== this.#lastSettledAssistantId) {
					this.#lastSettledAssistantId = lastAssistant.entryId;
					const usage = isRecord(lastAssistant.message) && isRecord(lastAssistant.message.usage) ? lastAssistant.message.usage : undefined;
					const hasSingleReqContext = typeof usage?.contextTokens === "number" && usage.contextTokens > 0;
					const multiAttemptAggregate = prepared.providerAttempts > 1 && !hasSingleReqContext;
					const matchesPrepared =
						!inactive &&
						!multiAttemptAggregate &&
						this.#preparedMatchesSnapshot(prepared, sessionId, snapshot);
					if (matchesPrepared) {
						this.#anchorFixedOverhead.set(lastAssistant.entryId, prepared.fixedOverhead);
						if (this.#anchorFixedOverhead.size > 32) {
							const oldest = this.#anchorFixedOverhead.keys().next().value;
							if (oldest !== undefined) this.#anchorFixedOverhead.delete(oldest);
						}
					} else {
						// Request was prepared under a different compiled view (failed open, mid-stream reset/disable,
						// or multi-attempt thinking-loop spend without contextTokens): persist an anchor fence.
						this.appendState({ ...snapshot.state, anchorFenceEntryId: lastAssistant.entryId });
					}
				}
			}
			if (inactive) {
				if (wasActive) this.refreshWidget(ctx);
				return;
			}
			this.#maybeAutoFold(ctx);
			// On signed/prefix-bound models, if pause nudges are enabled, a staged fold cannot publish mid
			// tool loop, and occupancy reached the hard threshold, queue ONE stable persisted aside at this
			// step boundary (never an ephemeral `context` injection, so signed replies keep an exact prefix).
			const pausePolicy = this.#pauseNudgePolicy(ctx);
			if (
				this.#loopOpen &&
				!ctx.isIdle() &&
				this.fold.hasStaged &&
				this.#hardNudgeRunId !== this.#runId &&
				pausePolicy.nudge
			) {
				const measured = this.measure(ctx);
				const activeTools = this.pi.getActiveTools();
				const declaredToolNames = activeTools.length > 0 ? new Set(activeTools) : undefined;
				if (
					measured &&
					measured.compiledTokens >= measured.budgets.hardThresholdTokens &&
					!openLoopSurvivesPrefixChange(
						measured.snapshot.records.map(r => r.message as AgentMessage),
						ctx.model,
						declaredToolNames,
					)
				) {
					this.#hardNudgeRunId = this.#runId;
					const staged = this.fold.stagedSummary;
					const ids = staged?.segmentIds.length ? ` (${staged.segmentIds.join(", ")})` : "";
					const resumeGuidance = pausePolicy.wake
						? "End your turn now with a brief status line and no tool calls — the staged fold will publish immediately and you will be automatically woken on the folded context to continue."
						: "End your turn now with a brief status line and no tool calls so the staged fold can publish before work resumes on the folded context.";
					this.pi.sendMessage(
						{
							customType: AUTOBIO_NUDGE_CUSTOM_TYPE,
							content: `[autobio] Context reached ${measured.compiledTokens} of ${measured.budgets.effectiveBudget} tokens (hard threshold ${measured.budgets.hardThresholdTokens}) with a staged fold ready${ids}, which cannot publish mid tool loop on this model. ${resumeGuidance}`,
							display: false,
							attribution: "agent",
						},
						{ deliverAs: "aside" },
					);
				}
			}
			this.refreshWidget(ctx);
		});

		// The host awaits `session_stop` before a run settles, but only notifies `agent_end` (it does
		// not wait for it). A print or JSON run exits once it settles: unless it waits here, every
		// process abandons the fold it just started and a `-p` session never gets one.
		pi.on("session_stop", async (event, ctx) => {
			if (ctx.agent.kind !== "main" || (ctx.mode !== "print" && ctx.mode !== "json") || this.enter(ctx)) return;
			this.#maybeAutoFold(ctx);
			await this.#awaitFold(HEADLESS_FOLD_WAIT_MS, event.signal);
			if (!this.#loopOpen) {
				const stagedBefore = this.fold.stagedSummary;
				const published = this.publishStaged(ctx);
				if (
					published &&
					!event.signal.aborted &&
					this.#pauseNudgePolicy(ctx).wake &&
					this.#hardNudgeRunId === this.#runId &&
					this.#canAutoWakeAfterPublish(ctx)
				) {
					const ids = stagedBefore?.segmentIds.length ? ` (${stagedBefore.segmentIds.join(", ")})` : "";
					return {
						continue: true,
						additionalContext: `[autobio] Published staged memory${ids}. If you ended your turn to let the fold take effect, continue your task now; if no work remains, reply briefly or stop.`,
					};
				}
			}
		});

		pi.on("agent_end", async (event, ctx) => {
			const inactive = this.enter(ctx);
			if (this.#turnRunId !== this.#runId || !ctx.isIdle()) return;
			// When paused specifically waiting on background work (`awaitingAsyncWork`), publish any staged
			// fold now so the widget and transcript reflect it immediately, without waking (the job wakes it).
			const awaitingAsyncWork = (event as { awaitingAsyncWork?: boolean }).awaitingAsyncWork === true;
			if (event.willContinue) {
				if (awaitingAsyncWork && !inactive) {
					this.#loopOpen = false;
					this.#runLockedToAppliedHead = false;
					this.publishStaged(ctx);
					this.refreshWidget(ctx);
				}
				return;
			}
			this.#loopOpen = false;
			this.#runLockedToAppliedHead = false;
			if (!inactive) {
				const stagedBefore = this.fold.stagedSummary;
				// Before any await: nothing may start a request between this check and the publication.
				const published = this.publishStaged(ctx);
				this.#maybeAutoFold(ctx);
				this.refreshWidget(ctx);
				// When post-fold auto-wake is enabled (`auto` in interactive TUI main, or `nudge-and-wake`),
				// wake the agent automatically after a staged fold publishes on a clean stop.
				const pausePolicy = this.#pauseNudgePolicy(ctx);
				if (published && pausePolicy.wake && this.#canAutoWakeAfterPublish(ctx)) {
					const ids = stagedBefore?.segmentIds.length ? ` (${stagedBefore.segmentIds.join(", ")})` : "";
					this.pi.sendMessage(
						{
							customType: AUTOBIO_RESUME_CUSTOM_TYPE,
							content: `[autobio] Published staged memory${ids}. If you ended your turn to let the fold take effect, continue your task now; if no work remains, reply briefly or stop.`,
							display: true,
							attribution: "user",
						},
						{ triggerTurn: true },
					);
				}
			}
			await this.syncTools();
		});
		registerAutobioTools(pi, this);
		registerAutobioCommands(pi, this);
	}
}

/** Installs the extension on `pi` and returns its runtime (tests drive the runtime through this). */
export function installAutobio(pi: ExtensionAPI, deps: AutobioDeps = {}): AutobioRuntime {
	const runtime = new AutobioRuntime(pi, deps);
	runtime.install();
	return runtime;
}

export default function autobioExtension(pi: ExtensionAPI): void {
	if (!SUPPORTED_HOST.includes(VERSION) && !warnedVersion) {
		warnedVersion = true;
		process.stderr.write(`${EXTENSION_NAME}: tested with omp ${SUPPORTED_HOST.join(", ")}; this host is ${VERSION}\n`);
	}
	installAutobio(pi);
}
