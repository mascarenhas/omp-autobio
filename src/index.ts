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
import { findScopedSettings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { compileContextView } from "./align.ts";
import { buildActiveBranchSnapshot, estimateTokensFromText, partitionBranchForFold } from "./branch.ts";
import { formatWidgetLine, registerAutobioCommands } from "./commands.ts";
import {
	checkTransportSupport,
	computeEffectiveBudgets,
	formatModelKey,
	type ResolvedAutobioConfigDetail,
	resolveAutobioConfig,
} from "./config.ts";
import { CONFIG_ENTRY_TYPE, EXTENSION_NAME, STATE_ENTRY_TYPE, SUPPORTED_HOST } from "./env.ts";
import { type CompleteFn, type FoldContextDeps, SingleFlightFoldController } from "./fold.ts";
import { loadAgentProfile, renderAutobioHeadBlock, resolveAgentDir, resolveAgentProfileRef } from "./profile.ts";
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
	AutobioProfileConfig,
	AutobioSessionConfigEntry,
	AutobioStateV1,
	EffectiveBudgets,
	FoldResult,
	LoadedAgentProfile,
	PartitionPlan,
	RuntimeStatusSnapshot,
	SuppressionTelemetry,
	TransportSupport,
} from "./types.ts";

/** Seams for tests; production uses the host's scoped settings, `process.env` and pi-ai. */
export interface AutobioDeps {
	/** Side-inference completion for folds and scouts (default: pi-ai `completeSimple`). */
	complete?: CompleteFn;
	/** The session's live host settings (default: the handler-scoped instance). */
	settings?: () => Settings | undefined;
	env?: Record<string, string | undefined>;
	now?: () => number;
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
	/** Estimated tokens of the next request: fixed overhead plus the compiled message list. */
	compiledTokens: number;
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

/**
 * Whether the tool loop still open at the end of `messages` can be sent behind a rewritten prefix:
 * the model does not bind reasoning to its prefix, and every reply since the last user message
 * came from an API that carries none.
 */
function openLoopSurvivesPrefixChange(messages: readonly AgentMessage[], model: Model | undefined): boolean {
	if (!model || model.thinking?.prefixBinding === true || !Object.hasOwn(UNBOUND_REASONING_APIS, model.api)) return false;
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index]!;
		if (message.role === "user") break;
		if (message.role === "assistant" && !Object.hasOwn(UNBOUND_REASONING_APIS, message.api)) return false;
	}
	return true;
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
	#ctx: ExtensionContext | undefined;
	/** The session's settings as last seen inside a handler scope; detached fold work reads it later. */
	#settings: Settings | undefined;
	#model: Model | undefined;
	#configured = false;
	#generation = 0;
	#sessionEntry: AutobioSessionConfigEntry | undefined;
	#suppression: SettingsSuppressionHandle | undefined;
	#toolsSynced: boolean | undefined;
	/** A turn with tool results has ended and the agent loop has not: the next request continues it. */
	#loopOpen = false;
	/** Agent loops started in this session; a loop-end notification is acted on only for the loop that last ended a turn. */
	#runId = 0;
	#turnRunId = 0;
	/** Head block of the last prepared prompt; a batch dequeued mid tool loop keeps it. */
	#appliedHead: string | undefined;
	/** One-shot `/autobio migrate --overwrite` authorization to replace one unparseable file at one exact hash. */
	#overwriteGrant: { sessionId: string; path: string; contentHash: string } | undefined;
	#fixedOverheadTokens: number | undefined;
	#autoRetryNotBefore = 0;
	/** Revision key of a halve-only background auto-fold that already hit its density floor. */
	#autoHalveExhaustedKey: string | undefined;
	#snapshotCache: { sessionId: string; leafId: string | null; snapshot: ActiveBranchSnapshot } | undefined;
	readonly #warned = new Set<string>();

	constructor(pi: ExtensionAPI, deps: AutobioDeps = {}) {
		this.pi = pi;
		this.deps = deps;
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
		if (!this.#configured || ctx.model !== this.#model) this.#reconfigure(ctx);
		this.#enforceSecretsPolicy();
		return this.active ? undefined : (this.inactiveReason ?? "inactive");
	}

	/** Side inference running or waiting to activate must not outlive the host's secret policy turning on. */
	#enforceSecretsPolicy(): void {
		if ((this.fold.inFlight || this.fold.hasStaged) && this.secretsEnabled()) this.fold.invalidate();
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
	}

	/** Re-reads config, profile binding and state from the branch after any session-identity change. */
	async rehydrate(ctx: ExtensionContext): Promise<void> {
		this.#bind(ctx);
		this.#loopOpen = false;
		this.#reconfigure(ctx);
		// A new session may start from the host's default tool set: diff against it again.
		this.#toolsSynced = undefined;
		await this.syncTools();
		this.refreshWidget(ctx);
	}

	/** Appends a session-local config entry (merged over the current one) and applies it. */
	async updateSessionConfig(ctx: ExtensionContext, patch: Partial<AutobioSessionConfigEntry>): Promise<void> {
		const entry: AutobioSessionConfigEntry = { ...this.#sessionEntry, ...patch, version: 1 };
		this.pi.appendEntry(CONFIG_ENTRY_TYPE, entry);
		await this.rehydrate(ctx);
	}

	/** Carries the session's enablement and profile binding across `/clear`, which fences older entries. */
	async onSessionClear(ctx: ExtensionContext): Promise<void> {
		const carried = this.#sessionEntry;
		this.#snapshotCache = undefined;
		if (carried && !this.snapshot(ctx).sessionConfigEntry) this.pi.appendEntry(CONFIG_ENTRY_TYPE, carried);
		await this.rehydrate(ctx);
	}

	#reconfigure(ctx: ExtensionContext): void {
		this.#generation++;
		this.fold.invalidate();
		this.#snapshotCache = undefined;
		this.#fixedOverheadTokens = undefined;
		this.#appliedHead = undefined;
		// Rebinding, detaching, clearing, disabling and switching all pass through here.
		this.#overwriteGrant = undefined;
		this.#autoRetryNotBefore = 0;
		this.#autoHalveExhaustedKey = undefined;
		this.unfitReason = undefined;
		this.lastError = undefined;
		this.#configured = true;
		this.#model = ctx.model;

		const snapshot = this.snapshot(ctx);
		this.#sessionEntry = snapshot.sessionConfigEntry;
		this.resolved = resolveAutobioConfig({
			cwd: ctx.cwd,
			modelId: ctx.model ? formatModelKey(ctx.model) : undefined,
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

		this.transport = checkTransportSupport(ctx.model);
		if (!config.enabled) this.inactiveReason = "disabled (enable it with /autobio enable, /autobio start, or configuration)";
		else if (ctx.agent.kind !== "main" && !config.enableInSubagents) this.inactiveReason = "subagent session (enableInSubagents is off)";
		else if (!this.transport.supported) this.inactiveReason = this.transport.reason ?? "unsupported transport";
		else this.inactiveReason = undefined;
		this.active = this.inactiveReason === undefined;

		if (this.active) {
			this.#suppression ??= applySessionSuppression(this.#settings);
			this.#suppression.enforce();
			this.telemetry.settingsOverridden = [...this.#suppression.applied];
			if (this.secretsEnabled()) {
				this.#warnOnce(ctx, "host secret obfuscation is enabled: folding and scouts are paused (side inference cannot honor it), while native compaction stays suppressed");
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

	/** Fenced view of the live branch with the newest valid fold state; cached per branch leaf. */
	snapshot(ctx: ExtensionContext): ActiveBranchSnapshot {
		const manager = ctx.sessionManager;
		const sessionId = manager.getSessionId();
		const leafId = manager.getLeafId();
		const cached = this.#snapshotCache;
		if (cached && cached.sessionId === sessionId && cached.leafId === leafId) return cached.snapshot;
		const snapshot = buildActiveBranchSnapshot(manager.getBranch());
		this.#snapshotCache = { sessionId, leafId, snapshot };
		return snapshot;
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

	#fixedOverhead(systemPrompt: readonly string[]): number {
		const active = new Set(this.pi.getActiveTools());
		let tokens = estimateTokensFromText(systemPrompt.join("\n\n"));
		for (const tool of this.pi.getAllTools()) {
			if (!active.has(tool.name)) continue;
			let schemaTokens = OPAQUE_TOOL_SCHEMA_TOKENS;
			try {
				const json = JSON.stringify(tool.parameters);
				if (json) schemaTokens = estimateTokensFromText(json);
			} catch {
				// Non-serializable schema object: keep the flat allowance.
			}
			tokens += estimateTokensFromText(tool.name) + estimateTokensFromText(tool.description) + schemaTokens;
		}
		return tokens;
	}

	/** Budget geometry and partition of the live branch; undefined without a model or a usable window. */
	measure(ctx: ExtensionContext): Measurement | undefined {
		const model = ctx.model;
		if (!model) return undefined;
		const windowTokens = model.contextWindow ?? ctx.getContextUsage()?.contextWindow ?? 0;
		if (!(windowTokens > 0) && this.config.budgetTokens === undefined) return undefined;
		if (this.#fixedOverheadTokens === undefined) {
			// Before the first prompt of this process the Head block is not part of the system prompt yet.
			const system = ctx.getSystemPrompt();
			const head = this.active ? this.#headBlock(ctx).block : undefined;
			this.#fixedOverheadTokens = this.#fixedOverhead(head && !system.includes(head) ? [...system, head] : system);
		}
		const snapshot = this.snapshot(ctx);
		const budgets = computeEffectiveBudgets(this.config, windowTokens, this.#fixedOverheadTokens);
		const plan = partitionBranchForFold(snapshot, budgets);
		return { snapshot, budgets, plan, compiledTokens: this.#fixedOverheadTokens + plan.totalMessageTokens };
	}

	status(ctx: ExtensionContext): RuntimeStatusSnapshot {
		const measured = this.measure(ctx);
		const profile = this.loadProfile(ctx);
		const fixed = this.#fixedOverheadTokens ?? 0;
		return {
			enabled: this.config.enabled,
			active: this.active,
			inactiveReason: this.inactiveReason,
			agentProfile: this.profileRef
				? {
						name: this.profileRef.name,
						path: this.profileRef.path,
						loaded: profile !== undefined,
						tokens: profile?.estimatedTokens ?? 0,
						pendingCreation: profile === undefined,
					}
				: undefined,
			modelId: ctx.model ? formatModelKey(ctx.model) : undefined,
			transport: this.transport,
			secretsPaused: this.active && this.secretsEnabled(),
			foldingInFlight: this.fold.inFlight,
			unfitReason: this.unfitReason,
			lastError: this.lastError,
			budgets: measured?.budgets,
			headTokens: fixed + (measured?.plan.headTokens ?? 0),
			middleTokens: measured?.plan.middleSegmentTokens ?? 0,
			unfoldedMiddleTokens: measured?.plan.unfoldedMiddleTokens ?? 0,
			tailTokens: measured?.plan.tailTokens ?? 0,
			compiledTokens: measured?.compiledTokens ?? 0,
			segmentCount: measured?.snapshot.state.segments.length ?? 0,
			suppression: { ...this.telemetry, settingsOverridden: [...this.telemetry.settingsOverridden] },
		};
	}

	refreshWidget(ctx: ExtensionContext | undefined = this.#ctx): void {
		if (!ctx?.hasUI) return;
		ctx.ui.setWidget(EXTENSION_NAME, this.config.enabled ? [formatWidgetLine(this.status(ctx))] : undefined);
	}

	appendState(state: AutobioStateV1): void {
		this.pi.appendEntry(STATE_ENTRY_TYPE, state);
		this.#snapshotCache = undefined;
	}

	/** Drops every memory segment from the active view; raw history and the profile digest are untouched. */
	resetState(ctx: ExtensionContext): void {
		const live = this.snapshot(ctx).state;
		this.#generation++;
		this.fold.invalidate();
		this.unfitReason = undefined;
		this.lastError = undefined;
		this.appendState({
			version: 1,
			headEndEntryId: null,
			segments: [],
			// Segment ids stay unique across a reset, and every earlier reply predates the new prefix.
			nextSeq: live.nextSeq,
			commitLeafEntryId: null,
			prefixCommitLeafEntryId: ctx.sessionManager.getLeafId(),
			lastSystemPromptDigest: live.lastSystemPromptDigest ?? null,
			prefixGeneration: live.prefixGeneration + 1,
			stats: { foldCount: 0, halvingCount: 0, lastFoldAt: 0, lastFoldTokensBefore: 0, lastFoldTokensAfter: 0 },
		});
	}

	/** Activates a staged fold if its CAS invariants still hold. Call only between prompts. */
	publishStaged(ctx: ExtensionContext): boolean {
		this.#enforceSecretsPolicy();
		if (!this.fold.hasStaged) return false;
		const staged = this.fold.takeStagedIfValid({
			sessionGeneration: this.#generation,
			snapshot: this.snapshot(ctx),
			model: ctx.model,
		});
		if (!staged) return false;
		this.appendState(staged.state);
		return true;
	}

	#foldDeps(ctx: ExtensionContext, budgets: EffectiveBudgets, options: FoldRequestOptions): FoldContextDeps {
		return {
			sessionId: ctx.sessionManager.getSessionId(),
			sessionGeneration: this.#generation,
			getSessionGeneration: () => this.#generation,
			getModel: () => ctx.model,
			getSnapshot: () => this.snapshot(ctx),
			config: this.config,
			budgets,
			isSecretsEnabled: () => this.secretsEnabled(),
			getApiKeyResolver: (model, sessionId) => ctx.modelRegistry.resolver(model, sessionId),
			signal: options.signal,
			completeFn: this.deps.complete,
			note: options.note,
			tailTokens: options.tailTokens,
			personaName: this.config.personaName ?? this.profileRef?.name,
			now: this.deps.now,
		};
	}

	#recordFoldOutcome(result: FoldResult): void {
		this.unfitReason = result.status === "unfit" ? result.reason : undefined;
		this.lastError = result.status === "error" ? result.reason : undefined;
	}

	/** Agent- or operator-initiated fold. Runs to completion; the result activates between prompts. */
	async requestFold(ctx: ExtensionContext, options: FoldRequestOptions = {}): Promise<FoldRequestOutcome> {
		const refusal = this.enter(ctx);
		if (refusal) return { result: { status: "blocked", reason: refusal }, deferred: false };
		let measured = this.measure(ctx);
		if (!measured) return { result: { status: "blocked", reason: "no active model or context window" }, deferred: false };
		const explicitOverride = options.tailTokens !== undefined || options.note !== undefined;
		const belowSoft =
			!options.force && options.tailTokens === undefined && measured.compiledTokens < measured.budgets.softThresholdTokens;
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
				this.fold.cancelBackground();
			} else {
				const capturedGen = this.#generation;
				const capturedSessionId = ctx.sessionManager.getSessionId();
				const capturedModel = ctx.model;
				const capturedNextSeq = measured.snapshot.state.nextSeq;
				await this.fold.waitForBackground(options.signal);
				if (options.signal?.aborted) return { result: { status: "aborted", reason: "fold aborted" }, deferred: false };
				if (
					this.#generation !== capturedGen ||
					ctx.sessionManager.getSessionId() !== capturedSessionId ||
					ctx.model !== capturedModel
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
		const pending = this.fold.runImmediate(this.#foldDeps(ctx, measured.budgets, options), { stage: true });
		this.refreshWidget(ctx);
		const result = await pending;
		this.#recordFoldOutcome(result);
		let deferred = false;
		if (result.status === "folded") {
			this.#autoHalveExhaustedKey = undefined;
			// Inside a running turn the open tool loop must keep its prefix: activation waits for agent_end.
			deferred = !(ctx.isIdle() && !this.#loopOpen && this.publishStaged(ctx));
		}
		this.refreshWidget(ctx);
		return { result, deferred };
	}

	#maybeAutoFold(ctx: ExtensionContext): void {
		if (!this.active || this.fold.inFlight || this.fold.hasStaged || this.secretsEnabled()) return;
		const now = (this.deps.now ?? Date.now)();
		if (now < this.#autoRetryNotBefore) return;
		const measured = this.measure(ctx);
		if (!measured) return;
		const { budgets, plan, compiledTokens } = measured;
		if (compiledTokens < budgets.autoThresholdTokens) {
			this.unfitReason = undefined;
			return;
		}
		if (plan.unfoldedMiddleTurns.length === 0 && plan.middleSegmentTokens <= budgets.middleBudgetTokens) {
			// Everything left is the verbatim Tail (at least the newest turn), which is never folded.
			this.unfitReason =
				compiledTokens >= budgets.hardThresholdTokens
					? `the verbatim Tail alone holds ~${plan.tailTokens} tokens (context ~${compiledTokens} of ${budgets.effectiveBudget}); it folds once newer turns exist, or raise budgetTokens`
					: undefined;
			return;
		}
		const halveOnlyKey =
			plan.unfoldedMiddleTurns.length === 0 && ctx.model
				? `${measured.snapshot.state.nextSeq}:${formatModelKey(ctx.model)}:${budgets.middleBudgetTokens}`
				: undefined;
		if (halveOnlyKey !== undefined && this.#autoHalveExhaustedKey === halveOnlyKey) return;
		const generation = this.#generation;
		const started = this.fold.startBackground(this.#foldDeps(ctx, budgets, {}), result => {
			if (generation !== this.#generation) return;
			if (result.status === "aborted" && this.fold.inFlight) return;
			this.#recordFoldOutcome(result);
			if (result.status === "folded") this.#autoHalveExhaustedKey = undefined;
			else if (halveOnlyKey !== undefined && (result.status === "noop" || result.status === "unfit")) {
				this.#autoHalveExhaustedKey = halveOnlyKey;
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
		pi.on("session_switch", (_event, ctx) => this.rehydrate(ctx));
		pi.on("session_tree", (_event, ctx) => this.rehydrate(ctx));
		pi.on("session_branch", (_event, ctx) => this.rehydrate(ctx));
		pi.on("session_clear", (_event, ctx) => this.onSessionClear(ctx));

		pi.on("session_shutdown", async (_event, ctx) => {
			await this.#awaitFold(SHUTDOWN_FOLD_WAIT_MS);
			if (this.active) this.publishStaged(ctx);
			this.fold.invalidate();
			this.#suppression?.restore();
			this.#suppression = undefined;
		});

		pi.on("before_agent_start", async (event, ctx) => {
			// A revive discards the result, and its prompt reuses the prepared policy.
			if (event.reason === "revive") return;
			const inactive = this.enter(ctx);
			if (this.#loopOpen && this.#appliedHead !== undefined && !inactive) {
				// A queued batch dequeued mid tool loop: the open loop keeps the prefix it was generated against.
				return { systemPrompt: [...event.systemPrompt, this.#appliedHead] };
			}
			await this.syncTools();
			if (inactive) {
				// This prompt goes out without the Head. Record that, so whatever it produces is fenced
				// behind a prefix change when autobiographical context becomes active again.
				const state = this.snapshot(ctx).state;
				if (state.lastSystemPromptDigest) this.appendState({ ...state, lastSystemPromptDigest: null });
				return;
			}
			this.#suppression?.enforce();
			this.publishStaged(ctx);
			const head = this.#headBlock(ctx);
			const state = this.snapshot(ctx).state;
			if (head.digest !== state.lastSystemPromptDigest) {
				// The Head changed before every earlier reply: all of them now sit behind a new prefix.
				this.appendState({
					...state,
					prefixGeneration: state.prefixGeneration + 1,
					prefixCommitLeafEntryId: ctx.sessionManager.getLeafId(),
					lastSystemPromptDigest: head.digest,
				});
			}
			const systemPrompt = [...event.systemPrompt, head.block];
			this.#appliedHead = head.block;
			this.#fixedOverheadTokens = this.#fixedOverhead(systemPrompt);
			this.refreshWidget(ctx);
			return { systemPrompt };
		});

		pi.on("agent_start", () => {
			this.#runId++;
			this.#loopOpen = false;
		});

		pi.on("context", (event, ctx) => {
			if (this.enter(ctx)) return;
			if (this.fold.hasStaged) {
				if (!this.#loopOpen) this.publishStaged(ctx);
				else if (openLoopSurvivesPrefixChange(event.messages, ctx.model)) {
					const measured = this.measure(ctx);
					if (measured && measured.compiledTokens >= measured.budgets.hardThresholdTokens) this.publishStaged(ctx);
				}
			}
			const compiled = compileContextView({ messages: event.messages, snapshot: this.snapshot(ctx), model: ctx.model });
			if (compiled.failOpenReason) this.#warnOnce(ctx, `context view left unchanged: ${compiled.failOpenReason}`);
			return compiled.messages ? { messages: compiled.messages } : undefined;
		});

		pi.on("before_provider_request", (event, ctx) => {
			this.#enforceSecretsPolicy();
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
			if (this.enter(ctx)) return;
			this.#maybeAutoFold(ctx);
			this.refreshWidget(ctx);
		});

		// The host awaits `session_stop` before a run settles, but only notifies `agent_end` (it does
		// not wait for it). A print or JSON run exits once it settles: unless it waits here, every
		// process abandons the fold it just started and a `-p` session never gets one.
		pi.on("session_stop", async (event, ctx) => {
			if ((ctx.mode !== "print" && ctx.mode !== "json") || this.enter(ctx)) return;
			this.#maybeAutoFold(ctx);
			await this.#awaitFold(HEADLESS_FOLD_WAIT_MS, event.signal);
			if (!this.#loopOpen) this.publishStaged(ctx);
		});

		pi.on("agent_end", async (event, ctx) => {
			const inactive = this.enter(ctx);
			// The host only notifies loop ends and does not wait for the handler, so a notice can land
			// after the next loop has started. Such a late notice, like a pause the run continues from,
			// carries `willContinue`; the loop counter and the idle check cover a host that omits it.
			if (event.willContinue || this.#turnRunId !== this.#runId || !ctx.isIdle()) return;
			this.#loopOpen = false;
			if (!inactive) {
				// Before any await: nothing may start a request between this check and the publication.
				this.publishStaged(ctx);
				this.#maybeAutoFold(ctx);
				this.refreshWidget(ctx);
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
