import type { Model } from "@oh-my-pi/pi-ai";

export interface AutobioPromptsConfig {
	l1?: string;
	halve?: string;
}

export type PauseNudgeMode = "auto" | "nudge-only" | "nudge-and-wake" | "off";

export interface AutobioProfileConfig {
	enabled: boolean;
	/** Total head budget allowance in tokens (system prompt + tools + bound agent profile + optional head turns). */
	headTokens: number;
	/** Optional cap on locked verbatim earliest conversation turns. Defaults to 0 (identity lives in bound agent profile). */
	headConversationTokens: number;
	/** Target verbatim tail budget in tokens. */
	tailTokens: number;
	/** Optional explicit budget ceiling in tokens; omitted = model effective contextWindow. */
	budgetTokens?: number;
	/** Soft threshold ratio for rollover-ready hint. */
	softThresholdRatio: number;
	/** Automatic background fold trigger ratio. */
	autoThresholdRatio: number;
	/** Hard occupancy warning ratio. */
	hardThresholdRatio: number;
	/** Target compiled occupancy ratio after folding. */
	targetRatio: number;
	/** Max raw slice tokens passed to a single L1 pass (subject to full-request preflight). */
	maxInputTokensPerPass: number;
	/** Target L1 compression ratio (clamped between minSummaryTokens and maxSummaryTokens). */
	l1CompressionRatio: number;
	minSummaryTokens: number;
	maxSummaryTokens: number;
	/** Max stepwise halving merges per fold cycle when Middle exceeds its budget. */
	maxHalvingSteps: number;
	/** Optional explicit model spec ("provider/id" or "@role") for read-only autobio_scout calls. */
	scoutModel?: string;
	/** Default parallel scout count (capped at 8). */
	maxScouts: number;
	/** Optional agent profile name or path bound by default in this config profile. */
	agentProfile?: string;
	/** Optional persona label for UI / neutral default prompt framing (defaults to bound agentProfile name). */
	personaName?: string;
	/** Optional custom prompt templates. */
	prompts?: AutobioPromptsConfig;
	/** Whether to activate in subagents (ctx.agent.kind !== "main"). Default: false. */
	enableInSubagents: boolean;
	/** Prevent `autobio_profile` writes in this session (e.g. forked sessions inheriting a parent's profile). Default: false. */
	profileReadOnly: boolean;
	/**
	 * Hard-threshold mid-tool-loop pause nudge and post-fold auto-wake policy on prefix-bound models:
	 * - `"auto"` (default): nudge + auto-wake only in interactive TUI/Tern main sessions (`ctx.mode === "tui" && ctx.agent.kind === "main"`).
	 * - `"nudge-only"`: deliver the persisted `autobio-nudge` aside regardless of mode/agent kind without emitting `autobio-resume` (for orchestrators like `omp-agy-swarm`).
	 * - `"nudge-and-wake"`: deliver `autobio-nudge` and emit `autobio-resume` after clean-stop fold publication regardless of mode/agent kind.
	 * - `"off"`: disable both `autobio-nudge` and `autobio-resume`.
	 */
	pauseNudgeMode: PauseNudgeMode;
}

export interface AutobioProfileMatch {
	cwd?: string | string[];
	model?: string | string[];
}

export interface AutobioProfileEntry {
	name: string;
	match?: AutobioProfileMatch;
	config: Partial<AutobioProfileConfig>;
}

export interface AutobioConfigFileV1 {
	version: 1;
	default?: Partial<AutobioProfileConfig>;
	profiles?: AutobioProfileEntry[];
}

export interface AgentProfileRef {
	name: string;
	path: string;
}

export interface LoadedAgentProfile {
	name: string;
	path: string;
	description: string;
	body: string;
	/** Raw YAML frontmatter lines (excluding --- fences) preserved verbatim on write. */
	rawFrontmatter: string;
	/** Optional frontmatter metadata parsed from omp agent profile conventions. */
	model?: string[];
	thinkingLevel?: string;
	/** SHA-256 hex digest of full file content for change detection. */
	contentHash: string;
	mtimeMs: number;
	estimatedTokens: number;
}

export interface AutobioSessionConfigEntry {
	version: 1;
	enabled?: boolean;
	/** Bound persistent-agent profile (null explicitly detaches). */
	agentProfile?: AgentProfileRef | null;
	overrides?: Partial<AutobioProfileConfig>;
}

export interface ResolvedAutobioConfig {
	config: AutobioProfileConfig;
	sources: string[];
	matchedProfile?: string;
}

export interface EffectiveBudgets {
	windowTokens: number;
	effectiveBudget: number;
	fixedOverheadTokens: number;
	headConvTargetTokens: number;
	tailTargetTokens: number;
	middleBudgetTokens: number;
	softThresholdTokens: number;
	autoThresholdTokens: number;
	hardThresholdTokens: number;
	targetTokens: number;
}

export interface AutobioArchiveSpan {
	/** Inclusive first persisted entry ID archived from this session. */
	startEntryId: string;
	/** Inclusive last persisted entry ID archived from this session. */
	endEntryId: string;
	/** 1-based global turn number of `startEntryId`. */
	startTurn: number;
	/** 1-based global turn number of `endEntryId`. */
	endTurn: number;
}

export interface AutobioArchiveEntry {
	/** Session header ID of the archived immutable session file. */
	sessionId: string;
	/** Absolute path to the archived `.jsonl` session file. */
	sessionFile: string;
	/** Leaf entry ID of the archived session at the moment of rollover (fences later forks/edits). */
	leafEntryId: string;
	/** First entry ID of the archived session's active visibility region at rollover time. */
	activeStartEntryId?: string;
	/** Disjoint chronological spans whose verbatim turns live exclusively in this archive file. */
	spans: AutobioArchiveSpan[];
	/** Epoch ms when the rollover archived this session. */
	rolledAt: number;
}

export interface ArchiveAnchorRecord {
	entryId: string;
	branchIndex: number;
	skippedTurns: number;
	startTurn?: number;
	endTurn?: number;
}

export interface InheritedCompactionSummary {
	summary: string;
	tokensBefore: number;
	timestamp: number;
	shortSummary?: string;
	warning?: string;
	method?: string;
	tokensAfter?: number;
}

export interface FoldSegment {
	id: string;
	level: number;
	/** Earliest raw entry ID on the live branch (or in the archive chain when `archived: true`). */
	startEntryId: string;
	/** Latest raw entry ID on the live branch (or in the archive chain when `archived: true`). */
	endEntryId: string;
	/**
	 * When a Stage 2 halving merge combines an archived segment with a live segment, `startEntryId..endEntryId`
	 * holds the live span to drop on the current branch while `archivedStartEntryId` preserves the true earliest
	 * entry ID in `archiveChain` for verbatim retrieval.
	 */
	archivedStartEntryId?: string;
	/** True when this segment's raw entries live in `archiveChain` rather than the current session file. */
	archived?: true;
	/** Entry ID of the `omp-autobio:archive-anchor` custom entry positioning this archived segment in the live branch. */
	anchorEntryId?: string;
	startTurn: number;
	endTurn: number;
	startTimestamp: number;
	endTimestamp: number;
	rawTokens: number;
	summaryTokens: number;
	toolsUsed: string[];
	authoredByModel: string;
	servedModel?: string;
	summary: string;
	childIds?: string[];
	createdAt: number;
}
export interface RolloverNote {
	text: string;
	createdAt: number;
	afterEntryId: string;
}

export interface AutobioStats {
	foldCount: number;
	halvingCount: number;
	lastFoldAt: number;
	lastFoldTokensBefore: number;
	lastFoldTokensAfter: number;
	/** Provider-anchored compiled context tokens immediately before the last fold (omitted when tokenizer-only). */
	lastFoldWireTokensBefore?: number;
}

export interface AutobioStateV1 {
	version: 1;
	headEndEntryId: string | null;
	segments: FoldSegment[];
	nextSeq: number;
	/** Leaf entry ID at the time of the latest Middle fold commit (for pre-fold Tail scrubbing). */
	commitLeafEntryId: string | null;
	/**
	 * Leaf entry ID at the time the Foundation Head system prompt last changed (profile bind/edit/detach).
	 * Scrubbing covers EVERY assistant entry <= this leaf (including any Head turns), even before fold #1.
	 */
	prefixCommitLeafEntryId?: string | null;
	/**
	 * Entry ID fence past an assistant turn whose request did not match the current compiled view
	 * (e.g. context hook failed open, or `/autobio reset-state` ran while the request was streaming).
	 * Disqualifies earlier provider usage anchors without triggering reasoning scrubbing or prefix churn.
	 */
	anchorFenceEntryId?: string | null;
	/** SHA-256 digest of the last Foundation Head block actually applied in before_agent_start. */
	lastSystemPromptDigest?: string | null;
	/** Token count of that applied Foundation Head block under `lastHeadModelKey` (for exact signed cross-restart deltas). */
	lastHeadTokens?: number | null;
	/** Model key (`provider/id`) whose tokenizer produced `lastHeadTokens`. */
	lastHeadModelKey?: string | null;
	/** Ordered oldest-to-newest immutable prior sessions archived by `/autobio roll`. */
	archiveChain?: AutobioArchiveEntry[];
	/** Pre-Autobio native compaction summary carried across `/autobio roll`. */
	inheritedCompactionSummary?: InheritedCompactionSummary;
	prefixGeneration: number;
	lastRolloverNote?: RolloverNote;
	stats: AutobioStats;
}

export interface SuppressionTelemetry {
	settingsOverridden: string[];
	suppressedCompactions: number;
	scrubbedProviderPayloads: number;
}

export interface TransportSupport {
	supported: boolean;
	reason?: string;
}

export interface TurnUnit {
	/** 1-based turn index after the active boundary. */
	turn: number;
	entryIds: string[];
	startEntryId: string;
	endEntryId: string;
	startTimestamp: number;
	endTimestamp: number;
	estimatedTokens: number;
	toolsUsed: string[];
	/** True when this turn unit is (or contains) a pinned fold-barrier marker (`autobio-pin`). */
	pinned?: boolean;
	/** Optional human-readable label carried on a pinned marker's `details.label`. */
	pinLabel?: string;
	/** Raw persisted message entries belonging to this turn unit (in branch order). */
	entries: BranchMessageRecord[];
}

export interface BranchMessageRecord {
	entryId: string;
	branchIndex: number;
	timestamp: number;
	entryType: "message" | "custom_message" | "branch_summary";
	role: string;
	customType?: string;
	/** Optional human-readable label carried on an `autobio-pin` entry's `details.label`. */
	pinLabel?: string;
	/** Message as the model reads it: the persisted object, or the host's pruned/shaken projection of it. */
	message: unknown;
	/** The persisted original, set only when a host shake delta rewrote `message`; retrieval reads this one. */
	rawMessage?: unknown;
	/** A host shake left nothing of this entry for the model: an emptied note, or a failed turn stripped of its reasoning. */
	suppressed?: true;
	estimatedTokens: number;
	toolsUsed: string[];
	/** Plain searchable text of the persisted original. */
	plainText: string;
	/** `plainText` under the reasoning-omitting reader policy, kept only where `message` was dropped (archives). */
	filteredText?: string;
}

export interface ActiveBranchSnapshot {
	/** Index in the raw branch array where the active region begins (after /clear or prior native compaction). */
	activeStartIndex: number;
	/** Reason the active region starts after index 0, if any. */
	boundaryReason?: "reset_boundary" | "native_compaction";
	boundaryEntryId?: string;
	/** Branch index of the active native compaction entry, or -1 when none applies (fences pre-compaction anchors). */
	compactionIndex: number;
	/** Estimated token cost of the host's injected native compaction summary message, or 0 when none applies. */
	compactionSummaryTokens: number;
	/** Entry ID -> index within full branch array for entries at/after activeStartIndex. */
	entryIndexById: Map<string, number>;
	/** Current leaf entry ID of the active branch (null if empty). */
	leafEntryId: string | null;
	records: BranchMessageRecord[];
	/** Atomic turn units preserving toolCall/toolResult pairing. */
	turns: TurnUnit[];
	/** Entry ID -> 1-based turn number. */
	turnByEntryId: Map<string, number>;
	/** Recovered newest valid autobio state on the active branch (or fresh empty state). */
	state: AutobioStateV1;
	/** Newest session-local config patch entry after reset_boundary, if any. */
	sessionConfigEntry?: AutobioSessionConfigEntry;
	/** Archive-anchor markers on the active branch (advance global turn numbering across rolled-over spans). */
	archiveAnchors?: ArchiveAnchorRecord[];
}

export interface PartitionPlan {
	headTurns: TurnUnit[];
	headEndEntryId: string | null;
	existingSegments: FoldSegment[];
	/** Pinned fold-barrier turns after `headTurns` (never folded; preserved verbatim in branch order). */
	pinnedTurns: TurnUnit[];
	/** Contiguous non-pinned unfolded runs separated by pinned barriers, in branch order. */
	unfoldedMiddleRuns: TurnUnit[][];
	unfoldedMiddleTurns: TurnUnit[];
	/** Tiny pre-pin turns left verbatim behind a later segment because compressing them could not shrink them. */
	retainedVerbatimTurns: TurnUnit[];
	tailTurns: TurnUnit[];
	headTokens: number;
	middleSegmentTokens: number;
	pinnedTokens: number;
	retainedVerbatimTokens: number;
	unfoldedMiddleTokens: number;
	tailTokens: number;
	totalMessageTokens: number;
}

export type FoldOutcomeStatus = "folded" | "noop" | "unfit" | "blocked" | "aborted" | "stale" | "error";

export interface FoldResult {
	status: FoldOutcomeStatus;
	reason: string;
	/** Safe model-facing summary when `reason` carries a raw provider refusal diagnostic for operators. */
	modelReason?: string;
	/** True when Stage 2 stopped at `maxHalvingSteps` while another segment run remains reducible on a subsequent cycle. */
	deferred?: boolean;
	/** Provisional dense-singleton cache keys discovered on newly created segments; promote only when `state` is published. */
	denseSingleSegments?: string[];
	state?: AutobioStateV1;
	addedSegments?: FoldSegment[];
	halvingSteps?: number;
	tokensBefore?: number;
	tokensAfter?: number;
	wireTokensBefore?: number;
}

export type ContextTokenSource = "provider-anchored" | "tokenizer";

export interface StagedFoldSummary {
	kind: "background" | "immediate";
	addedSegmentCount: number;
	/** Net change in total Middle segment count once published (negative for pure condensation). */
	netSegmentDelta: number;
	halvingSteps: number;
	segmentIds: string[];
	tokensBefore?: number;
	tokensAfter?: number;
	wireTokensBefore?: number;
}

export interface RuntimeStatusSnapshot {
	enabled: boolean;
	active: boolean;
	inactiveReason?: string;
	agentProfile?: {
		name: string;
		path: string;
		loaded: boolean;
		tokens: number;
		pendingCreation?: boolean;
		readOnly?: boolean;
	};
	modelId?: string;
	transport: TransportSupport;
	secretsPaused: boolean;
	foldingInFlight: boolean;
	stagedFold?: StagedFoldSummary;
	unfitReason?: string;
	lastError?: string;
	/** Safe model-facing summary of `lastError` when the underlying error was a provider refusal. */
	lastErrorForModel?: string;
	/** Set when the latest compiled context request failed open and left raw messages unreplaced. */
	lastFailOpenReason?: string;
	budgets?: EffectiveBudgets;
	headTokens: number;
	/** Estimated token cost of an active pre-Autobio native compaction summary, or 0. */
	compactionSummaryTokens?: number;
	/** Estimated token cost of pinned fold-barrier turns after `headTurns`, or 0. */
	pinnedTokens?: number;
	/** Number of pinned fold-barrier turns after `headTurns`. */
	pinnedCount?: number;
	middleTokens: number;
	unfoldedMiddleTokens: number;
	/** Estimated token cost of tiny pre-pin verbatim turns left behind a later segment, or 0. */
	retainedVerbatimTokens?: number;
	tailTokens: number;
	/** Total tokens locally projected as removed by pre-change assistant reasoning scrubbing, or 0. */
	scrubbedPreChangeTokens?: number;
	/** Portion of `scrubbedPreChangeTokens` removed from locked Head opening turns (already subtracted from `headTokens`). */
	scrubbedHeadTokens?: number;
	/** Portion of `scrubbedPreChangeTokens` removed from pinned turns (already subtracted from `pinnedTokens`). */
	scrubbedPinnedTokens?: number;
	/** Portion of `scrubbedPreChangeTokens` removed from unfolded Middle / Tail verbatim turns. */
	scrubbedVerbatimTokens?: number;
	/** Authoritative compiled context tokens for the next request (provider-anchored when valid, else tokenizer). */
	compiledTokens: number;
	/** Local tokenizer-only sum of fixed overhead + compiled messages (for transparency alongside provider anchors). */
	localCompiledTokens: number;
	/** How `compiledTokens` was determined. */
	tokenSource: ContextTokenSource;
	segmentCount: number;
	/** Number of rolled-over archive files in `state.archiveChain`. */
	archiveCount?: number;
	/** Total archived turns stored in `state.archiveChain`. */
	archivedTurnCount?: number;
	suppression: SuppressionTelemetry;
}

export interface ModelCallerIdentity {
	model: Model;
	modelKey: string;
	sessionId: string;
}

export interface SummarizeRangeUsage {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	totalTokens: number;
	costTotal: number;
}

export interface SummarizeRangeOptions {
	/** Inclusive start entry ID (e.g. a fork's `autobio-pin` entry). Defaults to latest `autobio-pin`, or activeStart if none. */
	fromEntryId?: string;
	/** Inclusive end entry ID; defaults to the active branch leaf. */
	toEntryId?: string;
	/** Target summary length in tokens (clamped to `[100, effectiveBudget * 0.5]`). */
	budgetTokens: number;
	/** Optional focus guidance from the caller (prioritizes what to emphasize without overriding factual fidelity). */
	focus?: string;
	/** Optional voice/persona label for neutral framing; defaults to `config.personaName ?? profileRef?.name`. */
	personaName?: string;
	signal?: AbortSignal;
	/** Optional per-pass usage callback so callers (e.g. swarms) can meter side-call spend. */
	onUsage?: (usage: { input: number; output: number; cacheRead: number; cacheWrite: number; totalTokens: number; cost?: { total: number } }, model: Model) => void;
}

export interface SummarizeRangeResult {
	status: "ok" | "empty" | "blocked" | "aborted" | "unfit" | "error";
	reason?: string;
	/** Safe model-facing summary when `reason` carries a raw provider refusal diagnostic for operators. */
	modelReason?: string;
	summary?: string;
	summaryTokens?: number;
	/** Resolved inclusive start entry ID of the requested range. */
	fromEntryId?: string;
	/** Resolved inclusive end entry ID of the requested range. */
	toEntryId?: string;
	/** Entry ID of the last conversation record actually included in the summary (may precede trailing state/config entries). */
	lastIncludedEntryId?: string;
	startTurn?: number;
	endTurn?: number;
	segmentIdsIncluded?: string[];
	verbatimTurnsIncluded?: number;
	passes?: number;
	modelKey?: string;
	servedModel?: string;
	usage?: SummarizeRangeUsage;
}

export interface SummarizeRangeEventPayload {
	version: 1;
	sessionId?: string;
	options: SummarizeRangeOptions;
	/** Invoked synchronously during `pi.events.emit` by the bound `omp-autobio` runtime. */
	respond: (promise: Promise<SummarizeRangeResult>) => void;
}

/**
 * Read-only, non-secret snapshot of a session's effective autobiographical identity.
 * Emitted on `omp-autobio:identity-changed` and returned synchronously via `omp-autobio:get-identity`.
 */
export interface AutobioIdentitySnapshot {
	version: 1;
	sessionId: string;
	active: boolean;
	agentKind: "main" | "sub";
	profileName: string | null;
	profilePath: string | null;
	profileReadOnly: boolean;
	personaName: string | null;
}

export interface GetIdentityEventPayload {
	version: 1;
	sessionId?: string;
	/** Invoked synchronously during `pi.events.emit` by the bound `omp-autobio` runtime. */
	respond: (identity: AutobioIdentitySnapshot) => void;
}
