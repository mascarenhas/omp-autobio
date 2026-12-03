import type { Model } from "@oh-my-pi/pi-ai";

export interface AutobioPromptsConfig {
	l1?: string;
	halve?: string;
}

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

export interface FoldSegment {
	id: string;
	level: number;
	startEntryId: string;
	endEntryId: string;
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
	/** Raw message object as persisted in the session entry. */
	message: unknown;
	estimatedTokens: number;
	toolsUsed: string[];
	/** Plain searchable text extracted from this entry. */
	plainText: string;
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
}

export interface PartitionPlan {
	headTurns: TurnUnit[];
	headEndEntryId: string | null;
	existingSegments: FoldSegment[];
	unfoldedMiddleTurns: TurnUnit[];
	tailTurns: TurnUnit[];
	headTokens: number;
	middleSegmentTokens: number;
	unfoldedMiddleTokens: number;
	tailTokens: number;
	totalMessageTokens: number;
}

export type FoldOutcomeStatus = "folded" | "noop" | "unfit" | "blocked" | "aborted" | "stale" | "error";

export interface FoldResult {
	status: FoldOutcomeStatus;
	reason: string;
	state?: AutobioStateV1;
	addedSegments?: FoldSegment[];
	halvingSteps?: number;
	tokensBefore?: number;
	tokensAfter?: number;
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
	};
	modelId?: string;
	transport: TransportSupport;
	secretsPaused: boolean;
	foldingInFlight: boolean;
	stagedFold?: StagedFoldSummary;
	unfitReason?: string;
	lastError?: string;
	budgets?: EffectiveBudgets;
	headTokens: number;
	/** Estimated token cost of an active pre-Autobio native compaction summary, or 0. */
	compactionSummaryTokens?: number;
	middleTokens: number;
	unfoldedMiddleTokens: number;
	tailTokens: number;
	/** Total tokens locally projected as removed by pre-change assistant reasoning scrubbing, or 0. */
	scrubbedPreChangeTokens?: number;
	/** Portion of `scrubbedPreChangeTokens` removed from locked Head opening turns (already subtracted from `headTokens`). */
	scrubbedHeadTokens?: number;
	/** Portion of `scrubbedPreChangeTokens` removed from unfolded Middle / Tail verbatim turns. */
	scrubbedVerbatimTokens?: number;
	/** Authoritative compiled context tokens for the next request (provider-anchored when valid, else tokenizer). */
	compiledTokens: number;
	/** Local tokenizer-only sum of fixed overhead + compiled messages (for transparency alongside provider anchors). */
	localCompiledTokens: number;
	/** How `compiledTokens` was determined. */
	tokenSource: ContextTokenSource;
	segmentCount: number;
	suppression: SuppressionTelemetry;
}

export interface ModelCallerIdentity {
	model: Model;
	modelKey: string;
	sessionId: string;
}
