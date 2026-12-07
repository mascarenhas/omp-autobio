import { readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import type { Model, SimpleStreamOptions } from "@oh-my-pi/pi-ai";
import { defaultSupportedEffort, withoutUnverifiedThinking } from "@oh-my-pi/pi-catalog/model-thinking";
import { isRecord, omitsQuotedThinking } from "./branch.ts";
import { CONFIG_PATH_ENV, DEFAULT_CONFIG_PATH, WORKSPACE_CONFIG_REL } from "./env.ts";
import type {
	AutobioProfileConfig,
	AutobioProfileEntry,
	AutobioSessionConfigEntry,
	ContextTokenSource,
	EffectiveBudgets,
	PauseNudgeMode,
	ResolvedAutobioConfig,
	TransportSupport,
} from "./types.ts";

export const DEFAULT_PROFILE_CONFIG: Readonly<AutobioProfileConfig> = Object.freeze({
	enabled: false,
	headTokens: 40_000,
	headConversationTokens: 0,
	tailTokens: 70_000,
	softThresholdRatio: 0.7,
	autoThresholdRatio: 0.8,
	hardThresholdRatio: 0.9,
	targetRatio: 0.55,
	maxInputTokensPerPass: 100_000,
	l1CompressionRatio: 0.2,
	minSummaryTokens: 400,
	maxSummaryTokens: 6_000,
	maxHalvingSteps: 3,
	maxScouts: 4,
	enableInSubagents: false,
	profileReadOnly: false,
	pauseNudgeMode: "auto",
});

const PAUSE_NUDGE_MODES: Readonly<Record<PauseNudgeMode, true>> = Object.freeze({
	auto: true,
	"nudge-only": true,
	"nudge-and-wake": true,
	off: true,
});
/** Share of the effective budget the locked Head conversation may take. */
const HEAD_CONVERSATION_MAX_SHARE = 0.25;
/** Share of the effective budget the verbatim Tail may take. */
const TAIL_MAX_SHARE = 0.45;
/**
 * Share of the post-fold message allowance (target minus fixed overhead and Head turns) the Tail may
 * take. Without it a small window gives the whole allowance to the Tail and the Middle budget
 * collapses to `minSummaryTokens`, so every fold would immediately halve itself.
 */
const TAIL_MAX_SHARE_OF_MESSAGE_ALLOWANCE = 0.75;

type FieldKind = "boolean" | "tokens" | "positive" | "ratio" | "count" | "string" | "prompts" | "pauseNudgeMode";

const CONFIG_FIELDS: Record<keyof AutobioProfileConfig, FieldKind> = {
	enabled: "boolean",
	headTokens: "tokens",
	headConversationTokens: "tokens",
	tailTokens: "tokens",
	budgetTokens: "positive",
	softThresholdRatio: "ratio",
	autoThresholdRatio: "ratio",
	hardThresholdRatio: "ratio",
	targetRatio: "ratio",
	maxInputTokensPerPass: "positive",
	l1CompressionRatio: "ratio",
	minSummaryTokens: "positive",
	maxSummaryTokens: "positive",
	maxHalvingSteps: "count",
	scoutModel: "string",
	maxScouts: "positive",
	agentProfile: "string",
	personaName: "string",
	prompts: "prompts",
	enableInSubagents: "boolean",
	profileReadOnly: "boolean",
	pauseNudgeMode: "pauseNudgeMode",
};

function fitsKind(kind: FieldKind, value: unknown): boolean {
	switch (kind) {
		case "boolean":
			return typeof value === "boolean";
		case "tokens":
			return typeof value === "number" && Number.isFinite(value) && value >= 0;
		case "positive":
			return typeof value === "number" && Number.isFinite(value) && value >= 1;
		case "count":
			return typeof value === "number" && Number.isInteger(value) && value >= 0;
		case "ratio":
			return typeof value === "number" && value > 0 && value <= 1;
		case "string":
			return typeof value === "string" && value.trim().length > 0;
		case "prompts":
			return (
				isRecord(value) &&
				(value.l1 === undefined || typeof value.l1 === "string") &&
				(value.halve === undefined || typeof value.halve === "string")
			);
		case "pauseNudgeMode":
			return typeof value === "string" && Object.hasOwn(PAUSE_NUDGE_MODES, value);
	}
}

/** Keeps the keys of `raw` that are known config fields holding a usable value; reports the rest. */
function sanitizeConfigPatch(raw: unknown, label: string, warnings: string[]): Partial<AutobioProfileConfig> {
	const patch: Record<string, unknown> = {};
	if (raw === undefined) return patch;
	if (!isRecord(raw)) {
		warnings.push(`${label}: expected an object`);
		return patch;
	}
	for (const [key, value] of Object.entries(raw)) {
		const kind = (CONFIG_FIELDS as Record<string, FieldKind | undefined>)[key];
		if (kind === undefined) {
			warnings.push(`${label}: unknown key "${key}" ignored`);
		} else if (!fitsKind(kind, value)) {
			warnings.push(`${label}: invalid value for "${key}" ignored`);
		} else {
			patch[key] = value;
		}
	}
	return patch;
}

function readJsonFile(path: string, label: string, warnings: string[]): unknown {
	let text: string;
	try {
		text = readFileSync(path, "utf8");
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code !== "ENOENT") {
			warnings.push(`${label}: cannot read ${path}: ${(error as Error).message}`);
		}
		return undefined;
	}
	try {
		return JSON.parse(text);
	} catch (error) {
		warnings.push(`${label}: invalid JSON in ${path}: ${(error as Error).message}`);
		return undefined;
	}
}

function expandHome(path: string): string {
	if (path === "~") return homedir();
	return path.startsWith("~/") ? join(homedir(), path.slice(2)) : path;
}

/** `*` and `?` stay inside one path segment in `pathMode`; `**` always crosses segments. */
function globToRegExpSource(pattern: string, pathMode: boolean): string {
	let source = "";
	for (let i = 0; i < pattern.length; i++) {
		const char = pattern[i]!;
		if (char === "*") {
			if (pattern[i + 1] === "*") {
				source += ".*";
				i++;
			} else {
				source += pathMode ? "[^/]*" : ".*";
			}
		} else if (char === "?") {
			source += pathMode ? "[^/]" : ".";
		} else {
			source += char.replace(/[\\^$.|+()[\]{}]/g, "\\$&");
		}
	}
	return source;
}

/** A cwd pattern matches the directory it names (literal or glob) and everything below it. */
function matchesCwd(pattern: string, cwd: string): boolean {
	const expanded = expandHome(pattern.trim());
	if (expanded.length === 0) return false;
	const target = resolve(cwd);
	if (!/[*?]/.test(expanded)) {
		const prefix = resolve(expanded);
		return target === prefix || target.startsWith(prefix.endsWith("/") ? prefix : `${prefix}/`);
	}
	return new RegExp(`^${globToRegExpSource(expanded.replace(/\/+$/, ""), true)}(?:/.*)?$`).test(target);
}

/** A model pattern is a case-insensitive glob over "provider/id"; one without "/" also matches the bare id. */
function matchesModel(pattern: string, modelId: string): boolean {
	const trimmed = pattern.trim();
	if (trimmed.length === 0) return false;
	const regex = new RegExp(`^${globToRegExpSource(trimmed, false)}$`, "i");
	if (regex.test(modelId)) return true;
	const slash = modelId.indexOf("/");
	return !trimmed.includes("/") && slash >= 0 && regex.test(modelId.slice(slash + 1));
}

function asPatternList(value: unknown): string[] {
	if (typeof value === "string") return [value];
	return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
}

/** A profile applies when every condition it states holds; one stating none never auto-applies. */
function profileMatches(entry: AutobioProfileEntry, cwd: string, modelId: string | undefined): boolean {
	if (!isRecord(entry.match)) return false;
	const cwdPatterns = asPatternList(entry.match.cwd);
	const modelPatterns = asPatternList(entry.match.model);
	if (cwdPatterns.length === 0 && modelPatterns.length === 0) return false;
	if (cwdPatterns.length > 0 && !cwdPatterns.some(pattern => matchesCwd(pattern, cwd))) return false;
	if (modelPatterns.length > 0) {
		if (modelId === undefined || !modelPatterns.some(pattern => matchesModel(pattern, modelId))) return false;
	}
	return true;
}

function findWorkspaceConfig(cwd: string): string | undefined {
	let dir = resolve(cwd);
	while (true) {
		const candidate = join(dir, WORKSPACE_CONFIG_REL);
		if (statSync(candidate, { throwIfNoEntry: false })?.isFile()) return candidate;
		const parent = dirname(dir);
		if (parent === dir) return undefined;
		dir = parent;
	}
}

export interface ResolveAutobioConfigOptions {
	cwd: string;
	/** Active model as "provider/id", for `profiles[].match.model`. */
	modelId?: string;
	/** Explicit config file; wins over `OMP_AUTOBIO_CONFIG` and the default location. */
	configPath?: string;
	/** Newest session-local `omp-autobio:config` entry. */
	sessionEntry?: AutobioSessionConfigEntry | null;
	env?: Record<string, string | undefined>;
}

export interface ResolvedAutobioConfigDetail extends ResolvedAutobioConfig {
	/** Ignored keys, unreadable files and other non-fatal problems, in resolution order. */
	warnings: string[];
}

/**
 * Layers, lowest to highest: built-in defaults, the config file's `default`, its first matching
 * `profiles[]` entry, the nearest workspace `.omp/autobio.json`, the session entry.
 */
export function resolveAutobioConfig(options: ResolveAutobioConfigOptions): ResolvedAutobioConfigDetail {
	const env = options.env ?? process.env;
	const warnings: string[] = [];
	const sources = ["defaults"];
	const config: AutobioProfileConfig = { ...DEFAULT_PROFILE_CONFIG };
	let matchedProfile: string | undefined;

	const configPath = resolve(expandHome(options.configPath ?? (env[CONFIG_PATH_ENV]?.trim() || DEFAULT_CONFIG_PATH)));
	const file = readJsonFile(configPath, "config", warnings);
	if (file !== undefined) {
		if (!isRecord(file) || file.version !== 1) {
			warnings.push(`config: ${configPath} is not a version 1 config file; ignored`);
		} else {
			sources.push(`file:${configPath}`);
			Object.assign(config, sanitizeConfigPatch(file.default, "config.default", warnings));
			const profiles = Array.isArray(file.profiles) ? (file.profiles as unknown[]) : [];
			for (const candidate of profiles) {
				if (!isRecord(candidate) || typeof candidate.name !== "string") {
					warnings.push("config.profiles: entry without a name ignored");
					continue;
				}
				const entry = candidate as unknown as AutobioProfileEntry;
				if (!profileMatches(entry, options.cwd, options.modelId)) continue;
				Object.assign(config, sanitizeConfigPatch(entry.config, `config.profiles[${entry.name}]`, warnings));
				matchedProfile = entry.name;
				sources.push(`profile:${entry.name}`);
				break;
			}
		}
	}

	const workspacePath = findWorkspaceConfig(options.cwd);
	if (workspacePath) {
		const workspace = readJsonFile(workspacePath, "workspace", warnings);
		if (workspace !== undefined) {
			// Either a bare config patch or a `{ version: 1, default }` file.
			const patch = isRecord(workspace) && "version" in workspace ? workspace.default : workspace;
			Object.assign(config, sanitizeConfigPatch(patch, "workspace", warnings));
			sources.push(`workspace:${workspacePath}`);
		}
	}

	const session = options.sessionEntry;
	if (session) {
		Object.assign(config, sanitizeConfigPatch(session.overrides, "session.overrides", warnings));
		if (typeof session.enabled === "boolean") config.enabled = session.enabled;
		if (session.agentProfile === null) delete config.agentProfile;
		else if (session.agentProfile) config.agentProfile = session.agentProfile.path;
		sources.push("session");
	}

	return { config, sources, matchedProfile, warnings };
}

/**
 * Budget geometry for one context window. `fixedOverheadTokens` is everything outside the message
 * list (system prompt, tool schemas, bound profile). Head and Tail targets shrink proportionally on
 * windows too small for the configured absolute sizes.
 */
export function computeEffectiveBudgets(
	config: AutobioProfileConfig,
	windowTokens: number,
	fixedOverheadTokens: number,
	nonFoldableTokens = 0,
): EffectiveBudgets {
	const window = Number.isFinite(windowTokens) ? Math.max(0, Math.floor(windowTokens)) : 0;
	const fixed = Math.max(0, Math.floor(fixedOverheadTokens));
	const nonFoldable = Number.isFinite(nonFoldableTokens) ? Math.max(0, Math.floor(nonFoldableTokens)) : 0;
	const configured = config.budgetTokens === undefined ? window : Math.floor(config.budgetTokens);
	const effectiveBudget = window > 0 ? Math.min(configured, window) : configured;

	const softThresholdTokens = Math.floor(effectiveBudget * config.softThresholdRatio);
	const autoThresholdTokens = Math.max(softThresholdTokens, Math.floor(effectiveBudget * config.autoThresholdRatio));
	const hardThresholdTokens = Math.max(autoThresholdTokens, Math.floor(effectiveBudget * config.hardThresholdRatio));
	// A target at or above the trigger would make every fold a no-op that re-triggers.
	const targetTokens = Math.min(Math.floor(effectiveBudget * config.targetRatio), softThresholdTokens);

	const headConvTargetTokens = Math.min(
		Math.floor(config.headConversationTokens),
		Math.floor(effectiveBudget * HEAD_CONVERSATION_MAX_SHARE),
	);
	const messageAllowance = Math.max(0, targetTokens - fixed - headConvTargetTokens - nonFoldable);
	const tailTargetTokens = Math.min(
		Math.floor(config.tailTokens),
		Math.floor(effectiveBudget * TAIL_MAX_SHARE),
		Math.floor(messageAllowance * TAIL_MAX_SHARE_OF_MESSAGE_ALLOWANCE),
	);
	const middleBudgetTokens = Math.max(config.minSummaryTokens, messageAllowance - tailTargetTokens);

	return {
		windowTokens: window,
		effectiveBudget,
		fixedOverheadTokens: fixed,
		headConvTargetTokens,
		tailTargetTokens,
		middleBudgetTokens,
		softThresholdTokens,
		autoThresholdTokens,
		hardThresholdTokens,
		targetTokens,
	};
}

/**
 * Minimum fraction of `localCompiledTokens` that must be missing from the provider-anchored total
 * (`localCompiledTokens - compiledTokens`) before the bridge raw-Middle escape hatch activates.
 * Eliminates false triggers from normal tokenizer-vs-provider drift on non-bridge providers.
 */
export const RAW_SHEDDING_MIN_RATIO = 0.2;

/**
 * Minimum unfolded raw Middle tokens required before local raw occupancy alone triggers folding
 * behind a downstream bridge that trims older tool-result bodies. Prevents per-turn thrashing when
 * a large locked Head, Middle, or Tail pushes `localCompiledTokens` over threshold while unfolded
 * Middle is still small.
 */
export function rawMiddleAutoFoldFloor(
	budgets: EffectiveBudgets,
	config: Pick<AutobioProfileConfig, "minSummaryTokens" | "maxInputTokensPerPass">,
): number {
	const halfHeadroom = Math.floor(Math.max(0, budgets.autoThresholdTokens - budgets.targetTokens) * 0.5);
	return Math.max(config.minSummaryTokens * 2, Math.min(config.maxInputTokensPerPass, halfHeadroom));
}

/**
 * Whether unfolded raw Middle turns have grown large enough behind a materially trimming downstream
 * bridge to warrant folding based on local tokenizer occupancy while the provider-anchored estimate
 * stays below `thresholdTokens`. Requires positive evidence of downstream shedding: the gap between
 * local and provider-anchored totals must be at least `RAW_SHEDDING_MIN_RATIO` (20%) of local
 * compiled tokens AND at least `rawMiddleAutoFoldFloor`.
 */
export function shouldFoldUnfoldedRaw(params: {
	tokenSource: ContextTokenSource;
	compiledTokens: number;
	localCompiledTokens: number;
	unfoldedMiddleTurnsCount: number;
	unfoldedMiddleTokens: number;
	budgets: EffectiveBudgets;
	config: Pick<AutobioProfileConfig, "minSummaryTokens" | "maxInputTokensPerPass">;
	thresholdTokens: number;
}): boolean {
	if (params.tokenSource !== "provider-anchored") return false;
	if (params.unfoldedMiddleTurnsCount <= 0) return false;
	if (params.localCompiledTokens < params.thresholdTokens) return false;
	const floor = rawMiddleAutoFoldFloor(params.budgets, params.config);
	if (params.unfoldedMiddleTokens < floor) return false;
	const omittedTokens = params.localCompiledTokens - params.compiledTokens;
	return omittedTokens >= floor && omittedTokens >= params.localCompiledTokens * RAW_SHEDDING_MIN_RATIO;
}

/**
 * Transports that keep the conversation server-side, where a folded view cannot govern what the
 * model remembers: agy ACP and Cursor hold native conversations, GitLab Duo resumes a live workflow
 * from tool-action responses, and Devin threads turns through a server `cascadeId`.
 */
const UNSUPPORTED_APIS: Record<string, true> = {
	"antigravity-acp": true,
	"cursor-agent": true,
	"gitlab-duo-agent": true,
	"devin-agent": true,
};
const UNSUPPORTED_PROVIDERS: Record<string, true> = {
	"antigravity-cli": true,
	cursor: true,
	"gitlab-duo-agent": true,
	devin: true,
};

export function checkTransportSupport(model: Pick<Model, "api" | "provider"> | null | undefined): TransportSupport {
	if (!model) return { supported: false, reason: "no active model" };
	if (Object.hasOwn(UNSUPPORTED_APIS, model.api) || Object.hasOwn(UNSUPPORTED_PROVIDERS, model.provider)) {
		return {
			supported: false,
			reason: `transport "${model.provider}" (${model.api}) keeps its own server-side conversation state, which omp-autobio cannot fold`,
		};
	}
	return { supported: true };
}

export function formatModelKey(model: Pick<Model, "provider" | "id">): string {
	return `${model.provider}/${model.id}`;
}

export { omitsQuotedThinking };

/**
 * Reasoning options for tool-less side calls (folds and scouts).
 * Caller-pinned effort wins; otherwise reasoning-capable models get `disableReasoning: true` so
 * utility calls do not spend their output cap on high-effort chain-of-thought. Skip the flag only
 * when a `lowest-effort` OpenAI-compatible endpoint has no declared effort ladder (which pi-ai
 * rejects with ConfigurationError).
 */
export function sideCallReasoningOptions(
	model: Model,
	explicitReasoning?: SimpleStreamOptions["reasoning"],
): Pick<SimpleStreamOptions, "reasoning" | "disableReasoning"> {
	if (explicitReasoning !== undefined) return { reasoning: explicitReasoning };
	if (!model.reasoning) return {};
	const rawCompat: unknown = "compat" in model ? model.compat : undefined;
	const compat = isRecord(rawCompat) ? rawCompat : undefined;
	const efforts = model.thinking?.efforts;
	if (
		compat?.reasoningDisableMode === "lowest-effort" &&
		compat.supportsReasoningEffort === true &&
		compat.omitReasoningEffort !== true &&
		(!efforts || efforts.length === 0)
	) {
		return {};
	}
	return { disableReasoning: true };
}

/**
 * Effective reasoning effort `pi-ai`'s `streamSimple` will dispatch for a side call after applying
 * `withoutUnverifiedThinking` and `normalizeMandatoryReasoningOptions` (`thinking.requiresEffort`
 * without `suppressWhenOff` clamps `disableReasoning: true` to `defaultSupportedEffort(model)`).
 */
export function effectiveSideCallReasoning(
	model: Model,
	explicitReasoning?: SimpleStreamOptions["reasoning"],
): SimpleStreamOptions["reasoning"] | undefined {
	const opts = sideCallReasoningOptions(model, explicitReasoning);
	const effortRequested = opts.reasoning !== undefined && !opts.disableReasoning;
	const effectiveModel = effortRequested ? model : withoutUnverifiedThinking(model);
	if (!effectiveModel.reasoning) return undefined;
	if (effortRequested) return opts.reasoning;
	if (!effectiveModel.thinking?.requiresEffort || effectiveModel.thinking.suppressWhenOff) return undefined;
	return defaultSupportedEffort(effectiveModel);
}

/**
 * Output `maxTokens` passed to `completeSimple` for a side call whose visible reply needs
 * `visibleReserve` tokens. Reasoning models receive `reasoningHeadroom`, bounded by `model.maxTokens`
 * and the remaining wire window, unless `pi-ai` will already inflate `maxTokens` with a thinking budget.
 *
 * In `pi-ai`'s `streamSimple`, `anthropic-messages`, `google-generative-ai`, `google-vertex`, and
 * `bedrock-converse-stream` (`anthropic-adaptive`) inflate `maxTokens` when an effective reasoning
 * effort survives normalization — either because the caller pinned `explicitReasoning` or because a
 * mandatory-effort model (`thinking.requiresEffort` with `!thinking.suppressWhenOff`, e.g. Gemini 3+)
 * clamps `disableReasoning: true` to its lowest supported effort. When reasoning stays off on the wire
 * (including Claude adaptive-only `between_tools` / `effort: "low"` and `suppressWhenOff` models),
 * `pi-ai` forwards `maxTokens` uninflated, so `sideCallWireMaxTokens` grants `reasoningHeadroom`.
 */
export function sideCallWireMaxTokens(
	model: Model,
	visibleReserve: number,
	inputTokens: number,
	wireLimit: number,
	reasoningHeadroom: number,
	explicitReasoning?: SimpleStreamOptions["reasoning"],
): number {
	const modelCap = model.maxTokens && model.maxTokens > 0 ? model.maxTokens : Number.POSITIVE_INFINITY;
	const base = Math.min(visibleReserve, modelCap);
	if (!model.reasoning) return base;
	const effectiveReasoning = effectiveSideCallReasoning(model, explicitReasoning);
	const piAiInflatesThinkingBudget =
		effectiveReasoning !== undefined &&
		(model.api === "anthropic-messages" ||
			model.api === "google-generative-ai" ||
			model.api === "google-vertex" ||
			(model.api === "bedrock-converse-stream" && model.thinking?.mode === "anthropic-adaptive"));
	if (piAiInflatesThinkingBudget) return base;
	const remainingWindow = Math.max(base, wireLimit - inputTokens);
	return Math.min(base + reasoningHeadroom, modelCap, remainingWindow);
}
