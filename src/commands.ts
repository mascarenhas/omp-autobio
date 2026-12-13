// `/autobio` operator command and the one-line status widget.

import { lstatSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import { isAbsolute, join, resolve } from "node:path";
import type { ThinkingLevel } from "@oh-my-pi/pi-agent-core";
import type { ExtensionAPI, ExtensionCommandContext, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import { renderMemorySegmentText } from "./align.ts";
import { type BranchEntryLike, countArchivedTurns } from "./branch.ts";
import { checkTransportSupport } from "./config.ts";
import { CONFIG_ENTRY_TYPE, EXTENSION_NAME } from "./env.ts";
import type { AutobioRuntime } from "./index.ts";
import { buildRolledOverSession, cleanupUnadoptedRollover, writeRolledOverSessionFile } from "./rollover.ts";
import {
	buildMigrationPrompt,
	defaultProfilePath,
	discoverAgentProfiles,
	isValidProfileName,
	loadAgentProfile,
	readRawProfileHash,
	resolveAgentDir,
	resolveAgentProfileRef,
} from "./profile.ts";
import { describeFoldResult } from "./tools.ts";
import type { AgentProfileRef, AutobioSessionConfigEntry, LoadedAgentProfile, RuntimeStatusSnapshot } from "./types.ts";

const SUBCOMMANDS: Record<string, string> = {
	status: "Regions, budget, profile, suppression and fold state",
	start: "New session bound to a profile: start [name|path]",
	migrate: "Bind a new profile here and ask the agent to write it: migrate <name> [--project] [--path <file>] [--overwrite]",
	attach: "Bind an existing profile to this session: attach <name|path>",
	detach: "Unbind the profile from this session",
	profile: "Show the bound core identity profile",
	fold: "Fold now: fold [--force] [--tail <tokens>]",
	"unlock-head": "Fold locked opening Head turns into Middle and unlock headEndEntryId without touching existing memories",
	roll: "Archive folded history into a lean new session while keeping memories & search: roll [--fold] [--force] [--tail <tokens>]",
	enable: "Turn autobiographical context on for this session",
	disable: "Turn it off for this session",
	inspect: "List memory segments, or show one: inspect [id]",
	config: "Effective configuration and its sources",
	"reset-state": "Drop live memory segments from the active view (pass --drop-archived to also drop rolled-over segments)",
};

const THINKING_LEVELS: Record<string, true> = {
	inherit: true,
	off: true,
	minimal: true,
	low: true,
	medium: true,
	high: true,
	xhigh: true,
	max: true,
	persistent: true,
};

type Level = "info" | "warning" | "error";

function compactTokens(tokens: number): string {
	if (tokens >= 1_000_000) return `${(tokens / 1_000_000).toFixed(1)}M`;
	if (tokens >= 1_000) return `${Math.round(tokens / 1_000)}k`;
	return String(Math.round(tokens));
}

function formatWidgetLabel(profileName: string | undefined, viewedAgentId: string | undefined): string {
	const agent = viewedAgentId?.trim();
	if (!agent) return profileName ? `[${profileName}]` : "";
	if (!profileName || agent === profileName || agent.endsWith(`~${profileName}`)) return `[${agent}]`;
	return `[${agent} · ${profileName}]`;
}

/** `autobio[vega]: H 27k · M 7k (3 segs) · T 62k · 96k/600k (16%) [+1 staged]` */
export function formatWidgetLine(status: RuntimeStatusSnapshot, options?: { agentId?: string }): string {
	const name = formatWidgetLabel(status.agentProfile?.name, options?.agentId);
	if (!status.enabled) return `autobio${name}: off`;
	if (!status.active) return `autobio${name}: inactive (${status.inactiveReason ?? "unknown reason"})`;
	const budget = status.budgets?.effectiveBudget ?? 0;
	const percent = budget > 0 ? Math.round((status.compiledTokens / budget) * 100) : 0;
	// Reconcile H + (C) + (P) + M + T consistently with status/timeline:
	// - Show C when an active pre-Autobio native compaction summary is present.
	// - Show P when pinned fold-barrier turns (`autobio-pin`) are present.
	// - When total >= H + C + P + M, T is the exact residual (wire-implied verbatim when provider-anchored,
	//   or post-scrub verbatim under the local tokenizer).
	// - When local static estimates (H + C + P + M) exceed the provider total, disclose T as local rather
	//   than clamping to 0 and pretending H + M + 0 equals a smaller total.
	const compaction = status.compactionSummaryTokens ?? 0;
	const pinned = status.pinnedTokens ?? 0;
	const rawVerbatim = status.tailTokens + status.unfoldedMiddleTokens + (status.retainedVerbatimTokens ?? 0);
	const residual = status.compiledTokens - status.headTokens - compaction - pinned - status.middleTokens;
	const hasMeasured = Boolean(status.budgets || status.compiledTokens > 0);
	const tailDisplay = !hasMeasured
		? compactTokens(rawVerbatim)
		: residual >= 0
			? compactTokens(residual)
			: `~${compactTokens(rawVerbatim)} (local)`;
	const compactionPart = compaction > 0 ? ` · C ${compactTokens(compaction)}` : "";
	const pinnedPart = pinned > 0 ? ` · P ${compactTokens(pinned)}` : "";
	const stagedTag = status.stagedFold
		? status.stagedFold.halvingSteps > 0 && status.stagedFold.netSegmentDelta <= 0
			? "[condensed staged]"
			: status.stagedFold.netSegmentDelta > 0
				? `[+${status.stagedFold.netSegmentDelta} staged]`
				: "[fold staged]"
		: "";
	const tags = [
		status.foldingInFlight ? "[folding...]" : "",
		!status.foldingInFlight ? stagedTag : "",
		status.unfitReason ? "[unfit]" : "",
		status.secretsPaused ? "[secrets-paused]" : "",
		status.agentProfile?.pendingCreation ? "[profile pending]" : "",
		status.lastError ? "[fold error]" : "",
		status.lastFailOpenReason ? "[fail-open]" : "",
	].filter(Boolean);
	const segments = `${status.segmentCount} seg${status.segmentCount === 1 ? "" : "s"}`;
	const totalPrefix = status.tokenSource === "provider-anchored" ? "" : "~";
	return `autobio${name}: H ${compactTokens(status.headTokens)}${compactionPart}${pinnedPart} · M ${compactTokens(status.middleTokens)} (${segments}) · T ${tailDisplay} · ${totalPrefix}${compactTokens(status.compiledTokens)}/${compactTokens(budget)} (${percent}%)${tags.length ? ` ${tags.join(" ")}` : ""}`;
}

function report(ctx: ExtensionContext, text: string, level: Level = "info"): void {
	if (ctx.hasUI) ctx.ui.notify(text, level);
	// Text print mode answers on stdout; JSON and RPC keep stdout for their own protocol.
	else (ctx.mode === "print" && level === "info" ? process.stdout : process.stderr).write(`${text}\n`);
}

/**
 * Renders a readable multi-line report as a persistent conversation card excluded from LLM context
 * in UI modes (TUI and Tern), so it never vanishes like a toast and never enters the model prompt.
 * In print/JSON modes, writes plain text to stdout/stderr.
 */
function reportBlock(
	pi: ExtensionAPI,
	ctx: ExtensionContext,
	customType: string,
	plainText: string,
	markdown: string = plainText,
	level: Level = "info",
): void {
	// Persistent conversation cards belong to interactive TUI/Tern mode (`ctx.mode === "tui"`); RPC keeps stderr per contract.
	if (ctx.hasUI && ctx.mode === "tui") {
		pi.sendMessage(
			{
				customType,
				content: markdown,
				display: true,
				excludeFromContext: true,
				details: { level },
			},
			{ triggerTurn: false },
		);
		// While streaming, omp queues excludeFromContext rows until the turn finishes; notify briefly.
		if (!ctx.isIdle()) ctx.ui.notify(`${customType}: queued for transcript at turn end`, "info");
	} else {
		(ctx.mode === "print" && level === "info" ? process.stdout : process.stderr).write(`${plainText}\n`);
	}
}
/** Flags that take a value, as `--flag value` or `--flag=value`. */
const VALUE_FLAGS: Record<string, true> = { path: true, tail: true };

interface ParsedArgs {
	positional: string[];
	flags: Set<string>;
	values: Map<string, string>;
}

function parseArgs(raw: string): ParsedArgs {
	const parsed: ParsedArgs = { positional: [], flags: new Set(), values: new Map() };
	const words = raw.trim().split(/\s+/).filter(Boolean);
	for (let i = 0; i < words.length; i++) {
		const word = words[i]!;
		if (!word.startsWith("--")) {
			parsed.positional.push(word);
			continue;
		}
		const equals = word.indexOf("=");
		const name = word.slice(2, equals < 0 ? undefined : equals);
		if (!Object.hasOwn(VALUE_FLAGS, name)) parsed.flags.add(word.slice(2));
		else parsed.values.set(name, equals < 0 ? (words[++i] ?? "") : word.slice(equals + 1));
	}
	return parsed;
}

function formatStagedDetail(staged: NonNullable<RuntimeStatusSnapshot["stagedFold"]>): string {
	const ids = staged.segmentIds.length ? `: ${staged.segmentIds.join(", ")}` : "";
	const wire = staged.wireTokensBefore !== undefined ? `; provider-anchored ~${staged.wireTokensBefore}` : "";
	const size =
		staged.tokensBefore !== undefined && staged.tokensAfter !== undefined
			? `; local msg ~${staged.tokensBefore} → ~${staged.tokensAfter} tokens${wire}`
			: "";
	const summary =
		staged.halvingSteps > 0 && staged.netSegmentDelta <= 0
			? `${staged.halvingSteps} condensation(s), net ${staged.netSegmentDelta} segment(s)`
			: `+${staged.addedSegmentCount} segment(s)${staged.halvingSteps > 0 ? `, ${staged.halvingSteps} condensation(s)` : ""}`;
	return `staged (${summary}${ids}${size}; takes effect when the current turn ends, or sooner at the hard threshold)`;
}

function statusReport(runtime: AutobioRuntime, ctx: ExtensionContext): { plain: string; markdown: string } {
	const status = runtime.status(ctx);
	const measured = runtime.measure(ctx);
	const stateLabel = status.active ? "active" : status.enabled ? `inactive (${status.inactiveReason})` : "disabled";
	const modelLabel = `${status.modelId ?? "none"}${status.transport.supported ? "" : ` (unsupported: ${status.transport.reason})`}`;
	const profile = status.agentProfile;
	const profileLabel = profile
		? `${profile.name} at ${profile.path} (${profile.loaded ? `~${profile.tokens} tokens` : "pending: not written yet"}${profile.readOnly ? ", read-only" : ""})`
		: "none bound";
	const plain: string[] = [
		`${EXTENSION_NAME}: ${stateLabel}`,
		`model: ${modelLabel}`,
		`profile: ${profileLabel}`,
	];
	const md: string[] = [
		`- **${EXTENSION_NAME}:** ${stateLabel}`,
		`- **Model:** \`${modelLabel}\``,
		`- **Profile:** ${profileLabel}`,
	];

	if (measured && status.budgets) {
		const { budgets, plan } = measured;
		const percent = budgets.effectiveBudget > 0 ? Math.round((status.compiledTokens / budgets.effectiveBudget) * 100) : 0;
		const compactionSummaryTokens = measured.snapshot.compactionSummaryTokens;
		const pinnedTokens = status.pinnedTokens ?? plan.pinnedTokens;
		const scrubbedHeadTokens = measured.contextMeasurement.scrubbedHeadTokens;
		const scrubbedPinnedTokens = measured.contextMeasurement.scrubbedPinnedTokens;
		const scrubbedVerbatimTokens = measured.contextMeasurement.scrubbedVerbatimTokens;
		const rawVerbatim = status.unfoldedMiddleTokens + status.tailTokens + plan.retainedVerbatimTokens;
		const residual = status.compiledTokens - status.headTokens - pinnedTokens - status.middleTokens - compactionSummaryTokens;
		const contextTotal =
			status.tokenSource === "provider-anchored"
				? `${status.compiledTokens} of ${budgets.effectiveBudget} tokens (${percent}%, provider-anchored; tokenizer est ~${status.localCompiledTokens})`
				: `~${status.compiledTokens} of ${budgets.effectiveBudget} tokens (${percent}%, tokenizer estimate)`;
		const thresholds = `soft ${budgets.softThresholdTokens}, auto ${budgets.autoThresholdTokens}, hard ${budgets.hardThresholdTokens}`;
		const headScrubNote = scrubbedHeadTokens > 0 ? `; -${scrubbedHeadTokens} pre-change reasoning scrubbed` : "";
		const headLine = `~${status.headTokens} tokens (system prompt, tools, profile${plan.headTurns.length ? `, ${plan.headTurns.length} locked turn(s)` : ""}${headScrubNote})`;
		const pinnedScrubNote = scrubbedPinnedTokens > 0 ? `; -${scrubbedPinnedTokens} pre-change reasoning scrubbed` : "";
		const pinnedLine =
			plan.pinnedTurns.length > 0
				? `${plan.pinnedTurns.length} marker(s), ~${pinnedTokens} tokens (turns ${plan.pinnedTurns.map(t => t.turn).join(", ")}${pinnedScrubNote})`
				: "";
		const rawUnit = status.tokenSource === "provider-anchored" || scrubbedVerbatimTokens > 0 ? "raw tokens" : "tokens";
		const retainedNote =
			plan.retainedVerbatimTurns.length > 0
				? `; ${plan.retainedVerbatimTurns.length} retained pre-pin turn(s), ~${plan.retainedVerbatimTokens} ${rawUnit}`
				: "";
		const middleLine = `${status.segmentCount} segment(s), ~${status.middleTokens} tokens (budget ${budgets.middleBudgetTokens}); ${plan.unfoldedMiddleTurns.length} turn(s) not folded yet, ~${status.unfoldedMiddleTokens} ${rawUnit}${retainedNote}`;
		const staticParts = ["Head", ...(compactionSummaryTokens > 0 ? ["Compaction"] : []), ...(pinnedTokens > 0 ? ["Pinned"] : []), "Middle"];
		const staticLabel = staticParts.join("+");
		const verbatimNote =
			status.tokenSource === "provider-anchored"
				? residual < 0
					? `; provider total is ${Math.abs(residual)} tokens below local ${staticLabel} estimate`
					: residual !== rawVerbatim
						? `; wire-implied verbatim ~${residual} tokens`
						: ""
				: scrubbedVerbatimTokens > 0
					? `; post-scrub verbatim ~${Math.max(0, residual)} tokens (-${scrubbedVerbatimTokens} pre-change reasoning scrubbed)`
					: "";
		const tailLine = `${plan.tailTurns.length} verbatim turn(s), ~${status.tailTokens} ${rawUnit} (target ${budgets.tailTargetTokens})${verbatimNote}`;
		plain.push(
			`context: ${contextTotal}; ${thresholds}`,
			`  head: ${headLine}`,
			...(compactionSummaryTokens > 0 ? [`  prior compaction: ~${compactionSummaryTokens} tokens`] : []),
			...(pinnedLine ? [`  pinned: ${pinnedLine}`] : []),
			`  middle: ${middleLine}`,
			`  tail: ${tailLine}`,
		);
		md.push(
			`- **Context:** ${contextTotal} (${thresholds})`,
			`  - **Head:** ${headLine}`,
			...(compactionSummaryTokens > 0 ? [`  - **Prior compaction:** ~${compactionSummaryTokens} tokens`] : []),
			...(pinnedLine ? [`  - **Pinned:** ${pinnedLine}`] : []),
			`  - **Middle:** ${middleLine}`,
			`  - **Tail:** ${tailLine}`,
		);
		const stats = measured.snapshot.state.stats;
		const foldPhase = status.foldingInFlight
			? "in flight"
			: status.stagedFold
				? formatStagedDetail(status.stagedFold)
				: "idle";
		const lastFoldWire = stats.lastFoldWireTokensBefore !== undefined ? `; provider-anchored ~${stats.lastFoldWireTokensBefore}` : "";
		const foldLine = `${foldPhase}; ${stats.foldCount} fold(s), ${stats.halvingCount} condensation(s)${stats.lastFoldAt ? `, last ${new Date(stats.lastFoldAt).toISOString()} (local msg ~${stats.lastFoldTokensBefore} → ~${stats.lastFoldTokensAfter} tokens${lastFoldWire})` : ""}`;
		plain.push(`fold: ${foldLine}`);
		md.push(`- **Fold:** ${foldLine}`);
		const chain = measured.snapshot.state.archiveChain;
		if (chain && chain.length > 0) {
			const archivedTurns = countArchivedTurns(chain);
			const archiveLine = `${chain.length} rolled-over session(s), ${archivedTurns} archived turn(s) searchable via autobio_search/read/scout`;
			plain.push(`archives: ${archiveLine}`);
			md.push(`- **Archives:** ${archiveLine}`);
		}
	}

	const suppressionLine = `${status.suppression.settingsOverridden.length} host setting(s) overridden, ${status.suppression.suppressedCompactions} native compaction(s) vetoed, ${status.suppression.scrubbedProviderPayloads} provider payload(s) scrubbed`;
	plain.push(`suppression: ${suppressionLine}`);
	md.push(`- **Suppression:** ${suppressionLine}`);
	if (status.secretsPaused) {
		const msg = 'host secret obfuscation is active (secrets.enabled is not "off"); folding and scouts are paused';
		plain.push(`secrets: ${msg}`);
		md.push(`- **Secrets:** ${msg}`);
	}
	if (status.unfitReason) {
		plain.push(`unfit: ${status.unfitReason}`);
		md.push(`- **Unfit:** ${status.unfitReason}`);
	}
	if (status.lastError) {
		plain.push(`last fold error: ${status.lastError}`);
		md.push(`- **Last fold error:** ${status.lastError}`);
	}
	if (status.lastFailOpenReason) {
		plain.push(`fail-open: ${status.lastFailOpenReason}`);
		md.push(`- **Fail-open:** ${status.lastFailOpenReason}`);
	}
	const sourcesLine = runtime.resolved.sources.join(", ");
	plain.push(`config sources: ${sourcesLine}`);
	md.push(`- **Config sources:** ${sourcesLine}`);
	return { plain: plain.join("\n"), markdown: md.join("\n") };
}

function profileReport(profile: LoadedAgentProfile): { plain: string; markdown: string } {
	const plain = `name: ${profile.name}\npath: ${profile.path}\ndescription: ${profile.description}\ncontentHash: ${profile.contentHash}\ntokens: ~${profile.estimatedTokens}\n\n${profile.body}`;
	const markdown = [
		`- **Name:** \`${profile.name}\``,
		`- **Path:** \`${profile.path}\``,
		`- **Description:** ${profile.description}`,
		`- **Hash:** \`${profile.contentHash}\``,
		`- **Tokens:** ~${profile.estimatedTokens}`,
		"",
		"---",
		"",
		profile.body,
	].join("\n");
	return { plain, markdown };
}

function inspectReport(
	runtime: AutobioRuntime,
	ctx: ExtensionContext,
	id: string | undefined,
): { plain: string; markdown: string; level: Level; persistent: boolean } {
	const segments = runtime.snapshot(ctx).state.segments;
	if (!id) {
		if (segments.length === 0) return { plain: "No memory segments yet.", markdown: "No memory segments yet.", level: "info", persistent: true };
		const rows = segments.map(
			s =>
				`${s.id} · L${s.level} · turns ${s.startTurn}–${s.endTurn}${s.archived ? " · archived" : ""} · ~${s.rawTokens} → ~${s.summaryTokens} tokens · ${s.authoredByModel}${s.toolsUsed.length ? ` · tools: ${s.toolsUsed.join(", ")}` : ""}`,
		);
		return { plain: rows.join("\n"), markdown: rows.map(row => `- ${row}`).join("\n"), level: "info", persistent: true };
	}
	const segment = segments.find(s => s.id === id);
	if (!segment) {
		const msg = `No memory segment "${id}". Known: ${segments.map(s => s.id).join(", ") || "none"}.`;
		return { plain: msg, markdown: msg, level: "warning", persistent: false };
	}
	const provenance = [
		`entries ${segment.archivedStartEntryId ?? segment.startEntryId}..${segment.endEntryId}${segment.archived ? " (archived)" : ""}`,
		`authored by ${segment.authoredByModel}${segment.servedModel ? ` (served by ${segment.servedModel})` : ""}`,
		`created ${new Date(segment.createdAt).toISOString()}`,
		segment.childIds?.length ? `condensed from ${segment.childIds.join(", ")}` : "",
	].filter(Boolean);
	const body = `${renderMemorySegmentText(segment)}\n\n(${provenance.join("; ")})`;
	return { plain: body, markdown: body, level: "info", persistent: true };
}

function resolveTargetPath(spec: string, cwd: string): string {
	const expanded = spec === "~" || spec.startsWith("~/") ? join(homedir(), spec.slice(1)) : spec;
	return isAbsolute(expanded) ? resolve(expanded) : resolve(cwd, expanded);
}

/** Applies the profile's frontmatter `model` (first candidate that resolves and has credentials) and thinking level. */
async function applyProfileRuntime(pi: ExtensionAPI, ctx: ExtensionContext, profile: LoadedAgentProfile): Promise<string[]> {
	const notes: string[] = [];
	if (profile.model?.length) {
		let applied = false;
		for (const spec of profile.model) {
			const model = ctx.models.resolve(spec);
			if (!model || !checkTransportSupport(model).supported) continue;
			if (model === ctx.model || (await pi.setModel(model))) {
				applied = true;
				break;
			}
		}
		if (!applied) notes.push(`none of the profile's models (${profile.model.join(", ")}) is usable here; keeping the current model`);
	}
	const level = profile.thinkingLevel?.toLowerCase();
	if (level) {
		if (Object.hasOwn(THINKING_LEVELS, level)) pi.setThinkingLevel(level as ThinkingLevel);
		else notes.push(`unknown thinking level "${profile.thinkingLevel}" in the profile; keeping the current level`);
	}
	return notes;
}

async function start(pi: ExtensionAPI, runtime: AutobioRuntime, ctx: ExtensionCommandContext, spec: string | undefined): Promise<void> {
	const agentDir = resolveAgentDir(runtime.deps.env);
	if (!spec) {
		const profiles = discoverAgentProfiles(ctx.cwd, agentDir);
		const plain = profiles.length
			? `Agent profiles:\n${profiles.map(p => `  ${p.name}: ${p.description} (${p.path})`).join("\n")}\nStart one with /autobio start <name>.`
			: "No agent profiles found. Create one from this session with /autobio migrate <name>.";
		const markdown = profiles.length
			? `${profiles.map(p => `- **${p.name}:** ${p.description} (\`${p.path}\`)`).join("\n")}\n\nStart one with \`/autobio start <name>\`.`
			: plain;
		reportBlock(pi, ctx, "autobio-profiles", plain, markdown);
		return;
	}
	// Everything that can fail is checked before the session switch: a refused start changes nothing.
	const ref = resolveAgentProfileRef(spec, ctx.cwd, agentDir);
	const profile = ref && loadAgentProfile(ref);
	if (!ref || !profile) {
		report(ctx, `No readable agent profile "${spec}". List profiles with /autobio start, or create one with /autobio migrate <name>.`, "error");
		return;
	}
	let setupRan = false;
	let newSessionId: string | undefined;
	const entry: AutobioSessionConfigEntry = { version: 1, enabled: true, agentProfile: ref };
	const result = await ctx.newSession({
		setup: async manager => {
			manager.appendCustomEntry(CONFIG_ENTRY_TYPE, entry);
			await manager.setSessionName(ref.name, "user");
			await manager.ensureOnDisk();
			newSessionId = manager.getSessionId();
			setupRan = true;
		},
	});
	if (result.cancelled) {
		report(ctx, "Session start was cancelled; nothing changed.", "warning");
		return;
	}
	// A host without session control resolves `{ cancelled: false }` without ever running setup.
	if (!setupRan || ctx.sessionManager.getSessionId() !== newSessionId) {
		report(ctx, "This host did not open the new session; nothing was applied.", "error");
		return;
	}
	// omp fires session_switch before `setup` runs (and resets widgets after it), so the switch saw an
	// unconfigured session: bind explicitly now that the config entry exists.
	const notes = await applyProfileRuntime(pi, ctx, profile);
	await runtime.rehydrate(ctx);
	const inactive = runtime.active ? "" : ` Autobiographical context is inactive: ${runtime.inactiveReason}.`;
	report(
		ctx,
		`Started persistent session "${ref.name}" (~${profile.estimatedTokens}-token core identity profile).${inactive}${notes.length ? ` Note: ${notes.join("; ")}.` : ""}`,
		inactive || notes.length ? "warning" : "info",
	);
}

function formatBytes(bytes: number): string {
	if (bytes >= 1_000_000) return `${(bytes / 1_000_000).toFixed(1)} MB`;
	if (bytes >= 1_000) return `${Math.round(bytes / 1_000)} KB`;
	return `${bytes} B`;
}

function sameSessionPath(a: string | undefined, b: string | undefined): boolean {
	if (!a || !b) return false;
	if (a === b) return true;
	try {
		return realpathSync(a) === realpathSync(b);
	} catch {
		return resolve(a) === resolve(b);
	}
}

async function roll(pi: ExtensionAPI, runtime: AutobioRuntime, ctx: ExtensionCommandContext, args: ParsedArgs): Promise<void> {
	if (ctx.agent.kind !== "main") {
		report(ctx, "/autobio roll can only run in the main session.", "warning");
		return;
	}
	if (!runtime.config.enabled) {
		report(ctx, "Autobiographical context is disabled in this session; enable it before rolling over.", "warning");
		return;
	}
	if (!runtime.active) {
		report(
			ctx,
			`Cannot roll over while autobiographical context is inactive${runtime.inactiveReason ? `: ${runtime.inactiveReason}` : ""}.`,
			"warning",
		);
		return;
	}
	if (!ctx.isIdle()) {
		report(ctx, "Wait for the current turn to finish before running /autobio roll.", "warning");
		return;
	}
	const sourceSessionId = ctx.sessionManager.getSessionId();
	const rawSessionFile = ctx.sessionManager.getSessionFile();
	if (!rawSessionFile) {
		report(ctx, "Cannot roll over an in-memory session (no persisted session file).", "error");
		return;
	}
	let oldSessionFile = rawSessionFile;
	try {
		const st = lstatSync(rawSessionFile);
		if (st.isSymbolicLink() || !st.isFile()) {
			report(ctx, "Cannot roll over: current session path must be a regular file (not a symlink).", "error");
			return;
		}
		oldSessionFile = realpathSync(rawSessionFile);
	} catch {
		// Session may not be flushed to disk yet; re-validated immediately after ensureOnDisk/flush below.
	}
	const tail = args.values.get("tail");
	if (tail !== undefined && !/^\d+$/.test(tail)) {
		report(ctx, "usage: /autobio roll [--fold] [--force] [--tail <tokens>] (tokens: a non-negative integer)", "warning");
		return;
	}

	const checkStillSameSource = (expectedLeafId?: string | null): string | undefined => {
		if (ctx.sessionManager.getSessionId() !== sourceSessionId || !sameSessionPath(ctx.sessionManager.getSessionFile(), oldSessionFile)) {
			return "the active session changed while preparing rollover";
		}
		if (!runtime.active) {
			return `autobiographical context became inactive${runtime.inactiveReason ? ` (${runtime.inactiveReason})` : ""}`;
		}
		if (!ctx.isIdle()) {
			return "a new turn started while preparing rollover";
		}
		if (expectedLeafId !== undefined && ctx.sessionManager.getLeafId() !== expectedLeafId) {
			return "the session branch moved while flushing to disk";
		}
		return undefined;
	};

	// Settle any in-flight fold and publish any staged fold first so zero completed fold work is lost.
	const settled = await runtime.awaitInFlightFold();
	if (!settled) {
		report(ctx, "Rollover aborted: an in-flight fold did not finish in time; try again once folding completes.", "warning");
		return;
	}
	const driftAfterAwait = checkStillSameSource();
	if (driftAfterAwait) {
		report(ctx, `Rollover aborted because ${driftAfterAwait}.`, "warning");
		return;
	}
	runtime.publishStaged(ctx);

	if (args.flags.has("fold") || tail !== undefined) {
		const outcome = await runtime.requestFold(ctx, {
			force: true,
			tailTokens: tail === undefined ? undefined : Number(tail),
		});
		if (outcome.result.status !== "folded" && outcome.result.status !== "noop") {
			report(ctx, `Rollover aborted because the pre-rollover fold did not complete: ${describeFoldResult(outcome.result, outcome.deferred)}`, "warning");
			return;
		}
		const driftAfterFold = checkStillSameSource();
		if (driftAfterFold) {
			report(ctx, `Rollover aborted because ${driftAfterFold}.`, "warning");
			return;
		}
		runtime.publishStaged(ctx);
	}

	// Flush pending source-session writes to disk BEFORE capturing the final snapshot and linking
	// `oldSessionFile` into `archiveChain`, fencing the leaf ID across the async flush.
	const leafBeforeFlush = ctx.sessionManager.getLeafId();
	const sm = ctx.sessionManager as unknown as {
		ensureOnDisk?: () => Promise<void>;
		flush?: () => Promise<void>;
		getSamplingOverrides?: () => unknown;
	};
	try {
		await sm.ensureOnDisk?.();
		await sm.flush?.();
	} catch (error) {
		report(ctx, `Rollover aborted because the current session could not be flushed to disk: ${error instanceof Error ? error.message : String(error)}`, "error");
		return;
	}
	const driftAfterFlush = checkStillSameSource(leafBeforeFlush);
	if (driftAfterFlush) {
		report(ctx, `Rollover aborted because ${driftAfterFlush}.`, "warning");
		return;
	}
	try {
		const st = lstatSync(oldSessionFile);
		if (st.isSymbolicLink() || !st.isFile()) {
			report(ctx, "Cannot roll over: current session path must be a regular file (not a symlink).", "error");
			return;
		}
		oldSessionFile = realpathSync(oldSessionFile);
	} catch (error) {
		report(ctx, `Cannot roll over: source session file is unavailable (${error instanceof Error ? error.message : String(error)}).`, "error");
		return;
	}

	const branch = ctx.sessionManager.getBranch() as unknown as BranchEntryLike[];
	const snapshot = runtime.snapshot(ctx);
	const liveSegments = snapshot.state.segments.filter(segment => !segment.archived);
	const hasNonActiveTrim = snapshot.activeStartIndex > 0;
	if (liveSegments.length === 0 && !hasNonActiveTrim && !args.flags.has("force")) {
		report(
			ctx,
			"Nothing to trim yet: no folded live segments on this branch. Run /autobio fold first, or pass /autobio roll --fold (or --force).",
			"warning",
		);
		return;
	}

	const header = ctx.sessionManager.getHeader();
	let built: ReturnType<typeof buildRolledOverSession>;
	let sizes: { oldBytes: number; newBytes: number; copiedArtifactsDir?: string };
	try {
		built = buildRolledOverSession({
			sessionId: sourceSessionId,
			sessionFile: oldSessionFile,
			cwd: header?.cwd ?? ctx.cwd,
			title: header?.title ?? ctx.sessionManager.getSessionName(),
			titleSource: header?.titleSource,
			additionalDirectories: header?.additionalDirectories,
			branch,
			snapshot,
			samplingOverrides: sm.getSamplingOverrides?.(),
			now: runtime.deps.now,
		});
		sizes = writeRolledOverSessionFile(built);
	} catch (error) {
		report(ctx, `Rollover failed while preparing the new session: ${error instanceof Error ? error.message : String(error)}`, "error");
		return;
	}

	// `ctx.switchSession` in omp 19.4.6 commits the session switch BEFORE awaiting transcript UI reload
	// (`extension-ui-controller.ts:477-486`). Always check whether the host adopted `built.newSessionFile`
	// on BOTH normal return and thrown error — NEVER unlink an already-adopted active journal!
	let switchResult: { cancelled: boolean } | undefined;
	let switchError: unknown;
	try {
		switchResult = await ctx.switchSession(built.newSessionFile);
	} catch (error) {
		switchError = error;
	}
	const adopted =
		ctx.sessionManager.getSessionId() === built.newSessionId ||
		sameSessionPath(ctx.sessionManager.getSessionFile(), built.newSessionFile);
	if (!adopted) {
		cleanupUnadoptedRollover(built.newSessionFile, sizes.copiedArtifactsDir);
		if (switchError !== undefined) {
			report(ctx, `Rollover failed while switching sessions: ${switchError instanceof Error ? switchError.message : String(switchError)}`, "error");
		} else {
			report(
				ctx,
				switchResult?.cancelled
					? "Session rollover was cancelled; nothing changed."
					: "Host did not switch to the rolled-over session; nothing changed.",
				"warning",
			);
		}
		return;
	}

	await runtime.rehydrate(ctx);
	if (switchError !== undefined) {
		report(
			ctx,
			`Switched to rolled-over session ${built.newSessionId}, but host transcript reload failed: ${switchError instanceof Error ? switchError.message : String(switchError)}. The new session is active and intact.`,
			"warning",
		);
		return;
	}

	const s = built.stats;
	const sizeSummary = sizes.oldBytes > 0 ? `${formatBytes(sizes.oldBytes)} → ${formatBytes(sizes.newBytes)}` : formatBytes(sizes.newBytes);
	const plain = [
		`Rolled over to lean session ${built.newSessionId} (${s.oldEntryCount} → ${s.newEntryCount} entries, ${sizeSummary}).`,
		`Kept ${s.keptTurnCount} verbatim turn(s) and ${s.segmentCount} memory segment(s); archive chain now spans ${s.totalArchivedTurns} turn(s) across ${s.archiveCount} file(s).`,
		`Previous session preserved untouched at ${oldSessionFile}.`,
	].join("\n");
	const markdown = [
		`- **Rolled over:** \`${built.newSessionId}\` (${s.oldEntryCount} → ${s.newEntryCount} entries, ${sizeSummary})`,
		`- **Preserved:** ${s.keptTurnCount} verbatim turn(s), ${s.segmentCount} memory segment(s)`,
		`- **Archive chain:** ${s.totalArchivedTurns} archived turn(s) across ${s.archiveCount} file(s) (searchable via \`autobio_search\` / \`autobio_read\` / \`autobio_scout\`)`,
		`- **Previous session:** \`${oldSessionFile}\` (untouched; linked via \`parentSession\`)`,
	].join("\n");
	reportBlock(pi, ctx, "autobio-roll", plain, markdown);
}

async function migrate(pi: ExtensionAPI, runtime: AutobioRuntime, ctx: ExtensionCommandContext, args: ParsedArgs): Promise<void> {
	const name = args.positional[0];
	if (!name || !isValidProfileName(name)) {
		report(ctx, "usage: /autobio migrate <name> [--project] [--path <file>] [--overwrite] (letters, digits, . _ -; not main or sub)", "warning");
		return;
	}
	const target = args.values.get("path");
	const path = target
		? resolveTargetPath(target, ctx.cwd)
		: defaultProfilePath(name, { cwd: ctx.cwd, project: args.flags.has("project"), agentDir: resolveAgentDir(runtime.deps.env) });
	const ref: AgentProfileRef = { name, path };
	let existing: "none" | "profile" | "unparseable";
	try {
		existing = loadAgentProfile(ref) ? "profile" : "none";
	} catch {
		existing = "unparseable";
	}
	if (existing !== "none" && !args.flags.has("overwrite")) {
		report(ctx, `${path} already exists. Bind it with /autobio attach ${name}, or pass --overwrite to let the agent rewrite it.`, "error");
		return;
	}
	const transport = checkTransportSupport(ctx.model);
	if (!transport.supported) {
		report(ctx, `Cannot migrate on this model: ${transport.reason}.`, "error");
		return;
	}
	await runtime.updateSessionConfig(ctx, { enabled: true, agentProfile: ref, overrides: { profileReadOnly: false } });
	let prompt = buildMigrationPrompt(ref);
	if (existing === "profile") {
		prompt += '\n\nA profile already exists at that path: read it first (action "read") and pass its contentHash as expectedHash when you write.';
	} else if (existing === "unparseable") {
		// The file is not a profile, so the agent is never shown it. This command is the operator's
		// consent to replace exactly these bytes; the grant lapses on any rebind and after one write.
		const contentHash = readRawProfileHash(path);
		if (contentHash) runtime.authorizeMalformedOverwrite(ctx, path, contentHash);
		prompt +=
			'\n\nThe file now at that path is not a valid agent profile, and the operator authorized replacing it. Its content is not shown to you: call autobio_profile with action "read" to get its contentHash, then pass that as expectedHash when you write.';
	}
	// followUp: a tool batch in flight finishes first.
	pi.sendUserMessage(prompt, { deliverAs: "followUp" }).catch((error: unknown) => {
		report(ctx, `The migration prompt was not delivered: ${error instanceof Error ? error.message : String(error)}`, "error");
	});
	report(ctx, `Migrating this session to persistent agent "${name}". The profile at ${path} is pending until the agent writes it.`);
}

async function attach(runtime: AutobioRuntime, ctx: ExtensionCommandContext, spec: string | undefined): Promise<void> {
	if (!spec) {
		report(ctx, "usage: /autobio attach <name|path>", "warning");
		return;
	}
	const ref = resolveAgentProfileRef(spec, ctx.cwd, resolveAgentDir(runtime.deps.env));
	if (!ref) {
		report(ctx, `No readable agent profile "${spec}".`, "error");
		return;
	}
	await runtime.updateSessionConfig(ctx, { enabled: true, agentProfile: ref, overrides: { profileReadOnly: false } });
	report(
		ctx,
		`Profile "${ref.name}" is bound to this session; it joins the Foundation Head at the next prompt.${runtime.active ? "" : ` Autobiographical context is inactive: ${runtime.inactiveReason}.`}`,
		runtime.active ? "info" : "warning",
	);
}

async function run(pi: ExtensionAPI, runtime: AutobioRuntime, raw: string, ctx: ExtensionCommandContext): Promise<void> {
	const args = parseArgs(raw);
	const subcommand = args.positional.shift() ?? "status";
	runtime.enter(ctx);
	switch (subcommand) {
		case "status": {
			const { plain, markdown } = statusReport(runtime, ctx);
			runtime.refreshWidget(ctx);
			reportBlock(pi, ctx, "autobio-status", plain, markdown);
			break;
		}
		case "start":
			await start(pi, runtime, ctx, args.positional[0]);
			break;
		case "migrate":
			await migrate(pi, runtime, ctx, args);
			break;
		case "attach":
			await attach(runtime, ctx, args.positional[0]);
			break;
		case "detach":
			if (!runtime.profileRef) {
				report(ctx, "No profile is bound to this session.");
				break;
			}
			await runtime.updateSessionConfig(ctx, { agentProfile: null, overrides: { profileReadOnly: false } });
			report(ctx, "Profile detached; the Foundation Head drops it at the next prompt.");
			break;
		case "profile": {
			const ref = runtime.profileRef;
			const profile = runtime.loadProfile(ctx);
			if (!ref) report(ctx, "No profile is bound to this session. Bind one with /autobio attach <name> or /autobio migrate <name>.");
			else if (!profile) report(ctx, `Profile "${ref.name}" at ${ref.path} is pending: it has not been written yet.`, "warning");
			else {
				const { plain, markdown } = profileReport(profile);
				reportBlock(pi, ctx, "autobio-profile", plain, markdown);
			}
			break;
		}
		case "fold": {
			const tail = args.values.get("tail");
			if (tail !== undefined && !/^\d+$/.test(tail)) {
				report(ctx, "usage: /autobio fold [--force] [--tail <tokens>] (tokens: a non-negative integer)", "warning");
				break;
			}
			const outcome = await runtime.requestFold(ctx, {
				force: args.flags.has("force"),
				tailTokens: tail === undefined ? undefined : Number(tail),
			});
			const failed = outcome.result.status !== "folded" && outcome.result.status !== "noop";
			const text = describeFoldResult(outcome.result, outcome.deferred);
			reportBlock(pi, ctx, "autobio-fold", text, text, failed ? "warning" : "info");
			break;
		}
		case "unlock-head": {
			if (args.positional.length > 0 || args.flags.size > 0 || args.values.size > 0) {
				report(ctx, "usage: /autobio unlock-head (takes no arguments)", "warning");
				break;
			}
			const outcome = await runtime.requestUnlockHead(ctx);
			const failed = outcome.result.status !== "folded" && outcome.result.status !== "noop";
			let text = describeFoldResult(outcome.result, outcome.deferred);
			if (outcome.result.status === "folded" && runtime.config.headConversationTokens > 0) {
				text += ` Note: headConversationTokens is still configured to ${runtime.config.headConversationTokens}; set it to 0 in config if you do not want a future /autobio reset-state to lock opening turns again.`;
			}
			reportBlock(pi, ctx, "autobio-fold", text, text, failed ? "warning" : "info");
			break;
		}
		case "roll":
			await roll(pi, runtime, ctx, args);
			break;
		case "enable":
			await runtime.updateSessionConfig(ctx, { enabled: true });
			report(
				ctx,
				runtime.active
					? "Autobiographical context is on: native compaction is suppressed and folds are automatic."
					: `Enabled, but inactive: ${runtime.inactiveReason}.`,
				runtime.active ? "info" : "warning",
			);
			break;
		case "disable":
			await runtime.updateSessionConfig(ctx, { enabled: false });
			report(ctx, "Autobiographical context is off for this session; host settings are restored and memory segments stay on the branch.");
			break;
		case "inspect": {
			const { plain, markdown, level, persistent } = inspectReport(runtime, ctx, args.positional[0]);
			if (persistent) reportBlock(pi, ctx, "autobio-inspect", plain, markdown, level);
			else report(ctx, plain, level);
			break;
		}
		case "config": {
			const { config, sources, matchedProfile, warnings } = runtime.resolved;
			const json = JSON.stringify(config, null, 2);
			const plain = `${json}\nsources: ${sources.join(", ")}${matchedProfile ? `\nmatched profile: ${matchedProfile}` : ""}${warnings.length ? `\nwarnings:\n${warnings.map(w => `  ${w}`).join("\n")}` : ""}`;
			const md = [
				"```json",
				json,
				"```",
				`- **Sources:** ${sources.join(", ")}`,
				...(matchedProfile ? [`- **Matched profile:** \`${matchedProfile}\``] : []),
				...(warnings.length ? ["- **Warnings:**", ...warnings.map(w => `  - ${w}`)] : []),
			].join("\n");
			reportBlock(pi, ctx, "autobio-config", plain, md);
			break;
		}
		case "reset-state": {
			const dropArchived = args.flags.has("drop-archived");
			const { dropped, keptArchived } = runtime.resetState(ctx, { dropArchived });
			runtime.refreshWidget(ctx);
			const archiveNote =
				keptArchived > 0
					? ` Kept ${keptArchived} archived segment(s) from prior rolled-over session(s) (pass --drop-archived to drop them too); archive chain remains searchable.`
					: "";
			report(ctx, `Dropped ${dropped} memory segment(s) from the active view. Raw history is untouched.${archiveNote}`, "warning");
			break;
		}
		default:
			report(ctx, `Unknown subcommand "${subcommand}". /autobio ${Object.keys(SUBCOMMANDS).join(" | ")}`, "warning");
	}
}

export function registerAutobioCommands(pi: ExtensionAPI, runtime: AutobioRuntime): void {
	pi.registerCommand("autobio", {
		description: "Autobiographical context: status, profiles, folds, and session memory",
		getArgumentCompletions: prefix => {
			if (prefix.includes(" ")) return null;
			const matches = Object.entries(SUBCOMMANDS).filter(([name]) => name.startsWith(prefix));
			return matches.length ? matches.map(([name, description]) => ({ value: name, label: name, description })) : null;
		},
		handler: (args, ctx) => run(pi, runtime, args, ctx),
	});
}
