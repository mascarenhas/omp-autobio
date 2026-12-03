// `/autobio` operator command and the one-line status widget.

import { homedir } from "node:os";
import { isAbsolute, join, resolve } from "node:path";
import type { ThinkingLevel } from "@oh-my-pi/pi-agent-core";
import type { ExtensionAPI, ExtensionCommandContext, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import { renderMemorySegmentText } from "./align.ts";
import { checkTransportSupport } from "./config.ts";
import { CONFIG_ENTRY_TYPE, EXTENSION_NAME } from "./env.ts";
import type { AutobioRuntime } from "./index.ts";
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
	enable: "Turn autobiographical context on for this session",
	disable: "Turn it off for this session",
	inspect: "List memory segments, or show one: inspect [id]",
	config: "Effective configuration and its sources",
	"reset-state": "Drop all memory segments from the active view (raw history is untouched)",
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
};

type Level = "info" | "warning" | "error";

function compactTokens(tokens: number): string {
	if (tokens >= 1_000_000) return `${(tokens / 1_000_000).toFixed(1)}M`;
	if (tokens >= 1_000) return `${Math.round(tokens / 1_000)}k`;
	return String(Math.round(tokens));
}

/** `autobio[vega]: H 12k · M 24k (3 segs) · T 62k / 512k (19%) [folding...]` */
export function formatWidgetLine(status: RuntimeStatusSnapshot): string {
	const name = status.agentProfile ? `[${status.agentProfile.name}]` : "";
	if (!status.enabled) return `autobio${name}: off`;
	if (!status.active) return `autobio${name}: inactive (${status.inactiveReason ?? "unknown reason"})`;
	const budget = status.budgets?.effectiveBudget ?? 0;
	const percent = budget > 0 ? Math.round((status.compiledTokens / budget) * 100) : 0;
	// Turns not folded yet are still verbatim, so the widget counts them with the Tail.
	const verbatim = status.tailTokens + status.unfoldedMiddleTokens;
	const tags = [
		status.foldingInFlight ? "[folding...]" : "",
		status.unfitReason ? "[unfit]" : "",
		status.secretsPaused ? "[secrets-paused]" : "",
		status.agentProfile?.pendingCreation ? "[profile pending]" : "",
		status.lastError ? "[fold error]" : "",
	].filter(Boolean);
	const segments = `${status.segmentCount} seg${status.segmentCount === 1 ? "" : "s"}`;
	return `autobio${name}: H ${compactTokens(status.headTokens)} · M ${compactTokens(status.middleTokens)} (${segments}) · T ${compactTokens(verbatim)} / ${compactTokens(budget)} (${percent}%)${tags.length ? ` ${tags.join(" ")}` : ""}`;
}

function report(ctx: ExtensionContext, text: string, level: Level = "info"): void {
	if (ctx.hasUI) ctx.ui.notify(text, level);
	// Text print mode answers on stdout; JSON and RPC keep stdout for their own protocol.
	else (ctx.mode === "print" && level === "info" ? process.stdout : process.stderr).write(`${text}\n`);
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

function statusReport(runtime: AutobioRuntime, ctx: ExtensionContext): string {
	const status = runtime.status(ctx);
	const measured = runtime.measure(ctx);
	const lines = [
		`${EXTENSION_NAME}: ${status.active ? "active" : status.enabled ? `inactive (${status.inactiveReason})` : "disabled"}`,
		`model: ${status.modelId ?? "none"}${status.transport.supported ? "" : ` (unsupported: ${status.transport.reason})`}`,
	];
	const profile = status.agentProfile;
	lines.push(
		profile
			? `profile: ${profile.name} at ${profile.path} (${profile.loaded ? `~${profile.tokens} tokens` : "pending: not written yet"})`
			: "profile: none bound",
	);
	if (measured && status.budgets) {
		const { budgets, plan } = measured;
		const percent = budgets.effectiveBudget > 0 ? Math.round((status.compiledTokens / budgets.effectiveBudget) * 100) : 0;
		lines.push(
			`context: ~${status.compiledTokens} of ${budgets.effectiveBudget} tokens (${percent}%); soft ${budgets.softThresholdTokens}, auto ${budgets.autoThresholdTokens}, hard ${budgets.hardThresholdTokens}`,
			`  head: ~${status.headTokens} tokens (system prompt, tools, profile${plan.headTurns.length ? `, ${plan.headTurns.length} locked turn(s)` : ""})`,
			`  middle: ${status.segmentCount} segment(s), ~${status.middleTokens} tokens (budget ${budgets.middleBudgetTokens}); ${plan.unfoldedMiddleTurns.length} turn(s) not folded yet, ~${status.unfoldedMiddleTokens} tokens`,
			`  tail: ${plan.tailTurns.length} verbatim turn(s), ~${status.tailTokens} tokens (target ${budgets.tailTargetTokens})`,
		);
		const stats = measured.snapshot.state.stats;
		lines.push(
			`fold: ${status.foldingInFlight ? "in flight" : runtime.fold.hasStaged ? "completed, takes effect at the next prompt boundary" : "idle"}; ${stats.foldCount} fold(s), ${stats.halvingCount} condensation(s)${stats.lastFoldAt ? `, last ${new Date(stats.lastFoldAt).toISOString()} (~${stats.lastFoldTokensBefore} → ~${stats.lastFoldTokensAfter} tokens)` : ""}`,
		);
	}
	lines.push(
		`suppression: ${status.suppression.settingsOverridden.length} host setting(s) overridden, ${status.suppression.suppressedCompactions} native compaction(s) vetoed, ${status.suppression.scrubbedProviderPayloads} provider payload(s) scrubbed`,
	);
	if (status.secretsPaused) lines.push("secrets: host secret obfuscation is enabled; folding and scouts are paused");
	if (status.unfitReason) lines.push(`unfit: ${status.unfitReason}`);
	if (status.lastError) lines.push(`last fold error: ${status.lastError}`);
	lines.push(`config sources: ${runtime.resolved.sources.join(", ")}`);
	return lines.join("\n");
}

function profileReport(profile: LoadedAgentProfile): string {
	return `name: ${profile.name}\npath: ${profile.path}\ndescription: ${profile.description}\ncontentHash: ${profile.contentHash}\ntokens: ~${profile.estimatedTokens}\n\n${profile.body}`;
}

function inspectReport(runtime: AutobioRuntime, ctx: ExtensionContext, id: string | undefined): { text: string; level: Level } {
	const segments = runtime.snapshot(ctx).state.segments;
	if (!id) {
		if (segments.length === 0) return { text: "No memory segments yet.", level: "info" };
		const rows = segments.map(
			s =>
				`${s.id} · L${s.level} · turns ${s.startTurn}–${s.endTurn} · ~${s.rawTokens} → ~${s.summaryTokens} tokens · ${s.authoredByModel}${s.toolsUsed.length ? ` · tools: ${s.toolsUsed.join(", ")}` : ""}`,
		);
		return { text: rows.join("\n"), level: "info" };
	}
	const segment = segments.find(s => s.id === id);
	if (!segment) return { text: `No memory segment "${id}". Known: ${segments.map(s => s.id).join(", ") || "none"}.`, level: "warning" };
	const provenance = [
		`entries ${segment.startEntryId}..${segment.endEntryId}`,
		`authored by ${segment.authoredByModel}${segment.servedModel ? ` (served by ${segment.servedModel})` : ""}`,
		`created ${new Date(segment.createdAt).toISOString()}`,
		segment.childIds?.length ? `condensed from ${segment.childIds.join(", ")}` : "",
	].filter(Boolean);
	return { text: `${renderMemorySegmentText(segment)}\n\n(${provenance.join("; ")})`, level: "info" };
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
		report(
			ctx,
			profiles.length
				? `Agent profiles:\n${profiles.map(p => `  ${p.name}: ${p.description} (${p.path})`).join("\n")}\nStart one with /autobio start <name>.`
				: "No agent profiles found. Create one from this session with /autobio migrate <name>.",
		);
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
	await runtime.updateSessionConfig(ctx, { enabled: true, agentProfile: ref });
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
	await runtime.updateSessionConfig(ctx, { enabled: true, agentProfile: ref });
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
		case "status":
			report(ctx, statusReport(runtime, ctx));
			break;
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
			await runtime.updateSessionConfig(ctx, { agentProfile: null });
			report(ctx, "Profile detached; the Foundation Head drops it at the next prompt.");
			break;
		case "profile": {
			const ref = runtime.profileRef;
			const profile = runtime.loadProfile(ctx);
			if (!ref) report(ctx, "No profile is bound to this session. Bind one with /autobio attach <name> or /autobio migrate <name>.");
			else if (!profile) report(ctx, `Profile "${ref.name}" at ${ref.path} is pending: it has not been written yet.`, "warning");
			else report(ctx, profileReport(profile));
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
			report(ctx, describeFoldResult(outcome.result, outcome.deferred), failed ? "warning" : "info");
			break;
		}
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
			const { text, level } = inspectReport(runtime, ctx, args.positional[0]);
			report(ctx, text, level);
			break;
		}
		case "config": {
			const { config, sources, matchedProfile, warnings } = runtime.resolved;
			report(
				ctx,
				`${JSON.stringify(config, null, 2)}\nsources: ${sources.join(", ")}${matchedProfile ? `\nmatched profile: ${matchedProfile}` : ""}${warnings.length ? `\nwarnings:\n${warnings.map(w => `  ${w}`).join("\n")}` : ""}`,
			);
			break;
		}
		case "reset-state": {
			const count = runtime.snapshot(ctx).state.segments.length;
			runtime.resetState(ctx);
			runtime.refreshWidget(ctx);
			report(ctx, `Dropped ${count} memory segment(s) from the active view. Raw history is untouched and will be sent verbatim until the next fold.`, "warning");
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
