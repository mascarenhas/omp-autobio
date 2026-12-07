// The six agent-facing `autobio_*` tools. All register `defaultInactive` + `essential`; the runtime
// admits them only while autobiographical context is active in the session.

import type { ExtensionAPI, ExtensionContext, ToolDefinition } from "@oh-my-pi/pi-coding-agent";
import { formatMissingArchivesWarning } from "./archive.ts";
import { countTokensExact, isProviderRefusalErrorText } from "./branch.ts";
import { checkTransportSupport, omitsQuotedThinking } from "./config.ts";
import type { AutobioRuntime } from "./index.ts";
import { AgentProfileError, loadAgentProfile, readRawProfileHash, writeAgentProfile } from "./profile.ts";
import { formatTimelineReport, readBranchPage, runParallelMemoryScouts, searchBranchRecordsAsync } from "./retrieval.ts";
import type { FoldResult, LoadedAgentProfile } from "./types.ts";

export const OWNED_TOOL_NAMES = [
	"autobio_profile",
	"autobio_timeline",
	"autobio_search",
	"autobio_read",
	"autobio_scout",
	"autobio_fold",
] as const;

export type OwnedToolName = (typeof OWNED_TOOL_NAMES)[number];

/** Largest share of the effective budget one core identity profile may occupy. */
export const PROFILE_BUDGET_CEILING = 0.35;

const OMIT_UNUSED = " Omit unused optional arguments; use null if your tool-call format requires a value.";

const DESCRIPTIONS: Record<OwnedToolName, string> = {
	autobio_profile:
		'Read or rewrite your core identity profile, the slow-changing document in your Foundation Head. action:"read" returns path, contentHash, description and body. action:"write" replaces the body: pass body (Markdown, no frontmatter), optionally description, and expectedHash (the contentHash of your latest read; omit only when the file does not exist yet). Identity only: values, voice, principles, lasting relationships; never a log or task list. A write takes effect at the start of your next prompt. See skill://autobio.' +
		OMIT_UNUSED,
	autobio_timeline:
		"Map of your context: Foundation Head and profile size, every autobiographical memory segment with its turn range and tools, turns not yet folded, the verbatim Tail, and budget and suppression status.",
	autobio_search:
		"Search the raw, verbatim history of this session (including turns already folded into memory segments). query is plain text, or a regular expression with regex:true. Returns entryId, turn, timestamp, role, covering segmentId and a snippet per hit; read the full text with autobio_read." +
		OMIT_UNUSED,
	autobio_read:
		"Read raw history verbatim, paginated. Select by segmentId (everything a memory segment covers), fromEntryId/toEntryId, or fromTurn/toTurn. Pass the returned cursor, with the same selection, to continue; a cursor can point inside one very long entry." +
		OMIT_UNUSED,
	autobio_scout:
		"Ask fast read-only scouts to trawl raw history in parallel for a plain-language query. Returns findings as entryId plus a verbatim quote (unverifiable quotes are dropped) and states which slices were covered. Use when you know what you are looking for but not the words; confirm load-bearing details with autobio_read." +
		OMIT_UNUSED,
	autobio_fold:
		"Fold the turns between your memory segments and the verbatim Tail into first-person autobiographical memory, at a natural pause. note is a message to your future self; it stays in the Tail and is never shown to the model writing the memory. force:true folds below the soft threshold. tailTokens shrinks the verbatim Tail for this fold only (0 keeps just the current turn) and also folds below the soft threshold. The new memory takes effect when the current turn ends." +
		OMIT_UNUSED,
};

interface ToolResult {
	content: { type: "text"; text: string }[];
	details: Record<string, unknown>;
	isError?: boolean;
	useless?: boolean;
}

type OwnedTool = ToolDefinition<ToolDefinition["parameters"], Record<string, unknown>>;

function ok(text: string, details: Record<string, unknown> = {}, useless = false): ToolResult {
	return { content: [{ type: "text", text }], details, ...(useless ? { useless } : {}) };
}

function fail(error: string, details: Record<string, unknown> = {}): ToolResult {
	return { content: [{ type: "text", text: error }], details: { ...details, error }, isError: true };
}

interface ProfileParams {
	action: "read" | "write";
	body?: string;
	description?: string;
	expectedHash?: string;
}

interface SearchParams {
	query: string;
	regex?: boolean;
	caseSensitive?: boolean;
	role?: string;
	fromTurn?: number;
	toTurn?: number;
	limit?: number;
}

interface RangeParams {
	segmentId?: string;
	fromTurn?: number;
	toTurn?: number;
}

interface ReadParams extends RangeParams {
	fromEntryId?: string;
	toEntryId?: string;
	cursor?: string;
	maxChars?: number;
}

interface ScoutParams extends RangeParams {
	query: string;
	scouts?: number;
}

interface FoldParams {
	note?: string;
	force?: boolean;
	tailTokens?: number;
}

/** Enables or disables exactly the owned tools, leaving every other active tool as the user set it. */
export async function syncOwnedTools(pi: ExtensionAPI, enable: boolean): Promise<void> {
	const active = pi.getActiveTools();
	const owned = new Set<string>(OWNED_TOOL_NAMES);
	const next = enable
		? [...active, ...OWNED_TOOL_NAMES.filter(name => !active.includes(name))]
		: active.filter(name => !owned.has(name));
	if (next.length !== active.length) await pi.setActiveTools(next);
}

/** One-paragraph outcome of a fold for the tool result and the `/autobio fold` report. */
export function describeFoldResult(result: FoldResult, deferred: boolean, options?: { forModel?: boolean }): string {
	if (result.status !== "folded") {
		const reason = options?.forModel
			? (result.modelReason ??
				(isProviderRefusalErrorText(result.reason)
					? "fold request was refused by the provider (see /autobio status for operator diagnostics)"
					: result.reason))
			: result.reason;
		return `Fold ${result.status}: ${reason}`;
	}
	const added = (result.addedSegments ?? []).map(s => `${s.id} (turns ${s.startTurn}–${s.endTurn})`).join(", ");
	const wire = result.wireTokensBefore !== undefined ? ` (provider-anchored ~${result.wireTokensBefore})` : "";
	const size =
		result.tokensBefore !== undefined && result.tokensAfter !== undefined
			? ` Local messages: ~${result.tokensBefore} → ~${result.tokensAfter} tokens${wire}.`
			: "";
	const halved = result.halvingSteps ? ` Condensed older memory in ${result.halvingSteps} step(s).` : "";
	const when = deferred ? " The new memory takes effect when the current turn ends." : "";
	return `Folded into ${added || "memory"}.${size}${halved}${when}${result.reason ? ` ${result.reason}` : ""}`;
}

async function profileOp(runtime: AutobioRuntime, ctx: ExtensionContext, p: ProfileParams): Promise<ToolResult> {
	const ref = runtime.profileRef;
	if (!ref) return fail("No core identity profile is bound to this session. The operator binds one with /autobio attach or /autobio migrate.");
	let existing: LoadedAgentProfile | undefined;
	/** Hash of an unparseable bound file the operator authorized replacing. */
	let replaceableHash: string | undefined;
	try {
		existing = loadAgentProfile(ref);
	} catch (error) {
		if (!(error instanceof AgentProfileError)) throw error;
		// An unparseable file need not be a profile at all: nothing of it is ever returned, and
		// replacing it takes the operator's `/autobio migrate --overwrite` for exactly these bytes.
		const authorized = runtime.malformedOverwriteHash(ctx);
		if (!authorized || authorized !== readRawProfileHash(ref.path)) {
			return fail(
				`The file at ${ref.path} is not a valid agent profile, and replacing it is not authorized. The operator can repair it, or run /autobio migrate ${ref.name} --path ${ref.path} --overwrite.`,
				{ path: ref.path, malformed: true },
			);
		}
		replaceableHash = authorized;
	}
	const readOnly = runtime.config.profileReadOnly;
	if (p.action === "read") {
		if (replaceableHash) {
			return ok(
				`The file at ${ref.path} is not a valid agent profile; its content is not shown. The operator authorized replacing it: write with expectedHash ${replaceableHash}.`,
				{ name: ref.name, path: ref.path, malformed: true, contentHash: replaceableHash, readOnly },
			);
		}
		if (!existing) {
			return ok(
				`Profile "${ref.name}" is bound to ${ref.path} but has not been written yet.${readOnly ? " This session's profile is read-only." : ' Create it with action "write" and no expectedHash.'}`,
				{ name: ref.name, path: ref.path, exists: false, readOnly },
			);
		}
		const readOnlyLine = readOnly ? "\nreadOnly: true (inherited; writes are disabled in this session)" : "";
		return ok(
			`name: ${existing.name}\npath: ${existing.path}\ncontentHash: ${existing.contentHash}\ndescription: ${existing.description}\ntokens: ~${existing.estimatedTokens}${readOnlyLine}\n\n${existing.body}`,
			{
				name: existing.name,
				path: existing.path,
				exists: true,
				contentHash: existing.contentHash,
				tokens: existing.estimatedTokens,
				readOnly,
			},
		);
	}
	if (readOnly) {
		return fail(
			`Core identity profile "${ref.name}" is read-only in this session (inherited from a parent session). Writes are disabled to protect the parent's identity file; use /autobio attach or /autobio detach to switch profiles.`,
			{ name: ref.name, path: ref.path, readOnly: true },
		);
	}
	const body = p.body?.trim();
	if (!body) return fail('action "write" needs a non-empty body.');
	const budgets = runtime.measure(ctx)?.budgets;
	if (!budgets) return fail("No active model: the profile budget ceiling cannot be checked, so nothing was written.");
	const ceiling = Math.floor(budgets.effectiveBudget * PROFILE_BUDGET_CEILING);
	// The ceiling is a real bound, so it is counted with the model's tokenizer, not estimated.
	const tokens = countTokensExact(body, ctx.model);
	if (tokens > ceiling) {
		return fail(
			`The body is ${tokens} tokens; a profile may use at most ${ceiling} (${PROFILE_BUDGET_CEILING * 100}% of the ${budgets.effectiveBudget}-token budget). Distill it: identity, not history.`,
			{ tokens, ceiling },
		);
	}
	const onDiskHash = existing?.contentHash ?? replaceableHash;
	if (onDiskHash && !p.expectedHash) {
		return fail(`A file already exists at ${ref.path}. Read it first and pass its contentHash as expectedHash.`, { contentHash: onDiskHash });
	}
	if (!onDiskHash && p.expectedHash) {
		return fail(`No profile file exists at ${ref.path}; omit expectedHash to create it.`);
	}
	if (replaceableHash && p.expectedHash !== replaceableHash) {
		return fail(`expectedHash does not match the file the operator authorized replacing at ${ref.path}. Read again and pass the contentHash it returns.`);
	}
	try {
		const written = writeAgentProfile(ref, {
			description: p.description ?? (existing ? undefined : `${ref.name}: persistent agent core identity`),
			identityBody: body,
			existing,
			// A replacement is pinned to the hash the operator authorized, checked again under the
			// write lock; a value supplied by the caller is never what the bytes are compared against.
			expectedContentHash: replaceableHash ?? (existing ? p.expectedHash : null),
		});
		// One write per authorization, whatever it replaced.
		runtime.clearMalformedOverwrite();
		runtime.refreshWidget(ctx);
		return ok(
			`Profile "${written.name}" written to ${written.path} (~${written.estimatedTokens} tokens, contentHash ${written.contentHash}). It becomes your Foundation Head at the start of your next prompt.`,
			{ name: written.name, path: written.path, contentHash: written.contentHash, tokens: written.estimatedTokens },
		);
	} catch (error) {
		if (!(error instanceof AgentProfileError)) throw error;
		const hint =
			error.code === "conflict" || error.code === "exists"
				? " The file changed since your read: read it again, merge, and retry with the new contentHash."
				: "";
		return fail(`Profile not written (${error.code}): ${error.message}.${hint}`, { code: error.code });
	}
}

async function searchOp(
	runtime: AutobioRuntime,
	ctx: ExtensionContext,
	p: SearchParams,
	signal: AbortSignal | undefined,
): Promise<ToolResult> {
	const { snapshot, missingArchives } = await runtime.retrievalSnapshot(ctx, {
		fromTurn: p.fromTurn,
		toTurn: p.toTurn,
	});
	const { query, ...options } = p;
	const warnPrefix = missingArchives.length > 0 ? `${formatMissingArchivesWarning(missingArchives)}\n\n` : "";
	// Regular expressions run off the main thread with a hard deadline: a bad pattern cannot freeze the session.
	const omitThinking = omitsQuotedThinking(ctx.model);
	const found = await searchBranchRecordsAsync(snapshot, snapshot.state, query, { ...options, omitThinking, signal });
	if (found.error) return fail(`${warnPrefix}${found.error}`);
	if (found.hits.length === 0) {
		return ok(
			`${warnPrefix}No matches in ${snapshot.records.length} raw entries.`,
			{ totalMatches: 0, ...(omitThinking ? { cotFiltered: true } : {}), ...(missingArchives.length > 0 ? { missingArchives } : {}) },
			missingArchives.length === 0,
		);
	}
	const lines = found.hits.map(
		hit =>
			`${hit.entryId} · turn ${hit.turn} · ${new Date(hit.timestamp).toISOString()} · ${hit.role}${hit.segmentId ? ` · ${hit.segmentId}` : " · verbatim"}${hit.matchCount > 1 ? ` · ${hit.matchCount} matches` : ""}\n  ${hit.snippet}`,
	);
	const more = found.truncated ? `\n(${found.totalMatches} matches in total; narrow the query or raise limit.)` : "";
	return ok(`${warnPrefix}${lines.join("\n")}${more}`, {
		totalMatches: found.totalMatches,
		truncated: found.truncated,
		hits: found.hits,
		...(omitThinking ? { cotFiltered: true } : {}),
		...(missingArchives.length > 0 ? { missingArchives } : {}),
	});
}

async function readOp(runtime: AutobioRuntime, ctx: ExtensionContext, p: ReadParams): Promise<ToolResult> {
	const { snapshot, missingArchives } = await runtime.retrievalSnapshot(ctx, {
		segmentId: p.segmentId,
		fromTurn: p.fromTurn,
		toTurn: p.toTurn,
		fromEntryId: p.fromEntryId,
		toEntryId: p.toEntryId,
	});
	const warnPrefix = missingArchives.length > 0 ? `${formatMissingArchivesWarning(missingArchives)}\n\n` : "";
	const omitThinking = omitsQuotedThinking(ctx.model);
	const page = readBranchPage(snapshot, { ...p, omitThinking });
	if (page.error) return fail(`${warnPrefix}${page.error}`);
	const footer = page.done ? "(end of selection)" : `(more: pass cursor "${page.nextCursor}" with the same selection)`;
	return ok(`${warnPrefix}${page.text}\n\n${footer}`, {
		entries: page.entries,
		nextCursor: page.nextCursor,
		done: page.done,
		...(omitThinking ? { cotFiltered: true } : {}),
		...(missingArchives.length > 0 ? { missingArchives } : {}),
	});
}

async function scoutOp(
	runtime: AutobioRuntime,
	ctx: ExtensionContext,
	p: ScoutParams,
	signal: AbortSignal | undefined,
): Promise<ToolResult> {
	if (runtime.secretsEnabled()) {
		return fail("Scouts are unavailable: host secret obfuscation is enabled and raw history cannot be sent to a side model safely. Use autobio_search and autobio_read.");
	}
	const configured = runtime.config.scoutModel;
	const model = [configured ? ctx.models.resolve(configured) : undefined, ctx.models.resolve("@smol"), ctx.model].find(
		candidate => candidate && checkTransportSupport(candidate).supported,
	);
	if (!model) return fail("No usable scout model: neither scoutModel, @smol, nor the active model is available on a supported transport.");
	const sessionId = ctx.sessionManager.getSessionId();
	const { snapshot, missingArchives } = await runtime.retrievalSnapshot(ctx, {
		segmentId: p.segmentId,
		fromTurn: p.fromTurn,
		toTurn: p.toTurn,
	});
	const warnPrefix = missingArchives.length > 0 ? `${formatMissingArchivesWarning(missingArchives)}\n\n` : "";
	const scoutCotFiltered = omitsQuotedThinking(model) || omitsQuotedThinking(ctx.model);
	const report = await runParallelMemoryScouts(snapshot, {
		query: p.query,
		model,
		readerModel: ctx.model,
		apiKey: ctx.modelRegistry.resolver(model, sessionId),
		sessionId,
		isSecretsEnabled: () => runtime.secretsEnabled(),
		maxScouts: p.scouts ?? runtime.config.maxScouts,
		fromTurn: p.fromTurn,
		toTurn: p.toTurn,
		segmentId: p.segmentId,
		signal,
		completeFn: runtime.deps.complete,
	});
	if (report.status === "blocked" || report.status === "error") {
		const safeReason =
			report.reason && isProviderRefusalErrorText(report.reason)
				? "scout request was refused by the provider"
				: (report.reason ?? "no reason given");
		return fail(`${warnPrefix}Scouts ${report.status}: ${safeReason}`, {
			report,
			...(missingArchives.length > 0 ? { missingArchives } : {}),
		});
	}
	const findings = report.findings.map(
		f =>
			`${f.entryId} · turn ${f.turn} · ${f.role}${f.segmentId ? ` · ${f.segmentId}` : " · verbatim"}\n  "${f.quote}"\n  ${f.relevance}`,
	);
	const coverage = `${report.scoutsRun - report.scoutsFailed}/${report.scoutsRun} scouts succeeded on ${report.modelKey}; scanned ${report.coverage.recordsScanned}/${report.coverage.recordsTotal} entries${report.coverage.truncatedEntries ? ` (${report.coverage.truncatedEntries} truncated)` : ""}; ${report.droppedUnverified} unverifiable finding(s) dropped.`;
	const partial = report.status === "partial" ? `\nPARTIAL COVERAGE: ${report.reason ?? "some slices failed"}. Rerun on the missing turns or use autobio_search.` : "";
	return ok(
		`${warnPrefix}${findings.length ? findings.join("\n") : "No findings."}\n\n${coverage}${partial}`,
		{ report, ...(scoutCotFiltered ? { cotFiltered: true } : {}), ...(missingArchives.length > 0 ? { missingArchives } : {}) },
		findings.length === 0 && !partial && missingArchives.length === 0,
	);
}

async function foldOp(
	runtime: AutobioRuntime,
	ctx: ExtensionContext,
	p: FoldParams,
	signal: AbortSignal | undefined,
): Promise<ToolResult> {
	const outcome = await runtime.requestFold(ctx, { force: p.force, note: p.note, tailTokens: p.tailTokens, signal });
	const { result } = outcome;
	const text = describeFoldResult(result, outcome.deferred, { forModel: true });
	const details = {
		status: result.status,
		reason: result.reason,
		segments: (result.addedSegments ?? []).map(s => s.id),
		tokensBefore: result.tokensBefore,
		tokensAfter: result.tokensAfter,
		...(result.wireTokensBefore !== undefined ? { wireTokensBefore: result.wireTokensBefore } : {}),
		deferred: outcome.deferred,
	};
	if (result.status === "folded" || result.status === "noop") {
		const note = p.note ? `\nNote to your future self (kept verbatim in the Tail): ${p.note}` : "";
		return ok(`${text}${note}`, details);
	}
	return fail(text, details);
}

export function registerAutobioTools(pi: ExtensionAPI, runtime: AutobioRuntime): void {
	const z = pi.zod;
	// One concrete wire type per field; null and blank mean "not given".
	const text = z
		.string()
		.nullable()
		.transform(value => (value?.trim() ? value : undefined))
		.optional();
	const bool = z
		.boolean()
		.nullable()
		.transform(value => value ?? undefined)
		.optional();
	// Zero means "not given" for these counts and positions.
	const int = z
		.number()
		.int()
		.min(0)
		.nullable()
		.transform(value => value || undefined)
		.optional();
	const range = {
		segmentId: text.describe('Memory segment id, e.g. "L1-003"'),
		fromTurn: int.describe("First turn (1-based, inclusive)"),
		toTurn: int.describe("Last turn (inclusive)"),
	};

	const define = <P>(
		name: OwnedToolName,
		parameters: unknown,
		approval: OwnedTool["approval"],
		op: (ctx: ExtensionContext, params: P, signal: AbortSignal | undefined) => ToolResult | Promise<ToolResult>,
	): void => {
		pi.registerTool({
			name,
			label: name,
			description: DESCRIPTIONS[name],
			// pi.zod schemas are accepted at runtime; the SDK's generic TSchema does not model them.
			parameters: parameters as OwnedTool["parameters"],
			loadMode: "essential",
			defaultInactive: true,
			approval,
			execute: async (_toolCallId, params, signal, _onUpdate, ctx) => {
				const refusal = runtime.enter(ctx);
				if (refusal) return fail(`Autobiographical context is not active in this session: ${refusal}`);
				return op(ctx, (params ?? {}) as P, signal);
			},
		} satisfies OwnedTool);
	};

	define<ProfileParams>(
		"autobio_profile",
		z.object({
			action: z.enum(["read", "write"]).describe("read the profile, or replace its body"),
			body: text.describe("write: the complete new identity document (Markdown, no frontmatter)"),
			description: text.describe("write: one-line description for the frontmatter (kept when omitted)"),
			expectedHash: text.describe("write: contentHash from your latest read; omit only when the file does not exist yet"),
		}),
		args => ((args as { action?: unknown } | undefined)?.action === "write" ? "write" : "read"),
		(ctx, params) => profileOp(runtime, ctx, params),
	);
	define<Record<string, never>>("autobio_timeline", z.object({}), "read", ctx => {
		const measured = runtime.measure(ctx);
		runtime.refreshWidget(ctx);
		return ok(
			formatTimelineReport(runtime.snapshot(ctx), {
				budgets: measured?.budgets,
				status: runtime.status(ctx),
				model: ctx.model,
			}),
		);
	});
	define<SearchParams>(
		"autobio_search",
		z.object({
			query: z.string().describe("Text to find, or a regular expression with regex:true"),
			regex: bool.describe("Treat query as a regular expression"),
			caseSensitive: bool.describe("Match case (default false)"),
			role: z
				.enum(["any", "user", "assistant", "toolResult"])
				.transform(value => (value === "any" ? undefined : value))
				.optional()
				.describe("Only entries with this role"),
			fromTurn: range.fromTurn,
			toTurn: range.toTurn,
			limit: int.describe("At most this many hits (default 20, cap 100)"),
		}),
		"read",
		(ctx, params, signal) => searchOp(runtime, ctx, params, signal),
	);
	define<ReadParams>(
		"autobio_read",
		z.object({
			...range,
			fromEntryId: text.describe("First entry id (inclusive)"),
			toEntryId: text.describe("Last entry id (inclusive)"),
			cursor: text.describe("Cursor returned by the previous page"),
			maxChars: int.describe("Page size in characters (default 12000, cap 40000)"),
		}),
		"read",
		(ctx, params) => readOp(runtime, ctx, params),
	);
	define<ScoutParams>(
		"autobio_scout",
		z.object({
			query: z.string().describe("What to look for, in plain language"),
			scouts: int.describe("Parallel scouts, 1 to 8 (default from configuration, normally 4)"),
			...range,
		}),
		"read",
		(ctx, params, signal) => scoutOp(runtime, ctx, params, signal),
	);
	define<FoldParams>(
		"autobio_fold",
		z.object({
			note: text.describe("Message to your future self; stays in the Tail, never shown to the memory writer"),
			force: bool.describe("Fold even below the soft threshold"),
			// Zero is a real value here (keep only the current turn verbatim), so only null means "not given".
			tailTokens: z
				.number()
				.int()
				.min(0)
				.nullable()
				.transform(value => value ?? undefined)
				.optional()
				.describe("Verbatim Tail size in tokens for this fold only, at most the configured Tail; 0 keeps just the current turn"),
		}),
		"write",
		(ctx, params, signal) => foldOp(runtime, ctx, params, signal),
	);
}
