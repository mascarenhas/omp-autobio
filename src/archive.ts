// Lazy, lineage-authorized, fail-explicit archive reader for `/autobio roll` session chains.
//
// Normal turns and `compileContextView` NEVER touch disk archives: rolled-over sessions carry their
// compiled `FoldSegment` summaries in `omp-autobio:state`. Only on-demand verbatim retrieval
// (`autobio_search`, `autobio_read`, `autobio_scout`) opens archived `.jsonl` files—and only those
// archives that are authorized by the live session's trusted `parentSession` lineage and overlap
// the requested turn range.

import { closeSync, lstatSync, openSync, readdirSync, readSync, realpathSync, statSync } from "node:fs";
import { dirname, isAbsolute, join } from "node:path";
import { findSessionFiles } from "@oh-my-pi/pi-coding-agent/session/session-listing";
import { loadSessionFile } from "@oh-my-pi/pi-coding-agent/session/session-loader";
import { type BranchEntryLike, buildActiveBranchSnapshot, isRecord, projectRecordText } from "./branch.ts";
import type {
	ActiveBranchSnapshot,
	AutobioArchiveEntry,
	BranchMessageRecord,
	TurnUnit,
} from "./types.ts";

export interface ArchiveMissingEntry {
	sessionId: string;
	sessionFile: string;
	startTurn: number;
	endTurn: number;
	reason: string;
}

export interface RetrievalRangeHint {
	segmentId?: string;
	fromTurn?: number;
	toTurn?: number;
	fromEntryId?: string;
	toEntryId?: string;
}

export interface RetrievalSnapshotOptions {
	/** Trusted file path of the live session (`ctx.sessionManager.getSessionFile()`). Required to authorize archives. */
	liveSessionFile?: string;
	/** Optional sessions root override for resolving ID-based `parentSession` links (defaults to host sessions dir). */
	sessionsRoot?: string;
}

export interface RetrievalSnapshotResult {
	snapshot: ActiveBranchSnapshot;
	missingArchives: ArchiveMissingEntry[];
}

interface AuthorizedArchiveTarget {
	canonicalPath: string;
	sessionId: string;
}

interface CachedArchiveLoad {
	key: string;
	turns: TurnUnit[];
	missing: ArchiveMissingEntry[];
}

const MAX_CACHED_ARCHIVES = 16;
const MAX_LINEAGE_DEPTH = 64;
const HEADER_READ_BYTES = 16 * 1024;

function compactArchiveRecord(record: BranchMessageRecord): BranchMessageRecord {
	// Retrieval (`search`, `read`, `scout`) reads only metadata and text; drop heavy raw message
	// payloads (e.g. inline base64 images or giant tool JSON) to keep RAM bounded. The filtered text
	// depends on that payload (refusals, unfiltered retrieval results), so it is taken first.
	const filteredText = projectRecordText(record, true) ?? "";
	return {
		entryId: record.entryId,
		branchIndex: record.branchIndex,
		timestamp: record.timestamp,
		entryType: record.entryType,
		role: record.role,
		...(record.customType !== undefined ? { customType: record.customType } : {}),
		...(record.pinLabel !== undefined ? { pinLabel: record.pinLabel } : {}),
		message: { role: record.role },
		estimatedTokens: record.estimatedTokens,
		toolsUsed: record.toolsUsed,
		plainText: record.plainText,
		filteredText: filteredText === record.plainText ? record.plainText : filteredText,
	};
}

/** Reads only the leading 16 KB of a `.jsonl` session file to parse its `type: "session"` header. */
function readBoundedSessionHeader(
	filePath: string,
): { id: string; parentSession?: string } | { error: string } {
	let fd: number | undefined;
	try {
		const st = lstatSync(filePath);
		if (st.isSymbolicLink() || !st.isFile()) {
			return { error: "session path must be a regular file (not a symlink)" };
		}
		fd = openSync(filePath, "r");
		const buf = Buffer.allocUnsafe(HEADER_READ_BYTES);
		const n = readSync(fd, buf, 0, buf.length, 0);
		const text = buf.subarray(0, n).toString("utf8");
		const lines = text.split("\n");
		for (let i = 0; i < Math.min(lines.length, 4); i++) {
			const line = lines[i]?.trim();
			if (!line) continue;
			let parsed: unknown;
			try {
				parsed = JSON.parse(line);
			} catch {
				return { error: "invalid JSON in session header prefix" };
			}
			if (!isRecord(parsed)) return { error: "non-object record in session header prefix" };
			if (parsed.type === "title") continue;
			if (parsed.type === "session" && typeof parsed.id === "string" && parsed.id.length > 0) {
				const parentSession =
					typeof parsed.parentSession === "string" && parsed.parentSession.length > 0
						? parsed.parentSession
						: undefined;
				return { id: parsed.id, ...(parentSession ? { parentSession } : {}) };
			}
			return { error: "missing valid session header" };
		}
		return { error: "missing valid session header" };
	} catch (error) {
		return { error: error instanceof Error ? error.message : String(error) };
	} finally {
		if (fd !== undefined) {
			try {
				closeSync(fd);
			} catch {}
		}
	}
}

const SESSION_ID_REF_RE = /^[\w-]+$/;

/**
 * Resolves a session-ID `parentSession` (written by `omp` `/fork` and `SessionManager.forkFrom`)
 * via local sibling discovery and host session listing without consulting untrusted `archiveChain`
 * paths. Rejects symlinks, verifies exact header `id === parentId`, and fails closed if ambiguous.
 */
async function resolveParentSessionById(
	parentId: string,
	siblingDir: string,
	sessionsRoot?: string,
): Promise<string | undefined> {
	if (!SESSION_ID_REF_RE.test(parentId)) return undefined;
	const candidates = new Set<string>();
	const suffix = `_${parentId}.jsonl`;
	const exactName = `${parentId}.jsonl`;
	try {
		for (const name of readdirSync(siblingDir)) {
			if (name === exactName || name.endsWith(suffix)) {
				candidates.add(join(siblingDir, name));
			}
		}
	} catch {}
	if (candidates.size === 0) {
		try {
			const discovered = await findSessionFiles(parentId, sessionsRoot);
			for (const file of discovered) {
				if (file.endsWith(suffix) || file.endsWith(`/${exactName}`)) {
					candidates.add(file);
				}
			}
		} catch {}
	}
	const verified = new Set<string>();
	for (const candidate of candidates) {
		try {
			const st = lstatSync(candidate);
			if (st.isSymbolicLink() || !st.isFile()) continue;
			const canonical = realpathSync(candidate);
			const header = readBoundedSessionHeader(canonical);
			if ("error" in header || header.id !== parentId) continue;
			verified.add(canonical);
		} catch {}
	}
	return verified.size === 1 ? [...verified][0] : undefined;
}

/**
 * Walks the trusted `parentSession` header chain starting from the live session file (following
 * both canonical `.jsonl` paths written by `/autobio roll` and session-ID links written by `omp`
 * `/fork` / `forkFrom`) and returns a map of canonical archive paths to their verified header IDs.
 */
export async function resolveTrustedArchiveLineage(
	liveSessionFile: string | undefined,
	options: { sessionsRoot?: string } = {},
): Promise<ReadonlyMap<string, AuthorizedArchiveTarget>> {
	const authorized = new Map<string, AuthorizedArchiveTarget>();
	if (!liveSessionFile || !isAbsolute(liveSessionFile) || !liveSessionFile.endsWith(".jsonl")) {
		return authorized;
	}
	let currentPath: string | undefined = liveSessionFile;
	const visited = new Set<string>();
	for (let depth = 0; depth <= MAX_LINEAGE_DEPTH && currentPath; depth++) {
		let st: ReturnType<typeof lstatSync>;
		try {
			st = lstatSync(currentPath);
		} catch {
			break;
		}
		if (st.isSymbolicLink() || !st.isFile()) break;
		let canonical: string;
		try {
			canonical = realpathSync(currentPath);
		} catch {
			break;
		}
		if (visited.has(canonical)) break;
		visited.add(canonical);

		const header = readBoundedSessionHeader(canonical);
		if ("error" in header) break;
		if (depth > 0) {
			authorized.set(canonical, { canonicalPath: canonical, sessionId: header.id });
		}
		const parentRef = header.parentSession;
		if (!parentRef) break;
		if (isAbsolute(parentRef) && parentRef.endsWith(".jsonl")) {
			currentPath = parentRef;
		} else if (SESSION_ID_REF_RE.test(parentRef)) {
			currentPath = await resolveParentSessionById(parentRef, dirname(canonical), options.sessionsRoot);
		} else {
			break;
		}
	}
	return authorized;
}

function reconstructBranchToLeaf(
	fileEntries: readonly unknown[],
	leafEntryId: string,
): { branch: BranchEntryLike[] } | { error: string } {
	const byId = new Map<string, BranchEntryLike & { parentId?: string | null }>();
	for (const raw of fileEntries) {
		if (!isRecord(raw) || raw.type === "session" || raw.type === "title") continue;
		if (typeof raw.id !== "string" || raw.id.length === 0) continue;
		byId.set(raw.id, raw as unknown as BranchEntryLike & { parentId?: string | null });
	}
	const leaf = byId.get(leafEntryId);
	if (!leaf) return { error: `leaf entry "${leafEntryId}" not found in archived session` };
	const reversed: BranchEntryLike[] = [];
	const seen = new Set<string>();
	let cursor: (BranchEntryLike & { parentId?: string | null }) | undefined = leaf;
	while (cursor) {
		if (seen.has(cursor.id)) return { error: `parent cycle detected at entry "${cursor.id}" in archived session` };
		seen.add(cursor.id);
		reversed.push(cursor);
		if (cursor.parentId === null || cursor.parentId === undefined) break;
		if (typeof cursor.parentId !== "string" || cursor.parentId.length === 0) {
			return { error: `invalid parentId on entry "${cursor.id}" in archived session` };
		}
		const parent = byId.get(cursor.parentId);
		if (!parent) {
			return { error: `broken parent chain in archived session (missing parent "${cursor.parentId}" of "${cursor.id}")` };
		}
		cursor = parent;
	}
	reversed.reverse();
	return { branch: reversed };
}

function archiveTurnBounds(entry: AutobioArchiveEntry): { startTurn: number; endTurn: number } {
	return {
		startTurn: entry.spans[0]!.startTurn,
		endTurn: entry.spans[entry.spans.length - 1]!.endTurn,
	};
}

function archiveOverlapsTurns(entry: AutobioArchiveEntry, fromTurn: number, toTurn: number): boolean {
	for (const span of entry.spans) {
		if (span.endTurn >= fromTurn && span.startTurn <= toTurn) return true;
	}
	return false;
}

function spansFingerprint(entry: AutobioArchiveEntry): string {
	return entry.spans.map(s => `${s.startEntryId}:${s.endEntryId}:${s.startTurn}-${s.endTurn}`).join(",");
}

export class ArchiveCache {
	readonly #entries = new Map<string, CachedArchiveLoad>();

	clear(): void {
		this.#entries.clear();
	}

	async loadArchive(
		entry: AutobioArchiveEntry,
		trustedLineage: ReadonlyMap<string, AuthorizedArchiveTarget>,
	): Promise<{ turns: TurnUnit[]; missing: ArchiveMissingEntry[] }> {
		const bounds = archiveTurnBounds(entry);
		const fail = (reason: string): { turns: TurnUnit[]; missing: ArchiveMissingEntry[] } => ({
			turns: [],
			missing: [
				{
					sessionId: entry.sessionId,
					sessionFile: entry.sessionFile,
					startTurn: bounds.startTurn,
					endTurn: bounds.endTurn,
					reason,
				},
			],
		});

		if (!isAbsolute(entry.sessionFile) || !entry.sessionFile.endsWith(".jsonl")) {
			return fail("archive path is not an absolute .jsonl session file");
		}
		let lst: ReturnType<typeof lstatSync>;
		try {
			lst = lstatSync(entry.sessionFile);
		} catch (error) {
			return fail(`cannot stat archive file: ${error instanceof Error ? error.message : String(error)}`);
		}
		if (lst.isSymbolicLink() || !lst.isFile()) {
			return fail("archive path must be a regular file (not a symlink)");
		}
		let canonicalPath: string;
		try {
			canonicalPath = realpathSync(entry.sessionFile);
		} catch (error) {
			return fail(`cannot resolve archive file path: ${error instanceof Error ? error.message : String(error)}`);
		}
		const authorized = trustedLineage.get(canonicalPath);
		if (!authorized) {
			return fail("archive file is not in this session's trusted parentSession lineage");
		}
		if (authorized.sessionId !== entry.sessionId) {
			return fail(
				`archive session id mismatch (expected "${entry.sessionId}", header has "${authorized.sessionId}")`,
			);
		}
		let stat: ReturnType<typeof statSync>;
		try {
			stat = statSync(canonicalPath);
		} catch (error) {
			return fail(`cannot stat canonical archive file: ${error instanceof Error ? error.message : String(error)}`);
		}
		if (!stat.isFile()) return fail("canonical archive path is not a regular file");

		const cacheKey = [
			canonicalPath,
			entry.sessionId,
			entry.leafEntryId,
			entry.activeStartEntryId ?? "",
			spansFingerprint(entry),
			String(stat.mtimeMs),
			String(stat.size),
		].join("\u0000");
		const cached = this.#entries.get(cacheKey);
		if (cached) {
			// Refresh insertion order for simple LRU behavior.
			this.#entries.delete(cacheKey);
			this.#entries.set(cacheKey, cached);
			return { turns: cached.turns, missing: cached.missing };
		}

		let loaded: Awaited<ReturnType<typeof loadSessionFile>>;
		try {
			loaded = await loadSessionFile(canonicalPath, undefined, { throwIfMissing: true });
		} catch (error) {
			return fail(`cannot read archive file: ${error instanceof Error ? error.message : String(error)}`);
		}
		if (loaded.invalidHeader) {
			return fail("archived session file has an invalid or missing session header");
		}
		if (loaded.malformedRecords > 0) {
			return fail(`archived session file contains ${loaded.malformedRecords} malformed JSONL record(s)`);
		}
		const header = loaded.entries.find(e => e.type === "session") as { id?: unknown } | undefined;
		if (!header || header.id !== entry.sessionId) {
			return fail(
				`loaded archive header session id mismatch (expected "${entry.sessionId}", got ${JSON.stringify(header?.id ?? null)})`,
			);
		}

		const reconstructed = reconstructBranchToLeaf(loaded.entries, entry.leafEntryId);
		if ("error" in reconstructed) {
			return fail(reconstructed.error);
		}
		const branch = reconstructed.branch;
		if (entry.activeStartEntryId !== undefined && !branch.some(e => e.id === entry.activeStartEntryId)) {
			return fail(`source visibility boundary "${entry.activeStartEntryId}" not found on archived branch`);
		}

		const snap = buildActiveBranchSnapshot(branch, undefined, {
			...(entry.activeStartEntryId !== undefined ? { activeStartEntryId: entry.activeStartEntryId } : {}),
		});
		const turns: TurnUnit[] = [];
		const missing: ArchiveMissingEntry[] = [];

		for (const span of entry.spans) {
			const sIdx = snap.entryIndexById.get(span.startEntryId);
			const eIdx = snap.entryIndexById.get(span.endEntryId);
			if (sIdx === undefined || eIdx === undefined || eIdx < sIdx) {
				missing.push({
					sessionId: entry.sessionId,
					sessionFile: entry.sessionFile,
					startTurn: span.startTurn,
					endTurn: span.endTurn,
					reason: `archived span ${span.startEntryId}..${span.endEntryId} missing from archived branch`,
				});
				continue;
			}
			const spanTurns: TurnUnit[] = [];
			for (const turn of snap.turns) {
				const tStart = snap.entryIndexById.get(turn.startEntryId) ?? -1;
				const tEnd = snap.entryIndexById.get(turn.endEntryId) ?? -1;
				if (tEnd < sIdx) continue;
				if (tStart > eIdx) break;
				if (tStart >= sIdx && tEnd <= eIdx) spanTurns.push(turn);
			}
			const expectedCount = span.endTurn - span.startTurn + 1;
			if (
				spanTurns.length !== expectedCount ||
				spanTurns[0]!.startEntryId !== span.startEntryId ||
				spanTurns[spanTurns.length - 1]!.endEntryId !== span.endEntryId ||
				spanTurns[0]!.turn !== span.startTurn ||
				spanTurns[spanTurns.length - 1]!.turn !== span.endTurn
			) {
				missing.push({
					sessionId: entry.sessionId,
					sessionFile: entry.sessionFile,
					startTurn: span.startTurn,
					endTurn: span.endTurn,
					reason: `archived span ${span.startEntryId}..${span.endEntryId} does not match expected turns ${span.startTurn}–${span.endTurn} (found ${spanTurns.length} turn(s))`,
				});
				continue;
			}
			for (const turn of spanTurns) {
				turns.push({
					...turn,
					entries: turn.entries.map(compactArchiveRecord),
				});
			}
		}

		const record: CachedArchiveLoad = { key: cacheKey, turns, missing };
		if (this.#entries.size >= MAX_CACHED_ARCHIVES) {
			const oldest = this.#entries.keys().next().value;
			if (oldest !== undefined) this.#entries.delete(oldest);
		}
		this.#entries.set(cacheKey, record);
		return { turns, missing };
	}
}

/**
 * Builds a unified chronological retrieval snapshot combining only the lineage-authorized
 * `archiveChain` files overlapping `hint` with `liveSnapshot`. Returns `liveSnapshot` untouched
 * with zero disk I/O when no archived files overlap the request.
 */
export async function buildRetrievalSnapshot(
	liveSnapshot: ActiveBranchSnapshot,
	cache: ArchiveCache,
	hint: RetrievalRangeHint = {},
	options: RetrievalSnapshotOptions = {},
): Promise<RetrievalSnapshotResult> {
	const chain = liveSnapshot.state.archiveChain;
	if (!chain || chain.length === 0) {
		return { snapshot: liveSnapshot, missingArchives: [] };
	}

	let needFromTurn = hint.fromTurn ?? 1;
	let needToTurn = hint.toTurn ?? Number.MAX_SAFE_INTEGER;
	let loadUnboundedForEntry = false;

	if (hint.segmentId !== undefined) {
		const segment = liveSnapshot.state.segments.find(candidate => candidate.id === hint.segmentId);
		if (!segment) {
			// Unknown segment: let `resolveRecordRange` report the exact error without touching disk.
			return { snapshot: liveSnapshot, missingArchives: [] };
		}
		if (!segment.archived && !segment.archivedStartEntryId) {
			// Purely live segment: all raw records already live on the active branch.
			return { snapshot: liveSnapshot, missingArchives: [] };
		}
		needFromTurn = Math.max(needFromTurn, segment.startTurn);
		needToTurn = Math.min(needToTurn, segment.endTurn);
	}

	// Derive inclusive global-turn bounds from any live entry endpoints so ranges like
	// `read(toEntryId=<Tail>)` or `read(fromEntryId=<Head>, toEntryId=<Tail>)` STILL load
	// archived turns that lie between them!
	if (hint.fromEntryId !== undefined) {
		const liveFromTurn = liveSnapshot.turnByEntryId.get(hint.fromEntryId);
		if (liveFromTurn !== undefined) {
			needFromTurn = Math.max(needFromTurn, liveFromTurn);
		} else {
			loadUnboundedForEntry = true;
		}
	}
	if (hint.toEntryId !== undefined) {
		const liveToTurn = liveSnapshot.turnByEntryId.get(hint.toEntryId);
		if (liveToTurn !== undefined) {
			needToTurn = Math.min(needToTurn, liveToTurn);
		} else {
			loadUnboundedForEntry = true;
		}
	}

	if (needFromTurn > needToTurn) {
		return { snapshot: liveSnapshot, missingArchives: [] };
	}

	const needed = chain.filter(entry =>
		archiveOverlapsTurns(entry, needFromTurn, needToTurn) ||
		(loadUnboundedForEntry && hint.fromTurn === undefined && hint.toTurn === undefined && hint.segmentId === undefined),
	);
	if (needed.length === 0) {
		return { snapshot: liveSnapshot, missingArchives: [] };
	}

	const trustedLineage = await resolveTrustedArchiveLineage(options.liveSessionFile, {
		sessionsRoot: options.sessionsRoot,
	});
	const archivedTurns: TurnUnit[] = [];
	const missingArchives: ArchiveMissingEntry[] = [];
	for (const archiveEntry of needed) {
		const loaded = await cache.loadArchive(archiveEntry, trustedLineage);
		archivedTurns.push(...loaded.turns);
		missingArchives.push(...loaded.missing);
	}

	if (archivedTurns.length === 0) {
		return { snapshot: liveSnapshot, missingArchives };
	}

	// Merge archived turns and live turns in strict global turn order, deduplicating by turn number
	// (live wins if any overlap ever occurred).
	const liveTurnNumbers = new Set(liveSnapshot.turns.map(t => t.turn));
	const combinedTurns: TurnUnit[] = [];
	for (const turn of archivedTurns) {
		if (!liveTurnNumbers.has(turn.turn)) combinedTurns.push(turn);
	}
	for (const turn of liveSnapshot.turns) combinedTurns.push(turn);
	combinedTurns.sort((a, b) => a.turn - b.turn);

	const unifiedRecords: BranchMessageRecord[] = [];
	const unifiedEntryIndex = new Map<string, number>();
	const unifiedTurnByEntry = new Map<string, number>();
	const rebuiltTurns: TurnUnit[] = [];

	for (const turn of combinedTurns) {
		const rebuiltEntries: BranchMessageRecord[] = [];
		for (const record of turn.entries) {
			const idx = unifiedRecords.length;
			const reindexed: BranchMessageRecord = { ...record, branchIndex: idx };
			unifiedRecords.push(reindexed);
			rebuiltEntries.push(reindexed);
			if (!unifiedEntryIndex.has(reindexed.entryId)) unifiedEntryIndex.set(reindexed.entryId, idx);
			if (!unifiedTurnByEntry.has(reindexed.entryId)) unifiedTurnByEntry.set(reindexed.entryId, turn.turn);
		}
		rebuiltTurns.push({
			...turn,
			entries: rebuiltEntries,
		});
	}

	const unifiedSnapshot: ActiveBranchSnapshot = {
		...liveSnapshot,
		activeStartIndex: 0,
		entryIndexById: unifiedEntryIndex,
		records: unifiedRecords,
		turns: rebuiltTurns,
		turnByEntryId: unifiedTurnByEntry,
	};
	return { snapshot: unifiedSnapshot, missingArchives };
}

export function formatMissingArchivesWarning(missing: readonly ArchiveMissingEntry[]): string {
	if (missing.length === 0) return "";
	const details = missing.map(m => `turns ${m.startTurn}–${m.endTurn} (${m.sessionId}: ${m.reason})`).join("; ");
	return `WARNING: Some archived history could not be loaded — ${details}. Results below omit those turns.`;
}
