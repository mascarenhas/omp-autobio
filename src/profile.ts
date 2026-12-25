import { createHash, randomBytes } from "node:crypto";
import {
	chmodSync,
	closeSync,
	linkSync,
	lstatSync,
	mkdirSync,
	openSync,
	readdirSync,
	readFileSync,
	realpathSync,
	renameSync,
	statSync,
	unlinkSync,
	writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join, resolve } from "node:path";
import { parseFrontmatter } from "@oh-my-pi/pi-utils";
import { YAML } from "bun";
import { estimateTokensFromText, isRecord } from "./branch.ts";
import type { AgentProfileRef, LoadedAgentProfile } from "./types.ts";

export type AgentProfileErrorCode = "invalid" | "conflict" | "exists" | "locked";

export class AgentProfileError extends Error {
	constructor(
		readonly code: AgentProfileErrorCode,
		message: string,
	) {
		super(message);
		this.name = "AgentProfileError";
	}
}

/** Names the host reserves for the top-level session and for unnamed subagents. */
const RESERVED_NAMES: Record<string, true> = { main: true, sub: true };
const PROFILE_NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

/** A profile is the agent's private identity; a new one is readable by its owner only. */
const NEW_FILE_MODE = 0o600;
const LOCK_SUFFIX = ".autobio.lock";
const LOCK_RETRY_MS = 25;
const LOCK_WAIT_MS = 1_000;

function sha256(data: string | Buffer): string {
	return createHash("sha256").update(data).digest("hex");
}

export function isValidProfileName(name: string): boolean {
	return PROFILE_NAME_PATTERN.test(name) && !Object.hasOwn(RESERVED_NAMES, name.toLowerCase());
}

/** The host agent directory: `PI_CODING_AGENT_DIR`, else `~/.omp/agent`. */
export function resolveAgentDir(env: Record<string, string | undefined> = process.env): string {
	const configured = env.PI_CODING_AGENT_DIR?.trim();
	return configured ? resolve(configured) : join(homedir(), ".omp", "agent");
}

/** Nearest `.omp/agents` directory at or above `cwd`, as the host resolves project agents. */
function nearestProjectAgentsDir(cwd: string): string | undefined {
	let dir = resolve(cwd);
	while (true) {
		const candidate = join(dir, ".omp", "agents");
		if (statSync(candidate, { throwIfNoEntry: false })?.isDirectory()) return candidate;
		const parent = dirname(dir);
		if (parent === dir) return undefined;
		dir = parent;
	}
}

/**
 * Where a profile named `name` is created: the user agent directory, or with `project` the nearest
 * project `.omp/agents` (created under `cwd` when the project has none yet).
 */
export function defaultProfilePath(
	name: string,
	options: { cwd: string; project?: boolean; agentDir?: string },
): string {
	const dir = options.project
		? (nearestProjectAgentsDir(options.cwd) ?? join(resolve(options.cwd), ".omp", "agents"))
		: join(options.agentDir ?? resolveAgentDir(), "agents");
	return join(dir, `${name}.md`);
}

/**
 * The verbatim slices of a definition a rewrite must keep: whatever precedes the opening fence
 * (the host tolerates leading HTML comments) and the raw frontmatter between the fences. Mirrors
 * where the host parser finds the frontmatter; undefined when it would find none.
 */
function locateFrontmatter(raw: string): { leading: string; rawFrontmatter: string } | undefined {
	const normalized = raw.replace(/\r\n?/g, "\n");
	const comments = /^(?:\s*<!--[\s\S]*?-->)+\s*/.exec(normalized)?.[0] ?? "";
	const leading = normalized.startsWith("---", comments.length) ? comments : "";
	if (!normalized.startsWith("---\n", leading.length)) return undefined;
	const end = normalized.indexOf("\n---", leading.length + 3);
	if (end === -1) return undefined;
	return { leading, rawFrontmatter: normalized.slice(leading.length + 4, end) };
}

/** The `model` frontmatter field as a priority list: a YAML array or a comma-separated string. */
function parseModelList(value: unknown): string[] | undefined {
	const items = Array.isArray(value) ? value : typeof value === "string" ? value.split(",") : [];
	const models = items.filter((item): item is string => typeof item === "string").map(item => item.trim());
	const nonEmpty = models.filter(Boolean);
	return nonEmpty.length > 0 ? nonEmpty : undefined;
}

/**
 * Parses a native `omp` agent definition with the host's own frontmatter parser. Like the host, it
 * requires string `name` and `description` (no filename fallback) and refuses the reserved names.
 * `contentHash` is the digest of the file's bytes when the caller read them from disk; without it
 * the hash is that of `raw` encoded as UTF-8, which is what a write of `raw` puts there.
 *
 * @throws AgentProfileError `invalid` when the file is not a usable agent definition.
 */
export function parseAgentProfileMarkdown(
	raw: string,
	filePath: string,
	mtimeMs: number,
	contentHash: string = sha256(raw),
): LoadedAgentProfile {
	const located = locateFrontmatter(raw);
	if (!located) throw new AgentProfileError("invalid", `${filePath}: missing YAML frontmatter`);
	let frontmatter: Record<string, unknown>;
	let body: string;
	try {
		// Kebab-case keys come back camelCased, so `thinking-level` reads as `thinkingLevel`.
		({ frontmatter, body } = parseFrontmatter(raw, { location: filePath, level: "fatal" }));
	} catch (error) {
		throw new AgentProfileError("invalid", `${filePath}: ${(error as Error).message}`);
	}
	const { name, description } = frontmatter;
	if (typeof name !== "string" || !name || typeof description !== "string" || !description) {
		throw new AgentProfileError("invalid", `${filePath}: frontmatter needs string "name" and "description"`);
	}
	if (Object.hasOwn(RESERVED_NAMES, name.trim().toLowerCase())) {
		throw new AgentProfileError("invalid", `${filePath}: agent name "${name}" is reserved by omp`);
	}
	const thinking = frontmatter.thinkingLevel ?? frontmatter.thinking;
	return {
		name,
		path: filePath,
		description,
		body,
		rawFrontmatter: located.rawFrontmatter,
		model: parseModelList(frontmatter.model),
		thinkingLevel: typeof thinking === "string" && thinking.trim() ? thinking.trim() : undefined,
		contentHash,
		mtimeMs,
		estimatedTokens: estimateTokensFromText(body),
	};
}

/**
 * One read of the file: its text for parsing and the SHA-256 of its exact bytes for comparison.
 * Decoding is lossy for invalid UTF-8, so two different files can decode alike; only the byte
 * digest tells them apart.
 */
function readProfileFile(
	path: string,
): { raw: string; contentHash: string; mtimeMs: number; mode: number } | undefined {
	try {
		const bytes = readFileSync(path);
		const stat = statSync(path);
		return {
			raw: bytes.toString("utf8"),
			contentHash: sha256(bytes),
			mtimeMs: stat.mtimeMs,
			mode: stat.mode & 0o777,
		};
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
		throw error;
	}
}

/**
 * SHA-256 of the bytes at `filePath`, valid profile or not; null when nothing is there. It is the
 * `expectedContentHash` that lets a caller replace a file `loadAgentProfile` refuses to parse,
 * without ever handing its bytes to anyone.
 */
export function readRawProfileHash(filePath: string): string | null {
	return readProfileFile(filePath)?.contentHash ?? null;
}

/**
 * Reads the profile `ref` points at; undefined when the file does not exist (yet).
 *
 * @throws AgentProfileError `invalid` when the file exists but is not a usable agent definition.
 */
export function loadAgentProfile(ref: AgentProfileRef): LoadedAgentProfile | undefined {
	const file = readProfileFile(ref.path);
	return file && parseAgentProfileMarkdown(file.raw, ref.path, file.mtimeMs, file.contentHash);
}

function loadProfilesFromDir(dir: string): LoadedAgentProfile[] {
	let names: string[];
	try {
		names = readdirSync(dir).filter(name => name.endsWith(".md"));
	} catch {
		return [];
	}
	const profiles: LoadedAgentProfile[] = [];
	for (const name of names.sort()) {
		try {
			const profile = loadAgentProfile({ name, path: join(dir, name) });
			if (profile) profiles.push(profile);
		} catch {
			// Not an agent definition; the host skips such files too.
		}
	}
	return profiles;
}

/**
 * Agent definitions a session in `cwd` can bind, in host precedence: the nearest project
 * `.omp/agents`, then `<agentDir>/agents`. A project definition shadows a user one of the same name.
 */
export function discoverAgentProfiles(cwd: string, agentDir: string = resolveAgentDir()): LoadedAgentProfile[] {
	const projectDir = nearestProjectAgentsDir(cwd);
	const dirs = projectDir ? [projectDir, join(agentDir, "agents")] : [join(agentDir, "agents")];
	const seen = new Set<string>();
	const profiles: LoadedAgentProfile[] = [];
	for (const dir of dirs) {
		for (const profile of loadProfilesFromDir(dir)) {
			if (seen.has(profile.name)) continue;
			seen.add(profile.name);
			profiles.push(profile);
		}
	}
	return profiles;
}

/**
 * Resolves a user-supplied profile spec to an existing definition. A path-like spec (contains a
 * separator, starts with `~`, or ends in `.md`) names the file directly; anything else is looked up
 * by frontmatter `name` among the discovered definitions. Undefined when nothing usable is there.
 */
export function resolveAgentProfileRef(spec: string, cwd: string, agentDir?: string): AgentProfileRef | undefined {
	const trimmed = spec.trim();
	if (trimmed.length === 0) return undefined;
	if (trimmed.includes("/") || trimmed.startsWith("~") || trimmed.endsWith(".md")) {
		const expanded = trimmed === "~" || trimmed.startsWith("~/") ? join(homedir(), trimmed.slice(1)) : trimmed;
		const path = isAbsolute(expanded) ? resolve(expanded) : resolve(cwd, expanded);
		try {
			const profile = loadAgentProfile({ name: trimmed, path });
			return profile && { name: profile.name, path };
		} catch {
			return undefined;
		}
	}
	const profile = discoverAgentProfiles(cwd, agentDir).find(candidate => candidate.name === trimmed);
	return profile && { name: profile.name, path: profile.path };
}

/**
 * Resolves `filePath` to its canonical `realpathSync` path without reading file contents.
 * When the file (or its parent directory) does not exist yet (e.g. pending `/autobio migrate`),
 * canonicalizes the deepest existing ancestor so symlinked roots match the eventual path.
 */
export function canonicalizeProfilePath(filePath: string): string {
	const abs = resolve(filePath);
	try {
		return realpathSync(abs);
	} catch {
		const tail: string[] = [];
		let cur = abs;
		while (true) {
			const parent = dirname(cur);
			if (parent === cur) return abs;
			tail.push(basename(cur));
			cur = parent;
			try {
				return join(realpathSync(cur), ...tail.reverse());
			} catch {
				// Keep walking up until an existing ancestor is found.
			}
		}
	}
}

/** A string as a YAML scalar that reads back as that same string. */
function yamlScalar(value: string): string {
	try {
		if (/^[\w .,-]+$/.test(value) && value === value.trim() && YAML.parse(value) === value) return value;
	} catch {
		// Quote anything the parser trips on.
	}
	return JSON.stringify(value);
}

/** `rawFrontmatter` with its top-level `description` value replaced; every other line is kept verbatim. */
function replaceDescription(rawFrontmatter: string, description: string): string {
	const lines = rawFrontmatter.split("\n");
	const replacement = `description: ${yamlScalar(description)}`;
	const start = lines.findIndex(line => /^description\s*:/.test(line));
	if (start === -1) return [...lines, replacement].join("\n");
	// The value may continue on indented (or interleaved blank) lines; trailing blanks belong to the next key.
	let end = start + 1;
	while (end < lines.length && (lines[end]!.trim() === "" || /^\s/.test(lines[end]!))) end++;
	while (end > start + 1 && lines[end - 1]!.trim() === "") end--;
	lines.splice(start, end - start, replacement);
	return lines.join("\n");
}

function removeIfPresent(path: string): void {
	try {
		unlinkSync(path);
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
	}
}

function readIfPresent(path: string): string | undefined {
	try {
		return readFileSync(path, "utf8");
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
		throw error;
	}
}

/** Writes `content` to a fresh sibling of `path` carrying exactly `mode`, and returns its path. */
function writeTempSibling(path: string, content: string, mode: number): string {
	const temp = `${path}.${process.pid}.${randomBytes(6).toString("hex")}.tmp`;
	writeFileSync(temp, content, { flag: "wx", mode: NEW_FILE_MODE });
	// The umask can only narrow the creation mode; widening to the target's mode takes a chmod.
	if (mode !== NEW_FILE_MODE) chmodSync(temp, mode);
	return temp;
}

/**
 * The file a write to `path` must replace. A symlinked profile is written through to its target, so
 * the link survives and every session locks the same file whichever name it used.
 */
function resolveWriteTarget(path: string): string {
	if (!lstatSync(path, { throwIfNoEntry: false })?.isSymbolicLink()) return path;
	try {
		return realpathSync(path);
	} catch {
		throw new AgentProfileError("invalid", `${path} is a symlink to a file that does not exist`);
	}
}

/** Publishes `content` at `path` only if nothing is there; the hard link makes check-and-create one atomic step. */
function createExclusive(path: string, content: string): void {
	const temp = writeTempSibling(path, content, NEW_FILE_MODE);
	try {
		linkSync(temp, path);
	} catch (error) {
		const code = (error as NodeJS.ErrnoException).code;
		if (code === "EEXIST") {
			throw new AgentProfileError("exists", `${path} already exists; refusing to overwrite it`);
		}
		// Filesystems without hard links: exclusive create is still atomic, though the content lands after it.
		if (code !== "EPERM" && code !== "ENOTSUP" && code !== "EXDEV") throw error;
		let fd: number;
		try {
			fd = openSync(path, "wx", NEW_FILE_MODE);
		} catch (openError) {
			if ((openError as NodeJS.ErrnoException).code !== "EEXIST") throw openError;
			throw new AgentProfileError("exists", `${path} already exists; refusing to overwrite it`);
		}
		try {
			writeFileSync(fd, content);
		} finally {
			closeSync(fd);
		}
	} finally {
		removeIfPresent(temp);
	}
}

/** Pid recorded in a lock file's `{ pid, nonce, acquiredAt }` record; undefined when the record is unreadable. */
function lockOwnerPid(raw: string): number | undefined {
	try {
		const record: unknown = JSON.parse(raw);
		if (isRecord(record) && typeof record.pid === "number" && typeof record.nonce === "string") return record.pid;
	} catch {
		// Empty or half-written.
	}
	return undefined;
}

/**
 * Runs `critical` holding the cooperating lockfile beside `path`, so concurrent sessions update the
 * profile one at a time. The lock is created exclusively and removed only by the holder that wrote
 * it. Another holder's lock is never moved or deleted, whatever its age or its owner's fate: no
 * check made from outside can prove it abandoned without racing a contender who just replaced it.
 * A lock left by a crashed process therefore fails writes closed until someone deletes the file.
 */
function withProfileLock<T>(path: string, waitMs: number, critical: () => T): T {
	const lockPath = `${path}${LOCK_SUFFIX}`;
	const mine = JSON.stringify({ pid: process.pid, nonce: randomBytes(12).toString("hex"), acquiredAt: Date.now() });
	const deadline = Date.now() + waitMs;
	while (true) {
		try {
			writeFileSync(lockPath, mine, { flag: "wx", mode: NEW_FILE_MODE });
			break;
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
		}
		if (Date.now() >= deadline) {
			const ownerPid = lockOwnerPid(readIfPresent(lockPath) ?? "");
			const owner = ownerPid === undefined ? "another session" : `process ${ownerPid}`;
			throw new AgentProfileError(
				"locked",
				`${path} is locked by ${owner}; if that session is gone, delete ${lockPath} and retry`,
			);
		}
		Bun.sleepSync(LOCK_RETRY_MS);
	}
	try {
		return critical();
	} finally {
		if (readIfPresent(lockPath) === mine) removeIfPresent(lockPath);
	}
}

export interface WriteAgentProfileInput {
	/** New `description` frontmatter; omitted keeps the existing one (a new file gets a default). */
	description?: string;
	/** The identity document: everything after the frontmatter. */
	identityBody: string;
	/** The profile this write was derived from; supplies the expected hash when none is given. */
	existing?: LoadedAgentProfile;
	/**
	 * Optimistic-concurrency token: a hash means "replace only that exact content"; null means
	 * "create only" (unless `allowOverwrite`). Omitted: `existing?.contentHash ?? null`.
	 */
	expectedContentHash?: string | null;
	/** With a null expectation, replace whatever is on disk. */
	allowOverwrite?: boolean;
	/** How long to wait for another session's lock before failing with `locked`. Default 1000 ms. */
	lockWaitMs?: number;
}

/**
 * Writes the identity document for `ref`, preserving everything outside the body except a replaced
 * `description`. A new file is owner-only (0600); an update keeps the file's mode and, when the
 * path is a symlink, writes through to its target.
 *
 * @throws AgentProfileError `exists` when creating over an existing file, `conflict` when the file
 * no longer has the expected content, `locked` when another live session holds the lock,
 * `invalid` for a bad name, a dangling symlink, or a result that is not a valid agent definition.
 */
export function writeAgentProfile(ref: AgentProfileRef, input: WriteAgentProfileInput): LoadedAgentProfile {
	if (!isValidProfileName(ref.name)) {
		throw new AgentProfileError("invalid", `"${ref.name}" is not a valid agent profile name`);
	}
	const expected = input.expectedContentHash === undefined ? (input.existing?.contentHash ?? null) : input.expectedContentHash;
	const body = input.identityBody.trim();
	const target = resolveWriteTarget(ref.path);

	const compose = (currentRaw: string | undefined): string => {
		const description = input.description?.trim();
		let base: LoadedAgentProfile | undefined;
		try {
			base = currentRaw === undefined ? undefined : parseAgentProfileMarkdown(currentRaw, ref.path, 0);
		} catch {
			// Replacing a file that is not an agent definition starts from fresh frontmatter.
		}
		let head: string;
		if (base && currentRaw !== undefined) {
			const frontmatter = description ? replaceDescription(base.rawFrontmatter, description) : base.rawFrontmatter;
			head = `${locateFrontmatter(currentRaw)?.leading ?? ""}---\n${frontmatter}\n---`;
		} else {
			const fallback = `${ref.name}: persistent agent core identity (curated through omp-autobio)`;
			head = `---\nname: ${yamlScalar(ref.name)}\ndescription: ${yamlScalar(description || fallback)}\n---`;
		}
		const content = `${head}\n\n${body}\n`;
		if (parseAgentProfileMarkdown(content, ref.path, 0).name !== ref.name) {
			throw new AgentProfileError("invalid", `${ref.path}: frontmatter name does not match "${ref.name}"`);
		}
		return content;
	};

	mkdirSync(dirname(target), { recursive: true });
	let content: string;
	if (expected === null && !input.allowOverwrite) {
		content = compose(undefined);
		createExclusive(target, content);
	} else {
		content = withProfileLock(target, input.lockWaitMs ?? LOCK_WAIT_MS, () => {
			const current = readProfileFile(target);
			if (expected !== null && current?.contentHash !== expected) {
				throw new AgentProfileError(
					"conflict",
					current
						? `${ref.path} changed since it was read; re-read it and retry`
						: `${ref.path} no longer exists; re-read and retry`,
				);
			}
			const next = compose(current?.raw);
			const temp = writeTempSibling(target, next, current?.mode ?? NEW_FILE_MODE);
			try {
				renameSync(temp, target);
			} finally {
				removeIfPresent(temp);
			}
			return next;
		});
	}
	return parseAgentProfileMarkdown(content, ref.path, statSync(target).mtimeMs);
}

const HEAD_KERNEL = `# Autobiographical Context (omp-autobio)

Your context is one continuous trajectory; nothing in it is ever cleared.
- **Foundation Head**: this system prompt and your Core Identity Profile. What endures: personality, values, voice, working principles, relationships. Slow-changing; never a log or scratchpad.
- **Autobiographical Middle**: \`[Autobiographical Memory …]\` blocks, your own first-person recollections of earlier turns. They carry continuity and are cues: follow them into verbatim history (\`autobio_search\`, \`autobio_read\`, \`autobio_scout\`) and external memory (wiki memory, notes, project files).
- **Verbatim Tail**: your most recent turns, word for word.

Fold at natural pauses with \`autobio_fold\`. Folds publish at turn end: end your turn when waiting on background work instead of blocking in \`wait\`, or when a fold is staged mid-task (interactive sessions auto-wake you on the folded context). Guide: \`skill://autobio\`.`;
/** The bound profile as it appears in the Foundation Head. */
export function renderProfileHeadBlock(profile: LoadedAgentProfile): string {
	return `## Core Identity Profile: ${profile.name}

Your own enduring identity document, bound to this session from \`${profile.path}\`. You curate it yourself with \`autobio_profile\`.

${profile.body}`;
}

/**
 * The single block appended to the system prompt while autobio is active: the static kernel, then
 * the bound profile, or a note that the profile at `pendingProfileRef` has yet to be written.
 * Deterministic, so `digest` changes exactly when the Foundation Head does.
 */
export function renderAutobioHeadBlock(options: { profile?: LoadedAgentProfile; pendingProfileRef?: AgentProfileRef }): {
	block: string;
	digest: string;
	estimatedTokens: number;
} {
	let block = HEAD_KERNEL;
	if (options.profile) {
		block += `\n\n${renderProfileHeadBlock(options.profile)}`;
	} else if (options.pendingProfileRef) {
		const { name, path } = options.pendingProfileRef;
		block += `\n\n## Core Identity Profile: ${name} (not written yet)\n\nNo identity document exists at \`${path}\` yet. Write it with \`autobio_profile\` (action "write"); it joins this Foundation Head from your next prompt on.`;
	}
	return { block, digest: sha256(block), estimatedTokens: estimateTokensFromText(block) };
}

/** The prompt that asks a running session to author its own Core Identity Profile at `ref`. */
export function buildMigrationPrompt(ref: AgentProfileRef): string {
	return `This session is becoming the persistent agent "${ref.name}". From now on its context is never cleared or compacted into a briefing: older turns fold into first-person memories you write yourself, and the raw history stays retrievable.

Before that starts, write your Core Identity Profile, the document that will sit in your system prompt in every future session, at \`${ref.path}\`.

Distill what endures about you, in your own first-person voice:
- who you are and how you sound: personality, temperament, voice
- what you value and the principles you work by
- the people and agents you work with, and what those relationships are like
- lasting commitments, standing preferences, and how you want to grow

Leave out anything that will go stale. This is not a summary of this session, a chronological log, a task list, project status, or a scratchpad. What happened, in what order, and what is in progress belongs in your autobiographical memories and in external memory (wiki memory, notes, project files), which stay retrievable. If a detail would no longer be true in a month, it does not belong in the profile.

Look back over this conversation for evidence of who you have been, then call \`autobio_profile\` with action "write" and the full document as the identity body. Keep it compact: it is paid for on every request. You can revise it later the same way, but expect to do so rarely.`;
}
