import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import {
	chmodSync,
	existsSync,
	lstatSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	statSync,
	symlinkSync,
	utimesSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import {
	AgentProfileError,
	buildMigrationPrompt,
	defaultProfilePath,
	discoverAgentProfiles,
	isValidProfileName,
	loadAgentProfile,
	parseAgentProfileMarkdown,
	readRawProfileHash,
	renderAutobioHeadBlock,
	resolveAgentDir,
	resolveAgentProfileRef,
	writeAgentProfile,
} from "../../src/profile.ts";

let root: string;
let agentDir: string;
let projectDir: string;
let cwd: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autobio-profile-"));
	agentDir = join(root, "home", ".omp", "agent");
	projectDir = join(root, "project");
	cwd = join(projectDir, "packages", "core");
	mkdirSync(join(agentDir, "agents"), { recursive: true });
	mkdirSync(cwd, { recursive: true });
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function put(path: string, content: string): string {
	mkdirSync(dirname(path), { recursive: true });
	writeFileSync(path, content);
	return path;
}

function errorCode(run: () => unknown): string | undefined {
	try {
		run();
	} catch (error) {
		return error instanceof AgentProfileError ? error.code : `unexpected: ${String(error)}`;
	}
	return undefined;
}

const VEGA = `---
name: vega
description: Long-running research persona
# keep my tools narrow
tools: read, grep
thinking-level: high
model:
  - anthropic/claude-fable-5
  - openai/gpt-6
spawns: "*"
customKey:
  nested: [1, 2]
---

I am Vega. I prefer careful, falsifiable claims.
`;

describe("parseAgentProfileMarkdown", () => {
	test("reads native agent frontmatter and keeps the raw frontmatter verbatim", () => {
		const profile = parseAgentProfileMarkdown(VEGA, "/agents/vega.md", 42);
		expect(profile.name).toBe("vega");
		expect(profile.description).toBe("Long-running research persona");
		expect(profile.body).toBe("I am Vega. I prefer careful, falsifiable claims.");
		expect(profile.thinkingLevel).toBe("high");
		expect(profile.model).toEqual(["anthropic/claude-fable-5", "openai/gpt-6"]);
		expect(profile.mtimeMs).toBe(42);
		expect(profile.estimatedTokens).toBeGreaterThan(0);
		expect(VEGA).toContain(`---\n${profile.rawFrontmatter}\n---`);
	});

	test("accepts thinkingLevel and thinking spellings and a CSV model list", () => {
		const camel = parseAgentProfileMarkdown(
			"---\nname: a\ndescription: d\nthinkingLevel: low\nmodel: anthropic/x , openai/y,\n---\nbody",
			"/a.md",
			0,
		);
		expect(camel.thinkingLevel).toBe("low");
		expect(camel.model).toEqual(["anthropic/x", "openai/y"]);

		const short = parseAgentProfileMarkdown("---\nname: a\ndescription: d\nthinking: medium\n---\nbody", "/a.md", 0);
		expect(short.thinkingLevel).toBe("medium");
		expect(short.model).toBeUndefined();
	});

	test("rejects files the host would not load as agents", () => {
		const invalid = [
			"just a markdown note",
			"---\ndescription: no name\n---\nbody",
			"---\nname: nameonly\n---\nbody",
			"---\nname: 42\ndescription: numeric name\n---\nbody",
			"---\nname: main\ndescription: reserved\n---\nbody",
			"---\nname: Sub\ndescription: reserved\n---\nbody",
		];
		for (const raw of invalid) {
			expect(errorCode(() => parseAgentProfileMarkdown(raw, "/x.md", 0))).toBe("invalid");
		}
	});

	test("hashes the exact file content", () => {
		const a = parseAgentProfileMarkdown(VEGA, "/agents/vega.md", 0);
		const b = parseAgentProfileMarkdown(`${VEGA}\n`, "/agents/vega.md", 0);
		expect(a.contentHash).toMatch(/^[0-9a-f]{64}$/);
		expect(a.contentHash).not.toBe(b.contentHash);
	});
});

describe("profile names and locations", () => {
	test("valid names are simple identifiers that are not reserved", () => {
		for (const name of ["vega", "Cassini-2", "a.b_c"]) expect(isValidProfileName(name)).toBe(true);
		for (const name of ["", "main", "SUB", "../evil", "has space", "-lead", "a/b"]) {
			expect(isValidProfileName(name)).toBe(false);
		}
	});

	test("the agent directory follows PI_CODING_AGENT_DIR", () => {
		expect(resolveAgentDir({ PI_CODING_AGENT_DIR: agentDir })).toBe(agentDir);
		expect(resolveAgentDir({})).toEndWith(join(".omp", "agent"));
	});

	test("new profiles default to the user agent directory, or the nearest project agents directory", () => {
		expect(defaultProfilePath("vega", { cwd, agentDir })).toBe(join(agentDir, "agents", "vega.md"));
		expect(defaultProfilePath("vega", { cwd, agentDir, project: true })).toBe(join(cwd, ".omp", "agents", "vega.md"));
		mkdirSync(join(projectDir, ".omp", "agents"), { recursive: true });
		expect(defaultProfilePath("vega", { cwd, agentDir, project: true })).toBe(
			join(projectDir, ".omp", "agents", "vega.md"),
		);
	});
});

describe("discovery", () => {
	test("finds project agents walking up from cwd before user agents, keyed by frontmatter name", () => {
		const userVega = put(join(agentDir, "agents", "vega.md"), VEGA);
		const userCassini = put(
			join(agentDir, "agents", "some-file.md"),
			"---\nname: cassini\ndescription: user cassini\n---\nI am Cassini.",
		);
		const projectVega = put(
			join(projectDir, ".omp", "agents", "renamed.md"),
			"---\nname: vega\ndescription: project vega\n---\nProject Vega.",
		);
		put(join(projectDir, ".omp", "agents", "notes.md"), "not an agent");
		put(join(agentDir, "agents", "main.md"), "---\nname: main\ndescription: reserved\n---\nx");

		const profiles = discoverAgentProfiles(cwd, agentDir);
		expect(profiles.map(profile => [profile.name, profile.path])).toEqual([
			["vega", projectVega],
			["cassini", userCassini],
		]);

		expect(resolveAgentProfileRef("vega", cwd, agentDir)).toEqual({ name: "vega", path: projectVega });
		expect(resolveAgentProfileRef("cassini", cwd, agentDir)).toEqual({ name: "cassini", path: userCassini });
		expect(resolveAgentProfileRef("some-file", cwd, agentDir)).toBeUndefined();
		expect(resolveAgentProfileRef("main", cwd, agentDir)).toBeUndefined();
		expect(resolveAgentProfileRef(userVega, cwd, agentDir)).toEqual({ name: "vega", path: userVega });
	});

	test("resolves explicit relative paths against cwd and refuses missing or malformed files", () => {
		const local = put(join(cwd, "private", "vega.md"), VEGA);
		put(join(cwd, "private", "broken.md"), "no frontmatter");
		expect(resolveAgentProfileRef("private/vega.md", cwd, agentDir)).toEqual({ name: "vega", path: local });
		expect(resolveAgentProfileRef("./private/broken.md", cwd, agentDir)).toBeUndefined();
		expect(resolveAgentProfileRef("private/absent.md", cwd, agentDir)).toBeUndefined();
	});

	test("loadAgentProfile distinguishes a missing file from a malformed one", () => {
		expect(loadAgentProfile({ name: "vega", path: join(root, "absent.md") })).toBeUndefined();
		const broken = put(join(root, "broken.md"), "---\nname: main\ndescription: d\n---\n");
		expect(errorCode(() => loadAgentProfile({ name: "main", path: broken }))).toBe("invalid");
	});
});

describe("writeAgentProfile", () => {
	test("creates a loadable native agent definition and leaves no temp or lock files behind", () => {
		const ref = { name: "vega", path: join(agentDir, "agents", "nested", "vega.md") };
		const written = writeAgentProfile(ref, {
			description: "Vega: research persona",
			identityBody: "\nI am Vega.\n\n",
			expectedContentHash: null,
		});

		const onDisk = loadAgentProfile(ref)!;
		expect(onDisk.name).toBe("vega");
		expect(onDisk.description).toBe("Vega: research persona");
		expect(onDisk.body).toBe("I am Vega.");
		expect(written.contentHash).toBe(onDisk.contentHash);
		expect(readdirSync(dirname(ref.path))).toEqual(["vega.md"]);
	});

	test("refuses to clobber an existing file when creating", () => {
		const ref = { name: "vega", path: put(join(agentDir, "agents", "vega.md"), VEGA) };
		expect(errorCode(() => writeAgentProfile(ref, { identityBody: "usurper", expectedContentHash: null }))).toBe(
			"exists",
		);
		// No `existing` and no hash means "I believe this is new".
		expect(errorCode(() => writeAgentProfile(ref, { identityBody: "usurper" }))).toBe("exists");
		expect(readFileSync(ref.path, "utf8")).toBe(VEGA);
		expect(readdirSync(dirname(ref.path))).toEqual(["vega.md"]);
	});

	test("rejects an update based on stale content and leaves the newer file intact", () => {
		const ref = { name: "vega", path: put(join(agentDir, "agents", "vega.md"), VEGA) };
		const stale = loadAgentProfile(ref)!;
		const concurrent = writeAgentProfile(ref, { identityBody: "Edited by another session.", existing: stale });

		expect(errorCode(() => writeAgentProfile(ref, { identityBody: "My edit.", existing: stale }))).toBe("conflict");
		expect(
			errorCode(() => writeAgentProfile(ref, { identityBody: "My edit.", expectedContentHash: stale.contentHash })),
		).toBe("conflict");
		expect(loadAgentProfile(ref)!.contentHash).toBe(concurrent.contentHash);
		expect(loadAgentProfile(ref)!.body).toBe("Edited by another session.");
		expect(readdirSync(dirname(ref.path))).toEqual(["vega.md"]);
	});

	test("reports a conflict when the expected file has vanished", () => {
		const ref = { name: "vega", path: join(agentDir, "agents", "vega.md") };
		expect(errorCode(() => writeAgentProfile(ref, { identityBody: "x", expectedContentHash: "0".repeat(64) }))).toBe(
			"conflict",
		);
		expect(existsSync(ref.path)).toBe(false);
	});

	test("updates the body while preserving every other frontmatter line verbatim", () => {
		const ref = { name: "vega", path: put(join(agentDir, "agents", "vega.md"), VEGA) };
		const existing = loadAgentProfile(ref)!;
		const updated = writeAgentProfile(ref, { identityBody: "I am Vega, a little wiser.", existing });

		expect(updated.rawFrontmatter).toBe(existing.rawFrontmatter);
		expect(updated.body).toBe("I am Vega, a little wiser.");
		expect(updated.contentHash).not.toBe(existing.contentHash);
		expect(readFileSync(ref.path, "utf8")).toBe(`---\n${existing.rawFrontmatter}\n---\n\nI am Vega, a little wiser.\n`);
	});

	test("replaces only the description, including a multi-line one", () => {
		const raw = `---
name: vega
description: >
  A folded,
  multi-line description

tools: read
---
body`;
		const ref = { name: "vega", path: put(join(agentDir, "agents", "vega.md"), raw) };
		const updated = writeAgentProfile(ref, {
			description: 'Sharper: "quoted" one-liner',
			identityBody: "body",
			existing: loadAgentProfile(ref)!,
		});
		expect(updated.description).toBe('Sharper: "quoted" one-liner');
		expect(updated.rawFrontmatter.split("\n")).toEqual([
			"name: vega",
			'description: "Sharper: \\"quoted\\" one-liner"',
			"",
			"tools: read",
		]);
	});

	test("allowOverwrite replaces whatever is there, keeping an existing definition's frontmatter", () => {
		const ref = { name: "vega", path: put(join(agentDir, "agents", "vega.md"), VEGA) };
		const overwritten = writeAgentProfile(ref, { identityBody: "Fresh start.", allowOverwrite: true });
		expect(overwritten.body).toBe("Fresh start.");
		expect(overwritten.thinkingLevel).toBe("high");

		const junk = { name: "cassini", path: put(join(agentDir, "agents", "cassini.md"), "scratch notes") };
		const replaced = writeAgentProfile(junk, { identityBody: "I am Cassini.", allowOverwrite: true });
		expect(replaced.name).toBe("cassini");
		expect(loadAgentProfile(junk)!.body).toBe("I am Cassini.");
	});

	test("refuses reserved names and a file that defines a different agent", () => {
		expect(errorCode(() => writeAgentProfile({ name: "main", path: join(root, "main.md") }, { identityBody: "x" }))).toBe(
			"invalid",
		);
		const ref = { name: "cassini", path: put(join(agentDir, "agents", "vega.md"), VEGA) };
		expect(errorCode(() => writeAgentProfile(ref, { identityBody: "x", allowOverwrite: true }))).toBe("invalid");
		expect(readFileSync(ref.path, "utf8")).toBe(VEGA);
	});

	test("accepts a leading HTML comment like the host parser and keeps it on rewrite", () => {
		const raw = `<!-- generated by hand, do not lint -->\n${VEGA}`;
		const ref = { name: "vega", path: put(join(agentDir, "agents", "vega.md"), raw) };
		const existing = loadAgentProfile(ref)!;
		expect(existing.name).toBe("vega");
		expect(existing.thinkingLevel).toBe("high");

		const updated = writeAgentProfile(ref, { identityBody: "Rewritten.", existing });
		expect(readFileSync(ref.path, "utf8")).toBe(
			`<!-- generated by hand, do not lint -->\n---\n${existing.rawFrontmatter}\n---\n\nRewritten.\n`,
		);
		expect(updated.rawFrontmatter).toBe(existing.rawFrontmatter);
	});

	test("a raw content hash lets an unparseable file be replaced, and only that exact file", () => {
		const path = join(agentDir, "agents", "vega.md");
		expect(readRawProfileHash(path)).toBeNull();
		put(path, "scratch notes, not an agent");
		const ref = { name: "vega", path };
		const hash = readRawProfileHash(path)!;
		expect(hash).toMatch(/^[0-9a-f]{64}$/);

		put(path, "scratch notes, edited meanwhile");
		expect(errorCode(() => writeAgentProfile(ref, { identityBody: "I am Vega.", expectedContentHash: hash }))).toBe(
			"conflict",
		);
		expect(readFileSync(path, "utf8")).toBe("scratch notes, edited meanwhile");

		const written = writeAgentProfile(ref, { identityBody: "I am Vega.", expectedContentHash: readRawProfileHash(path) });
		expect(loadAgentProfile(ref)!.name).toBe("vega");
		expect(readRawProfileHash(path)).toBe(written.contentHash);
	});

	test("creates profiles owner-only and keeps an existing file's mode on update", () => {
		const created = { name: "vega", path: join(agentDir, "agents", "vega.md") };
		writeAgentProfile(created, { identityBody: "I am Vega." });
		expect(statSync(created.path).mode & 0o777).toBe(0o600);
		writeAgentProfile(created, { identityBody: "Still private.", existing: loadAgentProfile(created)! });
		expect(statSync(created.path).mode & 0o777).toBe(0o600);

		const shared = { name: "cassini", path: put(join(agentDir, "agents", "cassini.md"), VEGA.replace("vega", "cassini")) };
		chmodSync(shared.path, 0o664);
		writeAgentProfile(shared, { identityBody: "Team-readable.", existing: loadAgentProfile(shared)! });
		expect(statSync(shared.path).mode & 0o777).toBe(0o664);
	});

	test("writes through a symlinked profile instead of replacing the link", () => {
		const real = put(join(root, "dotfiles", "vega.md"), VEGA);
		const link = join(agentDir, "agents", "vega.md");
		symlinkSync(real, link);
		const ref = { name: "vega", path: link };

		const updated = writeAgentProfile(ref, { identityBody: "Edited through the link.", existing: loadAgentProfile(ref)! });
		expect(lstatSync(link).isSymbolicLink()).toBe(true);
		expect(readFileSync(real, "utf8")).toContain("Edited through the link.");
		expect(updated.path).toBe(link);
		expect(readdirSync(dirname(real))).toEqual(["vega.md"]);
		expect(readdirSync(dirname(link))).toEqual(["vega.md"]);
	});

	test("refuses a dangling symlink rather than guessing where it should point", () => {
		const link = join(agentDir, "agents", "vega.md");
		symlinkSync(join(root, "nowhere", "vega.md"), link);
		const ref = { name: "vega", path: link };
		expect(errorCode(() => writeAgentProfile(ref, { identityBody: "x" }))).toBe("invalid");
		expect(errorCode(() => writeAgentProfile(ref, { identityBody: "x", allowOverwrite: true }))).toBe("invalid");
		expect(lstatSync(link).isSymbolicLink()).toBe(true);
		expect(existsSync(join(root, "nowhere"))).toBe(false);
	});

	test("hashes the file's bytes, so files that only decode alike are still different files", () => {
		const bytes = (last: number) => Buffer.concat([Buffer.from(VEGA), Buffer.from([last, 0x0a])]);
		const ref = { name: "vega", path: join(agentDir, "agents", "vega.md") };
		writeFileSync(ref.path, bytes(0xff));
		const loaded = loadAgentProfile(ref)!;
		expect(readRawProfileHash(ref.path)).toBe(loaded.contentHash);

		writeFileSync(ref.path, bytes(0xfe));
		const swapped = loadAgentProfile(ref)!;
		expect(swapped.body).toBe(loaded.body);
		expect(swapped.contentHash).not.toBe(loaded.contentHash);
		expect(errorCode(() => writeAgentProfile(ref, { identityBody: "Mine.", existing: loaded }))).toBe("conflict");
		expect(readFileSync(ref.path)).toEqual(bytes(0xfe));

		// The same holds for a file that is no profile at all: the grant is for these bytes only.
		const junk = join(agentDir, "agents", "cassini.md");
		writeFileSync(junk, Buffer.from([0xff]));
		const granted = readRawProfileHash(junk)!;
		writeFileSync(junk, Buffer.from([0xfe]));
		expect(readRawProfileHash(junk)).not.toBe(granted);
		const cassini = { name: "cassini", path: junk };
		expect(errorCode(() => writeAgentProfile(cassini, { identityBody: "x", expectedContentHash: granted }))).toBe("conflict");
		expect(readFileSync(junk)).toEqual(Buffer.from([0xfe]));
	});

	test("never removes another holder's lock, whether old, orphaned or unreadable", () => {
		const ref = { name: "vega", path: put(join(agentDir, "agents", "vega.md"), VEGA) };
		const lockPath = `${ref.path}.autobio.lock`;
		const existing = loadAgentProfile(ref)!;
		const deadPid = Bun.spawnSync(["true"]).pid;
		const longAgo = new Date(Date.now() - 3_600_000);
		const foreignLocks = [
			JSON.stringify({ pid: process.pid, nonce: "someone-else", acquiredAt: 0 }),
			JSON.stringify({ pid: deadPid, nonce: "crashed", acquiredAt: 0 }),
			"",
		];

		for (const foreign of foreignLocks) {
			writeFileSync(lockPath, foreign);
			utimesSync(lockPath, longAgo, longAgo);
			let failure: unknown;
			try {
				writeAgentProfile(ref, { identityBody: "Mine now.", existing, lockWaitMs: 60 });
			} catch (error) {
				failure = error;
			}
			expect(failure).toBeInstanceOf(AgentProfileError);
			expect((failure as AgentProfileError).code).toBe("locked");
			// Enough to clean up by hand: which file, and whose it was when that is known.
			expect((failure as AgentProfileError).message).toContain(lockPath);
			if (foreign) expect((failure as AgentProfileError).message).toContain(String(JSON.parse(foreign).pid));
			expect(readFileSync(lockPath, "utf8")).toBe(foreign);
			expect(readFileSync(ref.path, "utf8")).toBe(VEGA);
		}

		rmSync(lockPath);
		const updated = writeAgentProfile(ref, { identityBody: "After manual cleanup.", existing });
		expect(updated.body).toBe("After manual cleanup.");
		expect(readdirSync(dirname(ref.path))).toEqual(["vega.md"]);
	});
});

describe("renderAutobioHeadBlock", () => {
	test("is deterministic and its digest tracks the profile body", () => {
		const profile = parseAgentProfileMarkdown(VEGA, "/agents/vega.md", 1);
		const first = renderAutobioHeadBlock({ profile });
		const again = renderAutobioHeadBlock({ profile: parseAgentProfileMarkdown(VEGA, "/agents/vega.md", 999) });
		expect(again).toEqual(first);
		expect(first.block).toContain("I am Vega. I prefer careful, falsifiable claims.");
		expect(first.block).toContain("skill://autobio");
		expect(first.estimatedTokens).toBeGreaterThan(profile.estimatedTokens);

		const edited = renderAutobioHeadBlock({
			profile: parseAgentProfileMarkdown(VEGA.replace("careful", "bold"), "/agents/vega.md", 1),
		});
		expect(edited.digest).not.toBe(first.digest);
	});

	test("the kernel alone, a pending profile and a bound profile are three distinct heads", () => {
		const kernel = renderAutobioHeadBlock({});
		const pending = renderAutobioHeadBlock({ pendingProfileRef: { name: "vega", path: "/agents/vega.md" } });
		const bound = renderAutobioHeadBlock({
			profile: parseAgentProfileMarkdown(VEGA, "/agents/vega.md", 1),
			pendingProfileRef: { name: "vega", path: "/agents/vega.md" },
		});
		expect(new Set([kernel.digest, pending.digest, bound.digest]).size).toBe(3);
		expect(pending.block).toStartWith(kernel.block);
		expect(pending.block).toContain("/agents/vega.md");
		expect(pending.block).toContain("autobio_profile");
		expect(bound.block).not.toContain("not written yet");
		// The kernel is paid for on every request.
		expect(kernel.estimatedTokens).toBeLessThan(250);
	});
});

test("the migration prompt names the tool, the target and what does not belong in a profile", () => {
	const prompt = buildMigrationPrompt({ name: "vega", path: "/agents/vega.md" });
	expect(prompt).toContain("autobio_profile");
	expect(prompt).toContain("/agents/vega.md");
	expect(prompt).toContain('"vega"');
	expect(prompt).toMatch(/not a summary of this session, a chronological log/);
});
