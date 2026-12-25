// Hermetic end-to-end suite: the real compiled omp binary against the scripted mock provider, one
// fresh temp tree per scenario and one omp process per prompt (`-p`, then `--continue`).
// `bun test/e2e/run.ts [scenario ids…] [--keep]`.

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { resolveOmpBin, stripNodeModulesBins } from "../../scripts/omp-bin.ts";
import { CONFIG_ENTRY_TYPE, STATE_ENTRY_TYPE, SUPPORTED_HOST } from "../../src/env.ts";
import { OWNED_TOOL_NAMES } from "../../src/tools.ts";
import type { AutobioSessionConfigEntry, AutobioStateV1 } from "../../src/types.ts";
import { MockLlm, type Reply, type Script, tool, type WireRequest } from "./mock-llm.ts";

const REPO = join(import.meta.dir, "..", "..");
const PROVIDER = join(import.meta.dir, "provider.ts");
const PIN_MERGE_HARNESS = join(import.meta.dir, "pin-merge-harness.ts");
const OMP_BIN = resolveOmpBin();

const KERNEL_MARKER = "# Autobiographical Context (omp-autobio)";
const MEMORY_MARKER = "[Autobiographical Memory ";
/** A small fixed prompt and tool set keep the Head near 2.7k tokens, so an 8.4k budget folds within a few turns. */
const MINIMAL_ARGS = [
	"--system-prompt",
	"You are a persistent test agent.",
	"--tools",
	["read", ...OWNED_TOOL_NAMES].join(","),
	"--no-skills",
	"--no-rules",
	"--no-context-files",
	"--no-lsp",
];

interface RunResult {
	code: number | null;
	stdout: string;
	stderr: string;
	ms: number;
	/** Every request the mock served during this omp process. */
	requests: WireRequest[];
	/** The session model's conversation requests: no folds, scouts or host auxiliaries. */
	main: WireRequest[];
}

interface RunOptions {
	args?: string[];
	env?: Record<string, string>;
	/** Start a new session instead of continuing the newest one. */
	fresh?: boolean;
	/** Mock model id (default `persona`). */
	model?: string;
}

interface Ctx {
	T: string;
	repo: string;
	agent: string;
	sessions: string;
	mock: MockLlm;
	runs: RunResult[];
}

interface SessionEntry {
	type: string;
	id?: string;
	customType?: string;
	data?: unknown;
	details?: unknown;
	title?: string;
	message?: { role: string; content: unknown };
}

class Checks {
	readonly failures: string[] = [];
	ok(cond: unknown, what: string): void {
		if (!cond) this.failures.push(what);
	}
	eq(actual: unknown, expected: unknown, what: string): void {
		const a = JSON.stringify(actual);
		const e = JSON.stringify(expected);
		if (a !== e) this.failures.push(`${what}: expected ${e}, got ${a}`);
	}
}

const isFold = (r: WireRequest): boolean => r.system.includes("writing your own autobiographical memory");
const isRangeSummary = (r: WireRequest): boolean => r.system.includes("merged back into a parent");
const isScout = (r: WireRequest): boolean => r.system.includes("read-only retrieval scout");
/** Everything one request put on the wire as text: system prompt and every message. */
const wireText = (r: WireRequest): string => `${r.system}\n${r.transcript}`;

async function runOmp(c: Ctx, prompt: string, options: RunOptions = {}): Promise<RunResult> {
	const cmd = [
		OMP_BIN,
		"-p",
		prompt,
		"--model",
		`mock/${options.model ?? "persona"}`,
		"--thinking",
		"high",
		"--no-extensions",
		// The provider loads first so its planted compression controls reach the autobio scrubber.
		"-e",
		PROVIDER,
		"-e",
		REPO,
		"--session-dir",
		c.sessions,
		"--max-time",
		"120",
		"--no-title",
		...(options.fresh || c.runs.length === 0 ? [] : ["--continue"]),
		...(options.args ?? []),
	];
	const env: Record<string, string> = {
		...(process.env as Record<string, string>),
		PATH: stripNodeModulesBins(process.env.PATH),
		HOME: c.T,
		PI_CODING_AGENT_DIR: c.agent,
		OMP_AUTOBIO_CONFIG: join(c.T, "no-global-config.json"),
		MOCK_PORT: String(c.mock.port),
		NO_COLOR: "1",
		...options.env,
	};
	const before = c.mock.log.length;
	const started = performance.now();
	const proc = Bun.spawn(cmd, { cwd: c.repo, env, stdout: "pipe", stderr: "pipe" });
	const [stdout, stderr] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text()]);
	const code = await proc.exited;
	const requests = c.mock.log.slice(before);
	const result: RunResult = {
		code,
		stdout,
		stderr,
		ms: performance.now() - started,
		requests,
		main: requests.filter(r => r.rule !== -2 && !isFold(r) && !isScout(r) && !isRangeSummary(r)),
	};
	c.runs.push(result);
	return result;
}

function sessionFiles(c: Ctx): string[] {
	if (!existsSync(c.sessions)) return [];
	return readdirSync(c.sessions, { withFileTypes: true })
		.filter(entry => entry.isFile() && entry.name.endsWith(".jsonl"))
		.map(entry => join(c.sessions, entry.name))
		.sort();
}

function readSession(path: string): { raw: string; entries: SessionEntry[] } {
	const raw = readFileSync(path, "utf8");
	return { raw, entries: raw.split("\n").filter(Boolean).map(line => JSON.parse(line) as SessionEntry) };
}

function states(entries: SessionEntry[]): AutobioStateV1[] {
	return entries.filter(e => e.type === "custom" && e.customType === STATE_ENTRY_TYPE).map(e => e.data as AutobioStateV1);
}

function sessionConfig(entry: SessionEntry): AutobioSessionConfigEntry | undefined {
	// Written by the extension under its own entry type; the shape is its contract.
	const data = entry.data as AutobioSessionConfigEntry | undefined;
	return data;
}

function writeProfile(path: string, name: string, body: string, extraFrontmatter = ""): void {
	mkdirSync(join(path, ".."), { recursive: true });
	writeFileSync(path, `---\nname: ${name}\ndescription: ${name} test persona\n${extraFrontmatter}---\n${body}\n`);
}

function writeWorkspaceConfig(c: Ctx, config: Record<string, unknown>): void {
	mkdirSync(join(c.repo, ".omp"), { recursive: true });
	writeFileSync(join(c.repo, ".omp", "autobio.json"), JSON.stringify(config, null, 2));
}

/**
 * Deterministic plain prose of about `chars` characters that names its turn at both ends. Plain
 * prose keeps the exact token count near the chars/4 estimate the budget geometry is planned with.
 */
function filler(turn: number, chars: number): string {
	const sentences: string[] = [`FILLER-T${turn}-BEGIN`];
	let length = 0;
	for (let i = 0; length < chars; i++) {
		const sentence = `Detail ${i} of turn ${turn}: the quiet river carried autumn leaves under the old stone bridge.`;
		sentences.push(sentence);
		length += sentence.length + 1;
	}
	sentences.push(`FILLER-T${turn}-END`);
	return sentences.join(" ");
}

function turnPrompt(turn: number, extra = ""): string {
	return `Turn ${turn}. Remember the code NEEDLE-T${turn}. ${extra}${filler(turn, 3_600)}`;
}

function needles(text: string): string[] {
	return [...new Set(text.match(/NEEDLE-T\d+/g) ?? [])];
}

/** Padding without repetition: pi-ai treats a reply that cycles the same sentence as a stalled stream. */
function distinctWords(stem: string, count: number): string {
	return Array.from({ length: count }, (_, i) => `${stem}${i}`).join(" ");
}

/** The fold model's reply: names the needles of exactly what it was shown, so memory content is checkable on the wire. */
function foldReply(req: WireRequest): Reply {
	const body = req.transcript;
	const merge = /<memories_to_merge ids="([^"]+)"/.exec(body);
	if (merge) {
		const merged = body.slice(body.indexOf("<memories_to_merge"), body.indexOf("</memories_to_merge>"));
		return { text: `MERGED-MEMORY of ${merge[1]}. I still recall ${needles(merged).join(", ")}. ${distinctWords("arc", 60)}` };
	}
	const span = body.slice(body.indexOf("<span_to_remember"), body.indexOf("</span_to_remember>"));
	const turns = /<span_to_remember turns="([^"]+)"/.exec(span)?.[1] ?? "?";
	// ~410 tokens once rendered as a memory block: two fit the scenario's Middle budget, three do not.
	return { text: `SPAN-MEMORY of turns ${turns}. I was asked to remember ${needles(span).join(", ")}. ${distinctWords("step", 180)}` };
}

/** The scout's reply: one true citation of the asked needle if its chunk has it, plus one invented quote. */
function scoutReply(req: WireRequest): Reply {
	const body = req.transcript;
	const wanted = /NEEDLE-T\d+/.exec(body.slice(body.indexOf("<question>")))?.[0];
	const findings: { entryId: string; quote: string; relevance: string }[] = [];
	for (const match of body.matchAll(/<entry id="([^"]+)"[^>]*>\n([\s\S]*?)\n<\/entry>/g)) {
		const [, entryId, text] = match;
		if (!entryId || !text || !wanted || !text.includes(`the code ${wanted}`)) continue;
		findings.push({ entryId, quote: `Remember the code ${wanted}`, relevance: "states the code" });
		findings.push({ entryId, quote: "this sentence never occurs in the entry", relevance: "invented" });
		break;
	}
	return { text: JSON.stringify({ findings }) };
}

interface Scenario {
	id: string;
	title: string;
	run: (c: Ctx, k: Checks) => Promise<void>;
}

const headProfile: Scenario = {
	id: "head-profile",
	title: "Head kernel and profile on the wire; autobio_profile curation activates on the next prompt",
	async run(c, k) {
		const profilePath = join(c.agent, "agents", "vega.md");
		writeProfile(profilePath, "vega", "I am Vega. PROFILE-NEEDLE-ONE. I value precision.", "color: blue\n");
		writeWorkspaceConfig(c, { enabled: true, agentProfile: "vega" });
		const script: Script = {
			rules: [
				{ when: r => r.last.includes("curate your profile"), times: 1, reply: { tools: [tool("autobio_profile", { action: "read" })] } },
				{
					when: r => r.last.startsWith("tool:") && r.last.includes("PROFILE-NEEDLE-ONE"),
					times: 1,
					reply: r => ({
						thinking: "I should refine my identity.",
						tools: [
							tool("autobio_profile", {
								action: "write",
								body: "I am Vega. PROFILE-NEEDLE-TWO. I value precision and candor.",
								expectedHash: /contentHash: (\w+)/.exec(r.last)?.[1] ?? "missing",
							}),
						],
					}),
				},
				{
					when: r => r.last.includes("try a stale write"),
					times: 1,
					reply: { tools: [tool("autobio_profile", { action: "write", body: "I am STALE-NEEDLE.", expectedHash: "0".repeat(64) })] },
				},
			],
			default: { text: "Done." },
		};
		c.mock.setScript(script);

		// `bound` reasoning is tied to its prefix: a Head change must take the earlier thinking off the wire.
		const first = await runOmp(c, "curate your profile", { model: "bound" });
		k.eq(first.code, 0, "run 1 exit code");
		k.eq(first.main.length, 3, "run 1 main requests (read, write, final)");
		for (const [i, r] of first.main.entries()) {
			k.ok(r.system.includes(KERNEL_MARKER), `run 1 request ${i + 1}: Head kernel in the system prompt`);
			k.ok(r.system.includes("PROFILE-NEEDLE-ONE"), `run 1 request ${i + 1}: profile body in the system prompt`);
			k.ok(!r.system.includes("PROFILE-NEEDLE-TWO"), `run 1 request ${i + 1}: a mid-turn profile write does not change the running prompt's Head`);
			k.eq(OWNED_TOOL_NAMES.filter(name => !r.tools.includes(name)), [], `run 1 request ${i + 1}: all owned tools offered`);
		}
		k.ok(first.main[0]?.system.includes("- autobio: Autobiographical context for a persistent agent"), "bundled skill listed as skill://autobio");
		k.ok(first.main[2]?.last.includes("becomes your Foundation Head at the start of your next prompt"), "write result announces next-prompt activation");
		const written = readFileSync(profilePath, "utf8");
		k.ok(written.includes("PROFILE-NEEDLE-TWO") && !written.includes("PROFILE-NEEDLE-ONE"), "profile body replaced on disk");
		k.ok(written.includes("name: vega") && written.includes("color: blue"), "frontmatter (incl. unfamiliar keys) preserved");

		const second = await runOmp(c, "who are you? then try a stale write", { model: "bound" });
		k.eq(second.code, 0, "run 2 exit code");
		k.ok(second.main[0]?.system.includes("PROFILE-NEEDLE-TWO"), "run 2: curated profile is in the Head");
		k.ok(!second.main[0]?.system.includes("PROFILE-NEEDLE-ONE"), "run 2: old profile body is gone from the Head");
		k.ok(second.main[1]?.last.includes("Profile not written (conflict)"), `stale expectedHash refused: ${second.main[1]?.last.slice(0, 160)}`);
		k.ok(!readFileSync(profilePath, "utf8").includes("STALE-NEEDLE"), "refused write left the file untouched");
		// Reasoning produced under the old Head is not replayed behind the new one.
		k.ok(!JSON.stringify(second.main[0]?.messages ?? []).includes("I should refine my identity."), "run 2: pre-change reasoning scrubbed from the wire");
		k.ok(JSON.stringify(first.main[2]?.messages ?? []).includes("I should refine my identity."), "run 1: the open tool loop kept its reasoning");

		const [file, ...others] = sessionFiles(c);
		k.eq(others.length, 0, "one session file across both processes");
		const recorded = states(readSession(file!).entries);
		k.eq(recorded.length, 2, "one state entry per Head digest");
		k.ok(recorded[0]?.lastSystemPromptDigest !== recorded[1]?.lastSystemPromptDigest, "Head digest changed with the profile");
		k.eq(recorded.map(s => s.prefixGeneration), [1, 2], "prefix generation bumped once per Head change");
		k.ok(typeof recorded[1]?.prefixCommitLeafEntryId === "string", "prefix commit leaf stamped for pre-change scrubbing");
	},
};

const foldsResume: Scenario = {
	id: "folds-resume",
	title: "Auto L1, agent fold with note, command fold with L2 halving, zero hindsight, resume across processes, all tools, payload scrubbing",
	async run(c, k) {
		writeProfile(join(c.agent, "agents", "vega.md"), "vega", "I am Vega. PROFILE-NEEDLE-ONE.");
		// Geometry with a ~2.24k Head and ~855-token turns (real o200k wire counts), each boundary clear:
		// auto threshold 6,336 (crossed by turn 5 at ~6.6k, not turn 4 at ~5.7k or turn 9 retrieval at ~6.1k),
		// Tail 1,100 (one turn), Middle ~1,076 (two ~450-token memories fit; three trigger L2 halving).
		writeWorkspaceConfig(c, {
			enabled: true,
			agentProfile: "vega",
			budgetTokens: 9_600,
			tailTokens: 1_100,
			softThresholdRatio: 0.56,
			autoThresholdRatio: 0.66,
			targetRatio: 0.46,
			minSummaryTokens: 100,
			maxSummaryTokens: 400,
			scoutModel: "mock/scout",
		});
		c.mock.setScript({
			rules: [
				// The first fold answers slower than the 2 s omp grants extensions at shutdown: a headless
				// run has to wait for it at its last agent_end, or no `-p` session would ever fold.
				{ when: isFold, times: 1, reply: req => ({ ...foldReply(req), delayMs: 2_500 }) },
				{ when: isFold, reply: foldReply },
				{ when: isScout, reply: scoutReply },
				{
					when: r => r.last.includes("please fold now"),
					times: 1,
					reply: { thinking: "A natural pause.", tools: [tool("autobio_fold", { note: "NOTE-NEEDLE resume with the parser", force: true })] },
				},
				{ when: r => r.last.includes("use your memory tools"), times: 1, reply: { tools: [tool("autobio_timeline")] } },
				{ when: r => r.last.startsWith("tool: # Autobio timeline"), times: 1, reply: { tools: [tool("autobio_search", { query: "NEEDLE-T2" })] } },
				{
					when: r => r.last.startsWith("tool:") && r.last.includes("· turn 2 ·"),
					times: 1,
					reply: { tools: [tool("autobio_read", { fromTurn: 2, toTurn: 2, maxChars: 1_000 })] },
				},
				{
					when: r => r.last.startsWith("tool:") && r.last.includes("FILLER-T2-BEGIN"),
					times: 1,
					// A regular expression: scanned in a worker thread inside the compiled host.
					reply: { tools: [tool("autobio_search", { query: "the code NEEDLE-T[34]\\b", regex: true, role: "user" })] },
				},
				{
					when: r => r.last.startsWith("tool:") && r.last.includes("· turn 3 ·") && r.last.includes("· turn 4 ·"),
					times: 1,
					// A second one in the same process: the single worker slot must have been released.
					reply: { tools: [tool("autobio_search", { query: "the code NEEDLE-T[56]\\b", regex: true, role: "user" })] },
				},
				{
					when: r => r.last.startsWith("tool:") && r.last.includes("· turn 5 ·") && r.last.includes("· turn 6 ·"),
					times: 1,
					reply: { tools: [tool("autobio_scout", { query: "Which entry states NEEDLE-T3?", scouts: 2 })] },
				},
			],
			default: { text: "Acknowledged." },
		});
		const run = (prompt: string, options: RunOptions = {}) => runOmp(c, prompt, { ...options, args: [...MINIMAL_ARGS, ...(options.args ?? [])] });

		// Turns 1-5: the fifth crosses the auto threshold and folds turns 1-4 in the background.
		for (let turn = 1; turn <= 4; turn++) {
			const r = await run(turnPrompt(turn));
			k.eq(r.code, 0, `turn ${turn} exit code`);
			k.eq(r.requests.filter(isFold).length, 0, `turn ${turn}: no fold below the auto threshold`);
			k.ok(!r.main[0]?.transcript.includes(MEMORY_MARKER), `turn ${turn}: no memory block yet`);
		}
		const fifth = await run(turnPrompt(5));
		const autoFolds = fifth.requests.filter(isFold);
		k.eq(autoFolds.length, 1, "turn 5: one automatic L1 fold");
		k.ok(autoFolds[0]?.transcript.includes('<span_to_remember turns="1-4">'), "auto fold covers turns 1-4 and leaves turn 5 as the Tail");
		k.ok(fifth.main.every(r => !r.transcript.includes(MEMORY_MARKER)), "turn 5: the fold never rewrites its own turn's requests");

		// Turn 6: a new process resumes behind the fold; the provider plants compression controls.
		const sixth = await run(turnPrompt(6), { env: { MOCK_INJECT_COMPRESSION: "1" } });
		const view6 = sixth.main[0]?.transcript ?? "";
		k.ok(view6.includes(`${MEMORY_MARKER}L1-001 · L1 · turns 1–4`), "turn 6: L1-001 memory block on the wire after resume");
		k.ok(view6.includes("SPAN-MEMORY of turns 1-4. I was asked to remember NEEDLE-T1, NEEDLE-T2, NEEDLE-T3, NEEDLE-T4."), "turn 6: memory carries the fold model's exact prose");
		k.ok(!/FILLER-T[1-4]-BEGIN/.test(view6), "turn 6: folded turns are no longer sent verbatim");
		k.ok(view6.includes("FILLER-T5-BEGIN") && view6.includes("FILLER-T5-END") && view6.includes("FILLER-T6-END"), "turn 6: Tail and new prompt are verbatim");
		k.eq(sixth.main[0]?.messages[0]?.role, "user", "memory block is a user message (no invented assistant provenance)");
		k.eq(sixth.main[0]?.body.truncation, "disabled", 'planted truncation:"auto" rewritten to "disabled"');
		k.ok(!("context_management" in (sixth.main[0]?.body ?? {})), "planted compaction context_management removed");

		// Turn 7: the agent folds at a pause, with a note to its future self.
		const seventh = await run(turnPrompt(7, "When done, please fold now. "));
		const toolFolds = seventh.requests.filter(isFold);
		k.eq(toolFolds.length, 1, "turn 7: autobio_fold ran one L1 fold");
		k.ok(toolFolds[0]?.transcript.includes('<span_to_remember turns="5-6">'), "agent fold covers turns 5-6");
		k.ok(toolFolds[0]?.transcript.includes("<earlier_memories") && toolFolds[0].transcript.includes("SPAN-MEMORY of turns 1-4"), "agent fold sees the earlier memory for continuity");
		k.ok(!wireText(toolFolds[0]!).includes("NOTE-NEEDLE"), "the note-to-future-self never reaches the fold prompt");
		const afterFold = seventh.main[1];
		k.ok(afterFold?.last.includes("Folded into L1-002") && afterFold.last.includes("takes effect when the current turn ends"), `fold tool result: ${afterFold?.last.slice(0, 200)}`);
		k.ok(afterFold?.last.includes("NOTE-NEEDLE"), "the note stays in the Tail (tool result)");
		k.ok(afterFold?.transcript.includes("FILLER-T5-BEGIN") && !afterFold.transcript.includes("L1-002 · L1"), "the open tool loop keeps its pre-fold view");
		k.ok(JSON.stringify(afterFold?.messages ?? []).includes("A natural pause."), "the open tool loop keeps its reasoning");

		// Turn 8, then an operator fold whose Middle overflows its budget: L1-003 plus an L2 merge.
		const eighth = await run(turnPrompt(8));
		const view8 = eighth.main[0]?.transcript ?? "";
		k.ok(view8.includes(`${MEMORY_MARKER}L1-001`) && view8.includes(`${MEMORY_MARKER}L1-002 · L1 · turns 5–6`), "turn 8: both L1 memories on the wire");
		k.ok(!/FILLER-T[1-6]-BEGIN/.test(view8) && view8.includes("FILLER-T7-BEGIN") && view8.includes("NOTE-NEEDLE"), "turn 8: turn 7 (with its note) is verbatim Tail");
		k.ok(view8.indexOf("L1-001") < view8.indexOf("L1-002") && view8.indexOf("L1-002") < view8.indexOf("FILLER-T7-BEGIN"), "turn 8: Middle precedes Tail in order");

		const command = await run("/autobio fold --force");
		k.eq(command.code, 0, "/autobio fold exit code");
		k.eq(command.main.length, 0, "/autobio fold runs no agent turn");
		const commandFolds = command.requests.filter(isFold);
		k.eq(commandFolds.length, 2, "/autobio fold: one L1 fold and one halving merge");
		k.ok(commandFolds[0]?.transcript.includes('<span_to_remember turns="7-7">'), "command fold covers turn 7");
		k.ok(commandFolds[1]?.transcript.includes('<memories_to_merge ids="L1-001, L1-002"'), "halving merges the two oldest memories");
		k.ok(!commandFolds[1]?.transcript.includes("SPAN-MEMORY of turns 7-7"), "halving does not see the newer memory");
		k.ok(command.stdout.includes("Folded into"), `/autobio fold report on stdout: ${command.stdout.slice(0, 200)}`);

		// Zero hindsight and same-model authorship, for every fold the session ever ran.
		const folds = c.mock.log.filter(isFold);
		for (const [i, fold] of folds.entries()) {
			const text = wireText(fold);
			const end = Number(/turns="\d+-(\d+)"/.exec(fold.transcript)?.[1] ?? "0");
			const later = needles(text).filter(needle => Number(needle.slice("NEEDLE-T".length)) > end);
			k.eq(later, [], `fold ${i + 1} (through turn ${end}): no needle from a later turn`);
			k.ok(!text.includes("PROFILE-NEEDLE"), `fold ${i + 1}: the living profile is not in the fold prompt`);
			k.ok(!text.includes(KERNEL_MARKER), `fold ${i + 1}: the session system prompt is not in the fold prompt`);
			k.eq(fold.tools, [], `fold ${i + 1}: no tool schemas`);
			k.eq(fold.model, "persona", `fold ${i + 1}: authored by the session model`);
		}

		// Turn 9: every retrieval tool, behind an L2 + L1 Middle.
		const ninth = await run(turnPrompt(9, "Then use your memory tools. "));
		k.eq(ninth.code, 0, "turn 9 exit code");
		const view9 = ninth.main[0]?.transcript ?? "";
		k.ok(/\[Autobiographical Memory L2-\d+ · L2 · turns 1–6/.test(view9), "turn 9: L2 memory on the wire");
		k.ok(view9.includes("MERGED-MEMORY of L1-001, L1-002. I still recall NEEDLE-T1, NEEDLE-T2, NEEDLE-T3, NEEDLE-T4, NEEDLE-T5, NEEDLE-T6."), "turn 9: L2 prose is the merge reply");
		k.ok(view9.includes(`${MEMORY_MARKER}L1-003 · L1 · turn 7`) && !view9.includes("SPAN-MEMORY of turns 1-4"), "turn 9: L1-003 kept, merged children gone");
		k.ok(!/FILLER-T[1-7]-BEGIN/.test(view9) && view9.includes("FILLER-T8-BEGIN"), "turn 9: only turn 8 onward is verbatim");
		const results = ninth.main.slice(1).map(r => r.last);
		k.ok(results[0]?.includes("L2-") && results[0].includes("L1-003"), `timeline lists the segments: ${results[0]?.slice(0, 120)}`);
		k.ok(results[1]?.includes("· turn 2 ·") && /· L2-\d+/.test(results[1] ?? ""), `search hit names its covering segment: ${results[1]?.slice(0, 200)}`);
		k.ok(results[2]?.includes("FILLER-T2-BEGIN") && results[2].includes("more: pass cursor"), `read returns folded history verbatim, paginated: ${results[2]?.slice(0, 120)}`);
		k.ok(
			results[3]?.includes("· turn 3 ·") && results[3].includes("· turn 4 ·") && !results[3].includes("· turn 2 ·"),
			`regex search (worker thread) hits exactly turns 3 and 4: ${results[3]?.slice(0, 200)}`,
		);
		k.ok(
			results[4]?.includes("· turn 5 ·") && results[4].includes("· turn 6 ·") && !results[4].includes("· turn 3 ·"),
			`a second regex search in the same process gets the worker slot back: ${results[4]?.slice(0, 200)}`,
		);
		k.ok(results[5]?.includes('"Remember the code NEEDLE-T3"') && results[5].includes("unverifiable finding(s) dropped"), `scout result: ${results[5]?.slice(-300)}`);
		k.ok(/[1-9]\d* unverifiable finding\(s\) dropped/.test(results[5] ?? ""), "scout dropped the invented quote");
		k.ok(ninth.ms < 1_500, `turn 9 with two regex searches did not wait out a regex timeout (${Math.round(ninth.ms)} ms)`);
		const scouts = ninth.requests.filter(isScout);
		k.ok(scouts.length >= 1 && scouts.length <= 2, `scout fan-out bounded by scouts:2 (got ${scouts.length})`);
		k.ok(scouts.every(r => r.model === "scout" && r.tools.length === 0), "scouts run on scoutModel without tools");

		// The raw log: one session, nothing compacted away, every prompt still there.
		const [file, ...others] = sessionFiles(c);
		k.eq(others.length, 0, "one session file across all processes");
		const { raw, entries } = readSession(file!);
		k.eq(entries.filter(e => e.type === "compaction").length, 0, "zero compaction entries");
		k.eq(entries.filter(e => e.type === "branch_summary").length, 0, "zero branch summaries");
		for (let turn = 1; turn <= 9; turn++) {
			k.ok(raw.includes(`FILLER-T${turn}-BEGIN`) && raw.includes(`FILLER-T${turn}-END`), `raw JSONL still holds turn ${turn} verbatim`);
		}
		k.eq(entries.filter(e => e.type === "message" && e.message?.role === "user").length, 9, "nine raw user messages");
		const final = states(entries).at(-1);
		k.eq(final?.segments.map(s => `${s.id}:L${s.level}:${s.startTurn}-${s.endTurn}`), ["L2-004:L2:1-6", "L1-003:L1:7-7"], "final Middle");
		k.eq(final?.segments[0]?.childIds, ["L1-001", "L1-002"], "L2 provenance");
		k.eq(final?.lastRolloverNote?.text, "NOTE-NEEDLE resume with the parser", "the newest note-to-future-self stays on the state for the timeline");
		k.eq(final?.stats.foldCount, 3, "three fold cycles recorded");
		k.ok(final?.segments.every(s => s.authoredByModel === "mock/persona"), "segments authored by the session model");
	},
};

const lifecycle: Scenario = {
	id: "lifecycle",
	title: "Default-off leaves the wire alone; /autobio enable, start and migrate work in the compiled host",
	async run(c, k) {
		writeProfile(join(c.agent, "agents", "vega.md"), "vega", "I am Vega. PROFILE-NEEDLE-ONE.");
		const novaPath = join(c.T, "private", "nova.md");
		c.mock.setScript({
			rules: [
				{
					when: r => r.last.includes("Core Identity Profile") && r.last.startsWith("user:"),
					times: 1,
					reply: { tools: [tool("autobio_profile", { action: "write", body: "I am Nova. NOVA-NEEDLE. I keep my word." })] },
				},
			],
			default: { text: "Acknowledged." },
		});

		const off = await runOmp(c, "hello", { env: { MOCK_INJECT_COMPRESSION: "1" } });
		k.eq(off.code, 0, "default-off exit code");
		k.ok(!off.main[0]?.system.includes(KERNEL_MARKER), "default-off: no kernel in the system prompt");
		k.eq(off.main[0]?.tools.filter(name => name.startsWith("autobio_")), [], "default-off: no autobio tool schemas");
		k.eq(off.main[0]?.body.truncation, "auto", "default-off: provider payload untouched");

		const enable = await runOmp(c, "/autobio enable");
		k.ok(enable.stdout.includes("Autobiographical context is on"), `/autobio enable report: ${enable.stdout.slice(0, 200)}`);
		const on = await runOmp(c, "hello again", { env: { MOCK_INJECT_COMPRESSION: "1" } });
		k.ok(on.main[0]?.system.includes(KERNEL_MARKER), "enabled session: kernel after resume in a new process");
		k.eq(OWNED_TOOL_NAMES.filter(name => !on.main[0]?.tools.includes(name)), [], "enabled session: all owned tools offered");
		k.eq(on.main[0]?.body.truncation, "disabled", "enabled session: provider payload scrubbed");
		const status = await runOmp(c, "/autobio status");
		k.ok(status.stdout.includes("omp-autobio: active") && status.stdout.includes("11 host setting(s) overridden"), `/autobio status: ${status.stdout.slice(0, 300)}`);
		const disable = await runOmp(c, "/autobio disable");
		k.ok(disable.stdout.includes("off for this session"), "/autobio disable report");
		const offAgain = await runOmp(c, "hello once more");
		k.ok(!offAgain.main[0]?.system.includes(KERNEL_MARKER), "disabled again: kernel gone");
		k.eq(offAgain.main[0]?.tools.filter(name => name.startsWith("autobio_")), [], "disabled again: owned tools withdrawn");

		// /autobio start: a new named session bound to the profile, usable from the next process.
		const start = await runOmp(c, "/autobio start vega");
		k.ok(start.stdout.includes('Started persistent session "vega"'), `/autobio start report: ${start.stdout.slice(0, 200)} ${start.stderr.slice(0, 200)}`);
		const files = sessionFiles(c);
		k.eq(files.length, 2, "/autobio start opened a second session file");
		const started = await runOmp(c, "who are you");
		k.ok(started.main[0]?.system.includes("PROFILE-NEEDLE-ONE"), "started session: profile in the Head");
		k.ok(!started.main[0]?.transcript.includes("hello again"), "started session: none of the previous session's history");
		const startedSession = sessionFiles(c)
			.map(readSession)
			.find(s => s.raw.includes("who are you"));
		k.eq(startedSession?.entries.find(e => e.type === "title")?.title, "vega", "started session is named after the profile");
		k.ok(
			startedSession?.entries.some(e => e.customType === CONFIG_ENTRY_TYPE && sessionConfig(e)?.agentProfile?.name === "vega"),
			"started session carries its config entry",
		);
		const missing = await runOmp(c, "/autobio start nobody");
		k.ok(missing.stderr.includes('No readable agent profile "nobody"'), "/autobio start refuses an unknown profile");
		k.eq(sessionFiles(c).length, 2, "a refused start opens no session");

		// /autobio migrate: bind a profile that does not exist yet and let the agent write it.
		const migrate = await runOmp(c, `/autobio migrate nova --path ${novaPath}`);
		k.eq(migrate.code, 0, "/autobio migrate exit code");
		const prompted = migrate.main[0];
		k.ok(prompted?.last.includes('persistent agent "nova"') && prompted.last.includes(novaPath), `migration prompt delivered as a user turn: ${prompted?.last.slice(0, 160)}`);
		k.ok(prompted?.system.includes(KERNEL_MARKER) && !prompted.system.includes("PROFILE-NEEDLE-ONE"), "migration turn: kernel present, previous profile detached from the Head");
		k.ok(prompted?.system.includes(novaPath), "migration turn: Head carries the pending-profile note");
		k.ok(existsSync(novaPath) && readFileSync(novaPath, "utf8").includes("NOVA-NEEDLE"), "the agent wrote the new profile");
		k.ok(readFileSync(novaPath, "utf8").includes("name: nova"), "new profile has native frontmatter");
		const migrated = await runOmp(c, "and now?");
		k.ok(migrated.main[0]?.system.includes("NOVA-NEEDLE"), "next prompt: the migrated profile is the Head");
		const clobber = await runOmp(c, `/autobio migrate nova --path ${novaPath}`);
		k.ok(clobber.stderr.includes("already exists"), "/autobio migrate refuses to clobber without --overwrite");
		k.eq(clobber.main.length, 0, "a refused migrate sends no prompt");
	},
};

const pinsReadOnlyMerge: Scenario = {
	id: "pins-readonly-merge",
	title: "Pinned fold barrier (autobio-pin), profileReadOnly enforcement, and read-only omp-autobio:summarize-range on compiled omp",
	async run(c, k) {
		const profilePath = join(c.agent, "agents", "vega.md");
		writeProfile(profilePath, "vega", "I am Vega. PARENT-PROFILE-BODY.");
		writeWorkspaceConfig(c, {
			enabled: true,
			agentProfile: "vega",
			profileReadOnly: true,
			budgetTokens: 9_600,
			tailTokens: 1_100,
			softThresholdRatio: 0.56,
			autoThresholdRatio: 0.9,
			targetRatio: 0.46,
			minSummaryTokens: 100,
			maxSummaryTokens: 400,
		});
		const extraArgs = [
			...MINIMAL_ARGS.slice(0, 3),
			["read", "test_summarize_range", ...OWNED_TOOL_NAMES].join(","),
			...MINIMAL_ARGS.slice(4),
			"-e",
			PIN_MERGE_HARNESS,
		];
		c.mock.setScript({
			rules: [
				{ when: isFold, reply: foldReply },
				{
					when: isRangeSummary,
					reply: req => ({
						text: `MERGE-SUMMARY: I worked on ${needles(req.transcript).join(", ")} under the fork pin.`,
					}),
				},
				{
					when: r => r.last.includes("try writing profile"),
					times: 1,
					reply: { tools: [tool("autobio_profile", { action: "read" })] },
				},
				{
					when: r => r.last.startsWith("tool:") && r.last.includes("readOnly: true"),
					times: 1,
					reply: {
						tools: [tool("autobio_profile", { action: "write", body: "ILLEGAL-FORK-MUTATION.", expectedHash: "deadbeef" })],
					},
				},
				{
					when: r => r.last.includes("run range merge"),
					times: 1,
					reply: { tools: [tool("test_summarize_range", { budgetTokens: 350, focus: "post-pin findings" })] },
				},
			],
			default: { text: "Acknowledged." },
		});

		// Turn 1 (pre-pin) + profileReadOnly check + compiled-omp identity bus verification.
		const identityLog = join(c.T, "identity-events.jsonl");
		const r1 = await runOmp(c, turnPrompt(1, "try writing profile. "), {
			args: extraArgs,
			env: { TEST_IDENTITY_LOG: identityLog },
		});
		k.eq(r1.code, 0, "run 1 exit code");
		k.ok(r1.main.at(-1)?.last.includes("read-only"), "autobio_profile write refused when profileReadOnly: true");
		k.ok(readFileSync(profilePath, "utf8").includes("PARENT-PROFILE-BODY."), "read-only profile file untouched on disk");
		const idEvents = existsSync(identityLog)
			? readFileSync(identityLog, "utf8")
					.trim()
					.split("\n")
					.filter(Boolean)
					.map(line => JSON.parse(line) as { kind: "changed" | "queried"; snapshot: Record<string, unknown> })
			: [];
		const queriedId = idEvents.find(e => e.kind === "queried")?.snapshot;
		const shutdownId = idEvents.filter(e => e.kind === "changed").at(-1)?.snapshot;
		k.ok(queriedId !== undefined, "omp-autobio:get-identity responded synchronously on companion session_start");
		k.eq(queriedId?.version, 1, "identity snapshot version");
		k.eq(queriedId?.active, true, "identity snapshot active on startup");
		k.eq(queriedId?.agentKind, "main", "identity snapshot agentKind");
		k.eq(queriedId?.profileName, "vega", "identity snapshot profileName");
		k.eq(queriedId?.profilePath, realpathSync(profilePath), "identity snapshot canonical profilePath");
		k.eq(queriedId?.profileReadOnly, true, "identity snapshot profileReadOnly");
		k.eq(queriedId?.personaName, "vega", "identity snapshot personaName");
		k.ok(!JSON.stringify(idEvents).includes("PARENT-PROFILE-BODY"), "identity events never leak profile body");
		k.eq(shutdownId?.active, false, "omp-autobio:identity-changed emitted active: false on session_shutdown");
		k.eq(shutdownId?.sessionId, queriedId?.sessionId, "shutdown identity matches sessionId");

		// Append pinned fork marker via test-pin command.
		const rPin = await runOmp(c, "/test-pin fork:e2e|FORK-PIN-NEEDLE: isolated child work", { args: extraArgs });
		k.eq(rPin.code, 0, "pin command exit code");

		// Turns 2 & 3 (post-pin).
		const r2 = await runOmp(c, turnPrompt(2), { args: extraArgs });
		k.eq(r2.code, 0, "post-pin turn 2 exit code");
		const r3 = await runOmp(c, turnPrompt(3), { args: extraArgs });
		k.eq(r3.code, 0, "post-pin turn 3 exit code");

		// Fold: must create separate pre-pin (L1-001) and post-pin (L1-002) segments, keeping FORK-PIN-NEEDLE verbatim!
		const rFold = await runOmp(c, "/autobio fold --force", { args: extraArgs });
		k.eq(rFold.code, 0, "fold command exit code");
		const foldReqs = rFold.requests.filter(isFold);
		k.eq(foldReqs.length, 2, "two separate L1 fold passes (pre-pin and post-pin)");
		k.ok(!foldReqs[0]!.transcript.includes("FORK-PIN-NEEDLE"), "pre-pin fold has zero hindsight of fork pin");
		k.ok(foldReqs[1]!.transcript.includes("FORK-PIN-NEEDLE"), "post-pin fold sees earlier fork pin");

		// Turn 4: verify wire order [L1-001] -> [FORK-PIN-NEEDLE] -> [L1-002] AND invoke summarize-range over EventBus.
		const rMerge = await runOmp(c, "Turn 4. Remember NEEDLE-T4. run range merge now.", { args: extraArgs });
		k.eq(rMerge.code, 0, "merge run exit code");
		const firstMain = rMerge.main[0]!;
		const s1 = firstMain.transcript.indexOf(`${MEMORY_MARKER}L1-001`);
		const pIdx = firstMain.transcript.indexOf("FORK-PIN-NEEDLE: isolated child work");
		const s2 = firstMain.transcript.indexOf(`${MEMORY_MARKER}L1-002`);
		k.ok(s1 >= 0 && pIdx > s1 && s2 > pIdx, "wire preserves [L1-001] -> [FORK-PIN-NEEDLE] -> [L1-002] order");

		const mergeReqs = rMerge.requests.filter(isRangeSummary);
		k.eq(mergeReqs.length, 1, "one range summary side call executed");
		k.ok(mergeReqs[0]!.transcript.includes("FORK-PIN-NEEDLE"), "range summary includes anchor pin");
		k.ok(mergeReqs[0]!.transcript.includes("NEEDLE-T2"), "range summary includes post-pin folded segment");
		k.ok(mergeReqs[0]!.transcript.includes("NEEDLE-T3"), "range summary includes post-pin verbatim turn 3");
		k.ok(!mergeReqs[0]!.transcript.includes("NEEDLE-T1"), "range summary excludes pre-pin history");

		const mergeToolResult = rMerge.main[1]?.last ?? "";
		k.ok(mergeToolResult.includes('"status":"ok"'), "test_summarize_range returned status ok");
		k.ok(mergeToolResult.includes("MERGE-SUMMARY:"), "test_summarize_range returned first-person summary prose");

		const [file] = sessionFiles(c);
		const recorded = states(readSession(file!).entries);
		k.eq(recorded.at(-1)?.segments.map(s => s.id), ["L1-001", "L1-002"], "range summary left session fold state untouched");
	},
};

const rollover: Scenario = {
	id: "rollover",
	title: "/autobio roll trims folded history into a lean parentSession-linked successor while keeping memories & archive retrieval intact",
	async run(c, k) {
		const profilePath = join(c.agent, "agents", "vega.md");
		writeProfile(profilePath, "vega", "I am Vega. PROFILE-ROLL-HEAD.");
		writeWorkspaceConfig(c, {
			enabled: true,
			agentProfile: "vega",
			budgetTokens: 9_600,
			tailTokens: 900,
			softThresholdRatio: 0.56,
			autoThresholdRatio: 0.9,
			targetRatio: 0.46,
			minSummaryTokens: 100,
			maxSummaryTokens: 400,
		});
		c.mock.setScript({
			rules: [
				{ when: isFold, reply: foldReply },
				{
					when: r => r.last.includes("check rolled-over history") && r.last.startsWith("user:"),
					times: 1,
					reply: {
						tools: [
							tool("autobio_timeline", {}),
							tool("autobio_search", { query: "NEEDLE-T1" }),
							tool("autobio_read", { segmentId: "L1-001" }),
						],
					},
				},
			],
			default: { text: "Acknowledged." },
		});

		for (let t = 1; t <= 4; t++) {
			const r = await runOmp(c, turnPrompt(t), { args: MINIMAL_ARGS });
			k.eq(r.code, 0, `turn ${t} exit code`);
		}
		const rFold = await runOmp(c, "/autobio fold --force", { args: MINIMAL_ARGS });
		k.eq(rFold.code, 0, "fold exit code");
		const beforeFiles = sessionFiles(c);
		k.eq(beforeFiles.length, 1, "one session file before /autobio roll");
		const s1File = beforeFiles[0]!;
		const s1BeforeRaw = readFileSync(s1File, "utf8");
		const s1EntryCount = readSession(s1File).entries.length;

		const rRoll = await runOmp(c, "/autobio roll", { args: MINIMAL_ARGS });
		k.eq(rRoll.code, 0, `/autobio roll exit code (stderr: ${rRoll.stderr.slice(0, 200)})`);
		k.ok(rRoll.stdout.includes("Rolled over to lean session"), `/autobio roll stdout: ${rRoll.stdout.slice(0, 240)}`);

		const afterFiles = sessionFiles(c);
		k.eq(afterFiles.length, 2, "two session files after /autobio roll");
		const s2File = afterFiles.find(f => f !== s1File)!;
		k.ok(readFileSync(s1File, "utf8").startsWith(s1BeforeRaw), "archived S1 file preserves all prior bytes intact");

		const s2 = readSession(s2File);
		const s2Header = s2.entries.find(e => e.type === "session") as Record<string, unknown> | undefined;
		k.eq(s2Header?.parentSession, s1File, "S2 header.parentSession links directly to archived S1 file");
		k.ok(s2.entries.length < s1EntryCount, `S2 has fewer entries (${s2.entries.length}) than S1 (${s1EntryCount})`);
		const s2State = states(s2.entries).at(-1);
		k.ok(s2State?.segments.length && s2State.segments.every(s => s.archived === true), "S2 segments marked archived");
		k.eq(s2State?.archiveChain?.length, 1, "S2 archiveChain has 1 archived file");
		k.eq(s2State?.archiveChain?.[0]?.sessionFile, s1File, "S2 archiveChain points to S1");

		// Resume the new rolled-over session (`--continue` picks newest S2), check compiled view + archive retrieval tools!
		const rLookup = await runOmp(c, "check rolled-over history", { args: MINIMAL_ARGS });
		k.eq(rLookup.code, 0, "post-rollover lookup exit code");
		k.ok(rLookup.main[0]?.system.includes("PROFILE-ROLL-HEAD"), "S2 keeps bound profile in Foundation Head");
		k.ok(rLookup.main[0]?.transcript.includes(`${MEMORY_MARKER}L1-001`), "S2 emits archived L1-001 memory block on wire");
		k.ok(rLookup.main[0]?.transcript.includes("NEEDLE-T4"), "S2 preserves verbatim Tail turn 4 on wire");
		const toolResultsText = rLookup.main[1]?.transcript ?? "";
		k.ok(toolResultsText.includes("Archive chain:"), "autobio_timeline reports archive chain on compiled omp");
		k.ok(toolResultsText.includes("turn 1") && toolResultsText.includes("NEEDLE-T1"), "autobio_search recovers Turn 1 needle from archived S1");
		k.ok(toolResultsText.includes("Turn 1."), "autobio_read reads archived L1-001 verbatim from S1");

		const rStatus = await runOmp(c, "/autobio status", { args: MINIMAL_ARGS });
		k.eq(rStatus.code, 0, "post-rollover /autobio status exit code");
		k.ok(rStatus.stdout.includes("archives: 1 rolled-over session(s)"), `/autobio status archives line: ${rStatus.stdout.slice(0, 400)}`);
	},
};

const fileMentionFold: Scenario = {
	id: "file-mention-fold",
	title: "folding a turn containing an @file mention (fileMention) compiles cleanly through omp ExtensionRunner.emitContext without failing open",
	async run(c, k) {
		const profilePath = join(c.agent, "agents", "vega.md");
		writeProfile(profilePath, "vega", "I am Vega. PROFILE-FM-HEAD.");
		writeFileSync(join(c.repo, "IMPORT_NOTES.md"), "IMPORT-FILE-NEEDLE-9911\n" + "context line\n".repeat(40));
		writeWorkspaceConfig(c, {
			enabled: true,
			agentProfile: "vega",
			budgetTokens: 9_600,
			tailTokens: 900,
			softThresholdRatio: 0.56,
			autoThresholdRatio: 0.9,
			targetRatio: 0.46,
			minSummaryTokens: 100,
			maxSummaryTokens: 400,
		});
		c.mock.setScript({
			rules: [{ when: isFold, reply: foldReply }],
			default: { text: "Acknowledged." },
		});

		const r1 = await runOmp(c, "Turn 1. Review @IMPORT_NOTES.md carefully. Remember NEEDLE-FM-T1.", { args: MINIMAL_ARGS });
		k.eq(r1.code, 0, "turn 1 (@IMPORT_NOTES.md) exit code");
		k.ok(r1.main[0]?.transcript.includes("IMPORT-FILE-NEEDLE-9911"), "turn 1 auto-read @IMPORT_NOTES.md onto the wire");
		const [sessionFile] = sessionFiles(c);
		k.ok(
			readSession(sessionFile!).entries.some(e => e.type === "message" && (e.message as { role?: string } | undefined)?.role === "fileMention"),
			"session JSONL recorded a fileMention entry",
		);

		for (let t = 2; t <= 3; t++) {
			const r = await runOmp(c, turnPrompt(t), { args: MINIMAL_ARGS });
			k.eq(r.code, 0, `turn ${t} exit code`);
		}
		const rFold = await runOmp(c, "/autobio fold --force", { args: MINIMAL_ARGS });
		k.eq(rFold.code, 0, "fold exit code");

		const r4 = await runOmp(c, "Turn 4. Continue after folding the fileMention turn.", { args: MINIMAL_ARGS });
		k.eq(r4.code, 0, "turn 4 exit code");
		k.ok(!r4.stderr.includes("context view left unchanged"), `turn 4 must not fail open (stderr: ${r4.stderr.slice(0, 300)})`);
		k.ok(r4.main[0]?.transcript.includes(`${MEMORY_MARKER}L1-001`), "turn 4 emits L1-001 memory block on wire");
		k.ok(!r4.main[0]?.transcript.includes("IMPORT-FILE-NEEDLE-9911"), "turn 4 replaced raw fileMention body with L1-001");

		const recorded = states(readSession(sessionFile!).entries);
		k.eq(recorded.at(-1)?.anchorFenceEntryId, undefined, "clean post-fold turn wrote no fail-open anchorFenceEntryId");
	},
};

const unlockHeadScenario: Scenario = {
	id: "unlock-head",
	title: "/autobio unlock-head surgically folds a locked Head turn without touching existing Middle segments",
	async run(c, k) {
		const profilePath = join(c.agent, "agents", "vega.md");
		writeProfile(profilePath, "vega", "I am Vega. PROFILE-UNLOCK-HEAD.");
		writeWorkspaceConfig(c, {
			enabled: true,
			agentProfile: "vega",
			budgetTokens: 9_600,
			headConversationTokens: 1_200,
			tailTokens: 900,
			softThresholdRatio: 0.56,
			autoThresholdRatio: 0.9,
			targetRatio: 0.46,
			minSummaryTokens: 100,
			maxSummaryTokens: 400,
		});
		c.mock.setScript({
			rules: [
				{ when: isFold, reply: foldReply },
				{
					when: r => r.last.includes("verify unlocked head") && r.last.startsWith("user:"),
					times: 1,
					reply: { tools: [tool("autobio_read", { segmentId: "L1-003" })] },
				},
			],
			default: { text: "Acknowledged." },
		});

		const r1 = await runOmp(c, `Turn 1. Remember LOCKED-HEAD-NEEDLE-777. ${filler(1, 3_600)}`, { args: MINIMAL_ARGS });
		k.eq(r1.code, 0, "turn 1 exit code");
		const r2 = await runOmp(c, turnPrompt(2), { args: MINIMAL_ARGS });
		k.eq(r2.code, 0, "turn 2 exit code");
		const r3 = await runOmp(c, turnPrompt(3), { args: MINIMAL_ARGS });
		k.eq(r3.code, 0, "turn 3 exit code");

		// First fold locks Turn 1 into headEndEntryId and folds Turn 2 (condensed into L2-002 under the tight Middle budget).
		const rFold = await runOmp(c, "/autobio fold --force --tail 0", { args: MINIMAL_ARGS });
		k.eq(rFold.code, 0, "initial fold exit code");
		const [sessionFile] = sessionFiles(c);
		const stateBefore = states(readSession(sessionFile!).entries).at(-1);
		k.ok(typeof stateBefore?.headEndEntryId === "string", "turn 1 locked in headEndEntryId");
		k.eq(stateBefore?.segments.map(s => [s.id, s.startTurn, s.endTurn]), [["L2-002", 2, 2]], "existing segment covers turn 2");
		const existingSummary = stateBefore?.segments[0]?.summary;

		// Turn 4 still carries raw Turn 1 in Head alongside L2-002.
		const r4 = await runOmp(c, "Turn 4. Confirm locked head is still verbatim.", { args: MINIMAL_ARGS });
		k.eq(r4.code, 0, "turn 4 exit code");
		k.ok(r4.main[0]?.transcript.includes("LOCKED-HEAD-NEEDLE-777"), "locked turn 1 stays verbatim on turn 4");
		k.ok(r4.main[0]?.transcript.includes(`${MEMORY_MARKER}L2-002`), "L2-002 emitted on turn 4");

		// Restore headConversationTokens to 0 and surgically unlock Head.
		writeWorkspaceConfig(c, {
			enabled: true,
			agentProfile: "vega",
			budgetTokens: 9_600,
			headConversationTokens: 0,
			tailTokens: 900,
			softThresholdRatio: 0.56,
			autoThresholdRatio: 0.9,
			targetRatio: 0.46,
			minSummaryTokens: 100,
			maxSummaryTokens: 400,
		});
		const rUnlock = await runOmp(c, "/autobio unlock-head", { args: MINIMAL_ARGS });
		k.eq(rUnlock.code, 0, "unlock-head exit code");
		k.ok(rUnlock.stdout.includes("L1-003"), `unlock-head reported L1-003 (stdout: ${rUnlock.stdout})`);
		k.ok(rUnlock.stdout.includes("1 existing segment(s) untouched"), "unlock-head preserved existing segment");
		const unlockFoldReqs = rUnlock.requests.filter(isFold);
		k.eq(unlockFoldReqs.length, 1, "unlock-head made exactly one L1 fold call");
		k.ok(unlockFoldReqs[0]!.transcript.includes("LOCKED-HEAD-NEEDLE-777"), "unlock-head folded Turn 1");
		k.ok(!unlockFoldReqs[0]!.transcript.includes("NEEDLE-T2"), "unlock-head had zero hindsight of later turns");

		const stateAfter = states(readSession(sessionFile!).entries).at(-1);
		k.eq(stateAfter?.headEndEntryId, null, "headEndEntryId cleared to null");
		k.eq(
			stateAfter?.segments.map(s => [s.id, s.startTurn, s.endTurn]),
			[["L1-003", 1, 1], ["L2-002", 2, 2]],
			"L1-003 prepended before untouched L2-002",
		);
		k.eq(stateAfter?.segments[1]?.summary, existingSummary, "existing L2-002 summary unchanged");

		// Turn 5 compiles [L1-003] before [L2-002] without raw Turn 1, and autobio_read recovers Turn 1 verbatim.
		const r5 = await runOmp(c, "Turn 5. Please verify unlocked head via autobio_read.", { args: MINIMAL_ARGS });
		k.eq(r5.code, 0, "turn 5 exit code");
		const wire = r5.main[0]?.transcript ?? "";
		const iUnlocked = wire.indexOf(`${MEMORY_MARKER}L1-003`);
		const iExisting = wire.indexOf(`${MEMORY_MARKER}L2-002`);
		k.ok(iUnlocked >= 0 && iExisting > iUnlocked, "turn 5 wire places L1-003 before L2-002");
		k.ok(!wire.includes("LOCKED-HEAD-NEEDLE-777"), "turn 5 wire replaced raw locked Turn 1");
		k.ok(r5.main[1]?.last.includes("LOCKED-HEAD-NEEDLE-777"), "autobio_read(L1-003) recovered raw Turn 1 verbatim");
	},
};

const lateEnablePrune: Scenario = {
	id: "late-enable-prune",
	title: "enabling after the host pruned a stale read (branch-local shake delta): the prune survives /autobio roll, folding does not fail open, and the original stays retrievable",
	async run(c, k) {
		const config = {
			budgetTokens: 9_600,
			tailTokens: 900,
			softThresholdRatio: 0.56,
			autoThresholdRatio: 0.9,
			targetRatio: 0.46,
			minSummaryTokens: 100,
			maxSummaryTokens: 400,
		};
		writeWorkspaceConfig(c, { enabled: false, ...config });
		const notes = join(c.repo, "NOTES.md");
		writeFileSync(notes, `STALE-READ-NEEDLE-4410\n${"first draft line\n".repeat(30)}`);
		c.mock.setScript({
			rules: [
				{ when: isFold, reply: foldReply },
				{ when: r => r.last.startsWith("user:") && r.last.includes("read the notes"), reply: { tools: [tool("read", { path: "NOTES.md" })] } },
				{
					when: r => r.last.startsWith("user:") && r.last.includes("recall the first draft"),
					times: 1,
					reply: { tools: [tool("autobio_search", { query: "STALE-READ-NEEDLE-4410" })] },
				},
			],
			default: { text: "Acknowledged." },
		});

		// Autobio is off: the host's own stale-read pass prunes the first read once the second one lands.
		k.eq((await runOmp(c, "Turn 1. Please read the notes. NEEDLE-T1", { args: MINIMAL_ARGS })).code, 0, "turn 1 exit code");
		writeFileSync(notes, `FRESH-READ-NEEDLE-5520\n${"second draft line\n".repeat(30)}`);
		k.eq((await runOmp(c, "Turn 2. Again, read the notes. NEEDLE-T2", { args: MINIMAL_ARGS })).code, 0, "turn 2 exit code");
		const [sessionFile] = sessionFiles(c);
		const before = readSession(sessionFile!);
		k.ok(before.entries.some(e => e.type === "custom" && e.customType === "shake-delta-v1"), "host recorded the stale read as a branch-local shake delta");
		k.ok(before.raw.includes("STALE-READ-NEEDLE-4410"), "host kept the original read in the journal");

		k.eq((await runOmp(c, "/autobio enable", { args: MINIMAL_ARGS })).code, 0, "enable exit code");
		const roll = await runOmp(c, "/autobio roll --force", { args: MINIMAL_ARGS });
		k.ok(roll.stdout.includes("Rolled over"), `/autobio roll report: ${roll.stdout.slice(0, 200)} ${roll.stderr.slice(0, 200)}`);
		const rolledFile = sessionFiles(c).find(file => file !== sessionFile);
		for (let t = 3; t <= 4; t++) {
			const r = await runOmp(c, turnPrompt(t), { args: MINIMAL_ARGS });
			k.eq(r.code, 0, `turn ${t} exit code`);
			if (t > 3) continue;
			k.ok(r.main[0]?.transcript.includes("FRESH-READ-NEEDLE-5520"), "rolled-over session still sends the fresh read");
			k.ok(!r.main[0]?.transcript.includes("STALE-READ-NEEDLE-4410"), "rolled-over session does not resend the pruned read");
		}
		const fold = await runOmp(c, "/autobio fold --force", { args: MINIMAL_ARGS });
		k.eq(fold.code, 0, "fold exit code");

		const recall = await runOmp(c, "Turn 5. Please recall the first draft.", { args: MINIMAL_ARGS });
		k.ok(!recall.stderr.includes("context view left unchanged"), `turn 5 must not fail open (stderr: ${recall.stderr.slice(0, 300)})`);
		k.ok(recall.main[0]?.transcript.includes(`${MEMORY_MARKER}L1-001`), "turn 5 emits the L1-001 memory block on the wire");
		k.ok(!recall.main[0]?.transcript.includes("NEEDLE-T3 "), "turn 5 replaced the raw folded turns");
		k.ok(recall.main[1]?.last.includes("STALE-READ-NEEDLE-4410"), `autobio_search finds the pruned original: ${recall.main[1]?.last.slice(0, 300)}`);
		const recorded = readSession(rolledFile!).entries;
		const lastReplyId = recorded.findLast(e => e.type === "message" && e.message?.role === "assistant")?.id;
		const fence = states(recorded).at(-1)?.anchorFenceEntryId;
		k.ok(fence !== undefined && fence !== lastReplyId, "clean post-fold turn wrote no fail-open anchorFenceEntryId");
	},
};

const resumeAfterAbort: Scenario = {
	id: "resume-after-abort",
	title: "a fold over an interrupted reply still applies after a resume, once the host stops sending that reply",
	async run(c, k) {
		writeWorkspaceConfig(c, {
			enabled: true,
			budgetTokens: 9_600,
			tailTokens: 900,
			softThresholdRatio: 0.56,
			autoThresholdRatio: 0.9,
			targetRatio: 0.46,
			minSummaryTokens: 100,
			maxSummaryTokens: 400,
		});
		c.mock.setScript({
			rules: [
				{ when: isFold, reply: foldReply },
				{ when: r => r.last.startsWith("user:") && r.last.includes("Turn 1."), reply: { text: "PARTIAL-REPLY-T1" } },
			],
			default: { text: "Acknowledged." },
		});
		k.eq((await runOmp(c, turnPrompt(1), { args: MINIMAL_ARGS })).code, 0, "turn 1 exit code");
		// The journal of a turn the user interrupted mid-reply (a headless run cannot press Esc).
		const [sessionFile] = sessionFiles(c);
		const { entries } = readSession(sessionFile!);
		const reply = entries.find(e => e.type === "message" && e.message?.role === "assistant");
		Object.assign(reply?.message ?? {}, { stopReason: "aborted", errorMessage: "Request was aborted" });
		writeFileSync(sessionFile!, `${entries.map(e => JSON.stringify(e)).join("\n")}\n`);

		const second = await runOmp(c, turnPrompt(2), { args: MINIMAL_ARGS });
		k.ok(second.main[0]?.transcript.includes("NEEDLE-T1") && !second.main[0]?.transcript.includes("PARTIAL-REPLY-T1"), "host resumes without the interrupted reply");
		k.eq((await runOmp(c, turnPrompt(3), { args: MINIMAL_ARGS })).code, 0, "turn 3 exit code");
		k.eq((await runOmp(c, "/autobio fold --force", { args: MINIMAL_ARGS })).code, 0, "fold exit code");
		const recall = await runOmp(c, turnPrompt(4), { args: MINIMAL_ARGS });
		k.ok(!recall.stderr.includes("context view left unchanged"), `turn 4 compiled without failing open: ${recall.stderr.slice(0, 300)}`);
		k.ok(recall.main[0]?.transcript.includes(`${MEMORY_MARKER}L1-001`), "turn 4 carries the memory block");
		k.ok(!recall.main[0]?.transcript.includes("FILLER-T1-BEGIN"), "turn 4 replaced the raw interrupted turn");
	},
};

const liveInterruptedThinkingFold: Scenario = {
	id: "live-interrupted-thinking",
	title: "in-process user interrupt mid-thinking (omp 19.8.14 interrupted-thinking timestamp skew) folds cleanly without failing open",
	async run(c, k) {
		writeWorkspaceConfig(c, {
			enabled: true,
			budgetTokens: 9_600,
			tailTokens: 900,
			softThresholdRatio: 0.56,
			autoThresholdRatio: 0.9,
			targetRatio: 0.46,
			minSummaryTokens: 100,
			maxSummaryTokens: 400,
		});
		const partialReasoning =
			"INTERRUPTED-LIVE-COT-NEEDLE: analyzing the branch alignment invariant step by step before the operator interrupts mid-thought.";
		c.mock.setScript({
			rules: [
				{ when: isFold, reply: foldReply },
				{
					when: r => r.last.startsWith("user:") && r.last.includes("Turn 1."),
					times: 1,
					reply: { unsignedThinking: partialReasoning, afterThinkingDelayMs: 15_000, text: "SHOULD-BE-ABORTED" },
				},
				{
					when: r => r.last.startsWith("user:") && r.last.includes("Turn 3."),
					times: 1,
					reply: { tools: [tool("autobio_fold", { force: true })] },
				},
			],
			default: { text: "Acknowledged." },
		});

		const cmd = [
			OMP_BIN,
			"--mode",
			"rpc",
			"--model",
			"mock/persona",
			"--thinking",
			"high",
			"--no-extensions",
			"-e",
			PROVIDER,
			"-e",
			REPO,
			"--session-dir",
			c.sessions,
			"--no-title",
			...MINIMAL_ARGS,
		];
		const env: Record<string, string> = {
			...(process.env as Record<string, string>),
			PATH: stripNodeModulesBins(process.env.PATH),
			HOME: c.T,
			PI_CODING_AGENT_DIR: c.agent,
			OMP_AUTOBIO_CONFIG: join(c.T, "no-global-config.json"),
			MOCK_PORT: String(c.mock.port),
			NO_COLOR: "1",
		};
		const proc = Bun.spawn(cmd, { cwd: c.repo, env, stdin: "pipe", stdout: "pipe", stderr: "pipe" });
		const stderrPromise = new Response(proc.stderr).text();
		const waiters: Array<(frame: Record<string, unknown>) => boolean> = [];
		const seenFrames: Record<string, unknown>[] = [];
		let readerDone = false;
		const pump = (async () => {
			const decoder = new TextDecoder();
			const reader = proc.stdout.getReader();
			let buf = "";
			try {
				while (true) {
					const { done, value } = await reader.read();
					if (done) break;
					buf += decoder.decode(value, { stream: true });
					let nl = buf.indexOf("\n");
					while (nl >= 0) {
						const line = buf.slice(0, nl).trim();
						buf = buf.slice(nl + 1);
						if (line) {
							try {
								const frame = JSON.parse(line) as Record<string, unknown>;
								seenFrames.push(frame);
								for (let i = waiters.length - 1; i >= 0; i--) {
									if (waiters[i]!(frame)) waiters.splice(i, 1);
								}
							} catch {}
						}
						nl = buf.indexOf("\n");
					}
				}
			} finally {
				reader.releaseLock();
				readerDone = true;
			}
		})();

		const waitForFrame = (predicate: (frame: Record<string, unknown>) => boolean, label: string, timeoutMs = 30_000): Promise<Record<string, unknown>> => {
			const { promise, resolve, reject } = Promise.withResolvers<Record<string, unknown>>();
			const timer = setTimeout(() => {
				reject(new Error(`RPC timeout waiting for ${label}; saw ${seenFrames.length} frames, last=${JSON.stringify(seenFrames.at(-1))}`));
			}, timeoutMs);
			const check = (frame: Record<string, unknown>): boolean => {
				if (!predicate(frame)) return false;
				clearTimeout(timer);
				resolve(frame);
				return true;
			};
			waiters.push(check);
			return promise;
		};
		let rpcSeq = 0;
		const send = (payload: Record<string, unknown>): string => {
			const id = `rpc-${++rpcSeq}`;
			proc.stdin.write(`${JSON.stringify({ id, ...payload })}\n`);
			return id;
		};

		try {
			// Turn 1: stream thinking delta, then issue real RPC user abort so omp 19.8.14 demotes interrupted thinking live.
			const sawThinking = waitForFrame(
				f =>
					f.type === "message_update" &&
					typeof f.assistantMessageEvent === "object" &&
					f.assistantMessageEvent !== null &&
					"type" in f.assistantMessageEvent &&
					f.assistantMessageEvent.type === "thinking_delta",
				"thinking_delta",
			);
			const turn1Done = waitForFrame(f => f.type === "agent_end", "turn 1 agent_end");
			send({ type: "prompt", message: turnPrompt(1) });
			await sawThinking;
			const abortId = send({ type: "abort" });
			await Promise.all([
				waitForFrame(f => f.type === "response" && f.id === abortId, "abort response"),
				turn1Done,
			]);

			// Turns 2 & 3 in the SAME live process (agent.state.messages keeps live timestamp === details.interruptedAt).
			// Turn 3 calls `autobio_fold({ force: true })` and publishes L1-001 at `agent_end`.
			for (const t of [2, 3]) {
				const done = waitForFrame(f => f.type === "agent_end", `turn ${t} agent_end`);
				send({ type: "prompt", message: turnPrompt(t) });
				await done;
			}

			// Turn 4 in the SAME live process: must compile cleanly with L1-001 and zero fail-open!
			const beforeTurn4 = c.mock.log.length;
			const turn4Done = waitForFrame(f => f.type === "agent_end", "turn 4 agent_end");
			send({ type: "prompt", message: turnPrompt(4) });
			await turn4Done;

			const turn4Main = c.mock.log.slice(beforeTurn4).filter(r => r.rule !== -2 && !isFold(r) && !isScout(r) && !isRangeSummary(r));
			const wire4 = turn4Main[0]?.transcript ?? "";
			k.ok(wire4.includes(`${MEMORY_MARKER}L1-001`), "same-process turn 4 carries compiled L1-001 memory block");
			k.ok(!wire4.includes("INTERRUPTED-LIVE-COT-NEEDLE"), "same-process turn 4 replaced raw interrupted-thinking note");
			k.ok(!wire4.includes("FILLER-T1-BEGIN"), "same-process turn 4 replaced raw Turn 1");
		} finally {
			try {
				proc.stdin.end();
			} catch {}
			if (!readerDone) {
				await Promise.race([proc.exited, Bun.sleep(5_000)]);
				if (proc.exitCode === null) proc.kill();
			}
			await pump.catch(() => {});
		}
		const stderr = await stderrPromise;
		k.ok(!stderr.includes("context view left unchanged"), `live interrupted-thinking fold must not fail open (stderr: ${stderr.slice(-400)})`);

		const [sessionFile] = sessionFiles(c);
		k.ok(Boolean(sessionFile), "RPC session file persisted");
		if (sessionFile) {
			const entries = readSession(sessionFile).entries;
			const note = entries.find(e => e.type === "custom_message" && e.customType === "interrupted-thinking");
			k.ok(note !== undefined, "omp 19.8.14 persisted an interrupted-thinking custom_message entry");
			const details = note && typeof note.details === "object" && note.details !== null ? note.details : undefined;
			const interruptedAt = details && "interruptedAt" in details ? details.interruptedAt : undefined;
			k.ok(typeof interruptedAt === "number" && Number.isFinite(interruptedAt), "interrupted-thinking entry carries finite numeric details.interruptedAt");
		}
	},
};

const SCENARIOS: Scenario[] = [headProfile, foldsResume, lifecycle, pinsReadOnlyMerge, rollover, fileMentionFold, unlockHeadScenario, lateEnablePrune, resumeAfterAbort, liveInterruptedThinkingFold];
async function runScenario(scenario: Scenario, keep: boolean): Promise<{ ok: boolean; ms: number; failures: string[] }> {
	const T = mkdtempSync(join(tmpdir(), `omp-autobio-e2e-${scenario.id}-`));
	const c: Ctx = {
		T,
		repo: join(T, "repo"),
		agent: join(T, "agent"),
		sessions: join(T, "sessions"),
		mock: new MockLlm(join(T, "mock.jsonl")),
		runs: [],
	};
	mkdirSync(c.repo, { recursive: true });
	mkdirSync(c.agent, { recursive: true });
	// Fast, bounded retries, no usage-reset waits, and explicit secrets.enabled: off (omp 19.4.2 defaults to "auto").
	writeFileSync(join(c.agent, "config.yml"), "secrets:\n  enabled: off\nretry:\n  maxRetries: 1\n  baseDelayMs: 20\n  maxDelayMs: 50\n  waitForUsageReset: false\n");
	const k = new Checks();
	const started = performance.now();
	try {
		c.mock.start();
		await scenario.run(c, k);
	} catch (error) {
		k.failures.push(`harness error: ${(error as Error).stack ?? error}`);
	} finally {
		c.mock.stop();
	}
	if (k.failures.length) {
		for (const [i, r] of c.runs.entries()) {
			console.log(`  run ${i + 1}: exit ${r.code} in ${Math.round(r.ms)} ms, ${r.requests.length} request(s)`);
			if (r.code !== 0 || r.stderr.includes("rror")) console.log(`    stderr: ${r.stderr.slice(-800).replace(/\n/g, "\n            ")}`);
		}
		console.log(`  kept: ${T} (mock log: mock.jsonl)`);
	} else if (!keep) rmSync(T, { recursive: true, force: true });
	return { ok: k.failures.length === 0, ms: performance.now() - started, failures: k.failures };
}

const args = process.argv.slice(2);
const keep = args.includes("--keep");
const only = args.filter(a => !a.startsWith("--"));
// A typo must not select nothing and report green.
const unknown = [
	...args.filter(a => a.startsWith("--") && a !== "--keep"),
	...only.filter(id => !SCENARIOS.some(scenario => scenario.id === id)),
];
if (unknown.length) {
	console.log(`FAIL unknown argument(s): ${unknown.join(", ")}. Scenarios: ${SCENARIOS.map(scenario => scenario.id).join(", ")}; flags: --keep`);
	process.exit(2);
}
const version = execFileSync(OMP_BIN, ["--version"], { encoding: "utf8" }).trim();
console.log(`Host omp: ${version} (${OMP_BIN})`);
if (!SUPPORTED_HOST.some(supported => version === `omp/${supported}`)) {
	console.log(`FAIL host version: the end-to-end suite needs omp ${SUPPORTED_HOST.join(" or ")}; set OMP_BIN`);
	process.exit(1);
}
const selected = only.length ? SCENARIOS.filter(s => only.includes(s.id)) : SCENARIOS;
let failed = 0;
const suiteStarted = performance.now();
for (const scenario of selected) {
	const result = await runScenario(scenario, keep);
	console.log(`${result.ok ? "PASS" : "FAIL"} ${scenario.id}: ${scenario.title} (${(result.ms / 1000).toFixed(1)} s)`);
	for (const failure of result.failures) console.log(`  - ${failure}`);
	if (!result.ok) failed++;
}
console.log(`\n${selected.length - failed} passed, ${failed} failed, ${selected.length} scenarios in ${((performance.now() - suiteStarted) / 1000).toFixed(1)} s`);
process.exit(failed ? 1 : 0);
