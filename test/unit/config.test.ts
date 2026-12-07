import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
	checkTransportSupport,
	computeEffectiveBudgets,
	DEFAULT_PROFILE_CONFIG,
	formatModelKey,
	omitsQuotedThinking,
	rawMiddleAutoFoldFloor,
	resolveAutobioConfig,
	shouldFoldUnfoldedRaw,
} from "../../src/config.ts";
import type { AutobioConfigFileV1 } from "../../src/types.ts";

let root: string;
let cwd: string;
let configPath: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autobio-config-"));
	cwd = join(root, "projects", "vega", "src");
	mkdirSync(cwd, { recursive: true });
	configPath = join(root, "config.json");
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function writeConfig(file: AutobioConfigFileV1 | Record<string, unknown>): void {
	writeFileSync(configPath, JSON.stringify(file));
}

describe("resolveAutobioConfig", () => {
	test("falls back to the built-in defaults when no layer exists", () => {
		const resolved = resolveAutobioConfig({ cwd, configPath, env: {} });
		expect(resolved.config).toEqual({ ...DEFAULT_PROFILE_CONFIG });
		expect(resolved.sources).toEqual(["defaults"]);
		expect(resolved.warnings).toEqual([]);
		expect(resolved.config.enabled).toBe(false);
		expect(resolved.config.headConversationTokens).toBe(0);
	});

	test("layers file default, matching profile, workspace file and session entry in that order", () => {
		writeConfig({
			version: 1,
			default: { tailTokens: 50_000, maxScouts: 2, personaName: "from-default" },
			profiles: [
				{ name: "other", match: { cwd: join(root, "elsewhere") }, config: { tailTokens: 1 } },
				{
					name: "vega",
					match: { cwd: join(root, "projects", "vega"), model: "anthropic/claude-*" },
					config: { enabled: true, tailTokens: 40_000, personaName: "from-profile", maxHalvingSteps: 5 },
				},
				{ name: "later", match: { cwd: root }, config: { tailTokens: 2 } },
			],
		});
		mkdirSync(join(root, "projects", "vega", ".omp"), { recursive: true });
		writeFileSync(
			join(root, "projects", "vega", ".omp", "autobio.json"),
			JSON.stringify({ tailTokens: 30_000, personaName: "from-workspace" }),
		);

		const resolved = resolveAutobioConfig({
			cwd,
			configPath,
			env: {},
			modelId: "anthropic/claude-fable-5",
			sessionEntry: { version: 1, overrides: { personaName: "from-session" } },
		});

		expect(resolved.matchedProfile).toBe("vega");
		expect(resolved.config.enabled).toBe(true);
		expect(resolved.config.maxScouts).toBe(2);
		expect(resolved.config.maxHalvingSteps).toBe(5);
		expect(resolved.config.tailTokens).toBe(30_000);
		expect(resolved.config.personaName).toBe("from-session");
		expect(resolved.sources.map(source => source.split(":")[0])).toEqual([
			"defaults",
			"file",
			"profile",
			"workspace",
			"session",
		]);
	});

	test("a profile needs every stated condition to hold, and one without conditions never applies", () => {
		writeConfig({
			version: 1,
			profiles: [
				{ name: "unconditional", config: { tailTokens: 1 } },
				{ name: "wrong-model", match: { cwd: root, model: "openai/*" }, config: { tailTokens: 2 } },
				{ name: "bare-id", match: { model: ["gpt-*", "CLAUDE-fable-*"] }, config: { tailTokens: 3 } },
			],
		});
		const withModel = resolveAutobioConfig({ cwd, configPath, env: {}, modelId: "anthropic/claude-fable-5" });
		expect(withModel.matchedProfile).toBe("bare-id");
		expect(withModel.config.tailTokens).toBe(3);

		const withoutModel = resolveAutobioConfig({ cwd, configPath, env: {} });
		expect(withoutModel.matchedProfile).toBeUndefined();
		expect(withoutModel.config.tailTokens).toBe(DEFAULT_PROFILE_CONFIG.tailTokens);
	});

	test("cwd globs match the named directory and everything below it, but not siblings", () => {
		writeConfig({
			version: 1,
			profiles: [{ name: "glob", match: { cwd: join(root, "projects", "ve*") }, config: { enabled: true } }],
		});
		expect(resolveAutobioConfig({ cwd, configPath, env: {} }).matchedProfile).toBe("glob");
		const sibling = join(root, "projects", "cassini");
		mkdirSync(sibling);
		expect(resolveAutobioConfig({ cwd: sibling, configPath, env: {} }).matchedProfile).toBeUndefined();
	});

	test("reads OMP_AUTOBIO_CONFIG, and an explicit configPath wins over it", () => {
		writeConfig({ version: 1, default: { maxScouts: 7 } });
		const viaEnv = resolveAutobioConfig({ cwd, env: { OMP_AUTOBIO_CONFIG: configPath } });
		expect(viaEnv.config.maxScouts).toBe(7);

		const explicit = resolveAutobioConfig({
			cwd,
			configPath: join(root, "absent.json"),
			env: { OMP_AUTOBIO_CONFIG: configPath },
		});
		expect(explicit.config.maxScouts).toBe(DEFAULT_PROFILE_CONFIG.maxScouts);
	});

	test("ignores unusable values and unknown keys, reporting each", () => {
		writeConfig({
			version: 1,
			default: { targetRatio: 1.5, tailTokens: -5, enabled: "yes", maxScouts: 6, compactEverything: true },
		});
		const resolved = resolveAutobioConfig({ cwd, configPath, env: {} });
		expect(resolved.config).toEqual({ ...DEFAULT_PROFILE_CONFIG, maxScouts: 6 });
		expect(resolved.warnings).toHaveLength(4);
	});

	test("a malformed or wrong-version file leaves the defaults in place with a warning", () => {
		writeFileSync(configPath, "{ not json");
		const malformed = resolveAutobioConfig({ cwd, configPath, env: {} });
		expect(malformed.config).toEqual({ ...DEFAULT_PROFILE_CONFIG });
		expect(malformed.warnings).toHaveLength(1);

		writeConfig({ version: 2, default: { enabled: true } });
		const wrongVersion = resolveAutobioConfig({ cwd, configPath, env: {} });
		expect(wrongVersion.config.enabled).toBe(false);
		expect(wrongVersion.warnings).toHaveLength(1);
	});

	test("the session entry toggles enablement and binds or detaches the agent profile", () => {
		writeConfig({ version: 1, default: { enabled: true, agentProfile: "vega" } });
		const bound = resolveAutobioConfig({
			cwd,
			configPath,
			env: {},
			sessionEntry: { version: 1, enabled: false, agentProfile: { name: "cassini", path: "/agents/cassini.md" } },
		});
		expect(bound.config.enabled).toBe(false);
		expect(bound.config.agentProfile).toBe("/agents/cassini.md");

		const detached = resolveAutobioConfig({
			cwd,
			configPath,
			env: {},
			sessionEntry: { version: 1, agentProfile: null },
		});
		expect(detached.config.enabled).toBe(true);
		expect(detached.config.agentProfile).toBeUndefined();
	});
});

describe("computeEffectiveBudgets", () => {
	test("keeps the configured absolute sizes on a large window", () => {
		const budgets = computeEffectiveBudgets({ ...DEFAULT_PROFILE_CONFIG }, 1_000_000, 20_000);
		expect(budgets.effectiveBudget).toBe(1_000_000);
		expect(budgets.tailTargetTokens).toBe(70_000);
		expect(budgets.headConvTargetTokens).toBe(0);
		expect(budgets.targetTokens).toBe(550_000);
		expect(budgets.middleBudgetTokens).toBe(550_000 - 20_000 - 70_000);
		expect(budgets.softThresholdTokens).toBe(700_000);
		expect(budgets.autoThresholdTokens).toBe(800_000);
		expect(budgets.hardThresholdTokens).toBe(900_000);
	});

	test("shrinks Head and Tail proportionally on a small window and still leaves room for the Middle", () => {
		const config = { ...DEFAULT_PROFILE_CONFIG, headConversationTokens: 20_000 };
		const budgets = computeEffectiveBudgets(config, 24_000, 3_000);
		expect(budgets.headConvTargetTokens).toBe(6_000);
		expect(budgets.tailTargetTokens).toBeLessThanOrEqual(Math.floor(24_000 * 0.45));
		expect(budgets.tailTargetTokens).toBeGreaterThan(0);
		expect(budgets.middleBudgetTokens).toBeGreaterThan(config.minSummaryTokens);
		expect(
			budgets.fixedOverheadTokens +
				budgets.headConvTargetTokens +
				budgets.tailTargetTokens +
				budgets.middleBudgetTokens,
		).toBeLessThanOrEqual(budgets.targetTokens);
	});

	test("never drops the Middle budget below one minimum summary", () => {
		const budgets = computeEffectiveBudgets({ ...DEFAULT_PROFILE_CONFIG }, 16_000, 12_000);
		expect(budgets.middleBudgetTokens).toBe(DEFAULT_PROFILE_CONFIG.minSummaryTokens);
		expect(budgets.tailTargetTokens).toBe(0);
	});

	test("an explicit budget caps the window, never the other way round", () => {
		const capped = computeEffectiveBudgets({ ...DEFAULT_PROFILE_CONFIG, budgetTokens: 100_000 }, 200_000, 0);
		expect(capped.effectiveBudget).toBe(100_000);
		expect(capped.windowTokens).toBe(200_000);
		expect(capped.autoThresholdTokens).toBe(80_000);

		const oversized = computeEffectiveBudgets({ ...DEFAULT_PROFILE_CONFIG, budgetTokens: 500_000 }, 200_000, 0);
		expect(oversized.effectiveBudget).toBe(200_000);
	});

	test("keeps the fold target below the thresholds that trigger a fold", () => {
		const config = { ...DEFAULT_PROFILE_CONFIG, targetRatio: 0.95, softThresholdRatio: 0.6, autoThresholdRatio: 0.5 };
		const budgets = computeEffectiveBudgets(config, 100_000, 0);
		expect(budgets.targetTokens).toBeLessThanOrEqual(budgets.softThresholdTokens);
		expect(budgets.autoThresholdTokens).toBeGreaterThanOrEqual(budgets.softThresholdTokens);
		expect(budgets.hardThresholdTokens).toBeGreaterThanOrEqual(budgets.autoThresholdTokens);
	});
});

describe("checkTransportSupport", () => {
	test("rejects transports that keep the conversation server-side", () => {
		for (const model of [
			{ api: "antigravity-acp", provider: "antigravity-cli" },
			{ api: "antigravity-acp", provider: "custom" },
			{ api: "cursor-agent", provider: "cursor" },
			{ api: "openai-completions", provider: "cursor" },
			{ api: "openai-completions", provider: "antigravity-cli" },
			{ api: "gitlab-duo-agent", provider: "gitlab-duo-agent" },
			{ api: "gitlab-duo-agent", provider: "custom" },
			{ api: "devin-agent", provider: "devin" },
			{ api: "openai-completions", provider: "devin" },
		]) {
			const support = checkTransportSupport(model);
			expect(support.supported).toBe(false);
			expect(support.reason).toBeString();
		}
	});

	test("accepts stateless request transports and refuses a missing model", () => {
		expect(checkTransportSupport({ api: "anthropic-messages", provider: "anthropic" })).toEqual({ supported: true });
		expect(checkTransportSupport({ api: "openai-completions", provider: "deepseek" })).toEqual({ supported: true });
		expect(checkTransportSupport({ api: "constructor", provider: "toString" }).supported).toBe(true);
		expect(checkTransportSupport(undefined).supported).toBe(false);
	});
});

test("formatModelKey joins provider and id", () => {
	expect(formatModelKey({ provider: "anthropic", id: "claude-fable-5" })).toBe("anthropic/claude-fable-5");
});

describe("rawMiddleAutoFoldFloor & shouldFoldUnfoldedRaw", () => {
	test("scales cleanly across 600k bridge, 200k default, and small-window budgets and refuses ordinary non-bridge estimator drift", () => {
		const bigCfg = {
			...DEFAULT_PROFILE_CONFIG,
			budgetTokens: 600_000,
			softThresholdRatio: 0.55,
			autoThresholdRatio: 0.75,
			hardThresholdRatio: 0.85,
			targetRatio: 0.4,
		};
		const bigBudgets = computeEffectiveBudgets(bigCfg, 1_000_000, 35_000);
		// halfHeadroom = (450k - 240k) * 0.5 = 105k, capped by maxInputTokensPerPass (100k).
		expect(rawMiddleAutoFoldFloor(bigBudgets, bigCfg)).toBe(100_000);
		// Giant Tail behind a trimming bridge pushes localCompiledTokens over 450k while unfolded Middle is tiny (5k) -> do NOT thrash.
		expect(
			shouldFoldUnfoldedRaw({
				tokenSource: "provider-anchored",
				compiledTokens: 250_000,
				localCompiledTokens: 460_000,
				unfoldedMiddleTurnsCount: 1,
				unfoldedMiddleTokens: 5_000,
				budgets: bigBudgets,
				config: bigCfg,
				thresholdTokens: bigBudgets.autoThresholdTokens,
			}),
		).toBe(false);
		// Material downstream shedding (210k = 45.7% >= 20% and >= 100k floor) + unfolded >= 100k -> fold proactively.
		expect(
			shouldFoldUnfoldedRaw({
				tokenSource: "provider-anchored",
				compiledTokens: 250_000,
				localCompiledTokens: 460_000,
				unfoldedMiddleTurnsCount: 10,
				unfoldedMiddleTokens: 150_000,
				budgets: bigBudgets,
				config: bigCfg,
				thresholdTokens: bigBudgets.autoThresholdTokens,
			}),
		).toBe(true);
		// Zero unfolded turns -> never fires even with huge shedding.
		expect(
			shouldFoldUnfoldedRaw({
				tokenSource: "provider-anchored",
				compiledTokens: 250_000,
				localCompiledTokens: 600_000,
				unfoldedMiddleTurnsCount: 0,
				unfoldedMiddleTokens: 200_000,
				budgets: bigBudgets,
				config: bigCfg,
				thresholdTokens: bigBudgets.autoThresholdTokens,
			}),
		).toBe(false);
		// Tokenizer-only mode has no shedding gap -> never fires via the bridge escape hatch.
		expect(
			shouldFoldUnfoldedRaw({
				tokenSource: "tokenizer",
				compiledTokens: 460_000,
				localCompiledTokens: 460_000,
				unfoldedMiddleTurnsCount: 10,
				unfoldedMiddleTokens: 150_000,
				budgets: bigBudgets,
				config: bigCfg,
				thresholdTokens: bigBudgets.autoThresholdTokens,
			}),
		).toBe(false);

		const medBudgets = computeEffectiveBudgets(DEFAULT_PROFILE_CONFIG, 200_000, 20_000);
		// (160k - 110k) * 0.5 = 25k.
		expect(rawMiddleAutoFoldFloor(medBudgets, DEFAULT_PROFILE_CONFIG)).toBe(25_000);
		// Non-bridge 1-token drift (anchored 159,999 vs local 160,000, unfolded 30,000) MUST NOT fold.
		expect(
			shouldFoldUnfoldedRaw({
				tokenSource: "provider-anchored",
				compiledTokens: 159_999,
				localCompiledTokens: 160_000,
				unfoldedMiddleTurnsCount: 6,
				unfoldedMiddleTokens: 30_000,
				budgets: medBudgets,
				config: DEFAULT_PROFILE_CONFIG,
				thresholdTokens: medBudgets.autoThresholdTokens,
			}),
		).toBe(false);
		// Ordinary +15% tokenizer overestimation (24k < 20% and < 25k floor) MUST NOT fold.
		expect(
			shouldFoldUnfoldedRaw({
				tokenSource: "provider-anchored",
				compiledTokens: 136_000,
				localCompiledTokens: 160_000,
				unfoldedMiddleTurnsCount: 6,
				unfoldedMiddleTokens: 40_000,
				budgets: medBudgets,
				config: DEFAULT_PROFILE_CONFIG,
				thresholdTokens: medBudgets.autoThresholdTokens,
			}),
		).toBe(false);

		const tinyCfg = { ...DEFAULT_PROFILE_CONFIG, budgetTokens: 6_000, softThresholdRatio: 0.5, autoThresholdRatio: 0.6, targetRatio: 0.5 };
		const tinyBudgets = computeEffectiveBudgets(tinyCfg, 6_000, 1_000);
		// Clamped at minSummaryTokens * 2 = 800 so tiny slices are never triggered.
		expect(rawMiddleAutoFoldFloor(tinyBudgets, tinyCfg)).toBe(800);
	});
});

describe("pauseNudgeMode validation and layering", () => {
	test("defaults to auto, accepts valid enum modes via config and session override, and warns on invalid values", () => {
		expect(DEFAULT_PROFILE_CONFIG.pauseNudgeMode).toBe("auto");
		const validModes = ["auto", "nudge-only", "nudge-and-wake", "off"] as const;
		for (const mode of validModes) {
			const res = resolveAutobioConfig({
				cwd,
				configPath,
				sessionEntry: { version: 1, enabled: true, overrides: { pauseNudgeMode: mode } },
			});
			expect(res.config.pauseNudgeMode).toBe(mode);
			expect(res.warnings).toEqual([]);
		}
		writeFileSync(
			configPath,
			JSON.stringify({ version: 1, default: { enabled: true, pauseNudgeMode: "bogus" } }),
		);
		const bad = resolveAutobioConfig({ cwd, configPath });
		expect(bad.config.pauseNudgeMode).toBe("auto");
		expect(bad.warnings.some(w => w.includes('invalid value for "pauseNudgeMode"'))).toBe(true);
	});
});

describe("omitsQuotedThinking", () => {
	test("enables CoT omission for Anthropic models (catalog and custom IDs) and cross-provider Claude, and keeps it off for others", () => {
		expect(omitsQuotedThinking(undefined)).toBe(false);
		expect(
			omitsQuotedThinking({ provider: "anthropic", api: "anthropic-messages", id: "claude-opus-5-5", reasoning: true }),
		).toBe(true);
		expect(
			omitsQuotedThinking({ provider: "anthropic", api: "anthropic-messages", id: "claude-fable-5-2", reasoning: true }),
		).toBe(true);
		expect(
			omitsQuotedThinking({ provider: "anthropic", api: "anthropic-messages", id: "claude-haiku-5-5", reasoning: true }),
		).toBe(true);
		expect(
			omitsQuotedThinking({ provider: "anthropic-api", api: "anthropic-messages", id: "claude-haiku-5-5", reasoning: true }),
		).toBe(true);
		expect(
			omitsQuotedThinking({ provider: "anthropic-api", api: "anthropic-messages", id: "custom-future-model", reasoning: true }),
		).toBe(true);
		expect(
			omitsQuotedThinking({ provider: "anthropic", api: "anthropic-messages", id: "custom-future-model", reasoning: true }),
		).toBe(true);
		expect(
			omitsQuotedThinking({ provider: "aimlapi", api: "openai-completions", id: "claude-sonnet-4-20250514", reasoning: true }),
		).toBe(true);
		expect(
			omitsQuotedThinking({ provider: "opencode-go", api: "openai-completions", id: "deepseek-v4.1-flash", reasoning: true }),
		).toBe(false);
		expect(
			omitsQuotedThinking({ provider: "openai-codex", api: "openai-codex-responses", id: "gpt-6.2-astra", reasoning: true }),
		).toBe(false);
	});
});
