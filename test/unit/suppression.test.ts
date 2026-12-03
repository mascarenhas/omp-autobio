import { describe, expect, test } from "bun:test";
import { lookup } from "@oh-my-pi/pi-coding-agent/config/registry";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import {
	applySessionSuppression,
	isSecretsObfuscationEnabled,
	SUPPRESSED_SETTING_IDS,
	scrubProviderPayload,
} from "../../src/suppression.ts";

function effective(settings: Settings): Record<string, unknown> {
	return Object.fromEntries(SUPPRESSED_SETTING_IDS.map(id => [id, lookup(id)!.get(settings)]));
}

describe("applySessionSuppression", () => {
	test("switches off every competing host mechanism for the session", () => {
		const settings = Settings.isolated();
		const handle = applySessionSuppression(settings);

		expect(SUPPRESSED_SETTING_IDS).toHaveLength(11);
		expect([...handle.applied].sort()).toEqual([...SUPPRESSED_SETTING_IDS].sort());
		expect(handle.missing).toEqual([]);
		expect(handle.active).toBe(true);
		expect(effective(settings)).toEqual({
			"compaction.enabled": false,
			"compaction.midTurnEnabled": false,
			"compaction.idleEnabled": false,
			"compaction.asyncEnabled": false,
			"compaction.experimentalContextManagement": false,
			"compaction.methodOrder": [],
			"compaction.supersedeReads": false,
			"compaction.dropUseless": false,
			"snapcompact.systemPrompt": "none",
			"snapcompact.toolResults": false,
			"contextPromotion.enabled": false,
		});
	});

	test("restore clears its overrides and leaves no trace where the session had none", () => {
		const settings = Settings.isolated();
		const before = effective(settings);
		const handle = applySessionSuppression(settings);
		handle.restore();

		expect(handle.active).toBe(false);
		expect(effective(settings)).toEqual(before);
		expect(settings.overlayLayers().overrides).toEqual({});
	});

	test("restore puts back the session's own prior runtime overrides exactly", () => {
		const settings = Settings.isolated({
			"compaction.methodOrder": ["soft"],
			"compaction.idleEnabled": true,
			"contextPromotion.enabled": true,
			"snapcompact.systemPrompt": "all",
		});
		const priorOverrides = settings.overlayLayers().overrides;
		const handle = applySessionSuppression(settings);
		expect(lookup("contextPromotion.enabled")!.get(settings)).toBe(false);

		handle.restore();
		expect(settings.overlayLayers().overrides).toEqual(priorOverrides);
		expect(lookup("compaction.methodOrder")!.get(settings)).toEqual(["soft"]);
		expect(lookup("snapcompact.systemPrompt")!.get(settings)).toBe("all");
	});

	test("restore keeps an override someone changed while suppression was active", () => {
		const settings = Settings.isolated();
		const handle = applySessionSuppression(settings);
		lookup("compaction.enabled")!.override(settings, true);

		handle.restore();
		expect(lookup("compaction.enabled")!.get(settings)).toBe(true);
		expect(settings.overlayLayers().overrides).toEqual({ compaction: { enabled: true } });
	});

	test("restore is idempotent and does not clobber overrides made after it", () => {
		const settings = Settings.isolated();
		const handle = applySessionSuppression(settings);
		handle.restore();
		lookup("compaction.dropUseless")!.override(settings, false);
		handle.restore();
		expect(settings.overlayLayers().overrides).toEqual({ compaction: { dropUseless: false } });
	});

	test("enforce re-asserts overrides that drifted and reports them", () => {
		const settings = Settings.isolated();
		const handle = applySessionSuppression(settings);
		expect(handle.enforce()).toEqual([]);

		lookup("compaction.enabled")!.clearOverride(settings);
		lookup("compaction.methodOrder")!.override(settings, ["shake"]);
		expect(handle.enforce().sort()).toEqual(["compaction.enabled", "compaction.methodOrder"]);
		expect(lookup("compaction.enabled")!.get(settings)).toBe(false);
		expect(lookup("compaction.methodOrder")!.get(settings)).toEqual([]);

		handle.restore();
		expect(handle.enforce()).toEqual([]);
		expect(lookup("compaction.enabled")!.get(settings)).toBe(true);
	});
});

describe("isSecretsObfuscationEnabled", () => {
	test("reflects omp 19.4.2 enum modes (auto/on/off), legacy booleans, and fails closed when unreadable", () => {
		// omp 19.4.2 defaults secrets.enabled to "auto" (paste obfuscation active -> fail closed).
		expect(isSecretsObfuscationEnabled(Settings.isolated())).toBe(true);
		expect(isSecretsObfuscationEnabled(Settings.isolated({ "secrets.enabled": "auto" }))).toBe(true);
		expect(isSecretsObfuscationEnabled(Settings.isolated({ "secrets.enabled": "on" }))).toBe(true);
		expect(isSecretsObfuscationEnabled(Settings.isolated({ "secrets.enabled": "off" }))).toBe(false);
		expect(isSecretsObfuscationEnabled(Settings.isolated({ "secrets.enabled": true }))).toBe(true);
		expect(isSecretsObfuscationEnabled(Settings.isolated({ "secrets.enabled": false }))).toBe(false);
		expect(isSecretsObfuscationEnabled(undefined)).toBe(true);
	});
});

describe("scrubProviderPayload", () => {
	test("strips Anthropic compaction controls and keeps clear_thinking", () => {
		const payload = {
			model: "claude",
			messages: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
			compaction: { type: "summarize" },
			context_management: {
				edits: [
					{ type: "clear_thinking_20251015", keep: "all" },
					{ type: "compact_20260112", trigger: { type: "input_tokens", value: 150_000 } },
					{ type: "clear_tool_uses_20250919" },
				],
			},
			anthropic_beta: ["compact-2026-09-04", "interleaved-thinking-2025-05-14", "compact-2026-01-12"],
		};
		const snapshot = structuredClone(payload);
		const result = scrubProviderPayload(payload, { api: "anthropic-messages", provider: "anthropic" });

		expect(result.changed).toBe(true);
		expect(result.payload).toEqual({
			model: "claude",
			messages: payload.messages,
			context_management: { edits: [{ type: "clear_thinking_20251015", keep: "all" }] },
			anthropic_beta: ["interleaved-thinking-2025-05-14"],
		});
		expect(result.removed.sort()).toEqual(["anthropic_beta", "compaction", "context_management.edits"]);
		expect(payload).toEqual(snapshot);
	});

	test("drops context_management and the beta list entirely when nothing else is left in them", () => {
		const result = scrubProviderPayload({
			messages: [],
			context_management: { edits: [{ type: "compact_20260112" }] },
			betas: ["compact-2026-09-04"],
		});
		expect(result.payload).toEqual({ messages: [] });
	});

	test("keeps the replay edit and beta when signed compaction history is in the request", () => {
		const payload = {
			messages: [
				{ role: "user", content: [{ type: "compaction", content: "earlier summary", encrypted_content: "opaque" }] },
				{ role: "user", content: "next" },
			],
			context_management: {
				edits: [{ type: "clear_thinking_20251015", keep: "all" }, { type: "compact_20260112" }],
			},
			anthropic_beta: ["compact-2026-01-12"],
		};
		const result = scrubProviderPayload(payload);
		expect(result.changed).toBe(false);
		expect(result.payload).toBe(payload);
	});

	test("scrubs Anthropic controls nested in Bedrock Converse additionalModelRequestFields", () => {
		const payload = {
			messages: [],
			additionalModelRequestFields: {
				thinking: { type: "adaptive" },
				context_management: { edits: [{ type: "compact_20260112" }] },
				anthropic_beta: ["compact-2026-09-04", "interleaved-thinking-2025-05-14"],
			},
		};
		const result = scrubProviderPayload(payload, { api: "bedrock-converse-stream", provider: "amazon-bedrock" });
		expect(result.payload).toEqual({
			messages: [],
			additionalModelRequestFields: {
				thinking: { type: "adaptive" },
				anthropic_beta: ["interleaved-thinking-2025-05-14"],
			},
		});
		expect(payload.additionalModelRequestFields.context_management.edits).toHaveLength(1);
	});

	test("disables OpenAI Responses compaction and truncation without touching conversation state", () => {
		const input = [
			{ type: "compaction", encrypted_content: "opaque-history" },
			{ role: "user", content: "hello" },
		];
		const payload = {
			model: "gpt",
			input,
			previous_response_id: "resp_123",
			truncation: "auto",
			context_management: [{ type: "compaction", compact_threshold: 200_000 }],
		};
		const result = scrubProviderPayload(payload, { api: "openai-responses", provider: "openai" });
		expect(result.payload).toEqual({
			model: "gpt",
			input,
			previous_response_id: "resp_123",
			truncation: "disabled",
		});
		expect((result.payload as typeof payload).input).toBe(input);
		expect(result.removed.sort()).toEqual(["context_management", "truncation"]);
	});

	test("returns the very same payload when there is nothing to scrub", () => {
		const google = { cachedContent: "cachedContents/abc", contents: [{ role: "user", parts: [{ text: "hi" }] }] };
		expect(scrubProviderPayload(google)).toEqual({ payload: google, changed: false, removed: [] });
		expect(scrubProviderPayload(google).payload).toBe(google);

		const anthropic = {
			messages: [],
			context_management: { edits: [{ type: "clear_thinking_20251015", keep: "all" }] },
			truncation: "disabled",
		};
		expect(scrubProviderPayload(anthropic).payload).toBe(anthropic);
		expect(scrubProviderPayload("not an object").changed).toBe(false);
	});
});
