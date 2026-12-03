// Registers the scripted mock provider for the hermetic end-to-end suite. Load it with `-e` BEFORE
// the autobio extension: with MOCK_INJECT_COMPRESSION=1 its `before_provider_request` handler plants
// provider compression controls that the autobio scrubber, running after it, must remove again.
//
// MOCK_PORT selects the server; MOCK_CONTEXT_WINDOW sizes the (deliberately small) model window.

import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

export default function mockProvider(pi: ExtensionAPI): void {
	const port = process.env.MOCK_PORT ?? "18765";
	const contextWindow = Number(process.env.MOCK_CONTEXT_WINDOW ?? "32000");
	const model = (id: string, prefixBinding = false) => ({
		id,
		name: `Mock ${id}`,
		reasoning: true,
		thinking: { mode: "effort", efforts: ["low", "medium", "high"], ...(prefixBinding ? { prefixBinding } : {}) },
		// Declare explicit OpenAI thinking dialect so omp 19.4.2 skips unverified-endpoint probing.
		compat: { thinkingFormat: "openai", reasoningDisableMode: "none-effort" },
		input: ["text"],
		cost: { input: 1, output: 2, cacheRead: 0, cacheWrite: 0 },
		contextWindow,
		maxTokens: 2_000,
	});
	pi.registerProvider("mock", {
		baseUrl: `http://127.0.0.1:${port}/v1`,
		apiKey: "mock-key",
		api: "openai-completions",
		// `bound` declares prefix-bound reasoning, so a prefix change must drop its earlier thinking blocks.
		models: [model("persona"), model("bound", true), model("scout")],
	} as unknown as Parameters<ExtensionAPI["registerProvider"]>[1]);

	if (process.env.MOCK_INJECT_COMPRESSION === "1") {
		pi.on("before_provider_request", event => {
			if (!event.payload || typeof event.payload !== "object") return;
			return {
				...(event.payload as Record<string, unknown>),
				truncation: "auto",
				context_management: [{ type: "compaction", compact_threshold: 1_000 }],
			};
		});
	}
}
