// Minimal test-only helper extension for deterministic and opt-in paid E2E testing of
// `autobio-pin`, session config overrides via SDK `pi.appendEntry`, and `omp-autobio:summarize-range`
// inside the real compiled `omp` binary.

import { appendFileSync } from "node:fs";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import {
	AUTOBIO_PIN_CUSTOM_TYPE,
	CONFIG_ENTRY_TYPE,
	GET_IDENTITY_EVENT,
	IDENTITY_CHANGED_EVENT,
	STATE_ENTRY_TYPE,
	SUMMARIZE_RANGE_EVENT,
} from "../../src/env.ts";
import type { AutobioIdentitySnapshot, AutobioSessionConfigEntry, SummarizeRangeResult } from "../../src/types.ts";

function latestCustomData<T>(branch: readonly Record<string, unknown>[], customType: string): T | undefined {
	for (let i = branch.length - 1; i >= 0; i--) {
		const entry = branch[i];
		if (entry?.type === "custom" && entry.customType === customType && entry.data && typeof entry.data === "object") {
			return entry.data as T;
		}
	}
	return undefined;
}

export default function pinMergeHarness(pi: ExtensionAPI): void {
	const z = pi.zod;
	const identityLog = process.env.TEST_IDENTITY_LOG;
	if (identityLog) {
		const record = (kind: "changed" | "queried", snapshot: AutobioIdentitySnapshot) => {
			appendFileSync(identityLog, `${JSON.stringify({ kind, snapshot })}\n`);
		};
		pi.events.on(IDENTITY_CHANGED_EVENT, data => {
			record("changed", data as AutobioIdentitySnapshot);
		});
		pi.on("session_start", (_event, ctx) => {
			pi.events.emit(GET_IDENTITY_EVENT, {
				version: 1,
				sessionId: ctx.sessionManager.getSessionId(),
				respond: (snapshot: AutobioIdentitySnapshot) => {
					record("queried", snapshot);
				},
			});
		});
	}

	pi.registerCommand("test-pin", {
		description: "Append an autobio-pin marker for E2E testing",
		handler: async (args, _ctx) => {
			const [label, ...rest] = args.trim().split("|");
			const text = (rest.join("|") || label || "PIN-MARKER").trim();
			pi.sendMessage(
				{
					customType: AUTOBIO_PIN_CUSTOM_TYPE,
					content: text,
					display: true,
					attribution: "user",
					details: { label: (label ?? "pin").trim() },
				},
				{ triggerTurn: false },
			);
		},
	});

	pi.registerCommand("test-set-config", {
		description: "Append a merged omp-autobio:config session override via SDK appendEntry for E2E testing",
		handler: async (args, ctx) => {
			const parsed = JSON.parse(args.trim()) as {
				enabled?: boolean;
				agentProfile?: { name: string; path: string };
				overrides?: Record<string, unknown>;
			};
			const branch = ctx.sessionManager.getBranch() as unknown as Record<string, unknown>[];
			const prev = latestCustomData<AutobioSessionConfigEntry>(branch, CONFIG_ENTRY_TYPE);
			const next: AutobioSessionConfigEntry = {
				version: 1,
				enabled: parsed.enabled ?? prev?.enabled ?? true,
				...(parsed.agentProfile ?? prev?.agentProfile ? { agentProfile: parsed.agentProfile ?? prev?.agentProfile } : {}),
				overrides: {
					...(prev?.overrides ?? {}),
					...(parsed.overrides ?? {}),
				},
			};
			pi.appendEntry(CONFIG_ENTRY_TYPE, next);
		},
	});

	pi.registerTool({
		name: "test_summarize_range",
		label: "test_summarize_range",
		description: "Emit omp-autobio:summarize-range on the session EventBus and return its JSON result.",
		parameters: z.object({
			budgetTokens: z.number().int().min(100),
			focus: z.string().optional(),
		}) as never,
		loadMode: "essential",
		approval: "read",
		execute: async (toolCallId, params, signal, _onUpdate, ctx) => {
			const p = params as { budgetTokens: number; focus?: string };
			const branchBefore = ctx.sessionManager.getBranch() as unknown as Record<string, unknown>[];
			const leafBefore = ctx.sessionManager.getLeafId();
			const stateBefore = JSON.stringify(latestCustomData(branchBefore, STATE_ENTRY_TYPE) ?? null);

			let pending: Promise<SummarizeRangeResult> | undefined;
			pi.events.emit(SUMMARIZE_RANGE_EVENT, {
				version: 1,
				sessionId: ctx.sessionManager.getSessionId(),
				options: { budgetTokens: p.budgetTokens, focus: p.focus, signal },
				respond: (promise: Promise<SummarizeRangeResult>) => {
					pending = promise;
				},
			});
			if (!pending) {
				return {
					content: [{ type: "text", text: JSON.stringify({ status: "error", reason: "no listener" }) }],
					details: { error: "no listener" },
					isError: true,
				};
			}
			const result = await pending;
			const branchAfter = ctx.sessionManager.getBranch() as unknown as Record<string, unknown>[];
			const leafAfter = ctx.sessionManager.getLeafId();
			const stateAfter = JSON.stringify(latestCustomData(branchAfter, STATE_ENTRY_TYPE) ?? null);
			const prefixUnchanged =
				branchAfter.length >= branchBefore.length &&
				branchBefore.every((e, i) => e.id === branchAfter[i]?.id);
			const addedEntries = prefixUnchanged ? branchAfter.slice(branchBefore.length) : [];
			const isOwnHostToolStart = (e: Record<string, unknown>): boolean =>
				e.type === "custom" &&
				e.customType === "tool_execution_start" &&
				typeof e.data === "object" &&
				e.data !== null &&
				(e.data as { toolCallId?: unknown }).toolCallId === toolCallId;
			const autobioEntriesAdded = addedEntries.filter(
				e => typeof e.customType === "string" && e.customType.startsWith("omp-autobio:"),
			).length;
			const unexpectedEntriesAdded = addedEntries.filter(e => !isOwnHostToolStart(e)).length;
			const snapshotGuard = {
				leafBefore,
				leafAfter,
				branchLenBefore: branchBefore.length,
				branchLenAfter: branchAfter.length,
				prefixUnchanged,
				autobioEntriesAdded,
				unexpectedEntriesAdded,
				stateUnchanged: stateBefore === stateAfter,
			};
			return {
				content: [{ type: "text", text: JSON.stringify(result) }],
				details: { ...(result as unknown as Record<string, unknown>), snapshotGuard },
				...(result.status !== "ok" ? { isError: true } : {}),
			};
		},
	});
}
