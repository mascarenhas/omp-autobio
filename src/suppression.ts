import type { Model } from "@oh-my-pi/pi-ai";
import { lookup } from "@oh-my-pi/pi-coding-agent/config/registry";
import { findScopedSettings, type Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { isRecord } from "./branch.ts";

/**
 * Session-only overrides that switch off every host mechanism rewriting or discarding context on
 * its own: compaction in all its triggers and methods, automatic tool-result pruning, snapcompact
 * imaging, and overflow promotion (which drops the failed turn before compaction is even consulted).
 */
const SUPPRESSED_VALUES: Record<string, unknown> = {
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
};

export const SUPPRESSED_SETTING_IDS: readonly string[] = Object.keys(SUPPRESSED_VALUES);

const SECRETS_ENABLED_SETTING_ID = "secrets.enabled";

export interface SettingsSuppressionHandle {
	/** Setting ids this handle overrode. */
	readonly applied: readonly string[];
	/** Suppressed ids the host does not register (nothing to override). */
	readonly missing: readonly string[];
	/** False once {@link restore} ran, and for a handle created without a settings instance. */
	readonly active: boolean;
	/** Re-asserts every override something else changed or cleared since; returns their ids. */
	enforce(): string[];
	/** Puts back each prior own runtime override, or clears ours where there was none. Idempotent. */
	restore(): void;
}

/** This instance's own runtime override of the setting at `segments`, or undefined when it has none. */
function ownOverride(overrides: unknown, segments: readonly string[]): unknown {
	let value = overrides;
	for (const segment of segments) {
		if (!isRecord(value)) return undefined;
		value = value[segment];
	}
	return value;
}

/**
 * Whether the host obfuscates secrets before provider requests. Side inference bypasses that
 * boundary, so the answer is `true` (fail closed) whenever the setting cannot be read.
 *
 * omp 19.4.2 changed `secrets.enabled` from a boolean (`false` / `true`) to a three-state enum
 * (`"off" | "auto" | "on"`, default `"auto"`). Only explicit `false` or `"off"` disables
 * obfuscation; every other value fails closed.
 */
export function isSecretsObfuscationEnabled(settings: Settings | undefined = findScopedSettings()): boolean {
	const setting = lookup(SECRETS_ENABLED_SETTING_ID);
	if (!settings || !setting) return true;
	const value = setting.get(settings);
	return value !== false && value !== "off";
}

/**
 * Overrides the suppressed settings on `settings` (default: the active session's instance) for the
 * life of the returned handle. Only the instance's own runtime-override layer is written and later
 * restored; inherited, project and global values are never touched.
 */
export function applySessionSuppression(settings: Settings | undefined = findScopedSettings()): SettingsSuppressionHandle {
	const applied: string[] = [];
	const missing: string[] = [];
	const priorOverrides = new Map<string, unknown>();
	let active = settings !== undefined;

	if (settings) {
		const before = settings.overlayLayers().overrides;
		for (const [id, value] of Object.entries(SUPPRESSED_VALUES)) {
			const setting = lookup(id);
			if (!setting) {
				missing.push(id);
				continue;
			}
			priorOverrides.set(id, ownOverride(before, setting.segments));
			setting.override(settings, value);
			applied.push(id);
		}
	}

	return {
		applied,
		missing,
		get active() {
			return active;
		},
		enforce() {
			if (!active || !settings) return [];
			const current = settings.overlayLayers().overrides;
			const reasserted: string[] = [];
			for (const id of applied) {
				const setting = lookup(id)!;
				if (Bun.deepEquals(ownOverride(current, setting.segments), SUPPRESSED_VALUES[id])) continue;
				setting.override(settings, SUPPRESSED_VALUES[id]);
				reasserted.push(id);
			}
			return reasserted;
		},
		restore() {
			if (!active || !settings) return;
			active = false;
			const current = settings.overlayLayers().overrides;
			for (const id of applied) {
				const setting = lookup(id)!;
				// An override someone changed while we were active is theirs now; leave it.
				if (!Bun.deepEquals(ownOverride(current, setting.segments), SUPPRESSED_VALUES[id])) continue;
				const prior = priorOverrides.get(id);
				if (prior === undefined) setting.clearOverride(settings);
				else setting.override(settings, prior);
			}
		},
	};
}

export interface ScrubResult {
	/** The input itself when nothing was removed, otherwise a copy without the compaction controls. */
	payload: unknown;
	changed: boolean;
	/** Paths of the controls removed or rewritten, for telemetry. */
	removed: string[];
}

/** Whether the request replays a provider-signed compaction block, which its original edit and beta must accompany. */
function replaysCompactionBlock(messages: unknown): boolean {
	if (!Array.isArray(messages)) return false;
	return messages.some(
		message =>
			isRecord(message) &&
			Array.isArray(message.content) &&
			message.content.some(block => isRecord(block) && block.type === "compaction"),
	);
}

/**
 * Removes Anthropic-shaped compaction controls from `fields` (a Messages body, or Bedrock Converse
 * `additionalModelRequestFields`). Returns the cleaned copy, or `fields` itself when nothing applied.
 */
function scrubAnthropicFields(
	fields: Record<string, unknown>,
	keepCompactionReplay: boolean,
	path: string,
	removed: string[],
): Record<string, unknown> {
	let next = fields;
	const mutable = () => {
		if (next === fields) next = { ...fields };
		return next;
	};

	// An on-demand `compaction` request and the OpenAI item list share no shape with this edit object.
	if (isRecord(fields.compaction)) {
		delete mutable().compaction;
		removed.push(`${path}compaction`);
	}

	const management = fields.context_management;
	if (isRecord(management) && Array.isArray(management.edits)) {
		const edits = management.edits.filter(edit => {
			const type = isRecord(edit) && typeof edit.type === "string" ? edit.type : "";
			if (type.startsWith("clear_tool_uses_")) return false;
			return !type.startsWith("compact_") || keepCompactionReplay;
		});
		if (edits.length !== management.edits.length) {
			if (edits.length === 0) delete mutable().context_management;
			else mutable().context_management = { ...management, edits };
			removed.push(`${path}context_management.edits`);
		}
	}

	for (const key of ["anthropic_beta", "betas"]) {
		const betas = fields[key];
		if (!Array.isArray(betas) || keepCompactionReplay) continue;
		const kept = betas.filter(beta => typeof beta !== "string" || !beta.startsWith("compact-"));
		if (kept.length === betas.length) continue;
		if (kept.length === 0) delete mutable()[key];
		else mutable()[key] = kept;
		removed.push(`${path}${key}`);
	}
	return next;
}

/**
 * Strips request-level provider compaction and truncation controls from an outgoing payload:
 * Anthropic `compaction`, `compact_*` / `clear_tool_uses_*` context edits and `compact-*` betas
 * (also under Bedrock `additionalModelRequestFields`), OpenAI Responses `context_management`
 * compaction entries, and `truncation: "auto"`. Conversation state is never touched: signed
 * compaction history blocks (and the edit and beta their replay needs), `clear_thinking_*`,
 * `previous_response_id`, input items and Google `cachedContent` all pass through.
 *
 * Pure: `payload` is not mutated. `_model` is accepted for the hook signature; detection is by shape.
 */
export function scrubProviderPayload(payload: unknown, _model?: Pick<Model, "api" | "provider">): ScrubResult {
	const removed: string[] = [];
	if (!isRecord(payload)) return { payload, changed: false, removed };

	const keepCompactionReplay = replaysCompactionBlock(payload.messages);
	let next = scrubAnthropicFields(payload, keepCompactionReplay, "", removed);
	const mutable = () => {
		if (next === payload) next = { ...payload };
		return next;
	};

	const additional = payload.additionalModelRequestFields;
	if (isRecord(additional)) {
		const cleaned = scrubAnthropicFields(additional, keepCompactionReplay, "additionalModelRequestFields.", removed);
		if (cleaned !== additional) mutable().additionalModelRequestFields = cleaned;
	}

	const management = payload.context_management;
	if (Array.isArray(management)) {
		const kept = management.filter(item => !isRecord(item) || item.type !== "compaction");
		if (kept.length !== management.length) {
			if (kept.length === 0) delete mutable().context_management;
			else mutable().context_management = kept;
			removed.push("context_management");
		}
	}

	if (payload.truncation === "auto") {
		mutable().truncation = "disabled";
		removed.push("truncation");
	}

	return { payload: next, changed: next !== payload, removed };
}
