// Scripted OpenAI chat-completions server for the hermetic end-to-end suite. Every request body is
// kept whole (and mirrored to a JSONL file) so scenarios can assert on exactly what reached the wire:
// the system prompt, the compiled message list, and any provider compression controls.

import { appendFileSync } from "node:fs";
import { Tokenizer } from "@oh-my-pi/pi-agent-core";

const mockTokenizer = new Tokenizer();
export interface ToolCallSpec {
	name: string;
	args?: Record<string, unknown>;
}

export interface Reply {
	text?: string;
	tools?: ToolCallSpec[];
	/** Streamed as `reasoning_content` before the text. */
	thinking?: string;
	/** Streamed as an unclosed inline `<think>` block (no `thinkingSignature`, matching mid-stream interrupts). */
	unsignedThinking?: string;
	/** Milliseconds held after the first SSE frame. */
	delayMs?: number;
	/** Milliseconds held after streaming `thinking` / `unsignedThinking` (cancels promptly on request abort). */
	afterThinkingDelayMs?: number;
	/** HTTP error status instead of a completion. */
	status?: number;
}

export interface WireMessage {
	role: string;
	content?: unknown;
	reasoning_content?: unknown;
	tool_calls?: { id: string; function: { name: string; arguments: string } }[];
	tool_call_id?: string;
}

export interface WireRequest {
	n: number;
	model: string;
	/** Every `system`/`developer` message, joined. */
	system: string;
	/** Non-system messages in wire order. */
	messages: WireMessage[];
	/** Names of the tool schemas sent. */
	tools: string[];
	/** Text of the final message. */
	last: string;
	/** All message text (system excluded), one `role: text` line per message. */
	transcript: string;
	/** The complete request body as received. */
	body: Record<string, unknown>;
	/** Index of the rule that answered; -1 default, -2 auxiliary host request. */
	rule: number;
}

export interface Rule {
	when?: (req: WireRequest) => boolean;
	/** Stop matching after this many answers. */
	times?: number;
	reply: Reply | ((req: WireRequest) => Reply);
}

export interface Script {
	rules: Rule[];
	default?: Reply | ((req: WireRequest) => Reply);
}

export function contentText(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content.map(part => (part && typeof part === "object" && "text" in part ? String(part.text) : "")).join("");
}

function renderMessage(message: WireMessage): string {
	const calls = message.tool_calls?.map(call => `${call.function.name}(${call.function.arguments})`).join(" ") ?? "";
	return `${message.role}: ${contentText(message.content)}${calls ? ` ${calls}` : ""}`;
}

export function tool(name: string, args: Record<string, unknown> = {}): ToolCallSpec {
	return { name, args };
}

export class MockLlm {
	readonly log: WireRequest[] = [];
	#script: Script = { rules: [] };
	#fired = new Map<number, number>();
	#server: Bun.Server<undefined> | undefined;
	readonly #logFile: string | undefined;

	constructor(logFile?: string) {
		this.#logFile = logFile;
	}

	setScript(script: Script): void {
		this.#script = script;
		this.#fired.clear();
	}

	get port(): number {
		return this.#server?.port ?? 0;
	}

	start(): number {
		this.#server = Bun.serve({ hostname: "127.0.0.1", port: 0, idleTimeout: 0, fetch: req => this.#handle(req) });
		return this.port;
	}

	stop(): void {
		this.#server?.stop(true);
	}

	/** Requests whose `model` matches, in arrival order. */
	requests(model?: string): WireRequest[] {
		return model ? this.log.filter(r => r.model === model) : this.log;
	}

	#pick(req: WireRequest): { reply: Reply; rule: number } {
		const resolve = (reply: Reply | ((req: WireRequest) => Reply)): Reply =>
			typeof reply === "function" ? reply(req) : reply;
		for (const [index, rule] of this.#script.rules.entries()) {
			const used = this.#fired.get(index) ?? 0;
			if (rule.times !== undefined && used >= rule.times) continue;
			if (rule.when && !rule.when(req)) continue;
			this.#fired.set(index, used + 1);
			return { reply: resolve(rule.reply), rule: index };
		}
		return { reply: this.#script.default ? resolve(this.#script.default) : { text: "OK" }, rule: -1 };
	}

	async #handle(request: Request): Promise<Response> {
		const url = new URL(request.url);
		if (request.method !== "POST" || !url.pathname.endsWith("/chat/completions")) {
			return new Response("{}", { status: 404 });
		}
		const body = (await request.json()) as Record<string, unknown> & {
			model: string;
			messages?: WireMessage[];
			tools?: { function?: { name?: string } }[];
			stream?: boolean;
		};
		const all = body.messages ?? [];
		const isSystem = (m: WireMessage): boolean => m.role === "system" || m.role === "developer";
		const messages = all.filter(m => !isSystem(m));
		const req: WireRequest = {
			n: this.log.length + 1,
			model: body.model,
			system: all.filter(isSystem).map(m => contentText(m.content)).join("\n\n"),
			messages,
			tools: (body.tools ?? []).map(t => t.function?.name ?? "").filter(Boolean),
			last: messages.length ? renderMessage(messages[messages.length - 1]!) : "",
			transcript: messages.map(renderMessage).join("\n"),
			body,
			rule: -1,
		};
		// Session titles and composer predictions also reach the model: answer them without consuming rules.
		const isAux = req.tools.length === 0 && messages.length <= 2 && /\b(title|predict)/i.test(req.system);
		const picked = isAux ? { reply: { text: "ok" } as Reply, rule: -2 } : this.#pick(req);
		req.rule = picked.rule;
		const reply = picked.reply;
		this.log.push(req);
		if (this.#logFile) appendFileSync(this.#logFile, `${JSON.stringify(req)}\n`);

		if (reply.status) {
			return Response.json(
				{ error: { message: reply.text ?? "mock failure", type: "invalid_request_error" } },
				{ status: reply.status },
			);
		}
		const id = `chatcmpl-${req.n}`;
		const toolFragments: string[] = [];
		for (const t of body.tools ?? []) {
			const fn = t.function as { name?: string; description?: string; parameters?: unknown } | undefined;
			if (fn?.name) toolFragments.push(fn.name);
			if (fn?.description) toolFragments.push(fn.description);
			if (fn?.parameters) toolFragments.push(JSON.stringify(fn.parameters));
		}
		const messageFragments = all.map(m => {
			const parts: string[] = [contentText(m.content)];
			if (typeof m.reasoning_content === "string") parts.push(m.reasoning_content);
			for (const tc of m.tool_calls ?? []) parts.push(tc.function.name, tc.function.arguments);
			return parts.filter(Boolean).join("\n");
		});
		const usage = {
			prompt_tokens: mockTokenizer.countTokens([...messageFragments, ...toolFragments], "strict"),
			completion_tokens: mockTokenizer.countTokens(`${reply.text ?? ""}\n${reply.thinking ?? ""}`, "strict") + 1,
			total_tokens: 0,
		};
		usage.total_tokens = usage.prompt_tokens + usage.completion_tokens;
		const toolCalls = (reply.tools ?? []).map((call, index) => ({
			index,
			id: `call_${req.n}_${index}`,
			type: "function",
			function: { name: call.name, arguments: JSON.stringify(call.args ?? {}) },
		}));
		const finish = toolCalls.length ? "tool_calls" : "stop";
		if (body.stream === false) {
			if (reply.delayMs) await Bun.sleep(reply.delayMs);
			return Response.json({
				id,
				object: "chat.completion",
				created: 1,
				model: body.model,
				choices: [
					{
						index: 0,
						finish_reason: finish,
						message: {
							role: "assistant",
							content: reply.text ?? "",
							...(reply.thinking ? { reasoning_content: reply.thinking } : {}),
							...(toolCalls.length ? { tool_calls: toolCalls.map(({ index: _index, ...call }) => call) } : {}),
						},
					},
				],
				usage,
			});
		}
		const encoder = new TextEncoder();
		const frame = (payload: Record<string, unknown>): Uint8Array =>
			encoder.encode(`data: ${JSON.stringify({ id, object: "chat.completion.chunk", created: 1, model: body.model, ...payload })}\n\n`);
		const delta = (d: Record<string, unknown>, finishReason: string | null = null): Uint8Array =>
			frame({ choices: [{ index: 0, delta: d, finish_reason: finishReason }] });
		const stream = new ReadableStream({
			async start(controller) {
				controller.enqueue(delta({ role: "assistant", content: "" }));
				if (reply.delayMs) await Bun.sleep(reply.delayMs);
				if (reply.thinking) controller.enqueue(delta({ reasoning_content: reply.thinking }));
				if (reply.unsignedThinking) controller.enqueue(delta({ content: `<think>${reply.unsignedThinking}` }));
				if (reply.afterThinkingDelayMs && !request.signal.aborted) {
					const { promise, resolve } = Promise.withResolvers<void>();
					const timer = setTimeout(resolve, reply.afterThinkingDelayMs);
					const onAbort = () => {
						clearTimeout(timer);
						resolve();
					};
					request.signal.addEventListener("abort", onAbort, { once: true });
					await promise;
					request.signal.removeEventListener("abort", onAbort);
					if (request.signal.aborted) {
						try {
							controller.close();
						} catch {}
						return;
					}
				}
				if (reply.text) controller.enqueue(delta({ content: reply.text }));
				for (const call of toolCalls) controller.enqueue(delta({ tool_calls: [call] }));
				controller.enqueue(delta({}, finish));
				controller.enqueue(frame({ choices: [], usage }));
				controller.enqueue(encoder.encode("data: [DONE]\n\n"));
				controller.close();
			},
		});
		return new Response(stream, { headers: { "content-type": "text/event-stream" } });
	}
}
