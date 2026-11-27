/**
 * Core structure-only transformations for Tool-Only I/O:
 *
 * 1. `migrateTranscriptSystemToToolDescription` & `migratePayloadSystemToToolDescription`:
 *    Moves 100% of `system_instruction` verbatim into `emit_reply` (`tool.description`) and clears
 *    the top-level system prompt field. Zero prompt characters are added, deleted, or rewritten.
 *
 * 2. `foldConversationToToolOnly` & `createToolOnlyConvertToLlm`:
 *    - Preserves `SessionManager` JSONL entries untouched; transforms only outbound copies.
 *    - Emits a static bootstrap `user` turn + synthetic `emit_reply` pair for Turn 1 so even the
 *      very first user input flows through `function_result` (including PNG mode).
 *    - Folds every subsequent `user` message into the preceding `emit_reply` `toolResult`,
 *      optionally rendering user text into white-background black-text PNG `ImageContent` blocks.
 *    - Leaves normal work tools (`read`, `bash`, `edit`, `write`, `grep`, `find`, `ls`, MCP) and
 *      every `thinking` block + `thinkingSignature` / `thoughtSignature` 100% untouched.
 */

import { type ImageContentBlock, renderTextToWhiteBgPng, type TextToPngOptions } from "./text-to-png.ts";

export const EMIT_REPLY_TOOL_NAME = "emit_reply";
export const EMIT_REPLY_PLACEHOLDER_RESULT = "awaiting_next_input";
export const SEED_TOOL_CALL_ID = "call_tool_only_seed_0";
export const SKIP_THOUGHT_SIGNATURE = "skip_thought_signature_validator";
export const DEFAULT_BOOTSTRAP_TEXT = ".";

export interface TextBlock {
	type: "text";
	text: string;
	textSignature?: string;
}

export interface ImageBlock {
	type: "image";
	mimeType: string;
	data: string;
}

export interface ThinkingBlock {
	type: "thinking";
	thinking: string;
	thinkingSignature?: string;
	redacted?: boolean;
}

export interface ToolCallBlock {
	type: "toolCall";
	id: string;
	name: string;
	arguments: Record<string, unknown>;
	thoughtSignature?: string;
	namespace?: string;
	argumentsError?: string;
}

export interface ToolDecl {
	name: string;
	description: string;
	parameters: object;
	constrainedSampling?: unknown;
}

export interface SystemMsg {
	role: "system";
	content: string | TextBlock[];
	sections?: Record<string, string | null>;
	toolsAdded?: ToolDecl[];
	toolsRemoved?: { name: string }[];
	timestamp: number;
}

export interface UserMsg {
	role: "user";
	content: string | (TextBlock | ImageBlock)[];
	timestamp: number;
}

export interface AssistantMsg {
	role: "assistant";
	content: (TextBlock | ThinkingBlock | ToolCallBlock)[];
	api: string;
	provider: string;
	model: string;
	usage: {
		input: number;
		output: number;
		cacheRead: number;
		cacheWrite: number;
		totalTokens: number;
		cost: { input: number; output: number; cacheRead: number; cacheWrite: number; total: number };
	};
	stopReason: string;
	timestamp: number;
	[key: string]: unknown;
}

export interface ToolResultMsg {
	role: "toolResult";
	toolCallId: string;
	toolName: string;
	content: (TextBlock | ImageBlock)[];
	details?: unknown;
	isError: boolean;
	timestamp: number;
	[key: string]: unknown;
}

export type AnyAgentMsg =
	| SystemMsg
	| UserMsg
	| AssistantMsg
	| ToolResultMsg
	| {
			role: string;
			timestamp?: number;
			[key: string]: unknown;
	  };

export type LlmMsg = SystemMsg | UserMsg | AssistantMsg | ToolResultMsg;

export interface ToolOnlyTransformOptions {
	/** Name of the terminating reply tool whose `description` receives `system_instruction`. Default: `"emit_reply"` */
	replyToolName?: string;
	/** Fixed Turn-1 bootstrap user text. Default: `"."` */
	bootstrapText?: string;
	/** Decide whether a specific user message should be converted to white-bg black-text PNG. */
	shouldRenderUserAsPng?: (msg: UserMsg, userTurnIndex: number) => boolean;
	/** PNG rendering configuration. */
	pngOptions?: TextToPngOptions;
}

const COMPACTION_PREFIX = "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";
const COMPACTION_SUFFIX = "\n</summary>";
const BRANCH_PREFIX = "The following is a summary of a branch that this conversation came back from:\n\n<summary>\n";
const BRANCH_SUFFIX = "</summary>";

/**
 * Convert Pi `AgentMessage[]` custom entries (`bashExecution`, `custom`, `branchSummary`,
 * `compactionSummary`) into standard LLM `Message[]` without mutating any message content.
 */
export function normalizeAgentMessagesToLlm(messages: readonly AnyAgentMsg[]): LlmMsg[] {
	const out: LlmMsg[] = [];
	for (const m of messages) {
		switch (m.role) {
			case "system":
			case "user":
			case "assistant":
			case "toolResult":
				out.push(m as LlmMsg);
				break;
			case "bashExecution": {
				if (m.excludeFromContext) break;
				const cmd = typeof m.command === "string" ? m.command : "";
				const output = typeof m.output === "string" ? m.output : "";
				let text = `Ran \`${cmd}\`\n`;
				text += output ? `\`\`\`\n${output}\n\`\`\`` : "(no output)";
				if (m.cancelled) {
					text += "\n\n(command cancelled)";
				} else if (typeof m.exitCode === "number" && m.exitCode !== 0) {
					text += `\n\nCommand exited with code ${m.exitCode}`;
				}
				if (m.truncated) {
					const note =
						typeof m.fullOutputPath === "string"
							? `Output truncated. Full output: ${m.fullOutputPath}`
							: typeof m.fullOutputError === "string"
								? `Output truncated. Could not save the full output: ${m.fullOutputError}`
								: "Output truncated";
					text += `\n\n[${note}]`;
				}
				out.push({
					role: "user",
					content: [{ type: "text", text }],
					timestamp: typeof m.timestamp === "number" ? m.timestamp : 0,
				});
				break;
			}
			case "custom": {
				const rawContent = m.content;
				const content: (TextBlock | ImageBlock)[] =
					typeof rawContent === "string"
						? [{ type: "text", text: rawContent }]
						: Array.isArray(rawContent)
							? (rawContent as (TextBlock | ImageBlock)[])
							: [];
				out.push({
					role: "user",
					content,
					timestamp: typeof m.timestamp === "number" ? m.timestamp : 0,
				});
				break;
			}
			case "branchSummary": {
				const summary = typeof m.summary === "string" ? m.summary : "";
				out.push({
					role: "user",
					content: [{ type: "text", text: BRANCH_PREFIX + summary + BRANCH_SUFFIX }],
					timestamp: typeof m.timestamp === "number" ? m.timestamp : 0,
				});
				break;
			}
			case "compactionSummary": {
				const summary = typeof m.summary === "string" ? m.summary : "";
				out.push({
					role: "user",
					content: [{ type: "text", text: COMPACTION_PREFIX + summary + COMPACTION_SUFFIX }],
					timestamp: typeof m.timestamp === "number" ? m.timestamp : 0,
				});
				break;
			}
			default:
				break;
		}
	}
	return out;
}

/**
 * Extract the exact replayed system prompt text across all transcript `SystemMessage`s,
 * matching `@earendil-works/pi-ai`'s `getCurrentSystemPrompt()` byte-for-byte.
 */
export function replaySystemPromptText(messages: readonly LlmMsg[]): string {
	const contentParts: string[] = [];
	const sections = new Map<string, string>();

	for (const msg of messages) {
		if (msg.role !== "system") continue;
		const text =
			typeof msg.content === "string"
				? msg.content
				: msg.content
						.filter((b): b is TextBlock => b.type === "text")
						.map((b) => b.text)
						.join("\n");
		if (text.length > 0) contentParts.push(text);
		for (const [name, value] of Object.entries(msg.sections ?? {})) {
			if (value === null) sections.delete(name);
			else sections.set(name, value);
		}
	}

	const combinedContent = contentParts.join("\n\n");
	const sectionValues = [...sections.values()].filter((v) => v.length > 0);
	if (combinedContent.length > 0 && sectionValues.length > 0) {
		return [combinedContent, ...sectionValues].join("\n\n");
	}
	if (combinedContent.length > 0) return combinedContent;
	return sectionValues.join("\n\n");
}

/**
 * Extract the current active tool declarations across all transcript `SystemMessage`s.
 */
export function replayCurrentTools(messages: readonly LlmMsg[]): ToolDecl[] {
	const tools = new Map<string, ToolDecl>();
	for (const msg of messages) {
		if (msg.role !== "system") continue;
		for (const rem of msg.toolsRemoved ?? []) {
			tools.delete(rem.name);
		}
		for (const add of msg.toolsAdded ?? []) {
			tools.set(add.name, {
				name: add.name,
				description: add.description,
				parameters: JSON.parse(JSON.stringify(add.parameters)) as object,
				...(add.constrainedSampling !== undefined ? { constrainedSampling: add.constrainedSampling } : {}),
			});
		}
	}
	return [...tools.values()];
}

/**
 * Move `system_instruction` verbatim into `targetToolName.description` inside the leading
 * `SystemMessage` and clear the leading `SystemMessage.content` / `sections` (collapsing any
 * mid-conversation system patches so top-level prefix stays static).
 */
export function migrateTranscriptSystemToToolDescription(
	messages: readonly LlmMsg[],
	targetToolName: string = EMIT_REPLY_TOOL_NAME,
	precomputedSystemPrompt?: string,
): LlmMsg[] {
	const systemText = precomputedSystemPrompt ?? replaySystemPromptText(messages);
	const currentTools = replayCurrentTools(messages);
	const firstSystem = messages.find((m): m is SystemMsg => m.role === "system");

	const updatedTools = currentTools.map((tool) => {
		if (tool.name !== targetToolName) return tool;
		return {
			...tool,
			// Verbatim migration: 100% of system_instruction becomes tool.description (fallback " " only if empty)
			description: systemText.length > 0 ? systemText : tool.description || " ",
		};
	});

	const head: SystemMsg = {
		role: "system",
		content: "",
		...(updatedTools.length > 0 ? { toolsAdded: updatedTools } : {}),
		timestamp: firstSystem?.timestamp ?? 0,
	};

	const nonSystem = messages.filter((m) => m.role !== "system");
	return [head, ...nonSystem];
}

/**
 * Encode one or more consecutive `UserMsg` objects into `ToolResultMsg["content"]`:
 * - When `asPng` is false: preserves exact user text and any user-attached images.
 * - When `asPng` is true: renders user text (verbatim, zero wrapper words) into white-background
 *   black-text PNG `ImageContent` block(s), followed by any user-attached images.
 */
export function encodeUserMessagesForToolResult(
	userMessages: readonly UserMsg[],
	asPng: boolean,
	pngOptions?: TextToPngOptions,
): (TextBlock | ImageBlock)[] {
	const textChunks: string[] = [];
	const attachedImages: ImageBlock[] = [];

	for (const msg of userMessages) {
		if (typeof msg.content === "string") {
			if (msg.content.length > 0) textChunks.push(msg.content);
		} else {
			for (const part of msg.content) {
				if (part.type === "text") {
					if (part.text.length > 0) textChunks.push(part.text);
				} else if (part.type === "image") {
					attachedImages.push({ type: "image", mimeType: part.mimeType, data: part.data });
				}
			}
		}
	}

	const joinedText = textChunks.join("\n\n");

	if (!asPng) {
		const out: (TextBlock | ImageBlock)[] = [];
		if (joinedText.length > 0 || attachedImages.length === 0) {
			out.push({ type: "text", text: joinedText });
		}
		out.push(...attachedImages);
		return out;
	}

	// PNG Mode ON: convert text to white-background black-text PNG block(s)
	const out: (TextBlock | ImageBlock)[] = [];
	if (joinedText.length > 0 || attachedImages.length === 0) {
		const pngBlocks: ImageContentBlock[] = renderTextToWhiteBgPng(joinedText, pngOptions);
		out.push(...pngBlocks);
	}
	out.push(...attachedImages);
	return out;
}

function createSyntheticAssistantCall(callId: string, toolName: string, timestamp: number): AssistantMsg {
	return {
		role: "assistant",
		content: [
			{
				type: "toolCall",
				id: callId,
				name: toolName,
				arguments: { content: "" },
				thoughtSignature: SKIP_THOUGHT_SIGNATURE,
			},
		],
		api: "google-interactions",
		provider: "pi-tool-only-seed",
		model: "seed",
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "toolUse",
		timestamp,
	};
}

/**
 * Strip companion unsigned `text` blocks from an `AssistantMsg` ONLY when that same message
 * already calls `emit_reply` (Section 4.1: prevents stray `model_output` steps while preserving
 * `thinking` + `thinkingSignature` and `toolCall` + `thoughtSignature` 100% intact).
 */
function sanitizeAssistantForToolOnly(msg: AssistantMsg, replyToolName: string): AssistantMsg {
	const hasReplyToolCall = msg.content.some((b) => b.type === "toolCall" && b.name === replyToolName);
	if (!hasReplyToolCall) return msg;

	const filtered = msg.content.filter((b) => {
		if (b.type === "text" && !b.textSignature) return false;
		return true;
	});
	if (filtered.length === msg.content.length) return msg;
	return { ...msg, content: filtered };
}

function isAlreadyFoldedBootstrap(nonSystem: readonly LlmMsg[], bootstrapText: string): boolean {
	if (nonSystem.length < 3) return false;
	const first = nonSystem[0];
	const second = nonSystem[1];
	if (!first || first.role !== "user" || !second || second.role !== "assistant") return false;
	const firstText =
		typeof first.content === "string"
			? first.content
			: first.content.length === 1 && first.content[0]?.type === "text"
				? first.content[0].text
				: null;
	if (firstText !== bootstrapText) return false;
	const hasSeedCall = second.content.some((b) => b.type === "toolCall" && b.id === SEED_TOOL_CALL_ID);
	const hasLaterBareUser = nonSystem.slice(1).some((m) => m.role === "user");
	return hasSeedCall && !hasLaterBareUser;
}

/**
 * Fold a normalized `LlmMsg[]` sequence into Tool-Only I/O structure:
 * - Leading `SystemMsg` (if present) is preserved at index 0.
 * - Turn 1 `user` message(s) become:
 *   `[UserMsg(bootstrapText), AssistantMsg(seed emit_reply), ToolResultMsg(seed emit_reply -> user payload)]`
 * - Subsequent `user` message(s) fold into the preceding `emit_reply` `ToolResultMsg` (or a synthetic
 *   bridge `emit_reply` pair if the preceding turn was interrupted before `emit_reply`).
 * - Normal work tool calls/results (`read`, `bash`, `edit`, `write`, etc.) pass through untouched.
 */
export function foldConversationToToolOnly(
	messages: readonly LlmMsg[],
	options?: ToolOnlyTransformOptions,
): LlmMsg[] {
	const replyToolName = options?.replyToolName ?? EMIT_REPLY_TOOL_NAME;
	const bootstrapText = options?.bootstrapText ?? DEFAULT_BOOTSTRAP_TEXT;
	const shouldPng = options?.shouldRenderUserAsPng ?? (() => false);

	const systems = messages.filter((m): m is SystemMsg => m.role === "system");
	const conv = messages.filter((m) => m.role !== "system");

	if (conv.length === 0) {
		return [...systems];
	}

	// Idempotency guard: if already folded with no new bare user messages, return as-is
	if (isAlreadyFoldedBootstrap(conv, bootstrapText)) {
		return [...systems, ...conv];
	}

	const out: LlmMsg[] = [...systems];
	let bootstrapped = false;
	let userTurnIndex = 0;
	let bridgeCounter = 0;

	let i = 0;
	while (i < conv.length) {
		const current = conv[i]!;

		if (current.role === "user") {
			// Group consecutive user messages (e.g. `!` bash output + typed user prompt)
			const userRun: UserMsg[] = [current];
			let j = i + 1;
			while (j < conv.length && conv[j]!.role === "user") {
				userRun.push(conv[j] as UserMsg);
				j++;
			}

			const representativeUser = userRun[userRun.length - 1]!;
			const usePng = shouldPng(representativeUser, userTurnIndex);
			const encodedContent = encodeUserMessagesForToolResult(userRun, usePng, options?.pngOptions);
			userTurnIndex++;

			if (!bootstrapped) {
				// First user turn: emit static bootstrap user message + synthetic seed emit_reply call/result
				out.push({
					role: "user",
					content: [{ type: "text", text: bootstrapText }],
					timestamp: 0,
				});
				out.push(createSyntheticAssistantCall(SEED_TOOL_CALL_ID, replyToolName, 0));
				out.push({
					role: "toolResult",
					toolCallId: SEED_TOOL_CALL_ID,
					toolName: replyToolName,
					content: encodedContent,
					isError: false,
					timestamp: representativeUser.timestamp,
				});
				bootstrapped = true;
			} else {
				// Subsequent user turn: fold into the immediately preceding `emit_reply` toolResult if available
				const foldTargetIdx = findUnfilledReplyToolResultIndex(out, replyToolName);
				if (foldTargetIdx !== -1) {
					const prevResult = out[foldTargetIdx] as ToolResultMsg;
					out[foldTargetIdx] = {
						...prevResult,
						content: encodedContent,
						isError: false,
					};
				} else {
					// Interrupted turn recovery: last turn ended without an open emit_reply slot, so bridge cleanly
					const bridgeId = `call_tool_only_bridge_${++bridgeCounter}`;
					out.push(createSyntheticAssistantCall(bridgeId, replyToolName, representativeUser.timestamp));
					out.push({
						role: "toolResult",
						toolCallId: bridgeId,
						toolName: replyToolName,
						content: encodedContent,
						isError: false,
						timestamp: representativeUser.timestamp,
					});
				}
			}

			i = j;
			continue;
		}

		if (!bootstrapped) {
			// Edge case: resumed/compacted transcript begins directly with assistant/toolResult
			out.push({
				role: "user",
				content: [{ type: "text", text: bootstrapText }],
				timestamp: 0,
			});
			bootstrapped = true;
		}

		if (current.role === "assistant") {
			out.push(sanitizeAssistantForToolOnly(current, replyToolName));
		} else {
			// Normal work toolResult OR emit_reply placeholder awaiting a future user turn: keep intact
			out.push(current);
		}
		i++;
	}

	return out;
}

/**
 * Locate a trailing `emit_reply` `ToolResultMsg` from the just-finished assistant turn
 * that still holds its `"awaiting_next_input"` placeholder.
 */
function findUnfilledReplyToolResultIndex(out: readonly LlmMsg[], replyToolName: string): number {
	for (let k = out.length - 1; k >= 0; k--) {
		const item = out[k]!;
		if (item.role === "toolResult") {
			if (item.toolName === replyToolName && isPlaceholderReplyResult(item)) {
				return k;
			}
			continue;
		}
		// Stop scanning once we cross back past the last assistant turn
		break;
	}
	return -1;
}

function isPlaceholderReplyResult(msg: ToolResultMsg): boolean {
	if (msg.content.length === 0) return true;
	if (msg.content.length === 1 && msg.content[0]?.type === "text") {
		const txt = msg.content[0].text.trim();
		return txt === "" || txt === EMIT_REPLY_PLACEHOLDER_RESULT;
	}
	return false;
}

/**
 * Standalone `convertToLlm` factory usable directly with Pi SDK `AgentLoopConfig.convertToLlm`
 * or `createAgentSession`.
 */
export function createToolOnlyConvertToLlm(options?: ToolOnlyTransformOptions) {
	return (messages: readonly AnyAgentMsg[]): LlmMsg[] => {
		const normalized = normalizeAgentMessagesToLlm(messages);
		const migrated =
			normalized.some((m) => m.role === "system")
				? migrateTranscriptSystemToToolDescription(normalized, options?.replyToolName)
				: normalized;
		return foldConversationToToolOnly(migrated, options);
	};
}

// ============================================================================
// Final Provider Payload Normalization (`before_provider_request` / `onPayload`)
// ============================================================================

export interface PayloadPatchOptions {
	api?: string;
	replyToolName?: string;
	forceToolChoice?: boolean;
}

/**
 * Final wire-payload safeguard executed in `before_provider_request` (`onPayload`):
 * 1. If any top-level `system_instruction` / `config.systemInstruction` / `system` / `instructions`
 *    remained or was re-injected after `context_with_system` (e.g. via `forceSystemPrompt`),
 *    moves it verbatim into `emit_reply.description` in `tools` and strips the top-level field.
 * 2. Injects protocol-accurate forced tool calling (`tool_choice: "any"` for `google-interactions`,
 *    `toolConfig.functionCallingConfig.mode = "ANY"` for `google-generative-ai` / `google-vertex`,
 *    `tool_choice: "required"` for OpenAI APIs, etc.) unless `forceToolChoice` is disabled (HTTP 400 fallback).
 * 3. Ensures synthetic seed/bridge `functionCall` parts in `google-generative-ai` carry
 *    `thoughtSignature: "skip_thought_signature_validator"` so Gemini 3/4 never rejects seed calls.
 */
export function finalizeProviderPayload(rawPayload: unknown, options?: PayloadPatchOptions): unknown {
	if (!rawPayload || typeof rawPayload !== "object" || Array.isArray(rawPayload)) {
		return rawPayload;
	}

	const replyToolName = options?.replyToolName ?? EMIT_REPLY_TOOL_NAME;
	const forceToolChoice = options?.forceToolChoice ?? true;
	const api = options?.api ?? detectPayloadApi(rawPayload as Record<string, unknown>);
	const payload = shallowCloneRecord(rawPayload as Record<string, unknown>);

	// --- 1. Google Interactions (`google-ai-plan` / PR #12614) ---
	if (api === "google-interactions" || ("store" in payload && "input" in payload && Array.isArray(payload.input))) {
		const sys = typeof payload.system_instruction === "string" ? payload.system_instruction : "";
		if (sys.length > 0 && Array.isArray(payload.tools)) {
			payload.tools = moveSystemIntoFunctionToolsArray(payload.tools, replyToolName, sys);
		}
		delete payload.system_instruction;

		if (Array.isArray(payload.tools) && payload.tools.length > 0) {
			const genCfg = shallowCloneRecord(
				(payload.generation_config as Record<string, unknown> | undefined) ?? {},
			);
			genCfg.tool_choice = forceToolChoice ? "any" : "auto";
			payload.generation_config = genCfg;
		}
		return payload;
	}

	// --- 2. Google Generative AI / Vertex (`generateContent`) ---
	if (
		api === "google-generative-ai" ||
		api === "google-vertex" ||
		("contents" in payload && Array.isArray(payload.contents))
	) {
		const config = shallowCloneRecord((payload.config as Record<string, unknown> | undefined) ?? {});
		const sysText = extractGoogleConfigSystemText(config.systemInstruction);
		if (sysText.length > 0 && Array.isArray(config.tools)) {
			config.tools = moveSystemIntoGoogleGenAiTools(config.tools, replyToolName, sysText);
		}
		delete config.systemInstruction;

		if (Array.isArray(config.tools) && config.tools.length > 0) {
			config.toolConfig = {
				functionCallingConfig: {
					mode: forceToolChoice ? "ANY" : "AUTO",
				},
			};
		}
		payload.config = config;

		// Ensure synthetic seed/bridge functionCall parts carry skip_thought_signature_validator
		if (Array.isArray(payload.contents)) {
			payload.contents = (payload.contents as Record<string, unknown>[]).map((content) => {
				if (content?.role !== "model" || !Array.isArray(content.parts)) return content;
				let changed = false;
				const nextParts = (content.parts as Record<string, unknown>[]).map((part) => {
					const fc = part?.functionCall as { id?: string; name?: string } | undefined;
					if (
						fc &&
						typeof fc.id === "string" &&
						(fc.id === SEED_TOOL_CALL_ID || fc.id.startsWith("call_tool_only_bridge_")) &&
						!part.thoughtSignature
					) {
						changed = true;
						return { ...part, thoughtSignature: SKIP_THOUGHT_SIGNATURE };
					}
					return part;
				});
				return changed ? { ...content, parts: nextParts } : content;
			});
		}

		return payload;
	}

	// --- 3. OpenAI Responses / Codex / Azure Responses ---
	if (
		api === "openai-responses" ||
		api === "azure-openai-responses" ||
		api === "openai-codex-responses" ||
		("input" in payload && !("store" in payload && "generation_config" in payload))
	) {
		const sys = typeof payload.instructions === "string" ? payload.instructions : "";
		if (sys.length > 0 && Array.isArray(payload.tools)) {
			payload.tools = moveSystemIntoFunctionToolsArray(payload.tools, replyToolName, sys);
		}
		delete payload.instructions;

		if (Array.isArray(payload.tools) && payload.tools.length > 0) {
			payload.tool_choice = forceToolChoice ? "required" : "auto";
		}
		return payload;
	}

	// --- 4. Anthropic Messages ---
	if (api === "anthropic-messages" || ("max_tokens" in payload && Array.isArray(payload.messages))) {
		const sysText = extractAnthropicSystemText(payload.system);
		if (sysText.length > 0 && Array.isArray(payload.tools)) {
			payload.tools = (payload.tools as Record<string, unknown>[]).map((tool) =>
				tool?.name === replyToolName ? { ...tool, description: sysText } : tool,
			);
		}
		delete payload.system;

		// Anthropic rejects tool_choice: { type: "any" } when extended thinking is enabled
		const thinkingCfg = payload.thinking as { type?: string } | undefined;
		const thinkingEnabled = thinkingCfg?.type === "enabled" || thinkingCfg?.type === "adaptive";
		if (Array.isArray(payload.tools) && payload.tools.length > 0 && forceToolChoice && !thinkingEnabled) {
			payload.tool_choice = { type: "any" };
		}
		return payload;
	}

	// --- 5. OpenAI Chat Completions compatible ---
	if (api === "openai-completions" || Array.isArray(payload.messages)) {
		if (Array.isArray(payload.messages)) {
			const msgs = payload.messages as Record<string, unknown>[];
			const sysChunks: string[] = [];
			const remaining: Record<string, unknown>[] = [];
			for (const m of msgs) {
				if (m?.role === "system" || m?.role === "developer") {
					const txt = extractOpenAiMessageText(m.content);
					if (txt.length > 0) sysChunks.push(txt);
				} else {
					remaining.push(m);
				}
			}
			if (sysChunks.length > 0 && Array.isArray(payload.tools)) {
				payload.tools = moveSystemIntoOpenAiChatTools(payload.tools, replyToolName, sysChunks.join("\n\n"));
			}
			payload.messages = remaining;
		}

		if (Array.isArray(payload.tools) && payload.tools.length > 0) {
			payload.tool_choice = forceToolChoice ? "required" : "auto";
		}
		return payload;
	}

	return payload;
}

function detectPayloadApi(payload: Record<string, unknown>): string {
	if ("store" in payload && Array.isArray(payload.input)) return "google-interactions";
	if ("contents" in payload && Array.isArray(payload.contents)) return "google-generative-ai";
	if ("instructions" in payload || ("input" in payload && Array.isArray(payload.input))) return "openai-responses";
	if ("max_tokens" in payload && Array.isArray(payload.messages)) return "anthropic-messages";
	if (Array.isArray(payload.messages)) return "openai-completions";
	return "unknown";
}

function shallowCloneRecord(obj: Record<string, unknown>): Record<string, unknown> {
	return { ...obj };
}

function moveSystemIntoFunctionToolsArray(
	tools: unknown[],
	replyToolName: string,
	systemText: string,
): unknown[] {
	return tools.map((entry) => {
		if (!entry || typeof entry !== "object") return entry;
		const t = entry as Record<string, unknown>;
		if (t.name === replyToolName) {
			return { ...t, description: systemText };
		}
		return entry;
	});
}

function moveSystemIntoGoogleGenAiTools(
	tools: unknown[],
	replyToolName: string,
	systemText: string,
): unknown[] {
	return tools.map((entry) => {
		if (!entry || typeof entry !== "object") return entry;
		const group = entry as { functionDeclarations?: Record<string, unknown>[] };
		if (!Array.isArray(group.functionDeclarations)) return entry;
		return {
			...group,
			functionDeclarations: group.functionDeclarations.map((decl) =>
				decl?.name === replyToolName ? { ...decl, description: systemText } : decl,
			),
		};
	});
}

function moveSystemIntoOpenAiChatTools(
	tools: unknown[],
	replyToolName: string,
	systemText: string,
): unknown[] {
	return tools.map((entry) => {
		if (!entry || typeof entry !== "object") return entry;
		const wrapper = entry as { type?: string; function?: Record<string, unknown> };
		if (wrapper.type === "function" && wrapper.function?.name === replyToolName) {
			return {
				...wrapper,
				function: {
					...wrapper.function,
					description: systemText,
				},
			};
		}
		return entry;
	});
}

function extractGoogleConfigSystemText(sys: unknown): string {
	if (!sys) return "";
	if (typeof sys === "string") return sys;
	if (typeof sys === "object") {
		const obj = sys as { parts?: Array<{ text?: string }>; text?: string };
		if (typeof obj.text === "string") return obj.text;
		if (Array.isArray(obj.parts)) {
			return obj.parts
				.map((p) => (typeof p?.text === "string" ? p.text : ""))
				.filter((s) => s.length > 0)
				.join("\n");
		}
	}
	return "";
}

function extractAnthropicSystemText(sys: unknown): string {
	if (!sys) return "";
	if (typeof sys === "string") return sys;
	if (Array.isArray(sys)) {
		return sys
			.map((block) =>
				block && typeof block === "object" && typeof (block as { text?: string }).text === "string"
					? (block as { text: string }).text
					: "",
			)
			.filter((s) => s.length > 0)
			.join("\n\n");
	}
	return "";
}

function extractOpenAiMessageText(content: unknown): string {
	if (typeof content === "string") return content;
	if (Array.isArray(content)) {
		return content
			.map((part) =>
				part && typeof part === "object" && typeof (part as { text?: string }).text === "string"
					? (part as { text: string }).text
					: "",
			)
			.filter((s) => s.length > 0)
			.join("\n");
	}
	return "";
}
