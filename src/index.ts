/**
 * Pi Extension: `@earendil-works/pi` Tool-Only I/O + System-in-Tool-Description + PNG Input Toggle
 *
 * Features:
 * 1. Tool-Only I/O loop with terminating `emit_reply({ content })` (`terminate: true`) + full
 *    compatibility with built-in tools (`read`, `bash`, `powershell`, `edit`, `write`, `grep`, `find`, `ls`, MCP).
 * 2. Moves 100% of `system_instruction` verbatim into `emit_reply`'s `tool.description` and removes
 *    top-level `system_instruction` — modifying ONLY prompt structure, ZERO prompt content.
 * 3. Clickable TUI toggle button (`MouseRegion` widget above editor) + `Alt+P` shortcut + `/png` command
 *    that converts outbound user input into crisp white-background, black-text PNG `ImageContent` inside
 *    `emit_reply`'s `function_result` (`ToolResultMessage.content`), while keeping `SessionManager` JSONL clean
 *    and locking historical per-turn representations so Gemini 4's implicit prefix cache stays intact.
 * 4. Borderless streaming typewriter TUI rendering for `emit_reply` + HTTP 400 `toolChoice: "any"` -> `"auto"` fallback.
 */

import { createHash } from "node:crypto";
import {
	defineTool,
	type ExtensionAPI,
	type ExtensionContext,
	getMarkdownTheme,
} from "@earendil-works/pi-coding-agent";
import {
	type Component,
	Container,
	Markdown,
	MouseRegion,
	Text,
	type TUI,
	truncateToWidth,
} from "@earendil-works/pi-tui";
import { Type } from "typebox";
import { StreamingJsonContentParser } from "./streaming-json.ts";
import { renderTextToWhiteBgPng } from "./text-to-png.ts";
import {
	type AnyAgentMsg,
	createToolOnlyConvertToLlm,
	DEFAULT_BOOTSTRAP_TEXT,
	EMIT_REPLY_PLACEHOLDER_RESULT,
	EMIT_REPLY_TOOL_NAME,
	finalizeProviderPayload,
	foldConversationToToolOnly,
	migrateTranscriptSystemToToolDescription,
	normalizeAgentMessagesToLlm,
	type UserMsg,
} from "./transform.ts";

export {
	createToolOnlyConvertToLlm,
	EMIT_REPLY_PLACEHOLDER_RESULT,
	EMIT_REPLY_TOOL_NAME,
	finalizeProviderPayload,
	foldConversationToToolOnly,
	migrateTranscriptSystemToToolDescription,
	normalizeAgentMessagesToLlm,
	renderTextToWhiteBgPng,
	StreamingJsonContentParser,
};

const STATE_ENTRY_TYPE = "tool-only-io:state";
const TURN_MODE_ENTRY_TYPE = "tool-only-io:turn-mode";
const WIDGET_KEY = "tool-only-io-png-btn";
const STATUS_KEY = "tool-only-io";

interface EmitReplyDetails {
	content: string;
}

interface PersistedToggleState {
	pngInputEnabled: boolean;
}

interface PersistedTurnMode {
	turnKey: string;
	asPng: boolean;
}

const emitReplySchema = Type.Object({
	content: Type.String(),
});

function buildTurnModeKey(userTurnIndex: number, text: string): string {
	const hash = createHash("sha1").update(text).digest("hex").slice(0, 12);
	return `${userTurnIndex}:${hash}`;
}

function extractPlainTextFromUserMsg(msg: UserMsg): string {
	if (typeof msg.content === "string") return msg.content;
	return msg.content
		.filter((c): c is { type: "text"; text: string } => c.type === "text")
		.map((c) => c.text)
		.join("\n\n");
}

export default function toolOnlyIoExtension(pi: ExtensionAPI): void {
	let pngInputEnabled = false;
	let activeWidgetTui: TUI | null = null;
	let activeWidgetComponent: Component | null = null;

	// Per-user-message PNG mode lock so toggling PNG mid-session NEVER alters earlier turns' cached prefix
	const turnModeByFingerprint = new Map<string, boolean>();
	const pendingQueueModes: boolean[] = [];

	// Models that returned HTTP 400 on forced `toolChoice: "any"` fall back to `"auto"`
	const autoFallbackModels = new Set<string>();
	let lastRequestUsedForceToolChoice = false;
	let lastRequestModelKey: string | null = null;

	// Per-message streaming JSON parser isolated by `contentIndex` (never collides with `thinking` blocks)
	const streamParsersByIndex = new Map<number, StreamingJsonContentParser>();
	const liveContentByToolCallId = new Map<string, string>();

	// CLI flags
	pi.registerFlag("png-input", {
		description: "Render user text inputs into white-bg black-text PNG inside function_result",
		type: "boolean",
		default: false,
	});
	pi.registerFlag("tool-only-bootstrap", {
		description: "Static first-turn bootstrap user text for Tool-Only I/O",
		type: "string",
		default: DEFAULT_BOOTSTRAP_TEXT,
	});

	// -------------------------------------------------------------------------
	// 1. Register terminating output tool `emit_reply` (zero system prompt injection)
	// -------------------------------------------------------------------------
	// Note: `promptSnippet` and `promptGuidelines` are intentionally OMITTED so Pi's
	// system prompt content is 100% untouched.
	const emitReplyTool = defineTool({
		name: EMIT_REPLY_TOOL_NAME,
		label: "Reply",
		description: " ",
		parameters: emitReplySchema,
		renderShell: "self",

		async execute(_toolCallId, params) {
			return {
				content: [{ type: "text", text: EMIT_REPLY_PLACEHOLDER_RESULT }],
				details: { content: params.content ?? "" } satisfies EmitReplyDetails,
				terminate: true,
			};
		},

		renderCall(args, theme, context) {
			// Prefer exact incrementally unescaped stream buffer while streaming, then finalized `args.content`
			const streamed = liveContentByToolCallId.get(context.toolCallId);
			const text =
				typeof args?.content === "string" && (context.argsComplete || !streamed || args.content.length >= streamed.length)
					? args.content
					: (streamed ?? "");

			if (!text) {
				const cursor = context.argsComplete ? "" : theme.fg("accent", "▍");
				return new Text(cursor, context.outputPad, 0);
			}

			try {
				const mdTheme = getMarkdownTheme();
				const displayText = context.argsComplete ? text : `${text}▍`;
				return new Markdown(displayText, context.outputPad, 0, mdTheme);
			} catch {
				const displayText = context.argsComplete ? text : `${text}${theme.fg("accent", "▍")}`;
				return new Text(displayText, context.outputPad, 0);
			}
		},

		renderResult(_result, { expanded }, theme, context) {
			if (!expanded) {
				return new Container();
			}
			const modeTag = pngInputEnabled ? "PNG mode: ON" : "PNG mode: OFF";
			return new Text(
				theme.fg("dim", `[${EMIT_REPLY_TOOL_NAME} • ${EMIT_REPLY_PLACEHOLDER_RESULT} • ${modeTag}]`),
				context.outputPad,
				0,
			);
		},
	});

	pi.registerTool(emitReplyTool);

	// -------------------------------------------------------------------------
	// 2. Streaming incremental JSON string parser isolated from `thinking` blocks
	// -------------------------------------------------------------------------
	pi.on("message_start", (event) => {
		if (event.message.role === "assistant") {
			streamParsersByIndex.clear();
		}
	});

	pi.on("message_update", (event) => {
		const ev = event.assistantMessageEvent;
		if (ev.type === "toolcall_start") {
			const block = ev.partial.content[ev.contentIndex];
			if (block?.type === "toolCall" && block.name === EMIT_REPLY_TOOL_NAME) {
				const parser = new StreamingJsonContentParser();
				streamParsersByIndex.set(ev.contentIndex, parser);
				liveContentByToolCallId.set(block.id, "");
			}
		} else if (ev.type === "toolcall_delta") {
			const parser = streamParsersByIndex.get(ev.contentIndex);
			const block = ev.partial.content[ev.contentIndex];
			if (parser && block?.type === "toolCall" && block.name === EMIT_REPLY_TOOL_NAME) {
				parser.push(ev.delta);
				liveContentByToolCallId.set(block.id, parser.content);
			}
		} else if (ev.type === "toolcall_end") {
			streamParsersByIndex.delete(ev.contentIndex);
			if (ev.toolCall.name === EMIT_REPLY_TOOL_NAME) {
				const finalContent = typeof ev.toolCall.arguments?.content === "string" ? ev.toolCall.arguments.content : "";
				liveContentByToolCallId.set(ev.toolCall.id, finalContent);
			}
		}
	});

	pi.on("message_end", (event) => {
		if (event.message.role === "assistant") {
			streamParsersByIndex.clear();
		}
	});

	// -------------------------------------------------------------------------
	// 3. UI Button (`MouseRegion`), Shortcut (`Alt+P`), and Command (`/png`)
	// -------------------------------------------------------------------------
	function refreshUi(ctx: ExtensionContext): void {
		if (!ctx.hasUI) return;

		const statusBadge = pngInputEnabled
			? ctx.ui.theme.fg("success", "🖼 PNG输入:开")
			: ctx.ui.theme.fg("muted", "📝 PNG输入:关");
		ctx.ui.setStatus(STATUS_KEY, statusBadge);

		if (ctx.mode === "tui") {
			activeWidgetComponent?.invalidate();
			activeWidgetTui?.requestRender();
		}
	}

	function setPngInputMode(next: boolean, ctx: ExtensionContext, notifyUser = true): void {
		pngInputEnabled = next;
		pi.appendEntry(STATE_ENTRY_TYPE, { pngInputEnabled } satisfies PersistedToggleState);
		refreshUi(ctx);
		if (notifyUser && ctx.hasUI) {
			ctx.ui.notify(
				pngInputEnabled
					? "已开启：后续输入将在 convertToLlm 中转为白底黑字 PNG 塞入 function_result"
					: "已关闭：后续输入将以纯文本塞入 function_result",
				"info",
			);
		}
	}

	function mountToggleButtonWidget(ctx: ExtensionContext): void {
		if (!ctx.hasUI) return;
		if (ctx.mode !== "tui") {
			refreshUi(ctx);
			return;
		}

		ctx.ui.setWidget(
			WIDGET_KEY,
			(tui, theme) => {
				activeWidgetTui = tui;

				const innerButton: Component = {
					render(width: number): string[] {
						const pill = pngInputEnabled
							? theme.style(" [● 🖼 输入转白底黑字PNG: 开启] ", {
									fg: "success",
									bg: "toolSuccessBg",
									bold: true,
								})
							: theme.style(" [○ 📝 输入转白底黑字PNG: 关闭] ", {
									fg: "muted",
									bg: "customMessageBg",
								});
						const hint = theme.fg("dim", " 鼠标点击按钮切换 | 快捷键 Alt+P | 命令 /png");
						return [truncateToWidth(`${pill}${hint}`, width)];
					},
					invalidate() {},
				};

				const clickableRegion = new MouseRegion(innerButton, (mouseEvent) => {
					const isLeftTrigger =
						mouseEvent.button === "left" &&
						(mouseEvent.type === "press" || mouseEvent.type === "click");
					if (!isLeftTrigger) return undefined;

					setPngInputMode(!pngInputEnabled, ctx, true);
					return { handled: true };
				});

				const disposable = Object.assign(clickableRegion, {
					dispose() {
						if (activeWidgetTui === tui) activeWidgetTui = null;
						if (activeWidgetComponent === disposable) activeWidgetComponent = null;
					},
				});

				activeWidgetComponent = disposable;
				return disposable;
			},
			{ placement: "aboveEditor" },
		);

		refreshUi(ctx);
	}

	function restoreSessionState(ctx: ExtensionContext): void {
		turnModeByFingerprint.clear();
		pendingQueueModes.length = 0;

		const cliDefault = Boolean(pi.getFlag("png-input"));
		pngInputEnabled = cliDefault;

		for (const entry of ctx.sessionManager.getBranch()) {
			if (entry.type !== "custom") continue;
			if (entry.customType === STATE_ENTRY_TYPE) {
				const data = entry.data as PersistedToggleState | undefined;
				if (typeof data?.pngInputEnabled === "boolean") {
					pngInputEnabled = data.pngInputEnabled;
				}
			} else if (entry.customType === TURN_MODE_ENTRY_TYPE) {
				const data = entry.data as PersistedTurnMode | undefined;
				if (typeof data?.turnKey === "string" && typeof data?.asPng === "boolean") {
					turnModeByFingerprint.set(data.turnKey, data.asPng);
				}
			}
		}

		// Ensure `emit_reply` is active alongside all current work tools (`read`, `bash`, `edit`, `write`, etc.)
		const activeTools = pi.getActiveTools();
		if (!activeTools.includes(EMIT_REPLY_TOOL_NAME)) {
			pi.setActiveTools([...activeTools, EMIT_REPLY_TOOL_NAME]);
		}

		mountToggleButtonWidget(ctx);
	}

	pi.on("session_start", async (_event, ctx) => {
		restoreSessionState(ctx);
	});

	pi.on("session_tree", async (_event, ctx) => {
		restoreSessionState(ctx);
	});

	pi.on("session_shutdown", async () => {
		activeWidgetTui = null;
		activeWidgetComponent = null;
		streamParsersByIndex.clear();
	});

	pi.registerShortcut("alt+p", {
		description: "Toggle white-bg black-text PNG user input inside function_result",
		handler: async (ctx) => {
			setPngInputMode(!pngInputEnabled, ctx, true);
		},
	});

	pi.registerCommand("png", {
		description: "Toggle or set white-bg black-text PNG input mode (/png [on|off|status])",
		getArgumentCompletions: (prefix) => {
			const opts = [
				{ value: "on", label: "on", description: "Enable white-bg black-text PNG input in function_result" },
				{ value: "off", label: "off", description: "Disable PNG input (use plain text in function_result)" },
				{ value: "status", label: "status", description: "Show current PNG input mode" },
			].filter((i) => i.value.startsWith(prefix.trim().toLowerCase()));
			return opts.length > 0 ? opts : null;
		},
		handler: async (args, ctx) => {
			const sub = args.trim().toLowerCase();
			if (sub === "status") {
				ctx.ui.notify(
					`当前 PNG 输入模式：${pngInputEnabled ? "开启（白底黑字 PNG -> function_result）" : "关闭（纯文本 -> function_result）"}`,
					"info",
				);
				return;
			}
			if (sub === "on" || sub === "true" || sub === "1") {
				setPngInputMode(true, ctx, true);
				return;
			}
			if (sub === "off" || sub === "false" || sub === "0") {
				setPngInputMode(false, ctx, true);
				return;
			}
			setPngInputMode(!pngInputEnabled, ctx, true);
		},
	});

	// Queue PNG toggle decisions for newly submitted user inputs; locked by `(userTurnIndex, hash)` on outbound pass
	pi.on("input", async () => {
		pendingQueueModes.push(pngInputEnabled);
		return { action: "continue" };
	});

	// -------------------------------------------------------------------------
	// 4. Outbound `convertToLlm` Boundary (`context_with_system`)
	// -------------------------------------------------------------------------
	pi.on("context_with_system", async (event) => {
		const bootstrapRaw = pi.getFlag("tool-only-bootstrap");
		const bootstrapText =
			typeof bootstrapRaw === "string" && bootstrapRaw.length > 0 ? bootstrapRaw : DEFAULT_BOOTSTRAP_TEXT;

		const normalized = normalizeAgentMessagesToLlm(event.messages as unknown as AnyAgentMsg[]);

		// Change 1: Move 100% of system_instruction into `emit_reply.description`, clear top-level system prompt
		const withMigratedPrompt = migrateTranscriptSystemToToolDescription(normalized, EMIT_REPLY_TOOL_NAME);

		// Change 2 + Base Spec: Fold user inputs into `emit_reply` toolResult (and convert to white-bg PNG when active)
		const folded = foldConversationToToolOnly(withMigratedPrompt, {
			replyToolName: EMIT_REPLY_TOOL_NAME,
			bootstrapText,
			shouldRenderUserAsPng: (userMsg, userTurnIndex) => {
				const plain = extractPlainTextFromUserMsg(userMsg);
				const turnKey = buildTurnModeKey(userTurnIndex, plain);
				const recorded = turnModeByFingerprint.get(turnKey);
				if (recorded !== undefined) return recorded;

				const fallbackMode = pendingQueueModes.length > 0 ? pendingQueueModes.shift()! : pngInputEnabled;
				turnModeByFingerprint.set(turnKey, fallbackMode);
				pi.appendEntry(TURN_MODE_ENTRY_TYPE, {
					turnKey,
					asPng: fallbackMode,
				} satisfies PersistedTurnMode);
				return fallbackMode;
			},
		});

		return { messages: folded as unknown as typeof event.messages };
	});

	// -------------------------------------------------------------------------
	// 5. Final Provider Payload Enforcement & HTTP 400 Auto-Fallback
	// -------------------------------------------------------------------------
	pi.on("before_provider_request", (event, ctx) => {
		const modelKey = ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "unknown";
		const forceToolChoice = !autoFallbackModels.has(modelKey);
		lastRequestModelKey = modelKey;
		lastRequestUsedForceToolChoice = forceToolChoice;

		return finalizeProviderPayload(event.payload, {
			api: ctx.model?.api,
			replyToolName: EMIT_REPLY_TOOL_NAME,
			forceToolChoice,
		});
	});

	pi.on("after_provider_response", (event, ctx) => {
		if (event.status === 400 && lastRequestUsedForceToolChoice && lastRequestModelKey) {
			autoFallbackModels.add(lastRequestModelKey);
			if (ctx.hasUI) {
				ctx.ui.notify(
					`模型 ${lastRequestModelKey} 对强制 toolChoice 返回 HTTP 400，已自动回退为 toolChoice: "auto"`,
					"warning",
				);
			}
		}
	});
}
