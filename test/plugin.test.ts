import assert from "node:assert/strict";
import { createRequire } from "node:module";
import test from "node:test";
import { StreamingJsonContentParser } from "../src/streaming-json.ts";
import { renderTextToWhiteBgPng } from "../src/text-to-png.ts";
import {
	createToolOnlyConvertToLlm,
	EMIT_REPLY_PLACEHOLDER_RESULT,
	EMIT_REPLY_TOOL_NAME,
	finalizeProviderPayload,
	foldConversationToToolOnly,
	type LlmMsg,
	migrateTranscriptSystemToToolDescription,
	SEED_TOOL_CALL_ID,
	type SystemMsg,
	type ToolResultMsg,
} from "../src/transform.ts";

const ZERO_USAGE = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

test("1. system_instruction is moved 100% verbatim into emit_reply.description with zero content changes", () => {
	const originalSystemContent = "You are a helpful coding assistant.\nRespect all repository conventions.";
	const agentsMdSection = "<context>\n# AGENTS.md\nAlways run unit tests.\n</context>";
	const expectedFullPrompt = `${originalSystemContent}\n\n${agentsMdSection}`;

	const transcript: LlmMsg[] = [
		{
			role: "system",
			content: originalSystemContent,
			sections: { context: agentsMdSection },
			toolsAdded: [
				{
					name: "read",
					description: "Read file contents",
					parameters: { type: "object", properties: { path: { type: "string" } } },
				},
				{
					name: EMIT_REPLY_TOOL_NAME,
					description: " ",
					parameters: { type: "object", properties: { content: { type: "string" } }, required: ["content"] },
				},
			],
			timestamp: 100,
		},
		{
			role: "user",
			content: [{ type: "text", text: "你好，检查一下代码" }],
			timestamp: 200,
		},
	];

	const migrated = migrateTranscriptSystemToToolDescription(transcript);
	const head = migrated[0] as SystemMsg;

	assert.equal(head.role, "system");
	assert.equal(head.content, "", "Top-level system prompt content must be emptied");
	assert.equal(head.sections, undefined, "Top-level system sections must be cleared after replay");

	const readTool = head.toolsAdded?.find((t) => t.name === "read");
	const replyTool = head.toolsAdded?.find((t) => t.name === EMIT_REPLY_TOOL_NAME);

	assert.equal(readTool?.description, "Read file contents", "Built-in tool descriptions must remain untouched");
	assert.equal(
		replyTool?.description,
		expectedFullPrompt,
		"emit_reply.description must equal the exact system_instruction byte-for-byte",
	);

	// Also verify provider payload level (`google-interactions` PR #12614 wire shape)
	const googleInteractionsPayload = finalizeProviderPayload(
		{
			model: "gemini-4-carbon",
			store: false,
			stream: true,
			system_instruction: expectedFullPrompt,
			tools: [
				{ type: "function", name: "read", description: "Read file contents", parameters: {} },
				{ type: "function", name: EMIT_REPLY_TOOL_NAME, description: " ", parameters: {} },
			],
			input: [{ type: "user_input", content: [{ type: "text", text: "." }] }],
		},
		{ api: "google-interactions", forceToolChoice: true },
	) as Record<string, unknown>;

	assert.equal("system_instruction" in googleInteractionsPayload, false);
	const wireTools = googleInteractionsPayload.tools as Array<{ name: string; description: string }>;
	assert.equal(wireTools.find((t) => t.name === EMIT_REPLY_TOOL_NAME)?.description, expectedFullPrompt);
	assert.deepEqual(googleInteractionsPayload.generation_config, { tool_choice: "any" });
});

test("2. Multi-turn folding preserves work tools, thinking signatures, and prefix bytes", () => {
	const baseHistory: LlmMsg[] = [
		{
			role: "user",
			content: [{ type: "text", text: "第一轮提问：查看 package.json" }],
			timestamp: 1000,
		},
		{
			role: "assistant",
			content: [
				{
					type: "thinking",
					thinking: "Need to read package.json first",
					thinkingSignature: "c2lnbmF0dXJlX3R1cm5fMV9yZWFk",
				},
				{
					type: "toolCall",
					id: "call_read_1",
					name: "read",
					arguments: { path: "package.json" },
				},
			],
			api: "google-interactions",
			provider: "google-ai-plan",
			model: "gemini-4-carbon",
			usage: ZERO_USAGE,
			stopReason: "toolUse",
			timestamp: 1001,
		},
		{
			role: "toolResult",
			toolCallId: "call_read_1",
			toolName: "read",
			content: [{ type: "text", text: '{"name":"demo"}' }],
			isError: false,
			timestamp: 1002,
		},
		{
			role: "assistant",
			content: [
				{
					type: "thinking",
					thinking: "Ready to answer user via emit_reply",
					thinkingSignature: "c2lnbmF0dXJlX3R1cm5fMV9yZXBseQ==",
				},
				// Companion unsigned text block should be stripped when emit_reply is present (Section 4.1)
				{
					type: "text",
					text: "Companion UI mirror text",
				},
				{
					type: "toolCall",
					id: "call_reply_1",
					name: EMIT_REPLY_TOOL_NAME,
					arguments: { content: "项目的名称是 demo。" },
				},
			],
			api: "google-interactions",
			provider: "google-ai-plan",
			model: "gemini-4-carbon",
			usage: ZERO_USAGE,
			stopReason: "toolUse",
			timestamp: 1003,
		},
		{
			role: "toolResult",
			toolCallId: "call_reply_1",
			toolName: EMIT_REPLY_TOOL_NAME,
			content: [{ type: "text", text: EMIT_REPLY_PLACEHOLDER_RESULT }],
			isError: false,
			timestamp: 1004,
		},
	];

	// Turn 2 user follow-up arrives in SessionManager
	const turn2History: LlmMsg[] = [
		...baseHistory,
		{
			role: "user",
			content: [{ type: "text", text: "第二轮追问：帮我跑一下测试" }],
			timestamp: 2000,
		},
	];

	const foldedTurn1Only = foldConversationToToolOnly(baseHistory.slice(0, 3));
	const foldedTurn2 = foldConversationToToolOnly(turn2History);

	// 1. Only the single leading static "." bootstrap user message exists; zero bare user messages afterwards
	const userMessages = foldedTurn2.filter((m) => m.role === "user");
	assert.equal(userMessages.length, 1);
	assert.deepEqual(userMessages[0]?.content, [{ type: "text", text: "." }]);

	// 2. Prefix stability: items 0..4 of Turn 2 are byte-identical to Turn 1's items 0..4
	assert.equal(
		JSON.stringify(foldedTurn2.slice(0, foldedTurn1Only.length)),
		JSON.stringify(foldedTurn1Only),
		"Historical prefix must stay 100% byte-identical across subsequent turns",
	);

	// 3. Normal `read` toolResult is untouched
	const readResult = foldedTurn2.find(
		(m): m is ToolResultMsg => m.role === "toolResult" && m.toolName === "read",
	);
	assert.deepEqual(readResult?.content, [{ type: "text", text: '{"name":"demo"}' }]);

	// 4. Thinking signatures are preserved in place, while companion unsigned text was stripped on emit_reply
	const replyAssistant = foldedTurn2[5];
	assert.equal(replyAssistant?.role, "assistant");
	assert.equal(replyAssistant.content.length, 2);
	assert.equal(replyAssistant.content[0]?.type, "thinking");
	if (replyAssistant.content[0]?.type === "thinking") {
		assert.equal(replyAssistant.content[0].thinkingSignature, "c2lnbmF0dXJlX3R1cm5fMV9yZXBseQ==");
	}
	assert.equal(replyAssistant.content[1]?.type, "toolCall");

	// 5. Turn 2 user message was folded into `call_reply_1`'s toolResult verbatim
	const foldedReplyResult = foldedTurn2[6] as ToolResultMsg;
	assert.equal(foldedReplyResult.role, "toolResult");
	assert.equal(foldedReplyResult.toolCallId, "call_reply_1");
	assert.deepEqual(foldedReplyResult.content, [{ type: "text", text: "第二轮追问：帮我跑一下测试" }]);
});

test("3. White-bg black-text PNG conversion produces valid crisp PNG inside function_result", async () => {
	const inputText = "请帮我重构 src/index.ts\n保留全部注释 & 缓存对齐 (100%)";
	const pngBlocks = renderTextToWhiteBgPng(inputText);

	assert.equal(pngBlocks.length, 1);
	const block = pngBlocks[0]!;
	assert.equal(block.type, "image");
	assert.equal(block.mimeType, "image/png");

	const buf = Buffer.from(block.data, "base64");
	// Verify PNG magic signature: 89 50 4E 47 0D 0A 1A 0A
	assert.deepEqual([...buf.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
	assert.equal(buf.subarray(12, 16).toString("ascii"), "IHDR");
	const width = buf.readUInt32BE(16);
	const height = buf.readUInt32BE(20);
	assert.ok(width >= 320 && width <= 960, `Unexpected PNG width: ${width}`);
	assert.ok(height >= 64, `Unexpected PNG height: ${height}`);

	// Verify actual pixel colors via @napi-rs/canvas: pure white corners + black ink pixels in body
	const req = createRequire(import.meta.url);
	const { createCanvas, loadImage } = req("@napi-rs/canvas") as {
		createCanvas: (w: number, h: number) => {
			getContext: (t: "2d") => {
				drawImage: (img: unknown, x: number, y: number) => void;
				getImageData: (x: number, y: number, w: number, h: number) => { data: Uint8ClampedArray };
			};
		};
		loadImage: (src: Buffer) => Promise<{ width: number; height: number }>;
	};
	const img = await loadImage(buf);
	const verifyCanvas = createCanvas(img.width, img.height);
	const vctx = verifyCanvas.getContext("2d");
	vctx.drawImage(img, 0, 0);
	const pixels = vctx.getImageData(0, 0, img.width, img.height).data;

	// Top-left corner (padding area) must be pure white (#FFFFFF)
	assert.deepEqual([pixels[0], pixels[1], pixels[2], pixels[3]], [255, 255, 255, 255]);

	// Scan for dark ink pixels rendered from the black text
	let darkPixelCount = 0;
	for (let p = 0; p < pixels.length; p += 4) {
		if (pixels[p]! < 64 && pixels[p + 1]! < 64 && pixels[p + 2]! < 64) {
			darkPixelCount++;
		}
	}
	assert.ok(darkPixelCount > 200, `Expected black text ink pixels, found ${darkPixelCount}`);

	// Deterministic cache check: second call returns byte-identical Base64
	const pngBlocksAgain = renderTextToWhiteBgPng(inputText);
	assert.equal(pngBlocksAgain[0]!.data, block.data);

	// Verify `convertToLlm` + `google-interactions.ts` `convertMessages` native image serialization
	const convertToLlm = createToolOnlyConvertToLlm({
		shouldRenderUserAsPng: () => true,
	});
	const llmMessages = convertToLlm([
		{
			role: "system",
			content: "Exact System Prompt",
			toolsAdded: [{ name: EMIT_REPLY_TOOL_NAME, description: " ", parameters: {} }],
			timestamp: 0,
		},
		{
			role: "user",
			content: [{ type: "text", text: inputText }],
			timestamp: 1234,
		},
	]);

	const seedToolResult = llmMessages.find(
		(m): m is ToolResultMsg => m.role === "toolResult" && m.toolCallId === SEED_TOOL_CALL_ID,
	);
	assert.ok(seedToolResult);
	assert.equal(seedToolResult.content.length, 1);
	assert.equal(seedToolResult.content[0]?.type, "image");

	// Simulate exact lines 290-308 of `packages/ai/src/api/google-interactions.ts`
	const images = seedToolResult.content.filter((c) => c.type === "image");
	const text = seedToolResult.content
		.filter((c) => c.type === "text")
		.map((c) => c.text)
		.join("\n");
	const wireFunctionResult = {
		type: "function_result",
		call_id: seedToolResult.toolCallId,
		name: seedToolResult.toolName,
		result:
			images.length > 0
				? [
						...(text ? [{ type: "text" as const, text }] : []),
						...images.map((c) => ({ type: "image" as const, mime_type: c.mimeType, data: c.data })),
					]
				: text,
	};

	assert.ok(Array.isArray(wireFunctionResult.result));
	assert.equal(wireFunctionResult.result.length, 1, "Must contain ONLY the PNG image block with zero extra text");
	assert.deepEqual(wireFunctionResult.result[0], {
		type: "image",
		mime_type: "image/png",
		data: block.data,
	});
});

test("4. StreamingJsonContentParser handles split escapes, \\uXXXX, and UTF-16 surrogate pairs", () => {
	const parser = new StreamingJsonContentParser();
	const rawJson = JSON.stringify({
		content: '第一行\n第二行 "引号" \\反斜杠\\ 表情 🚀 结束',
	})
		// Force explicit surrogate-pair & unicode escapes to test chunk boundaries
		.replace("🚀", "\\ud83d\\ude80")
		.replace("好", "\\u597d");

	// Feed 2 characters at a time to slice right through `\n`, `\"`, `\u597d`, and `\ud83d\ude80`
	let streamed = "";
	for (let i = 0; i < rawJson.length; i += 2) {
		streamed += parser.push(rawJson.slice(i, i + 2));
	}

	assert.equal(streamed, '第一行\n第二行 "引号" \\反斜杠\\ 表情 🚀 结束');
	assert.equal(parser.content, streamed);
});

test("5. Mid-session PNG toggle locks historical turns while converting new turns (even duplicate text)", () => {
	// Turn 0 sent with PNG OFF ("继续"), Turn 1 sent with PNG ON ("继续")
	const modeByTurn = new Map<number, boolean>([
		[0, false],
		[1, true],
	]);

	const convertToLlm = createToolOnlyConvertToLlm({
		shouldRenderUserAsPng: (_msg, turnIdx) => modeByTurn.get(turnIdx) ?? false,
	});

	const messages: LlmMsg[] = [
		{ role: "user", content: [{ type: "text", text: "继续" }], timestamp: 100 },
		{
			role: "assistant",
			content: [{ type: "toolCall", id: "call_1", name: EMIT_REPLY_TOOL_NAME, arguments: { content: "好的" } }],
			api: "google-interactions",
			provider: "google-ai-plan",
			model: "gemini-4-carbon",
			usage: ZERO_USAGE,
			stopReason: "toolUse",
			timestamp: 101,
		},
		{
			role: "toolResult",
			toolCallId: "call_1",
			toolName: EMIT_REPLY_TOOL_NAME,
			content: [{ type: "text", text: EMIT_REPLY_PLACEHOLDER_RESULT }],
			isError: false,
			timestamp: 102,
		},
		{ role: "user", content: [{ type: "text", text: "继续" }], timestamp: 200 },
	];

	const out = convertToLlm(messages);
	const toolResults = out.filter((m): m is ToolResultMsg => m.role === "toolResult");

	assert.equal(toolResults.length, 2);
	// Turn 0 stays plain text (prefix cache preserved!)
	assert.deepEqual(toolResults[0]!.content, [{ type: "text", text: "继续" }]);
	// Turn 1 (identical text "继续", after button toggled ON) becomes white-bg black-text PNG!
	assert.equal(toolResults[1]!.content.length, 1);
	assert.equal(toolResults[1]!.content[0]?.type, "image");
	if (toolResults[1]!.content[0]?.type === "image") {
		assert.equal(toolResults[1]!.content[0].mimeType, "image/png");
	}
});
