/**
 * Renders user input text into crisp white-background, black-text PNG image block(s)
 * (`{ type: "image", mimeType: "image/png", data: "<base64>" }`) for `ToolResultMessage.content`.
 *
 * Safeguards:
 * - Primary engine: `@napi-rs/canvas` (Skia) with system CJK + Latin fonts, word/CJK wrapping,
 *   multi-page splitting for very tall inputs, and deterministic SHA-256 caching so repeated turns
 *   emit byte-identical Base64 PNG data (preserving Gemini 4 implicit prefix cache).
 * - Font/Engine preflight: Verifies `@napi-rs/canvas` availability AND probes actual CJK glyph
 *   rendering (detecting headless Linux systems missing CJK fonts where glyphs become `.notdef`
 *   tofu boxes). Never emits unreadable codepoint-grid boxes for non-ASCII text; callers can
 *   safely fall back to plain text via `tryRenderTextToWhiteBgPng()`.
 */

import { createHash } from "node:crypto";
import { createRequire } from "node:module";
import { deflateSync } from "node:zlib";

export interface ImageContentBlock {
	type: "image";
	mimeType: "image/png";
	data: string;
}

export interface TextToPngOptions {
	/** Target canvas width in pixels. Default: 960 */
	width?: number;
	/** Outer padding in pixels. Default: 32 */
	padding?: number;
	/** Font size in pixels. Default: 22 */
	fontSize?: number;
	/** Line height in pixels. Default: 32 */
	lineHeight?: number;
	/** Max height per single PNG page before splitting into stacked pages. Default: 3600 */
	maxPageHeight?: number;
	/** Custom CSS font family list. */
	fontFamily?: string;
}

export type PngRenderResult =
	| { ok: true; blocks: ImageContentBlock[] }
	| { ok: false; reason: "missing_canvas_for_unicode" | "missing_cjk_font" };

const DEFAULT_FONT_FAMILY =
	'"Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Micro Hei", "SimHei", "Segoe UI", Consolas, monospace, sans-serif';

interface CanvasLikeContext {
	fillStyle: string;
	font: string;
	textBaseline: string;
	fillRect(x: number, y: number, w: number, h: number): void;
	fillText(text: string, x: number, y: number): void;
	measureText(text: string): { width: number };
	getImageData(x: number, y: number, w: number, h: number): { data: Uint8ClampedArray };
}

interface CanvasLike {
	getContext(type: "2d"): CanvasLikeContext;
	toBuffer(mime: "image/png"): Buffer;
}

type CreateCanvasFn = (width: number, height: number) => CanvasLike;

let cachedCreateCanvas: CreateCanvasFn | null | undefined;
const cjkFontSupportByFamily = new Map<string, boolean>();

function getCreateCanvas(): CreateCanvasFn | null {
	if (cachedCreateCanvas !== undefined) return cachedCreateCanvas;
	try {
		const req = createRequire(import.meta.url);
		const mod = req("@napi-rs/canvas") as { createCanvas?: CreateCanvasFn };
		cachedCreateCanvas = typeof mod.createCanvas === "function" ? mod.createCanvas : null;
	} catch {
		cachedCreateCanvas = null;
	}
	return cachedCreateCanvas;
}

export function containsNonAscii(text: string): boolean {
	for (let i = 0; i < text.length; i++) {
		if (text.charCodeAt(i) > 0x7f) return true;
	}
	return false;
}

function containsCjkOrFullwidth(text: string): boolean {
	return /[\u2E80-\u9FFF\uF900-\uFAFF\uFE30-\uFE4F\uFF00-\uFFEF]/u.test(text);
}

/**
 * Probe once per font stack whether Skia can render real CJK glyphs rather than
 * blank pixels or identical `.notdef` missing-glyph tofu rectangles.
 */
function hasUsableCjkFont(createCanvas: CreateCanvasFn, fontFamily: string): boolean {
	const cached = cjkFontSupportByFamily.get(fontFamily);
	if (cached !== undefined) return cached;

	const renderProbeGlyph = (glyph: string): Uint8ClampedArray => {
		const c = createCanvas(32, 32);
		const ctx = c.getContext("2d");
		ctx.fillStyle = "#FFFFFF";
		ctx.fillRect(0, 0, 32, 32);
		ctx.fillStyle = "#000000";
		ctx.font = `20px ${fontFamily}`;
		ctx.textBaseline = "top";
		ctx.fillText(glyph, 4, 4);
		return ctx.getImageData(0, 0, 32, 32).data;
	};

	const glyphA = renderProbeGlyph("永");
	const glyphB = renderProbeGlyph("郁");

	let inkA = 0;
	let diffPixels = 0;
	for (let i = 0; i < glyphA.length; i += 4) {
		if (glyphA[i]! < 200) inkA++;
		if (Math.abs(glyphA[i]! - glyphB[i]!) > 16) diffPixels++;
	}

	// Real CJK font must draw visible ink AND render distinct bitmaps for "永" vs "郁" (not identical tofu boxes)
	const supported = inkA > 15 && diffPixels > 15;
	cjkFontSupportByFamily.set(fontFamily, supported);
	return supported;
}

// Deterministic bounded cache: same text + options => byte-identical PNG Base64 across turns.
const MAX_PNG_CACHE_ENTRIES = 256;
const pngCache = new Map<string, ImageContentBlock[]>();

function getCacheKey(text: string, opts: Required<TextToPngOptions>, engine: "skia" | "ascii"): string {
	return createHash("sha256")
		.update(
			JSON.stringify({
				v: 2,
				engine,
				text,
				opts,
			}),
		)
		.digest("hex");
}

function rememberCache(key: string, value: ImageContentBlock[]): ImageContentBlock[] {
	if (pngCache.size >= MAX_PNG_CACHE_ENTRIES) {
		const oldestKey = pngCache.keys().next().value;
		if (oldestKey !== undefined) pngCache.delete(oldestKey);
	}
	pngCache.set(key, value);
	return value;
}

function resolveOptions(options?: TextToPngOptions): Required<TextToPngOptions> {
	return {
		width: options?.width ?? 960,
		padding: options?.padding ?? 32,
		fontSize: options?.fontSize ?? 22,
		lineHeight: options?.lineHeight ?? 32,
		maxPageHeight: options?.maxPageHeight ?? 3600,
		fontFamily: options?.fontFamily ?? DEFAULT_FONT_FAMILY,
	};
}

/**
 * Safe conversion entrypoint: returns `{ ok: false, reason }` instead of drawing unreadable
 * fallback boxes when non-ASCII/CJK text cannot be rendered legibly on the current host.
 */
export function tryRenderTextToWhiteBgPng(
	rawText: string,
	options?: TextToPngOptions,
	overrides?: { forceNoCanvas?: boolean },
): PngRenderResult {
	const opts = resolveOptions(options);
	const normalized = (rawText.length > 0 ? rawText : " ")
		.replace(/\r\n/g, "\n")
		.replace(/\r/g, "\n")
		.replace(/\t/g, "    ");

	const createCanvas = overrides?.forceNoCanvas ? null : getCreateCanvas();

	if (!createCanvas) {
		if (containsNonAscii(normalized)) {
			return { ok: false, reason: "missing_canvas_for_unicode" };
		}
		const cacheKey = getCacheKey(normalized, opts, "ascii");
		const hit = pngCache.get(cacheKey);
		if (hit) return { ok: true, blocks: hit.map((b) => ({ ...b })) };
		const blocks = renderAsciiWithPureNodeFallback(normalized, opts);
		return { ok: true, blocks: rememberCache(cacheKey, blocks).map((b) => ({ ...b })) };
	}

	if (containsCjkOrFullwidth(normalized) && !hasUsableCjkFont(createCanvas, opts.fontFamily)) {
		return { ok: false, reason: "missing_cjk_font" };
	}

	const cacheKey = getCacheKey(normalized, opts, "skia");
	const hit = pngCache.get(cacheKey);
	if (hit) return { ok: true, blocks: hit.map((b) => ({ ...b })) };

	const blocks = renderWithSkiaCanvas(createCanvas, normalized, opts);
	return { ok: true, blocks: rememberCache(cacheKey, blocks).map((b) => ({ ...b })) };
}

/**
 * Convert user text into white-background (`#FFFFFF`), black-text (`#000000`) PNG block(s).
 * Throws an informative Error if the current host lacks `@napi-rs/canvas` or CJK fonts for Unicode input.
 */
export function renderTextToWhiteBgPng(rawText: string, options?: TextToPngOptions): ImageContentBlock[] {
	const res = tryRenderTextToWhiteBgPng(rawText, options);
	if (!res.ok) {
		throw new Error(
			res.reason === "missing_canvas_for_unicode"
				? "Cannot render non-ASCII text to PNG without @napi-rs/canvas installed."
				: "Cannot render CJK text to PNG because no usable CJK system font was found on this host.",
		);
	}
	return res.blocks;
}

function renderWithSkiaCanvas(
	createCanvas: CreateCanvasFn,
	text: string,
	opts: Required<TextToPngOptions>,
): ImageContentBlock[] {
	const measureCanvas = createCanvas(16, 16);
	const measureCtx = measureCanvas.getContext("2d");
	const fontSpec = `${opts.fontSize}px ${opts.fontFamily}`;
	measureCtx.font = fontSpec;

	const maxTextWidth = Math.max(120, opts.width - opts.padding * 2);
	const wrappedLines = wrapLinesWithMeasure(text, maxTextWidth, (s) => measureCtx.measureText(s).width);

	const maxLinesPerPage = Math.max(
		1,
		Math.floor((opts.maxPageHeight - opts.padding * 2) / opts.lineHeight),
	);
	const pages: string[][] = [];
	for (let i = 0; i < wrappedLines.length; i += maxLinesPerPage) {
		pages.push(wrappedLines.slice(i, i + maxLinesPerPage));
	}
	if (pages.length === 0) pages.push([""]);

	return pages.map((pageLines) => {
		let contentWidth = 0;
		for (const line of pageLines) {
			contentWidth = Math.max(contentWidth, Math.ceil(measureCtx.measureText(line).width));
		}
		const pageWidth = Math.min(opts.width, Math.max(320, contentWidth + opts.padding * 2));
		const pageHeight = Math.max(
			opts.padding * 2 + opts.lineHeight,
			opts.padding * 2 + pageLines.length * opts.lineHeight,
		);

		const canvas = createCanvas(pageWidth, pageHeight);
		const ctx = canvas.getContext("2d");

		// Pure white background (#FFFFFF)
		ctx.fillStyle = "#FFFFFF";
		ctx.fillRect(0, 0, pageWidth, pageHeight);

		// Pure black text (#000000)
		ctx.fillStyle = "#000000";
		ctx.font = fontSpec;
		ctx.textBaseline = "top";

		const verticalOffset = Math.max(0, Math.floor((opts.lineHeight - opts.fontSize) / 2));
		for (let idx = 0; idx < pageLines.length; idx++) {
			const y = opts.padding + idx * opts.lineHeight + verticalOffset;
			ctx.fillText(pageLines[idx]!, opts.padding, y);
		}

		const pngBuffer = canvas.toBuffer("image/png");
		return {
			type: "image" as const,
			mimeType: "image/png" as const,
			data: pngBuffer.toString("base64"),
		};
	});
}

function wrapLinesWithMeasure(
	text: string,
	maxWidth: number,
	measure: (s: string) => number,
): string[] {
	const rawParagraphs = text.split("\n");
	const result: string[] = [];

	for (const paragraph of rawParagraphs) {
		if (paragraph.length === 0) {
			result.push("");
			continue;
		}
		if (measure(paragraph) <= maxWidth) {
			result.push(paragraph);
			continue;
		}

		const tokens = paragraph.match(/[A-Za-z0-9_./:@-]+|[ ]+|[^A-Za-z0-9_./:@ -]/gu) ?? [...paragraph];
		let currentLine = "";

		for (const token of tokens) {
			const candidate = currentLine + token;
			if (measure(candidate) <= maxWidth) {
				currentLine = candidate;
				continue;
			}

			if (currentLine.length > 0) {
				result.push(currentLine.trimEnd());
				currentLine = token.trimStart();
				if (measure(currentLine) <= maxWidth) {
					continue;
				}
			}

			let chunk = "";
			for (const ch of token) {
				if (chunk.length > 0 && measure(chunk + ch) > maxWidth) {
					result.push(chunk);
					chunk = ch;
				} else {
					chunk += ch;
				}
			}
			currentLine = chunk;
		}

		if (currentLine.length > 0) {
			result.push(currentLine);
		}
	}

	return result;
}

// ============================================================================
// Pure Node.js Zero-Dependency ASCII PNG Fallback (used ONLY for pure ASCII if @napi-rs/canvas is absent)
// ============================================================================

function renderAsciiWithPureNodeFallback(
	text: string,
	opts: Required<TextToPngOptions>,
): ImageContentBlock[] {
	const scale = 2;
	const glyphW = 8 * scale;
	const glyphH = 12 * scale;
	const lineStep = glyphH + 6;
	const maxCols = Math.max(16, Math.floor((opts.width - opts.padding * 2) / glyphW));

	const lines: string[] = [];
	for (const rawLine of text.split("\n")) {
		if (rawLine.length === 0) {
			lines.push("");
			continue;
		}
		for (let i = 0; i < rawLine.length; i += maxCols) {
			lines.push(rawLine.slice(i, i + maxCols));
		}
	}
	if (lines.length === 0) lines.push("");

	const maxColsUsed = Math.max(12, ...lines.map((l) => l.length));
	const width = Math.min(opts.width, opts.padding * 2 + maxColsUsed * glyphW);
	const height = opts.padding * 2 + lines.length * lineStep;

	const stride = width + 1;
	const rawScanlines = Buffer.alloc(stride * height, 0xff);
	for (let y = 0; y < height; y++) {
		rawScanlines[y * stride] = 0x00;
	}

	const setBlackPixel = (px: number, py: number) => {
		if (px < 0 || px >= width || py < 0 || py >= height) return;
		for (let dy = 0; dy < scale; dy++) {
			for (let dx = 0; dx < scale; dx++) {
				const x = px + dx;
				const y = py + dy;
				if (x < width && y < height) {
					rawScanlines[y * stride + 1 + x] = 0x00;
				}
			}
		}
	};

	for (let row = 0; row < lines.length; row++) {
		const line = lines[row]!;
		const baseY = opts.padding + row * lineStep;
		for (let col = 0; col < line.length; col++) {
			const baseX = opts.padding + col * glyphW;
			drawAsciiGlyph(line[col]!, baseX, baseY, scale, setBlackPixel);
		}
	}

	const png = encodeGrayscalePng(width, height, rawScanlines);
	return [
		{
			type: "image",
			mimeType: "image/png",
			data: png.toString("base64"),
		},
	];
}

const ASCII_5X7: Record<string, number[]> = {
	" ": [0, 0, 0, 0, 0, 0, 0],
	"!": [4, 4, 4, 4, 4, 0, 4],
	'"': [10, 10, 10, 0, 0, 0, 0],
	"#": [10, 31, 10, 10, 31, 10, 0],
	$: [4, 15, 20, 14, 5, 30, 4],
	"%": [24, 25, 2, 4, 8, 19, 3],
	"&": [12, 18, 20, 8, 21, 18, 13],
	"'": [4, 4, 8, 0, 0, 0, 0],
	"(": [2, 4, 8, 8, 8, 4, 2],
	")": [8, 4, 2, 2, 2, 4, 8],
	"*": [0, 4, 21, 14, 21, 4, 0],
	"+": [0, 4, 4, 31, 4, 4, 0],
	",": [0, 0, 0, 0, 4, 4, 8],
	"-": [0, 0, 0, 31, 0, 0, 0],
	".": [0, 0, 0, 0, 0, 12, 12],
	"/": [1, 2, 2, 4, 8, 8, 16],
	"0": [14, 17, 19, 21, 25, 17, 14],
	"1": [4, 12, 4, 4, 4, 4, 14],
	"2": [14, 17, 1, 6, 8, 16, 31],
	"3": [31, 2, 4, 6, 1, 17, 14],
	"4": [2, 6, 10, 18, 31, 2, 2],
	"5": [31, 16, 30, 1, 1, 17, 14],
	"6": [6, 8, 16, 30, 17, 17, 14],
	"7": [31, 1, 2, 4, 8, 8, 8],
	"8": [14, 17, 17, 14, 17, 17, 14],
	"9": [14, 17, 17, 15, 1, 2, 12],
	":": [0, 12, 12, 0, 12, 12, 0],
	";": [0, 12, 12, 0, 12, 4, 8],
	"<": [2, 4, 8, 16, 8, 4, 2],
	"=": [0, 0, 31, 0, 31, 0, 0],
	">": [8, 4, 2, 1, 2, 4, 8],
	"?": [14, 17, 1, 2, 4, 0, 4],
	"@": [14, 17, 23, 21, 23, 16, 14],
	A: [14, 17, 17, 31, 17, 17, 17],
	B: [30, 17, 17, 30, 17, 17, 30],
	C: [14, 17, 16, 16, 16, 17, 14],
	D: [28, 18, 17, 17, 17, 18, 28],
	E: [31, 16, 16, 30, 16, 16, 31],
	F: [31, 16, 16, 30, 16, 16, 16],
	G: [14, 17, 16, 23, 17, 17, 15],
	H: [17, 17, 17, 31, 17, 17, 17],
	I: [14, 4, 4, 4, 4, 4, 14],
	J: [7, 2, 2, 2, 2, 18, 12],
	K: [17, 18, 20, 24, 20, 18, 17],
	L: [16, 16, 16, 16, 16, 16, 31],
	M: [17, 27, 21, 21, 17, 17, 17],
	N: [17, 25, 21, 19, 17, 17, 17],
	O: [14, 17, 17, 17, 17, 17, 14],
	P: [30, 17, 17, 30, 16, 16, 16],
	Q: [14, 17, 17, 17, 21, 18, 13],
	R: [30, 17, 17, 30, 20, 18, 17],
	S: [15, 16, 16, 14, 1, 1, 30],
	T: [31, 4, 4, 4, 4, 4, 4],
	U: [17, 17, 17, 17, 17, 17, 14],
	V: [17, 17, 17, 17, 17, 10, 4],
	W: [17, 17, 17, 21, 21, 21, 10],
	X: [17, 17, 10, 4, 10, 17, 17],
	Y: [17, 17, 10, 4, 4, 4, 4],
	Z: [31, 1, 2, 4, 8, 16, 31],
	"[": [14, 8, 8, 8, 8, 8, 14],
	"\\": [16, 8, 8, 4, 2, 2, 1],
	"]": [14, 2, 2, 2, 2, 2, 14],
	"^": [4, 10, 17, 0, 0, 0, 0],
	_: [0, 0, 0, 0, 0, 0, 31],
	"`": [8, 4, 2, 0, 0, 0, 0],
	"{": [2, 4, 4, 8, 4, 4, 2],
	"|": [4, 4, 4, 4, 4, 4, 4],
	"}": [8, 4, 4, 2, 4, 4, 8],
	"~": [0, 8, 21, 2, 0, 0, 0],
};

function drawAsciiGlyph(
	ch: string,
	baseX: number,
	baseY: number,
	scale: number,
	plot: (x: number, y: number) => void,
): void {
	const upper = ch.toUpperCase();
	const rows = ASCII_5X7[ch] ?? ASCII_5X7[upper] ?? ASCII_5X7["?"];
	if (!rows) return;
	const isLower = ch >= "a" && ch <= "z";
	const yShift = isLower ? 1 : 0;
	for (let r = 0; r < rows.length; r++) {
		const bits = rows[r]!;
		for (let c = 0; c < 5; c++) {
			if ((bits >> (4 - c)) & 1) {
				plot(baseX + (c + 1) * scale, baseY + (r + 2 + yShift) * scale);
			}
		}
	}
}

const CRC32_TABLE = (() => {
	const table = new Uint32Array(256);
	for (let n = 0; n < 256; n++) {
		let c = n;
		for (let k = 0; k < 8; k++) {
			c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
		}
		table[n] = c >>> 0;
	}
	return table;
})();

function crc32(buf: Uint8Array): number {
	let c = 0xffffffff;
	for (let i = 0; i < buf.length; i++) {
		c = CRC32_TABLE[(c ^ buf[i]!) & 0xff]! ^ (c >>> 8);
	}
	return (c ^ 0xffffffff) >>> 0;
}

function makePngChunk(type: string, data: Buffer): Buffer {
	const typeBuf = Buffer.from(type, "ascii");
	const lenBuf = Buffer.alloc(4);
	lenBuf.writeUInt32BE(data.length, 0);
	const crcInput = Buffer.concat([typeBuf, data]);
	const crcBuf = Buffer.alloc(4);
	crcBuf.writeUInt32BE(crc32(crcInput), 0);
	return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
}

function encodeGrayscalePng(width: number, height: number, rawScanlines: Buffer): Buffer {
	const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
	const ihdr = Buffer.alloc(13);
	ihdr.writeUInt32BE(width, 0);
	ihdr.writeUInt32BE(height, 4);
	ihdr[8] = 8;
	ihdr[9] = 0;
	ihdr[10] = 0;
	ihdr[11] = 0;
	ihdr[12] = 0;

	const idatData = deflateSync(rawScanlines, { level: 6 });
	return Buffer.concat([
		signature,
		makePngChunk("IHDR", ihdr),
		makePngChunk("IDAT", idatData),
		makePngChunk("IEND", Buffer.alloc(0)),
	]);
}
