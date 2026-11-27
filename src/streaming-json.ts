/**
 * Incremental JSON string parser for `emit_reply({ content: "..." })` streaming deltas.
 *
 * Strictly handles:
 * - Cross-chunk escape sequences (`\n`, `\r`, `\t`, `\"`, `\\`, `\/`, `\b`, `\f`)
 * - Cross-chunk `\uXXXX` hex escapes
 * - Cross-chunk UTF-16 high/low surrogate pairs (`\uD800`..`\uDBFF` + `\uDC00`..`\uDFFF`)
 * - Isolation by `contentIndex` so `thinking` blocks never collide with `emit_reply` arguments
 */

type LexState =
	| "SCAN_KEY"
	| "IN_KEY"
	| "IN_KEY_ESCAPE"
	| "AFTER_KEY_SEEK_COLON"
	| "AFTER_COLON_SEEK_VALUE"
	| "IN_CONTENT_STRING"
	| "IN_CONTENT_ESCAPE"
	| "IN_CONTENT_UNICODE"
	| "SKIP_VALUE_STRING"
	| "SKIP_VALUE_STRING_ESCAPE"
	| "DONE";

export class StreamingJsonContentParser {
	private state: LexState = "SCAN_KEY";
	private currentKey = "";
	private unicodeHex = "";
	private pendingHighSurrogate: number | null = null;
	private contentAcc = "";

	/** Total decoded `content` string accumulated so far. */
	get content(): string {
		return this.contentAcc;
	}

	/** Reset parser state. */
	reset(): void {
		this.state = "SCAN_KEY";
		this.currentKey = "";
		this.unicodeHex = "";
		this.pendingHighSurrogate = null;
		this.contentAcc = "";
	}

	/**
	 * Feed a raw JSON `arguments_delta` fragment and return the newly decoded `content` delta
	 * (empty string if the chunk ended inside an incomplete escape sequence or outside `content`).
	 */
	push(chunk: string): string {
		if (!chunk || this.state === "DONE") return "";
		const beforeLen = this.contentAcc.length;

		for (let i = 0; i < chunk.length; i++) {
			const ch = chunk[i]!;

			switch (this.state) {
				case "SCAN_KEY": {
					if (ch === '"') {
						this.currentKey = "";
						this.state = "IN_KEY";
					}
					break;
				}

				case "IN_KEY": {
					if (ch === "\\") {
						this.state = "IN_KEY_ESCAPE";
					} else if (ch === '"') {
						this.state = "AFTER_KEY_SEEK_COLON";
					} else {
						this.currentKey += ch;
					}
					break;
				}

				case "IN_KEY_ESCAPE": {
					this.currentKey += ch;
					this.state = "IN_KEY";
					break;
				}

				case "AFTER_KEY_SEEK_COLON": {
					if (ch === ":") {
						this.state = "AFTER_COLON_SEEK_VALUE";
					} else if (!isJsonWhitespace(ch)) {
						this.state = "SCAN_KEY";
					}
					break;
				}

				case "AFTER_COLON_SEEK_VALUE": {
					if (isJsonWhitespace(ch)) break;
					if (this.currentKey === "content" && ch === '"') {
						this.state = "IN_CONTENT_STRING";
					} else if (ch === '"') {
						this.state = "SKIP_VALUE_STRING";
					} else {
						// Non-string value for another key (number/boolean/null); scan for next key
						this.state = "SCAN_KEY";
					}
					break;
				}

				case "SKIP_VALUE_STRING": {
					if (ch === "\\") {
						this.state = "SKIP_VALUE_STRING_ESCAPE";
					} else if (ch === '"') {
						this.state = "SCAN_KEY";
					}
					break;
				}

				case "SKIP_VALUE_STRING_ESCAPE": {
					this.state = "SKIP_VALUE_STRING";
					break;
				}

				case "IN_CONTENT_STRING": {
					if (ch === "\\") {
						this.state = "IN_CONTENT_ESCAPE";
					} else if (ch === '"') {
						this.flushOrphanHighSurrogate();
						this.state = "DONE";
					} else {
						this.flushOrphanHighSurrogate();
						this.contentAcc += ch;
					}
					break;
				}

				case "IN_CONTENT_ESCAPE": {
					if (ch === "u") {
						this.unicodeHex = "";
						this.state = "IN_CONTENT_UNICODE";
						break;
					}
					this.flushOrphanHighSurrogate();
					switch (ch) {
						case '"':
							this.contentAcc += '"';
							break;
						case "\\":
							this.contentAcc += "\\";
							break;
						case "/":
							this.contentAcc += "/";
							break;
						case "b":
							this.contentAcc += "\b";
							break;
						case "f":
							this.contentAcc += "\f";
							break;
						case "n":
							this.contentAcc += "\n";
							break;
						case "r":
							this.contentAcc += "\r";
							break;
						case "t":
							this.contentAcc += "\t";
							break;
						default:
							this.contentAcc += ch;
							break;
					}
					this.state = "IN_CONTENT_STRING";
					break;
				}

				case "IN_CONTENT_UNICODE": {
					this.unicodeHex += ch;
					if (this.unicodeHex.length === 4) {
						const codeUnit = Number.parseInt(this.unicodeHex, 16);
						this.unicodeHex = "";
						if (Number.isNaN(codeUnit)) {
							this.flushOrphanHighSurrogate();
							this.contentAcc += "\uFFFD";
						} else if (codeUnit >= 0xd800 && codeUnit <= 0xdbff) {
							this.flushOrphanHighSurrogate();
							this.pendingHighSurrogate = codeUnit;
						} else if (codeUnit >= 0xdc00 && codeUnit <= 0xdfff) {
							if (this.pendingHighSurrogate !== null) {
								const codePoint =
									((this.pendingHighSurrogate - 0xd800) << 10) + (codeUnit - 0xdc00) + 0x10000;
								this.contentAcc += String.fromCodePoint(codePoint);
								this.pendingHighSurrogate = null;
							} else {
								this.contentAcc += String.fromCharCode(codeUnit);
							}
						} else {
							this.flushOrphanHighSurrogate();
							this.contentAcc += String.fromCharCode(codeUnit);
						}
						this.state = "IN_CONTENT_STRING";
					}
					break;
				}

				case "DONE":
					break;
			}
		}

		return this.contentAcc.slice(beforeLen);
	}

	private flushOrphanHighSurrogate(): void {
		if (this.pendingHighSurrogate !== null) {
			this.contentAcc += String.fromCharCode(this.pendingHighSurrogate);
			this.pendingHighSurrogate = null;
		}
	}
}

function isJsonWhitespace(ch: string): boolean {
	return ch === " " || ch === "\t" || ch === "\n" || ch === "\r";
}
