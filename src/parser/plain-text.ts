import { decodeText } from "./text.ts";
import { type ParseInput, type ParseOutput, Parser } from "./types.ts";

export const PLAIN_TEXT_PARSER_NAME = "plain-text";

export class PlainTextParser extends Parser {
	readonly name = PLAIN_TEXT_PARSER_NAME;
	readonly extensions = [".txt", ".text", ".md", ".markdown"] as const;
	override readonly rereadable = true;

	async parse(input: ParseInput): Promise<ParseOutput> {
		return { markdown: decodeText(input.bytes), metadata: { parser: this.name } };
	}
}
