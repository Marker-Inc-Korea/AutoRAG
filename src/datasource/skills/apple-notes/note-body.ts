import { gunzipSync } from "node:zlib";

const NOTE_TEXT_PATH = [2, 3, 2] as const;
const ATTACHMENT_PLACEHOLDER = /￼/gu;

export type NoteBodyResult =
	| { readonly ok: true; readonly text: string }
	| { readonly ok: false; readonly reason: "undecodable" | "no-text" };

export function decodeNoteBody(data: Uint8Array): NoteBodyResult {
	let message: Uint8Array;
	try {
		message = gunzipSync(data);
		for (const fieldNumber of NOTE_TEXT_PATH) {
			const next = firstLengthDelimitedField(message, fieldNumber);
			if (next === undefined) return { ok: false, reason: "undecodable" };
			message = next;
		}
	} catch {
		return { ok: false, reason: "undecodable" };
	}
	const text = Buffer.from(message.buffer, message.byteOffset, message.byteLength)
		.toString("utf8")
		.replace(ATTACHMENT_PLACEHOLDER, "")
		.trim();
	return text.length > 0 ? { ok: true, text } : { ok: false, reason: "no-text" };
}

function firstLengthDelimitedField(message: Uint8Array, wanted: number): Uint8Array | undefined {
	let pos = 0;
	while (pos < message.length) {
		const key = readVarint(message, pos);
		pos = key.next;
		const fieldNumber = Math.floor(key.value / 8);
		const wireType = key.value % 8;
		switch (wireType) {
			case 0:
				pos = readVarint(message, pos).next;
				break;
			case 1:
				pos += 8;
				break;
			case 2: {
				const length = readVarint(message, pos);
				const end = length.next + length.value;
				if (end > message.length) throw new RangeError("length-delimited field overruns message");
				if (fieldNumber === wanted) return message.subarray(length.next, end);
				pos = end;
				break;
			}
			case 5:
				pos += 4;
				break;
			default:
				throw new RangeError(`unsupported protobuf wire type ${wireType}`);
		}
		if (pos > message.length) throw new RangeError("field overruns message");
	}
	return undefined;
}

function readVarint(buffer: Uint8Array, start: number): { readonly value: number; readonly next: number } {
	let value = 0;
	let multiplier = 1;
	for (let pos = start; pos < buffer.length && pos < start + 10; pos += 1) {
		const byte = buffer[pos] ?? 0;
		value += (byte & 0x7f) * multiplier;
		if ((byte & 0x80) === 0) return { value, next: pos + 1 };
		multiplier *= 128;
	}
	throw new RangeError("truncated varint");
}
