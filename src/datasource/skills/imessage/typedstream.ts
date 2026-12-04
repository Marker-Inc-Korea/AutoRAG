/**
 * Pure TypeScript decoder for macOS Messages `chat.db` binary payloads and Core Data dates.
 *
 * Since macOS Ventura (13+), Messages.app frequently leaves `message.text` NULL and stores the
 * actual UTF-8 text inside `message.attributedBody` as an Apple `NSArchiver` (`typedstream`)
 * serialized `NSAttributedString` / `NSMutableAttributedString`.
 */

const APPLE_EPOCH_OFFSET_SEC = 978_307_200;
/** Threshold distinguishing macOS 10.13+ nanosecond timestamps from legacy second timestamps. */
const NANOSECOND_THRESHOLD = 1e12;
const STREAMTYPED_MARKER = Buffer.from("streamtyped", "ascii");
const NSSTRING_MARKER = Buffer.from("NSString", "ascii");
/** Maximum byte distance from `NSString` to the `+` (`0x2b`) typedstream string length marker. */
const MAX_HEADER_GAP = 16;

/**
 * Extract plain UTF-8 message text from an Apple `typedstream` `attributedBody` BLOB.
 * Strips Apple's inline attachment placeholder (`U+FFFC`) and returns `undefined` when empty,
 * malformed, or not a valid `streamtyped` payload. Never throws.
 */
export function decodeAttributedBody(blob: Uint8Array | null | undefined): string | undefined {
	if (blob === null || blob === undefined || blob.byteLength === 0) return undefined;
	const buf = Buffer.isBuffer(blob) ? blob : Buffer.from(blob.buffer, blob.byteOffset, blob.byteLength);
	if (buf.indexOf(STREAMTYPED_MARKER) === -1) return undefined;

	let searchFrom = 0;
	while (searchFrom < buf.length) {
		const nsIdx = buf.indexOf(NSSTRING_MARKER, searchFrom);
		if (nsIdx === -1) return undefined;
		const afterMarker = nsIdx + NSSTRING_MARKER.length;
		const scanEnd = Math.min(buf.length, afterMarker + MAX_HEADER_GAP);
		const plusIdx = buf.indexOf(0x2b, afterMarker);
		if (plusIdx !== -1 && plusIdx < scanEnd) {
			const decoded = readTypedstreamUtf8(buf, plusIdx + 1);
			if (decoded !== undefined) return cleanDecodedText(decoded);
		}
		searchFrom = afterMarker;
	}
	return undefined;
}

function readTypedstreamUtf8(buf: Buffer, pos: number): string | undefined {
	if (pos >= buf.length) return undefined;
	const first = buf[pos]!;
	let byteLength: number;
	let start: number;
	if (first < 0x80) {
		byteLength = first;
		start = pos + 1;
	} else if (first === 0x81) {
		if (pos + 3 > buf.length) return undefined;
		byteLength = buf.readUInt16LE(pos + 1);
		start = pos + 3;
	} else if (first === 0x82) {
		if (pos + 5 > buf.length) return undefined;
		byteLength = buf.readUInt32LE(pos + 1);
		start = pos + 5;
	} else {
		return undefined;
	}
	if (byteLength < 0 || start + byteLength > buf.length) return undefined;
	return buf.subarray(start, start + byteLength).toString("utf8");
}

/** Remove Apple's U+FFFC object replacement characters and normalize empty results to `undefined`. */
export function cleanDecodedText(raw: string | null | undefined): string | undefined {
	if (typeof raw !== "string" || raw.length === 0) return undefined;
	const stripped = raw.replace(/\uFFFC/gu, "");
	const trimmed = stripped.trim();
	if (trimmed.length === 0) return undefined;
	return stripped === raw ? raw : trimmed;
}

/**
 * Convert a macOS `chat.db` Core Data timestamp (seconds or nanoseconds since 2001-01-01T00:00:00Z)
 * into Unix epoch milliseconds. Accepts `number`, `bigint`, or exact decimal string (from SQLite
 * `cast(m.date as text)` to avoid JS `Number.MAX_SAFE_INTEGER` overflow on 64-bit nanosecond values).
 * Returns `undefined` for zero, null, or non-finite values.
 */
export function appleDateToEpochMs(raw: number | bigint | string | null | undefined): number | undefined {
	if (raw === null || raw === undefined) return undefined;
	if (typeof raw === "string") {
		const trimmed = raw.trim();
		if (trimmed.length === 0) return undefined;
		if (/^-?\d+$/u.test(trimmed)) {
			return appleDateToEpochMs(BigInt(trimmed));
		}
		const parsed = Number(trimmed);
		return Number.isFinite(parsed) ? appleDateToEpochMs(parsed) : undefined;
	}
	if (typeof raw === "bigint") {
		if (raw === 0n) return undefined;
		const abs = raw < 0n ? -raw : raw;
		const msSinceAppleEpoch = abs > BigInt(NANOSECOND_THRESHOLD) ? raw / 1_000_000n : raw * 1000n;
		return Number(msSinceAppleEpoch + BigInt(APPLE_EPOCH_OFFSET_SEC) * 1000n);
	}
	if (!Number.isFinite(raw) || raw === 0) return undefined;
	const secondsSinceAppleEpoch = Math.abs(raw) > NANOSECOND_THRESHOLD ? raw / 1e9 : raw;
	return Math.round((secondsSinceAppleEpoch + APPLE_EPOCH_OFFSET_SEC) * 1000);
}
