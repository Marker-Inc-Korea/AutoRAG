import {
	createCipheriv,
	createDecipheriv,
	createHash,
	createPrivateKey,
	createPublicKey,
	diffieHellman,
	generateKeyPairSync,
	hkdfSync,
	randomBytes,
	sign,
	verify,
} from "node:crypto";

const PROTOCOL = "dazzi-e2ee-v1";
const GCM_TAG_BYTES = 16;
const IV_BYTES = 12;

export type E2eeCryptoErrorCode = "bad_signature" | "bad_ciphertext" | "replay" | "bad_frame";

/** Thrown for every cryptographic failure in the relay protocol. */
export class E2eeCryptoError extends Error {
	readonly code: E2eeCryptoErrorCode;
	constructor(code: E2eeCryptoErrorCode, message: string) {
		super(message);
		this.name = "E2eeCryptoError";
		this.code = code;
	}
}

/** Keys are base64url DER: SPKI for public keys, PKCS8 for private keys. */
export interface KeyPair {
	readonly publicKey: string;
	readonly privateKey: string;
}

export interface CipherFrame {
	readonly seq: number;
	readonly iv: string;
	readonly ct: string;
}

export interface InitTranscript {
	readonly sessionId: string;
	readonly from: string;
	readonly to: string;
	readonly ephPub: string;
	readonly nonce: string;
}

export interface AckTranscript {
	readonly sessionId: string;
	readonly from: string;
	readonly to: string;
	readonly initEphPub: string;
	readonly ephPub: string;
	readonly initNonce: string;
	readonly nonce: string;
}

export interface DeriveSessionKeysInput {
	readonly myEphPriv: string;
	readonly peerEphPub: string;
	readonly initNonce: string;
	readonly ackNonce: string;
	readonly sessionId: string;
	readonly initiatorId: string;
	readonly responderId: string;
}

export interface SessionKeys {
	readonly i2rKey: Buffer;
	readonly r2iKey: Buffer;
}

function exportPair(pair: { publicKey: import("node:crypto").KeyObject; privateKey: import("node:crypto").KeyObject }) {
	return {
		publicKey: pair.publicKey.export({ type: "spki", format: "der" }).toString("base64url"),
		privateKey: pair.privateKey.export({ type: "pkcs8", format: "der" }).toString("base64url"),
	};
}

const publicKeyOf = (value: string) =>
	createPublicKey({ key: Buffer.from(value, "base64url"), format: "der", type: "spki" });
const privateKeyOf = (value: string) =>
	createPrivateKey({ key: Buffer.from(value, "base64url"), format: "der", type: "pkcs8" });

export function generateIdentityKeyPair(): KeyPair {
	return exportPair(generateKeyPairSync("ed25519"));
}

export function generateEphemeralKeyPair(): KeyPair {
	return exportPair(generateKeyPairSync("x25519"));
}

export function randomNonce(): string {
	return randomBytes(16).toString("base64url");
}

/** Stable, human-comparable identifier of an identity public key (SHA-256 of its DER, hex). */
export function fingerprint(idPub: string): string {
	return createHash("sha256").update(Buffer.from(idPub, "base64url")).digest("hex");
}

export function initTranscript(t: InitTranscript): string {
	return `${PROTOCOL}|init|${t.sessionId}|${t.from}|${t.to}|${t.ephPub}|${t.nonce}`;
}

export function ackTranscript(t: AckTranscript): string {
	return `${PROTOCOL}|ack|${t.sessionId}|${t.from}|${t.to}|${t.initEphPub}|${t.ephPub}|${t.initNonce}|${t.nonce}`;
}

export function signTranscript(transcript: string, idPriv: string): string {
	return sign(null, Buffer.from(transcript, "utf8"), privateKeyOf(idPriv)).toString("base64url");
}

/** Throws {@link E2eeCryptoError} (`bad_signature`) unless `signature` was made over `transcript` by `idPub`. */
export function verifyTranscript(transcript: string, signature: string, idPub: string): void {
	let ok = false;
	try {
		ok = verify(null, Buffer.from(transcript, "utf8"), publicKeyOf(idPub), Buffer.from(signature, "base64url"));
	} catch {
		ok = false;
	}
	if (!ok) throw new E2eeCryptoError("bad_signature", "Handshake signature verification failed.");
}

export function deriveSessionKeys(input: DeriveSessionKeysInput): SessionKeys {
	const shared = diffieHellman({
		privateKey: privateKeyOf(input.myEphPriv),
		publicKey: publicKeyOf(input.peerEphPub),
	});
	const salt = createHash("sha256")
		.update(Buffer.from(input.initNonce, "utf8"))
		.update(Buffer.from(input.ackNonce, "utf8"))
		.digest();
	const info = `${PROTOCOL}|${input.sessionId}|${input.initiatorId}|${input.responderId}`;
	const okm = Buffer.from(hkdfSync("sha256", shared, salt, info, 64));
	return { i2rKey: okm.subarray(0, 32), r2iKey: okm.subarray(32, 64) };
}

export interface E2eeSessionOptions {
	readonly sessionId: string;
	readonly localId: string;
	readonly peerId: string;
	readonly sendKey: Buffer;
	readonly recvKey: Buffer;
}

const aad = (sessionId: string, from: string, to: string, seq: number): Buffer =>
	Buffer.from(`${PROTOCOL}|cipher|${sessionId}|${from}|${to}|${seq}`, "utf8");

/** One direction-pair AES-256-GCM channel with a monotonic send counter and replay-protected receive counter. */
export class E2eeSession {
	readonly sessionId: string;
	private readonly localId: string;
	private readonly peerId: string;
	private readonly sendKey: Buffer;
	private readonly recvKey: Buffer;
	private sendSeq = 0;
	private lastRecvSeq = 0;

	constructor(options: E2eeSessionOptions) {
		this.sessionId = options.sessionId;
		this.localId = options.localId;
		this.peerId = options.peerId;
		this.sendKey = options.sendKey;
		this.recvKey = options.recvKey;
	}

	encrypt(plaintext: Uint8Array | string): CipherFrame {
		const seq = ++this.sendSeq;
		const iv = randomBytes(IV_BYTES);
		const cipher = createCipheriv("aes-256-gcm", this.sendKey, iv);
		cipher.setAAD(aad(this.sessionId, this.localId, this.peerId, seq));
		const body = typeof plaintext === "string" ? Buffer.from(plaintext, "utf8") : Buffer.from(plaintext);
		const ct = Buffer.concat([cipher.update(body), cipher.final(), cipher.getAuthTag()]);
		return { seq, iv: iv.toString("base64url"), ct: ct.toString("base64url") };
	}

	decrypt(frame: CipherFrame): Buffer {
		if (!Number.isSafeInteger(frame.seq) || frame.seq <= this.lastRecvSeq) {
			throw new E2eeCryptoError("replay", `Rejected frame seq ${frame.seq}; last accepted is ${this.lastRecvSeq}.`);
		}
		const iv = Buffer.from(frame.iv, "base64url");
		const raw = Buffer.from(frame.ct, "base64url");
		if (iv.length !== IV_BYTES || raw.length < GCM_TAG_BYTES) {
			throw new E2eeCryptoError("bad_frame", "Malformed cipher frame.");
		}
		try {
			const decipher = createDecipheriv("aes-256-gcm", this.recvKey, iv);
			decipher.setAAD(aad(this.sessionId, this.peerId, this.localId, frame.seq));
			decipher.setAuthTag(raw.subarray(raw.length - GCM_TAG_BYTES));
			const plain = Buffer.concat([decipher.update(raw.subarray(0, raw.length - GCM_TAG_BYTES)), decipher.final()]);
			this.lastRecvSeq = frame.seq;
			return plain;
		} catch {
			throw new E2eeCryptoError("bad_ciphertext", "Cipher frame failed authentication.");
		}
	}

	decryptText(frame: CipherFrame): string {
		return this.decrypt(frame).toString("utf8");
	}
}

/** Builds the session for one side: the initiator sends with `i2rKey`, the responder with `r2iKey`. */
export function createSession(
	role: "initiator" | "responder",
	input: { sessionId: string; localId: string; peerId: string; keys: SessionKeys },
): E2eeSession {
	const initiator = role === "initiator";
	return new E2eeSession({
		sessionId: input.sessionId,
		localId: input.localId,
		peerId: input.peerId,
		sendKey: initiator ? input.keys.i2rKey : input.keys.r2iKey,
		recvKey: initiator ? input.keys.r2iKey : input.keys.i2rKey,
	});
}
