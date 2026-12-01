import { describe, expect, it } from "vitest";
import {
	ackTranscript,
	createSession,
	deriveSessionKeys,
	E2eeCryptoError,
	E2eeSession,
	fingerprint,
	generateEphemeralKeyPair,
	generateIdentityKeyPair,
	initTranscript,
	randomNonce,
	signTranscript,
	verifyTranscript,
} from "../../src/relay/crypto.ts";

function handshake() {
	const sessionId = "session-1";
	const initiatorId = "device-a";
	const responderId = "device-b";
	const initEph = generateEphemeralKeyPair();
	const ackEph = generateEphemeralKeyPair();
	const initNonce = randomNonce();
	const ackNonce = randomNonce();
	const base = { sessionId, initNonce, ackNonce, initiatorId, responderId };
	const initKeys = deriveSessionKeys({ ...base, myEphPriv: initEph.privateKey, peerEphPub: ackEph.publicKey });
	const ackKeys = deriveSessionKeys({ ...base, myEphPriv: ackEph.privateKey, peerEphPub: initEph.publicKey });
	const ids = { sessionId, localId: initiatorId, peerId: responderId };
	return {
		initiator: createSession("initiator", { ...ids, keys: initKeys }),
		responder: createSession("responder", { sessionId, localId: responderId, peerId: initiatorId, keys: ackKeys }),
		initKeys,
		ackKeys,
	};
}

describe("relay crypto", () => {
	it("generates base64url DER key pairs and a stable fingerprint", () => {
		const id = generateIdentityKeyPair();
		const eph = generateEphemeralKeyPair();
		expect(id.publicKey).toMatch(/^[A-Za-z0-9_-]+$/);
		expect(Buffer.from(id.privateKey, "base64url").length).toBeGreaterThan(30);
		expect(eph.publicKey).not.toBe(id.publicKey);
		expect(fingerprint(id.publicKey)).toBe(fingerprint(id.publicKey));
		expect(fingerprint(id.publicKey)).toMatch(/^[0-9a-f]{64}$/);
		expect(fingerprint(generateIdentityKeyPair().publicKey)).not.toBe(fingerprint(id.publicKey));
	});

	it("signs and verifies init and ack transcripts, and builds the documented strings", () => {
		const id = generateIdentityKeyPair();
		const init = { sessionId: "s", from: "a", to: "b", ephPub: "E1", nonce: "N1" };
		expect(initTranscript(init)).toBe("dazzi-e2ee-v1|init|s|a|b|E1|N1");
		const ack = { sessionId: "s", from: "b", to: "a", initEphPub: "E1", ephPub: "E2", initNonce: "N1", nonce: "N2" };
		expect(ackTranscript(ack)).toBe("dazzi-e2ee-v1|ack|s|b|a|E1|E2|N1|N2");
		const sig = signTranscript(initTranscript(init), id.privateKey);
		expect(() => verifyTranscript(initTranscript(init), sig, id.publicKey)).not.toThrow();
		const ackSig = signTranscript(ackTranscript(ack), id.privateKey);
		expect(() => verifyTranscript(ackTranscript(ack), ackSig, id.publicKey)).not.toThrow();
	});

	it("rejects a signature from the wrong identity or over a tampered transcript", () => {
		const signer = generateIdentityKeyPair();
		const impostor = generateIdentityKeyPair();
		const transcript = initTranscript({ sessionId: "s", from: "a", to: "b", ephPub: "E1", nonce: "N1" });
		const sig = signTranscript(transcript, signer.privateKey);
		for (const attempt of [
			() => verifyTranscript(transcript, sig, impostor.publicKey),
			() => verifyTranscript(`${transcript}x`, sig, signer.publicKey),
			() => verifyTranscript(transcript, "not-a-signature", "not-a-key"),
		]) {
			expect(attempt).toThrow(E2eeCryptoError);
			try {
				attempt();
			} catch (error) {
				expect((error as E2eeCryptoError).code).toBe("bad_signature");
			}
		}
	});

	it("derives mirrored 32-byte directional keys on both sides", () => {
		const { initKeys, ackKeys } = handshake();
		expect(initKeys.i2rKey).toHaveLength(32);
		expect(initKeys.r2iKey).toHaveLength(32);
		expect(initKeys.i2rKey.equals(ackKeys.i2rKey)).toBe(true);
		expect(initKeys.r2iKey.equals(ackKeys.r2iKey)).toBe(true);
		expect(initKeys.i2rKey.equals(initKeys.r2iKey)).toBe(false);
	});

	it("encrypts and decrypts in both directions with monotonic sequence numbers", () => {
		const { initiator, responder } = handshake();
		const first = initiator.encrypt("안녕 hello");
		const second = initiator.encrypt(new Uint8Array([1, 2, 3]));
		expect([first.seq, second.seq]).toEqual([1, 2]);
		expect(responder.decryptText(first)).toBe("안녕 hello");
		expect([...responder.decrypt(second)]).toEqual([1, 2, 3]);
		const reply = responder.encrypt("pong");
		expect(initiator.decryptText(reply)).toBe("pong");
		expect(first.ct).not.toContain("hello");
	});

	it("rejects tampered ciphertext", () => {
		const { initiator, responder } = handshake();
		const frame = initiator.encrypt("secret");
		const raw = Buffer.from(frame.ct, "base64url");
		raw[0] = (raw[0] ?? 0) ^ 0xff;
		expect(() => responder.decrypt({ ...frame, ct: raw.toString("base64url") })).toThrow(E2eeCryptoError);
	});

	it("rejects frames whose AAD (sequence, session, or direction) was altered", () => {
		const { initiator, responder } = handshake();
		const frame = initiator.encrypt("secret");
		expect(() => responder.decrypt({ ...frame, seq: frame.seq + 1 })).toThrow(/authentication/);
		expect(() => initiator.decrypt(frame)).toThrow(E2eeCryptoError);
		const other = new E2eeSession({
			sessionId: "other-session",
			localId: "device-b",
			peerId: "device-a",
			sendKey: Buffer.alloc(32),
			recvKey: handshake().initKeys.i2rKey,
		});
		expect(() => other.decrypt(frame)).toThrow(E2eeCryptoError);
		expect(responder.decryptText(frame)).toBe("secret");
	});

	it("rejects replayed and out-of-order sequence numbers", () => {
		const { initiator, responder } = handshake();
		const one = initiator.encrypt("one");
		const two = initiator.encrypt("two");
		expect(responder.decryptText(two)).toBe("two");
		for (const stale of [one, two]) {
			try {
				responder.decrypt(stale);
				expect.unreachable();
			} catch (error) {
				expect((error as E2eeCryptoError).code).toBe("replay");
			}
		}
	});
});
