import { randomUUID } from "node:crypto";
import {
	type AckTranscript,
	ackTranscript,
	createSession,
	deriveSessionKeys,
	type E2eeSession,
	generateEphemeralKeyPair,
	type InitTranscript,
	initTranscript,
	type KeyPair,
	randomNonce,
	signTranscript,
	verifyTranscript,
} from "./crypto.ts";
import type { RelayPeer, RelayWire } from "./protocol.ts";

export type InitMessage = Extract<RelayWire, { type: "handshake_init" }>;
export type AckMessage = Extract<RelayWire, { type: "handshake_ack" }>;

export interface LocalIdentity {
	readonly deviceId: string;
	readonly identity: KeyPair;
}

export interface InitiatorState {
	readonly sessionId: string;
	readonly ephPriv: string;
	readonly ephPub: string;
	readonly nonce: string;
}

export function beginHandshake(self: LocalIdentity, peerId: string): { state: InitiatorState; message: InitMessage } {
	const eph = generateEphemeralKeyPair();
	const state = { sessionId: randomUUID(), ephPriv: eph.privateKey, ephPub: eph.publicKey, nonce: randomNonce() };
	const transcript: InitTranscript = {
		sessionId: state.sessionId,
		from: self.deviceId,
		to: peerId,
		ephPub: state.ephPub,
		nonce: state.nonce,
	};
	const sig = signTranscript(initTranscript(transcript), self.identity.privateKey);
	return { state, message: { type: "handshake_init", ...transcript, sig } };
}

/** Verifies the initiator's signature, then derives the responder session and the signed ack. */
export function acceptHandshake(
	self: LocalIdentity,
	peer: RelayPeer,
	init: InitMessage,
): { session: E2eeSession; ack: AckMessage } {
	if (init.to !== self.deviceId) throw new Error("Handshake addressed to another device.");
	verifyTranscript(initTranscript(init), init.sig, peer.idPub);
	const eph = generateEphemeralKeyPair();
	const nonce = randomNonce();
	const keys = deriveSessionKeys({
		myEphPriv: eph.privateKey,
		peerEphPub: init.ephPub,
		initNonce: init.nonce,
		ackNonce: nonce,
		sessionId: init.sessionId,
		initiatorId: init.from,
		responderId: self.deviceId,
	});
	const session = createSession("responder", {
		sessionId: init.sessionId,
		localId: self.deviceId,
		peerId: init.from,
		keys,
	});
	const transcript: AckTranscript = {
		sessionId: init.sessionId,
		from: self.deviceId,
		to: init.from,
		initEphPub: init.ephPub,
		ephPub: eph.publicKey,
		initNonce: init.nonce,
		nonce,
	};
	const sig = signTranscript(ackTranscript(transcript), self.identity.privateKey);
	return { session, ack: { type: "handshake_ack", ...transcript, sig } };
}

/** Verifies the responder's signature and that the ack answers our init, then derives the initiator session. */
export function finishHandshake(
	self: LocalIdentity,
	peer: RelayPeer,
	state: InitiatorState,
	ack: AckMessage,
): E2eeSession {
	if (ack.initEphPub !== state.ephPub || ack.initNonce !== state.nonce) {
		throw new Error("Handshake ack does not match the init.");
	}
	verifyTranscript(ackTranscript(ack), ack.sig, peer.idPub);
	const keys = deriveSessionKeys({
		myEphPriv: state.ephPriv,
		peerEphPub: ack.ephPub,
		initNonce: state.nonce,
		ackNonce: ack.nonce,
		sessionId: state.sessionId,
		initiatorId: self.deviceId,
		responderId: ack.from,
	});
	return createSession("initiator", { sessionId: state.sessionId, localId: self.deviceId, peerId: ack.from, keys });
}
