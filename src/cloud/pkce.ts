import { createHash, randomBytes } from "node:crypto";

export function base64UrlEncode(bytes: Uint8Array): string {
	return Buffer.from(bytes).toString("base64url");
}

export function createCodeChallenge(verifier: string): string {
	return base64UrlEncode(createHash("sha256").update(verifier, "ascii").digest());
}

export function createCodeVerifier(byteLength = 32): string {
	return base64UrlEncode(randomBytes(byteLength));
}

export function createState(byteLength = 24): string {
	return base64UrlEncode(randomBytes(byteLength));
}

export interface PkcePair {
	verifier: string;
	challenge: string;
}

export function createPkcePair(byteLength = 32): PkcePair {
	const verifier = createCodeVerifier(byteLength);
	return { verifier, challenge: createCodeChallenge(verifier) };
}
