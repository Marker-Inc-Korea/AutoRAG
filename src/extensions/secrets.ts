import { osSecretStore } from "../messaging/gmail/secret-store.ts";
import type { SecretStore } from "../messaging/types.ts";

export const EXTENSION_SECRET_SERVICE_PREFIX = "autorag-extension:";

export function extensionSecretService(extensionId: string): string {
	return `${EXTENSION_SECRET_SERVICE_PREFIX}${extensionId}`;
}

export function extensionSecretEnvVar(secretKey: string): string {
	return `AUTORAG_EXT_SECRET_${secretKey.toUpperCase()}`;
}

export interface ExtensionSecretManager {
	get(extensionId: string, secretKey: string): Promise<string | undefined>;
	set(extensionId: string, secretKey: string, value: string): Promise<void>;
	delete(extensionId: string, secretKey: string): Promise<void>;
	deleteAll(extensionId: string, secretKeys: readonly string[]): Promise<void>;
	has(extensionId: string, secretKey: string): Promise<boolean>;
	resolveEnv(
		extensionId: string,
		declaredSecretKeys: readonly string[],
		fallbackEnv?: NodeJS.ProcessEnv,
	): Promise<{ readonly env: Record<string, string>; readonly missing: readonly string[] }>;
}

export function createExtensionSecretManager(store: SecretStore = osSecretStore()): ExtensionSecretManager {
	return {
		async get(extensionId, secretKey) {
			return store.get(extensionSecretService(extensionId), secretKey);
		},
		async set(extensionId, secretKey, value) {
			await store.set(extensionSecretService(extensionId), secretKey, value);
		},
		async delete(extensionId, secretKey) {
			await store.delete(extensionSecretService(extensionId), secretKey);
		},
		async deleteAll(extensionId, secretKeys) {
			const service = extensionSecretService(extensionId);
			await Promise.all(secretKeys.map((key) => store.delete(service, key).catch(() => undefined)));
		},
		async has(extensionId, secretKey) {
			const value = await store.get(extensionSecretService(extensionId), secretKey);
			return value !== undefined && value.length > 0;
		},
		async resolveEnv(extensionId, declaredSecretKeys, fallbackEnv) {
			const env: Record<string, string> = {};
			const missing: string[] = [];
			const service = extensionSecretService(extensionId);
			for (const key of declaredSecretKeys) {
				let value: string | undefined;
				try {
					value = await store.get(service, key);
				} catch {
					value = undefined;
				}
				if ((value === undefined || value.length === 0) && fallbackEnv !== undefined) {
					const envCandidate = fallbackEnv[extensionSecretEnvVar(key)] ?? fallbackEnv[key];
					if (typeof envCandidate === "string" && envCandidate.length > 0) {
						value = envCandidate;
					}
				}
				if (value !== undefined && value.length > 0) {
					env[extensionSecretEnvVar(key)] = value;
					env[key] = value;
				} else {
					missing.push(key);
				}
			}
			return { env, missing };
		},
	};
}

export function createMemorySecretStore(): SecretStore {
	const map = new Map<string, string>();
	const keyOf = (service: string, account: string): string => `${service}\0${account}`;
	return {
		async get(service, account) {
			return map.get(keyOf(service, account));
		},
		async set(service, account, value) {
			map.set(keyOf(service, account), value);
		},
		async delete(service, account) {
			map.delete(keyOf(service, account));
		},
	};
}
