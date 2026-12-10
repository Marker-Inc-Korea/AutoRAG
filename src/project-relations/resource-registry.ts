import { randomUUID } from "node:crypto";
import { posix, win32 } from "node:path";
import { z } from "zod";
import type { RegisterResourceInput } from "./ports.ts";
import type { Resource } from "./types.ts";

export function isLocalLocator(locator: string): boolean {
	if (locator.includes("\0")) return false;
	if (/^(?:[a-z]:[\\/]|\\\\[^\\/]+[\\/][^\\/]+[\\/])/iu.test(locator)) {
		return win32.resolve(locator) === locator;
	}
	return !locator.startsWith("//") && posix.isAbsolute(locator) && posix.resolve(locator) === locator;
}

export const versionSchema = z
	.string()
	.length(64)
	.regex(/^[0-9a-f]{64}$/u);

const registrationFields = {
	sourceKind: z.enum(["eml", "kakao_txt", "document"]),
	locator: z.string().refine(isLocalLocator, "Expected a lexically resolved absolute local locator"),
	contentVersion: versionSchema,
};

const registrationSchema = z.strictObject(registrationFields);
export const resourceSchema = z.strictObject({ ...registrationFields, resourceId: z.string().min(1) });

export function registerLocalResource(resources: Resource[], input: RegisterResourceInput): Resource {
	const registration = registrationSchema.parse(input);
	const index = resources.findIndex((resource) => resource.locator === registration.locator);
	const previous = resources[index];
	if (previous === undefined) {
		const resource = { resourceId: randomUUID(), ...registration };
		resources.push(resource);
		return resource;
	}
	if (previous.sourceKind !== registration.sourceKind) {
		throw new Error(
			"Conflicting source kinds for " +
				registration.locator +
				": " +
				previous.sourceKind +
				" and " +
				registration.sourceKind,
		);
	}
	if (previous.contentVersion === registration.contentVersion) return previous;
	const resource = { ...previous, contentVersion: registration.contentVersion };
	resources[index] = resource;
	return resource;
}
