/**
 * Best-effort, strictly read-only macOS Contacts (AddressBook) lookup so 1:1 iMessage/SMS chats
 * and senders display human names instead of bare phone numbers when AddressBook is readable.
 *
 * Failures (missing DB, TCC permission denied, unknown schema) silently degrade to an empty map
 * so indexing `chat.db` never depends on Contacts access.
 */

import { accessSync, constants, readdirSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { join, sep } from "node:path";
import { DatabaseSync } from "node:sqlite";

export interface ContactLookup {
	resolve(handleId: string | null | undefined): string | undefined;
}

const EMPTY_LOOKUP: ContactLookup = { resolve: () => undefined };

function expandHome(path: string, home: string): string {
	if (path === "~") return home;
	return path.startsWith("~/") || (sep === "\\" && path.startsWith("~\\")) ? join(home, path.slice(2)) : path;
}

function normalizeEmail(value: string): string {
	return value.trim().toLowerCase();
}

function digitsOnly(value: string): string {
	return value.replace(/\D/gu, "");
}

function phoneKeys(value: string): string[] {
	const digits = digitsOnly(value);
	if (digits.length < 7) return [];
	const keys = [digits];
	// Suffix keys reconcile E.164 (+821098765432, +14155550199) with local formats (010-9876-5432, 415-555-0199).
	if (digits.length > 10) keys.push(digits.slice(-10));
	if (digits.length > 8) keys.push(digits.slice(-8));
	return keys;
}

function discoverAddressBookDbs(contactsDbPath: string | false | undefined, home: string): string[] {
	if (contactsDbPath === false) return [];
	if (typeof contactsDbPath === "string" && contactsDbPath.length > 0) {
		return [expandHome(contactsDbPath, home)];
	}
	const root = join(home, "Library", "Application Support", "AddressBook");
	const candidates: string[] = [join(root, "AddressBook-v22.abcddb")];
	const sourcesDir = join(root, "Sources");
	try {
		for (const entry of readdirSync(sourcesDir, { withFileTypes: true })) {
			if (!entry.isDirectory()) continue;
			candidates.push(join(sourcesDir, entry.name, "AddressBook-v22.abcddb"));
		}
	} catch {
		// Sources dir absent or TCC-protected; ignore.
	}
	return candidates;
}

function openReadOnly(dbPath: string): DatabaseSync | undefined {
	try {
		accessSync(dbPath, constants.R_OK);
		if (!statSync(dbPath).isFile()) return undefined;
	} catch {
		return undefined;
	}
	let roDb: DatabaseSync | undefined;
	try {
		roDb = new DatabaseSync(dbPath, { readOnly: true });
		roDb.exec("pragma query_only = on");
		roDb.prepare("select 1 from sqlite_master limit 1").all();
		return roDb;
	} catch {
		roDb?.close();
		try {
			const db = new DatabaseSync(dbPath);
			db.exec("pragma query_only = on");
			return db;
		} catch {
			return undefined;
		}
	}
}

function formatName(first: unknown, last: unknown, org: unknown): string | undefined {
	const parts = [first, last]
		.filter((part): part is string => typeof part === "string" && part.trim().length > 0)
		.map((part) => part.trim());
	if (parts.length > 0) return parts.join(" ");
	if (typeof org === "string" && org.trim().length > 0) return org.trim();
	return undefined;
}

export function loadMacContacts(contactsDbPath: string | false | undefined, home: string = homedir()): ContactLookup {
	const paths = discoverAddressBookDbs(contactsDbPath, home);
	if (paths.length === 0) return EMPTY_LOOKUP;

	const byEmail = new Map<string, string>();
	const byPhone = new Map<string, string>();

	for (const dbPath of paths) {
		const db = openReadOnly(dbPath);
		if (db === undefined) continue;
		try {
			db.exec("pragma query_only = on");
			const phones = db
				.prepare(
					`select r.ZFIRSTNAME as first, r.ZLASTNAME as last, r.ZORGANIZATION as org, p.ZFULLNUMBER as phone
					from ZABCDPHONENUMBER p
					join ZABCDRECORD r on r.Z_PK = p.ZOWNER
					where p.ZFULLNUMBER is not null`,
				)
				.all() as Record<string, unknown>[];
			for (const row of phones) {
				const name = formatName(row.first, row.last, row.org);
				if (name === undefined || typeof row.phone !== "string") continue;
				for (const key of phoneKeys(row.phone)) {
					if (!byPhone.has(key)) byPhone.set(key, name);
				}
			}
			const emails = db
				.prepare(
					`select r.ZFIRSTNAME as first, r.ZLASTNAME as last, r.ZORGANIZATION as org,
						coalesce(nullif(e.ZADDRESSNORMALIZED, ''), e.ZADDRESS) as email
					from ZABCDEMAILADDRESS e
					join ZABCDRECORD r on r.Z_PK = e.ZOWNER
					where email is not null`,
				)
				.all() as Record<string, unknown>[];
			for (const row of emails) {
				const name = formatName(row.first, row.last, row.org);
				if (name === undefined || typeof row.email !== "string") continue;
				const key = normalizeEmail(row.email);
				if (key.length > 0 && !byEmail.has(key)) byEmail.set(key, name);
			}
		} catch {
			// Ignore schema or read errors on individual AddressBook sources.
		} finally {
			db.close();
		}
	}

	if (byEmail.size === 0 && byPhone.size === 0) return EMPTY_LOOKUP;

	return {
		resolve(handleId: string | null | undefined): string | undefined {
			if (typeof handleId !== "string" || handleId.trim().length === 0) return undefined;
			if (handleId.includes("@")) {
				return byEmail.get(normalizeEmail(handleId));
			}
			for (const key of phoneKeys(handleId)) {
				const hit = byPhone.get(key);
				if (hit !== undefined) return hit;
			}
			return undefined;
		},
	};
}
