import { statSync } from "node:fs";
import type { CrawlerHit } from "../../crawler-types.ts";
import { openReadOnlySqlite } from "../../grep.ts";

export interface NotcrawlPageTimes {
	readonly createdTime?: number;
	readonly lastEditedTime?: number;
}

const LOOKUP_BATCH = 500;

function positiveTime(value: unknown): number | undefined {
	const number = typeof value === "bigint" ? Number(value) : value;
	return typeof number === "number" && Number.isFinite(number) && number > 0 ? number : undefined;
}

function isFile(path: string): boolean {
	try {
		return statSync(path).isFile();
	} catch {
		return false;
	}
}

export function readNotcrawlPageTimes(dbPath: string, ids: readonly string[]): Map<string, NotcrawlPageTimes> {
	const times = new Map<string, NotcrawlPageTimes>();
	const unique = [...new Set(ids)];
	if (unique.length === 0 || !isFile(dbPath)) return times;
	const db = openReadOnlySqlite(dbPath);
	if (db === undefined) return times;
	try {
		for (let start = 0; start < unique.length; start += LOOKUP_BATCH) {
			const batch = unique.slice(start, start + LOOKUP_BATCH);
			const rows = db
				.prepare(
					`SELECT id, created_time, last_edited_time FROM pages WHERE id IN (${batch.map(() => "?").join(",")})`,
				)
				.all(...batch) as { id: unknown; created_time: unknown; last_edited_time: unknown }[];
			for (const row of rows) {
				if (typeof row.id !== "string") continue;
				const createdTime = positiveTime(row.created_time);
				const lastEditedTime = positiveTime(row.last_edited_time);
				times.set(row.id, {
					...(createdTime === undefined ? {} : { createdTime }),
					...(lastEditedTime === undefined ? {} : { lastEditedTime }),
				});
			}
		}
	} catch {
		return times;
	} finally {
		db.close();
	}
	return times;
}

export function notionHitDates(
	createdTime: number | undefined,
	lastEditedTime: number | undefined,
): {
	readonly publishedAt?: number;
	readonly metadata: Readonly<Record<string, string>>;
} {
	const publishedAt = createdTime ?? lastEditedTime;
	return {
		...(publishedAt === undefined ? {} : { publishedAt }),
		metadata: {
			...(createdTime === undefined ? {} : { createdTime: new Date(createdTime).toISOString() }),
			...(lastEditedTime === undefined ? {} : { lastEditedTime: new Date(lastEditedTime).toISOString() }),
		},
	};
}

export function withNotcrawlPageTimes(hit: CrawlerHit, times: NotcrawlPageTimes | undefined): CrawlerHit {
	if (times === undefined) return hit;
	const dates = notionHitDates(times.createdTime, times.lastEditedTime);
	return {
		...hit,
		...(dates.publishedAt === undefined ? {} : { publishedAt: dates.publishedAt }),
		metadata: { ...hit.metadata, ...dates.metadata },
	};
}
