import { basename } from "node:path";
import { decodeText, normalizeMarkdown } from "./text.ts";
import { type ParseInput, type ParseOutput, Parser } from "./types.ts";

interface CalendarEntry {
	readonly kind: "VEVENT" | "VTODO" | "VJOURNAL";
	readonly sortKey: string;
	readonly summary?: string;
	readonly start?: string;
	readonly end?: string;
	readonly location?: string;
	readonly status?: string;
	readonly rrule?: string;
	readonly organizer?: string;
	readonly attendees: readonly string[];
	readonly alarms: readonly string[];
	readonly description?: string;
}

function unfoldIcsLines(raw: string): string[] {
	const normalized = raw.replace(/\r\n/gu, "\n").replace(/\r/gu, "\n");
	const lines: string[] = [];
	for (const line of normalized.split("\n")) {
		if ((line.startsWith(" ") || line.startsWith("\t")) && lines.length > 0) {
			lines[lines.length - 1] += line.slice(1);
		} else {
			lines.push(line);
		}
	}
	return lines;
}

function unescapeIcsText(value: string): string {
	return value.replace(/\\n/giu, "\n").replace(/\\,/gu, ",").replace(/\\;/gu, ";").replace(/\\\\/gu, "\\").trim();
}

function formatIcsDateTime(raw: string, params: string): { readonly display: string; readonly sortKey: string } {
	const trimmed = raw.trim();
	const tzMatch = /TZID=([^;:]+)/iu.exec(params);
	const tzSuffix = tzMatch?.[1] ? ` (${tzMatch[1]})` : trimmed.endsWith("Z") ? " UTC" : "";
	const dtMatch = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})?Z?$/u.exec(trimmed);
	if (dtMatch) {
		const [, y, m, d, hh, mm] = dtMatch;
		return { display: `${y}-${m}-${d} ${hh}:${mm}${tzSuffix}`, sortKey: `${y}-${m}-${d}T${hh}:${mm}` };
	}
	const dateMatch = /^(\d{4})(\d{2})(\d{2})$/u.exec(trimmed);
	if (dateMatch) {
		const [, y, m, d] = dateMatch;
		return { display: `${y}-${m}-${d}`, sortKey: `${y}-${m}-${d}T00:00` };
	}
	return { display: trimmed, sortKey: trimmed };
}

function formatPerson(raw: string, params: string): string {
	const value = raw.trim().replace(/^mailto:/iu, "");
	const cnMatch = /CN=(?:"([^"]+)"|([^;:]+))/iu.exec(params);
	const cn = (cnMatch?.[1] ?? cnMatch?.[2])?.trim();
	if (cn && value && cn.toLowerCase() !== value.toLowerCase()) return `${cn} <${value}>`;
	return cn || value;
}

function parseProperty(
	line: string,
): { readonly name: string; readonly params: string; readonly value: string } | undefined {
	// A quoted parameter (for example CN="Team: Lead") may contain a colon.
	let quoted = false;
	let colon = 0;
	for (; colon < line.length; colon++) {
		if (line[colon] === '"') quoted = !quoted;
		else if (!quoted && line[colon] === ":") break;
	}
	if (colon === 0 || colon === line.length) return undefined;
	const head = line.slice(0, colon);
	const value = line.slice(colon + 1);
	const semi = head.indexOf(";");
	const name = (semi === -1 ? head : head.slice(0, semi)).trim().toUpperCase();
	const params = semi === -1 ? "" : head.slice(semi + 1);
	return { name, params, value };
}

function parseIcsEntries(text: string): { readonly calendarName?: string; readonly entries: CalendarEntry[] } {
	const lines = unfoldIcsLines(text);
	let calendarName: string | undefined;
	const entries: CalendarEntry[] = [];

	let activeKind: CalendarEntry["kind"] | undefined;
	let inAlarm = false;
	let fields:
		| {
				summary?: string;
				start?: string;
				end?: string;
				sortKey: string;
				location?: string;
				status?: string;
				rrule?: string;
				organizer?: string;
				attendees: string[];
				alarms: string[];
				description?: string;
		  }
		| undefined;
	let alarmTrigger: string | undefined;
	let alarmDescription: string | undefined;

	for (const line of lines) {
		const prop = parseProperty(line);
		if (prop === undefined) continue;

		if (prop.name === "X-WR-CALNAME" && activeKind === undefined) {
			const name = unescapeIcsText(prop.value);
			if (name.length > 0) calendarName = name;
			continue;
		}
		if (prop.name === "BEGIN") {
			const block = prop.value.trim().toUpperCase();
			if (block === "VEVENT" || block === "VTODO" || block === "VJOURNAL") {
				activeKind = block;
				inAlarm = false;
				fields = { sortKey: "", attendees: [], alarms: [] };
			} else if (block === "VALARM" && activeKind !== undefined) {
				inAlarm = true;
				alarmTrigger = undefined;
				alarmDescription = undefined;
			}
			continue;
		}
		if (prop.name === "END") {
			const block = prop.value.trim().toUpperCase();
			if (block === "VALARM" && inAlarm) {
				const parts = [alarmTrigger, alarmDescription].filter((part): part is string => Boolean(part));
				if (parts.length > 0 && fields !== undefined) fields.alarms.push(parts.join(" — "));
				inAlarm = false;
				continue;
			}
			if (block === activeKind && fields !== undefined) {
				entries.push({
					kind: activeKind,
					sortKey: fields.sortKey,
					...(fields.summary ? { summary: fields.summary } : {}),
					...(fields.start ? { start: fields.start } : {}),
					...(fields.end ? { end: fields.end } : {}),
					...(fields.location ? { location: fields.location } : {}),
					...(fields.status ? { status: fields.status } : {}),
					...(fields.rrule ? { rrule: fields.rrule } : {}),
					...(fields.organizer ? { organizer: fields.organizer } : {}),
					attendees: fields.attendees,
					alarms: fields.alarms,
					...(fields.description ? { description: fields.description } : {}),
				});
				activeKind = undefined;
				fields = undefined;
				inAlarm = false;
			}
			continue;
		}
		if (fields === undefined) continue;

		if (inAlarm) {
			if (prop.name === "TRIGGER") alarmTrigger = prop.value.trim();
			else if (prop.name === "DESCRIPTION") alarmDescription = unescapeIcsText(prop.value);
			continue;
		}

		switch (prop.name) {
			case "SUMMARY":
				fields.summary = unescapeIcsText(prop.value);
				break;
			case "DTSTART": {
				const formatted = formatIcsDateTime(prop.value, prop.params);
				fields.start = formatted.display;
				fields.sortKey = formatted.sortKey;
				break;
			}
			case "DTEND":
			case "DUE": {
				const formatted = formatIcsDateTime(prop.value, prop.params);
				fields.end = formatted.display;
				if (fields.sortKey === "") fields.sortKey = formatted.sortKey;
				break;
			}
			case "LOCATION":
				fields.location = unescapeIcsText(prop.value);
				break;
			case "STATUS":
				fields.status = prop.value.trim();
				break;
			case "RRULE":
				fields.rrule = prop.value.trim();
				break;
			case "ORGANIZER":
				fields.organizer = formatPerson(prop.value, prop.params);
				break;
			case "ATTENDEE": {
				const attendee = formatPerson(prop.value, prop.params);
				if (attendee.length > 0) fields.attendees.push(attendee);
				break;
			}
			case "DESCRIPTION":
				fields.description = unescapeIcsText(prop.value);
				break;
		}
	}

	entries.sort((a, b) => a.sortKey.localeCompare(b.sortKey));
	return { ...(calendarName !== undefined ? { calendarName } : {}), entries };
}

function renderEntry(entry: CalendarEntry): string {
	const title = entry.summary || `(${entry.kind})`;
	const timeRange =
		entry.start && entry.end ? `${entry.start} – ${entry.end}` : (entry.start ?? entry.end ?? "unscheduled");
	const lines: string[] = [`## ${timeRange} | ${title}`];
	if (entry.kind !== "VEVENT") lines.push(`- Type: ${entry.kind}`);
	if (entry.location) lines.push(`- Location: ${entry.location}`);
	if (entry.status) lines.push(`- Status: ${entry.status}`);
	if (entry.rrule) lines.push(`- Recurrence: ${entry.rrule}`);
	if (entry.organizer) lines.push(`- Organizer: ${entry.organizer}`);
	if (entry.attendees.length > 0) lines.push(`- Attendees: ${entry.attendees.join(", ")}`);
	if (entry.alarms.length > 0) lines.push(`- Reminder: ${entry.alarms.join("; ")}`);
	if (entry.description) lines.push("", entry.description);
	return lines.join("\n");
}

export class IcsParser extends Parser {
	readonly name = "ics";
	override readonly version = "2";
	readonly extensions = [".ics"] as const;

	async parse(input: ParseInput): Promise<ParseOutput> {
		const raw = decodeText(input.bytes);
		const { calendarName, entries } = parseIcsEntries(raw);
		if (entries.length === 0) {
			return {
				markdown: normalizeMarkdown(raw),
				metadata: { parser: this.name, eventCount: 0 },
			};
		}
		const heading = calendarName ?? basename(input.virtualPath);
		const body = entries.map(renderEntry).join("\n\n");
		return {
			markdown: normalizeMarkdown(`# Calendar: ${heading}\n\n${body}`),
			metadata: { parser: this.name, eventCount: entries.length },
		};
	}
}
