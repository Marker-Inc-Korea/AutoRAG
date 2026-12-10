import { type CanvasClient, type CanvasCourse, errorText } from "./client.ts";

interface Assignment {
	id: number;
	name: string;
	submission_types: string[];
	due_at: string | null;
	lock_at?: string | null;
	description?: string;
	submission?: { workflow_state?: string; submitted_at?: string | null; excused?: boolean };
}

export function plainHtml(html: string): string {
	return html
		.replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1>/gi, " ")
		.replace(/<\/(?:p|li|div|tr)>|<br\s*\/?>/gi, "\n")
		.replace(/<[^>]*>/g, " ")
		.replace(/&nbsp;/gi, " ")
		.replace(/&amp;/gi, "&")
		.replace(/&lt;/gi, "<")
		.replace(/&gt;/gi, ">")
		.replace(/&quot;/gi, '"')
		.replace(/[ \t]+/g, " ")
		.trim();
}

export function kstWeek(now: number) {
	const day = 86400000;
	const offset = 9 * 3600000;
	const local = new Date(now + offset);
	const monday = Math.floor((now + offset) / day) * day - ((local.getUTCDay() + 6) % 7) * day - offset;
	return { start: monday, end: monday + 7 * day };
}

type AssignmentRange = "weekly" | "next_week" | "this_and_next_week" | "all_pending";

export function assignmentRange(query: string): AssignmentRange | undefined {
	const text = query.trim().toLowerCase();
	if (/^(weekly|next_week|this_and_next_week|all_pending)$/.test(text)) return text as AssignmentRange;
	const current = /이번\s*주|금주|this week/.test(text);
	const next = /다음\s*주|차주|next week/.test(text);
	const pending =
		/미제출|안\s*낸|안\s*내[ㄴ지]|안\s*한|제출하지\s*않|남은\s*과제|과제.*남았|pending assignments|unsubmitted|outstanding assignments/i.test(
			text,
		);
	if (!pending && !(/과제|assignments?/.test(text) && (current || next || /전체|모든|전부|총|all|due/.test(text))))
		return undefined;
	if (next) return current ? "this_and_next_week" : "next_week";
	if (current) return "weekly";
	return "all_pending";
}

export async function remaining(client: CanvasClient, ids: string[], now: number, range: AssignmentRange = "weekly") {
	const week = kstWeek(now);
	const nextEnd = week.end + 7 * 86400000;
	const start = range === "next_week" ? week.end : week.start;
	const end = range === "next_week" || range === "this_and_next_week" ? nextEnd : week.end;
	const all = range === "all_pending";
	const items = [];
	const issues: string[] = [];
	const groups: Record<string, number> = { overdue: 0, undated: 0 };
	const other = [];
	const uncertain = [];
	const checked: string[] = [];
	for (const id of ids) {
		const path = `/api/v1/courses/${id}`;
		try {
			const course = await client.get<CanvasCourse>(path);
			const seen = new Set<number>();
			for await (const a of client.list<Assignment>(
				`${path}/assignments?include[]=submission&override_assignment_dates=true`,
			)) {
				if (seen.has(a.id)) continue;
				seen.add(a.id);
				const external = a.submission_types.includes("external_tool");
				const online = a.submission_types.some((type) =>
					[
						"online_upload",
						"online_text_entry",
						"online_url",
						"media_recording",
						"student_annotation",
						"online_quiz",
						"discussion_topic",
					].includes(type),
				);
				if (!online && !external) continue;
				const s = a.submission;
				const url = `${client.origin}/courses/${id}/assignments/${a.id}`;
				if (s?.excused || s?.submitted_at || ["submitted", "pending_review"].includes(s?.workflow_state ?? ""))
					continue;
				const due = a.due_at;
				const at = due === null ? NaN : Date.parse(due);
				if (s?.workflow_state !== "unsubmitted" || (!online && external)) {
					if (all || due === null || !Number.isFinite(at) || at < end) {
						uncertain.push({ courseId: id, course: course.name, title: a.name, due, url, external });
						if (all || (due !== null && (!Number.isFinite(at) || at >= Math.max(start, now))))
							issues.push(`${url} submission state unconfirmed`);
					}
					continue;
				}
				const item = {
					courseId: id,
					course: course.name,
					id: a.id,
					title: a.name,
					due,
					lock: a.lock_at ?? null,
					status: "unsubmitted",
					url,
					submissionTypes: a.submission_types,
					requirements: plainHtml(a.description ?? ""),
				};
				if (due === null || at < now) {
					const category = due === null ? "undated" : "overdue";
					groups[category] = (groups[category] ?? 0) + 1;
					other.push({ ...item, category });
					if (all) items.push({ ...item, category });
				} else if (!Number.isFinite(at)) issues.push(`${url} invalid deadline`);
				else if (all || (at >= start && at < end))
					items.push({ ...item, category: at < week.end ? "this_week" : at < nextEnd ? "next_week" : "future" });
			}
			checked.push(id);
		} catch (error) {
			issues.push(`course ${id}: ${errorText(error)}`);
		}
	}
	items.sort((a, b) => (a.due ? Date.parse(a.due) : Infinity) - (b.due ? Date.parse(b.due) : Infinity));
	return {
		asOf: new Date(now).toISOString(),
		timeZone: "Asia/Seoul",
		range,
		window: all ? null : { start: new Date(start).toISOString(), endExclusive: new Date(end).toISOString() },
		weekStart: new Date(week.start).toISOString(),
		weekEndExclusive: new Date(week.end).toISOString(),
		selected: ids,
		checked,
		complete: issues.length === 0,
		total: issues.length === 0 ? items.length : null,
		displayed: items.length,
		items,
		groups,
		other,
		uncertain,
		issues,
	};
}
