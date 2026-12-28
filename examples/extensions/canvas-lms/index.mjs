import { readFileSync } from "node:fs";

function readRequest() {
	const raw = readFileSync(0, "utf8").trim();
	if (raw.length === 0) return { op: "healthcheck", config: {} };
	return JSON.parse(raw);
}

function writeResponse(payload) {
	process.stdout.write(`${JSON.stringify(payload)}\n`);
}

function stripHtml(html) {
	if (typeof html !== "string" || html.length === 0) return "";
	return html
		.replace(/<script[\s\S]*?<\/script>/giu, " ")
		.replace(/<style[\s\S]*?<\/style>/giu, " ")
		.replace(/<br\s*\/?>/giu, "\n")
		.replace(/<\/(?:p|div|li|tr|h[1-6])>/giu, "\n")
		.replace(/<[^>]+>/gu, " ")
		.replace(/&nbsp;/giu, " ")
		.replace(/&amp;/giu, "&")
		.replace(/&lt;/giu, "<")
		.replace(/&gt;/giu, ">")
		.replace(/&quot;/giu, '"')
		.replace(/\n{3,}/gu, "\n\n")
		.replace(/[ \t]{2,}/gu, " ")
		.trim();
}

function resolveOrigin(baseUrl) {
	if (typeof baseUrl !== "string" || baseUrl.trim().length === 0) return null;
	try {
		const parsed = new URL(baseUrl.trim());
		if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
		return parsed.origin;
	} catch {
		return null;
	}
}

function resolveToken() {
	const token = process.env.AUTORAG_EXT_SECRET_CANVAS_API_TOKEN || process.env.CANVAS_API_TOKEN || "";
	return token.trim();
}

function statusToFailureReason(status) {
	if (status === 401) return "auth";
	if (status === 403) return "permission";
	if (status === 429) return "rate-limited";
	if (status >= 500) return "unavailable";
	return "api-error";
}

async function canvasGet(origin, token, path) {
	const url = `${origin}${path}`;
	const res = await fetch(url, {
		headers: {
			Authorization: `Bearer ${token}`,
			Accept: "application/json",
		},
	});
	if (!res.ok) {
		const body = await res.text().catch(() => "");
		return {
			ok: false,
			status: res.status,
			reason: statusToFailureReason(res.status),
			message: `Canvas API ${res.status} on ${path}: ${body.slice(0, 200)}`,
		};
	}
	const data = await res.json();
	return { ok: true, data };
}

function parseEpoch(raw) {
	if (typeof raw !== "string" || raw.length === 0) return undefined;
	const ms = Date.parse(raw);
	return Number.isFinite(ms) ? ms : undefined;
}

async function listCourses(origin, token, courseIds) {
	if (Array.isArray(courseIds) && courseIds.length > 0) {
		const courses = [];
		const warnings = [];
		for (const rawId of courseIds) {
			const id = String(rawId).trim();
			if (!id) continue;
			const res = await canvasGet(origin, token, `/api/v1/courses/${encodeURIComponent(id)}?include[]=syllabus_body`);
			if (res.ok && res.data && typeof res.data === "object") courses.push(res.data);
			else warnings.push(res.message);
		}
		return { ok: true, courses, warnings };
	}
	const res = await canvasGet(origin, token, "/api/v1/courses?enrollment_state=active&include[]=syllabus_body&per_page=100");
	if (!res.ok) return res;
	return { ok: true, courses: Array.isArray(res.data) ? res.data : [], warnings: [] };
}

async function handleHealthcheck(config) {
	const origin = resolveOrigin(config.baseUrl);
	if (origin === null) {
		writeResponse({ ok: false, reason: "not-configured", message: "Set config.baseUrl to your Canvas LMS URL." });
		return;
	}
	const token = resolveToken();
	if (token.length === 0) {
		writeResponse({ ok: false, reason: "auth", message: "Missing CANVAS_API_TOKEN secret." });
		return;
	}
	const profile = await canvasGet(origin, token, "/api/v1/users/self/profile");
	if (!profile.ok) {
		writeResponse({ ok: false, reason: profile.reason, message: profile.message });
		return;
	}
	const name = profile.data?.name || profile.data?.login_id || "authenticated user";
	writeResponse({ ok: true, message: `Connected to ${origin} as ${name}` });
}

async function handleFetch(config) {
	const origin = resolveOrigin(config.baseUrl);
	if (origin === null) {
		writeResponse({ ok: false, reason: "not-configured", message: "Set config.baseUrl to your Canvas LMS URL." });
		return;
	}
	const token = resolveToken();
	if (token.length === 0) {
		writeResponse({ ok: false, reason: "auth", message: "Missing CANVAS_API_TOKEN secret." });
		return;
	}

	const listed = await listCourses(origin, token, config.courseIds);
	if (!listed.ok) {
		writeResponse({ ok: false, reason: listed.reason, message: listed.message });
		return;
	}

	const includeSyllabi = config.includeSyllabi !== false;
	const includeAnnouncements = config.includeAnnouncements !== false;
	const documents = [];
	const warnings = [...(listed.warnings ?? [])];

	for (const course of listed.courses) {
		const courseId = String(course.id ?? "");
		if (!courseId) continue;
		const courseName = String(course.name ?? `Course ${courseId}`);
		const courseCode = typeof course.course_code === "string" ? course.course_code : courseId;
		const courseUrl = `${origin}/courses/${courseId}`;

		if (includeSyllabi && typeof course.syllabus_body === "string" && course.syllabus_body.trim().length > 0) {
			const text = stripHtml(course.syllabus_body);
			if (text.length > 0) {
				documents.push({
					docId: `course-${courseId}-syllabus`,
					hierarchy: ["courses", courseCode, "syllabus"],
					title: `${courseName} — Syllabus`,
					content: `# ${courseName} (${courseCode}) Syllabus\n\n${text}`,
					metadata: {
						kind: "syllabus",
						courseId,
						courseCode,
						courseName,
						url: `${courseUrl}/assignments/syllabus`,
					},
				});
			}
		}

		const assignmentsRes = await canvasGet(
			origin,
			token,
			`/api/v1/courses/${encodeURIComponent(courseId)}/assignments?include[]=submission&per_page=100`,
		);
		if (assignmentsRes.ok && Array.isArray(assignmentsRes.data)) {
			for (const assignment of assignmentsRes.data) {
				const aid = String(assignment.id ?? "");
				if (!aid) continue;
				const title = String(assignment.name ?? `Assignment ${aid}`);
				const dueAt = typeof assignment.due_at === "string" ? assignment.due_at : null;
				const points = typeof assignment.points_possible === "number" ? assignment.points_possible : null;
				const state = assignment.submission?.workflow_state ?? "unsubmitted";
				const desc = stripHtml(assignment.description ?? "");
				const lines = [
					`# ${title}`,
					`Course: ${courseName} (${courseCode})`,
					dueAt ? `Due: ${dueAt}` : "Due: none",
					points !== null ? `Points: ${points}` : "",
					`Submission Status: ${state}`,
					desc ? `\n${desc}` : "",
				].filter((line) => line.length > 0);
				documents.push({
					docId: `course-${courseId}-assignment-${aid}`,
					hierarchy: ["courses", courseCode, "assignments", aid],
					title: `${courseCode}: ${title}`,
					content: lines.join("\n"),
					publishedAt: parseEpoch(assignment.updated_at ?? assignment.created_at ?? dueAt),
					metadata: {
						kind: "assignment",
						courseId,
						courseCode,
						courseName,
						assignmentId: aid,
						dueAt,
						submissionState: state,
						url: typeof assignment.html_url === "string" ? assignment.html_url : `${courseUrl}/assignments/${aid}`,
					},
				});
			}
		} else if (!assignmentsRes.ok) {
			warnings.push(assignmentsRes.message);
		}

		if (includeAnnouncements) {
			const annRes = await canvasGet(
				origin,
				token,
				`/api/v1/courses/${encodeURIComponent(courseId)}/discussion_topics?only_announcements=true&per_page=50`,
			);
			if (annRes.ok && Array.isArray(annRes.data)) {
				for (const notice of annRes.data) {
					const nid = String(notice.id ?? "");
					if (!nid) continue;
					const title = String(notice.title ?? `Announcement ${nid}`);
					const body = stripHtml(notice.message ?? "");
					documents.push({
						docId: `course-${courseId}-announcement-${nid}`,
						hierarchy: ["courses", courseCode, "announcements", nid],
						title: `${courseCode}: ${title}`,
						content: `# ${title}\nCourse: ${courseName} (${courseCode})\nPosted: ${notice.posted_at ?? "unknown"}\n\n${body}`,
						publishedAt: parseEpoch(notice.posted_at),
						metadata: {
							kind: "announcement",
							courseId,
							courseCode,
							courseName,
							url: typeof notice.html_url === "string" ? notice.html_url : `${courseUrl}/discussion_topics/${nid}`,
						},
					});
				}
			} else if (!annRes.ok) {
				warnings.push(annRes.message);
			}
		}
	}

	writeResponse({
		ok: true,
		changed: true,
		documents,
		...(warnings.length > 0 ? { warnings } : {}),
	});
}

async function handleSearchFilters(config) {
	const origin = resolveOrigin(config.baseUrl);
	const token = resolveToken();
	if (origin === null || token.length === 0) {
		writeResponse({ ok: true, filters: [] });
		return;
	}
	const listed = await listCourses(origin, token, config.courseIds);
	if (!listed.ok) {
		writeResponse({ ok: true, filters: [] });
		return;
	}
	writeResponse({
		ok: true,
		filters: [
			{
				name: "course",
				description: "Narrow search to a Canvas course scope",
				values: listed.courses.map((c) => ({
					id: `/canvas-lms/default/courses/${c.course_code ?? c.id}`,
					detail: String(c.name ?? c.id),
				})),
			},
		],
	});
}

async function handlePreview(config, params) {
	const origin = resolveOrigin(config.baseUrl);
	const source = typeof params?.source === "string" ? params.source : "";
	if (origin === null || source.length === 0) {
		writeResponse({ ok: true, preview: null });
		return;
	}
	const url = `${origin}`;
	writeResponse({
		ok: true,
		preview: {
			kind: "web",
			title: `Canvas LMS (${source})`,
			url,
			domain: new URL(origin).hostname,
			excerpt: `Canvas LMS resource ${source}`,
		},
	});
}

async function handleOptions(config, params) {
	const field = typeof params?.field === "string" ? params.field.trim() : "";
	if (field !== "courseIds") {
		writeResponse({ ok: false, reason: "invalid-data", message: `Unsupported options field: ${field}` });
		return;
	}
	const origin = resolveOrigin(config.baseUrl);
	if (origin === null) {
		writeResponse({ ok: false, reason: "not-configured", message: "Set config.baseUrl to your Canvas LMS URL first." });
		return;
	}
	const token = resolveToken();
	if (token.length === 0) {
		writeResponse({ ok: false, reason: "auth", message: "Save CANVAS_API_TOKEN first." });
		return;
	}
	const res = await canvasGet(origin, token, "/api/v1/courses?enrollment_state=active&per_page=100");
	if (!res.ok) {
		writeResponse({ ok: false, reason: res.reason, message: res.message });
		return;
	}
	const courses = Array.isArray(res.data) ? res.data : [];
	writeResponse({
		ok: true,
		options: courses
			.filter((course) => course && course.id !== undefined && course.id !== null)
			.map((course) => ({
				value: String(course.id),
				label: String(course.name ?? `Course ${course.id}`),
				...(typeof course.course_code === "string" && course.course_code.trim().length > 0
					? { description: course.course_code.trim() }
					: {}),
			})),
	});
}

try {
	const req = readRequest();
	const config = req.config && typeof req.config === "object" ? req.config : {};
	if (req.op === "healthcheck") await handleHealthcheck(config);
	else if (req.op === "fetch") await handleFetch(config);
	else if (req.op === "searchFilters") await handleSearchFilters(config);
	else if (req.op === "preview") await handlePreview(config, req.params);
	else if (req.op === "options") await handleOptions(config, req.params);
	else writeResponse({ ok: false, reason: "invalid-data", message: `Unsupported op: ${String(req.op)}` });
} catch (error) {
	writeResponse({ ok: false, reason: "api-error", message: error instanceof Error ? error.message : String(error) });
}
