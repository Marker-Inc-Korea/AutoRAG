import { createServer } from "node:http";
import { readFile } from "node:fs/promises";

const folder = new URL("../../test/fixtures/canvas/", import.meta.url);
const names = { 101: "데이터베이스", 202: "머신러닝" };
const files = {
	701: [101, "week07.pdf", "db-week07.pdf"],
	702: [202, "week07.pdf", "ml-week07.pdf"],
	801: [101, "week08.pptx", "db-week08.pptx"],
	911: [101, "평가변경.pdf", "grading.pdf"],
	912: [101, "평가표.xlsx", "grading.xlsx"],
};
const syllabus = "출석 10%, 과제 20%, 중간 30%, 기말 40%";
const absence = "결석 4회 시 F";
const when = "2026-12-12T23:59:00+09:00";
function assignment(id, name, due_at, submission = { workflow_state: "unsubmitted" }) {
	return {
		id,
		name,
		due_at,
		submission_types: ["online_upload"],
		submission,
		description: "<p>PDF 보고서를 제출하세요.</p>",
	};
}
const db = [
	{
		...assignment(1101, "인덱스 프로젝트", when),
		all_dates: [
			{ base: true, due_at: "2026-12-08T23:59:00+09:00" },
			{ id: 12, due_at: when },
		],
	},
	assignment(1103, "기한 없음", null),
	assignment(1104, "이전 과제", "2026-12-01T23:59:00+09:00"),
	assignment(1105, "면제", when, { excused: true }),
	assignment(1106, "다음 주", "2026-12-14T00:00:00+09:00"),
];
const second = assignment(1102, "퀴즈 대체 파일 과제", "2026-12-13T23:59:00+09:00");
const ml = assignment(2201, "인덱스 프로젝트", "2026-12-11T23:59:00+09:00", {
	workflow_state: "submitted",
	submitted_at: "2026-12-09T04:00:00Z",
});
export async function startCanvas(port = 0, downloadDelayMs = 0) {
	const state = { fault: false, auth: false, requests: [] };
	let origin;
	const server = createServer(async (req, res) => {
		try {
			const url = new URL(req.url, origin);
			const path = url.pathname;
			const json = (value, status = 200) => {
				res.writeHead(status, { "content-type": "application/json; charset=utf-8" });
				res.end(JSON.stringify(value));
			};
			const file = (id) => ({
				id: Number(id),
				display_name: files[id][1],
				url: origin + "/download/" + id + "?verifier=demo-only",
			});
			if (req.method !== "GET") return json({}, 405);
			if (path.startsWith("/api/")) {
				state.requests.push(path);
				if (state.auth || req.headers.authorization !== "Bearer public-fixture") return json({}, 401);
				if (path === "/api/v1/courses") {
					if (
						url.searchParams.get("enrollment_state") !== "active" ||
						url.searchParams.get("enrollment_type") !== "student"
					)
						return json({}, 400);
					if (url.searchParams.has("page")) return json([{ id: 202, name: names[202] }]);
					url.searchParams.set("page", "2");
					res.setHeader("Link", "<" + url.href + '>; rel="next"');
					return json([{ id: 101, name: names[101] }]);
				}
				const [, id, resource = ""] = path.match(/^\/api\/v1\/courses\/(\d+)(?:\/(.*))?$/) ?? [];
				if (!names[id]) return json({}, 404);
				if (state.fault && id === "202") return json({}, 403);
				if (!resource)
					return json({ id: Number(id), name: names[id], syllabus_body: id === "101" ? syllabus : "" });
				if (resource === "assignments") {
					if (
						!url.searchParams.getAll("include[]").includes("submission") ||
						url.searchParams.get("override_assignment_dates") !== "true"
					)
						return json({}, 400);
					if (id === "202") return json([ml]);
					if (url.searchParams.get("page") === "2") return json([second]);
					url.searchParams.set("page", "2");
					res.setHeader("Link", "<" + url.href + '>; rel="next"');
					return json(db);
				}
				if (resource === "discussion_topics" && url.searchParams.get("only_announcements") === "true")
					return json(
						id === "101"
							? [
									{
										id: 301,
										title: "중간·기말 평가 기준 변경",
										posted_at: "2026-10-15T00:00:00Z",
										message: "<p>첨부한 표대로 평가 비율을 변경합니다.</p>",
										attachments: state.fault ? [file(911), file(912)] : [file(911)],
									},
								]
							: [{ id: 302, title: "출석 안내", message: absence, posted_at: "2026-09-02T00:00:00Z" }],
					);
				if (resource === "tabs") return json([]);
				if (resource === "files") return json([file(id === "101" ? 701 : 702)]);
				if (resource === "modules") return json(id === "101" ? [{ id: 81 }] : []);
				if (resource === "modules/81/items")
					return json([
						{ type: "File", content_id: 701 },
						{ type: "Page", page_url: "reading" },
					]);
				if (resource === "pages/reading")
					return json({
						title: "읽기 자료",
						published: true,
						body: '<a href="/courses/101/files/801">강의 슬라이드</a>',
					});
				if (resource === "files/801" && id === "101") return json(file(801));
				return json({}, 404);
			}
			const fid = path.match(/^\/download\/(\d+)$/)?.[1] ?? path.match(/^\/courses\/(\d+)\/files\/(\d+)$/)?.[2];
			if (fid && files[fid]) {
				if (path.startsWith("/courses/") && !path.startsWith("/courses/" + files[fid][0] + "/"))
					return json({}, 404);
				if (state.fault && fid === "801") return json({}, 403);
				const f = files[fid];
				if (fid === "912") {
					const { utils, write } = await import("xlsx");
					const workbook = utils.book_new();
					utils.book_append_sheet(
						workbook,
						utils.aoa_to_sheet([
							["항목", "비율"],
							["출석", "10%"],
						]),
						"평가",
					);
					res.writeHead(200, {
						"content-type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
					});
					return res.end(write(workbook, { type: "buffer", bookType: "xlsx" }));
				}
				res.writeHead(200, {
					"content-type": f[2].endsWith(".pdf")
						? "application/pdf"
						: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
				});
				if (downloadDelayMs && path.startsWith("/download/"))
					await new Promise((done) => setTimeout(done, downloadDelayMs));
				return res.end(await readFile(new URL(f[2], folder)));
			}
			const [, course, kind, item] =
				path.match(/^\/courses\/(\d+)\/(assignments|discussion_topics)\/([\w-]+)$/) ?? [];
			let body;
			if (kind === "assignments")
				body =
					item === "syllabus" && course === "101"
						? syllabus
						: (course === "101" ? [...db, second] : [ml]).find((a) => String(a.id) === item)?.name;
			if (kind === "discussion_topics")
				body =
					course === "101" && item === "301"
						? '<a href="/courses/101/files/911">평가 기준 변경 첨부</a>'
						: course === "202" && item === "302"
							? absence
							: undefined;
			if (!body || !names[course]) return json({}, 404);
			res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
			res.end("<h1>" + names[course] + "</h1>" + body);
		} catch {
			if (!res.headersSent) res.writeHead(500);
			res.end();
		}
	});
	await new Promise((resolve, reject) => {
		server.once("error", reject);
		server.listen(port, "127.0.0.1", resolve);
	});
	origin = "http://127.0.0.1:" + server.address().port;
	return {
		origin,
		state,
		close: () =>
			new Promise((resolve) => {
				server.close(resolve);
				server.closeAllConnections();
			}),
	};
}
