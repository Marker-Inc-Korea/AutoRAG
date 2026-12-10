const APP_BASE = new URL("./", document.currentScript?.src || window.location.href);
const $ = (selector) => document.querySelector(selector);
const state = {
	overview: null,
	dataset: "vidore",
	example: null,
	busy: false,
	search: null,
	uploadId: null,
	answers: [],
	requestSequence: 0,
	answerBlocked: false,
};
const labels = { full: "Full", cosine: "Cosine", clustering: "Cluster", attention: "Attention" };
let progressTimer = null;

function element(tag, className, text) {
	const node = document.createElement(tag);
	if (className) node.className = className;
	if (text !== undefined && text !== null) node.textContent = String(text);
	return node;
}

function endpoint(path) {
	return new URL(path.replace(/^\/+/, ""), APP_BASE).toString();
}
function assetUrl(value) {
	if (typeof value !== "string" || !/^\/?api\/assets\/[a-f0-9]{64}(?:[?#].*)?$/.test(value)) return null;
	return endpoint(value);
}
function size(value) {
	if (!Number.isFinite(Number(value))) return "—";
	const bytes = Number(value);
	if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(1)} MiB`;
	return `${(bytes / 1024).toFixed(1)} KiB`;
}
function milliseconds(value) {
	if (!Number.isFinite(Number(value)) || value === null) return "—";
	return Number(value) >= 1000 ? `${(Number(value) / 1000).toFixed(2)} s` : `${Number(value).toFixed(1)} ms`;
}
function number(value) {
	return Number.isFinite(Number(value)) ? Number(value).toLocaleString() : "—";
}
function metric(value) {
	return value === null || value === undefined || !Number.isFinite(Number(value)) ? "—" : Number(value).toFixed(4);
}

async function api(path, body, options = {}) {
	const response = await fetch(
		endpoint(path),
		body === undefined
			? options
			: { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), ...options },
	);
	let payload;
	try {
		payload = await response.json();
	} catch {
		throw new Error(`서버 응답을 읽을 수 없습니다 (HTTP ${response.status}).`);
	}
	if (!response.ok || payload.error) throw new Error(payload.error?.message || `HTTP ${response.status}`);
	return payload;
}

function message(text, type = "info") {
	const node = $("#message");
	node.className = `message ${type}`;
	node.hidden = !text;
	node.textContent = text || "";
}
function begin(label) {
	state.busy = true;
	$("#search-button").disabled = true;
	$("#query-input").disabled = true;
	$("#dataset-select").disabled = true;
	$("#pdf-file").disabled = true;
	$("#answer-method").disabled = true;
	$("#examples")
		.querySelectorAll("button")
		.forEach((button) => (button.disabled = true));
	$("#refresh-button").disabled = true;
	$("#answer-button").disabled = true;
	const started = performance.now();
	message(label, "loading");
	clearInterval(progressTimer);
	progressTimer = setInterval(
		() => message(`${label} · ${((performance.now() - started) / 1000).toFixed(1)}초 경과`, "loading"),
		200,
	);
}
function syncAnswerButton() {
	$("#answer-button").disabled =
		state.busy ||
		!state.search?.search_id ||
		state.answerBlocked ||
		$("#query-input").value.trim() !== state.search.query.trim();
}
function resetAnswer() {
	$("#answer-content").hidden = true;
	$("#answer-citations").replaceChildren();
	$("#answer-button").disabled = true;
}
function end() {
	clearInterval(progressTimer);
	state.busy = false;
	$("#search-button").disabled = !state.overview;
	$("#query-input").disabled = false;
	$("#dataset-select").disabled = !state.overview?.datasets?.length;
	$("#pdf-file").disabled = false;
	$("#answer-method").disabled = false;
	$("#examples")
		.querySelectorAll("button")
		.forEach((button) => (button.disabled = false));
	$("#refresh-button").disabled = !state.uploadId;
	syncAnswerButton();
}

function dataset() {
	return state.overview?.datasets?.find((item) => item.id === state.dataset);
}
function methodTitle(method) {
	return method.label || `${labels[method.method] || method.name}${method.k ? ` K${method.k}` : ""}`;
}
function skeleton(method, fullBytes) {
	const column = element("article", `method-column ${method.method || ""}`);
	column.dataset.method = method.name;
	const header = element("div", "method-header");
	const titleRow = element("div", "method-title-row");
	const title = element("div", "method-title");
	title.append(
		element("span", "method-symbol", method.method === "full" ? "▦" : method.method === "clustering" ? "⠿" : "◇"),
		element("span", "", methodTitle(method)),
	);
	titleRow.append(
		title,
		element(
			"span",
			"method-tag",
			method.method === "full" ? "ORIGINAL" : method.method === "attention" ? "EXPERIMENTAL" : "COMPRESSED",
		),
	);
	header.append(
		titleRow,
		element(
			"p",
			"method-description",
			method.method === "full"
				? "모델이 반환한 전체 유효 벡터"
				: `문서당 최대 ${method.k || "—"}개 대표 벡터 · 추가 학습 없음`,
		),
	);
	const metrics = element("div", "method-metrics");
	for (const [label, value] of [
		["인덱스 용량", size(method.index_bytes)],
		["벡터 수", number(method.vectors)],
		["검색", milliseconds(method.search_ms)],
	]) {
		const box = element("div");
		box.append(element("div", "metric-label", label), element("div", "metric-value", value));
		if (label === "인덱스 용량")
			box.append(
				element(
					"div",
					"saving",
					method.index_bytes && fullBytes && method.method !== "full"
						? `${((1 - method.index_bytes / fullBytes) * 100).toFixed(1)}% 절감`
						: "",
				),
			);
		metrics.append(box);
	}
	header.append(metrics);
	const list = element("div", "result-list");
	column.append(header, list);
	return { column, list };
}

function showPreview(hit) {
	const image = assetUrl(hit.thumbnail_url);
	const pdf = assetUrl(hit.pdf_url);
	$("#preview-title").textContent = hit.source_label || "원본 문서";
	$("#preview-description").textContent = hit.page_start
		? `${hit.page_start}${hit.page_end && hit.page_end !== hit.page_start ? `–${hit.page_end}` : ""}페이지`
		: "원본 근거";
	$("#preview-image").hidden = !image;
	if (image) $("#preview-image").src = image;
	else $("#preview-image").removeAttribute("src");
	$("#preview-pdf").hidden = !pdf;
	if (pdf) $("#preview-pdf").href = pdf;
	else $("#preview-pdf").removeAttribute("href");
	if (!$("#preview-dialog").open) $("#preview-dialog").showModal();
}

function resultCard(hit, rank) {
	const card = element("article", `result-card${hit.judged_relevant === true ? " relevant" : ""}`);
	card.dataset.resultId = hit.id;
	const thumbnail = element("button", "thumbnail-button");
	thumbnail.type = "button";
	thumbnail.setAttribute("aria-label", `${hit.source_label || "문서"} ${hit.page_start || ""}페이지 미리보기`);
	thumbnail.append(element("span", "rank-badge", rank));
	const image = assetUrl(hit.thumbnail_url);
	if (image) {
		const img = element("img");
		img.src = image;
		img.alt = `${hit.page_start || ""}페이지`;
		img.loading = "lazy";
		img.addEventListener("error", () => img.replaceWith(element("span", "thumbnail-placeholder", "문서")), {
			once: true,
		});
		thumbnail.append(img);
	} else thumbnail.append(element("span", "thumbnail-placeholder", "문서"));
	thumbnail.addEventListener("click", () => showPreview(hit));
	const body = element("div", "result-body");
	const heading = element("h3", "result-heading", (hit.source_label || hit.id).replaceAll("_", " "));
	heading.title = hit.source_label || hit.id;
	const page = element(
		"div",
		"result-page",
		hit.page_start
			? `p. ${hit.page_start}${hit.page_end && hit.page_end !== hit.page_start ? `–${hit.page_end}` : ""}`
			: "원본 문서",
	);
	if (hit.judged_relevant === true) page.append(element("span", "relevance-badge", "평가셋 관련 페이지"));
	body.append(heading, page, element("div", "result-score", `MaxSim ${Number(hit.score).toFixed(3)}`));
	if (hit.content) body.append(element("p", "result-snippet", hit.content));
	const preview = element("button", "preview-button", "원본 근거 확인 ↗");
	preview.type = "button";
	preview.addEventListener("click", () => showPreview(hit));
	body.append(preview);
	card.append(thumbnail, body);
	return card;
}

function renderMethods(methods, searched = false) {
	const grid = $("#results-grid");
	grid.replaceChildren();
	const fullBytes = methods.find((item) => item.method === "full")?.index_bytes;
	for (const method of methods) {
		const { column, list } = skeleton(method, fullBytes);
		if (method.results?.length) {
			const cards = method.results.map((hit, index) => resultCard(hit, index + 1));
			cards.forEach((card, index) => {
				card.hidden = index >= 3;
				list.append(card);
			});
			if (cards.length > 3) {
				const more = element("button", "more-results", `전체 ${cards.length}개 결과 보기`);
				more.type = "button";
				more.setAttribute("aria-expanded", "false");
				more.addEventListener("click", () => {
					const expanded = more.getAttribute("aria-expanded") === "true";
					cards.forEach((card, index) => (card.hidden = !expanded ? false : index >= 3));
					more.setAttribute("aria-expanded", String(!expanded));
					more.textContent = expanded ? `전체 ${cards.length}개 결과 보기` : "상위 3개만 보기";
				});
				list.append(more);
			}
			if (method.results.some((hit) => typeof hit.judged_relevant === "boolean")) {
				const rank = method.results.findIndex((hit) => hit.judged_relevant === true);
				const note = element(
					"div",
					`rank-note ${rank < 0 ? "miss" : "found"}`,
					rank < 0 ? `관련 페이지: 상위 ${method.results.length}개에 없음` : `관련 페이지: ${rank + 1}위`,
				);
				column.querySelector(".method-header").append(note);
			}
		} else {
			const empty = element("div", "column-empty");
			empty.append(
				element("div", "empty-symbol", searched ? "⌕" : "▤"),
				element(
					"div",
					"",
					searched ? "검색 결과가 없습니다." : "질문을 입력하면 원본 페이지를\n이곳에서 비교할 수 있어요.",
				),
			);
			list.append(empty);
		}
		grid.append(column);
	}
}

function renderExamples() {
	$("#examples").replaceChildren();
	const examples = (state.overview?.examples || []).filter(
		(example) => !example.dataset || example.dataset === state.dataset,
	);
	for (const example of examples) {
		const button = element(
			"button",
			`example-button${state.example?.id === example.id ? " active" : ""}`,
			example.label || example.query,
		);
		button.type = "button";
		button.title = example.query;
		button.addEventListener("click", () => {
			state.example = example;
			$("#query-input").value = example.query;
			renderExamples();
			resetAnswer();
			syncAnswerButton();
			$("#query-input").focus();
		});
		$("#examples").append(button);
	}
}

function renderBenchmark() {
	const reports = state.overview?.benchmark?.reports || [];
	const index = Number($("#benchmark-select").value) || 0;
	const report = reports[index];
	$("#benchmark-body").replaceChildren();
	if (!report) {
		$("#benchmark-scope").textContent = "동일 조건의 반복 평가 결과를 준비하고 있습니다.";
		$("#benchmark-note").textContent =
			"실시간 검색 결과는 위에서 바로 확인할 수 있습니다. 저장된 평가 수치를 실시간 측정값으로 표시하지 않습니다.";
		return;
	}
	$("#benchmark-scope").textContent =
		`${report.query_count ? `${report.query_count}개 질의 · ` : ""}${report.query_encoding_included ? "질의 인코딩 포함" : "캐시 질의 · 인코딩 제외"} · ${report.repeats || 1}회 측정`;
	for (const row of report.rows || []) {
		const tr = element("tr");
		const title = row.label || labels[row.method] || row.variant || "—";
		const values = [
			`${title}${row.k ? ` K${row.k}` : ""}`,
			metric(row.recall_at_10),
			metric(row.ndcg_at_10),
			metric(row.mrr_at_10),
			milliseconds(row.p95_latency_ms),
			size(row.index_bytes),
		];
		values.forEach((value) => tr.append(element("td", "", value)));
		if (row.p95_range_ms) tr.children[4].title = `반복별 p95 범위: ${row.p95_range_ms.map(milliseconds).join(" – ")}`;
		$("#benchmark-body").append(tr);
	}
	$("#benchmark-note").textContent =
		report.note ||
		`${report.repeats > 1 ? "p95는 반복별 p95의 평균입니다. " : ""}공유 GPU에서 측정한 결과이며, 원본 문서·모델·과거 snapshot은 인덱스 용량에서 제외합니다.`;
}

async function loadOverview(keepDataset = true) {
	const overview = await api("api/overview");
	state.overview = overview;
	state.answerBlocked = !overview.capabilities?.answer;
	const selected = keepDataset ? state.dataset : null;
	const options = $("#dataset-select");
	options.replaceChildren();
	for (const item of overview.datasets || []) {
		const option = element("option", "", item.label || item.id);
		option.value = item.id;
		options.append(option);
	}
	if (!(overview.datasets || []).some((item) => item.id === selected))
		state.dataset = overview.datasets?.[0]?.id || "vidore";
	options.value = state.dataset;
	options.disabled = !overview.datasets?.length;
	$("#connection-badge").className = "connection connected";
	$("#connection-badge").replaceChildren(element("i"), document.createTextNode("서버 연결됨"));
	$("#upload-open").hidden = !overview.capabilities?.upload;
	$("#answer-section").hidden = !overview.capabilities?.answer;
	$("#privacy-note").textContent = overview.capabilities?.answer
		? "검색은 로컬에서 처리하고, 답변 생성은 선택한 근거를 Qwen API에 전송합니다."
		: "검색과 문서 처리는 이 서버에서 실행됩니다.";
	const reports = overview.benchmark?.reports || [];
	const previousReport = $("#benchmark-select").value;
	$("#benchmark-select").replaceChildren();
	reports.forEach((report, index) => {
		const option = element("option", "", report.name || `평가 ${index + 1}`);
		option.value = index;
		$("#benchmark-select").append(option);
	});
	if (previousReport !== "" && [...$("#benchmark-select").options].some((option) => option.value === previousReport))
		$("#benchmark-select").value = previousReport;
	else $("#benchmark-select").value = "0";
	$("#benchmark-select").hidden = reports.length < 2;
	renderExamples();
	renderBenchmark();
	updateBudget(overview.answer_status);
	$("#search-button").disabled = state.busy || !overview.datasets?.length;
	return overview;
}

async function search(event) {
	event?.preventDefault();
	if (state.busy) return;
	const query = $("#query-input").value.trim();
	if (!query) {
		$("#query-input").focus();
		return;
	}
	const sequence = ++state.requestSequence;
	state.search = null;
	renderMethods(dataset()?.variants || []);
	$("#live-statistics").hidden = true;
	$("#results-query").hidden = true;
	$("#answer-content").hidden = true;
	$("#answer-citations").replaceChildren();
	begin("질의를 인코딩하고 문서를 검색하고 있어요. 첫 요청은 모델 준비 시간이 포함됩니다");
	const body = { query, dataset: state.dataset, top_k: 10 };
	if (state.example && state.example.query.trim() === query) body.example_id = state.example.id;
	try {
		const response = await api("api/search", body);
		if (sequence !== state.requestSequence) return;
		state.search = response;
		$("#results-query").hidden = false;
		$("#results-query").textContent = `질문: ${response.query}`;
		renderMethods(response.methods || [], true);
		$("#live-statistics").hidden = false;
		$("#query-time").textContent = milliseconds(response.statistics?.query_encoding_ms);
		$("#total-time").textContent = milliseconds(response.statistics?.total_ms);
		$("#warm-state").textContent = response.statistics?.load_included ? "첫 로딩 포함" : "모델 재사용";
		$("#warm-state").className = `warm-badge${response.statistics?.load_included ? " cold" : ""}`;
		$("#answer-method").replaceChildren();
		for (const method of response.methods || []) {
			const option = element("option", "", methodTitle(method));
			option.value = method.name;
			$("#answer-method").append(option);
		}
		const compressed = response.methods?.find((method) => method.method === "cosine");
		if (compressed) $("#answer-method").value = compressed.name;
		const diagnostics = response.diagnostics || [];
		message(
			diagnostics.length
				? diagnostics
						.map((item) => `${item.index || item.method || "검색"}: ${item.message || item.reason || "실패"}`)
						.join(" · ")
				: "",
			diagnostics.length ? "warning" : "info",
		);
	} catch (error) {
		message(error.message, "error");
	} finally {
		end();
	}
}

function updateBudget(status) {
	const budget = status?.budget || status;
	if (!budget) return;
	if (budget.remaining_requests === 0 || budget.remaining_tokens === 0) state.answerBlocked = true;
	const used = budget.requests_used ?? budget.used_requests;
	const total = budget.tokens_used ?? budget.used_tokens;
	$("#answer-usage").textContent =
		used !== undefined
			? `이 앱의 API 사용: ${used}/${budget.max_requests || 20}회${total !== undefined ? ` · ${number(total)}토큰` : ""}`
			: "";
}

function renderAnswerText(text, citations) {
	const root = $("#answer-content");
	root.replaceChildren();
	root.hidden = false;
	const pattern = /(\[e\d+\]|\*\*[^*]+\*\*)/g;
	let cursor = 0;
	for (const match of text.matchAll(pattern)) {
		root.append(document.createTextNode(text.slice(cursor, match.index)));
		if (match[0].startsWith("**")) root.append(element("strong", "", match[0].slice(2, -2)));
		else {
			const key = match[0].slice(1, -1);
			const citation = citations.find((item) => item.id === key);
			if (citation) {
				const button = element("button", "inline-citation", match[0]);
				button.type = "button";
				button.addEventListener("click", () => showPreview(citation));
				root.append(button);
			} else root.append(document.createTextNode(match[0]));
		}
		cursor = match.index + match[0].length;
	}
	root.append(document.createTextNode(text.slice(cursor)));
}

async function answer() {
	if (state.busy || !state.search?.search_id) return;
	if ($("#query-input").value.trim() !== state.search.query.trim()) {
		message("바뀐 질문으로 먼저 검색해 주세요.", "warning");
		return;
	}
	begin("선택한 근거로 Qwen 답변을 생성하고 있어요");
	try {
		const result = await api("api/answer", { search_id: state.search.search_id, method: $("#answer-method").value });
		const citations = result.citations || [];
		renderAnswerText(result.answer || "답변 내용이 없습니다.", citations);
		$("#answer-citations").replaceChildren();
		citations.forEach((citation) => {
			const button = element(
				"button",
				"",
				`[${citation.id}] ${citation.source_label || "원본"}${citation.page_start ? ` · p. ${citation.page_start}` : ""}`,
			);
			button.type = "button";
			button.addEventListener("click", () => showPreview(citation));
			$("#answer-citations").append(button);
		});
		updateBudget(result);
		message(result.cached ? "저장된 동일 근거의 답변을 재사용했어요. API를 새로 호출하지 않았습니다." : "");
	} catch (error) {
		message(error.message, "error");
	} finally {
		end();
	}
}

async function uploadFile() {
	const file = $("#pdf-file").files[0];
	state.uploadId = null;
	$("#refresh-button").disabled = true;
	if (!file) return;
	if (file.size > 20 * 1024 * 1024) {
		message("20 MiB 이하 PDF를 선택해 주세요.", "error");
		return;
	}
	begin("PDF를 서버에 추가하고 있어요");
	try {
		const result = await api("api/upload", undefined, {
			method: "POST",
			headers: { "Content-Type": "application/pdf", "X-Filename": encodeURIComponent(file.name) },
			body: file,
		});
		state.uploadId = result.upload_id;
		message(`${file.name} 추가 완료. ‘문서 색인’을 누르면 검색용 인덱스를 만듭니다.`);
	} catch (error) {
		message(error.message, "error");
	} finally {
		end();
	}
}

async function refresh() {
	if (state.busy || !state.uploadId) return;
	begin("PDF 전체 페이지를 처리하고 비교용 인덱스를 만들고 있어요");
	try {
		const result = await api("api/refresh", { upload_id: state.uploadId });
		state.dataset = result.dataset || "uploaded";
		state.example = null;
		state.search = null;
		resetAnswer();
		$("#results-query").hidden = true;
		$("#live-statistics").hidden = true;
		await loadOverview();
		renderMethods(dataset()?.variants || []);
		message(
			`새 문서 색인이 완료됐어요.${result.items !== undefined ? ` ${result.items}개 페이지를 검색할 수 있습니다.` : ""}`,
		);
		$("#upload-panel").hidden = true;
		$("#query-input").value = "";
		$("#query-input").focus();
	} catch (error) {
		message(error.message, "error");
	} finally {
		end();
	}
}

$("#search-form").addEventListener("submit", search);
$("#query-input").addEventListener("keydown", (event) => {
	if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
		event.preventDefault();
		search();
	}
});
$("#query-input").addEventListener("input", () => {
	if (state.example && state.example.query !== $("#query-input").value) {
		state.example = null;
		renderExamples();
	}
	if (state.search && $("#query-input").value.trim() !== state.search.query.trim()) resetAnswer();
	syncAnswerButton();
});
$("#dataset-select").addEventListener("change", () => {
	if (state.busy) {
		$("#dataset-select").value = state.dataset;
		return;
	}
	state.dataset = $("#dataset-select").value;
	state.example = null;
	state.search = null;
	$("#live-statistics").hidden = true;
	$("#results-query").hidden = true;
	resetAnswer();
	renderMethods(dataset()?.variants || []);
	renderExamples();
	message("");
});
$("#benchmark-select").addEventListener("change", renderBenchmark);
$("#preview-close").addEventListener("click", () => $("#preview-dialog").close());
$("#preview-dialog").addEventListener("click", (event) => {
	if (event.target === $("#preview-dialog")) $("#preview-dialog").close();
});
$("#upload-open").addEventListener("click", () => {
	$("#upload-panel").hidden = !$("#upload-panel").hidden;
});
$("#upload-close").addEventListener("click", () => {
	if (!state.busy) $("#upload-panel").hidden = true;
});
$("#pdf-file").addEventListener("change", uploadFile);
$("#refresh-button").addEventListener("click", refresh);
$("#answer-button").addEventListener("click", answer);
$("#answer-method").addEventListener("change", () => {
	resetAnswer();
	syncAnswerButton();
});
loadOverview(false)
	.then(() => {
		renderMethods(dataset()?.variants || []);
		const first = state.overview.examples?.find((item) => !item.dataset || item.dataset === state.dataset);
		if (first) {
			state.example = first;
			$("#query-input").value = first.query;
			renderExamples();
		}
	})
	.catch((error) => {
		message(error.message, "error");
		$("#connection-badge").textContent = "서버 연결 실패";
	});
