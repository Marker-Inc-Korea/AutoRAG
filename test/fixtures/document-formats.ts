import iconv from "iconv-lite";
import JSZip from "jszip";
import * as XLSX from "xlsx";

export async function createDocxFixture(text: string): Promise<Buffer> {
	const zip = new JSZip();
	zip.file(
		"[Content_Types].xml",
		xml(`<?xml version="1.0" encoding="UTF-8"?>
		<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
			<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
			<Default Extension="xml" ContentType="application/xml"/>
			<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
		</Types>`),
	);
	zip.file(
		"_rels/.rels",
		xml(`<?xml version="1.0" encoding="UTF-8"?>
		<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
			<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
		</Relationships>`),
	);
	zip.file(
		"word/document.xml",
		xml(`<?xml version="1.0" encoding="UTF-8"?>
		<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
			<w:body><w:p><w:r><w:t>${escapeXml(text)}</w:t></w:r></w:p></w:body>
		</w:document>`),
	);
	return Buffer.from(await zip.generateAsync({ type: "uint8array" }));
}

export async function createPptxFixture(text: string | { readonly shapes: string }): Promise<Buffer> {
	const zip = new JSZip();
	zip.file(
		"[Content_Types].xml",
		xml(`<?xml version="1.0" encoding="UTF-8"?>
		<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
			<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
			<Default Extension="xml" ContentType="application/xml"/>
			<Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
		</Types>`),
	);
	zip.file(
		"ppt/slides/slide1.xml",
		xml(`<?xml version="1.0" encoding="UTF-8"?>
		<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
			xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
			<p:cSld><p:spTree>${typeof text === "string" ? `<p:sp><p:txBody><a:p><a:r><a:t>${escapeXml(text)}</a:t></a:r></a:p></p:txBody></p:sp>` : text.shapes}</p:spTree></p:cSld>
		</p:sld>`),
	);
	return Buffer.from(await zip.generateAsync({ type: "uint8array" }));
}

export async function createXlsxFixture(text: string): Promise<Buffer> {
	const workbook = XLSX.utils.book_new();
	XLSX.utils.book_append_sheet(workbook, XLSX.utils.aoa_to_sheet([["Topic", text]]), "Summary");
	return Buffer.from(XLSX.write(workbook, { bookType: "xlsx", type: "buffer" }));
}

export function createXlsFixture(text: string): Buffer {
	const workbook = XLSX.utils.book_new();
	const worksheet = XLSX.utils.aoa_to_sheet([
		["Topic", text],
		["Owner", "AutoRAG"],
	]);
	XLSX.utils.book_append_sheet(workbook, worksheet, "Summary");
	return Buffer.from(XLSX.write(workbook, { bookType: "xls", type: "buffer" }));
}

export function createRichXlsFixture(): Buffer {
	const workbook = XLSX.utils.book_new();
	const summary = XLSX.utils.aoa_to_sheet([
		["Whitespace", "  preserve me  "],
		["Pipes", "left | right"],
		["Newlines", "first line\nsecond line"],
		["Backslash", String.raw`C:\docs\file.xls`],
	]);
	const second = XLSX.utils.aoa_to_sheet([
		["Unicode", "한글 marker"],
		["Number", 42],
		["Boolean", true],
	]);
	XLSX.utils.book_append_sheet(workbook, summary, "Summary");
	XLSX.utils.book_append_sheet(workbook, second, "Details");
	return Buffer.from(XLSX.write(workbook, { bookType: "xls", type: "buffer" }));
}

export async function createHwpxFixture(text: string): Promise<Buffer> {
	const zip = new JSZip();
	zip.file(
		"Contents/section0.xml",
		xml(`<?xml version="1.0" encoding="UTF-8"?>
		<hp:sec xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph">
			<hp:p><hp:run><hp:t>${escapeXml(text)}</hp:t></hp:run></hp:p>
		</hp:sec>`),
	);
	return Buffer.from(await zip.generateAsync({ type: "uint8array" }));
}

/**
 * HWPX whose outer 1x1 table cell contains an inner 2x2 table, plus a
 * `Contents/header.xml` part carrying a sentinel that must never reach the body.
 * Flat XML text extraction both loses the nesting and leaks the header token.
 */
export async function createNestedTableHwpxFixture(): Promise<Buffer> {
	const zip = new JSZip();
	zip.file("mimetype", "application/hwp+zip");
	zip.file(
		"Contents/header.xml",
		xml(`<?xml version="1.0" encoding="UTF-8"?>
		<hh:head xmlns:hh="http://www.hancom.co.kr/hwpml/2011/head" version="1.4">
			<hh:refList><hh:fontfaces><hh:fontface>hwpxHeaderLeakToken</hh:fontface></hh:fontfaces></hh:refList>
		</hh:head>`),
	);
	const innerCell = (marker: string) =>
		`<hp:tc><hp:subList><hp:p><hp:run><hp:t>${marker}</hp:t></hp:run></hp:p></hp:subList></hp:tc>`;
	zip.file(
		"Contents/section0.xml",
		xml(`<?xml version="1.0" encoding="UTF-8"?>
		<hp:sec xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph">
			<hp:p><hp:run><hp:t>bodyBeforeMarker</hp:t></hp:run></hp:p>
			<hp:p><hp:run>
				<hp:tbl rowCnt="1" colCnt="1">
					<hp:tr><hp:tc><hp:subList>
						<hp:p><hp:run><hp:t>outerCellMarker</hp:t></hp:run></hp:p>
						<hp:p><hp:run>
							<hp:tbl rowCnt="2" colCnt="2">
								<hp:tr>${innerCell("innerA1Marker")}${innerCell("innerB1Marker")}</hp:tr>
								<hp:tr>${innerCell("innerA2Marker")}${innerCell("innerB2Marker")}</hp:tr>
							</hp:tbl>
						</hp:run></hp:p>
					</hp:subList></hp:tc></hp:tr>
				</hp:tbl>
			</hp:run></hp:p>
			<hp:p><hp:run><hp:t>bodyAfterMarker</hp:t></hp:run></hp:p>
		</hp:sec>`),
	);
	return Buffer.from(await zip.generateAsync({ type: "uint8array" }));
}

export function createEmlFixture(text: string): Buffer {
	return Buffer.from(
		[
			"From: library@example.com",
			"To: reader@example.com",
			"Subject: AutoRAG parser mail",
			"Content-Type: text/plain; charset=utf-8",
			"",
			text,
			"",
		].join("\r\n"),
		"utf8",
	);
}

export function createEucKrEmlFixture(text: string): Buffer {
	return Buffer.from(
		[
			"From: library@example.com",
			"To: reader@example.com",
			"Subject: =?EUC-KR?B?xde9usau?=",
			"Content-Type: text/plain; charset=euc-kr",
			"Content-Transfer-Encoding: base64",
			"",
			iconv.encode(text, "euc-kr").toString("base64"),
			"",
		].join("\r\n"),
		"ascii",
	);
}

export function createHtmlFixture(text: string): string {
	return `<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>시립도서관</title>
<style>.notice > a { color: red; } /* STYLE_ONLY */</style>
<script>if (window.innerWidth < 600) document.write("</div><p>SCRIPT_ONLY</p>");</script>
</head>
<body>
<h1>도서관 이용 안내</h1>
<p>${text}</p>
<p>열람실은 평일 <strong>오전 9시</strong>에 엽니다. 자세한 내용은 <a href="https://example.com/hours">운영 시간표</a>를 확인하세요.</p>
<h2>대출 규칙</h2>
<ul>
<li>일반 도서는 5권까지 빌릴 수 있습니다.
<li>참고 도서는 관내에서만 열람합니다.
</ul>
<table>
<tr><th>구분<th>대출 기간
<tr><td>일반 도서<td>14일
<tr><td>정기 간행물<td>7일
</table>
<script type="module">console.log("MODULE_ONLY");</script>
</body>
</html>
`;
}

export function createXhtmlFixture(text: string): string {
	return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="ko">
<head><title>연간 행사</title></head>
<body>
<h2>독서의 달 행사</h2>
<p>${text}</p>
<ol>
<li>작가와의 만남</li>
<li>북 큐레이션 전시</li>
</ol>
</body>
</html>
`;
}

export function createEncodedHtmlFixture(text: string, encoding: string, meta = ""): Buffer {
	return iconv.encode(`<html><head>${meta}</head><body><p>${text}</p></body></html>\n`, encoding, {
		addBOM: encoding.startsWith("utf-16"),
	});
}

function xml(value: string): string {
	return value.replaceAll(/\t+/g, "").trim();
}

function escapeXml(value: string): string {
	return value
		.replaceAll("&", "&amp;")
		.replaceAll("<", "&lt;")
		.replaceAll(">", "&gt;")
		.replaceAll('"', "&quot;")
		.replaceAll("'", "&apos;");
}

type DeckSlide =
	| string
	| {
			readonly shapes: string;
			readonly outside?: string;
			readonly charts?: Readonly<Record<string, string | null>>;
			readonly diagrams?: Readonly<Record<string, string | null>>;
			readonly layout?: string;
	  };

/**
 * A PPTX with real slide order. `slides[i]` lives in `ppt/slides/slide{fileNumber}.xml`; `order` lists file
 * numbers in presentation order (so a reordered deck has a file number that differs from its slide number),
 * and `notes[fileNumber]` attaches a speaker note through the slide's relationships.
 */
export async function createDeckPptxFixture(options: {
	readonly slides: Readonly<Record<number, DeckSlide>>;
	readonly order: readonly number[];
	readonly notes?: Readonly<Record<number, DeckSlide>>;
}): Promise<Buffer> {
	const zip = new JSZip();
	zip.file(
		"[Content_Types].xml",
		xml(`<?xml version="1.0" encoding="UTF-8"?>
		<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
			<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
			<Default Extension="xml" ContentType="application/xml"/>
		</Types>`),
	);
	zip.file(
		"ppt/presentation.xml",
		xml(`<?xml version="1.0" encoding="UTF-8"?>
		<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
			xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
			<p:sldIdLst>${options.order.map((file) => `<p:sldId id="${255 + file}" r:id="rId${file}"/>`).join("")}</p:sldIdLst>
		</p:presentation>`),
	);
	zip.file(
		"ppt/_rels/presentation.xml.rels",
		xml(`<?xml version="1.0" encoding="UTF-8"?>
		<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${options.order
			.map(
				(file) =>
					`<Relationship Id="rId${file}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide${file}.xml"/>`,
			)
			.join("")}</Relationships>`),
	);
	const text = (value: DeckSlide) =>
		`<p:cSld><p:spTree>${typeof value === "string" ? `<p:sp><p:txBody><a:p><a:r><a:t>${escapeXml(value)}</a:t></a:r></a:p></p:txBody></p:sp>` : value.shapes}</p:spTree></p:cSld>${typeof value === "string" ? "" : (value.outside ?? "")}`;
	const wrap = (tag: string, value: DeckSlide) =>
		`<?xml version="1.0" encoding="UTF-8"?><p:${tag} xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">${text(value)}</p:${tag}>`;
	const relationshipType = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
	let linkedCount = 0;
	for (const [file, value] of Object.entries(options.slides)) {
		zip.file(`ppt/slides/slide${file}.xml`, wrap("sld", value));
		const relationships: string[] = [];
		const note = options.notes?.[Number(file)];
		if (note !== undefined) {
			const noteFile = Number(file) + 100;
			zip.file(`ppt/notesSlides/notesSlide${noteFile}.xml`, wrap("notes", note));
			relationships.push(
				`<Relationship Id="rId1" Type="${relationshipType}/notesSlide" Target="../notesSlides/notesSlide${noteFile}.xml"/>`,
			);
		}
		if (typeof value !== "string" && value.layout !== undefined) {
			zip.file(`ppt/slideLayouts/slideLayout${file}.xml`, wrap("sldLayout", { shapes: value.layout }));
			relationships.push(
				`<Relationship Id="rIdLayout" Type="${relationshipType}/slideLayout" Target="../slideLayouts/slideLayout${file}.xml"/>`,
			);
		}
		const linked = typeof value === "string" ? {} : { chart: value.charts, diagramData: value.diagrams };
		for (const [type, parts] of Object.entries(linked)) {
			for (const [id, part] of Object.entries(parts ?? {})) {
				linkedCount += 1;
				const target = type === "chart" ? `charts/chart${linkedCount}.xml` : `diagrams/data${linkedCount}.xml`;
				if (part !== null) zip.file(`ppt/${target}`, part);
				relationships.push(`<Relationship Id="${id}" Type="${relationshipType}/${type}" Target="../${target}"/>`);
			}
		}
		if (relationships.length > 0) {
			zip.file(
				`ppt/slides/_rels/slide${file}.xml.rels`,
				`<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${relationships.join("")}</Relationships>`,
			);
		}
	}
	return Buffer.from(await zip.generateAsync({ type: "uint8array" }));
}
