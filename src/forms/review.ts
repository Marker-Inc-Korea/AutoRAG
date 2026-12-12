interface FormField {
	name: string;
	line: number;
	value: string;
	excerpt: string;
	required: boolean;
}

export interface FormFinding {
	name: string;
	status: "filled" | "blank" | "missing" | "review";
	source: "submission" | "template";
	excerpt?: string;
	line: number;
}

function parseFields(markdown: string): FormField[] {
	const fields: FormField[] = [];
	let exampleDepth = 0;
	let fence = "";
	for (const [index, raw] of markdown
		.replace(/^\uFEFF/u, "")
		.split(/\r\n|\n|\r/u)
		.entries()) {
		const line = raw.trim();
		const fenceStart = /^(`{3,}|~{3,})/u.exec(line)?.[1];
		if (fence) {
			if (line[0] === fence[0] && line.length >= fence.length && [...line].every((c) => c === fence[0])) fence = "";
			continue;
		}
		if (fenceStart) {
			fence = fenceStart;
			continue;
		}
		const heading = /^(#{1,6})\s+(.+)$/u.exec(line);
		if (heading) {
			if (exampleDepth && heading[1].length <= exampleDepth) exampleDepth = 0;
			if (!exampleDepth && /^(?:작성\s*예시|기입\s*예시|예시|examples?|sample)(?:$|\s|[:：(])/iu.test(heading[2]))
				exampleDepth = heading[1].length;
			continue;
		}
		if (exampleDepth) continue;
		if (/^\|.*\|$/u.test(line))
			throw new Error(
				"Form needs review: table layouts are not supported. Use one Markdown label and value per line.",
			);
		const field = /^(?:[-*+]\s+)?([^:：|]+?)\s*[:：]\s*(.*)$/u.exec(line);
		if (!field) continue;
		const label = field[1].replace(/\*\*/gu, "").trim();
		const marker = /\s*[(（[](필수|선택|required|optional)[)）\]]\s*$/iu.exec(label);
		const name = (marker ? label.slice(0, marker.index) : label).normalize("NFC").trim().replace(/\s+/gu, " ");
		if (name)
			fields.push({
				name,
				value: field[2].trim(),
				excerpt: line,
				required: /^(필수|required)$/iu.test(marker?.[1] ?? ""),
				line: index + 1,
			});
	}
	return fields;
}

function groupFields(fields: FormField[]) {
	const groups = new Map<string, FormField[]>();
	for (const field of fields) {
		const group = groups.get(field.name) ?? [];
		group.push(field);
		groups.set(field.name, group);
	}
	return groups;
}

export function reviewForm(template: string, submission: string) {
	const required = parseFields(template).filter((field) => field.required);
	if (!required.length)
		throw new Error("No explicit required fields in the template. Use 'Field (required):' or '항목 (필수):'.");
	const actual = groupFields(parseFields(submission));
	const occurrences = groupFields(required);
	const findings = required.map((field): FormFinding => {
		const matches = actual.get(field.name) ?? [];
		if (occurrences.get(field.name)?.length !== 1 || matches.length > 1)
			return { name: field.name, status: "review", source: "template", line: field.line, excerpt: field.excerpt };
		const match = matches[0];
		if (!match)
			return { name: field.name, status: "missing", source: "template", line: field.line, excerpt: field.excerpt };
		const status = /^(?:[_＿]{2,}|[.·…]{2,}|\[\s*\])?$/u.test(match.value)
			? "blank"
			: /^(?:미정|추후\s*입력|TBD|TODO)$/iu.test(match.value)
				? "review"
				: "filled";
		return {
			name: field.name,
			status,
			source: "submission",
			line: match.line,
			...(status === "filled" ? {} : { excerpt: match.excerpt }),
		};
	});
	return { required: findings.length, filled: findings.filter((f) => f.status === "filled").length, findings };
}
