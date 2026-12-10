import type { Evidence } from "./connector.ts";

const components = {
	attendance: "출석(?:률|점수)?|attendance",
	assignments: "과제|assignments?|homework",
	midterm: "중간(?:고사|시험)?|mid[- ]?term(?:[ -]exam(?:ination)?)?",
	final: "기말(?:고사|시험)?|final(?:[ -]exam(?:ination)?)?",
	other: "기타|other|participation|참여",
};
interface Finding {
	percent: number;
	source: Evidence;
	provisional: boolean;
}

function findingsFor(label: string, evidence: readonly Evidence[]): Finding[] {
	const percent = String.raw`(\d{1,3}(?:\.\d+)?)\s*%`;
	const pattern = new RegExp(
		"(?:" +
			label +
			")" +
			String.raw`\s*\)?\s*(?:비율|비중|반영률|weight)?\s*[:：|=-]?\s*\(?\s*(?:from\s+)?` +
			percent +
			"(?:" +
			String.raw`\s*(?:에서|→|->|to)\s*` +
			percent +
			")?",
		"gi",
	);
	const findings: Finding[] = [];
	for (const source of evidence) {
		for (const line of source.text.split("\n")) {
			for (const match of line.matchAll(pattern)) {
				const weight = Number(match[2] ?? match[1]);
				const provisional =
					/미정|검토|잠정|변경\s*가능|(?:변경|변동)될\s*수|tentative|propos|subject to change/i.test(
						`${source.title} ${line}`,
					);
				if (weight <= 100) findings.push({ percent: weight, source, provisional });
			}
		}
	}
	return findings;
}

function revisionTime(source: Evidence) {
	if (!source.kind.startsWith("announcement") || !source.date) return undefined;
	const time = Date.parse(source.date);
	const context = [source.title, source.parentTitle, source.text].join(" ");
	if (
		!Number.isFinite(time) ||
		!/변경|정정|대체|revis|chang|replac|updated/i.test(context) ||
		/변경\s*없|unchanged|no change/i.test(context)
	)
		return undefined;
	return time;
}

function resolveWeight(findings: Finding[]) {
	const confirmed = findings.filter((f) => !f.provisional);
	const revisions = confirmed
		.flatMap((f) => {
			const time = revisionTime(f.source);
			return time === undefined ? [] : [{ finding: f, time }];
		})
		.sort((a, b) => b.time - a.time);
	const latest = revisions[0];
	const superseded =
		latest &&
		confirmed.every((f) => {
			if (f.percent === latest.finding.percent) return true;
			if (["syllabus", "syllabus-attachment"].includes(f.source.kind)) return true;
			return f.source.kind.startsWith("announcement") && Date.parse(f.source.date ?? "") < latest.time;
		});
	const chosen = superseded
		? latest.finding
		: new Set(confirmed.map((f) => f.percent)).size === 1
			? confirmed[0]
			: undefined;
	return {
		percent: chosen?.percent ?? null,
		status: chosen ? "confirmed" : confirmed.length ? "conflict" : "unknown",
		source: chosen?.source ?? null,
		evidence: findings,
	};
}

export function grading(evidence: Evidence[]) {
	const weights = Object.fromEntries(
		Object.entries(components).map(([key, label]) => [key, resolveWeight(findingsFor(label, evidence))]),
	);
	return { weights, absenceRules: evidence.filter((e) => /결석|absen/i.test(e.text)), evidence };
}
