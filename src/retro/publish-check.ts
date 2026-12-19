import { PII_RULES, type PiiRule } from "../relay/pii-rules.ts";

export interface RetroPublishFinding {
	readonly label: string;
	readonly line: number;
}

export const LOCAL_PATH_LABEL = "LOCAL_PATH";

const LOCAL_PATH_PATTERN = /(?:\/Users\/|\/home\/|[A-Za-z]:\\Users\\|~\/|(?<![\w./-])files\/)[^\s`)"'\]]+/gu;

interface PublishRule {
	readonly label: string;
	readonly pattern: RegExp;
	readonly validate?: (match: string) => boolean;
}

function globalRule(rule: PiiRule): PublishRule {
	const flags = rule.pattern.flags.includes("g") ? rule.pattern.flags : `${rule.pattern.flags}g`;
	return {
		label: rule.label,
		pattern: new RegExp(rule.pattern.source, flags),
		...(rule.validate === undefined ? {} : { validate: rule.validate }),
	};
}

const PUBLISH_RULES: readonly PublishRule[] = [
	{ label: LOCAL_PATH_LABEL, pattern: LOCAL_PATH_PATTERN },
	...PII_RULES.filter((rule) => rule.scope === "universal" || rule.scope === "ko" || rule.scope === "en").map(
		globalRule,
	),
];

function lineMatches(line: string, rule: PublishRule): boolean {
	for (const match of line.matchAll(rule.pattern)) {
		if (rule.validate === undefined || rule.validate(match[0])) return true;
	}
	return false;
}

export function findPublishRisks(text: string): RetroPublishFinding[] {
	const findings: RetroPublishFinding[] = [];
	for (const [index, line] of text.split("\n").entries()) {
		for (const rule of PUBLISH_RULES) {
			if (lineMatches(line, rule)) findings.push({ label: rule.label, line: index + 1 });
		}
	}
	return findings;
}
