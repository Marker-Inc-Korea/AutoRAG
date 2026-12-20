import { resolve } from "node:path";
import { checkForm, registerForm } from "../../forms/store.ts";
import { resolveConfig } from "../config.ts";
import type { CommandContext } from "./types.ts";

export function runForm(ctx: CommandContext): number {
	const [action, first, second] = ctx.positionals;
	const config = resolveConfig({ flags: ctx.flags, cwd: ctx.cwd });
	if (action === "register" && ctx.positionals.length === 3) {
		const pair = registerForm(config.workspacePath, resolve(ctx.cwd, first), resolve(ctx.cwd, second));
		ctx.stdout(ctx.json ? JSON.stringify(pair) : `Registered ${pair.submission}. Run refresh --method parsed.`);
		return 0;
	}
	if (action === "check" && ctx.positionals.length === 2) {
		const report = checkForm(config.workspacePath, resolve(ctx.cwd, first));
		const labels = { blank: "공란", missing: "항목 누락", review: "확인 필요", filled: "작성 완료" };
		ctx.stdout(
			ctx.json
				? JSON.stringify(report)
				: [
						`필수 항목 ${report.required}개 중 ${report.filled}개 작성 완료`,
						...report.findings
							.filter((f) => f.status !== "filled")
							.map((f) => `- ${labels[f.status]} · ${f.name} · ${report[f.source]}#L${f.line} · ${f.excerpt}`),
					].join("\n"),
		);
		return report.filled === report.required ? 0 : 3;
	}
	throw new Error("Usage: autorag form register <template.md> <submission.md> | form check <submission.md>");
}
