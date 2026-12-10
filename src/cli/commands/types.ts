import type { GoogleDocsConnection } from "../../agent/google-docs-tool.ts";

export interface CommandContext {
	googleDocs?: GoogleDocsConnection;
	positionals: string[];
	flags: Record<string, string | boolean | undefined>;
	repeatedFlags?: Readonly<Record<string, readonly string[]>>;
	json: boolean;
	debug: boolean;
	cwd: string;
	stdout: (line: string) => void;
	stderr: (line: string) => void;
	promptYesNo?: (question: string) => Promise<boolean>;
}
