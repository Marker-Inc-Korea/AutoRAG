export interface CommandContext {
	positionals: string[];
	flags: Record<string, string | boolean | undefined>;
	repeatedFlags?: Readonly<Record<string, readonly string[]>>;
	json: boolean;
	debug: boolean;
	cwd: string;
	stdout: (line: string) => void;
	stderr: (line: string) => void;
	promptYesNo?: (question: string, detail?: string) => Promise<boolean>;
	promptSelect?: (question: string, options: readonly string[]) => Promise<string | undefined>;
	promptText?: (question: string, placeholder?: string) => Promise<string | undefined>;
}
