export function pathEnvValue(env: NodeJS.ProcessEnv): string | undefined {
	if (env.PATH !== undefined) return env.PATH;
	for (const [key, value] of Object.entries(env)) if (key.toUpperCase() === "PATH") return value;
	return undefined;
}
