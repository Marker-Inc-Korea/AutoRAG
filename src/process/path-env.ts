/**
 * The PATH value of `env`, whatever its key's case. Windows names the variable `Path`; Node's own `process.env`
 * looks it up case-insensitively there, but a copy does not: a worker thread's `process.env` and `{ ...process.env }`
 * keep the key as written, so `env.PATH` is undefined in them.
 */
export function pathEnvValue(env: NodeJS.ProcessEnv): string | undefined {
	if (env.PATH !== undefined) return env.PATH;
	for (const [key, value] of Object.entries(env)) if (key.toUpperCase() === "PATH") return value;
	return undefined;
}
