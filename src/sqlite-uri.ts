export function toImmutableSqliteUri(dbPath: string, platform: NodeJS.Platform = process.platform): string {
	const normalized = platform === "win32" ? dbPath.replaceAll("\\", "/") : dbPath;
	const prefixed = normalized.startsWith("/") ? normalized : `/${normalized}`;
	const encoded = prefixed.replaceAll("%", "%25").replaceAll("?", "%3F").replaceAll("#", "%23");
	return `file://${encoded}?mode=ro&immutable=1`;
}
