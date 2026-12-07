const LEGACY_TEMPLATE_ALIASES: Readonly<Record<string, string>> = { hister: "nogon" };

export function canonicalDatasourceTemplate(name: string): string {
	return Object.hasOwn(LEGACY_TEMPLATE_ALIASES, name) ? (LEGACY_TEMPLATE_ALIASES[name] as string) : name;
}
