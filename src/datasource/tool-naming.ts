export function datasourceSearchToolName(datasourceId: string): string {
	const collapsed = datasourceId.toLowerCase().replace(/[^a-z0-9]+/g, "_");
	let start = 0;
	let end = collapsed.length;
	while (start < end && collapsed[start] === "_") start += 1;
	while (end > start && collapsed[end - 1] === "_") end -= 1;
	const sanitized = collapsed.slice(start, end);
	return `search_datasource_${sanitized}`;
}
