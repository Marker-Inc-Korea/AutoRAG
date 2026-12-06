export function tokenize(text: string): string[] {
	return text
		.toLowerCase()
		.split(/[^\p{L}\p{N}]+/u)
		.filter((token) => token.length > 0);
}

export function bm25Scores(query: string, documents: readonly string[]): number[] {
	const docCount = documents.length;
	if (docCount === 0) return [];

	const queryTerms = [...new Set(tokenize(query))];
	if (queryTerms.length === 0) return documents.map(() => 0);

	const tokenized = documents.map((document) => tokenize(document));
	const avgLength = tokenized.reduce((sum, tokens) => sum + tokens.length, 0) / docCount || 1;

	const termFrequency = (term: string, tokens: readonly string[]): number => {
		let tf = 0;
		for (const token of tokens) {
			if (token === term) tf += 1;
			else if (term.length >= 2 && token.startsWith(term)) tf += 0.75;
		}
		return tf;
	};
	const frequencies = queryTerms.map((term) => tokenized.map((tokens) => termFrequency(term, tokens)));
	const documentFrequency = frequencies.map((perDoc) => perDoc.reduce((count, tf) => count + (tf > 0 ? 1 : 0), 0));

	const k1 = 1.2;
	const b = 0.75;
	return documents.map((_document, index) => {
		const tokens = tokenized[index] ?? [];
		let score = 0;
		for (const [termIndex] of queryTerms.entries()) {
			const df = documentFrequency[termIndex] ?? 0;
			if (df === 0) continue;
			const tf = frequencies[termIndex]?.[index] ?? 0;
			if (tf === 0) continue;
			const idf = Math.log(1 + (docCount - df + 0.5) / (df + 0.5));
			score += (idf * tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * tokens.length) / avgLength));
		}
		return score;
	});
}
