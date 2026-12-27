export interface EvidenceOrigin {
	readonly query: string;
	readonly method: string;
	readonly source: string;
}

export interface EvidenceOriginCandidate extends EvidenceOrigin {
	readonly content: string;
}

export interface EvidenceRefLike {
	readonly source: string;
	readonly method: string;
	readonly excerpt?: string;
	readonly content?: string;
}

const MAX_CANDIDATES = 2000;

const MAX_CONTENT_LENGTH = 4000;

const MIN_MATCH_LENGTH = 12;

interface StoredCandidate {
	readonly query: string;
	readonly method: string;
	readonly source: string;
	readonly content: string;
}

function normalize(text: string): string {
	return text.normalize("NFC").toLowerCase().replace(/\s+/g, " ").trim();
}

function commonPrefixLength(a: string, b: string): number {
	const limit = Math.min(a.length, b.length);
	let length = 0;
	while (length < limit && a[length] === b[length]) {
		length += 1;
	}
	return length;
}

function toOrigin(candidate: StoredCandidate): EvidenceOrigin {
	return { query: candidate.query, method: candidate.method, source: candidate.source };
}

export class EvidenceOriginIndex {
	private readonly candidates: StoredCandidate[] = [];
	private readonly seen = new Map<string, Set<string>>();

	add(candidate: EvidenceOriginCandidate): void {
		const content = normalize(candidate.content).slice(0, MAX_CONTENT_LENGTH);
		const sourceKey = candidate.source.normalize("NFC");
		const seenContents = this.seen.get(sourceKey);
		if (seenContents?.has(content)) {
			return;
		}
		if (seenContents) {
			seenContents.add(content);
		} else {
			this.seen.set(sourceKey, new Set([content]));
		}
		this.candidates.push({
			query: candidate.query,
			method: candidate.method,
			source: candidate.source,
			content,
		});
		if (this.candidates.length > MAX_CANDIDATES) {
			const dropped = this.candidates.shift();
			if (dropped) {
				this.seen.get(dropped.source.normalize("NFC"))?.delete(dropped.content);
			}
		}
	}

	resolve(ref: EvidenceRefLike): EvidenceOrigin | undefined {
		const rawText = ref.excerpt ?? ref.content ?? "";

		if (ref.source === "") {
			return this.resolveSourceless(rawText);
		}

		const sourceKey = ref.source.normalize("NFC");
		const matches = this.candidates.filter((candidate) => candidate.source.normalize("NFC") === sourceKey);
		if (matches.length === 0) {
			return undefined;
		}

		const refText = normalize(rawText);
		for (const candidate of matches) {
			if (candidate.content.length === 0) {
				continue;
			}
			if (candidate.content === refText) {
				return toOrigin(candidate);
			}
			if (
				refText.length >= MIN_MATCH_LENGTH &&
				(candidate.content.includes(refText) || refText.includes(candidate.content))
			) {
				return toOrigin(candidate);
			}
		}

		if (matches.length === 1) {
			return toOrigin(matches[0]!);
		}

		let best = matches[0]!;
		let bestPrefix = -1;
		for (const candidate of matches) {
			const prefix = commonPrefixLength(candidate.content, refText);
			if (prefix >= MIN_MATCH_LENGTH && prefix > bestPrefix) {
				best = candidate;
				bestPrefix = prefix;
			}
		}
		return toOrigin(best);
	}

	private resolveSourceless(rawText: string): EvidenceOrigin | undefined {
		const refText = normalize(rawText);
		const needles =
			refText.length >= MIN_MATCH_LENGTH
				? [
						refText,
						...rawText
							.split("\n")
							.map(normalize)
							.filter((line) => line.length >= MIN_MATCH_LENGTH),
					]
				: [];
		if (needles.length === 0) {
			return undefined;
		}
		for (const candidate of this.candidates) {
			if (candidate.content.length < MIN_MATCH_LENGTH) {
				continue;
			}
			for (const needle of needles) {
				if (
					candidate.content === needle ||
					candidate.content.includes(needle) ||
					needle.includes(candidate.content)
				) {
					return toOrigin(candidate);
				}
			}
		}
		return undefined;
	}

	clear(): void {
		this.candidates.length = 0;
		this.seen.clear();
	}
}
