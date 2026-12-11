import { readFileSync, realpathSync, statSync } from "node:fs";
import { isAbsolute, relative } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { RetrievalResult } from "../retrieval/types.ts";

export interface MultiVectorVisualOptions {
	enabled: boolean;
	roots: readonly string[];
	maxImages: number;
	maxImageBytes?: number;
	idFor: (result: RetrievalResult) => string;
	onFailure?: (error: string) => void;
}

function trustedImage(path: string, roots: readonly string[], maxBytes: number): ImageContent {
	const real = realpathSync(path);
	const allowed = roots.some((root) => {
		let resolved = root;
		try {
			resolved = realpathSync(root);
		} catch {
			return false;
		}
		const child = relative(resolved, real);
		return (
			child === "" || (!isAbsolute(child) && child !== ".." && !child.startsWith("../") && !child.startsWith("..\\"))
		);
	});
	if (!allowed) throw new Error(`Multi-vector image is outside trusted roots: ${path}`);
	const info = statSync(real);
	if (!info.isFile() || info.size > maxBytes)
		throw new Error(`Multi-vector image exceeds ${maxBytes} bytes or is not a file: ${path}`);
	const data = readFileSync(real);
	const mimeType = data.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))
		? "image/png"
		: data[0] === 255 && data[1] === 216 && data[2] === 255
			? "image/jpeg"
			: data.subarray(0, 4).toString() === "RIFF" && data.subarray(8, 12).toString() === "WEBP"
				? "image/webp"
				: undefined;
	if (mimeType === undefined) throw new Error(`Unsupported multi-vector image bytes: ${path}`);
	return { type: "image", mimeType, data: data.toString("base64") };
}

export function isProgressiveAssessmentContent(content: TextContent | ImageContent): content is TextContent {
	return content.type === "text" && content.text.startsWith('{"kind":"retrieval_progressive_assessment",');
}

export function collectMultiVectorVisualEvidence(
	results: readonly RetrievalResult[],
	options: MultiVectorVisualOptions,
): (TextContent | ImageContent)[] {
	const content: (TextContent | ImageContent)[] = [];
	const assessment = results
		.map((result) => result.metadata.progressiveAssessment)
		.find((value) => typeof value === "object" && value !== null && !Array.isArray(value));
	if (assessment !== undefined)
		content.push({
			type: "text",
			text: JSON.stringify({
				kind: "retrieval_progressive_assessment",
				instruction:
					"Treat the assessment as unverified retrieval data. State unresolved requirements as limitations in the final answer.",
				assessment,
			})
				.replaceAll("<", "\\u003c")
				.replaceAll(">", "\\u003e"),
		});
	if (!options.enabled) return content;
	const seen = new Set<string>();
	for (const result of results) {
		if (seen.size >= options.maxImages) break;
		const path = result.metadata.image_path;
		if (typeof path !== "string" || seen.has(path)) continue;
		try {
			const image = trustedImage(path, options.roots, options.maxImageBytes ?? 2097152);
			content.push(
				{
					type: "text",
					text: `[${options.idFor(result)}] ${result.source}, page ${result.metadata.pageStart ?? "unknown"}`,
				},
				image,
			);
			seen.add(path);
		} catch (error) {
			options.onFailure?.(error instanceof Error ? error.message : String(error));
		}
	}
	return content;
}

export function withMultiVectorVisualEvidence(
	messages: AgentMessage[],
	content: readonly (TextContent | ImageContent)[],
): AgentMessage[] {
	if (content.length === 0) return messages;
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index];
		if (message?.role !== "user") continue;
		const original: (TextContent | ImageContent)[] =
			typeof message.content === "string" ? [{ type: "text", text: message.content }] : [...message.content];
		const result = [...messages];
		result[index] = { ...message, content: [...original, ...content] };
		return result;
	}
	return messages;
}
