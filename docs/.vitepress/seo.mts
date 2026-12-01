import { SITE } from "./llms.mts";

/**
 * A `<head>` tag in VitePress's `[tag, attributes]` form. Declared here instead of imported from `vitepress`
 * because `test/` imports this module and the root install (which `tsc` runs against) does not include docs/ deps.
 */
export type HeadTag = [tag: string, attrs: Record<string, string>];

/** Canonical URL of a docs page. `cleanUrls` drops `.html`, and `index.md` is its folder. */
export function canonicalUrl(relativePath: string): string {
	return `${SITE}/${relativePath.replace(/(^|\/)index\.md$/, "$1").replace(/\.md$/, "")}`;
}

/**
 * Per-page canonical link plus Open Graph and Twitter tags. The site-wide `og:image` lives in `config.mts`.
 * These go in through `transformPageData`, not frontmatter, because the docs contract allows only
 * `title` and `description` in a page's frontmatter.
 */
export function seoHead(relativePath: string, title: string, description: string): HeadTag[] {
	const url = canonicalUrl(relativePath);
	return [
		["link", { rel: "canonical", href: url }],
		["meta", { property: "og:title", content: `${title} | AutoRAG` }],
		["meta", { property: "og:description", content: description }],
		["meta", { property: "og:url", content: url }],
		["meta", { name: "twitter:card", content: "summary_large_image" }],
	];
}
