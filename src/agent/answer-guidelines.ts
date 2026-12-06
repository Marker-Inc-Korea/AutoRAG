/**
 * Goal-oriented answer guidelines shared by the system prompt and the `reportSchema`
 * contract. Every harness contract (inline `[eN]`/`[file:...]` citations, image embeds,
 * measured location notes, deliverable file creation) is preserved; turn prompts do not
 * copy these rules again unless a turn overrides a specific aspect.
 */

/** A markdown image embed pointing at a real retrieved image source. */
export const ANSWER_IMAGE_EMBED_RULE =
	"**Images**: embed an image on its own line as `![short description](<absolute source path>) [eN]` only when displaying the picture itself answers the question; otherwise cite it normally (`[eN]` or path) without embedding. Images created by `image_generate` are already displayed automatically — state their saved path once without re-embedding `![...]`. Use only real local paths; never invent paths, use relative paths, or embed remote URLs.";

/** Delta (verification) answers must not re-embed an image the first answer already showed. */
export const ANSWER_IMAGE_DELTA_RULE = "Do not re-embed an image already shown in the first answer.";

/** Conclusion first. */
export const ANSWER_LEAD_RULE =
	"**Lead with the conclusion**: start with one **bold** line stating the answer, followed by supporting detail when needed.";

/** Bold scannable values only. */
export const ANSWER_EMPHASIS_RULE =
	"**Emphasis**: bold only the key values a reader scans for (dates, amounts, names, statuses, deadlines).";

/** Answer language follows the question, not the sources. */
export const ANSWER_LANGUAGE_RULE =
	"**Language**: match the user's question language (or an explicitly requested language), translating/paraphrasing foreign-language sources while keeping proper nouns, identifiers, code, and exact quotes in their original form.";

/** Uncertainty goes last so it never buries the conclusion. */
export const ANSWER_UNCERTAINTY_RULE =
	"**Uncertainty last**: if anything remains uncertain or incomplete, state it in one short final line without hedging the conclusion.";

/** Fast phase, no supporting evidence yet: park in one line for verification. */
export const ANSWER_UNCONFIRMED_FAST_RULE =
	"**Unconfirmed (fast pass)**: if the evidence does not confirm the answer yet, reply with one short line stating it is not confirmed yet and you are searching further (no bullets, citations, or unrelated hits). If partly confirmed, answer the confirmed part and note on the last line what is still being searched.";

/**
 * Inline evidence citations. The harness resolves `[eN]` and `[file:<abs path>]`
 * into numbered `[1]`, `[2]`, … references and attaches sources automatically.
 */
export const ANSWER_CITATION_RULE =
	"**Citations**: cite supporting evidence at the end of the sentence using exact tool-printed ids (`[e3]`, `[e3][e7]`, or `[file:<absolute path>]` for local files opened with `bash`); never invent ids or type citation numbers/paths yourself. Evidence ids stay valid across the entire conversation. When stating a line, page, or section location, copy it strictly from the measured location note printed beside the result — never count or infer lines/pages yourself.";

/**
 * Deliverable/artifact rule: when asked to draft/prepare an artifact, write the complete
 * file in a domain-appropriate format and reply concisely with its location and summary.
 */
export const ANSWER_DELIVERABLE_RULE =
	"**Deliverables**: when asked to draft, write, generate, or prepare an artifact (e.g. reply email, letter, legal opinion, citation block, checklist, report, spreadsheet), create the complete, ready-to-use file in a format suited to the domain (using `write`, `edit`, or `bash` in local sessions) instead of only giving advice or dumping the full text in your reply. Keep the reply concise with the created file's path and a brief summary.";

/** Verification-phase deliverable rule when the fast pass could not write the file yet. */
export const ANSWER_DELIVERABLE_DELTA_RULE =
	"If a requested deliverable could not be written during the fast pass (or only received advice), create the complete file now and concisely report its path and summary.";
