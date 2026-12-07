import { LazykatokClient, LazykatokSkill } from "../../src/datasource/skills/lazykatok/index.ts";
import { parseLazykatokSourcePath } from "../../src/datasource/skills/lazykatok/paths.ts";

const query = process.env.LAZYKATOK_LIVE_QUERY ?? "meeting";
const client = new LazykatokClient({ timeoutMs: 900_000 });
const skill = new LazykatokSkill({ client, instanceId: "live" });

const method = skill.retrievalMethods()[0];
if (method === undefined) {
	console.error("lazykatok retrieval method unavailable");
	process.exit(1);
}
let results = await method.retrieve(query, { topK: 5 });
for (const fallback of ["test", "회의", "ㅋㅋ", "ㅇㅇ"]) {
	if (results.length > 0) break;
	results = await method.retrieve(fallback, { topK: 5 });
}
const first = results[0];
if (first === undefined || parseLazykatokSourcePath(first.source) === undefined) {
	console.error("lazykatok returned no valid native identity");
	process.exit(1);
}

console.log(`LAZYKATOK_LIVE_QA_PASS source=${first.source}`);
