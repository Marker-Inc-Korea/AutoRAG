import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { CanvasClient } from "../../src/datasource/skills/canvas/client.ts";
import { withLearningX } from "../../src/datasource/skills/canvas/learningx.ts";

const bytes = await readFile(new URL("../../test/fixtures/canvas/db-week07.pdf", import.meta.url));
const boards = "/learningx/api/v1/learningx_board/courses/101/boards";
const modules = "/learningx/api/v1/courses/101/modules";
const list = boards + "/7/posts";
const seen = [];
const boardApp = `
const base = ${JSON.stringify(boards)};
const list = ${JSON.stringify(list)};
let number = 1;
const read = async path => (await fetch(path)).json();
const show = (...buttons) => document.body.replaceChildren(...buttons);
function button(text, act) { const b = document.createElement('button'); b.textContent = text; b.onclick = act; return b; }
async function root() { const rows = await read(base); show(...rows.map(x => button(x.title, () => { history.pushState({}, '', '/board/7'); return page(1); }))); }
async function page(n) { number=n; const rows=await read(list+'?page='+n); show(...rows.items.map(x=>button(x.title,()=>post(x))),button('2',()=>page(2))); }
async function post(x) { history.pushState({}, '', '/board/7/posts/'+x.id); const article = await read(list+'/'+x.id); show(button(article.attachments[0].filename,()=>{})); }
onpopstate=()=>page(1);
root();`;
const server = createServer((req, res) => {
	const url = new URL(req.url, origin);
	const path = url.pathname;
	seen.push([req.method, path]);
	const json = data => { res.setHeader("content-type","application/json"); res.end(JSON.stringify(data)); };
	const html = script => { res.setHeader("content-type","text/html; charset=utf-8"); res.end("<!doctype html><body><script>"+script+"</script>"); };
	if (path === "/api/v1/courses/101/tabs") return json([{id:"context_external_tool_8",label:"Weekly Learning"},{id:"context_external_tool_5",label:"Board"}]);
	if (path === "/api/v1/courses/101/external_tools/sessionless_launch") return json({url:origin+"/courses/101/external_tools/sessionless_launch?tool="+url.searchParams.get("id")});
	if (path === "/courses/101/external_tools/sessionless_launch") return html(url.searchParams.get("tool")==="8" ? "fetch("+JSON.stringify(modules)+");fetch('/tracking',{method:'POST'}).catch(()=>{});" : boardApp);
	if (path === modules) return json([{module_items:[{module_item_id:73,title:"Introduction",published:true,content_data:{published:true,item_content_data:{view_url:origin+"/em/demo",file_name:"DL01 Introduction.pdf"}}},{module_item_id:74,published:false,content_data:{item_content_data:{view_url:origin+"/em/unpublished",file_name:"unpublished.pdf"}}}]}]);
	if (path === "/em/demo") return html("fetch('/viewer-document')");
	if(path === "/viewer-document" || /^\/files\/9[12]\/download$/.test(path)){res.setHeader("content-type","application/pdf");return res.end(bytes);}
	if(path === boards) return json([{id:7,slug:"resource",title:"강의자료실"},{id:8,title:"질문과 답변"}]);
	if(path === list){const n=Number(url.searchParams.get("page"));return json({pagination:{current_page:n,last_page:2},items:[{id:n,title:"자료 "+n,attachment_count:1}]});}
	if(path.startsWith(list+"/")){const id=Number(path.split("/").at(-1));return json({id,post_url:origin+"/learningx/redirect/courses/101/external_tools/5?post_id="+id+"&target=post",attachments:[{canvas_file_id:90+id,filename:"lecture "+id+".pdf",url:origin+"/files/"+(90+id)+"/download"}]});}
	res.statusCode=404;res.end();
});
let origin;
await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
origin="http://127.0.0.1:"+server.address().port;
process.env.CANVAS_LEARNINGX_TEST="public-fixture";
try {
	const found = [];
	const warnings = [];
	await withLearningX(new CanvasClient({baseUrl:origin,tokenEnv:"CANVAS_LEARNINGX_TEST"}),"101",async file=>{
		assert.deepEqual(Buffer.from(await file.load()),bytes);
		found.push({channel:file.channel,url:file.url,parent:file.parentUrl});
	},message=>warnings.push(message));
	assert.deepEqual(warnings,[]);
	assert.deepEqual(found.map(f=>[f.channel,f.url]),[["weekly-learning",origin+"/courses/101/modules/items/73"],["board",origin+"/courses/101/files/91"],["board",origin+"/courses/101/files/92"]]);
	assert.ok(found[2].parent.endsWith("post_id=2&target=post"));
	assert.ok(seen.every(([method,path])=>method==="GET" && !path.includes("/unpublished") && !path.includes("/boards/8") && path!=="/tracking"));
	console.log("PASS Weekly Learning viewer PDF and two Board pages, source links, hidden content and read-only guard");
} finally {delete process.env.CANVAS_LEARNINGX_TEST;server.closeAllConnections();await new Promise(resolve=>server.close(resolve));}
