import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {mkdirSync, mkdtempSync, realpathSync, writeFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {performance} from "node:perf_hooks";

const [binaryInput, runsInput = "9", countInput = "67"] = process.argv.slice(2);
if (!binaryInput) throw new Error("node scripts/forms/benchmark.mjs <path-to-minsync> [pairs] [document-count]");
const binary = realpathSync(binaryInput);
const runs = Number(runsInput), count = Number(countInput);
if (!Number.isInteger(runs) || runs < 1 || !Number.isInteger(count) || count < 2) throw new Error("Invalid run or corpus size.");
const temp = realpathSync(mkdtempSync(join(tmpdir(),"autorag-form-bench-")));
process.env.AUTORAG_HOME = join(temp,"home");
process.env.AUTORAG_CONFIG = join(temp,"config.json");
process.env.PI_CODING_AGENT_DIR = join(temp,"pi");
const {AutoRAGAgent} = await import("../../src/agent/agent.ts");
const {registerForm,checkForm} = await import("../../src/forms/store.ts");
const rows=[];
const median = values => {
	const sorted = values.slice().sort((a,b)=>a-b);
	const m = Math.floor(sorted.length/2);
	return sorted.length % 2 ? sorted[m] : (sorted[m-1]+sorted[m])/2;
};
const template="# Official\nName (required):\nPhone (required):\nTeam (required):\nNote (optional):\n";
const initial="# Submission\n## Example\nName: Example\n## Application\nName: ____\nTeam: Tetris\n";
const filled=initial.replace("Name: ____","Name: Kim");
async function one(round, enabled) {
	const base = join(temp,`${round}-${enabled}`), docs = join(base,"docs"), ws = join(base,"workspace");
	mkdirSync(docs,{recursive:true});mkdirSync(ws,{recursive:true});
	const first=join(docs,"template.md"),second=join(docs,"submission.md");
	writeFileSync(first,template);writeFileSync(second,initial);
	for(let i=2;i<count;i++)writeFileSync(join(docs,`memo-${i}.md`),`# Minutes ${i}\n${("Equipment and room booking for group "+i+".\n").repeat(12)}`);
	if(enabled) registerForm(ws,first,second);
	const agent=new AutoRAGAgent({workspacePath:ws,searchPaths:[docs],memoryPath:join(ws,"memory.json"),persistPiSessions:false,memoryEmbedder:false,lightfind:false,minSync:{binaryPath:binary,autoInstall:false,embedder:{id:"none"},sparse:{id:"none"}}});
	for(const phase of ["initial","unchanged","edited"]) {
		if(phase==="edited")writeFileSync(second,filled);
		const start=performance.now();
		const refresh=await agent.refresh(false,{methods:["parsed"]});
		const refreshMs=performance.now()-start;
		assert.equal(refresh.scanned,count);
		assert.equal(refresh.written,phase==="initial"?count:phase==="edited"?1:0);
		assert.ok(!refresh.diagnostics.some(d=>d.code==="form-review-unavailable"));
		let readMs=null;
		if(enabled) {
			const start=performance.now();const report=checkForm(ws,second);readMs=performance.now()-start;
			assert.equal(report.filled,phase==="edited"?2:1);
			assert.equal(report.findings.filter(f=>f.status==="missing").length,1);
		}
		if(round>=0)rows.push({round:round+1,enabled,phase,refreshMs,readMs});
	}
}
try {
	for(let round=-1;round<runs;round++)for(const enabled of round%2===0?[false,true]:[true,false]) await one(round,enabled);
	const summary={};
	for(const phase of ["initial","unchanged","edited"]) {
		const subset=rows.filter(r=>r.phase===phase);
		const off=subset.filter(r=>!r.enabled),on=subset.filter(r=>r.enabled);
		const baseline=median(off.map(r=>r.refreshMs)),active=median(on.map(r=>r.refreshMs));
		summary[phase]={offMedianMs:baseline,onMedianMs:active,differenceMs:active-baseline,differencePct:(active/baseline-1)*100,pairedDifferenceMedianMs:median(on.map(r=>r.refreshMs-off.find(x=>x.round===r.round).refreshMs)),readMedianMs:median(on.map(r=>r.readMs))};
	}
	console.log(JSON.stringify({os:process.platform,arch:process.arch,node:process.version,minsync:execFileSync(binary,["--version"],{encoding:"utf8"}).trim(),documents:count,registeredPairs:1,excludedWarmupPairs:1,pairs:runs,method:"parsed",summary,rows},null,2));
} finally {rmSync(temp,{recursive:true,force:true});}
