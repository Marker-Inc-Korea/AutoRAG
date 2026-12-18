import { resolve } from "node:path";
import { chromium } from "playwright";

const dir = import.meta.dirname;
const executablePath = process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

const jobs = [
	{ html: "datasources.html", out: "../autorag-agent-datasources.png", width: 1280, height: 452 },
	{ html: "benchmark-speed-cost.html", out: "../autorag-benchmark-speed-cost.png", width: 1280, height: 410 },
	{ html: "benchmark-accuracy.html", out: "../autorag-benchmark-accuracy.png", width: 1280, height: 390 },
];

const browser = await chromium.launch({ executablePath });
try {
	for (const job of jobs) {
		const page = await browser.newPage({
			viewport: { width: job.width, height: job.height },
			deviceScaleFactor: 2,
		});
		await page.goto(`file://${resolve(dir, job.html)}`, { waitUntil: "networkidle" });
		await page.evaluate(() => document.fonts.ready);
		await page.screenshot({ path: resolve(dir, job.out) });
		await page.close();
		console.log(`rendered ${job.out}`);
	}
} finally {
	await browser.close();
}
