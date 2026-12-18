import { resolve } from "node:path";
import { chromium } from "playwright";

const dir = import.meta.dirname;
const executablePath = process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

const jobs = [
	{ html: "wordmark-dark.html", out: "../autorag-wordmark-dark.png", width: 960, height: 192, omitBackground: true },
	{ html: "wordmark-light.html", out: "../autorag-wordmark-light.png", width: 960, height: 192, omitBackground: true },
	{ html: "benchmark-dark.html", out: "../autorag-hippocamp-benchmark-dark.png", width: 1520, height: 740, omitBackground: true },
	{ html: "benchmark-light.html", out: "../autorag-hippocamp-benchmark-light.png", width: 1520, height: 740, omitBackground: true },
];

const browser = await chromium.launch({ executablePath });
try {
	for (const job of jobs) {
		const page = await browser.newPage({
			viewport: { width: job.width, height: job.height },
			deviceScaleFactor: 2,
		});
		await page.goto(`file://${resolve(dir, job.html)}`, { waitUntil: "networkidle" });
		await page.screenshot({
			path: resolve(dir, job.out),
			omitBackground: Boolean(job.omitBackground),
		});
		await page.close();
		console.log(`rendered ${job.out}`);
	}
} finally {
	await browser.close();
}
