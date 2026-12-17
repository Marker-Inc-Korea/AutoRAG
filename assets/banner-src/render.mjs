import { chromium } from "playwright";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const browser = await chromium.launch(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {});

const targets = [
	{ html: "banner.html", out: "../autorag-agent-banner.png", width: 1568, height: 392 },
	{ html: "benchmark.html", out: "../autorag-hippocamp-benchmark.png", width: 1440, height: 620 },
];

try {
	for (const target of targets) {
		const page = await browser.newPage({ viewport: { width: target.width, height: target.height }, deviceScaleFactor: 1 });
		await page.goto(pathToFileURL(resolve(here, target.html)).href, { waitUntil: "load" });
		await page.evaluate(() => document.fonts.ready);
		await page.screenshot({ path: resolve(here, target.out) });
		await page.close();
	}
} finally {
	await browser.close();
}
