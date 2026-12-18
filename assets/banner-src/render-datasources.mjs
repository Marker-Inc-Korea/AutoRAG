import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { chromium } from "playwright";

const here = dirname(fileURLToPath(import.meta.url));
const executablePath = process.env.CHROME_PATH || process.env.CHROMIUM_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const browser = await chromium.launch({ executablePath });
try {
	const page = await browser.newPage({ viewport: { width: 1280, height: 452 }, deviceScaleFactor: 2 });
	await page.goto(pathToFileURL(resolve(here, "datasources.html")).href, { waitUntil: "networkidle" });
	await page.evaluate(() => document.fonts.ready);
	await page.screenshot({ path: resolve(here, "../autorag-agent-datasources.png") });
} finally {
	await browser.close();
}
