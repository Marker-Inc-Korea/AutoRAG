from __future__ import annotations

import html
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "handover" / "travel-policy" / "travel-policy.md"
KORDOC = "kordoc@4.25.52"
RHWP = "@rhwp/core@0.9.2"
FONT_URL = "https://github.com/google/fonts/raw/main/ofl/notosanskr/NotoSansKR%5Bwght%5D.ttf"
CHROME_CANDIDATES = [
    os.environ.get("CHROME_BIN"),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
    shutil.which("chromium-browser"),
]


def kordoc(*args: str) -> None:
    npx = shutil.which("npx")
    if not npx:
        sys.exit("npx (Node.js 24+) is required")
    subprocess.run([npx, "-y", "-p", KORDOC, "-p", RHWP, "kordoc", *args], check=True)


def markdown_to_html(markdown: str, font: Path) -> str:
    body: list[str] = []
    paragraph: list[str] = []
    table: list[list[str]] = []

    def flush() -> None:
        if paragraph:
            body.append(f"<p>{html.escape(' '.join(paragraph))}</p>")
            paragraph.clear()
        if table:
            head, *rows = table
            cells = "".join(f"<th>{html.escape(c)}</th>" for c in head)
            lines = [f"<tr>{cells}</tr>"]
            for row in rows:
                lines.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>")
            body.append("<table>" + "".join(lines) + "</table>")
            table.clear()

    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            if paragraph:
                flush()
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if not all(set(c) <= {"-", ":"} for c in cells):
                table.append(cells)
        elif stripped.startswith("#"):
            flush()
            level = len(stripped) - len(stripped.lstrip("#"))
            body.append(f"<h{level}>{html.escape(stripped[level:].strip())}</h{level}>")
        elif not stripped:
            flush()
        else:
            if table:
                flush()
            paragraph.append(stripped)
    flush()
    style = (
        f"@font-face {{ font-family: 'Noto Sans KR'; src: url('{font.as_uri()}'); font-weight: 100 900; }}"
        "body { font-family: 'Noto Sans KR'; font-size: 11pt; line-height: 1.6; margin: 2cm; }"
        "table { border-collapse: collapse; } th, td { border: 1px solid #444; padding: 4px 10px; }"
    )
    return f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><style>{style}</style></head><body>{''.join(body)}</body></html>"


def make_pdf(target: Path, work: Path) -> None:
    chrome = next((c for c in CHROME_CANDIDATES if c and Path(c).exists()), None)
    if not chrome:
        sys.exit("Google Chrome or Chromium is required (or set CHROME_BIN)")
    font = work / "NotoSansKR.ttf"
    urllib.request.urlretrieve(FONT_URL, font)
    page = work / "travel-policy.html"
    page.write_text(markdown_to_html(SOURCE.read_text(encoding="utf-8"), font), encoding="utf-8")
    subprocess.run(
        [chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={target}", page.as_uri()],
        check=True,
        capture_output=True,
    )


def main() -> int:
    folder = SOURCE.parent
    kordoc("generate", str(SOURCE), "--preset", "report", "-o", str(folder / "travel-policy.hwpx"))
    kordoc("generate", str(SOURCE), "--preset", "report", "-o", str(folder / "travel-policy.hwp"))
    with tempfile.TemporaryDirectory() as tmp:
        make_pdf(folder / "travel-policy.pdf", Path(tmp))
    for path in sorted(folder.iterdir()):
        print(f"{path.stat().st_size:>8} bytes  {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
