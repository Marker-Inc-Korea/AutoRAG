from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def code_cells(path: Path) -> list[str]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = cell["source"]
            text = "".join(source) if isinstance(source, list) else source
            cells.append("\n".join(line.rstrip() for line in text.strip().splitlines()))
    return cells


def compare(ko: Path, en: Path) -> list[str]:
    a, b = code_cells(ko), code_cells(en)
    problems = []
    if len(a) != len(b):
        problems.append(f"{len(a)} code cells in ko, {len(b)} in en")
    for index, (left, right) in enumerate(zip(a, b), start=1):
        if left != right:
            problems.append(f"code cell #{index} differs")
    return problems


def main() -> int:
    failed = False
    korean = sorted((ROOT / "ko").glob("*.ipynb"))
    if not korean:
        print("No notebooks yet.")
        return 0
    for ko in korean:
        en = ROOT / "en" / ko.name
        if not en.exists():
            print(f"TODO  {ko.name}: no English version yet")
            continue
        problems = compare(ko, en)
        if problems:
            failed = True
            print(f"FAIL  {ko.name}: " + "; ".join(problems))
        else:
            print(f"OK    {ko.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
