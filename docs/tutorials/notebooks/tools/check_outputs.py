from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_PATH = re.compile(r"/Users/[^/\s\"']+|/home/[^/\s\"']+|/var/folders/|[A-Za-z]:\\\\Users\\\\")


def problems(notebook: dict) -> list[str]:
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    found = []
    with_outputs = sum(1 for cell in code if cell.get("outputs"))
    with_counts = sum(1 for cell in code if cell.get("execution_count") is not None)
    if with_outputs:
        found.append(f"{with_outputs}/{len(code)} code cells have outputs")
    if with_counts:
        found.append(f"{with_counts}/{len(code)} code cells have execution counts")
    sources = "".join("".join(cell["source"]) for cell in notebook["cells"])
    if LOCAL_PATH.search(sources):
        found.append("a local path appears in a cell source")
    return found


def clear(notebook: dict) -> None:
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix", action="store_true", help="clear outputs and execution counts in place")
    args = parser.parse_args()
    dirty = 0
    for path in sorted(p for lang in ("ko", "en") for p in (ROOT / lang).glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        found = problems(notebook)
        if not found:
            continue
        dirty += 1
        name = f"{path.parent.name}/{path.name}"
        if args.fix:
            clear(notebook)
            path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            left = problems(notebook)
            print(f"FIXED {name}" + (f"  (still: {', '.join(left)})" if left else ""))
        else:
            print(f"DIRTY {name}: {'; '.join(found)}")
    if not dirty:
        print("All notebooks are saved without outputs.")
    return 1 if dirty and not args.fix else 0


if __name__ == "__main__":
    sys.exit(main())
