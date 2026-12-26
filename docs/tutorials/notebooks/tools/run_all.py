from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from autorag_lab import REAL_CONFIG, find_autorag, fingerprint


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("match", nargs="?", default="", help="only notebooks whose file name contains this")
    parser.add_argument("--lang", choices=["ko", "en", "all"], default="all")
    parser.add_argument("--timeout", type=int, default=900, help="seconds per cell")
    args = parser.parse_args()

    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    find_autorag()
    sys.path.insert(0, str(ROOT / "tools"))
    import check_outputs

    for path in sorted(p for lang in ("ko", "en") for p in (ROOT / lang).glob("*.ipynb")):
        found = check_outputs.problems(nbformat.reads(path.read_text(encoding="utf-8"), as_version=4))
        if found:
            print(f"WARN  {path.parent.name}/{path.name} is saved dirty ({'; '.join(found)}); run tools/check_outputs.py --fix")
    langs = ["ko", "en"] if args.lang == "all" else [args.lang]
    notebooks = [p for lang in langs for p in sorted((ROOT / lang).glob("*.ipynb")) if args.match in p.name]
    if not notebooks:
        print("No notebooks to run.")
        return 0

    before = fingerprint(REAL_CONFIG)
    failures = 0
    rows = []
    for path in notebooks:
        nb = nbformat.read(path, as_version=4)
        started = time.time()
        error = ""
        try:
            NotebookClient(nb, timeout=args.timeout, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
        except CellExecutionError as exc:
            error = str(exc).strip().splitlines()[-1][:200]
            failures += 1
        seconds = round(time.time() - started, 1)
        out = ROOT / ".executed" / path.parent.name / path.name
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, out)
        rows.append((f"{path.parent.name}/{path.name}", "FAIL" if error else "PASS", seconds, error))

    after = fingerprint(REAL_CONFIG)
    for name, verdict, seconds, error in rows:
        print(f"{verdict}  {name:<40} {seconds:>6}s  {error}")
    print(f"Real config fingerprint: {before} -> {after}")
    if before != after:
        print("FAIL  ~/.autorag/config.json changed during the run")
        return 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
