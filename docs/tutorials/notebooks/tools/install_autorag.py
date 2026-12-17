from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from autorag_lab import LOCAL_CLI, TESTED_AUTORAG_VERSION

PREFIX = LOCAL_CLI.parent.parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=TESTED_AUTORAG_VERSION, help="npm version of @autorag/librarian")
    args = parser.parse_args()

    npm = shutil.which("npm")
    node = shutil.which("node")
    if not npm or not node:
        print("Node.js 24+ (with npm) is required: https://nodejs.org", file=sys.stderr)
        return 1
    major = int(subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip().lstrip("v").split(".")[0])
    if major < 24:
        print(f"Node.js 24+ is required (found {major}).", file=sys.stderr)
        return 1

    PREFIX.mkdir(parents=True, exist_ok=True)
    package = f"@autorag/librarian@{args.version}"
    print(f"Installing {package} into {PREFIX} ...")
    subprocess.run([npm, "install", "--prefix", str(PREFIX), package, "--no-fund", "--no-audit"], check=True)
    version = subprocess.run([str(LOCAL_CLI), "--version"], capture_output=True, text=True).stdout.strip()
    print(f"Installed autorag {version}: {LOCAL_CLI}")
    if version != TESTED_AUTORAG_VERSION:
        print(f"Note: the notebooks were last verified with {TESTED_AUTORAG_VERSION}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
