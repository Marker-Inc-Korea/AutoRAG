"""Run the bundled AutoRAG form demo in an isolated workspace."""
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / ".form-runtime"
WINDOWS = sys.platform == "win32"
EXE = ".exe" if WINDOWS else ""
ASSETS = {
    ("Darwin", "arm64"): ("aarch64-apple-darwin.tar.gz", "7de0a9f6c01804542e22110f1f4cecfabb25c3f79351764347b0dfc25638784b"),
    ("Linux", "x86_64"): ("x86_64-unknown-linux-gnu.tar.gz", "f8de57637ad9208b904093a3556fc49796ae220f40944817c39cac0a217fa305"),
    ("Windows", "amd64"): ("x86_64-pc-windows-msvc.zip", "9199f67cbc5e9839bcdbd40128763c097bc4f974b1413cf1341bb989015e054f"),
}

def install_minsync():
    name = "minsync" + EXE
    target = RUNTIME / "bin" / name
    if target.is_file():
        return target
    installed = shutil.which(name)
    if installed:
        ver = subprocess.run([installed, "--version"], capture_output=True, text=True)
        if ver.returncode == 0 and "0.7.9" in ver.stdout.split():
            return Path(installed)
    key = (platform.system(), platform.machine().lower())
    if key not in ASSETS:
        raise RuntimeError("No bundled MinSync release for " + str(key))
    suffix, expected = ASSETS[key]
    url = "https://github.com/NomaDamas/MinSync/releases/download/v0.7.9/minsync-v0.7.9-" + suffix
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        archive = Path(tmp) / ("release.zip" if WINDOWS else "release.tar.gz")
        with urllib.request.urlopen(url, timeout=120) as src, archive.open("wb") as out:
            shutil.copyfileobj(src, out)
        with archive.open("rb") as src:
            digest = hashlib.sha256()
            for block in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise RuntimeError("MinSync archive checksum mismatch.")
        staging = Path(tmp) / "checked"
        staging.mkdir()
        if WINDOWS:
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    base = Path(member.filename).name
                    if base.lower() == name or base.lower().endswith(".dll"):
                        with z.open(member) as src, (staging / base).open("wb") as out:
                            shutil.copyfileobj(src, out)
        else:
            with tarfile.open(archive, "r:gz") as t:
                member = next(m for m in t if m.isfile() and Path(m.name).name == name)
                with t.extractfile(member) as src, (staging / name).open("wb") as out:
                    shutil.copyfileobj(src, out)
        if not (staging / name).is_file():
            raise RuntimeError("Missing MinSync executable in verified release.")
        (staging / name).chmod(0o755)
        for item in sorted(staging.iterdir(), key=lambda p: p.name == name):
            os.replace(item, target.parent / item.name)
    return target

def main():
    os.chdir(ROOT)
    RUNTIME.mkdir(exist_ok=True)
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"], text=True).strip()) < 24:
        raise RuntimeError("Install Node.js 24+ first (https://nodejs.org/).")
    os.environ.update(AUTORAG_HOME=str(RUNTIME/"home"), AUTORAG_CONFIG=str(RUNTIME/"config.json"), PI_CODING_AGENT_DIR=str(RUNTIME/"pi"))
    if not (ROOT / "node_modules" / "kordoc" / "package.json").is_file() or not (ROOT / "dist" / "cli" / "index.js").is_file():
        bun = shutil.which("bun")
        if not bun:
            npm = shutil.which("npm.cmd" if WINDOWS else "npm")
            if not npm:
                raise RuntimeError("Install Node.js with npm, or Bun.")
            subprocess.run([npm,"install","--prefix",str(RUNTIME),"--no-audit","--no-fund","bun@1.4.5"], check=True)
            bun = str(RUNTIME / "node_modules" / "bun" / "bin" / ("bun" + EXE))
        subprocess.run([bun,"install","--frozen-lockfile","--ignore-scripts"],check=True)
        if not (ROOT / "dist" / "cli" / "index.js").is_file():
            subprocess.run([bun,"run","build"],check=True)
    binary = install_minsync()
    os.environ["PATH"] = str(binary.parent) + os.pathsep + os.environ["PATH"]
    args = sys.argv[1:]
    if args and args[0] == "bench":
        subprocess.run([node,"scripts/forms/benchmark.mjs",str(binary),*args[1:]],check=True)
    elif args and args[0] == "cli":
        raise SystemExit(subprocess.call([node,"dist/cli/index.js",*args[1:]]))
    elif not args:
        subprocess.run([node,"scripts/forms/smoke.mjs",str(ROOT/"runs")],check=True)
    else:
        raise RuntimeError("Usage: start.py [bench [pairs] [documents] | cli <AutoRAG arguments>]")
if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as err:
        sys.exit(str(err))
